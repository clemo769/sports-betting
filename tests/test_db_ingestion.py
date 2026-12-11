from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

from src.db import ingestion
from src.db.ingestion import (
    _reference_without_team_normalization,
    persist_feature_set,
    persist_linked_records,
    persist_model_version,
    persist_prediction,
    persist_prediction_batch,
    persist_result_observation,
)
from src.db.models import FeatureSet, Match, ModelVersion, Prediction, ResultObservation, SourceRecord
from src.db.result_finality import explicit_non_final_result_evidence
from scripts.persist_linked_matches import load_linked_records, load_verified_event_times
from src.normalization.team_aliases import team_identity_evidence
from src.source_evidence import build_source_row_evidence
from src.temporal import PredictionMode


class FakeSession:
    def __init__(self):
        self.added = []
        self.flushed = False
        self.lookup = {}

    def get(self, model, identity):
        existing = self.lookup.get((model, identity))
        if existing is not None:
            return existing
        for entity in reversed(self.added):
            if not isinstance(entity, model):
                continue
            entity_identity = (
                (entity.model_id, entity.model_version)
                if isinstance(entity, ModelVersion)
                else getattr(entity, "match_id", None)
                if isinstance(entity, Match)
                else getattr(entity, "source_record_id", None)
                if isinstance(entity, SourceRecord)
                else getattr(entity, "feature_set_id", None)
                if isinstance(entity, FeatureSet)
                else getattr(entity, "prediction_id", None)
                if isinstance(entity, Prediction)
                else getattr(entity, "result_observation_id", None)
            )
            if entity_identity == identity:
                return entity
        return None

    def scalar(self, statement):
        return None

    def scalars(self, statement):
        observations = [
            value
            for value in [*self.lookup.values(), *self.added]
            if isinstance(value, ResultObservation)
        ]
        return observations

    def add(self, entity):
        self.added.append(entity)

    def flush(self):
        self.flushed = True


def linked_pair(canonical_id):
    shared = {
        "canonical_match_id": str(canonical_id),
        "match_status": "matched",
        "league": "premier-league",
        "season": "2324",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "home_goals": 2,
        "away_goals": 1,
        "source_event_ts": "2024-05-12T15:00:00",
        "source_available_ts": "2024-05-13T00:00:00Z",
    }
    return [
        {**shared, "source": "fdco", "source_id": "fdco:1"},
        {**shared, "source": "openfootball", "source_id": "openfootball:1"},
    ]


def finality_source_record(match_id, *, event_time, available_at, full_time=(2, 1), fixture_status=None):
    source_record_id = uuid4()
    source_id = f"finality:{source_record_id}"
    raw_row = {
        "Date": event_time.date().isoformat(),
        "Time": event_time.strftime("%H:%M"),
        "HomeTeam": "Arsenal",
        "AwayTeam": "Chelsea",
        "FTHG": str(full_time[0]) if full_time[0] is not None else "",
        "FTAG": str(full_time[1]) if full_time[1] is not None else "",
    }
    if fixture_status is not None:
        raw_row["fixture_status"] = fixture_status
    snapshot_id = f"snapshot:{source_record_id}"
    snapshot_sha = "c" * 64
    evidence = build_source_row_evidence(
        source="football-data.co.uk",
        legacy_source_id=source_id,
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot_sha,
        source_repository=None,
        source_file_path="season.csv",
        filename="season.csv",
        row_locator={"type": "test-row", "value": str(source_record_id)},
        raw_row_content=raw_row,
        availability={"status": "verified", "basis": "verified_access", "available_at": available_at.isoformat()},
        logical_identity_unavailable_reason="fixture has no provider logical ID",
        adapter_enrichment={
            "team_identity": {
                "home": team_identity_evidence("Arsenal"),
                "away": team_identity_evidence("Chelsea"),
            }
        },
    )
    raw_reference = json.dumps({
        "source_snapshot_id": snapshot_id,
        "source_snapshot_sha256": snapshot_sha,
        "source_row_evidence": evidence,
    }, sort_keys=True)
    source = SourceRecord(
        source_record_id=source_record_id,
        source="football-data.co.uk",
        source_id=source_id,
        source_revision=1,
        match_id=match_id,
        source_event_ts=event_time,
        source_available_ts=available_at,
        availability_basis="verified_access",
        source_available_ref="access-proof",
        ingest_ts=available_at + timedelta(days=1),
        raw_reference=raw_reference,
    )
    return source


def test_ingestion_requires_verified_timezone_aware_event_time():
    canonical_id = uuid4()
    session = FakeSession()

    with pytest.raises(ValueError, match="missing verified event time"):
        persist_linked_records(session, linked_pair(canonical_id), {})

    with pytest.raises(ValueError, match="timezone-aware datetime"):
        persist_linked_records(
            session,
            linked_pair(canonical_id),
            {str(canonical_id): datetime(2024, 5, 12, 15, 0)},
        )

    assert session.added == []
    assert not session.flushed


def test_ingestion_requires_two_independent_sources_for_linked_group():
    canonical_id = uuid4()
    records = linked_pair(canonical_id)[:1]
    session = FakeSession()

    with pytest.raises(ValueError, match="two independent sources"):
        persist_linked_records(
            session,
            records,
            {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
        )

    assert session.added == []
    assert not session.flushed


def test_ingestion_rejects_duplicate_provider_identities_before_writing():
    canonical_id = uuid4()
    records = linked_pair(canonical_id)
    records.append(dict(records[0]))
    session = FakeSession()

    with pytest.raises(ValueError, match="duplicate source and source_id identities"):
        persist_linked_records(
            session,
            records,
            {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
        )

    assert session.added == []
    assert not session.flushed


def test_ingestion_persists_provider_updates_as_distinct_revisions():
    canonical_id = uuid4()
    records = linked_pair(canonical_id)
    first_revision = dict(records[0], source_revision=1)
    second_revision = dict(records[0], source_revision=2, home_goals=3)
    records = [first_revision, second_revision, records[1]]
    session = FakeSession()

    result = persist_linked_records(
        session,
        records,
        {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
    )

    source_records = [item for item in session.added if isinstance(item, SourceRecord)]
    observations = [item for item in session.added if isinstance(item, ResultObservation)]
    fdco_records = [item for item in source_records if item.source == "fdco"]
    fdco_observations = [item for item in observations if item.source_record_id in {
        record.source_record_id for record in fdco_records
    }]
    assert result["source_records_inserted"] == 3
    assert [record.source_revision for record in fdco_records] == [1, 2]
    assert len({record.source_record_id for record in fdco_records}) == 2
    assert len(fdco_observations) == 2
    assert len({item.result_observation_id for item in fdco_observations}) == 2


def test_ingestion_marks_existing_match_completed_when_result_arrives(monkeypatch):
    canonical_id = uuid4()
    event_times = {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)}
    scheduled_rows = linked_pair(canonical_id)
    for row in scheduled_rows:
        row["home_goals"] = None
        row["away_goals"] = None
    session = FakeSession()

    persist_linked_records(session, scheduled_rows, event_times)
    match = next(item for item in session.added if isinstance(item, Match))
    assert match.status == "scheduled"

    monkeypatch.setattr(
        "src.db.ingestion.SourceRecordRepository.find_identity",
        lambda repository, source, source_id, revision: next(
            (
                item
                for item in session.added
                if isinstance(item, SourceRecord)
                and item.source == source
                and item._source_id == source_id
                and item.source_revision == revision
            ),
            None,
        ),
    )

    persist_linked_records(session, linked_pair(canonical_id), event_times)

    assert match.status == "completed"


def test_ingestion_rejects_non_positive_source_revision_before_writing():
    canonical_id = uuid4()
    records = linked_pair(canonical_id)
    records[0]["source_revision"] = 0
    session = FakeSession()

    with pytest.raises(ValueError, match="source_revision must be a positive integer"):
        persist_linked_records(
            session,
            records,
            {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
        )

    assert session.added == []
    assert not session.flushed


def test_ingestion_rejects_changed_result_without_new_source_revision():
    canonical_id = uuid4()
    pair = linked_pair(canonical_id)
    record = pair[0]
    source_record_id = uuid5(NAMESPACE_URL, f"{record['source']}:{record['source_id']}:1")
    prior_observation = ResultObservation(
        result_observation_id=uuid4(),
        match_id=canonical_id,
        source_record_id=source_record_id,
        result_data={"home_goals": 2, "away_goals": 1},
        observed_at=datetime(2024, 5, 13, 0, 0, tzinfo=timezone.utc),
        observation_status="observed",
    )
    session = FakeSession()
    session.lookup[(ResultObservation, prior_observation.result_observation_id)] = prior_observation

    with pytest.raises(ValueError, match="provider updates require a new source_revision"):
        persist_linked_records(
            session,
            [dict(record, home_goals=3), pair[1]],
            {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
        )

    assert not any(isinstance(item, ResultObservation) for item in session.added)


def test_ingestion_rejects_changed_provenance_without_new_source_revision(monkeypatch):
    canonical_id = uuid4()
    pair = linked_pair(canonical_id)
    source_record_id = uuid5(NAMESPACE_URL, "fdco:fdco:1")
    existing_record = SourceRecord(
        source_record_id=source_record_id,
        source="fdco",
        source_id="fdco:1",
        source_revision=1,
        match_id=None,
        source_event_ts=None,
        source_available_ts=datetime(2024, 5, 13, 0, 0, tzinfo=timezone.utc),
        ingest_ts=datetime(2024, 5, 14, 0, 0, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        "src.db.ingestion.SourceRecordRepository.find_identity",
        lambda repository, source, source_id, revision: existing_record
        if (source, source_id, revision) == ("fdco", "fdco:1", 1)
        else None,
    )
    session = FakeSession()
    pair[0]["source_available_ts"] = "2024-05-14T00:00:00Z"

    with pytest.raises(ValueError, match="provider updates require a new source_revision"):
        persist_linked_records(
            session,
            pair,
            {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
        )

    assert existing_record.match_id is None
    assert not any(isinstance(item, SourceRecord) for item in session.added)


def test_team_normalization_only_reference_change_is_not_provider_update():
    base = {
        "source_row_evidence": {
            "snapshot": {"snapshot_id": "snap", "snapshot_sha256": "a" * 64},
            "row": {"raw_content": {"home": "Ipswich"}},
            "adapter_enrichment": {
                "team_identity": {
                    "source_name": "Ipswich",
                    "resolved_name": "Ipswich",
                    "resolution_status": "source_name_only",
                    "mapping_version": "team-aliases-v1",
                    "mapping_sha256": "b" * 64,
                },
                "other_enrichment": {"stable": True},
            },
        }
    }
    reconciled = json.loads(json.dumps(base))
    reconciled["source_row_evidence"]["adapter_enrichment"]["team_identity"].update({
        "resolved_name": "Ipswich Town",
        "resolution_status": "mapped_with_versioned_aliases",
        "mapping_version": "team-aliases-v2",
        "mapping_sha256": "c" * 64,
        "canonical_reconciliation": "current_alias_registry",
    })
    changed_row = json.loads(json.dumps(base))
    changed_row["source_row_evidence"]["row"]["raw_content"]["home"] = "Different"

    assert _reference_without_team_normalization(json.dumps(base)) == (
        _reference_without_team_normalization(json.dumps(reconciled))
    )
    assert _reference_without_team_normalization(json.dumps(base)) != (
        _reference_without_team_normalization(json.dumps(changed_row))
    )


def test_ingestion_persists_verified_match_and_source_provenance():
    canonical_id = uuid4()
    session = FakeSession()
    result = persist_linked_records(
        session,
        linked_pair(canonical_id),
        {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
    )

    matches = [entity for entity in session.added if isinstance(entity, Match)]
    source_records = [entity for entity in session.added if isinstance(entity, SourceRecord)]
    observations = [entity for entity in session.added if isinstance(entity, ResultObservation)]
    assert result == {
        "matches_inserted": 1,
        "source_records_inserted": 2,
        "source_records_linked": 0,
        "result_observations_inserted": 2,
        "canonical_schedules_updated": 0,
    }
    assert len(matches) == 1
    assert matches[0].event_time.tzinfo is timezone.utc
    assert len(source_records) == 2
    assert all(record.match_id == canonical_id for record in source_records)
    assert all(record.source_event_ts is None for record in source_records)
    assert all(record.source_available_ts.tzinfo is not None for record in source_records)
    assert len(observations) == 2
    assert all(observation.match_id == canonical_id for observation in observations)
    assert all(
        observation.result_data["home_goals"] == 2
        and observation.result_data["away_goals"] == 1
        and observation.result_data["result_finality"]["status"] == "unknown"
        for observation in observations
    )
    assert all(
        observation.source_record_id in {record.source_record_id for record in source_records}
        for observation in observations
    )
    assert session.flushed


def test_ingestion_marks_missing_goal_placeholders_as_scheduled():
    canonical_id = uuid4()
    records = linked_pair(canonical_id)
    for record in records:
        record["home_goals"] = float("nan")
        record["away_goals"] = float("nan")
    session = FakeSession()
    result = persist_linked_records(
        session,
        records,
        {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
    )

    matches = [entity for entity in session.added if isinstance(entity, Match)]
    assert result["matches_inserted"] == 1
    assert result["result_observations_inserted"] == 0
    assert len(matches) == 1
    assert matches[0].status == "scheduled"


def test_ingestion_persists_snapshot_availability_evidence_without_changing_identity():
    canonical_id = uuid4()
    records = linked_pair(canonical_id)
    snapshot_time = datetime(2024, 5, 13, 0, 0, tzinfo=timezone.utc)
    for row in records:
        row.update({
            "source_available_ts": snapshot_time.isoformat(),
            "source_published_ts": None,
            "first_observed_at": None,
            "snapshot_available_at": snapshot_time.isoformat(),
            "availability_basis": "snapshot",
            "source_available_ref": "commit-sha-exact",
            "source_snapshot_id": "github:openfootball/football.json:season/en.1.json@commit-sha-exact",
            "source_snapshot_sha256": "a" * 64,
            "raw_reference": (
                '{"source_snapshot_id":"github:openfootball/football.json:'
                'season/en.1.json@commit-sha-exact","source_event_date_raw":"2024-05-12"}'
            ),
        })
    session = FakeSession()

    persist_linked_records(
        session,
        records,
        {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
    )

    source_records = [item for item in session.added if isinstance(item, SourceRecord)]
    assert len(source_records) == 2
    assert [record.source_revision for record in source_records] == [1, 1]
    assert {record.source_id for record in source_records} == {"fdco:1", "openfootball:1"}
    assert all(record.availability_basis == "snapshot" for record in source_records)
    assert all(record.source_published_ts is None for record in source_records)
    assert all(record.first_observed_at is None for record in source_records)
    assert all(record.snapshot_available_at == snapshot_time for record in source_records)
    assert all(record.source_available_ts == snapshot_time for record in source_records)
    assert all(record.source_available_ref == "commit-sha-exact" for record in source_records)
    assert all("source_snapshot_id" in record.raw_reference for record in source_records)


def test_snapshot_row_evidence_persists_idempotently_without_changing_public_source_id(monkeypatch):
    canonical_id = uuid4()
    records = linked_pair(canonical_id)
    from src.db.repositories import SourceRecordRepository
    from src.source_evidence import build_source_row_evidence, canonical_content_sha256

    for index, record in enumerate(records):
        raw_content = {"home": "Arsenal", "away": "Chelsea"}
        source = record["source"]
        snapshot_id = f"snapshot-{source}"
        snapshot_sha256 = f"{index + 1:x}" * 64
        evidence = build_source_row_evidence(
            source=source,
            legacy_source_id=record["source_id"],
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository=None,
            source_file_path=None,
            filename=f"{source}.csv",
            row_locator={"type": "csv_data_record_index", "value": index},
            raw_row_content=raw_content,
            availability={"status": "unknown", "basis": None, "available_at": None},
            logical_identity_unavailable_reason="provider identifier not supplied",
        )
        record["source_snapshot_id"] = snapshot_id
        record["source_snapshot_sha256"] = snapshot_sha256
        record["raw_reference"] = json.dumps({"source_row_evidence": evidence}, sort_keys=True)
        assert evidence["row"]["content_sha256"] == canonical_content_sha256(raw_content)

    session = FakeSession()
    monkeypatch.setattr(
        "src.db.ingestion.SourceRecordRepository.find_identity",
        lambda repository, source, source_id, revision: next(
            (
                item
                for item in session.added
                if isinstance(item, SourceRecord)
                and item.source == source
                and item._source_id == source_id
                and item.source_revision == revision
            ),
            None,
        ),
    )
    event_times = {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)}
    persist_linked_records(session, records, event_times)
    source_records = [item for item in session.added if isinstance(item, SourceRecord)]
    first_storage_ids = [record._source_id for record in source_records]
    assert [record.source_id for record in source_records] == ["fdco:1", "openfootball:1"]
    assert all(record._source_id != record.source_id for record in source_records)
    retrieved = SourceRecordRepository(session).get(source_records[0].source_record_id)
    assert retrieved is source_records[0]
    assert json.loads(retrieved.raw_reference)["source_row_evidence"]["snapshot"]["snapshot_id"] == (
        records[0]["source_snapshot_id"]
    )

    persist_linked_records(session, records, event_times)

    assert [item for item in session.added if isinstance(item, SourceRecord)] == source_records
    assert [record._source_id for record in source_records] == first_storage_ids
    assert all(json.loads(record.raw_reference)["source_row_evidence"]["schema_version"] == "source-row-evidence-v1" for record in source_records)

    changed = dict(records[0])
    changed_reference = json.loads(changed["raw_reference"])
    changed_reference["source_row_evidence"]["adapter_enrichment"] = {"changed": True}
    changed["raw_reference"] = json.dumps(changed_reference, sort_keys=True)
    with pytest.raises(ValueError, match="is immutable"):
        persist_linked_records(session, [changed, records[1]], event_times)


def test_distinct_snapshot_evidence_uses_distinct_storage_identity():
    canonical_id = uuid4()
    records = linked_pair(canonical_id)
    from src.source_evidence import build_source_row_evidence

    for index, record in enumerate(records):
        snapshot_id = f"snapshot-{index}"
        snapshot_sha256 = f"{index + 1:x}" * 64
        evidence = build_source_row_evidence(
            source=record["source"],
            legacy_source_id=record["source_id"],
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository=None,
            source_file_path=None,
            filename=f"{record['source']}.csv",
            row_locator={"type": "record", "value": 0},
            raw_row_content={"home": "Arsenal", "away": "Chelsea", "score": 2},
            availability={"status": "unknown", "basis": None, "available_at": None},
            logical_identity_unavailable_reason="provider identifier not supplied",
        )
        record["source_snapshot_id"] = snapshot_id
        record["source_snapshot_sha256"] = snapshot_sha256
        record["raw_reference"] = json.dumps({"source_row_evidence": evidence}, sort_keys=True)

    session = FakeSession()
    persist_linked_records(
        session,
        records,
        {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
    )

    source_records = [item for item in session.added if isinstance(item, SourceRecord)]
    assert len(source_records) == 2
    assert len({record._source_id for record in source_records}) == 2


def test_same_legacy_row_ids_in_new_snapshots_persist_as_distinct_evidence():
    canonical_id = uuid4()
    first_snapshot = linked_pair(canonical_id)
    second_snapshot = linked_pair(canonical_id)
    from src.source_evidence import build_source_row_evidence

    for snapshot_number, records in enumerate((first_snapshot, second_snapshot), start=1):
        for index, record in enumerate(records):
            snapshot_id = f"snapshot-{snapshot_number}-{record['source']}"
            snapshot_sha256 = f"{snapshot_number:x}" * 63 + f"{index + 1:x}"
            evidence = build_source_row_evidence(
                source=record["source"],
                legacy_source_id=record["source_id"],
                snapshot_id=snapshot_id,
                snapshot_sha256=snapshot_sha256,
                source_repository=None,
                source_file_path=None,
                filename=f"{record['source']}.csv",
                row_locator={"type": "record", "value": 0},
                raw_row_content={"home": "Arsenal", "away": "Chelsea", "score": 2},
                availability={"status": "unknown", "basis": None, "available_at": None},
                logical_identity_unavailable_reason="provider identifier not supplied",
            )
            record["source_snapshot_id"] = snapshot_id
            record["source_snapshot_sha256"] = snapshot_sha256
            record["raw_reference"] = json.dumps({"source_row_evidence": evidence}, sort_keys=True)

    session = FakeSession()
    persist_linked_records(
        session,
        [*first_snapshot, *second_snapshot],
        {str(canonical_id): datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)},
    )

    source_records = [item for item in session.added if isinstance(item, SourceRecord)]
    observations = [item for item in session.added if isinstance(item, ResultObservation)]
    assert len(source_records) == 4
    assert len({record._source_id for record in source_records}) == 4
    assert len(observations) == 4


def test_legacy_source_record_identity_remains_readable():
    record = SourceRecord(
        source_record_id=uuid4(),
        source="fdco",
        source_id="legacy-file.csv:7",
        source_revision=1,
        ingest_ts=datetime(2024, 5, 14, tzinfo=timezone.utc),
        raw_reference=None,
    )

    assert record.source_id == "legacy-file.csv:7"
    assert record._source_id == "legacy-file.csv:7"


def test_result_observation_resolution_appends_without_mutating_prior_record():
    session = FakeSession()
    match_id = uuid4()
    prior_observation_id = uuid4()
    result_observation_id = uuid4()
    source_record_id = uuid4()
    observed_at = datetime(2024, 5, 13, 12, 0, tzinfo=timezone.utc)
    capture_started_at = datetime.now(timezone.utc)
    prior_observation = ResultObservation(
        result_observation_id=prior_observation_id,
        match_id=match_id,
        result_data={"home_goals": 1, "away_goals": 0},
        observed_at=datetime(2024, 5, 12, 16, 0, tzinfo=timezone.utc),
        observation_status="disputed",
        resolution_reason="Sources disagree",
    )
    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=observed_at,
            status="completed",
        ),
        (SourceRecord, source_record_id): SourceRecord(
            source_record_id=source_record_id,
            source="test-provider",
            source_id="test:1",
            source_revision=1,
            match_id=match_id,
            ingest_ts=observed_at,
        ),
        (ResultObservation, result_observation_id): None,
        (ResultObservation, prior_observation_id): prior_observation,
    }

    resolved = persist_result_observation(
        session,
        result_observation_id=result_observation_id,
        match_id=match_id,
        source_record_id=source_record_id,
        result_data={"home_goals": 2, "away_goals": 0},
        observed_at=observed_at,
        observation_status="resolved",
        supersedes_observation_id=prior_observation_id,
        resolution_reason="Official result correction",
        resolved_at=observed_at,
        resolved_by="reviewer-1",
    )

    assert resolved in session.added
    assert resolved.observation_status == "resolved"
    assert resolved.supersedes_observation_id == prior_observation_id
    assert resolved.source_record_id == source_record_id
    assert resolved.observed_at >= capture_started_at
    assert resolved.resolved_at == resolved.observed_at
    assert resolved.result_data["observation_time_evidence"]["basis"] == "application_capture_clock"
    assert resolved.result_data["timestamp_claims"]["caller_reported_observed_at_status"] == "unverified"
    assert prior_observation.observation_status == "disputed"
    assert prior_observation.result_data == {"home_goals": 1, "away_goals": 0}
    assert session.flushed


def test_result_observation_finality_is_derived_from_linked_full_time_row():
    session = FakeSession()
    match_id = uuid4()
    event_time = datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)
    available_at = event_time + timedelta(minutes=5)
    source = finality_source_record(
        match_id,
        event_time=event_time,
        available_at=available_at,
        full_time=(2, 0),
    )
    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=event_time,
            status="completed",
        ),
        (SourceRecord, source.source_record_id): source,
    }

    observation = persist_result_observation(
        session,
        result_observation_id=uuid4(),
        match_id=match_id,
        source_record_id=source.source_record_id,
        result_data={"home_goals": 2, "away_goals": 0},
        observed_at=available_at + timedelta(minutes=1),
        observation_status="observed",
    )

    finality = observation.result_data["result_finality"]
    assert observation.observation_status == "observed"
    assert finality["status"] == "final"
    assert finality["evidence_basis"] == "fdco_full_time_goal_fields"
    assert finality["source_record_id"] == str(source.source_record_id)


def test_result_observation_explicit_non_final_evidence_is_preserved():
    session = FakeSession()
    match_id = uuid4()
    event_time = datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)
    available_at = event_time + timedelta(minutes=5)
    source = finality_source_record(
        match_id,
        event_time=event_time,
        available_at=available_at,
        full_time=(None, None),
        fixture_status="in_progress",
    )
    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=event_time,
            status="scheduled",
        ),
        (SourceRecord, source.source_record_id): source,
    }
    non_final = explicit_non_final_result_evidence(
        source_record_id=source.source_record_id,
        raw_reference=source.raw_reference,
        evidence_basis="provider_fixture_status",
        evidence_fields=["fixture_status"],
    )

    observation = persist_result_observation(
        session,
        result_observation_id=uuid4(),
        match_id=match_id,
        source_record_id=source.source_record_id,
        result_data={"home_goals": 1, "away_goals": 0},
        observed_at=available_at + timedelta(minutes=1),
        observation_status="observed",
        result_finality=non_final,
    )

    assert observation.observation_status == "observed"
    assert observation.result_data["result_finality"]["status"] == "non_final"
    assert observation.result_data["result_finality"]["evidence_values"] == {"fixture_status": "in_progress"}


@pytest.mark.parametrize("fields", [None, "fixture_status", ("fixture_status",), [None], []])
def test_non_final_evidence_requires_a_list_of_field_names(fields: object) -> None:
    event_time = datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)
    source = finality_source_record(
        uuid4(),
        event_time=event_time,
        available_at=event_time + timedelta(minutes=5),
        fixture_status="in_progress",
    )
    with pytest.raises(ValueError, match="requires evidence_fields"):
        explicit_non_final_result_evidence(
            source_record_id=source.source_record_id,
            raw_reference=source.raw_reference,
            evidence_basis="provider_fixture_status",
            evidence_fields=fields,
        )


def test_result_observation_without_finality_proof_is_explicitly_unknown():
    session = FakeSession()
    match_id = uuid4()
    event_time = datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)
    source = SourceRecord(
        source_record_id=uuid4(),
        source="legacy-provider",
        source_id="legacy:1",
        source_revision=1,
        match_id=match_id,
        source_event_ts=event_time,
        ingest_ts=event_time + timedelta(hours=1),
    )
    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=event_time,
            status="completed",
        ),
        (SourceRecord, source.source_record_id): source,
    }

    observation = persist_result_observation(
        session,
        result_observation_id=uuid4(),
        match_id=match_id,
        source_record_id=source.source_record_id,
        result_data={"home_goals": 2, "away_goals": 0},
        observed_at=event_time + timedelta(minutes=10),
        observation_status="observed",
    )

    assert observation.result_data["result_finality"]["status"] == "unknown"
    assert observation.result_data["result_finality"]["reason"] == "versioned_source_row_evidence_missing"


@pytest.mark.parametrize(
    ("observed_at", "expected_error"),
    [
        (datetime(2024, 5, 12, 14, 59, tzinfo=timezone.utc), "observed_at cannot precede source_event_ts"),
        (datetime(2024, 5, 12, 15, 4, tzinfo=timezone.utc), "observed_at cannot precede source_available_ts"),
    ],
)
def test_result_observation_rejects_backdated_source_timestamps(observed_at, expected_error):
    session = FakeSession()
    match_id = uuid4()
    event_time = datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc)
    source = finality_source_record(
        match_id,
        event_time=event_time,
        available_at=event_time + timedelta(minutes=5),
        full_time=(2, 0),
    )
    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=event_time,
            status="completed",
        ),
        (SourceRecord, source.source_record_id): source,
    }

    with pytest.raises(ValueError, match=expected_error):
        persist_result_observation(
            session,
            result_observation_id=uuid4(),
            match_id=match_id,
            source_record_id=source.source_record_id,
            result_data={"home_goals": 2, "away_goals": 0},
            observed_at=observed_at,
            observation_status="observed",
        )
    assert session.added == []
    assert not session.flushed


def test_result_observation_rejects_source_from_a_different_match_before_writing():
    session = FakeSession()
    match_id = uuid4()
    source_record_id = uuid4()
    other_match_id = uuid4()
    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc),
            status="completed",
        ),
        (SourceRecord, source_record_id): SourceRecord(
            source_record_id=source_record_id,
            source="test-provider",
            source_id="test:1",
            source_revision=1,
            match_id=other_match_id,
            ingest_ts=datetime(2024, 5, 12, 16, 0, tzinfo=timezone.utc),
        ),
    }

    with pytest.raises(ValueError, match="same match"):
        persist_result_observation(
            session,
            result_observation_id=uuid4(),
            match_id=match_id,
            source_record_id=source_record_id,
            result_data={"home_goals": 1, "away_goals": 0},
            observed_at=datetime(2024, 5, 12, 16, 0, tzinfo=timezone.utc),
            observation_status="observed",
        )

    assert session.added == []
    assert not session.flushed


def test_result_observation_requires_resolution_metadata():
    session = FakeSession()
    match_id = uuid4()
    session.lookup[(Match, match_id)] = Match(
        match_id=match_id,
        sport="football",
        league="premier-league",
        season="2324",
        home_team="Arsenal",
        away_team="Chelsea",
        event_time=datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc),
        status="completed",
    )

    with pytest.raises(ValueError, match="resolution_reason"):
        persist_result_observation(
            session,
            result_observation_id=uuid4(),
            match_id=match_id,
            result_data={"home_goals": 1, "away_goals": 0},
            observed_at=datetime(2024, 5, 12, 16, 0, tzinfo=timezone.utc),
            observation_status="resolved",
        )

    assert session.added == []
    assert not session.flushed


def test_result_observation_rejects_naive_optional_resolved_at():
    session = FakeSession()
    match_id = uuid4()
    session.lookup[(Match, match_id)] = Match(
        match_id=match_id,
        sport="football",
        league="premier-league",
        season="2324",
        home_team="Arsenal",
        away_team="Chelsea",
        event_time=datetime(2024, 5, 12, 15, 0, tzinfo=timezone.utc),
        status="completed",
    )

    with pytest.raises(ValueError, match="resolved_at must be a timezone-aware datetime"):
        persist_result_observation(
            session,
            result_observation_id=uuid4(),
            match_id=match_id,
            result_data={"home_goals": 1, "away_goals": 0},
            observed_at=datetime(2024, 5, 12, 16, 0, tzinfo=timezone.utc),
            observation_status="observed",
            resolved_at=datetime(2024, 5, 12, 16, 0),
        )

    assert session.added == []
    assert not session.flushed


def test_event_time_csv_requires_an_explicit_timezone(tmp_path):
    event_times_path = tmp_path / "event_times.csv"
    event_times_path.write_text(
        "canonical_match_id,event_time\nmatch-1,2024-05-12T15:00:00+00:00\n",
        encoding="utf-8",
    )

    result = load_verified_event_times(event_times_path)

    assert type(result["match-1"]) is datetime
    assert result["match-1"].utcoffset().total_seconds() == 0

    event_times_path.write_text(
        "canonical_match_id,event_time\nmatch-1,2024-05-12T15:00:00\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must include a timezone offset"):
        load_verified_event_times(event_times_path)


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (",2024-05-12T15:00:00+00:00", "non-empty canonical_match_id"),
        ("match-1,", "must include a timezone offset"),
    ],
)
def test_verified_event_times_reject_missing_fields(tmp_path: Path, row: str, error: str) -> None:
    event_times_path = tmp_path / "event_times.csv"
    event_times_path.write_text(
        f"canonical_match_id,event_time\n{row}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=error):
        load_verified_event_times(event_times_path)


@pytest.mark.parametrize(
    ("availability", "error"),
    [
        (None, "unknown availability"),
        (datetime(2024, 5, 12, 14, 1, tzinfo=timezone.utc), "unavailable at prediction_cutoff"),
    ],
)
def test_feature_set_rejects_unknown_or_late_source_availability(availability, error):
    session = FakeSession()
    match_id = uuid4()
    source_record_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup[(SourceRecord, source_record_id)] = SourceRecord(
        source_record_id=source_record_id,
        source="test-provider",
        source_id="test:1",
        source_revision=1,
        source_available_ts=availability,
        ingest_ts=cutoff,
    )

    with pytest.raises(ValueError, match=error):
        persist_feature_set(
            session,
            feature_set_id=uuid4(),
            match_id=match_id,
            prediction_cutoff=cutoff,
            feature_version="v1",
            feature_generation_version="gen-1",
            source_data_reference={
                "snapshot_id": "snapshot-1",
                "source_record_ids": [str(source_record_id)],
            },
            schema_version="schema-1",
            feature_payload={"home_elo": 1500.0},
        )

    assert session.added == []
    assert not session.flushed


@pytest.mark.parametrize(
    ("basis", "first_observed", "raw_reference", "error"),
    [
        (None, None, None, "unverified or conflicting availability"),
        ("first_observed", datetime(2024, 5, 12, 13, 0, tzinfo=timezone.utc), None, "must equal first_observed_at"),
        (
            "snapshot",
            None,
            json.dumps({
                "source_snapshot_id": "snapshot-1",
                "source_snapshot_sha256": "a" * 64,
                "source_row_evidence": {"availability": {"status": "unknown"}},
            }),
            "conflicts with source-row evidence",
        ),
    ],
)
def test_strict_feature_persistence_rejects_unverified_source_timestamps(
    basis, first_observed, raw_reference, error
):
    session = FakeSession()
    source_record_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup[(SourceRecord, source_record_id)] = SourceRecord(
        source_record_id=source_record_id,
        source="test-provider",
        source_id="test:1",
        source_revision=1,
        source_available_ts=cutoff,
        first_observed_at=first_observed,
        snapshot_available_at=cutoff if basis == "snapshot" else None,
        availability_basis=basis,
        source_available_ref="access-proof",
        ingest_ts=cutoff,
        raw_reference=raw_reference,
    )

    with pytest.raises(ValueError, match=error):
        ingestion._validate_source_availability(
            session, [str(source_record_id)], cutoff, PredictionMode.STRICT_PRE_MATCH
        )


def test_legacy_openfootball_commit_is_unknown_for_feature_persistence():
    session = FakeSession()
    source_record_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup[(SourceRecord, source_record_id)] = SourceRecord(
        source_record_id=source_record_id,
        source="openfootball",
        source_id="season:0",
        source_revision=1,
        source_available_ts=cutoff,
        snapshot_available_at=cutoff,
        availability_basis="snapshot",
        source_available_ref="commit",
        ingest_ts=cutoff,
        raw_reference=json.dumps({
            "source_repository": "openfootball/football.json",
            "source_snapshot_id": "github:openfootball/football.json:season@commit",
            "snapshot_sha256": "a" * 64,
            "source_commit_sha": "commit",
        }),
    )
    reference = {
        "source_availability_evidence": [{
            "source_record_id": str(source_record_id),
            "availability_status": "unknown",
            "source_available_at": None,
        }],
        "target_match_metadata": {"fields": {}},
        "prior_match_metadata": [],
    }

    with pytest.raises(ValueError, match="unverified or conflicting availability"):
        ingestion._validate_source_availability(
            session, [str(source_record_id)], cutoff, PredictionMode.STRICT_PRE_MATCH
        )
    ingestion._validate_source_availability(
        session, [str(source_record_id)], cutoff,
        PredictionMode.RETROSPECTIVE_RESEARCH, reference,
    )

    match_id = uuid4()
    scheduled = cutoff + timedelta(hours=1)
    evidence = reference["source_availability_evidence"][0]
    evidence["snapshot_id"] = "github:openfootball/football.json:season@commit"
    evidence["snapshot_sha256"] = "a" * 64
    metadata = {
        "match_id": str(match_id),
        "fields": {"scheduled_event_time": {"value": scheduled.isoformat(), "evidence": []}},
    }
    identity = {
        "match_id": str(match_id),
        "prediction_mode": PredictionMode.RETROSPECTIVE_RESEARCH.value,
        "prediction_cutoff": cutoff.isoformat(),
        "scheduled_event_time_at_cutoff": scheduled.isoformat(),
        "target_match_metadata": metadata,
        "prior_match_metadata": [],
        "result_finality_evidence": [],
        "source_availability_evidence": reference["source_availability_evidence"],
        "source_record_ids": [str(source_record_id)],
        "result_observation_ids": [],
        "source_snapshot_ids": [evidence["snapshot_id"]],
    }
    selection_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    reference.update({
        **identity,
        "snapshot_ids": identity["source_snapshot_ids"],
        "snapshot_id": f"asof-selection-sha256:{selection_hash}",
    })
    ingestion._validate_complete_source_reference(
        session,
        source_data_reference=reference,
        match_id=match_id,
        prediction_cutoff=cutoff,
        prediction_mode=PredictionMode.RETROSPECTIVE_RESEARCH,
        scheduled_event_time_at_cutoff=scheduled,
    )


def test_feature_set_allows_source_availability_at_cutoff():
    session = FakeSession()
    match_id = uuid4()
    source_record_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup[(SourceRecord, source_record_id)] = SourceRecord(
        source_record_id=source_record_id,
        source="test-provider",
        source_id="test:1",
        source_revision=1,
        source_available_ts=cutoff,
        ingest_ts=cutoff,
    )

    feature_set = persist_feature_set(
        session,
        feature_set_id=uuid4(),
        match_id=match_id,
        prediction_cutoff=cutoff,
        feature_version="v1",
        feature_generation_version="gen-1",
        source_data_reference={
            "snapshot_id": "snapshot-1",
            "source_record_ids": [str(source_record_id)],
        },
        schema_version="schema-1",
        feature_payload={"home_elo": 1500.0},
    )

    assert feature_set.source_data_reference["source_record_ids"] == [str(source_record_id)]
    assert session.added == [feature_set]
    assert session.flushed


def test_prediction_batch_validates_feature_and_model_contracts():
    session = FakeSession()
    match_id = uuid4()
    feature_set_id = uuid4()
    model_id = uuid4()
    prediction_id = uuid4()
    source_record_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)

    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=cutoff,
            status="scheduled",
        ),
        (SourceRecord, source_record_id): SourceRecord(
            source_record_id=source_record_id,
            source="test-provider",
            source_id="test:1",
            source_revision=1,
            source_available_ts=datetime(2024, 5, 12, 13, 0, tzinfo=timezone.utc),
            ingest_ts=datetime(2024, 5, 12, 13, 5, tzinfo=timezone.utc),
        ),
    }

    batch_args = dict(
        match_id=match_id,
        feature_set_id=feature_set_id,
        feature_version="v1.0",
        feature_generation_version="gen-4",
        source_data_reference={"snapshot_id": "snapshot-42", "source_record_ids": [str(source_record_id)]},
        schema_version="schema-1",
        feature_payload={"home_elo": 1500.0},
        model_id=model_id,
        model_version="v3.4.1",
        model_type="xgboost",
        training_run_id=uuid4(),
        training_data_reference={"source": "training-run-72"},
        artifact_reference="s3://models/baseline-v3.json",
        configuration_reference={"objective": "binary:logistic"},
        evaluation_status="passed",
        prediction_id=prediction_id,
        prediction_cutoff=cutoff,
        predicted_at=datetime(2024, 5, 12, 14, 5, tzinfo=timezone.utc),
        prediction="over_2_5",
        probabilities={"over": 0.61, "under": 0.39},
        confidence=0.61,
        status="published",
    )
    feature_set, model_version, prediction = persist_prediction_batch(session, **batch_args)

    assert isinstance(feature_set, FeatureSet)
    assert isinstance(model_version, ModelVersion)
    assert isinstance(prediction, Prediction)
    assert prediction.match_id == match_id
    assert prediction.feature_set_id == feature_set_id
    assert prediction.model_id == model_id
    assert prediction.model_version == "v3.4.1"

    with pytest.raises(ValueError, match="feature_version"):
        persist_prediction_batch(
            session,
            **{**batch_args, "feature_version_model": "v2.0"},
        )

    session.lookup[(ModelVersion, (model_id, "v3.4.1"))] = model_version
    model_rows_before = sum(isinstance(item, ModelVersion) for item in session.added)
    _, reused_model_version, _ = persist_prediction_batch(
        session,
        **{**batch_args, "feature_set_id": uuid4(), "prediction_id": uuid4()},
    )
    assert reused_model_version is model_version
    assert sum(isinstance(item, ModelVersion) for item in session.added) == model_rows_before


def test_prediction_batch_passes_training_market_to_model_registration(monkeypatch):
    session = FakeSession()
    match_id = uuid4()
    session.lookup[(Match, match_id)] = Match(match_id=match_id, sport="football")
    market_identity = "a" * 64
    captured = {}
    monkeypatch.setattr(ingestion, "persist_feature_set", lambda *args, **kwargs: object())

    def capture_model(session, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after model registration")

    monkeypatch.setattr(ingestion, "persist_model_version", capture_model)
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError, match="stop after model registration"):
        persist_prediction_batch(
            session,
            match_id=match_id,
            feature_set_id=uuid4(),
            feature_version="v1",
            feature_generation_version="gen-1",
            source_data_reference={"source_record_ids": []},
            schema_version="schema-1",
            feature_payload={},
            model_id=uuid4(),
            model_version="v1",
            model_type="xgboost",
            training_run_id=uuid4(),
            training_data_reference={"market_identity_sha256": market_identity},
            artifact_reference="model.json",
            configuration_reference={},
            evaluation_status="unevaluated",
            prediction_id=uuid4(),
            prediction_cutoff=cutoff,
            predicted_at=cutoff,
            prediction="over_2_5",
            probabilities={"over": 0.6},
            confidence=0.6,
            status="generated",
        )
    assert captured["market_identity_sha256"] == market_identity


def test_direct_prediction_persistence_rejects_cross_match_feature_set():
    session = FakeSession()
    match_id = uuid4()
    other_match_id = uuid4()
    feature_set_id = uuid4()
    model_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup[(FeatureSet, feature_set_id)] = FeatureSet(
        feature_set_id=feature_set_id,
        match_id=other_match_id,
        prediction_cutoff=cutoff,
        feature_version="v1",
        feature_generation_version="gen-1",
        source_data_reference={"snapshot_id": "snapshot-1", "source_record_ids": []},
        schema_version="schema-1",
        feature_payload={},
    )
    session.lookup[(ModelVersion, (model_id, "v1"))] = ModelVersion(
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="v1",
        training_run_id=uuid4(),
        training_data_reference={},
        artifact_reference="model.json",
        evaluation_status="unevaluated",
    )

    with pytest.raises(ValueError, match="same match as the prediction"):
        persist_prediction(
            session,
            prediction_id=uuid4(),
            match_id=match_id,
            feature_set_id=feature_set_id,
            model_id=model_id,
            model_version="v1",
            feature_version="v1",
            prediction_cutoff=cutoff,
            predicted_at=cutoff,
            prediction="over_2_5",
            probabilities={"over_2_5": 0.6, "under_2_5": 0.4},
            confidence=0.6,
            status="generated",
        )

    assert session.added == []
    assert not session.flushed


def test_model_version_registration_reuses_identical_immutable_revision():
    session = FakeSession()
    model_id = uuid4()
    training_run_id = uuid4()
    model_version = ModelVersion(
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="features-v1",
        training_run_id=training_run_id,
        training_data_reference={"snapshot": "training-1"},
        artifact_reference="models/v1.json",
        configuration_reference={"objective": "binary:logistic"},
        evaluation_status="unevaluated",
        market_identity_status="unknown",
    )
    session.lookup[(ModelVersion, (model_id, "v1"))] = model_version

    result = persist_model_version(
        session,
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="features-v1",
        training_run_id=training_run_id,
        training_data_reference={"snapshot": "training-1"},
        artifact_reference="models/v1.json",
        configuration_reference={"objective": "binary:logistic"},
        evaluation_status="unevaluated",
    )

    assert result is model_version
    assert session.added == []
    assert not session.flushed


def test_model_version_registration_rejects_conflicting_revision_metadata():
    session = FakeSession()
    model_id = uuid4()
    model_version = ModelVersion(
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="features-v1",
        training_run_id=uuid4(),
        training_data_reference={"snapshot": "training-1"},
        artifact_reference="models/v1.json",
        configuration_reference={"objective": "binary:logistic"},
        evaluation_status="unevaluated",
    )
    session.lookup[(ModelVersion, (model_id, "v1"))] = model_version

    with pytest.raises(ValueError, match="is immutable"):
        persist_model_version(
            session,
            model_id=model_id,
            model_version="v1",
            model_type="xgboost",
            feature_version="features-v2",
            training_run_id=model_version.training_run_id,
            training_data_reference={"snapshot": "training-1"},
            artifact_reference="models/v1.json",
            configuration_reference={"objective": "binary:logistic"},
            evaluation_status="unevaluated",
        )

    assert session.added == []
    assert not session.flushed


def test_feature_set_identity_is_idempotent_but_immutable():
    session = FakeSession()
    feature_set_id = uuid4()
    match_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    source_reference = {"snapshot_id": "snapshot-1", "source_record_ids": []}
    feature_set = FeatureSet(
        feature_set_id=feature_set_id,
        match_id=match_id,
        prediction_cutoff=cutoff,
        feature_version="v1",
        feature_generation_version="gen-1",
        source_data_reference=source_reference,
        schema_version="schema-1",
        feature_payload={"home_elo": 1500.0},
    )
    session.lookup[(FeatureSet, feature_set_id)] = feature_set
    values = {
        "feature_set_id": feature_set_id,
        "match_id": match_id,
        "prediction_cutoff": cutoff,
        "feature_version": "v1",
        "feature_generation_version": "gen-1",
        "source_data_reference": source_reference,
        "schema_version": "schema-1",
        "feature_payload": {"home_elo": 1500.0},
    }

    assert persist_feature_set(session, **values) is feature_set
    with pytest.raises(ValueError, match="feature set .* is immutable"):
        persist_feature_set(session, **{**values, "feature_payload": {"home_elo": 1600.0}})
    assert session.added == []
    assert not session.flushed


def test_prediction_identity_is_idempotent_but_immutable():
    session = FakeSession()
    prediction_id = uuid4()
    match_id = uuid4()
    feature_set_id = uuid4()
    model_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    feature_set = FeatureSet(
        feature_set_id=feature_set_id,
        match_id=match_id,
        prediction_cutoff=cutoff,
        feature_version="v1",
        feature_generation_version="gen-1",
        source_data_reference={"snapshot_id": "snapshot-1", "source_record_ids": []},
        schema_version="schema-1",
        feature_payload={},
    )
    model_version = ModelVersion(
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="v1",
        training_run_id=uuid4(),
        training_data_reference={},
        artifact_reference="model.json",
        evaluation_status="unevaluated",
        market_identity_status="unknown",
    )
    prediction = Prediction(
        prediction_id=prediction_id,
        match_id=match_id,
        feature_set_id=feature_set_id,
        model_id=model_id,
        model_version="v1",
        feature_version="v1",
        prediction_cutoff=cutoff,
        predicted_at=cutoff,
        prediction="over_2_5",
        probabilities={"over_2_5": 0.6, "under_2_5": 0.4},
        confidence=0.6,
        status="generated",
        market_identity_status="unknown",
    )
    session.lookup.update({
        (FeatureSet, feature_set_id): feature_set,
        (ModelVersion, (model_id, "v1")): model_version,
        (Prediction, prediction_id): prediction,
    })
    values = {
        "prediction_id": prediction_id,
        "match_id": match_id,
        "feature_set_id": feature_set_id,
        "model_id": model_id,
        "model_version": "v1",
        "feature_version": "v1",
        "prediction_cutoff": cutoff,
        "predicted_at": cutoff,
        "prediction": "over_2_5",
        "probabilities": {"over_2_5": 0.6, "under_2_5": 0.4},
        "confidence": 0.6,
        "status": "generated",
    }

    assert persist_prediction(session, **values) is prediction
    with pytest.raises(ValueError, match="prediction .* is immutable"):
        persist_prediction(session, **{**values, "status": "superseded"})
    assert session.added == []
    assert not session.flushed


def test_direct_prediction_persistence_rejects_model_feature_version_mismatch():
    session = FakeSession()
    match_id = uuid4()
    feature_set_id = uuid4()
    model_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup[(FeatureSet, feature_set_id)] = FeatureSet(
        feature_set_id=feature_set_id,
        match_id=match_id,
        prediction_cutoff=cutoff,
        feature_version="v1",
        feature_generation_version="gen-1",
        source_data_reference={"snapshot_id": "snapshot-1", "source_record_ids": []},
        schema_version="schema-1",
        feature_payload={},
    )
    session.lookup[(ModelVersion, (model_id, "v1"))] = ModelVersion(
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="v2",
        training_run_id=uuid4(),
        training_data_reference={},
        artifact_reference="model.json",
        evaluation_status="unevaluated",
    )

    with pytest.raises(ValueError, match="referenced model version"):
        persist_prediction(
            session,
            prediction_id=uuid4(),
            match_id=match_id,
            feature_set_id=feature_set_id,
            model_id=model_id,
            model_version="v1",
            feature_version="v1",
            prediction_cutoff=cutoff,
            predicted_at=cutoff,
            prediction="over_2_5",
            probabilities={"over_2_5": 0.6, "under_2_5": 0.4},
            confidence=0.6,
            status="generated",
        )

    assert session.added == []
    assert not session.flushed


def test_direct_prediction_persistence_rejects_non_finite_confidence():
    session = FakeSession()
    match_id = uuid4()
    feature_set_id = uuid4()
    model_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup[(FeatureSet, feature_set_id)] = FeatureSet(
        feature_set_id=feature_set_id,
        match_id=match_id,
        prediction_cutoff=cutoff,
        feature_version="v1",
        feature_generation_version="gen-1",
        source_data_reference={"snapshot_id": "snapshot-1", "source_record_ids": []},
        schema_version="schema-1",
        feature_payload={},
    )
    session.lookup[(ModelVersion, (model_id, "v1"))] = ModelVersion(
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="v1",
        training_run_id=uuid4(),
        training_data_reference={},
        artifact_reference="model.json",
        evaluation_status="unevaluated",
    )

    with pytest.raises(ValueError, match="confidence must be between 0 and 1"):
        persist_prediction(
            session,
            prediction_id=uuid4(),
            match_id=match_id,
            feature_set_id=feature_set_id,
            model_id=model_id,
            model_version="v1",
            feature_version="v1",
            prediction_cutoff=cutoff,
            predicted_at=cutoff,
            prediction="over_2_5",
            probabilities={"over_2_5": 0.6, "under_2_5": 0.4},
            confidence=float("nan"),
            status="generated",
        )

    assert session.added == []
    assert not session.flushed


@pytest.mark.parametrize(
    ("availability", "error"),
    [
        (None, "unknown availability"),
        (datetime(2024, 5, 12, 14, 1, tzinfo=timezone.utc), "unavailable at prediction_cutoff"),
    ],
)
def test_prediction_batch_rejects_unproven_or_late_source_availability(availability, error):
    session = FakeSession()
    match_id = uuid4()
    source_record_id = uuid4()
    cutoff = datetime(2024, 5, 12, 14, 0, tzinfo=timezone.utc)
    session.lookup = {
        (Match, match_id): Match(
            match_id=match_id,
            sport="football",
            league="premier-league",
            season="2324",
            home_team="Arsenal",
            away_team="Chelsea",
            event_time=cutoff,
            status="scheduled",
        ),
        (SourceRecord, source_record_id): SourceRecord(
            source_record_id=source_record_id,
            source="test-provider",
            source_id="test:1",
            source_revision=1,
            source_available_ts=availability,
            ingest_ts=datetime(2024, 5, 12, 14, 5, tzinfo=timezone.utc),
        ),
    }

    with pytest.raises(ValueError, match=error):
        persist_prediction_batch(
            session,
            match_id=match_id,
            feature_set_id=uuid4(),
            feature_version="v1.0",
            feature_generation_version="gen-4",
            source_data_reference={"snapshot_id": "snapshot-42", "source_record_ids": [str(source_record_id)]},
            schema_version="schema-1",
            feature_payload={"home_elo": 1500.0},
            model_id=uuid4(),
            model_version="v3.4.1",
            model_type="xgboost",
            training_run_id=uuid4(),
            training_data_reference={"source": "training-run-72"},
            artifact_reference="s3://models/baseline-v3.json",
            configuration_reference=None,
            evaluation_status="passed",
            prediction_id=uuid4(),
            prediction_cutoff=cutoff,
            predicted_at=datetime(2024, 5, 12, 14, 6, tzinfo=timezone.utc),
            prediction="over_2_5",
            probabilities={"over": 0.61, "under": 0.39},
            confidence=0.61,
            status="published",
        )

    assert session.added == []
    assert not session.flushed