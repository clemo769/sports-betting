"""Focused review of the historical fixture ingestion producer.

Verifies the seven points of the Request-2 review:
1. ``schedule_enrichment`` is written at the TOP LEVEL of the evidence dict and is
   readable by ``source_record_metadata`` (per-record extraction), never nested
   inside ``adapter_enrichment``.
2. Availability stays UNKNOWN — never inferred from file mtime, download date or
   the current time (ingestion metadata is never source evidence).
3. Snapshot hash + provenance are recorded and the ``raw_reference`` round-trips
   through the evidence schema.
4. Team identities are normalized through the existing alias system.
5. Each fixture row produces exactly one immutable unlinked source record, and
   ``persist_linked_records`` accepts the rows as unlinked (no Match, no
   ResultObservation).
6. ``resolve_match_metadata`` on a produced (unknown-availability) record keeps the
   schedule fields unresolved under STRICT_PRE_MATCH — successful ingestion does
   NOT make records eligible for strict historical pre-match predictions.
7. Round-trip parity: the produced row's top-level ``schedule_enrichment`` shape
   extracts identically to the canonical fixture in
   ``test_match_metadata_schedule_revision.py``.
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from src.db import ingestion
from src.db.ingestion import persist_linked_records
from src.db.match_metadata import resolve_match_metadata, source_record_metadata
from src.db.models import Match, ResultObservation, SourceRecord
from src.features.temporal_contract import (
    resolve_source_available_at,
    validate_availability_eligibility,
)
from src.ingestion.fixture_producer import PARSER_VERSION, SOURCE, produce_fixture_records
from src.normalization.team_aliases import to_canonical
from src.source_evidence import is_evidence_dict, is_evidence_list
from src.temporal import PredictionMode


# A deterministic, resolvable fixture: 2023-08-05 15:00 venue-local London
# (BST) == 14:00 UTC. The filename convention ``<league>_<YY><YY>.csv`` yields
# season ``2223``.
FIXTURE_CSV_NAME = "premier-league_2223.csv"
FIXTURE_CSV_CONTENT = (
    "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG\n"
    "E0,05/08/2023,15:00,Man Utd,Man City,2,1\n"
)
VENUE_METADATA = {
    f"{FIXTURE_CSV_NAME}:0": {
        "venue_name": "Test Ground",
        "venue_country": "England",
        "venue_timezone": "Europe/London",
    }
}
EXPECTED_KICKOFF_UTC = datetime(2023, 8, 5, 14, 0, tzinfo=timezone.utc)


def write_fixture_csv(tmp_path: Path, *, content: str = FIXTURE_CSV_CONTENT, name: str = FIXTURE_CSV_NAME) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def produce_one(tmp_path: Path, *, content: str = FIXTURE_CSV_CONTENT) -> tuple[list[dict], Path]:
    csv_path = write_fixture_csv(tmp_path, content=content)
    records = produce_fixture_records(csv_path, venue_metadata=VENUE_METADATA)
    return records, csv_path


def raw_reference_evidence(record: dict) -> dict:
    reference = json.loads(record["raw_reference"])
    evidence = reference["source_row_evidence"]
    assert is_evidence_dict(evidence), "raw_reference must embed source_row_evidence"
    return evidence


# --- Fake session (reuses the contract exercised in tests/test_db_ingestion.py) ---


class FakeSession:
    """Minimal in-memory session mirroring tests/test_db_ingestion.py.

    ``get`` and ``scalar`` return None so ``persist_linked_records`` treats every
    source identity as new and inserts fresh SourceRecords (no Match).
    """

    def __init__(self):
        self.added = []
        self.flushed = False
        self.lookup = {}

    def get(self, model, identity):
        existing = self.lookup.get((model, identity))
        if existing is not None:
            return existing
        for entity in reversed(self.added):
            if isinstance(entity, model):
                entity_identity = getattr(entity, "result_observation_id", None)
                if entity_identity == identity:
                    return entity
        return None

    def scalar(self, statement):
        return None

    def scalars(self, statement):
        return [
            value for value in [*self.lookup.values(), *self.added]
            if isinstance(value, ResultObservation)
        ]

    def add(self, entity):
        self.added.append(entity)

    def flush(self):
        self.flushed = True


# --- 1. schedule_enrichment at TOP LEVEL, readable by source_record_metadata ---


def test_schedule_enrichment_written_at_top_level_and_readable(tmp_path):
    records, _ = produce_one(tmp_path)
    assert len(records) == 1
    record = records[0]

    evidence = raw_reference_evidence(record)
    # TOP LEVEL, NOT nested inside adapter_enrichment.
    assert "schedule_enrichment" in evidence
    assert "schedule_enrichment" not in evidence.get("adapter_enrichment", {})
    schedule = evidence["schedule_enrichment"]
    assert is_evidence_dict(schedule)
    assert schedule["availability_status"] == "unknown"
    assert re.fullmatch(r"[0-9a-f]{64}", schedule["content_hash"])
    assert is_evidence_list(schedule["values"])
    assert len(schedule["values"]) == 1
    revision_item = schedule["values"][0]
    assert revision_item["revision"] == records[0]["source_snapshot_id"]
    assert revision_item["kickoff_utc"] == EXPECTED_KICKOFF_UTC.isoformat()
    assert revision_item["home_team"] == "Man Utd"
    assert revision_item["away_team"] == "Man City"
    assert "actual_kickoff_utc" not in revision_item


def test_source_record_metadata_reads_produced_schedule_enrichment(tmp_path):
    records, _ = produce_one(tmp_path)
    session = FakeSession()
    persist_linked_records(session, records, {})
    source_record = next(item for item in session.added if isinstance(item, SourceRecord))

    values, evidence_ref = source_record_metadata(source_record, "unknown")

    # Per-record extraction: schedule_revision/scheduled_time come from the
    # TOP-LEVEL schedule_enrichment, exactly as the Request-1 parser extension reads.
    assert values["schedule_revision"] == (records[0]["source_snapshot_id"], "source_row_evidence")
    assert values["schedule_revision_status"] == ("source_row_evidence", "source_row_evidence")
    assert values["scheduled_time"] == (EXPECTED_KICKOFF_UTC, "source_row_evidence")
    assert values["original_scheduled_time"] == (EXPECTED_KICKOFF_UTC, "source_row_evidence")
    assert values["actual_event_time"] == (None, "unresolved")
    # schedule_available_at is evidence-only; the DB availability timestamp is None.
    assert evidence_ref["source_available_at"] is None


# --- 2. Availability stays unknown; never inferred from ingestion metadata ---


def test_availability_never_inferred_from_ingestion_metadata(tmp_path):
    records, _ = produce_one(tmp_path)
    assert len(records) == 1
    record = records[0]

    # The row contract carries no availability instant at all.
    assert record["availability_basis"] is None
    assert record["source_available_ts"] is None
    assert record["source_published_ts"] is None
    assert record["first_observed_at"] is None
    assert record["snapshot_available_at"] is None
    assert record["source_available_ref"] is None

    evidence = raw_reference_evidence(record)
    availability = evidence["availability"]
    assert is_evidence_dict(availability)
    assert availability["status"] == "unknown"
    assert availability["basis"] is None
    assert availability["available_at"] is None
    assert availability["snapshot_available_at"] is None
    assert availability["provider_published_at"] is None
    assert availability["available_ref"] is None
    # The interpretation must state that the file hash does not establish time.
    assert "hash does not establish availability time" in availability["interpretation"]

    # Even the schedule_enrichment availability_status is "unknown".
    assert evidence["schedule_enrichment"]["availability_status"] == "unknown"

    # And the authoritative resolver derives NO availability instant from these rows.
    assert (
        resolve_source_available_at(
            availability_basis=record["availability_basis"],
            source_available_ts=record["source_available_ts"],
            source_published_ts=record["source_published_ts"],
            first_observed_at=record["first_observed_at"],
            snapshot_available_at=record["snapshot_available_at"],
            snapshot_id=record["source_snapshot_id"],
            snapshot_sha256=record["source_snapshot_sha256"],
            source_record_id=str(uuid4()),
        )
        is None
    )


# --- 3. Snapshot hash + provenance recorded, raw_reference round-trips ---


def test_snapshot_hash_and_provenance_recorded(tmp_path):
    records, csv_path = produce_one(tmp_path)
    record = records[0]

    assert re.fullmatch(r"[0-9a-f]{64}", record["source_snapshot_sha256"])
    assert record["source_snapshot_id"].startswith("fdco:")
    assert f"sha256:{record['source_snapshot_sha256']}" in record["source_snapshot_id"]
    assert record["source"] == SOURCE
    assert record["parser_version"] == PARSER_VERSION
    assert record["original_filename"] == FIXTURE_CSV_NAME
    assert record["source_id"] == f"{FIXTURE_CSV_NAME}:0"
    assert record["source_revision"] == 1

    evidence = raw_reference_evidence(record)
    snapshot = evidence["snapshot"]
    assert is_evidence_dict(snapshot)
    assert snapshot["snapshot_id"] == record["source_snapshot_id"]
    assert snapshot["snapshot_sha256"] == record["source_snapshot_sha256"]
    assert snapshot["filename"] == FIXTURE_CSV_NAME

    identity = evidence["identity"]
    assert is_evidence_dict(identity)
    assert identity["provider_logical_record_status"] == "unavailable"
    assert "provider-issued match identifier" in identity["provider_logical_record_reason"]

    reference = json.loads(record["raw_reference"])
    assert reference["provider"] == SOURCE
    assert reference["source_snapshot_id"] == record["source_snapshot_id"]
    assert reference["source_snapshot_sha256"] == record["source_snapshot_sha256"]
    assert reference["original_filename"] == FIXTURE_CSV_NAME
    assert reference["row_index"] == 0
    assert reference["source_event_date_raw"] == "05/08/2023"
    assert reference["source_event_time_raw"] == "15:00"
    assert reference["venue_timezone"] == "Europe/London"
    assert reference["timezone_resolution_basis"] == "explicit_venue_timezone"
    assert reference["event_time_resolution_error"] is None
    assert is_evidence_dict(reference["source_row_evidence"])

    # persisted_snapshot_row_id validates the embedded schema on every row.
    from src.source_evidence import persisted_snapshot_row_id

    stored_id = persisted_snapshot_row_id(
        record["raw_reference"],
        source=record["source"],
        legacy_source_id=record["source_id"],
        snapshot_id=record["source_snapshot_id"],
        snapshot_sha256=record["source_snapshot_sha256"],
    )
    assert stored_id == evidence["identity"]["snapshot_scoped_row_id"]


# --- 4. Team identity normalized through the existing alias system ---


def test_team_identity_normalized_via_alias_system(tmp_path):
    records, _ = produce_one(tmp_path)
    record = records[0]
    evidence = raw_reference_evidence(record)

    adapter = evidence["adapter_enrichment"]
    assert is_evidence_dict(adapter)
    team_identity = adapter["team_identity"]
    assert is_evidence_dict(team_identity)
    home = team_identity["home"]
    away = team_identity["away"]
    assert is_evidence_dict(home) and is_evidence_dict(away)

    assert home["source_name"] == "Man Utd"
    assert home["resolved_name"] == to_canonical("Man Utd") == "Manchester United"
    assert home["resolution_status"] == "mapped_with_versioned_aliases"
    assert away["source_name"] == "Man City"
    assert away["resolved_name"] == to_canonical("Man City") == "Manchester City"
    assert away["resolution_status"] == "mapped_with_versioned_aliases"

    # The row-level canonical names are the aliases' canonical targets.
    assert record["home_team"] == "Manchester United"
    assert record["away_team"] == "Manchester City"


# --- 5. One immutable unlinked record per row; persist_linked_records accepts ---


def test_one_unlinked_record_per_row_and_persist_accepts(tmp_path):
    content = (
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG\n"
        "E0,05/08/2023,15:00,Man Utd,Man City,2,1\n"
        "E0,13/08/2023,16:30,Arsenal,Chelsea,1,1\n"
    )
    records, _ = produce_one(tmp_path, content=content)
    assert len(records) == 2
    for record in records:
        assert record["match_status"] == "unmatched"
        assert "canonical_match_id" not in record
        assert record["source_revision"] == 1

    session = FakeSession()
    result = persist_linked_records(session, records, {})

    source_records = [item for item in session.added if isinstance(item, SourceRecord)]
    matches = [item for item in session.added if isinstance(item, Match)]
    observations = [item for item in session.added if isinstance(item, ResultObservation)]

    # Every added entity is a SourceRecord; no Match, no ResultObservation.
    assert len(source_records) == 2
    assert len(matches) == 0
    assert len(observations) == 0
    assert all(record.match_id is None for record in source_records)
    assert all(record.source_revision == 1 for record in source_records)
    assert {record.source for record in source_records} == {SOURCE}
    assert session.flushed

    # The persistence contract reports only source records inserted.
    assert result["matches_inserted"] == 0
    assert result["source_records_inserted"] == 2
    assert result["source_records_linked"] == 0
    assert result["result_observations_inserted"] == 0

    # Immutability: re-persisting the same rows does not duplicate or mutate them.
    session2 = FakeSession()
    result2 = persist_linked_records(session2, records, {})
    assert result2["source_records_inserted"] == 2
    assert len([item for item in session2.added if isinstance(item, SourceRecord)]) == 2


# --- 6. Unknown availability keeps schedule fields unresolved under STRICT_PRE_MATCH ---


def test_unknown_availability_is_not_eligible_for_strict_pre_match(tmp_path):
    records, _ = produce_one(tmp_path)
    session = FakeSession()
    persist_linked_records(session, records, {})
    source_record = next(item for item in session.added if isinstance(item, SourceRecord))

    # The produced record has no authoritative availability instant.
    assert (
        resolve_source_available_at(
            availability_basis=source_record.availability_basis,
            source_available_ts=source_record.source_available_ts,
            source_published_ts=source_record.source_published_ts,
            first_observed_at=source_record.first_observed_at,
            snapshot_available_at=source_record.snapshot_available_at,
            snapshot_id=source_record.source_snapshot_id
            if hasattr(source_record, "source_snapshot_id")
            else None,
            snapshot_sha256=None,
            source_record_id=str(source_record.source_record_id),
        )
        is None
    )

    # STRICT_PRE_MATCH rejects a record with unknown availability outright.
    with pytest.raises(ValueError, match="STRICT_PRE_MATCH requires known verified source availability"):
        validate_availability_eligibility(
            prediction_mode=PredictionMode.STRICT_PRE_MATCH,
            prediction_cutoff=datetime(2023, 8, 1, tzinfo=timezone.utc),
            availability_basis=source_record.availability_basis,
            source_available_ts=source_record.source_available_ts,
            source_published_ts=source_record.source_published_ts,
            first_observed_at=source_record.first_observed_at,
            snapshot_available_at=source_record.snapshot_available_at,
            snapshot_id=None,
            snapshot_sha256=None,
            source_record_id=str(source_record.source_record_id),
        )

    # The resolver keeps every schedule field unresolved because no revision
    # can establish authoritative availability — this is the conservative
    # STRICT_PRE_MATCH behaviour the ingestion must preserve.
    result = resolve_match_metadata(
        uuid4(),
        [(source_record, "unknown")],
        prediction_cutoff=datetime(2023, 8, 1, tzinfo=timezone.utc),
    )
    assert result.field("scheduled_time").value is None
    assert result.field("scheduled_time").status == "unresolved"
    assert result.field("original_scheduled_time").value is None
    assert result.field("original_scheduled_time").status == "unresolved"
    assert result.field("schedule_revision").value is None
    assert result.field("schedule_revision").status == "unresolved"
    assert result.field("schedule_revision_status").value is None
    assert result.availability_status == "contains_unknown_availability"


# --- 7. Round-trip parity with the canonical Request-1 fixture ---


def test_produced_row_matches_canonical_fixture_contract(tmp_path):
    """The produced schedule_enrichment extracts exactly like the canonical one."""
    records, _ = produce_one(tmp_path)
    session = FakeSession()
    persist_linked_records(session, records, {})
    produced = next(item for item in session.added if isinstance(item, SourceRecord))

    produced_values, produced_evidence = source_record_metadata(produced, "unknown")

    # Same TOP-LEVEL shape the canonical test fixture builds:
    # {"availability_status", "content_hash", "values":[{revision, kickoff_utc,
    #   home_team, away_team}]}.
    produced_schedule = json.loads(produced.raw_reference)["source_row_evidence"]["schedule_enrichment"]
    assert set(produced_schedule.keys()) == {"availability_status", "content_hash", "values"}
    assert produced_schedule["availability_status"] == "unknown"
    assert len(produced_schedule["values"]) == 1
    assert set(produced_schedule["values"][0].keys()) == {
        "revision", "kickoff_utc", "home_team", "away_team",
    }

    # Per-record extraction retains the exact snapshot revision and UTC kickoff.
    expected_revision = records[0]["source_snapshot_id"]
    assert produced_values["schedule_revision"] == (expected_revision, "source_row_evidence")
    assert produced_values["scheduled_time"] == (EXPECTED_KICKOFF_UTC, "source_row_evidence")
    assert produced_values["scheduled_time"][0] == produced_values["original_scheduled_time"][0]

    # And the same conservative resolver outcome as the canonical fixture with
    # unknown availability: schedule fields unresolved under STRICT_PRE_MATCH.
    result = resolve_match_metadata(
        uuid4(),
        [(produced, "unknown")],
        prediction_cutoff=datetime(2023, 8, 1, tzinfo=timezone.utc),
    )
    assert result.field("scheduled_time").value is None
    assert result.field("schedule_revision").value is None
    assert result.field("original_scheduled_time").value is None
