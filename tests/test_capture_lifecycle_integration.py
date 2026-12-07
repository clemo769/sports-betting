"""Isolated PostgreSQL integration for source capture and strict feature persistence."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pandas as pd
import pytest
from sqlalchemy import delete, text

from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.capture_registry import persist_capture_run
from src.db.ingestion import persist_feature_set, persist_linked_records
from src.db.models import CaptureRun, FeatureSet, Match, ResultObservation, SourceRecord, SourceRegistryEntry
from src.db.result_finality import SOURCE_RESULT_FINALITY_CONTRACT_SCHEMA
from src.db.session import create_test_session_factory, session_scope
from src.features.feature_builder import build_as_of_features
from src.ingestion.fixture_producer import produce_fixture_records
from src.ingestion.source_registry import CaptureArtifact, CaptureOrchestrator, SourceRegistration, SourceRegistry
from src.linking.match_linker import link_matches
from src.models.artifact_storage import read_verified_bytes, write_immutable_bytes
from src.normalization.team_aliases import team_identity_evidence, to_canonical
from src.source_evidence import (
    build_source_row_evidence,
    canonical_content_sha256,
    canonical_json_bytes,
    persisted_snapshot_row_id,
)
from src.temporal import PredictionMode


TEST_DATABASE_NAME = "sports_predictions_test"


def _assert_test_database(session):
    database_name = session.execute(text("SELECT current_database()")).scalar_one()
    if database_name != TEST_DATABASE_NAME:
        raise AssertionError(f"Refusing capture integration write to {database_name!r}")


def _workflow_a_registration(run_tag, source_name, *, first_observed=True, synthetic=False):
    return SourceRegistration(
        source_key=f"{run_tag}.{source_name}",
        provider=source_name,
        sport="football",
        competitions=("premier-league",),
        data_types=("fixtures", "results"),
        adapter_entrypoint="tests.test_capture_lifecycle_integration.controlled_feed",
        reliability_class="synthetic-test-only" if synthetic else "controlled-test-source",
        provenance_class="synthetic-test-evidence" if synthetic else "controlled-integration-feed",
        availability_capabilities=(
            ("first_observed_at_capture",) if first_observed else ("capture_time_only",)
        ),
        capture_interval=None,
    )


def _workflow_a_artifact(source_name, *, run_tag, prior_event, target_event, variant=None, synthetic=False):
    rows = [
        {
            "fixture_key": "prior",
            "event_time": prior_event.isoformat(),
            "home_team": "Man Utd",
            "away_team": "Arsenal",
            "home_goals": 2,
            "away_goals": 1,
            "result_status": "final",
            "snapshot_variant": variant,
        },
        {
            "fixture_key": "target",
            "event_time": target_event.isoformat(),
            "home_team": "Manchester United",
            "away_team": "Newcastle United",
            "home_goals": None,
            "away_goals": None,
            "result_status": "scheduled",
            "snapshot_variant": variant,
        },
    ]
    content = canonical_json_bytes({"source": source_name, "run_tag": run_tag, "records": rows})
    snapshot_sha256 = hashlib.sha256(content).hexdigest()
    snapshot_id = f"{source_name}:sha256:{snapshot_sha256}"
    records = []
    source_record_ids = []
    for row_index, row in enumerate(rows):
        source_id = f"{source_name}:{run_tag}:{row['fixture_key']}"
        event_time = datetime.fromisoformat(row["event_time"])
        home_identity = team_identity_evidence(row["home_team"], strip_fc_suffix=True)
        away_identity = team_identity_evidence(row["away_team"], strip_fc_suffix=True)
        finality_contract = {
            "schema_version": SOURCE_RESULT_FINALITY_CONTRACT_SCHEMA,
            "status_field": "result_status",
            "final_value": "final",
            "home_score_field": "home_goals",
            "away_score_field": "away_goals",
            "evidence_basis": "controlled_test_feed_score_fields",
        }
        source_row_evidence = build_source_row_evidence(
            source=source_name,
            legacy_source_id=source_id,
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository=None,
            source_file_path=None,
            filename=f"{source_name}.json",
            row_locator={"type": "records_array_index", "value": row_index},
            raw_row_content=row,
            availability={
                "status": "unknown",
                "basis": None,
                "available_at": None,
                "snapshot_available_at": None,
                "provider_published_at": None,
                "available_ref": None,
                "interpretation": "controlled test feed has no provider publication claim",
            },
            logical_identity_unavailable_reason="controlled test feed supplies no provider logical ID",
            adapter_enrichment={
                "team_identity": {"home": home_identity, "away": away_identity},
                "result_finality_contract": finality_contract,
            },
        )
        schedule_values = [{
            "revision": 1,
            "kickoff_utc": event_time.isoformat(),
            "home_team": row["home_team"],
            "away_team": row["away_team"],
        }]
        source_row_evidence["schedule_enrichment"] = {
            "availability_status": "unknown",
            "content_hash": canonical_content_sha256(schedule_values),
            "values": schedule_values,
        }
        raw_reference = json.dumps({
            "provider": source_name,
            "source_snapshot_id": snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "source_event_date_raw": event_time.date().isoformat(),
            "source_event_time_raw": event_time.time().isoformat(),
            "venue_name": "Controlled test venue",
            "venue_country": "England",
            "venue_timezone": "UTC",
            "timezone_resolution_basis": "controlled test source supplied UTC",
            "source_row_evidence": source_row_evidence,
        }, sort_keys=True, separators=(",", ":"))
        record = {
            "league": "premier-league",
            "season": "workflow-a-test-season",
            "match_date_utc": event_time.isoformat(),
            "home_team": to_canonical(row["home_team"]),
            "away_team": to_canonical(row["away_team"]),
            "home_goals": row["home_goals"],
            "away_goals": row["away_goals"],
            "match_status": "unmatched",
            "canonical_match_id": None,
            "match_confidence": 0.0,
            "matching_reason": "awaiting_cross-source_link",
            "source": source_name,
            "source_id": source_id,
            "source_revision": 1,
            "source_event_ts": event_time.isoformat(),
            "source_available_ts": None,
            "source_published_ts": None,
            "first_observed_at": None,
            "snapshot_available_at": None,
            "availability_basis": None,
            "source_available_ref": None,
            "source_snapshot_id": snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "original_filename": f"{source_name}.json",
            "parser_version": "workflow-a-controlled-test-feed-v1",
            "raw_reference": raw_reference,
            "fixture_key": row["fixture_key"],
            "result_finality": {
                "status": "final" if row["result_status"] == "final" else "unknown",
                "evidence_basis": finality_contract["evidence_basis"],
                "evidence_fields": ["result_status", "home_goals", "away_goals"],
            },
        }
        records.append(record)
        stored_source_id = persisted_snapshot_row_id(
            raw_reference,
            source=source_name,
            legacy_source_id=source_id,
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
        )
        source_record_ids.append(str(uuid5(NAMESPACE_URL, f"{source_name}:{stored_source_id}:1")))

    return CaptureArtifact(
        content=content,
        metadata={"controlled_test_feed": True, "synthetic_test_fixture": synthetic},
        records=tuple(records),
        lineage={"source_record_ids": tuple(source_record_ids)},
    )


@pytest.mark.skipif(not __import__("os").environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL is not configured")
def test_capture_to_registry_source_record_and_run_persistence(tmp_path):
    source_key = "integration.fdco.capture-test"
    registration = SourceRegistration(
        source_key=source_key,
        provider="football-data.co.uk",
        sport="football",
        competitions=("premier-league",),
        data_types=("fixtures", "results"),
        adapter_entrypoint="src.ingestion.fixture_producer.produce_fixture_records",
        reliability_class="synthetic-test-only",
        provenance_class="synthetic-unknown-publication",
        availability_capabilities=("capture_time_only",),
        capture_interval=None,
    )
    source_path = tmp_path / "premier-league_2324.csv"
    source_path.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG\nE0,11/08/2023,15:00,Burnley,Man City,0,3\n",
        encoding="utf-8",
    )
    records = tuple(produce_fixture_records(source_path))
    content = source_path.read_bytes()
    now = datetime.now(timezone.utc)
    orchestrator = CaptureOrchestrator(
        SourceRegistry((registration,)),
        tmp_path / "evidence",
        {source_key: lambda: CaptureArtifact(content, {"synthetic_test_fixture": True}, records)},
    )
    captured = {}

    def persist(source, result, source_records):
        manifest = json.loads(result.manifest_path.read_bytes())
        with session_scope(os.environ["TEST_DATABASE_URL"]) as session:
            _assert_test_database(session)
            persisted = persist_capture_run(
                session,
                registration=source,
                result=result,
                records=source_records,
                manifest=manifest,
            )
            captured["capture_id"] = persisted.capture_id
            captured["source_record_ids"] = list(persisted.source_record_ids)

    orchestrator.persist = persist
    result = orchestrator.run_source(source_key, now=now)
    assert result.status == "succeeded"
    assert len(captured["source_record_ids"]) == 1

    factory = create_test_session_factory()
    with factory() as session:
        _assert_test_database(session)
        stored_run = session.get(CaptureRun, captured["capture_id"])
        assert stored_run is not None
        assert stored_run.status == "succeeded"
        assert stored_run.source_record_ids == captured["source_record_ids"]
        stored_source = session.get(SourceRecord, captured["source_record_ids"][0])
        assert stored_source is not None
        assert stored_source.source_available_ts is None
        assert stored_source.ingest_ts is not None
        assert session.get(SourceRegistryEntry, source_key) is not None

    with factory.begin() as session:
        _assert_test_database(session)
        session.execute(delete(CaptureRun).where(CaptureRun.capture_id == captured["capture_id"]))
        session.execute(delete(SourceRecord).where(SourceRecord.source_record_id.in_(captured["source_record_ids"])))
        session.execute(delete(SourceRegistryEntry).where(SourceRegistryEntry.source_key == source_key))


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL is not configured")
def test_workflow_a_capture_link_strict_asof_and_feature_persistence(monkeypatch, tmp_path):
    import src.ingestion.source_registry as source_registry_module

    monkeypatch.chdir(tmp_path)
    run_tag = uuid4().hex
    base_time = datetime.now(timezone.utc).replace(microsecond=0)
    prior_event = base_time - timedelta(days=2)
    target_event = base_time + timedelta(days=14)
    provider_names = tuple(
        f"workflow-a-{role}-{run_tag[:8]}"
        for role in ("control-a", "control-b", "unknown-availability", "synthetic", "post-cutoff")
    )
    synthetic_source = provider_names[3]
    unknown_source = provider_names[2]
    late_source = provider_names[4]
    registrations = tuple(
        _workflow_a_registration(
            run_tag,
            source_name,
            first_observed=source_name != unknown_source,
            synthetic=source_name == synthetic_source,
        )
        for source_name in provider_names
    )
    registration_by_provider = {item.provider: item for item in registrations}

    def artifact_for(source_name, *, variant=None):
        return _workflow_a_artifact(
            source_name,
            run_tag=run_tag,
            prior_event=prior_event,
            target_event=target_event,
            variant=variant,
            synthetic=source_name == synthetic_source,
        )

    artifacts = {name: artifact_for(name) for name in provider_names}
    records_by_provider = {}
    capture_results = {}
    capture_ids = iter(
        uuid5(NAMESPACE_URL, f"{run_tag}:capture:{index}")
        for index in range(1, len(provider_names) + 2)
    )
    monkeypatch.setattr(source_registry_module, "uuid4", lambda: next(capture_ids))

    def persist_capture(registration, result, records):
        manifest = json.loads(result.manifest_path.read_bytes())
        with session_scope(os.environ["TEST_DATABASE_URL"]) as session:
            _assert_test_database(session)
            persisted = persist_capture_run(
                session,
                registration=registration,
                result=result,
                records=records,
                manifest=manifest,
            )
            capture_results[registration.provider] = result
            records_by_provider[registration.provider] = tuple(records)
            assert persisted.source_record_ids == sorted(persisted.source_record_ids)

    orchestrator = CaptureOrchestrator(
        SourceRegistry(registrations),
        tmp_path / "capture-evidence",
        {
            registration.source_key: (lambda name=registration.provider: artifacts[name])
            for registration in registrations
        },
        persist=persist_capture,
    )

    try:
        for source_name in provider_names[:-1]:
            result = orchestrator.run_source(
                registration_by_provider[source_name].source_key,
                now=base_time,
            )
            assert result.status == "succeeded"
            assert orchestrator.verify(result)["snapshot_sha256"] == result.snapshot_sha256

        def link_and_persist(records):
            linked = link_matches(pd.DataFrame([dict(row) for row in records]))
            assert set(linked["match_status"]) == {"matched"}
            canonical_by_fixture = {}
            event_times = {}
            for row in linked.to_dict(orient="records"):
                fixture_key = row["fixture_key"]
                canonical_id = str(row["canonical_match_id"])
                prior_id = canonical_by_fixture.setdefault(fixture_key, canonical_id)
                assert prior_id == canonical_id
                event_times[canonical_id] = pd.Timestamp(row["match_date_utc"]).to_pydatetime()
            with session_scope(os.environ["TEST_DATABASE_URL"]) as session:
                _assert_test_database(session)
                counts = persist_linked_records(session, linked.to_dict(orient="records"), event_times)
            return canonical_by_fixture, counts

        initial_records = [
            row
            for source_name in provider_names[:-1]
            for row in records_by_provider[source_name]
        ]
        canonical_by_fixture, inserted = link_and_persist(initial_records)
        assert inserted["matches_inserted"] == 2
        assert inserted["source_records_inserted"] == 0
        assert inserted["source_records_linked"] == len(initial_records)
        assert inserted["result_observations_inserted"] == 4
        target_match_id = UUID(canonical_by_fixture["target"])
        prior_match_id = UUID(canonical_by_fixture["prior"])
        cutoff = datetime.now(timezone.utc)
        assert cutoff < target_event

        late_result = orchestrator.run_source(
            registration_by_provider[late_source].source_key
        )
        assert late_result.status == "succeeded"
        assert late_result.capture_observed_at > cutoff
        assert orchestrator.verify(late_result)["snapshot_sha256"] == late_result.snapshot_sha256
        all_records = [*initial_records, *records_by_provider[late_source]]
        later_canonical_by_fixture, later_counts = link_and_persist(all_records)
        assert later_canonical_by_fixture == canonical_by_fixture
        assert later_counts["matches_inserted"] == 0
        assert later_counts["source_records_inserted"] == 0
        assert later_counts["source_records_linked"] == 2

        source_record_ids_by_provider = {
            source_name: {
                row["fixture_key"]: uuid5(
                    NAMESPACE_URL,
                    f"{row['source']}:{persisted_snapshot_row_id(
                        row['raw_reference'],
                        source=row['source'],
                        legacy_source_id=row['source_id'],
                        snapshot_id=row['source_snapshot_id'],
                        snapshot_sha256=row['source_snapshot_sha256'],
                    )}:{row['source_revision']}",
                )
                for row in records_by_provider[source_name]
            }
            for source_name in [*provider_names[:-1], late_source]
        }

        feature_set_id = uuid5(NAMESPACE_URL, f"{run_tag}:feature:{target_match_id}")
        feature_version = "workflow-a-feature-v1"
        schema_version = "workflow-a-schema-v1"
        generation_version = "workflow-a-builder-v1"
        with session_scope(os.environ["TEST_DATABASE_URL"]) as session:
            _assert_test_database(session)
            target = session.get(Match, target_match_id)
            assert target is not None
            selector = AsOfSelectionService(AsOfSelectionRepository(session))
            selection = selector.select(
                target,
                prediction_cutoff=cutoff,
                prediction_mode=PredictionMode.STRICT_PRE_MATCH,
            )
            excluded_by_id = {item.record_id: item.reason for item in selection.excluded_source_records}
            for fixture_key in ("prior", "target"):
                assert excluded_by_id[source_record_ids_by_provider[unknown_source][fixture_key]] == "unknown_source_availability"
                assert excluded_by_id[source_record_ids_by_provider[synthetic_source][fixture_key]] == "synthetic_source_evidence"
                assert excluded_by_id[source_record_ids_by_provider[late_source][fixture_key]] == "source_available_after_cutoff"

            features = build_as_of_features(
                [target],
                as_of_selector=selector,
                prediction_cutoffs={target_match_id: cutoff},
                prediction_mode=PredictionMode.STRICT_PRE_MATCH,
                feature_version=feature_version,
                schema_version=schema_version,
                feature_generation_version=generation_version,
            )
            row = features.iloc[0]
            assert row["home_elo"] == pytest.approx(1510.0)
            assert row["away_elo"] == pytest.approx(1500.0)
            assert pd.isna(row["home_form_last3"])
            feature_payload = {
                name: None if pd.isna(row[name]) else float(row[name])
                for name in ("home_elo", "away_elo", "home_form_last3", "away_form_last3")
            }
            source_reference = json.loads(row["source_data_reference_json"])
            expected_prior_sources = {
                source_record_ids_by_provider[provider]["prior"]
                for provider in provider_names[:2]
            }
            assert set(source_reference["source_record_ids"]) == {str(value) for value in expected_prior_sources}
            availability_refs = source_reference["source_availability_evidence"]
            assert {item["capture_evidence"]["capture_id"] for item in availability_refs} == {
                capture_results[provider_names[0]].capture_id,
                capture_results[provider_names[1]].capture_id,
            }
            assert all(item["availability_status"] == "verified" for item in availability_refs)
            assert all(
                datetime.fromisoformat(item["source_available_at"]) <= cutoff
                for item in availability_refs
            )
            assert all(
                item["capture_evidence"]["manifest_sha256"]
                for item in availability_refs
            )

            persist_feature_set(
                session,
                feature_set_id=feature_set_id,
                match_id=target_match_id,
                prediction_cutoff=cutoff,
                feature_version=feature_version,
                feature_generation_version=generation_version,
                source_data_reference=source_reference,
                schema_version=schema_version,
                feature_payload=feature_payload,
                prediction_mode=PredictionMode.STRICT_PRE_MATCH,
                scheduled_event_time_at_cutoff=target.event_time,
            )

        with create_test_session_factory()() as session:
            _assert_test_database(session)
            stored = session.get(FeatureSet, feature_set_id)
            assert stored is not None
            assert stored.match_id == target_match_id
            assert stored.prediction_mode == PredictionMode.STRICT_PRE_MATCH.value
            assert stored.prediction_cutoff == cutoff
            assert stored.scheduled_event_time_at_cutoff == target_event
            assert stored.feature_version == feature_version
            assert stored.feature_generation_version == generation_version
            assert stored.schema_version == schema_version
            assert stored.feature_payload == feature_payload
            assert stored.source_data_reference["source_record_ids"] == source_reference["source_record_ids"]

            target_metadata = stored.source_data_reference["target_match_metadata"]
            target_evidence = [
                evidence
                for field in target_metadata["fields"].values()
                for evidence in field["evidence"]
                if evidence.get("capture_evidence")
            ]
            assert {item["capture_evidence"]["capture_id"] for item in target_evidence} == {
                capture_results[provider_names[0]].capture_id,
                capture_results[provider_names[1]].capture_id,
            }

        valid_record = records_by_provider[provider_names[0]][0]
        mutated = dict(valid_record)
        mutated_reference = json.loads(mutated["raw_reference"])
        mutated_reference["mutation_probe"] = "same source revision cannot be rewritten"
        mutated["raw_reference"] = json.dumps(mutated_reference, sort_keys=True, separators=(",", ":"))
        mutated["match_status"] = "unmatched"
        mutated["canonical_match_id"] = None
        with pytest.raises(ValueError, match="immutable.*new source_revision"):
            with session_scope(os.environ["TEST_DATABASE_URL"]) as session:
                _assert_test_database(session)
                persist_linked_records(session, [mutated], {})

        original_capture = capture_results[provider_names[0]]
        original_manifest = orchestrator.verify(original_capture)
        snapshot_path = Path(original_manifest["snapshot_path"])
        original_snapshot = snapshot_path.read_bytes()
        altered_snapshot = tmp_path / "altered-snapshot.bin"
        altered_snapshot.write_bytes(original_snapshot + b"tampered")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            read_verified_bytes(altered_snapshot, original_capture.snapshot_sha256)
        with pytest.raises(FileExistsError, match="refusing to replace immutable artifact"):
            write_immutable_bytes(snapshot_path, original_snapshot + b"tampered")
        assert snapshot_path.read_bytes() == original_snapshot

        revision_artifact = artifact_for(provider_names[0], variant="new-captured-snapshot")
        artifacts[provider_names[0]] = revision_artifact
        revision_capture = orchestrator.run_source(
            registration_by_provider[provider_names[0]].source_key,
            now=datetime.now(timezone.utc),
        )
        assert revision_capture.status == "succeeded"
        assert revision_capture.capture_id != original_capture.capture_id
        assert revision_capture.snapshot_sha256 != original_capture.snapshot_sha256
        revision_manifest = orchestrator.verify(revision_capture)
        assert revision_manifest["previous_capture_id"] == original_capture.capture_id
        revised_source_ids = {
            uuid5(
                NAMESPACE_URL,
                f"{record['source']}:{persisted_snapshot_row_id(
                    record['raw_reference'],
                    source=record['source'],
                    legacy_source_id=record['source_id'],
                    snapshot_id=record['source_snapshot_id'],
                    snapshot_sha256=record['source_snapshot_sha256'],
                )}:{record['source_revision']}",
            )
            for record in records_by_provider[provider_names[0]]
        }
        original_source_ids = set(source_record_ids_by_provider[provider_names[0]].values())
        assert revised_source_ids.isdisjoint(original_source_ids)
        with create_test_session_factory()() as session:
            _assert_test_database(session)
            assert all(session.get(SourceRecord, record_id) is not None for record_id in original_source_ids)
            assert all(session.get(SourceRecord, record_id) is not None for record_id in revised_source_ids)

    finally:
        with session_scope(os.environ["TEST_DATABASE_URL"]) as session:
            _assert_test_database(session)
            if "feature_set_id" in locals():
                session.execute(delete(FeatureSet).where(FeatureSet.feature_set_id == feature_set_id))
            match_ids = [
                UUID(value)
                for value in (canonical_by_fixture.values() if "canonical_by_fixture" in locals() else ())
            ]
            if match_ids:
                session.execute(delete(ResultObservation).where(ResultObservation.match_id.in_(match_ids)))
            session.execute(delete(SourceRecord).where(SourceRecord.source.in_(provider_names)))
            if match_ids:
                session.execute(delete(Match).where(Match.match_id.in_(match_ids)))
            session.execute(delete(CaptureRun).where(
                CaptureRun.source_key.in_([item.source_key for item in registrations])
            ))
            session.execute(delete(SourceRegistryEntry).where(
                SourceRegistryEntry.source_key.in_([item.source_key for item in registrations])
            ))