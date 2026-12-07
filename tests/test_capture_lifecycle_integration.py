"""Isolated PostgreSQL integration for source capture persistence."""
from datetime import datetime, timezone
import json
import os

import pytest
from sqlalchemy import delete, text

from src.db.capture_registry import persist_capture_run
from src.db.models import CaptureRun, SourceRecord, SourceRegistryEntry
from src.db.session import create_test_session_factory, session_scope
from src.ingestion.fixture_producer import produce_fixture_records
from src.ingestion.source_registry import CaptureArtifact, CaptureOrchestrator, SourceRegistration, SourceRegistry


TEST_DATABASE_NAME = "sports_predictions_test"


def _assert_test_database(session):
    database_name = session.execute(text("SELECT current_database()")).scalar_one()
    if database_name != TEST_DATABASE_NAME:
        raise AssertionError(f"Refusing capture integration write to {database_name!r}")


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