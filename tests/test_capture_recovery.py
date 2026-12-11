"""Focused tests for replaying captured evidence without re-downloading it."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from scripts.fetch_openfootball import _request_with_retry
from scripts.manage_sources import _recover_fdco_capture
from src.db.models import CaptureRun, Match, ResultObservation, SourceRecord, SourceRegistryEntry
from src.db.session import create_test_session_factory
from src.ingestion.fixture_producer import produce_fixture_records
from src.ingestion.registered_adapters import (
    fdco_records_from_snapshot,
    source_record_id,
)
from src.ingestion.source_registry import (
    CaptureArtifact,
    CaptureOrchestrator,
    CaptureResult,
    SourceRegistration,
    attach_capture_evidence,
    default_source_registry,
)


TEST_DATABASE_NAME = "sports_predictions_test"
SEASON = "2026-27"
SEASON_CODE = "2627"


def _assert_test_database(session):
    database = session.execute(text("SELECT current_database()")).scalar_one()
    if database != TEST_DATABASE_NAME:
        raise AssertionError(f"Refusing capture recovery write to {database!r}")


def _csv_bytes() -> bytes:
    return (
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HC,AC,HY,AY,HR,AR\n"
        "E0,07/12/2026,20:00,Recovery Home,Recovery Away,2,1,1,0,8,3,2,1,0,0\n"
    ).encode("utf-8")


def test_snapshot_bytes_replay_matches_file_parsing(tmp_path):
    path = tmp_path / "E0.csv"
    path.write_bytes(_csv_bytes())
    from_file = produce_fixture_records(
        path, source_filename="E0.csv", season=SEASON_CODE
    )
    from_bytes = fdco_records_from_snapshot(
        content=path.read_bytes(),
        season_code=SEASON_CODE,
        source_filename="E0.csv",
        snapshot_label=path.name,
    )
    assert [source_record_id(row) for row in from_bytes] == [
        source_record_id(row) for row in from_file
    ]
    assert from_bytes[0]["raw_reference"] == from_file[0]["raw_reference"]
    assert from_bytes[0]["source_snapshot_sha256"] == from_file[0]["source_snapshot_sha256"]


def test_openfootball_adapter_reads_snapshot_path_from_raw_reference(monkeypatch, tmp_path):
    from src.ingestion import registered_adapters

    content = b'{"matches":[{"date":"2026-08-15","time":"15:00","team1":"Arsenal","team2":"Chelsea"}]}'
    digest = hashlib.sha256(content).hexdigest()
    snapshot_path = tmp_path / "provider-openfootball" / "snapshots" / f"{digest}.json"
    snapshot_path.parent.mkdir(parents=True)
    snapshot_path.write_bytes(content)
    row = {
        "capture_id": str(uuid4()),
        "capture_observed_at": "2026-12-10T00:00:00+00:00",
        "capture_manifest_path": str(tmp_path / "capture.json"),
        "capture_manifest_sha256": "a" * 64,
        "source": "openfootball",
        "source_id": "2026-27/en.1.json:0",
        "source_revision": 1,
        "source_snapshot_id": f"github:openfootball/football.json:2026-27/en.1.json@{digest}",
        "source_snapshot_sha256": digest,
        "source_commit_sha": "abc123",
        "raw_reference": json.dumps({
            "captured_snapshot_path": str(snapshot_path),
            "snapshot_sha256": digest,
        }),
    }
    csv_path = tmp_path / "openfootball.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    monkeypatch.setattr(registered_adapters, "fetch_matches", lambda *args, **kwargs: csv_path)
    seen = {}

    def verify(capture, *, capture_dir):
        seen.update(capture)
        return {
            "source_snapshot_id": row["source_snapshot_id"],
            "source_commit_sha": "abc123",
            "provider_commit_timestamp": "2026-12-09T00:00:00+00:00",
        }

    monkeypatch.setattr(registered_adapters, "verify_openfootball_capture", verify)
    artifact = registered_adapters.openfootball_adapter(
        season="2026-27", league="premier-league", capture_root=tmp_path
    )()
    assert seen["snapshot_path"] == str(snapshot_path)
    assert seen["snapshot_sha256"] == digest
    assert artifact.content == content


def test_attach_capture_evidence_keeps_unknown_availability_unknown():
    observed_at = datetime.now(timezone.utc)
    snapshot_sha256 = "a" * 64
    registration = SourceRegistration(
        source_key="test.unknown-availability",
        provider="test",
        sport="football",
        competitions=("premier-league",),
        data_types=("fixtures",),
        adapter_entrypoint="test",
        reliability_class="test",
        provenance_class="test",
        availability_capabilities=("capture_time_only",),
        capture_interval=None,
    )
    result = CaptureResult(
        capture_id=str(uuid4()),
        source_key=registration.source_key,
        status="succeeded",
        capture_observed_at=observed_at,
        snapshot_sha256=snapshot_sha256,
        manifest_path=Path("manifest.json"),
        manifest_sha256="b" * 64,
        record_count=1,
    )
    artifact = CaptureArtifact(
        content=b"x",
        metadata={},
        records=({
            "source": "football-data.co.uk",
            "source_id": "E0.csv:0",
            "source_revision": 1,
            "source_snapshot_sha256": snapshot_sha256,
            "availability_basis": None,
            "source_available_ts": None,
            "first_observed_at": None,
            "raw_reference": json.dumps({"source_snapshot_sha256": snapshot_sha256}),
        },),
    )
    records = attach_capture_evidence(registration, result, artifact)
    assert records[0]["source_available_ts"] is None
    assert records[0]["availability_basis"] is None
    assert records[0]["first_observed_at"] is None


def test_request_with_retry_retries_rate_limit_and_adds_api_token(monkeypatch):
    calls = []
    sleeps = []

    class Response:
        def __init__(self, status_code, headers=None):
            self.status_code = status_code
            self.headers = headers or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def get(url, **kwargs):
        calls.append((url, kwargs.get("headers")))
        if len(calls) == 1:
            return Response(403, {"X-RateLimit-Remaining": "0", "Retry-After": "1"})
        return Response(200)

    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setattr("scripts.fetch_openfootball.requests.get", get)
    monkeypatch.setattr("scripts.fetch_openfootball.time.sleep", sleeps.append)

    response = _request_with_retry("https://api.github.com/repos/example/commits")
    assert response.status_code == 200
    assert len(calls) == 2
    assert sleeps == [1.0]
    assert calls[0][1]["Authorization"] == "Bearer test-token"

    calls.clear()
    _request_with_retry("https://raw.githubusercontent.com/example/file.json")
    assert "Authorization" not in calls[0][1]


def test_request_with_retry_stops_after_max_attempts(monkeypatch):
    calls = []

    class Response:
        status_code = 503
        headers = {}

        def raise_for_status(self):
            raise RuntimeError("HTTP 503")

    def get(url, **kwargs):
        calls.append(url)
        return Response()

    monkeypatch.setattr("scripts.fetch_openfootball.requests.get", get)
    monkeypatch.setattr("scripts.fetch_openfootball.time.sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        _request_with_retry("https://api.github.com/repos/example/commits", max_attempts=3)
    assert len(calls) == 3


@pytest.fixture(scope="session")
def recovery_test_engine():
    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("TEST_DATABASE_URL is not configured")
    factory = create_test_session_factory()
    engine = factory.kw["bind"]
    if engine.url.database != TEST_DATABASE_NAME:
        engine.dispose()
        pytest.fail("Capture recovery writes require sports_predictions_test")
    try:
        with engine.connect() as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                database, version = connection.execute(text("SELECT current_database(), version()")).one()
                revision = connection.execute(text("SELECT version_num FROM public.alembic_version")).scalar_one()
                if database != TEST_DATABASE_NAME or not version.startswith("PostgreSQL 18"):
                    pytest.fail("Capture recovery requires the verified PostgreSQL 18 test database")
                if revision != "0011_prediction_evaluation":
                    pytest.fail(f"Capture recovery requires Alembic head 0011, found {revision!r}")
    except Exception:
        engine.dispose()
        raise
    yield engine
    engine.dispose()


def test_fdco_capture_recovery_persists_idempotently(recovery_test_engine, tmp_path):
    run_tag = uuid4().hex[:8]
    home_completed, away_completed = f"Recovery Done {run_tag}", f"Recovery DoneAway {run_tag}"
    home_target, away_target = f"Recovery Next {run_tag}", f"Recovery NextAway {run_tag}"
    start_year = 2050 + (int(run_tag[:2], 16) % 40)
    test_season = f"{start_year}-{str(start_year + 1)[-2:]}"
    test_season_code = f"{str(start_year)[-2:]}{str(start_year + 1)[-2:]}"
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    capture_time = now - timedelta(minutes=20)

    def local_fields(value):
        local = value.astimezone(__import__("zoneinfo").ZoneInfo("Europe/London"))
        return local.strftime("%d/%m/%Y"), local.strftime("%H:%M")

    completed_date, completed_time = local_fields(now - timedelta(days=2))
    target_date, target_time = local_fields(now + timedelta(days=14))
    content = (
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HC,AC,HY,AY,HR,AR\n"
        f"E0,{completed_date},{completed_time},{home_completed},{away_completed},2,1,1,0,8,3,2,1,0,0\n"
        f"E0,{target_date},{target_time},{home_target},{away_target},,,,,,,,,,\n"
    ).encode("utf-8")
    records = fdco_records_from_snapshot(
        content=content,
        season_code=test_season_code,
        source_filename="E0.csv",
        snapshot_label="E0.csv",
    )
    artifact = CaptureArtifact(
        content=content,
        metadata={
            "league": "premier-league",
            "season": test_season,
            "season_code": test_season_code,
            "provider_filename": "E0.csv",
            "synthetic_test_fixture": True,
        },
        records=records,
        lineage={"source_record_ids": tuple(source_record_id(dict(row)) for row in records)},
    )
    registry = default_source_registry()
    capture_root = tmp_path / "captures"
    orchestrator = CaptureOrchestrator(
        registry,
        capture_root,
        {"football-data.co.uk.premier-league-current": lambda: artifact},
    )
    capture = orchestrator.run_source(
        "football-data.co.uk.premier-league-current", now=capture_time
    )
    assert capture.status == "succeeded"
    registration = registry.get("football-data.co.uk.premier-league-current")
    args = argparse.Namespace(
        database_url=os.environ["TEST_DATABASE_URL"],
        season=test_season,
        league="premier-league",
        venue_metadata=None,
    )
    capture_ids = [UUID(capture.capture_id)]
    source_ids = [UUID(source_record_id(dict(row))) for row in records]
    created_registry_key = False
    with Session(recovery_test_engine) as session:
        created_registry_key = session.get(SourceRegistryEntry, registration.source_key) is None
    try:
        payload = _recover_fdco_capture(capture.capture_id, args, registry, capture_root)
        assert payload["capture_id"] == capture.capture_id
        assert payload["record_count"] == 2
        assert payload["source_record_ids"] == 2
        assert payload["canonical_linking"]["matches_inserted"] == 0
        assert payload["canonical_linking"]["linker_matching_reason_counts"] == {
            "no_independent_source_candidate": 2
        }

        with Session(recovery_test_engine) as session:
            _assert_test_database(session)
            run = session.get(CaptureRun, UUID(capture.capture_id))
            assert sorted(run.source_record_ids) == sorted(str(value) for value in source_ids)
            rows = [session.get(SourceRecord, value) for value in source_ids]
            assert all(row.availability_basis == "first_observed" for row in rows)
            assert all(row.first_observed_at == row.source_available_ts for row in rows)
            completed = next(row for row in rows if row.source_id == "E0.csv:0")
            target = next(row for row in rows if row.source_id == "E0.csv:1")
            assert completed.source_available_ts > completed.source_event_ts
            assert target.source_available_ts < target.source_event_ts
            assert completed.match_id is None and target.match_id is None
            assert session.scalar(select(Match).where(
                Match.home_team.in_((home_completed, home_target))
            )) is None
            assert session.scalar(select(ResultObservation).where(
                ResultObservation.source_record_id.in_(source_ids)
            )) is None

        replay = _recover_fdco_capture(capture.capture_id, args, registry, capture_root)
        assert replay["capture_id"] == capture.capture_id
        with Session(recovery_test_engine) as session:
            _assert_test_database(session)
            stored = list(session.scalars(select(SourceRecord).where(
                SourceRecord.source_record_id.in_(source_ids)
            )))
            assert len(stored) == 2
            assert len(list(session.scalars(select(CaptureRun).where(
                CaptureRun.capture_id == UUID(capture.capture_id)
            )))) == 1
    finally:
        with Session(recovery_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                if source_ids:
                    session.execute(delete(ResultObservation).where(
                        ResultObservation.source_record_id.in_(source_ids)
                    ))
                    session.execute(delete(SourceRecord).where(
                        SourceRecord.source_record_id.in_(source_ids)
                    ))
                session.execute(delete(CaptureRun).where(CaptureRun.capture_id.in_(capture_ids)))
                session.execute(delete(Match).where(Match.home_team.in_((home_completed, home_target))))
                if created_registry_key:
                    session.execute(delete(SourceRegistryEntry).where(
                        SourceRegistryEntry.source_key == registration.source_key
                    ))
