"""Unit tests for the football-data.org capture adapter.

These tests never call the provider; they fake the HTTP response and assert the
immutable capture contract, provider logical identity, schedule evidence, and
result-finality contract mapping.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

import pandas as pd

from src.db.capture_registry import persist_capture_run
from src.db.models import CaptureRun, SourceRecord, SourceRegistryEntry
from src.db.result_finality import SOURCE_RESULT_FINALITY_CONTRACT_SCHEMA, derive_provider_result_finality
from src.db.session import create_test_session_factory, session_scope
from src.ingestion.football_data_org_capture import (
    SOURCE,
    football_data_org_adapter,
    football_data_org_records_from_snapshot,
)
from src.ingestion.registered_adapters import source_record_id
from src.ingestion.source_registry import (
    CaptureArtifact,
    CaptureOrchestrator,
    CaptureResult,
    SourceRegistration,
    attach_capture_evidence,
    default_source_registry,
)
from src.linking.match_linker import link_matches
from src.normalization.team_aliases import team_identity_evidence, to_canonical
from src.source_evidence import build_source_row_evidence, canonical_content_sha256
from scripts.link_captured_sources import source_record_to_link_row


class _Response:
    def __init__(self, status_code, content, headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _payload(matches):
    return {"matches": matches}


def _match(match_id, utc_date, status, home, away, full_time_home=None, full_time_away=None, last_updated=None):
    return {
        "id": match_id,
        "utcDate": utc_date,
        "status": status,
        "matchday": 11,
        "stage": "REGULAR_SEASON",
        "score": {
            "winner": None,
            "duration": "FULL_TIME" if status == "FINISHED" else None,
            "fullTime": {"home": full_time_home, "away": full_time_away},
            "halfTime": {"home": None, "away": None},
        },
        "homeTeam": {"id": home_id(home), "name": home, "shortName": home, "tla": None},
        "awayTeam": {"id": away_id(away), "name": away, "shortName": away, "tla": None},
        "lastUpdated": last_updated,
    }


def home_id(name):
    return 1000 + abs(hash(name)) % 1000


def away_id(name):
    return 2000 + abs(hash(name)) % 1000


def _fake_adapter(monkeypatch, response):
    def fake_request(url, *, headers=None, timeout=45, **kwargs):
        assert url.startswith("https://api.football-data.org/v4/competitions/PL/matches?season=2026")
        assert headers and headers.get("X-Auth-Token") == "test-token"
        return response

    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "test-token")
    monkeypatch.setattr(
        "src.ingestion.football_data_org_capture._request_with_retry", fake_request
    )


def test_missing_token_raises_before_network(monkeypatch):
    monkeypatch.delenv("FOOTBALL_DATA_ORG_TOKEN", raising=False)
    calls = []

    def fake_request(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("no request should be made without a token")

    monkeypatch.setattr(
        "src.ingestion.football_data_org_capture._request_with_retry", fake_request
    )
    with pytest.raises(ValueError, match="FOOTBALL_DATA_ORG_TOKEN is required"):
        football_data_org_adapter(
            season="2026-27", capture_root=Path("data/captures")
        )()
    assert calls == []


def test_successful_capture_preserves_provider_payload_and_timestamps(monkeypatch, tmp_path):
    now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    content = json.dumps(_payload([
        _match(100001, "2027-01-10T12:30:00Z", "SCHEDULED", "Manchester United", "Liverpool"),
        _match(
            100002,
            "2027-01-10T15:00:00Z",
            "FINISHED",
            "Arsenal",
            "Aston Villa",
            full_time_home=2,
            full_time_away=1,
            last_updated="2026-12-08T13:59:22Z",
        ),
    ])).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()

    def fake_request(*args, **kwargs):
        return _Response(200, content, {"ETag": '"' + digest + '"'})

    _fake_adapter(monkeypatch, _Response(200, content))
    monkeypatch.setattr(
        "src.ingestion.football_data_org_capture._request_with_retry", fake_request
    )

    artifact = football_data_org_adapter(
        season="2026-27", capture_root=tmp_path
    )()
    assert isinstance(artifact, CaptureArtifact)
    assert artifact.content == content
    assert artifact.metadata["provider_snapshot_sha256"] == digest
    assert artifact.metadata["upcoming_match_count"] == 2
    assert len(artifact.records) == 2

    scheduled = artifact.records[0]
    finished = artifact.records[1]

    assert scheduled["source"] == SOURCE
    assert scheduled["source_id"] == "football-data.org:100001"
    assert scheduled["home_provider_team_id"] == str(home_id("Manchester United"))
    assert scheduled["away_provider_team_id"] == str(away_id("Liverpool"))
    assert scheduled["source_event_ts"] == "2027-01-10T12:30:00Z"
    assert scheduled["source_revision"] == 1
    assert scheduled["home_goals"] is None
    assert scheduled["away_goals"] is None
    assert scheduled["result_finality"]["status"] == "unknown"
    assert scheduled["result_finality"]["reason"] == "source_result_status_not_final"
    assert scheduled["availability_basis"] is None
    assert scheduled["source_available_ts"] is None
    assert scheduled["provider_status"] == "SCHEDULED"
    assert scheduled["provider_payload"]["id"] == 100001

    expected_revision = int(
        datetime.fromisoformat("2026-12-08T13:59:22+00:00").timestamp()
    )
    assert finished["source_revision"] == expected_revision
    assert finished["home_goals"] == 2
    assert finished["away_goals"] == 1
    assert finished["result_finality"]["status"] == "final"
    assert finished["result_finality"]["evidence_fields"] == [
        "status",
        "score.fullTime.home",
        "score.fullTime.away",
    ]

    reference = json.loads(scheduled["raw_reference"])
    assert reference["provider"] == SOURCE
    assert reference["match_id"] == "100001"
    assert reference["provider_payload"]["id"] == 100001
    assert reference["source_snapshot_sha256"] == digest
    evidence = reference["source_row_evidence"]
    assert evidence["schema_version"] == "source-row-evidence-v1"
    home_identity = evidence["adapter_enrichment"]["team_identity"]["home"]
    assert home_identity["provider"] == SOURCE
    assert home_identity["provider_team_id"] == str(home_id("Manchester United"))
    assert home_identity["resolution_origin"] == "global_alias_map"
    assert evidence["identity"]["provider_logical_record_id"] == "100001"
    assert evidence["identity"]["provider_logical_record_status"] == "verified"
    assert evidence["identity"]["provider_logical_record_evidence"]["basis"]
    assert evidence["identity"]["provider_logical_record_evidence"]["reference"]
    assert evidence["revision"]["value"] == 1
    assert evidence["revision"]["ordering_status"] == "unavailable"
    assert evidence["schedule_enrichment"]["values"][0]["kickoff_utc"] == "2027-01-10T12:30:00Z"

    finished_reference = json.loads(finished["raw_reference"])
    finished_evidence = finished_reference["source_row_evidence"]
    assert finished_evidence["revision"]["value"] == expected_revision
    assert finished_evidence["revision"]["ordering_status"] == "verified"
    assert finished_evidence["revision"]["ordering_evidence_ref"] == "2026-12-08T13:59:22Z"
    assert finished_evidence["schedule_enrichment"]["values"][0]["kickoff_utc"] == "2027-01-10T15:00:00Z"

    # Source record identity must be deterministic and stable.
    assert source_record_id(dict(scheduled)) == source_record_id(dict(scheduled))
    assert source_record_id(dict(finished)) != source_record_id(dict(scheduled))


def test_snapshot_replay_reproduces_records_and_source_identities(monkeypatch, tmp_path):
    content = json.dumps(_payload([
        _match(100010, "2027-01-10T12:30:00Z", "SCHEDULED", "Arsenal", "Chelsea"),
        _match(
            100011,
            "2026-12-08T15:00:00Z",
            "FINISHED",
            "Manchester United",
            "Liverpool",
            full_time_home=1,
            full_time_away=1,
            last_updated="2026-12-08T13:59:22Z",
        ),
    ])).encode("utf-8")
    _fake_adapter(monkeypatch, _Response(200, content))

    artifact = football_data_org_adapter(season="2026-27", capture_root=tmp_path)()
    captured_at = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    metadata, replay = football_data_org_records_from_snapshot(
        content=artifact.content,
        season="2026-27",
        captured_at=captured_at,
        http_status=200,
    )

    assert metadata["provider_snapshot_sha256"] == artifact.metadata["provider_snapshot_sha256"]
    assert len(replay) == len(artifact.records)
    for original, recovered in zip(artifact.records, replay):
        assert source_record_id(dict(original)) == source_record_id(dict(recovered))
        assert recovered["raw_reference"] == original["raw_reference"]
        assert recovered["source_revision"] == original["source_revision"]
        assert recovered["source_event_ts"] == original["source_event_ts"]


def test_repeated_identical_capture_is_duplicate(monkeypatch, tmp_path):
    content = json.dumps(_payload([
        _match(100005, "2027-04-10T15:00:00Z", "SCHEDULED", "Arsenal", "Chelsea"),
    ])).encode("utf-8")
    _fake_adapter(monkeypatch, _Response(200, content))
    artifact = football_data_org_adapter(season="2026-27", capture_root=tmp_path)()
    registry = default_source_registry()
    orchestrator = CaptureOrchestrator(
        registry,
        tmp_path / "captures",
        {"football-data.org.premier-league": lambda: artifact},
    )
    first = orchestrator.run_source("football-data.org.premier-league")
    second = orchestrator.run_source("football-data.org.premier-league")
    assert first.status == "succeeded"
    assert second.status == "duplicate"
    assert first.snapshot_sha256 == second.snapshot_sha256
    assert orchestrator.verify(second)["duplicate_of_capture_id"] == first.capture_id


def test_postponed_fixture_keeps_provider_status_and_unknown_finality(monkeypatch, tmp_path):
    content = json.dumps(_payload([
        _match(100003, "2027-02-10T15:00:00Z", "POSTPONED", "Arsenal", "Chelsea"),
    ])).encode("utf-8")
    _fake_adapter(monkeypatch, _Response(200, content))

    artifact = football_data_org_adapter(season="2026-27", capture_root=tmp_path)()
    record = artifact.records[0]
    assert record["provider_status"] == "POSTPONED"
    assert record["fixture_status"] == "postponed"
    assert record["result_finality"]["status"] == "unknown"
    reference = json.loads(record["raw_reference"])
    assert reference["status"] == "POSTPONED"
    assert reference["fixture_status"] == "postponed"


def test_schedule_revision_changes_source_revision_and_identity(monkeypatch, tmp_path):
    first = json.dumps(_payload([
        _match(
            100004,
            "2027-03-10T15:00:00Z",
            "SCHEDULED",
            "Manchester United",
            "Liverpool",
            last_updated="2026-12-08T13:59:22Z",
        ),
    ])).encode("utf-8")
    second = json.dumps(_payload([
        _match(
            100004,
            "2027-03-10T17:30:00Z",
            "SCHEDULED",
            "Manchester United",
            "Liverpool",
            last_updated="2026-12-09T08:00:00Z",
        ),
    ])).encode("utf-8")

    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "test-token")
    responses = iter([_Response(200, first), _Response(200, second)])
    monkeypatch.setattr(
        "src.ingestion.football_data_org_capture._request_with_retry",
        lambda *args, **kwargs: next(responses),
    )

    first_artifact = football_data_org_adapter(season="2026-27", capture_root=tmp_path)()
    second_artifact = football_data_org_adapter(season="2026-27", capture_root=tmp_path)()
    first_record = first_artifact.records[0]
    second_record = second_artifact.records[0]

    assert first_record["source_revision"] != second_record["source_revision"]
    assert first_record["source_event_ts"] != second_record["source_event_ts"]
    assert source_record_id(dict(first_record)) != source_record_id(dict(second_record))
    first_evidence = json.loads(first_record["raw_reference"])["source_row_evidence"]
    second_evidence = json.loads(second_record["raw_reference"])["source_row_evidence"]
    assert first_evidence["revision"]["ordering_status"] == "verified"
    assert second_evidence["revision"]["ordering_status"] == "verified"
    assert first_evidence["revision"]["value"] == first_record["source_revision"]
    assert second_evidence["revision"]["value"] == second_record["source_revision"]


def test_http_403_fails_without_retry(monkeypatch):
    def fake_request(*args, **kwargs):
        return _Response(403, b"", {})

    _fake_adapter(monkeypatch, _Response(403, b""))
    monkeypatch.setattr(
        "src.ingestion.football_data_org_capture._request_with_retry", fake_request
    )
    with pytest.raises(RuntimeError, match="HTTP 403"):
        football_data_org_adapter(
            season="2026-27", capture_root=Path("data/captures")
        )()


def test_attach_capture_evidence_marks_first_observed_not_publication():
    observed_at = datetime.now(timezone.utc)
    snapshot_sha256 = "a" * 64
    registration = SourceRegistration(
        source_key="football-data.org.premier-league",
        provider="football-data.org",
        sport="football",
        competitions=("premier-league",),
        data_types=("fixtures", "results"),
        adapter_entrypoint="src.ingestion.football_data_org_capture.football_data_org_adapter",
        reliability_class="official-authenticated-api",
        provenance_class="versioned-api-response-snapshot",
        availability_capabilities=("first_observed_at_capture",),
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
        content=b"{}",
        metadata={},
        records=({
            "source": SOURCE,
            "source_id": "football-data.org:100001",
            "source_revision": 1,
            "source_snapshot_sha256": snapshot_sha256,
            "availability_basis": None,
            "source_available_ts": None,
            "first_observed_at": None,
            "raw_reference": json.dumps({"source_snapshot_sha256": snapshot_sha256}),
        },),
    )
    records = attach_capture_evidence(registration, result, artifact)
    assert records[0]["source_available_ts"] == records[0]["first_observed_at"]
    assert records[0]["source_available_ts"] == observed_at.isoformat()
    assert records[0]["availability_basis"] == "first_observed"
    assert records[0]["source_available_ref"].startswith("capture-manifest-sha256:")


def test_result_finality_contract_supports_dotted_paths():
    raw_content = {
        "status": "FINISHED",
        "score": {"fullTime": {"home": 3, "away": 2}},
    }
    content_sha256 = canonical_content_sha256(raw_content)
    evidence = build_source_row_evidence(
        source=SOURCE,
        legacy_source_id="football-data.org:7",
        snapshot_id="snap",
        snapshot_sha256=content_sha256,
        source_repository=None,
        source_file_path=None,
        filename="PL.json",
        row_locator={"type": "matches_array_index", "value": 0},
        raw_row_content=raw_content,
        availability={"status": "unknown"},
        logical_identity_unavailable_reason="no provider logical id",
        adapter_enrichment={
            "result_finality_contract": {
                "schema_version": SOURCE_RESULT_FINALITY_CONTRACT_SCHEMA,
                "status_field": "status",
                "final_value": "FINISHED",
                "home_score_field": "score.fullTime.home",
                "away_score_field": "score.fullTime.away",
                "evidence_basis": "football-data.org score.fullTime",
            }
        },
    )
    raw_reference = json.dumps({"source_row_evidence": evidence}, sort_keys=True)
    finality = derive_provider_result_finality(
        source=SOURCE,
        source_record_id=uuid4(),
        raw_reference=raw_reference,
        result_data={"home_goals": 3, "away_goals": 2},
    )
    assert finality["status"] == "final"
    assert finality["evidence_values"] == {"home_goals": 3, "away_goals": 2}


def test_link_row_extracts_football_data_org_scores():
    reference = {
        "source_snapshot_id": "snap",
        "source_snapshot_sha256": "a" * 64,
        "score": {
            "fullTime": {"home": 2, "away": 1},
            "halfTime": {"home": 1, "away": 0},
        },
        "source_row_evidence": {
            "adapter_enrichment": {
                "team_identity": {
                    "home": {"resolved_name": "Manchester United"},
                    "away": {"resolved_name": "Liverpool"},
                }
            }
        },
    }
    record = SimpleNamespace(
        source=SOURCE,
        source_id="football-data.org:100002",
        source_revision=1,
        source_event_ts="2027-01-10T15:00:00+00:00",
        source_available_ts=None,
        source_published_ts=None,
        first_observed_at=None,
        snapshot_available_at=None,
        availability_basis=None,
        source_available_ref=None,
        ingest_ts="2027-01-10T15:00:00+00:00",
        original_filename="PL_2026.json",
        parser_version="football_data_org_capture_v1",
        raw_reference=json.dumps(reference),
    )
    row = source_record_to_link_row(record, league="premier-league", season="2627")
    assert row["home_team"] == "Manchester United"
    assert row["away_team"] == "Liverpool"
    assert row["home_goals"] == 2
    assert row["away_goals"] == 1
    assert row["fdco_stats"] == {"hthg": 1, "htag": 0}


def test_provider_specific_alias_is_scoped_and_recorded():
    global_evidence = team_identity_evidence("Hull City A.F.C.")
    assert global_evidence["resolved_name"] == "Hull City A.F.C."
    assert global_evidence["resolution_status"] == "source_name_only"
    assert global_evidence["resolution_origin"] == "unchanged_unmapped_name"

    provider_evidence = team_identity_evidence(
        "Hull City A.F.C.",
        provider=SOURCE,
        competition="premier-league",
        provider_team_id="77",
    )
    assert provider_evidence["resolved_name"] == "Hull City"
    assert provider_evidence["resolution_status"] == "mapped_with_versioned_aliases"
    assert provider_evidence["resolution_origin"] == "provider_alias_map"
    assert provider_evidence["provider_team_id"] == "77"
    assert to_canonical("Hull City A.F.C.", provider=SOURCE) == "Hull City"
    assert to_canonical("Hull City A.F.C.", provider="openfootball") == "Hull City A.F.C."
    assert to_canonical("Hull City AFC") == "Hull City"


def test_unknown_team_name_remains_unresolved_without_fuzzy_matching():
    evidence = team_identity_evidence(
        "Coventry City Reserves", provider=SOURCE, competition="premier-league"
    )
    assert evidence["resolved_name"] == "Coventry City Reserves"
    assert evidence["resolution_status"] == "source_name_only"
    assert evidence["resolution_origin"] == "unchanged_unmapped_name"


def _link_rows(openfootball_time):
    return pd.DataFrame([
        {
            "source": SOURCE,
            "source_id": "football-data.org:100001",
            "league": "premier-league",
            "season": "2627",
            "home_team": "Manchester United",
            "away_team": "Liverpool",
            "match_date_utc": "2027-01-10T12:30:00Z",
        },
        {
            "source": "openfootball",
            "source_id": "2026-27/en.1.json:0",
            "league": "premier-league",
            "season": "2627",
            "home_team": "Man Utd",
            "away_team": "Liverpool",
            "match_date_utc": openfootball_time,
        },
    ])


def test_linker_corroborates_football_data_org_and_openfootball():
    linked = link_matches(_link_rows("2027-01-10T12:30:00Z"))
    assert set(linked["match_status"]) == {"matched"}
    assert linked["canonical_match_id"].nunique() == 1
    assert linked["conflict_class"].isna().all()


def test_linker_preserves_conflicting_kickoff_class():
    linked = link_matches(_link_rows("2027-01-10T15:00:00Z"))
    assert set(linked["match_status"]) == {"unmatched"}
    assert set(linked["matching_reason"]) == {"conflicting_times"}
    assert set(linked["conflict_class"]) == {"conflicting_kickoff"}


def test_linker_does_not_corroborate_postponed_fixture():
    rows = _link_rows("2027-01-10T12:30:00Z")
    rows.loc[rows["source"] == SOURCE, "provider_fixture_status"] = "postponed"
    linked = link_matches(rows)
    assert set(linked["match_status"]) == {"unmatched"}
    assert set(linked["matching_reason"]) == {"cancelled_or_postponed"}
    assert set(linked["conflict_class"]) == {"cancelled_or_postponed"}


TEST_DATABASE_NAME = "sports_predictions_test"


@pytest.fixture(scope="session")
def football_data_org_test_engine():
    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("TEST_DATABASE_URL is not configured")
    factory = create_test_session_factory()
    engine = factory.kw["bind"]
    if engine.url.database != TEST_DATABASE_NAME:
        engine.dispose()
        pytest.fail("football-data.org integration writes require sports_predictions_test")
    try:
        with engine.connect() as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                database, version = connection.execute(
                    text("SELECT current_database(), version()")
                ).one()
                revision = connection.execute(
                    text("SELECT version_num FROM public.alembic_version")
                ).scalar_one()
                if not version.startswith("PostgreSQL 18"):
                    pytest.skip("football-data.org integration requires PostgreSQL 18")
                if revision != "0011_prediction_evaluation":
                    pytest.skip(f"football-data.org integration requires Alembic head 0011, found {revision!r}")
    except Exception:
        engine.dispose()
        raise
    yield engine
    engine.dispose()


def test_football_data_org_capture_persists_first_observed_evidence(
    football_data_org_test_engine, monkeypatch, tmp_path
):
    run_tag = uuid4().hex[:8]
    match_id = 900000 + (int(run_tag[:6], 16) % 90000)
    home = f"FD Org Home {run_tag}"
    away = f"FD Org Away {run_tag}"
    content = json.dumps(_payload([
        _match(match_id, "2027-02-10T12:30:00Z", "SCHEDULED", home, away),
    ])).encode("utf-8")

    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "test-token")
    monkeypatch.setattr(
        "src.ingestion.football_data_org_capture._request_with_retry",
        lambda *args, **kwargs: _Response(200, content),
    )
    artifact = football_data_org_adapter(season="2026-27", capture_root=tmp_path)()
    registry = default_source_registry()
    source_key = "football-data.org.premier-league"
    assert registry.get(source_key).enabled is True
    with Session(football_data_org_test_engine) as session:
        created_registry_key = session.get(SourceRegistryEntry, source_key) is None

    def persist(registration, result, records):
        manifest = json.loads(result.manifest_path.read_bytes())
        with session_scope(os.environ["TEST_DATABASE_URL"]) as session:
            persist_capture_run(
                session,
                registration=registration,
                result=result,
                records=records,
                manifest=manifest,
            )

    capture_root = tmp_path / "captures"
    orchestrator = CaptureOrchestrator(
        registry,
        capture_root,
        {source_key: lambda: artifact},
        persist=persist,
    )
    captured = orchestrator.run_source(
        source_key, now=datetime.now(timezone.utc).replace(microsecond=0)
    )
    assert captured.status == "succeeded"
    source_record_ids: list[UUID] = []
    try:
        with Session(football_data_org_test_engine) as session:
            run = session.get(CaptureRun, UUID(captured.capture_id))
            assert run is not None
            assert run.record_count == 1
            source_record_ids = [UUID(value) for value in run.source_record_ids]
            assert len(source_record_ids) == 1

            record = session.get(SourceRecord, source_record_ids[0])
            assert record is not None
            assert record.source == SOURCE
            assert record.source_id == f"{SOURCE}:{match_id}"
            assert record.availability_basis == "first_observed"
            assert record.first_observed_at == record.source_available_ts
            assert record.first_observed_at == captured.capture_observed_at
            assert record.match_id is None

            reference = json.loads(record.raw_reference)
            evidence = reference["source_row_evidence"]
            assert evidence["identity"]["provider_logical_record_id"] == str(match_id)
            assert evidence["identity"]["provider_logical_record_status"] == "verified"
            assert evidence["schedule_enrichment"]["values"][0]["kickoff_utc"] == "2027-02-10T12:30:00Z"
            assert record.source_revision == 1
    finally:
        with Session(football_data_org_test_engine) as session:
            with session.begin():
                database = session.execute(text("SELECT current_database()")).scalar_one()
                assert database == TEST_DATABASE_NAME
                if source_record_ids:
                    session.execute(delete(SourceRecord).where(
                        SourceRecord.source_record_id.in_(source_record_ids)
                    ))
                session.execute(delete(CaptureRun).where(
                    CaptureRun.capture_id == UUID(captured.capture_id)
                ))
                if created_registry_key:
                    session.execute(delete(SourceRegistryEntry).where(
                        SourceRegistryEntry.source_key == source_key
                    ))
