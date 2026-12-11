"""Isolated PostgreSQL integration for prospective capture, linkage and revisions."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pandas as pd
import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from src.db.capture_registry import persist_capture_run
from src.db.ingestion import persist_result_observation
from src.db.match_metadata import resolve_match_metadata
from src.db.models import CaptureRun, Match, ResultObservation, SourceRecord, SourceRegistryEntry
from src.db.result_finality import capture_observation_time, derive_provider_result_finality
from src.db.session import create_test_session_factory
from src.ingestion.registered_adapters import _source_record_id, fdco_file_adapter
from src.ingestion.source_registry import CaptureArtifact, CaptureOrchestrator, default_source_registry
from src.linking.match_linker import canonical_team_name
from src.market_contracts import REQUIRED_MARKETS
from src.normalization.team_aliases import team_identity_evidence, to_canonical
from src.source_evidence import build_source_row_evidence, canonical_json_bytes
from src.temporal import PredictionMode
from src.features.training_data import AsOfSelectionService, AsOfSelectionRepository, build_as_of_training_dataset
from scripts.link_captured_sources import link_latest_captures


TEST_DATABASE_NAME = "sports_predictions_test"
SEASON = "2026-27"
SEASON_CODE = "2627"


def _assert_test_database(session):
    database = session.execute(text("SELECT current_database()")).scalar_one()
    if database != TEST_DATABASE_NAME:
        raise AssertionError(f"Refusing prospective integration write to {database!r}")


def _openfootball_artifact(matches, *, commit_sha, synthetic=True):
    raw_matches = []
    for row in matches:
        match = {
            "date": row["local_date"],
            "time": row["local_time"],
            "team1": row["home_team"],
            "team2": row["away_team"],
        }
        if row.get("home_goals") is not None and row.get("away_goals") is not None:
            match["score"] = {
                "ft": [row["home_goals"], row["away_goals"]],
                "ht": [row["half_time_home_goals"], row["half_time_away_goals"]],
            }
        raw_matches.append(match)
    content = canonical_json_bytes({"name": "Premier League 2026/27", "matches": raw_matches})
    snapshot_sha256 = hashlib.sha256(content).hexdigest()
    snapshot_id = f"github:openfootball/football.json:2026-27/en.1.json@{commit_sha}"
    records = []
    for index, (raw, source_row) in enumerate(zip(raw_matches, matches)):
        source_id = f"2026-27/en.1.json:{index}"
        home_identity = team_identity_evidence(source_row["home_team"])
        away_identity = team_identity_evidence(source_row["away_team"])
        event_time = source_row["event_time"]
        final = source_row.get("home_goals") is not None and source_row.get("away_goals") is not None
        evidence = build_source_row_evidence(
            source="openfootball",
            legacy_source_id=source_id,
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository="openfootball/football.json",
            source_file_path="2026-27/en.1.json",
            filename="en.1.json",
            row_locator={"type": "matches_array_index", "value": index},
            raw_row_content=raw,
            availability={
                "status": "unknown",
                "basis": None,
                "available_at": None,
                "snapshot_available_at": None,
                "provider_published_at": None,
                "available_ref": commit_sha,
                "interpretation": "commit time is not per-fixture publication time",
            },
            logical_identity_unavailable_reason="provider row has no stable match ID",
            adapter_enrichment={
                "team_identity": {"home": home_identity, "away": away_identity},
            },
        )
        evidence["schedule_enrichment"] = {
            "availability_status": "unknown",
            "content_hash": snapshot_sha256,
            "values": [{
                "revision": commit_sha,
                "kickoff_utc": event_time.isoformat(),
                "home_team": source_row["home_team"],
                "away_team": source_row["away_team"],
            }],
        }
        reference = {
            "provider": "openfootball",
            "source_repository": "openfootball/football.json",
            "source_file_path": "2026-27/en.1.json",
            "source_snapshot_id": snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "snapshot_sha256": snapshot_sha256,
            "source_commit_sha": commit_sha,
            "source_commit_timestamp": "2026-12-07T05:00:00+00:00",
            "source_row_evidence": evidence,
        }
        records.append({
            "league": "premier-league",
            "season": SEASON_CODE,
            "match_status": "unmatched",
            "home_team": to_canonical(source_row["home_team"]),
            "away_team": to_canonical(source_row["away_team"]),
            "home_goals": source_row.get("home_goals"),
            "away_goals": source_row.get("away_goals"),
            "fdco_stats": {
                "hthg": source_row.get("half_time_home_goals"),
                "htag": source_row.get("half_time_away_goals"),
            } if final else None,
            "result_finality": {
                "status": "final" if final else "unknown",
                "evidence_basis": "openfootball_score_ft",
                "evidence_fields": ["score.ft"],
            },
            "source": "openfootball",
            "source_id": source_id,
            "source_revision": 1,
            "source_event_ts": event_time.isoformat(),
            "source_published_ts": None,
            "source_available_ts": None,
            "first_observed_at": None,
            "snapshot_available_at": None,
            "availability_basis": None,
            "source_available_ref": commit_sha,
            "source_snapshot_id": snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "original_filename": "en.1.json",
            "parser_version": "phase-e-test-fixture-v1",
            "raw_reference": json.dumps(reference, sort_keys=True),
        })
    return CaptureArtifact(
        content=content,
        metadata={"league": "premier-league", "season": SEASON, "synthetic_test_fixture": synthetic},
        records=tuple(records),
        lineage={"source_record_ids": tuple(_source_record_id(row) for row in records)},
    )


@pytest.fixture(scope="session")
def prospective_test_engine():
    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("TEST_DATABASE_URL is not configured")
    factory = create_test_session_factory()
    engine = factory.kw["bind"]
    if (
        engine.url.database != TEST_DATABASE_NAME
        or engine.url.host not in {"localhost", "127.0.0.1", "::1"}
        or engine.url.port != 5432
    ):
        engine.dispose()
        pytest.fail("Prospective integration writes require sports_predictions_test on localhost:5432")
    try:
        with engine.connect() as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                database, version = connection.execute(text("SELECT current_database(), version()")).one()
                revision = connection.execute(text("SELECT version_num FROM public.alembic_version")).scalar_one()
                if database != TEST_DATABASE_NAME or not version.startswith("PostgreSQL 18"):
                    pytest.fail("Prospective integration requires the verified PostgreSQL 18 test database")
                if revision != "0012_feature_set_identity":
                    pytest.fail(f"Prospective integration requires Alembic head 0012, found {revision!r}")
    except Exception:
        engine.dispose()
        raise
    yield engine
    engine.dispose()


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL is not configured")
def test_prospective_capture_link_revision_stats_and_synthetic_exclusion(
    prospective_test_engine, tmp_path
):
    run_tag = uuid4().hex[:8]
    home_a, away_a = f"PhaseE Home {run_tag}", f"PhaseE Away {run_tag}"
    home_b, away_b = f"PhaseE HomeB {run_tag}", f"PhaseE AwayB {run_tag}"
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    capture_base = now - timedelta(minutes=30)
    past_event = now - timedelta(days=2)
    target_event = now + timedelta(days=14)
    revised_target_event = target_event + timedelta(hours=1)

    def local_fields(event_time):
        local = event_time.astimezone(__import__("zoneinfo").ZoneInfo("Europe/London"))
        return local.strftime("%d/%m/%Y"), local.strftime("%H:%M")

    past_date, past_time = local_fields(past_event)
    target_date, target_time = local_fields(target_event)
    revised_date, revised_time = local_fields(revised_target_event)
    csv_path = tmp_path / "premier-league_2627.csv"

    def write_fdco(*, revised=False, corrected=False):
        target_time_value = revised_time if revised else target_time
        score = (3, 1) if corrected else (2, 1)
        csv_path.write_text(
            "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HC,AC,HY,AY,HR,AR\n"
            f"E0,{past_date},{past_time},{home_a},{away_a},{score[0]},{score[1]},1,0,8,4,2,1,0,0\n"
            f"E0,{target_date},{target_time_value},{home_b},{away_b},,,,,,,,,,\n",
            encoding="utf-8",
        )

    write_fdco()
    fdco_base = fdco_file_adapter(csv_path=csv_path, league="premier-league")

    def fdco_capture():
        artifact = fdco_base()
        return CaptureArtifact(
            content=artifact.content,
            metadata={
                **artifact.metadata,
                "league": "premier-league",
                "season": SEASON,
                "synthetic_test_fixture": True,
            },
            records=artifact.records,
            lineage=artifact.lineage,
        )

    match_rows = [
        {
            "home_team": home_a,
            "away_team": away_a,
            "event_time": past_event,
            "local_date": past_date,
            "local_time": past_time,
            "home_goals": 2,
            "away_goals": 1,
            "half_time_home_goals": 1,
            "half_time_away_goals": 0,
        },
        {
            "home_team": home_b,
            "away_team": away_b,
            "event_time": target_event,
            "local_date": target_date,
            "local_time": target_time,
        },
    ]
    openfootball = _openfootball_artifact(match_rows, commit_sha=f"test-commit-{run_tag}")
    registry = default_source_registry()
    registrations = [registry.get(key) for key in (
        "openfootball.premier-league",
        "football-data.co.uk.premier-league-current",
    )]
    created_registry_keys = []
    capture_ids: list[UUID] = []
    source_record_ids: set[UUID] = set()
    match_ids: set[UUID] = set()
    observation_ids: set[UUID] = set()

    with Session(prospective_test_engine) as session:
        _assert_test_database(session)
        created_registry_keys = [
            registration.source_key for registration in registrations
            if session.get(SourceRegistryEntry, registration.source_key) is None
        ]

    def persist(registration, result, records):
        manifest = json.loads(result.manifest_path.read_bytes())
        with Session(prospective_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                saved = persist_capture_run(
                    session,
                    registration=registration,
                    result=result,
                    records=records,
                    manifest=manifest,
                )
                capture_ids.append(saved.capture_id)
                source_record_ids.update(UUID(value) for value in saved.source_record_ids)

    orchestrator = CaptureOrchestrator(
        registry,
        tmp_path / "capture-root",
        {
            "openfootball.premier-league": lambda: openfootball,
            "football-data.co.uk.premier-league-current": fdco_capture,
        },
        persist=persist,
    )
    try:
        openfootball_run = orchestrator.run_source(
            "openfootball.premier-league", now=capture_base
        )
        fdco_run = orchestrator.run_source(
            "football-data.co.uk.premier-league-current", now=capture_base + timedelta(minutes=1)
        )
        assert openfootball_run.status == "succeeded"
        assert fdco_run.status == "succeeded"
        assert orchestrator.verify(openfootball_run)["snapshot_sha256"] == openfootball_run.snapshot_sha256
        assert orchestrator.verify(fdco_run)["snapshot_sha256"] == fdco_run.snapshot_sha256

        with Session(prospective_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                initial_link = link_latest_captures(session, league="premier-league", season=SEASON)
                assert initial_link["matches_inserted"] == 2, {
                    "statuses": initial_link.get("linker_match_status_counts"),
                    "reasons": initial_link.get("linker_matching_reason_counts"),
                    "rows": [
                        (row["source"], row["home_team"], row["away_team"], row["match_date_utc"])
                        for row in initial_link.get("unmatched_examples", [])
                    ],
                }
                matches = list(session.scalars(select(Match).where(
                    Match.league == "premier-league",
                    Match.season == SEASON_CODE,
                    Match.home_team.in_([home_a, home_b]),
                )))
                by_home = {match.home_team: match for match in matches}
                assert set(by_home) == {home_a, home_b}
                completed = by_home[home_a]
                target = by_home[home_b]
                match_ids.update((completed.match_id, target.match_id))
                completed_match_id = completed.match_id
                target_match_id = target.match_id
                capture_records = list(session.scalars(select(SourceRecord).where(
                    SourceRecord.match_id.in_(match_ids)
                )))
                source_record_ids.update(record.source_record_id for record in capture_records)
                assert all(record.availability_basis == "first_observed" for record in capture_records)
                assert all(record.first_observed_at == record.source_available_ts for record in capture_records)
                target_capture_records = [record for record in capture_records if record.match_id == target.match_id]
                result_capture_records = [record for record in capture_records if record.match_id == completed.match_id]
                assert all(record.source_available_ts < record.source_event_ts for record in target_capture_records)
                assert all(record.source_available_ts > record.source_event_ts for record in result_capture_records)
                obs = list(session.scalars(select(ResultObservation).where(
                    ResultObservation.match_id == completed.match_id
                )))
                observation_ids.update(item.result_observation_id for item in obs)
                assert len(obs) == 2
                fdco_observation = next(
                    item for item in obs
                    if session.get(SourceRecord, item.source_record_id).source == "football-data.co.uk"
                )
                assert fdco_observation.result_data["fdco_stats"]["hc"] == 8
                assert fdco_observation.result_data["fdco_stats"]["ac"] == 4
                assert fdco_observation.result_data["fdco_stats"]["hy"] == 2
                assert fdco_observation.result_data["fdco_stats"]["ar"] == 0
                assert fdco_observation.result_data["result_finality"]["status"] == "final"
                target_sources = list(session.scalars(select(SourceRecord).where(
                    SourceRecord.match_id == target.match_id
                )))
                schedule_before = resolve_match_metadata(
                    target.match_id,
                    [(record, "verified") for record in target_sources],
                    prediction_cutoff=max(record.source_available_ts for record in target_sources),
                )
                assert schedule_before.field("scheduled_time").value == target_event
                assert schedule_before.field("original_scheduled_time").value == target_event

        source_count_before_duplicates = len(source_record_ids)
        openfootball_duplicate = orchestrator.run_source(
            "openfootball.premier-league", now=capture_base + timedelta(minutes=2)
        )
        fdco_duplicate = orchestrator.run_source(
            "football-data.co.uk.premier-league-current", now=capture_base + timedelta(minutes=3)
        )
        assert openfootball_duplicate.status == fdco_duplicate.status == "duplicate"
        with Session(prospective_test_engine) as session:
            _assert_test_database(session)
            stored_count = session.execute(select(SourceRecord.source_record_id).where(
                SourceRecord.match_id.in_(match_ids)
            )).all()
            assert len(stored_count) == source_count_before_duplicates
            assert all(not session.get(CaptureRun, capture_id).source_record_ids for capture_id in (
                openfootball_duplicate.capture_id, fdco_duplicate.capture_id
            ))

        write_fdco(revised=True)
        revised_run = orchestrator.run_source(
            "football-data.co.uk.premier-league-current", now=capture_base + timedelta(minutes=4)
        )
        assert revised_run.status == "succeeded"
        with Session(prospective_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                revision_link = link_latest_captures(session, league="premier-league", season=SEASON)
                assert revision_link["matches_inserted"] == 0
                revised_target = session.get(Match, target_match_id)
                assert revised_target.event_time == revised_target_event
                revised_sources = list(session.scalars(select(SourceRecord).where(
                    SourceRecord.match_id == target_match_id
                )))
                metadata = resolve_match_metadata(
                    target_match_id,
                    [(record, "verified") for record in revised_sources],
                    prediction_cutoff=datetime.now(timezone.utc),
                )
                assert metadata.field("original_scheduled_time").value == target_event
                assert metadata.field("scheduled_time").value == revised_target_event
                assert metadata.field("schedule_revision").value.startswith("fdco:premier-league_2627.csv:sha256:")
                observations_after_schedule_only_update = list(session.scalars(select(ResultObservation).where(
                    ResultObservation.match_id == completed_match_id
                )))
                assert len(observations_after_schedule_only_update) == 2

        write_fdco(revised=True, corrected=True)
        corrected_run = orchestrator.run_source(
            "football-data.co.uk.premier-league-current", now=capture_base + timedelta(minutes=5)
        )
        assert corrected_run.status == "succeeded"
        with Session(prospective_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                correction_link = link_latest_captures(session, league="premier-league", season=SEASON)
                assert correction_link["matches_inserted"] == 0
                fdco_records = list(session.scalars(select(SourceRecord).where(
                    SourceRecord.match_id == completed_match_id,
                    SourceRecord.source == "football-data.co.uk",
                )))
                source_record_ids.update(record.source_record_id for record in fdco_records)
                fdco_ids = [record.source_record_id for record in fdco_records]
                fdco_observations = list(session.scalars(select(ResultObservation).where(
                    ResultObservation.source_record_id.in_(fdco_ids)
                ).order_by(ResultObservation.observed_at, ResultObservation.result_observation_id)))
                observation_ids.update(item.result_observation_id for item in fdco_observations)
                assert len(fdco_observations) == 2
                latest_observation = fdco_observations[-1]
                assert latest_observation.result_data["home_goals"] == 3
                assert latest_observation.supersedes_observation_id == fdco_observations[0].result_observation_id

                selector = AsOfSelectionService(AsOfSelectionRepository(session))
                strict = selector.select(
                    target_match_id,
                    prediction_cutoff=corrected_run.capture_observed_at + timedelta(seconds=1),
                    prediction_mode=PredictionMode.STRICT_PRE_MATCH,
                )
                assert any(item.reason == "synthetic_source_evidence" for item in strict.excluded_source_records)
                with pytest.raises(ValueError):
                    build_as_of_training_dataset(
                        [session.get(Match, target_match_id)],
                        as_of_selector=selector,
                        prediction_cutoffs={
                            target_match_id: corrected_run.capture_observed_at + timedelta(seconds=1)
                        },
                        label_cutoff=datetime.now(timezone.utc),
                        feature_version="phase-e-test",
                        schema_version="phase-e-test",
                        feature_generation_version="phase-e-test",
                    )

                # Use observed_at that is after source_available_ts but before now
                # source_available_ts is the capture time which is in the past
                source_record = session.get(SourceRecord, latest_observation.source_record_id)
                # Use a time clearly in the past (30 seconds ago) which will be after source_available_ts
                # since the capture already completed - use larger delta to avoid race conditions
                observed_at = datetime.now(timezone.utc) - timedelta(seconds=30)
                # Double-check: ensure it's after source_available_ts
                if observed_at < source_record.source_available_ts:
                    observed_at = source_record.source_available_ts + timedelta(milliseconds=100)
                    # And ensure it's still in the past
                    now = datetime.now(timezone.utc)
                    if observed_at >= now:
                        observed_at = now - timedelta(seconds=30)

                finality_observation = persist_result_observation(
                    session,
                    result_observation_id=uuid4(),
                    match_id=completed_match_id,
                    result_data={"home_goals": 3, "away_goals": 1},
                    observed_at=observed_at,
                    observation_status="disputed",
                    source_record_id=latest_observation.source_record_id,
                    supersedes_observation_id=latest_observation.result_observation_id,
                    resolution_reason="synthetic integration provisional state",
                )
                provisional_observation = persist_result_observation(
                    session,
                    result_observation_id=uuid4(),
                    match_id=completed_match_id,
                    result_data={"home_goals": 3, "away_goals": 1},
                    observed_at=observed_at + timedelta(seconds=1),
                    observation_status="resolved",
                    source_record_id=latest_observation.source_record_id,
                    supersedes_observation_id=finality_observation.result_observation_id,
                    resolution_reason="synthetic integration final resolution",
                    resolved_at=observed_at + timedelta(seconds=2),
                    resolved_by="integration-test",
                )
                observation_ids.update((
                    finality_observation.result_observation_id,
                    provisional_observation.result_observation_id,
                ))
                assert finality_observation.observation_status == "disputed"
                assert provisional_observation.observation_status == "resolved"
                assert provisional_observation.supersedes_observation_id == finality_observation.result_observation_id
    finally:
        with Session(prospective_test_engine) as cleanup:
            with cleanup.begin():
                _assert_test_database(cleanup)
                if observation_ids:
                    cleanup.execute(delete(ResultObservation).where(
                        ResultObservation.result_observation_id.in_(observation_ids)
                    ))
                if source_record_ids:
                    cleanup.execute(delete(SourceRecord).where(
                        SourceRecord.source_record_id.in_(source_record_ids)
                    ))
                if match_ids:
                    cleanup.execute(delete(Match).where(Match.match_id.in_(match_ids)))
                if capture_ids:
                    cleanup.execute(delete(CaptureRun).where(CaptureRun.capture_id.in_(capture_ids)))
                if created_registry_keys:
                    cleanup.execute(delete(SourceRegistryEntry).where(
                        SourceRegistryEntry.source_key.in_(created_registry_keys)
                    ))