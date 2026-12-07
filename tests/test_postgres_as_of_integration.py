"""PostgreSQL integration coverage for M1-C as-of selection and feature generation.

These tests require TEST_DATABASE_URL to point only at sports_predictions_test.
Each test uses unique UUIDs and removes only rows it inserted.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
from sqlalchemy import delete, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.ingestion import (
    activate_model_version,
    persist_market_definition,
    persist_model_evaluation,
    persist_model_version,
    persist_feature_set,
    persist_prediction,
    persist_prediction_batch,
    persist_training_run,
)
from src.db.models import (
    ActiveModel,
    FeatureSet,
    Match,
    MarketDefinition as StoredMarketDefinition,
    ModelEvaluation,
    ModelFamily,
    ModelVersion,
    Prediction,
    PredictionAttempt,
    PredictionEvaluation,
    PredictionSettlement,
    ResultObservation,
    SourceRecord,
    TrainingRun,
)
from src.db.result_finality import capture_observation_time, derive_provider_result_finality
from src.db.session import create_test_session_factory
from src.api.schemas import SourceRecordResponse
from src.features.feature_builder import build_as_of_features_from_database
from src.features.training_data import (
    build_as_of_training_dataset_from_database,
    validate_training_dataset,
)
from src.models.training_configuration import (
    TRAINING_CONFIGURATION_VERSION,
    TrainingConfiguration,
)
from src.db.lifecycle import (
    PredictionEvaluationCriteria,
    evaluate_and_persist_market_predictions,
    persist_prediction_settlement,
    persist_qualification_decision,
)
from src.models import train_baseline
from src.prediction_service import generate_upcoming_predictions
from src.qualification import QualificationCriteria, QualificationDecision
from src.market_contracts import REQUIRED_MARKETS
from src.market_identity import MarketDefinition
from src.normalization.team_aliases import team_identity_evidence
from src.source_evidence import build_source_row_evidence
from src.temporal import PredictionMode


TEST_DATABASE_NAME = "sports_predictions_test"
EXPECTED_MIGRATION_HEAD = "0011_prediction_evaluation"
MARKET_DEFINITION = MarketDefinition(
    sport_code="football",
    market_code="OVER_UNDER_GOALS",
    variant_parameters={"line": 2.5, "period": "FULL_TIME"},
)


def _assert_test_database(session: Session) -> None:
    database_name = session.execute(text("SELECT current_database()")).scalar_one()
    if database_name != TEST_DATABASE_NAME:
        raise AssertionError(
            f"Refusing PostgreSQL test operation on unexpected database {database_name!r}"
        )


def test_upcoming_prediction_persists_unavailable_attempts_for_seven_markets(postgres_test_engine):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    scheduled_id = uuid4()
    cancelled_id = uuid4()
    match_ids = [scheduled_id, cancelled_id]
    attempts_written = False
    created_market_ids = []
    criteria = QualificationCriteria(
        version="integration-qualification-v1",
        minimum_validation_examples=20,
        maximum_validation_log_loss=1.0,
        maximum_calibration_error=0.1,
        minimum_feature_coverage=0.8,
        minimum_source_coverage=0.8,
        maximum_uncertainty=0.5,
    )
    try:
        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            for contract in REQUIRED_MARKETS.values():
                if session.get(StoredMarketDefinition, contract.identity_sha256) is None:
                    created_market_ids.append(contract.identity_sha256)
                persist_market_definition(session, contract.definition)
            session.add_all([
                Match(
                    match_id=scheduled_id,
                    sport="football",
                    league="integration",
                    season="integration",
                    home_team=f"Home {scheduled_id.hex[:8]}",
                    away_team=f"Away {scheduled_id.hex[:8]}",
                    event_time=now + timedelta(days=2),
                    status="scheduled",
                    created_at=now,
                    updated_at=now,
                ),
                Match(
                    match_id=cancelled_id,
                    sport="football",
                    league="integration",
                    season="integration",
                    home_team=f"Home {cancelled_id.hex[:8]}",
                    away_team=f"Away {cancelled_id.hex[:8]}",
                    event_time=now + timedelta(days=3),
                    status="cancelled",
                    created_at=now,
                    updated_at=now,
                ),
            ])
            session.flush()
            outputs = generate_upcoming_predictions(session, criteria=criteria, predicted_at=now)
            attempts = list(session.query(PredictionAttempt).filter_by(match_id=scheduled_id))
            cancelled_attempts = list(session.query(PredictionAttempt).filter_by(match_id=cancelled_id))
            assert len(outputs) == 1
            assert outputs[0].match_id == scheduled_id
            assert len(attempts) == 7
            assert cancelled_attempts == []
            assert all(item.status == "unavailable" for item in attempts)
            assert all(item.reasons == ["eligible_strict_model_missing"] for item in attempts)
            assert all(item.prediction_id is None and item.model_id is None for item in attempts)
            assert {item.market_identity_sha256 for item in attempts} == {
                contract.identity_sha256 for contract in REQUIRED_MARKETS.values()
            }
            attempts_written = True
            session.commit()
    finally:
        with Session(postgres_test_engine) as cleanup:
            _assert_test_database(cleanup)
            if attempts_written:
                cleanup.execute(delete(PredictionAttempt).where(PredictionAttempt.match_id.in_(match_ids)))
            cleanup.execute(delete(Match).where(Match.match_id.in_(match_ids)))
            if created_market_ids:
                cleanup.execute(delete(StoredMarketDefinition).where(
                    StoredMarketDefinition.identity_sha256.in_(created_market_ids)
                ))
            cleanup.commit()


def _training_lineage_values(
    *,
    training_run_id,
    dataset_path: Path,
    artifact_path: Path,
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
):
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    artifact_content_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    dataset_uri = f"local://integration/datasets/{dataset_sha256}.parquet"
    artifact_uri = f"local://integration/models/{artifact_content_hash}.json"
    code_revision = {"git_commit": "integration-test", "source_files_sha256": "a" * 64}
    runtime_versions = {"python": "3.13", "xgboost": "3.4.1"}
    configuration = TrainingConfiguration(
        configuration_version=TRAINING_CONFIGURATION_VERSION,
        algorithm="xgboost.xgb.train",
        model_type="xgboost",
        hyperparameters={"seed": 13, "nthread": 1},
        random_seed=13,
        feature_names=("home_elo", "away_elo", "home_form_last3", "away_form_last3"),
        target_definition={
            "market": "market_1_ou_25",
            "label_market": "O/U_2.5",
            "class_order": ["under", "over"],
            "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        },
        preprocessing={"missing_value_strategy": "replace with zero"},
        split_policy={
            "method": "chronological",
            "early_stopping_dataset": "validation",
            "final_metrics_dataset": "test_only",
        },
        dataset_reference={
            "dataset_uri": dataset_uri,
            "dataset_sha256": dataset_sha256,
            "training_run_id": str(training_run_id),
        },
        feature_contracts={
            "feature_versions": [feature_version],
            "schema_versions": [schema_version],
            "feature_generation_versions": [feature_generation_version],
            "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        },
        code_revision=code_revision,
        runtime_versions=runtime_versions,
        training_timestamp="2026-11-09T12:00:00+00:00",
    ).to_dict()
    configuration_reference = {
        "configuration": configuration,
        "configuration_sha256": hashlib.sha256(
            json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    training_data_reference = {
        "training_contract_version": "asof-training-v1",
        "dataset_uri": dataset_uri,
        "dataset_sha256": dataset_sha256,
        "training_configuration_sha256": configuration_reference["configuration_sha256"],
        "code_revision": code_revision,
        "runtime_versions": runtime_versions,
        "example_count": 1,
        "prediction_mode": "STRICT_PRE_MATCH",
        "label_market": "O/U_2.5",
        "market_key": "market_1_ou_25",
        "class_order": ["under", "over"],
        "sport_code": MARKET_DEFINITION.sport_code,
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        "market_definition": MARKET_DEFINITION.canonical_identity(),
        "feature_versions": [feature_version],
        "schema_versions": [schema_version],
        "feature_generation_versions": [feature_generation_version],
    }
    return {
        "dataset_sha256": dataset_sha256,
        "dataset_uri": dataset_uri,
        "artifact_content_hash": artifact_content_hash,
        "artifact_uri": artifact_uri,
        "training_data_reference": training_data_reference,
        "configuration_reference": configuration_reference,
    }


def _make_match(
    match_id,
    *,
    league,
    season,
    event_time,
    home_team,
    away_team,
    status,
    completed_at=None,
):
    return Match(
        match_id=match_id,
        sport="football",
        league=league,
        season=season,
        home_team=home_team,
        away_team=away_team,
        event_time=event_time,
        actual_start_at=completed_at - timedelta(hours=2) if completed_at else None,
        completed_at=completed_at,
        status=status,
    )


def _make_source(
    source_record_id,
    match_id,
    *,
    source,
    source_id,
    available_at,
    basis,
    ingest_at,
    raw_reference=None,
    source_available_ref=None,
    source_published_at=None,
    first_observed_at=None,
    snapshot_available_at=None,
):
    return SourceRecord(
        source_record_id=source_record_id,
        source=source,
        source_id=source_id,
        source_revision=1,
        match_id=match_id,
        source_event_ts=None,
        source_available_ts=available_at,
        source_published_ts=source_published_at,
        first_observed_at=first_observed_at,
        snapshot_available_at=snapshot_available_at,
        availability_basis=basis,
        source_available_ref=source_available_ref,
        ingest_ts=ingest_at,
        original_filename=f"{source_id}.json",
        parser_version="m1c3-integration",
        raw_reference=raw_reference,
    )


def _make_observation(
    observation_id,
    match_id,
    *,
    source_record_id,
    observed_at,
    home_goals,
    away_goals,
    supersedes=None,
    status="observed",
):
    resolved = status == "resolved"
    return ResultObservation(
        result_observation_id=observation_id,
        match_id=match_id,
        source_record_id=source_record_id,
        result_data={"home_goals": home_goals, "away_goals": away_goals},
        observed_at=observed_at,
        observation_status=status,
        supersedes_observation_id=supersedes,
        resolution_reason="M1-C.3 integration correction" if resolved else None,
        resolved_at=observed_at if resolved else None,
        resolved_by="integration-test" if resolved else None,
    )


@pytest.fixture(scope="session")
def postgres_test_engine():
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("TEST_DATABASE_URL is not configured; PostgreSQL integration tests skipped")
    try:
        factory = create_test_session_factory()
    except RuntimeError:
        pytest.skip("TEST_DATABASE_URL is not configured; PostgreSQL integration tests skipped")

    engine = factory.kw["bind"]
    if (
        engine.url.database != TEST_DATABASE_NAME
        or engine.url.host not in {"localhost", "127.0.0.1", "::1"}
        or engine.url.port != 5432
    ):
        engine.dispose()
        pytest.fail("TEST_DATABASE_URL must target sports_predictions_test on localhost:5432")

    try:
        with engine.connect() as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                database_name, server_version = connection.execute(
                    text("SELECT current_database(), version()")
                ).one()
                if database_name != TEST_DATABASE_NAME:
                    pytest.fail("Connected database identity is not sports_predictions_test")
                if not server_version.startswith("PostgreSQL 18"):
                    pytest.fail("PostgreSQL integration tests require PostgreSQL 18")
                revision = connection.execute(
                    text("SELECT version_num FROM public.alembic_version")
                ).scalar_one_or_none()
                if revision != EXPECTED_MIGRATION_HEAD:
                    pytest.fail(
                        f"Test database migration revision is {revision!r}; "
                        f"expected {EXPECTED_MIGRATION_HEAD!r}"
                    )
    except SQLAlchemyError:
        engine.dispose()
        pytest.skip("TEST_DATABASE_URL is unreachable; PostgreSQL integration tests skipped")

    yield engine
    engine.dispose()


def _seed_rows(engine, matches, sources, observations):
    matches_by_id = {match.match_id: match for match in matches}
    observations_by_source = {
        observation.source_record_id: observation
        for observation in observations
        if observation.source_record_id is not None
    }
    for source in sources:
        match = matches_by_id.get(source.match_id)
        if match is None:
            continue
        source.source = "football-data.co.uk"
        try:
            reference = json.loads(source.raw_reference) if isinstance(source.raw_reference, str) else dict(source.raw_reference or {})
        except (TypeError, ValueError):
            reference = {}
        snapshot_id = reference.get("source_snapshot_id") or f"test-snapshot:{source.source}:{source.source_id}"
        snapshot_sha256 = reference.get("source_snapshot_sha256") or reference.get("snapshot_sha256") or "a" * 64
        source_event_time = source.source_event_ts or match.event_time
        source.source_event_ts = source_event_time
        raw_row = {
            "Date": source_event_time.date().isoformat(),
            "Time": source_event_time.strftime("%H:%M"),
            "HomeTeam": match.home_team,
            "AwayTeam": match.away_team,
            "FTHG": str(observations_by_source[source.source_record_id].result_data["home_goals"])
            if source.source_record_id in observations_by_source else None,
            "FTAG": str(observations_by_source[source.source_record_id].result_data["away_goals"])
            if source.source_record_id in observations_by_source else None,
        }
        evidence = build_source_row_evidence(
            source=source.source,
            legacy_source_id=source.source_id,
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository="test/integration",
            source_file_path=f"{source.source_id}.json",
            filename=f"{source.source_id}.json",
            row_locator={"type": "integration-source-record", "value": str(source.source_record_id)},
            raw_row_content=raw_row,
            availability={
                "status": "unknown" if source.source_available_ts is None else "verified",
                "basis": source.availability_basis,
                "available_at": source.source_available_ts.isoformat() if source.source_available_ts else None,
            },
            logical_identity_unavailable_reason="integration fixture has no provider logical identity",
            adapter_enrichment={
                "team_identity": {
                    "home": team_identity_evidence(match.home_team),
                    "away": team_identity_evidence(match.away_team),
                }
            },
        )
        reference.update({
            "source_snapshot_id": snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "source_event_date_raw": raw_row["Date"],
            "source_event_time_raw": raw_row["Time"],
            "venue_timezone": "UTC",
            "timezone_resolution_basis": "integration fixture explicit UTC",
            "source_row_evidence": evidence,
        })
        source.raw_reference = json.dumps(reference, sort_keys=True)

    sources_by_id = {source.source_record_id: source for source in sources}
    for observation in observations:
        source = sources_by_id.get(observation.source_record_id)
        if source is None:
            continue
        result_data = dict(observation.result_data)
        result_data["observation_time_evidence"] = capture_observation_time(observation.observed_at)
        result_data["result_finality"] = derive_provider_result_finality(
            source=source.source,
            source_record_id=source.source_record_id,
            raw_reference=source.raw_reference,
            result_data=result_data,
        )
        observation.result_data = result_data

    with Session(engine) as session:
        with session.begin():
            _assert_test_database(session)
            session.add_all(matches)
            session.flush()
            session.add_all(sources)
            session.flush()
            for observation in observations:
                session.add(observation)
                session.flush()


def _cleanup_rows(
    engine,
    match_ids,
    source_ids,
    observation_ids,
    feature_set_ids=(),
    prediction_ids=(),
    model_ids=(),
    training_run_ids=(),
    market_identity_ids=(),
):
    with Session(engine) as session:
        with session.begin():
            _assert_test_database(session)
            if prediction_ids:
                session.execute(delete(Prediction).where(
                    Prediction.prediction_id.in_(prediction_ids)
                ))
            if feature_set_ids:
                session.execute(delete(FeatureSet).where(
                    FeatureSet.feature_set_id.in_(feature_set_ids)
                ))
            if model_ids:
                session.execute(delete(ActiveModel).where(ActiveModel.model_id.in_([
                    model_id for model_id, _ in model_ids
                ])))
                session.execute(delete(ModelEvaluation).where(ModelEvaluation.model_id.in_([
                    model_id for model_id, _ in model_ids
                ])))
            if model_ids:
                for model_id, model_version in model_ids:
                    session.execute(delete(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.model_version == model_version,
                    ))
                session.execute(delete(ModelFamily).where(
                    ModelFamily.model_id.in_([model_id for model_id, _ in model_ids])
                ))
            if training_run_ids:
                session.execute(delete(TrainingRun).where(
                    TrainingRun.training_run_id.in_(training_run_ids)
                ))
            if observation_ids:
                session.execute(delete(ResultObservation).where(
                    ResultObservation.result_observation_id.in_(observation_ids)
                ))
            if source_ids:
                session.execute(delete(SourceRecord).where(
                    SourceRecord.source_record_id.in_(source_ids)
                ))
            if match_ids:
                session.execute(delete(Match).where(Match.match_id.in_(match_ids)))
            if market_identity_ids:
                session.execute(delete(StoredMarketDefinition).where(
                    StoredMarketDefinition.identity_sha256.in_(market_identity_ids)
                ))


def test_postgres_repository_reconstructs_cutoff_state_and_preserves_evidence(postgres_test_engine):
    run_id = uuid4().hex
    target_id = uuid4()
    history_id = uuid4()
    other_history_id = uuid4()
    target_time = datetime(2025, 12, 1, 12, 0, tzinfo=timezone.utc)
    early_cutoff = datetime(2025, 12, 1, 10, 0, tzinfo=timezone.utc)
    later_cutoff = datetime(2025, 12, 1, 11, 45, tzinfo=timezone.utc)
    initial_available = early_cutoff - timedelta(minutes=10)
    correction_available = early_cutoff + timedelta(minutes=30)
    ingested_at = datetime.now(timezone.utc)

    target = _make_match(
        target_id,
        league=f"m1c3-target-{run_id}",
        season="test",
        event_time=target_time,
        home_team="Target Home",
        away_team="Target Away",
        status="scheduled",
    )
    history = _make_match(
        history_id,
        league="m1c3-history",
        season="test",
        event_time=datetime(2025, 11, 1, 15, 0, tzinfo=timezone.utc),
        home_team="Historical Home",
        away_team="Historical Away",
        status="completed",
        completed_at=datetime(2025, 11, 1, 17, 0, tzinfo=timezone.utc),
    )
    other_history = _make_match(
        other_history_id,
        league="m1c3-history",
        season="test",
        event_time=datetime(2025, 10, 20, 15, 0, tzinfo=timezone.utc),
        home_team="Other Home",
        away_team="Other Away",
        status="completed",
        completed_at=datetime(2025, 10, 20, 17, 0, tzinfo=timezone.utc),
    )

    first_id, snapshot_id, unknown_id, late_id, target_source_id = (uuid4() for _ in range(5))
    first_source = _make_source(
        first_id, history_id, source="first-seen", source_id=f"first:{run_id}",
        available_at=initial_available, basis="first_observed", first_observed_at=initial_available,
        ingest_at=ingested_at, source_available_ref=f"first-observed:{run_id}",
    )
    snapshot_reference = json.dumps({
        "source_snapshot_id": f"snapshot:{run_id}",
        "source_snapshot_sha256": "a" * 64,
        "source_commit_sha": f"commit:{run_id}",
    })
    snapshot_source = _make_source(
        snapshot_id, history_id, source="snapshot", source_id=f"snapshot:{run_id}",
        available_at=initial_available, basis="snapshot", snapshot_available_at=initial_available,
        ingest_at=ingested_at, source_available_ref=f"commit:{run_id}",
        raw_reference=snapshot_reference,
    )
    unknown_source = _make_source(
        unknown_id, history_id, source="unknown", source_id=f"unknown:{run_id}",
        available_at=None, basis=None, ingest_at=ingested_at,
    )
    late_source = _make_source(
        late_id, history_id, source="late", source_id=f"late:{run_id}",
        available_at=correction_available, basis="verified_access", ingest_at=ingested_at,
        source_available_ref=f"access:{run_id}",
    )
    target_source = _make_source(
        target_source_id, target_id, source="target", source_id=f"target:{run_id}",
        available_at=early_cutoff, basis="verified_access", ingest_at=ingested_at,
        source_available_ref=f"target-access:{run_id}",
    )

    first_obs_id, correction_obs_id, target_obs_id = uuid4(), uuid4(), uuid4()
    first_observation = _make_observation(
        first_obs_id, history_id, source_record_id=first_id,
        observed_at=initial_available, home_goals=1, away_goals=0,
    )
    correction_observation = _make_observation(
        correction_obs_id, history_id, source_record_id=late_id,
        observed_at=correction_available, home_goals=0, away_goals=2,
        supersedes=first_obs_id, status="resolved",
    )
    target_observation = _make_observation(
        target_obs_id, target_id, source_record_id=target_source_id,
        observed_at=early_cutoff, home_goals=5, away_goals=0,
    )

    match_ids = [target_id, history_id, other_history_id]
    source_ids = [first_id, snapshot_id, unknown_id, late_id, target_source_id]
    observation_ids = [first_obs_id, correction_obs_id, target_obs_id]
    _seed_rows(
        postgres_test_engine,
        [target, history, other_history],
        [first_source, snapshot_source, unknown_source, late_source, target_source],
        [first_observation, correction_observation, target_observation],
    )
    try:
        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            repository = AsOfSelectionRepository(session)
            service = AsOfSelectionService(repository)
            early = service.select(
                target_id,
                prediction_cutoff=early_cutoff,
                prediction_mode="STRICT_PRE_MATCH",
            )
            repeated = service.select(
                target_id,
                prediction_cutoff=early_cutoff,
                prediction_mode="STRICT_PRE_MATCH",
            )
            later = service.select(
                target_id,
                prediction_cutoff=later_cutoff,
                prediction_mode="STRICT_PRE_MATCH",
            )

        selected_source_ids = {row.source_record_id for row in early.selected_source_records}
        assert selected_source_ids == {first_id, snapshot_id}
        first_selected = next(row for row in early.selected_source_records if row.source_record_id == first_id)
        assert first_selected.source_available_at.utcoffset() == timedelta(0)
        snapshot_selected = next(row for row in early.selected_source_records if row.source_record_id == snapshot_id)
        assert snapshot_selected.source_snapshot_id == f"snapshot:{run_id}"
        assert snapshot_selected.source_snapshot_sha256 == "a" * 64
        assert snapshot_selected.source_available_ref == f"commit:{run_id}"
        assert early.selected_result_observations[0].result_observation_id == first_obs_id
        assert correction_obs_id in {row.record_id for row in early.excluded_result_observations}
        assert target_obs_id in {row.record_id for row in early.excluded_result_observations}
        assert unknown_id in {row.record_id for row in early.excluded_source_records}
        assert late_id in {row.record_id for row in early.excluded_source_records}
        assert [row.source_record_id for row in early.selected_source_records] == [
            row.source_record_id for row in repeated.selected_source_records
        ]
        assert later.selected_result_observations[0].result_observation_id == correction_obs_id
        assert first_obs_id in {row.record_id for row in later.excluded_result_observations}
        assert early.selected_result_observations[0].observed_at.utcoffset() == timedelta(0)
        assert early.selected_result_observations[0].availability_status == "verified"

        retrospective = service.select(
            target_id,
            prediction_cutoff=early_cutoff,
            prediction_mode="RETROSPECTIVE_RESEARCH",
        )
        assert unknown_id in {row.source_record_id for row in retrospective.selected_source_records}
        assert next(
            row for row in retrospective.selected_source_records if row.source_record_id == unknown_id
        ).availability_status == "unknown"
    finally:
        _cleanup_rows(postgres_test_engine, match_ids, source_ids, observation_ids)


def test_postgres_snapshot_identity_is_distinct_from_legacy_source_id(postgres_test_engine):
    run_id = uuid4().hex
    match_id = uuid4()
    target_id = uuid4()
    cutoff = datetime(2025, 12, 1, 20, 0, tzinfo=timezone.utc)
    ingest_at = datetime.now(timezone.utc)
    match = _make_match(
        match_id,
        league=f"m1c62-identity-{run_id}",
        season="test",
        event_time=datetime(2025, 12, 1, 12, 0, tzinfo=timezone.utc),
        home_team="Identity Home",
        away_team="Identity Away",
        status="completed",
        completed_at=datetime(2025, 12, 1, 14, 0, tzinfo=timezone.utc),
    )
    target = _make_match(
        target_id,
        league=f"m1c62-target-{run_id}",
        season="test",
        event_time=datetime(2025, 12, 2, 12, 0, tzinfo=timezone.utc),
        home_team="Target Home",
        away_team="Target Away",
        status="scheduled",
    )
    sources = []
    observations = []
    for index in range(2):
        source_record_id = uuid4()
        snapshot_id = f"snapshot:{run_id}:{index}"
        snapshot_sha256 = f"{index + 1:x}" * 64
        evidence = build_source_row_evidence(
            source="provider-evidence-test",
            legacy_source_id="season.json:0",
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository="test/provider",
            source_file_path="season.json",
            filename="season.json",
            row_locator={"type": "array_index", "value": 0},
            raw_row_content={"home": "Identity Home", "away": "Identity Away", "score": index},
            availability={"status": "verified", "basis": "verified_access"},
            logical_identity_unavailable_reason="fixture provides no provider logical ID",
        )
        raw_reference = json.dumps({
            "source_snapshot_id": snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "source_row_evidence": evidence,
        }, sort_keys=True)
        source = _make_source(
            source_record_id,
            match_id,
            source="provider-evidence-test",
            source_id="season.json:0",
            available_at=cutoff,
            basis="verified_access",
            ingest_at=ingest_at,
            source_available_ref=f"access:{index}",
            raw_reference=raw_reference,
        )
        source._source_id = evidence["identity"]["snapshot_scoped_row_id"]
        sources.append(source)
        observations.append(_make_observation(
            uuid4(),
            match_id,
            source_record_id=source_record_id,
            observed_at=cutoff,
            home_goals=1,
            away_goals=0,
        ))

    target_source_id = uuid4()
    target_source = _make_source(
        target_source_id,
        target_id,
        source="target-metadata-test",
        source_id=f"target:{run_id}",
        available_at=cutoff,
        basis="verified_access",
        ingest_at=ingest_at,
        source_available_ref=f"target-access:{run_id}",
    )
    sources.append(target_source)

    match_ids = [match_id, target_id]
    source_ids = [source.source_record_id for source in sources]
    historical_source_ids = [source.source_record_id for source in sources[:2]]
    stored_source_ids = {source._source_id for source in sources}
    observation_ids = [observation.result_observation_id for observation in observations]
    _seed_rows(postgres_test_engine, [match, target], sources, observations)
    try:
        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            stored = [session.get(SourceRecord, source_id) for source_id in historical_source_ids]
            assert [record.source_id for record in stored] == ["season.json:0", "season.json:0"]
            assert len({record._source_id for record in stored}) == 2
            assert [
                SourceRecordResponse.model_validate(record).source_id
                for record in stored
            ] == ["season.json:0", "season.json:0"]
            sql_source_ids = session.execute(
                text("SELECT source_id FROM source_record WHERE source_record_id = ANY(:ids) ORDER BY source_id"),
                {"ids": source_ids},
            ).scalars().all()
            assert set(sql_source_ids) == stored_source_ids
            assert all(
                record.source_record.source_id == "season.json:0"
                for record in [session.get(ResultObservation, observation_id) for observation_id in observation_ids]
            )

        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            service = AsOfSelectionService(AsOfSelectionRepository(session))
            selection = service.select(
                    target_id,
                prediction_cutoff=cutoff,
                prediction_mode="STRICT_PRE_MATCH",
            )
        assert {row.source_record_id for row in selection.selected_source_records} == set(historical_source_ids)
        assert len(selection.selected_result_observations) == 2
        assert not any(issue.code == "ambiguous_source_revision" for issue in selection.unresolved_issues)
    finally:
        _cleanup_rows(postgres_test_engine, match_ids, source_ids, observation_ids)


def test_postgres_feature_builder_uses_database_asof_history(postgres_test_engine, tmp_path, monkeypatch):
    run_id = uuid4().hex
    target_id = uuid4()
    target_time = datetime(2025, 12, 1, 12, 0, tzinfo=timezone.utc)
    cutoff = datetime(2025, 12, 1, 10, 0, tzinfo=timezone.utc)
    ingested_at = datetime.now(timezone.utc)
    target_league = f"m1c3-feature-{run_id}"
    target = _make_match(
        target_id,
        league=target_league,
        season="test",
        event_time=target_time,
        home_team="Team A",
        away_team="Team Z",
        status="scheduled",
    )
    historical_matches = [
        _make_match(uuid4(), league="m1c3-history", season="test",
                    event_time=datetime(2025, 10, 1, 15, 0, tzinfo=timezone.utc),
                    home_team="Team A", away_team="Team B", status="completed",
                    completed_at=datetime(2025, 10, 1, 17, 0, tzinfo=timezone.utc)),
        _make_match(uuid4(), league="m1c3-history", season="test",
                    event_time=datetime(2025, 10, 10, 15, 0, tzinfo=timezone.utc),
                    home_team="Team C", away_team="Team A", status="completed",
                    completed_at=datetime(2025, 10, 10, 17, 0, tzinfo=timezone.utc)),
        _make_match(uuid4(), league="m1c3-history", season="test",
                    event_time=datetime(2025, 10, 20, 15, 0, tzinfo=timezone.utc),
                    home_team="Team A", away_team="Team D", status="completed",
                    completed_at=datetime(2025, 10, 20, 17, 0, tzinfo=timezone.utc)),
    ]
    sources = []
    observations = []
    target_source = _make_source(
        uuid4(),
        target_id,
        source="target-metadata",
        source_id=f"target:{run_id}",
        available_at=cutoff,
        basis="verified_access",
        ingest_at=ingested_at,
        source_available_ref=f"target-access:{run_id}",
    )
    sources.append(target_source)
    target_label_source_id = uuid4()
    target_label_source = _make_source(
        target_label_source_id,
        target_id,
        source="target-result",
        source_id=f"target-result:{run_id}",
        available_at=target_time + timedelta(hours=1),
        basis="verified_access",
        ingest_at=ingested_at,
        source_available_ref=f"target-result-access:{run_id}",
    )
    sources.append(target_label_source)
    for index, (match, score) in enumerate(zip(historical_matches, [(3, 0), (0, 1), (1, 1)])):
        source_record_id = uuid4()
        snapshot_id = f"snapshot:{run_id}:{index}"
        sources.append(_make_source(
            source_record_id,
            match.match_id,
            source="test-provider",
            source_id=f"history:{run_id}:{index}",
            available_at=cutoff - timedelta(days=1),
            basis="verified_access",
            ingest_at=ingested_at,
            source_available_ref=f"access:{run_id}:{index}",
            raw_reference=json.dumps({
                "source_snapshot_id": snapshot_id,
                "source_snapshot_sha256": f"{index + 1:x}" * 64,
            }),
        ))
        observations.append(_make_observation(
            uuid4(),
            match.match_id,
            source_record_id=source_record_id,
            observed_at=cutoff - timedelta(days=1),
            home_goals=score[0],
            away_goals=score[1],
        ))
    target_label_observation = _make_observation(
        uuid4(),
        target_id,
        source_record_id=target_label_source_id,
        observed_at=target_time + timedelta(hours=1, minutes=5),
        home_goals=2,
        away_goals=1,
    )
    target_label_observation_id = target_label_observation.result_observation_id
    observations.append(target_label_observation)

    match_ids = [target_id, *(match.match_id for match in historical_matches)]
    source_ids = [source.source_record_id for source in sources]
    observation_ids = [observation.result_observation_id for observation in observations]
    feature_set_id, prediction_id = uuid4(), uuid4()
    retrospective_feature_set_id, retrospective_prediction_id = uuid4(), uuid4()
    model_id, model_version = uuid4(), "integration-v1"
    training_run_id = uuid4()
    market_created = False
    market_committed = False
    _seed_rows(postgres_test_engine, [target, *historical_matches], sources, observations)
    try:
        first = build_as_of_features_from_database(
            tmp_path / "features-a.parquet",
            prediction_cutoffs={str(target_id): cutoff},
            prediction_mode="STRICT_PRE_MATCH",
            feature_version="elo-form-v1",
            schema_version="feature-schema-v1",
            feature_generation_version="integration-test",
            database_url=os.environ["TEST_DATABASE_URL"],
            league=target_league,
            season="test",
        )
        second = build_as_of_features_from_database(
            tmp_path / "features-b.parquet",
            prediction_cutoffs={str(target_id): cutoff},
            prediction_mode="STRICT_PRE_MATCH",
            feature_version="elo-form-v1",
            schema_version="feature-schema-v1",
            feature_generation_version="integration-test",
            database_url=os.environ["TEST_DATABASE_URL"],
            league=target_league,
            season="test",
        )
        retrospective = build_as_of_features_from_database(
            tmp_path / "features-retrospective.parquet",
            prediction_cutoffs={str(target_id): cutoff},
            prediction_mode="RETROSPECTIVE_RESEARCH",
            feature_version="elo-form-v1",
            schema_version="feature-schema-v1",
            feature_generation_version="integration-test",
            database_url=os.environ["TEST_DATABASE_URL"],
            league=target_league,
            season="test",
        )
        training_dataset = build_as_of_training_dataset_from_database(
            tmp_path / "training-dataset.parquet",
            prediction_cutoffs={str(target_id): cutoff},
            label_cutoff=target_time + timedelta(hours=4),
            feature_version="elo-form-v1",
            schema_version="feature-schema-v1",
            feature_generation_version="integration-test",
            database_url=os.environ["TEST_DATABASE_URL"],
            league=target_league,
            season="test",
        )

        assert len(first) == 1
        row = first.iloc[0]
        assert row["match_id"] == str(target_id)
        assert row["prediction_mode"] == "STRICT_PRE_MATCH"
        assert row["prediction_cutoff"] == cutoff.isoformat()
        assert row["home_elo"] != 1500.0
        assert row["home_form_last3"] == pytest.approx(7 / 3)
        assert len(json.loads(row["source_record_ids_json"])) == len(historical_matches)
        assert len(json.loads(row["result_observation_ids_json"])) == 3
        assert first.to_dict(orient="records") == second.to_dict(orient="records")
        assert retrospective.iloc[0]["prediction_mode"] == "RETROSPECTIVE_RESEARCH"
        assert json.loads(retrospective.iloc[0]["source_data_reference_json"])["prediction_mode"] == (
            "RETROSPECTIVE_RESEARCH"
        )
        validated_training = validate_training_dataset(training_dataset)
        assert len(validated_training) == 1
        training_row = validated_training.iloc[0]
        assert training_row["label_value"] == 1
        assert training_row["prediction_cutoff"] == cutoff.isoformat()
        assert training_row["label_cutoff"] == (target_time + timedelta(hours=4)).isoformat()
        label_evidence = json.loads(training_row["label_evidence_json"])
        assert label_evidence["result_observations"][0]["result_observation_id"] == str(
            target_label_observation_id
        )
        assert str(target_label_source_id) not in json.loads(
            training_row["source_record_ids_json"]
        )
        assert pd.read_parquet(tmp_path / "features-a.parquet").loc[0, "match_id"] == str(target_id)

        strict_row = first.iloc[0]
        retrospective_row = retrospective.iloc[0]
        artifact_path = tmp_path / "integration-model.json"
        artifact_path.write_bytes(b"integration-test-model")
        lineage = _training_lineage_values(
            training_run_id=training_run_id,
            dataset_path=tmp_path / "training-dataset.parquet",
            artifact_path=artifact_path,
            feature_version="elo-form-v1",
            schema_version="feature-schema-v1",
            feature_generation_version="integration-test",
        )
        uri_to_path = {
            lineage["dataset_uri"]: tmp_path / "training-dataset.parquet",
            lineage["artifact_uri"]: artifact_path,
        }
        monkeypatch.setattr(
            "src.db.ingestion.resolve_local_artifact_uri",
            lambda uri: uri_to_path[uri],
        )
        training_data_reference = lineage["training_data_reference"]
        configuration_reference = lineage["configuration_reference"]
        artifact_content_hash = lineage["artifact_content_hash"]

        def persistence_args(row, feature_set_id, prediction_id, mode):
            return {
                "match_id": target_id,
                "feature_set_id": feature_set_id,
                "feature_version": "elo-form-v1",
                "feature_generation_version": "integration-test",
                "source_data_reference": json.loads(row["source_data_reference_json"]),
                "schema_version": "feature-schema-v1",
                "feature_payload": {
                    name: None if pd.isna(row[name]) else float(row[name])
                    for name in ("home_elo", "away_elo", "home_form_last3", "away_form_last3")
                },
                "model_id": model_id,
                "model_version": model_version,
                "model_type": "xgboost",
                "training_run_id": training_run_id,
                "training_data_reference": training_data_reference,
                "artifact_reference": lineage["artifact_uri"],
                "configuration_reference": configuration_reference,
                "artifact_content_hash": artifact_content_hash,
                "feature_schema_version": "feature-schema-v1",
                "evaluation_status": "unevaluated",
                "prediction_id": prediction_id,
                "prediction_cutoff": cutoff,
                "predicted_at": cutoff + timedelta(minutes=5),
                "prediction": "over_2_5",
                "probabilities": {"over": 0.61, "under": 0.39},
                "confidence": 0.61,
                "status": "generated",
                "prediction_mode": mode,
                "scheduled_event_time_at_cutoff": datetime.fromisoformat(row["scheduled_event_time"]),
            }

        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                now = datetime.now(timezone.utc)
                market_created = session.get(StoredMarketDefinition, MARKET_DEFINITION.identity_sha256) is None
                persist_market_definition(session, MARKET_DEFINITION)
                persist_training_run(
                    session,
                    training_run_id=training_run_id,
                    training_data_reference=training_data_reference,
                    configuration_reference=configuration_reference,
                    configuration_sha256=configuration_reference["configuration_sha256"],
                    started_at=now - timedelta(minutes=5),
                    finished_at=now - timedelta(minutes=1),
                    market_identity_sha256=MARKET_DEFINITION.identity_sha256,
                )
                feature_set, _, prediction = persist_prediction_batch(
                    session,
                    **persistence_args(strict_row, feature_set_id, prediction_id, "STRICT_PRE_MATCH"),
                )
                retrospective_feature_set, _, retrospective_prediction = persist_prediction_batch(
                    session,
                    **persistence_args(
                        retrospective_row,
                        retrospective_feature_set_id,
                        retrospective_prediction_id,
                        "RETROSPECTIVE_RESEARCH",
                    ),
                )
                source_data_reference = json.loads(strict_row["source_data_reference_json"])
                assert feature_set.source_data_reference == source_data_reference
                assert feature_set.prediction_mode == "STRICT_PRE_MATCH"
                assert feature_set.scheduled_event_time_at_cutoff == target_time
                assert prediction.prediction_mode == "STRICT_PRE_MATCH"
                assert retrospective_feature_set.prediction_mode == "RETROSPECTIVE_RESEARCH"
                assert retrospective_prediction.prediction_mode == "RETROSPECTIVE_RESEARCH"
        market_committed = True

        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            persisted_feature_set = session.get(FeatureSet, feature_set_id)
            persisted_prediction = session.get(Prediction, prediction_id)
            persisted_retrospective_feature_set = session.get(FeatureSet, retrospective_feature_set_id)
            persisted_retrospective_prediction = session.get(Prediction, retrospective_prediction_id)
            assert persisted_feature_set.source_data_reference == source_data_reference
            assert persisted_feature_set.prediction_mode == "STRICT_PRE_MATCH"
            assert persisted_feature_set.scheduled_event_time_at_cutoff == target_time
            assert persisted_prediction.prediction_mode == "STRICT_PRE_MATCH"
            assert persisted_prediction.prediction_cutoff == cutoff
            assert persisted_retrospective_feature_set.prediction_mode == "RETROSPECTIVE_RESEARCH"
            assert persisted_retrospective_prediction.prediction_mode == "RETROSPECTIVE_RESEARCH"
    finally:
        _cleanup_rows(
            postgres_test_engine,
            match_ids,
            source_ids,
            observation_ids,
            feature_set_ids=[feature_set_id, retrospective_feature_set_id],
            prediction_ids=[prediction_id, retrospective_prediction_id],
            model_ids=[(model_id, model_version)],
            training_run_ids=[training_run_id],
            market_identity_ids=[MARKET_DEFINITION.identity_sha256] if market_created and market_committed else [],
        )


def test_postgres_enforces_same_match_supersession_fk(postgres_test_engine):
    match_a_id, match_b_id = uuid4(), uuid4()
    first_observation_id, invalid_observation_id = uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    match_a = _make_match(
        match_a_id,
        league="m1c3-fk",
        season="test",
        event_time=now - timedelta(days=2),
        home_team="A",
        away_team="B",
        status="completed",
    )
    match_b = _make_match(
        match_b_id,
        league="m1c3-fk",
        season="test",
        event_time=now - timedelta(days=1),
        home_team="C",
        away_team="D",
        status="completed",
    )

    with Session(postgres_test_engine) as session:
        outer_transaction = session.begin()
        try:
            _assert_test_database(session)
            session.add_all([match_a, match_b])
            session.flush()
            first = _make_observation(
                first_observation_id,
                match_a_id,
                source_record_id=None,
                observed_at=now,
                home_goals=1,
                away_goals=0,
            )
            session.add(first)
            session.flush()
            invalid = _make_observation(
                invalid_observation_id,
                match_b_id,
                source_record_id=None,
                observed_at=now,
                home_goals=2,
                away_goals=0,
                supersedes=first_observation_id,
                status="resolved",
            )
            savepoint = session.begin_nested()
            try:
                session.add(invalid)
                session.flush()
            except IntegrityError:
                savepoint.rollback()
            else:
                savepoint.rollback()
                pytest.fail("PostgreSQL accepted a cross-match supersession reference")
        finally:
            if outer_transaction.is_active:
                outer_transaction.rollback()


def test_postgres_persists_model_evaluation_and_active_version_lineage(
    postgres_test_engine, tmp_path, monkeypatch
):
    model_id, training_run_id = uuid4(), uuid4()
    model_version = "lineage-test-v1"
    evaluation_id = uuid4()
    dataset_path = tmp_path / "training-dataset.parquet"
    dataset_path.write_bytes(b"integration training dataset")
    artifact_path = tmp_path / "model.json"
    artifact_path.write_bytes(b"integration registered model")
    evaluation_path = tmp_path / "evaluation-dataset.parquet"
    evaluation_path.write_bytes(b"integration evaluation dataset")
    lineage = _training_lineage_values(
        training_run_id=training_run_id,
        dataset_path=dataset_path,
        artifact_path=artifact_path,
        feature_version="elo-form-v1",
        schema_version="feature-schema-v1",
        feature_generation_version="integration-test",
    )
    dataset_sha256 = lineage["dataset_sha256"]
    artifact_sha256 = lineage["artifact_content_hash"]
    evaluation_sha256 = hashlib.sha256(evaluation_path.read_bytes()).hexdigest()
    uri_to_path = {
        lineage["dataset_uri"]: dataset_path,
        lineage["artifact_uri"]: artifact_path,
    }
    monkeypatch.setattr(
        "src.db.ingestion.resolve_local_artifact_uri",
        lambda uri: uri_to_path[uri],
    )
    training_data_reference = lineage["training_data_reference"]
    configuration_reference = lineage["configuration_reference"]
    evaluation_data_reference = {
        "dataset_sha256": evaluation_sha256,
        "training_dataset_sha256": dataset_sha256,
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        "match_ids": [str(uuid4())],
    }
    now = datetime.now(timezone.utc)
    market_created = False
    market_committed = False
    try:
        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                market_created = session.get(StoredMarketDefinition, MARKET_DEFINITION.identity_sha256) is None
                persist_market_definition(session, MARKET_DEFINITION)
                persist_training_run(
                    session,
                    training_run_id=training_run_id,
                    training_data_reference=training_data_reference,
                    configuration_reference=configuration_reference,
                    configuration_sha256=configuration_reference["configuration_sha256"],
                    started_at=now - timedelta(minutes=10),
                    finished_at=now - timedelta(minutes=5),
                    market_identity_sha256=MARKET_DEFINITION.identity_sha256,
                )
                model = persist_model_version(
                    session,
                    model_id=model_id,
                    model_version=model_version,
                    model_type="xgboost",
                    feature_version="elo-form-v1",
                    training_run_id=training_run_id,
                    training_data_reference=training_data_reference,
                    artifact_reference=lineage["artifact_uri"],
                    configuration_reference=configuration_reference,
                    artifact_content_hash=artifact_sha256,
                    feature_schema_version="feature-schema-v1",
                    market_identity_sha256=MARKET_DEFINITION.identity_sha256,
                )
                evaluation = persist_model_evaluation(
                    session,
                    evaluation_id=evaluation_id,
                    model_id=model_id,
                    model_version=model_version,
                    training_run_id=training_run_id,
                    artifact_content_hash=artifact_sha256,
                    training_dataset_sha256=dataset_sha256,
                    evaluation_dataset_sha256=evaluation_sha256,
                    evaluation_data_reference=evaluation_data_reference,
                    evaluation_period_start=now - timedelta(days=30),
                    evaluation_period_end=now - timedelta(days=1),
                    split_policy={
                        "method": "chronological",
                        "final_holdout_only": True,
                        "early_stopping_dataset": "validation",
                        "final_metrics_dataset": "test_only",
                    },
                    metrics={"log_loss": 0.42, "brier_score": 0.14},
                    evaluation_configuration={"seed": 21, "final_holdout_only": True},
                    feature_contracts={
                        "feature_version": "elo-form-v1",
                        "schema_version": "feature-schema-v1",
                    },
                    evaluation_status="passed",
                    market_identity_sha256=MARKET_DEFINITION.identity_sha256,
                )
                active = activate_model_version(
                    session,
                    model_id=model_id,
                    model_version=model_version,
                    evaluation_id=evaluation_id,
                    activated_at=now,
                    activated_by="integration-test",
                    activation_reason="passed lineage integration evaluation",
                )
                assert model.evaluation_status == "passed"
                assert evaluation.artifact_content_hash == artifact_sha256
                assert active.evaluation_id == evaluation_id
        market_committed = True

        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            stored_model = session.get(ModelVersion, (model_id, model_version))
            stored_training_run = session.get(TrainingRun, training_run_id)
            stored_evaluation = session.get(ModelEvaluation, evaluation_id)
            stored_active = session.get(ActiveModel, model_id)
            assert stored_model.artifact_content_hash == artifact_sha256
            assert stored_model.feature_schema_version == "feature-schema-v1"
            assert stored_training_run.dataset_sha256 == dataset_sha256
            assert stored_evaluation.evaluation_data_reference == evaluation_data_reference
            assert stored_active.model_version == model_version
            assert stored_active.evaluation_id == evaluation_id
    finally:
        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                session.execute(delete(ActiveModel).where(ActiveModel.model_id == model_id))
                session.execute(delete(ModelEvaluation).where(ModelEvaluation.model_id == model_id))
                session.execute(delete(ModelVersion).where(ModelVersion.model_id == model_id))
                session.execute(delete(ModelFamily).where(ModelFamily.model_id == model_id))
                session.execute(delete(TrainingRun).where(TrainingRun.training_run_id == training_run_id))
                if market_created and market_committed:
                    session.execute(delete(StoredMarketDefinition).where(
                        StoredMarketDefinition.identity_sha256 == MARKET_DEFINITION.identity_sha256
                    ))


def test_postgres_training_registration_preserves_market_and_blocks_unqualified_promotion(
    postgres_test_engine, tmp_path, monkeypatch
):
    model_id, training_run_id, evaluation_id = uuid4(), uuid4(), uuid4()
    dataset_path = tmp_path / "training.parquet"
    dataset_path.write_bytes(b"strict training dataset fixture")
    artifact_path = tmp_path / "model.json"
    artifact_path.write_bytes(b"strict model fixture")
    lineage = _training_lineage_values(
        training_run_id=training_run_id,
        dataset_path=dataset_path,
        artifact_path=artifact_path,
        feature_version="elo-form-v1",
        schema_version="feature-schema-v1",
        feature_generation_version="integration-test",
    )
    paths = {lineage["dataset_uri"]: dataset_path, lineage["artifact_uri"]: artifact_path}
    monkeypatch.setattr("src.db.ingestion.resolve_local_artifact_uri", lambda uri: paths[uri])
    monkeypatch.setattr(train_baseline, "_local_artifact_uri", lambda path: lineage["artifact_uri"])
    evaluation_reference = {
        "dataset_sha256": "b" * 64,
        "training_dataset_sha256": lineage["dataset_sha256"],
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
    }
    evaluation = {
        "evaluation_id": evaluation_id,
        "evaluation_dataset_sha256": "b" * 64,
        "evaluation_data_reference": evaluation_reference,
        "evaluation_period_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "evaluation_period_end": datetime(2026, 2, 1, tzinfo=timezone.utc),
        "metrics": {"log_loss": 0.5, "brier_score": 0.2},
        "evaluation_configuration": {
            "final_holdout_only": True,
            "promotion_eligibility": "not_established_missing_baseline_and_uncertainty",
        },
        "evaluation_status": "failed",
    }
    with Session(postgres_test_engine) as session:
        _assert_test_database(session)
        market_created = session.get(StoredMarketDefinition, MARKET_DEFINITION.identity_sha256) is None
    registered = False
    try:
        train_baseline.register_model_version(
            os.environ["TEST_DATABASE_URL"],
            model_id=model_id,
            model_version="v1",
            feature_version="elo-form-v1",
            training_run_id=training_run_id,
            training_data_reference=lineage["training_data_reference"],
            artifact_path=artifact_path,
            artifact_content_hash=lineage["artifact_content_hash"],
            feature_schema_version="feature-schema-v1",
            configuration_reference=lineage["configuration_reference"],
            evaluation_record=evaluation,
        )
        registered = True
        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            model = session.get(ModelVersion, (model_id, "v1"))
            stored_evaluation = session.get(ModelEvaluation, evaluation_id)
            assert model.market_identity_sha256 == MARKET_DEFINITION.identity_sha256
            assert stored_evaluation.market_identity_sha256 == MARKET_DEFINITION.identity_sha256
            assert stored_evaluation.evaluation_status == "failed"
            with pytest.raises(ValueError, match="passed"):
                activate_model_version(
                    session,
                    model_id=model_id,
                    model_version="v1",
                    evaluation_id=evaluation_id,
                    activated_at=datetime.now(timezone.utc),
                    activated_by="integration-test",
                    activation_reason="must not promote an unqualified model",
                )
    finally:
        _cleanup_rows(
            postgres_test_engine,
            [], [], [],
            model_ids=[(model_id, "v1")],
            training_run_ids=[training_run_id],
            market_identity_ids=[MARKET_DEFINITION.identity_sha256] if registered and market_created else [],
        )


def test_postgres_settlement_correction_and_online_evaluation_persisted(
    postgres_test_engine, tmp_path, monkeypatch
):
    contract = REQUIRED_MARKETS["over_under_goals_full_time_2_5"]
    model_id, training_run_id, training_evaluation_id = uuid4(), uuid4(), uuid4()
    match_id, source_id, observation_id = uuid4(), uuid4(), uuid4()
    correction_source_id, correction_observation_id = uuid4(), uuid4()
    feature_set_id, prediction_id, attempt_id = uuid4(), uuid4(), uuid4()
    model_version = "settlement-evaluation-integration-v1"
    dataset_path = tmp_path / "settlement-training.parquet"
    dataset_path.write_bytes(b"synthetic settlement evaluation dataset")
    artifact_path = tmp_path / "settlement-model.json"
    artifact_path.write_bytes(b"synthetic settlement evaluation model")
    lineage = _training_lineage_values(
        training_run_id=training_run_id,
        dataset_path=dataset_path,
        artifact_path=artifact_path,
        feature_version="elo-form-v1",
        schema_version="feature-schema-v1",
        feature_generation_version="integration-test",
    )
    configuration = dict(lineage["configuration_reference"]["configuration"])
    configuration["target_definition"] = {
        **configuration["target_definition"],
        "market_identity_sha256": contract.identity_sha256,
    }
    configuration["feature_contracts"] = {
        **configuration["feature_contracts"],
        "market_identity_sha256": contract.identity_sha256,
    }
    configuration_sha256 = hashlib.sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    lineage["configuration_reference"] = {
        "configuration": configuration,
        "configuration_sha256": configuration_sha256,
    }
    lineage["training_data_reference"].update({
        "training_configuration_sha256": configuration_sha256,
        "market_identity_sha256": contract.identity_sha256,
        "market_definition": contract.definition.canonical_identity(),
    })
    lineage["training_data_reference"]["synthetic_test_fixture"] = True
    monkeypatch.setattr(
        "src.db.ingestion.resolve_local_artifact_uri",
        lambda uri: {lineage["dataset_uri"]: dataset_path, lineage["artifact_uri"]: artifact_path}[uri],
    )
    now = datetime.now(timezone.utc).replace(microsecond=0)
    event_time = now - timedelta(days=1)
    prediction_cutoff = event_time - timedelta(days=1)
    market_created = False
    try:
        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                market_created = session.get(StoredMarketDefinition, contract.identity_sha256) is None
                persist_market_definition(session, contract.definition)
                persist_training_run(
                    session,
                    training_run_id=training_run_id,
                    training_data_reference=lineage["training_data_reference"],
                    configuration_reference=lineage["configuration_reference"],
                    configuration_sha256=lineage["configuration_reference"]["configuration_sha256"],
                    started_at=now - timedelta(days=3),
                    finished_at=now - timedelta(days=2),
                    market_identity_sha256=contract.identity_sha256,
                )
                model = persist_model_version(
                    session,
                    model_id=model_id,
                    model_version=model_version,
                    model_type="xgboost",
                    feature_version="elo-form-v1",
                    training_run_id=training_run_id,
                    training_data_reference=lineage["training_data_reference"],
                    artifact_reference=lineage["artifact_uri"],
                    configuration_reference=lineage["configuration_reference"],
                    artifact_content_hash=lineage["artifact_content_hash"],
                    feature_schema_version="feature-schema-v1",
                    market_identity_sha256=contract.identity_sha256,
                )
                evaluation_data_reference = {
                    "dataset_sha256": "f" * 64,
                    "training_dataset_sha256": lineage["dataset_sha256"],
                    "market_identity_sha256": contract.identity_sha256,
                }
                persist_model_evaluation(
                    session,
                    evaluation_id=training_evaluation_id,
                    model_id=model_id,
                    model_version=model_version,
                    training_run_id=training_run_id,
                    artifact_content_hash=lineage["artifact_content_hash"],
                    training_dataset_sha256=lineage["dataset_sha256"],
                    evaluation_dataset_sha256="f" * 64,
                    evaluation_data_reference=evaluation_data_reference,
                    evaluation_period_start=now - timedelta(days=30),
                    evaluation_period_end=now - timedelta(days=2),
                    split_policy={
                        "early_stopping_dataset": "validation",
                        "final_metrics_dataset": "test_only",
                    },
                    metrics={"training_frequency_baseline_probabilities": [0.5, 0.5]},
                    evaluation_configuration={"final_holdout_only": True},
                    feature_contracts={
                        "feature_versions": ["elo-form-v1"],
                        "schema_versions": ["feature-schema-v1"],
                    },
                    evaluation_status="passed",
                    market_identity_sha256=contract.identity_sha256,
                )
                assert model.training_data_reference["synthetic_test_fixture"] is True

        match = _make_match(
            match_id,
            league="integration",
            season="integration",
            event_time=event_time,
            home_team=f"Home {match_id.hex[:8]}",
            away_team=f"Away {match_id.hex[:8]}",
            status="completed",
            completed_at=now,
        )
        source = _make_source(
            source_id,
            match_id,
            source="football-data.co.uk",
            source_id=f"evaluation-result-{match_id.hex}",
            available_at=None,
            basis=None,
            ingest_at=now,
        )
        observation = ResultObservation(
            result_observation_id=observation_id,
            match_id=match_id,
            source_record_id=source_id,
            result_data={"home_goals": 1, "away_goals": 0},
            observed_at=now,
            observation_status="observed",
        )
        _seed_rows(postgres_test_engine, [match], [source], [observation])

        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                target_metadata = {
                    "match_id": str(match_id),
                    "availability_status": "verified",
                    "fields": {
                        "scheduled_event_time": {
                            "value": event_time.isoformat(),
                            "status": "source_row_evidence",
                            "evidence": [],
                        }
                    },
                }
                selection_identity = {
                    "match_id": str(match_id),
                    "prediction_mode": PredictionMode.STRICT_PRE_MATCH.value,
                    "prediction_cutoff": prediction_cutoff.isoformat(),
                    "scheduled_event_time_at_cutoff": event_time.isoformat(),
                    "target_match_metadata": target_metadata,
                    "prior_match_metadata": [],
                    "result_finality_evidence": [],
                    "source_availability_evidence": [],
                    "source_record_ids": [],
                    "result_observation_ids": [],
                    "source_snapshot_ids": [],
                }
                selection_hash = hashlib.sha256(
                    json.dumps(selection_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                source_reference = {
                    "snapshot_id": f"asof-selection-sha256:{selection_hash}",
                    "prediction_mode": PredictionMode.STRICT_PRE_MATCH.value,
                    "prediction_cutoff": prediction_cutoff.isoformat(),
                    "scheduled_event_time_at_cutoff": event_time.isoformat(),
                    "source_record_ids": [],
                    "snapshot_ids": [],
                    "result_observation_ids": [],
                    "source_availability_evidence": [],
                    "target_match_metadata": target_metadata,
                    "prior_match_metadata": [],
                    "result_finality_evidence": [],
                }
                persist_feature_set(
                    session,
                    feature_set_id=feature_set_id,
                    match_id=match_id,
                    prediction_cutoff=prediction_cutoff,
                    feature_version="elo-form-v1",
                    feature_generation_version="integration-test",
                    source_data_reference=source_reference,
                    schema_version="feature-schema-v1",
                    feature_payload={
                        "home_elo": 1500.0,
                        "away_elo": 1490.0,
                        "home_form_last3": 1.0,
                        "away_form_last3": 1.0,
                    },
                    prediction_mode=PredictionMode.STRICT_PRE_MATCH,
                    scheduled_event_time_at_cutoff=event_time,
                )
                persist_prediction(
                    session,
                    prediction_id=prediction_id,
                    match_id=match_id,
                    feature_set_id=feature_set_id,
                    model_id=model_id,
                    model_version=model_version,
                    feature_version="elo-form-v1",
                    prediction_cutoff=prediction_cutoff,
                    predicted_at=prediction_cutoff + timedelta(minutes=5),
                    prediction="under",
                    probabilities={"under": 0.8, "over": 0.2},
                    confidence=0.8,
                    status="generated",
                    prediction_mode=PredictionMode.STRICT_PRE_MATCH,
                    market_identity_sha256=contract.identity_sha256,
                    sport_code="football",
                )
                decision = QualificationDecision(
                    market_identity_sha256=contract.identity_sha256,
                    status="qualified",
                    qualified=True,
                    reasons=(),
                    uncertainty={},
                    criteria_version="integration-qualification-v1",
                    model_id=str(model_id),
                    model_version=model_version,
                    prediction={"prediction_id": str(prediction_id)},
                    ranking_score=0.1,
                )
                persist_qualification_decision(
                    session,
                    attempt_id=attempt_id,
                    match_id=match_id,
                    market_identity_sha256=contract.identity_sha256,
                    prediction_mode=PredictionMode.STRICT_PRE_MATCH.value,
                    prediction_cutoff=prediction_cutoff,
                    attempt_revision=1,
                    decision=decision,
                    criteria={"version": "integration-qualification-v1"},
                    prediction_id=prediction_id,
                )
                first_settlement = persist_prediction_settlement(
                    session,
                    settlement_id=uuid4(),
                    prediction_id=prediction_id,
                    result_observation_id=observation_id,
                )
                assert first_settlement.settlement_status == "final"

        correction_observed_at = now + timedelta(seconds=1)
        correction_source = _make_source(
            correction_source_id,
            match_id,
            source="football-data.co.uk",
            source_id=f"evaluation-correction-{match_id.hex}",
            available_at=None,
            basis=None,
            ingest_at=correction_observed_at,
        )
        correction_raw_row = {
            "Date": event_time.date().isoformat(),
            "Time": event_time.strftime("%H:%M"),
            "HomeTeam": f"Home {match_id.hex[:8]}",
            "AwayTeam": f"Away {match_id.hex[:8]}",
            "FTHG": "2",
            "FTAG": "2",
        }
        correction_snapshot_hash = hashlib.sha256(
            json.dumps(correction_raw_row, sort_keys=True).encode("utf-8")
        ).hexdigest()
        correction_snapshot_id = f"integration-correction:{correction_snapshot_hash}"
        correction_source.raw_reference = json.dumps({
            "source_snapshot_id": correction_snapshot_id,
            "source_snapshot_sha256": correction_snapshot_hash,
            "source_row_evidence": build_source_row_evidence(
                source="football-data.co.uk",
                legacy_source_id=correction_source.source_id,
                snapshot_id=correction_snapshot_id,
                snapshot_sha256=correction_snapshot_hash,
                source_repository="test/integration",
                source_file_path="correction.json",
                filename="correction.json",
                row_locator={"type": "integration-correction", "value": str(correction_source_id)},
                raw_row_content=correction_raw_row,
                availability={"status": "unknown", "basis": None, "available_at": None},
                logical_identity_unavailable_reason="integration correction fixture",
            ),
        }, sort_keys=True)
        correction_result_data = {
            "home_goals": 2,
            "away_goals": 2,
            "observation_time_evidence": capture_observation_time(correction_observed_at),
        }
        correction_result_data["result_finality"] = derive_provider_result_finality(
            source=correction_source.source,
            source_record_id=correction_source_id,
            raw_reference=correction_source.raw_reference,
            result_data=correction_result_data,
        )
        correction_observation = ResultObservation(
            result_observation_id=correction_observation_id,
            match_id=match_id,
            source_record_id=correction_source_id,
            result_data=correction_result_data,
            observed_at=correction_observed_at,
            observation_status="observed",
        )
        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                session.add(correction_source)
                session.flush()
                session.add(correction_observation)
        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                corrected = persist_prediction_settlement(
                    session,
                    settlement_id=uuid4(),
                    prediction_id=prediction_id,
                    result_observation_id=correction_observation_id,
                )
                revisions = list(session.query(PredictionSettlement).filter_by(
                    prediction_id=prediction_id
                ).order_by(PredictionSettlement.settlement_revision))
                assert corrected.settlement_status == "corrected"
                assert [row.settlement_revision for row in revisions] == [1, 2]
                assert [row.settlement_status for row in revisions] == ["final", "corrected"]

        with Session(postgres_test_engine) as session:
            with session.begin():
                _assert_test_database(session)
                online_evaluation = evaluate_and_persist_market_predictions(
                    session,
                    model_id=model_id,
                    model_version=model_version,
                    market_identity_sha256=contract.identity_sha256,
                    prediction_mode=PredictionMode.STRICT_PRE_MATCH.value,
                    evaluation_period_start=now - timedelta(days=7),
                    evaluation_period_end=now + timedelta(days=1),
                    criteria=PredictionEvaluationCriteria(
                        version="integration-online-v1",
                        minimum_final_predictions=2,
                        bootstrap_repetitions=20,
                        random_seed=42,
                    ),
                )
                evaluation_id = online_evaluation.evaluation_id
                assert online_evaluation.evaluation_status == "insufficient_data"
                assert online_evaluation.metrics["sample_count"] == 1
                assert online_evaluation.baseline_metrics["sample_count"] == 1
                assert online_evaluation.evaluation_data_reference["prediction_evidence"][0][
                    "settlement_revision"
                ] == 2

        with Session(postgres_test_engine) as session:
            _assert_test_database(session)
            stored = session.get(PredictionEvaluation, evaluation_id)
            assert stored is not None
            assert stored.evaluation_status == "insufficient_data"
            assert stored.market_identity_sha256 == contract.identity_sha256
    finally:
        with Session(postgres_test_engine) as cleanup:
            with cleanup.begin():
                _assert_test_database(cleanup)
                cleanup.execute(delete(PredictionSettlement).where(
                    PredictionSettlement.prediction_id == prediction_id
                ))
                cleanup.execute(delete(PredictionEvaluation).where(
                    PredictionEvaluation.model_id == model_id
                ))
                cleanup.execute(delete(PredictionAttempt).where(
                    PredictionAttempt.match_id == match_id
                ))
                cleanup.execute(delete(Prediction).where(Prediction.prediction_id == prediction_id))
                cleanup.execute(delete(FeatureSet).where(FeatureSet.feature_set_id == feature_set_id))
                cleanup.execute(delete(ResultObservation).where(
                    ResultObservation.result_observation_id.in_([observation_id, correction_observation_id])
                ))
                cleanup.execute(delete(SourceRecord).where(
                    SourceRecord.source_record_id.in_([source_id, correction_source_id])
                ))
                cleanup.execute(delete(ModelEvaluation).where(ModelEvaluation.model_id == model_id))
                cleanup.execute(delete(ActiveModel).where(ActiveModel.model_id == model_id))
                cleanup.execute(delete(ModelVersion).where(
                    ModelVersion.model_id == model_id,
                    ModelVersion.model_version == model_version,
                ))
                cleanup.execute(delete(ModelFamily).where(ModelFamily.model_id == model_id))
                cleanup.execute(delete(TrainingRun).where(TrainingRun.training_run_id == training_run_id))
                cleanup.execute(delete(Match).where(Match.match_id == match_id))
                if market_created:
                    cleanup.execute(delete(StoredMarketDefinition).where(
                        StoredMarketDefinition.identity_sha256 == contract.identity_sha256
                    ))
