from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from src.market_contracts import REQUIRED_MARKETS
from src.prediction_engine import (
    EligibleModel,
    FeatureArtifact,
    UpcomingPredictionEngine,
    predict_xgboost,
)
from src.qualification import QualificationCriteria


NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)


def policy():
    return QualificationCriteria(
        version="test-criteria-v1",
        minimum_validation_examples=20,
        maximum_validation_log_loss=0.8,
        maximum_calibration_error=0.1,
        minimum_feature_coverage=0.95,
        minimum_source_coverage=0.95,
        maximum_uncertainty=0.3,
    )


def validation_data(score):
    return {
        "evaluation_split": "validation",
        "validation_sample_count": 100,
        "validation_log_loss": score,
        "training_frequency_baseline_log_loss": 0.8,
        "validation_calibration_error": 0.02,
        "feature_coverage": 1.0,
        "verified_source_coverage": 1.0,
        "prediction_uncertainty": 0.1,
    }


def make_engine(unavailable_key=None, broken_key=None):
    models = {}
    for key, contract in REQUIRED_MARKETS.items():
        if key == unavailable_key:
            models[key] = None
        else:
            score = 0.4 if key == "over_under_goals_full_time_2_5" else 0.55
            models[key] = EligibleModel(
                model_id=uuid4(),
                model_version="v1",
                feature_version="features-v1",
                prediction_mode="STRICT_PRE_MATCH",
                identity_status="verified",
                evaluation_status="passed",
                evaluation_data=validation_data(score),
            )
    predictions = []
    attempts = []

    def resolve(_fixture, contract):
        return models[contract.key]

    def build(_fixture, cutoff, model):
        return FeatureArtifact(
            feature_set_id=uuid4(),
            feature_version=model.feature_version,
            feature_generation_version="test-code-v1",
            schema_version="feature-schema-v1",
            feature_payload={"home_elo": 1500.0, "away_elo": 1500.0},
            source_data_reference={"prediction_cutoff": cutoff.isoformat()},
            scheduled_event_time=NOW + timedelta(hours=4),
        )

    def predict(_model, _feature, contract):
        if contract.key == broken_key:
            raise RuntimeError("no eligible feature")
        if len(contract.outcomes) == 3:
            return {contract.outcomes[0]: 0.5, contract.outcomes[1]: 0.3, contract.outcomes[2]: 0.2}
        return {contract.outcomes[0]: 0.65, contract.outcomes[1]: 0.35}

    def persist_prediction(_fixture, model, _feature, contract, probabilities, selection, confidence):
        prediction_id = uuid4()
        predictions.append((contract.key, model.model_id, probabilities, selection, confidence, prediction_id))
        return prediction_id

    def persist_attempt(_fixture, contract, _cutoff, attempt, _criteria):
        attempts.append((contract.key, attempt.status, attempt.prediction_id))

    return UpcomingPredictionEngine(
        model_resolver=resolve,
        feature_builder=build,
        predictor=predict,
        prediction_writer=persist_prediction,
        attempt_writer=persist_attempt,
    ), predictions, attempts


def fixture():
    return type("Fixture", (), {"match_id": uuid4(), "event_time": NOW + timedelta(hours=4)})()


def test_prediction_engine_keeps_markets_independent_and_both_mode_returns_all_qualified():
    engine, predictions, attempts = make_engine(unavailable_key="over_under_corners_8_5")
    match = fixture()
    result = engine.generate(
        [match],
        prediction_cutoffs={match.match_id: NOW},
        criteria=policy(),
        predicted_at=NOW + timedelta(minutes=1),
    )[0]

    assert len(result.attempts) == 7
    assert len(predictions) == 6
    assert len(attempts) == 7
    attempts_by_identity = {attempt.market_identity_sha256: attempt for attempt in result.attempts}
    corners = REQUIRED_MARKETS["over_under_corners_8_5"]
    assert attempts_by_identity[corners.identity_sha256].status == "unavailable"
    assert len(result.qualification.qualified) == 6
    assert result.qualification.strongest is not None
    assert result.qualification.strongest.market_identity_sha256 == REQUIRED_MARKETS["over_under_goals_full_time_2_5"].identity_sha256
    assert all(
        attempt.model_id is not None and attempt.model_version == "v1"
        for attempt in result.attempts
        if attempt.status == "qualified"
    )
    assert result.qualification.mode == "both"
    assert not result.qualification.abstain


def test_prediction_engine_abstains_only_for_unqualified_market_without_suppressing_others():
    engine, predictions, _ = make_engine(broken_key="over_under_corners_9_5")
    match = fixture()
    result = engine.generate(
        [match],
        prediction_cutoffs={str(match.match_id): NOW},
        criteria=policy(),
        predicted_at=NOW + timedelta(minutes=1),
    )[0]
    assert len(predictions) == 6
    attempts_by_identity = {attempt.market_identity_sha256: attempt for attempt in result.attempts}
    corners = REQUIRED_MARKETS["over_under_corners_9_5"]
    assert attempts_by_identity[corners.identity_sha256].status == "unavailable"
    assert len(result.qualification.qualified) == 6


def test_missing_cutoff_or_retrospective_mode_is_rejected():
    engine, _, _ = make_engine()
    match = fixture()
    with pytest.raises(ValueError, match="cutoff missing"):
        engine.generate([match], prediction_cutoffs={}, criteria=policy(), predicted_at=NOW)
    with pytest.raises(ValueError, match="requires STRICT_PRE_MATCH"):
        engine.generate(
            [match],
            prediction_cutoffs={match.match_id: NOW},
            criteria=policy(),
            predicted_at=NOW + timedelta(minutes=1),
            prediction_mode="RETROSPECTIVE_RESEARCH",
        )


def test_no_qualified_markets_yields_explicit_batch_abstention():
    engine, _, _ = make_engine()
    restrictive = QualificationCriteria(
        version="reject-all-v1",
        minimum_validation_examples=1000,
        maximum_validation_log_loss=0.1,
        maximum_calibration_error=0.0,
        minimum_feature_coverage=1.0,
        minimum_source_coverage=1.0,
        maximum_uncertainty=0.0,
    )
    match = fixture()
    output = engine.generate(
        [match],
        prediction_cutoffs={match.match_id: NOW},
        criteria=restrictive,
        predicted_at=NOW + timedelta(minutes=1),
    )[0]
    assert output.qualification.abstain
    assert output.qualification.qualified == ()
    assert {attempt.status for attempt in output.attempts} == {"unqualified"}


def test_xgboost_predictor_rejects_model_class_order_mismatch():
    model = EligibleModel(
        model_id=uuid4(),
        model_version="v1",
        feature_version="features-v1",
        prediction_mode="STRICT_PRE_MATCH",
        identity_status="verified",
        evaluation_status="passed",
        evaluation_data=validation_data(0.4),
        opaque=type("ModelRecord", (), {
            "configuration_reference": {
                "configuration": {
                    "feature_names": ["home_elo"],
                    "target_definition": {"class_order": ["over", "under"]},
                }
            },
            "artifact_reference": "local://model",
            "artifact_content_hash": "a" * 64,
        })(),
    )
    feature = FeatureArtifact(
        feature_set_id=uuid4(),
        feature_version="features-v1",
        feature_generation_version="test-code-v1",
        schema_version="feature-schema-v1",
        feature_payload={"home_elo": 1500.0},
        source_data_reference={},
        scheduled_event_time=NOW + timedelta(hours=4),
    )

    with pytest.raises(ValueError, match="class order does not match"):
        predict_xgboost(model, feature, REQUIRED_MARKETS["over_under_goals_full_time_2_5"])
