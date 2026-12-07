from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.db.lifecycle import (
    PROMOTION_CRITERIA_VERSION,
    evaluate_prediction_rows,
    persist_model_promotion_decision,
    validate_prediction_evaluation_for_promotion,
    validate_model_promotion_eligibility,
)
from src.db.models import ActiveModel, ModelEvaluation, ModelPromotionDecision, ModelVersion, PredictionEvaluation
from src.market_contracts import get_market_contract


def test_evaluation_uses_final_settlements_and_market_class_order():
    contract = get_market_contract("market_2_1x2")
    class_order = contract.label_classes
    rows = [
        {
            "prediction_mode": "STRICT_PRE_MATCH",
            "settlement_status": "final",
            "outcome": "home",
            "probabilities": {"home": 0.8, "draw": 0.1, "away": 0.1},
        },
        {
            "prediction_mode": "STRICT_PRE_MATCH",
            "settlement_status": "pending",
            "outcome": "away",
            "probabilities": {"home": 0.1, "draw": 0.1, "away": 0.8},
        },
    ]

    metrics = evaluate_prediction_rows(
        rows,
        class_order=class_order,
        prediction_mode="STRICT_PRE_MATCH",
        abstention_attempts=1,
        unevaluated_attempts=1,
    )

    assert metrics["sample_count"] == 1
    assert metrics["accuracy"] == 1.0
    assert metrics["abstention_count"] == 1
    assert metrics["coverage"] == 1 / 3
    assert metrics["unevaluated_count"] == 1


def test_asian_handicap_push_is_a_settled_probability_class():
    contract = get_market_contract("market_5_ah", handicap_line=0.0)
    probabilities = {
        outcome: 0.8 if outcome == "push" else 0.1
        for outcome in contract.label_classes
    }
    result = {
        "prediction_mode": "STRICT_PRE_MATCH",
        "settlement_status": "final",
        "outcome": "push",
        "probabilities": probabilities,
    }

    metrics = evaluate_prediction_rows(
        [result],
        class_order=contract.label_classes,
        prediction_mode="STRICT_PRE_MATCH",
    )

    assert metrics["sample_count"] == 1
    assert metrics["accuracy"] == 1.0


def promotion_fixture(*, lower=0.01, synthetic=False):
    market_hash = "a" * 64
    artifact_hash = "b" * 64
    model = SimpleNamespace(
        model_id="model-id",
        model_version="v1",
        training_data_reference={
            "prediction_mode": "STRICT_PRE_MATCH",
            "synthetic_test_fixture": synthetic,
        },
        configuration_reference={"configuration": {"feature_names": ["home_elo"]}},
        market_identity_status="verified",
        market_identity_sha256=market_hash,
        artifact_content_hash=artifact_hash,
        evaluation_status="passed",
    )
    comparison = {
        "meaningful_predictive_improvement": lower > 0,
        "paired_event_group_bootstrap_95_ci": {"lower": lower, "upper": 0.1},
    }
    evaluation = SimpleNamespace(
        evaluation_configuration={
            "promotion_criteria_version": PROMOTION_CRITERIA_VERSION,
            "test_metrics_used_for_selection": False,
        },
        metrics={
            "selected_validation_candidate": "xgboost",
            "validation_log_loss": 0.6,
            "training_frequency_baseline_log_loss": 0.7,
            "paired_test_comparison_vs_training_frequency_baseline": comparison,
        },
        evaluation_status="passed",
        market_identity_sha256=market_hash,
        artifact_content_hash=artifact_hash,
        evaluation_dataset_sha256="c" * 64,
        training_dataset_sha256="d" * 64,
    )
    return model, evaluation


def test_promotion_requires_strict_lineage_validation_selection_and_paired_test_gain():
    model, evaluation = promotion_fixture()

    evidence = validate_model_promotion_eligibility(model, evaluation)

    assert evidence["criteria_version"] == PROMOTION_CRITERIA_VERSION
    assert evidence["test_metrics_used_for_selection"] is False
    assert evidence["paired_test_comparison"]["paired_event_group_bootstrap_95_ci"]["lower"] > 0


@pytest.mark.parametrize("lower,synthetic,expected", [
    (0.0, False, "paired test bootstrap"),
    (0.01, True, "strict production-eligible"),
])
def test_promotion_rejects_insufficient_or_synthetic_evidence(lower, synthetic, expected):
    model, evaluation = promotion_fixture(lower=lower, synthetic=synthetic)

    with pytest.raises(ValueError, match=expected):
        validate_model_promotion_eligibility(model, evaluation)


def prediction_evaluation_fixture(**overrides):
    values = {
        "evaluation_id": "prediction-evaluation-id",
        "model_id": "model-id",
        "model_version": "v1",
        "market_identity_sha256": "a" * 64,
        "prediction_mode": "STRICT_PRE_MATCH",
        "evaluation_status": "passed",
        "evaluation_sha256": "e" * 64,
        "comparison": {
            "meaningful_predictive_improvement": True,
            "paired_event_group_bootstrap_95_ci": {"lower": 0.01, "upper": 0.1},
        },
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_promotion_requires_matching_passed_strict_online_evaluation():
    model, _ = promotion_fixture()

    evidence = validate_prediction_evaluation_for_promotion(model, prediction_evaluation_fixture())

    assert evidence["evaluation_status"] == "passed"
    assert evidence["prediction_mode"] == "STRICT_PRE_MATCH"
    assert evidence["comparison"]["paired_event_group_bootstrap_95_ci"]["lower"] > 0


@pytest.mark.parametrize("overrides,expected", [
    ({"evaluation_status": "insufficient_data"}, "passed prediction evaluation"),
    ({"prediction_mode": "RETROSPECTIVE_RESEARCH"}, "identity differs"),
    ({"market_identity_sha256": "f" * 64}, "identity differs"),
    ({"comparison": {"meaningful_predictive_improvement": False}}, "does not establish improvement"),
])
def test_online_promotion_evaluation_rejects_unqualified_evidence(overrides, expected):
    model, _ = promotion_fixture()

    with pytest.raises(ValueError, match=expected):
        validate_prediction_evaluation_for_promotion(model, prediction_evaluation_fixture(**overrides))


def test_promoted_decision_requires_persisted_online_evaluation():
    model_id = uuid4()
    training_evaluation_id = uuid4()
    model = SimpleNamespace(model_id=model_id, model_version="v1")
    training_evaluation = SimpleNamespace(
        evaluation_id=training_evaluation_id,
        model_id=model_id,
        model_version="v1",
    )

    class FakeSession:
        def get(self, model_type, identity):
            if model_type is ModelVersion:
                return model
            if model_type is ModelEvaluation:
                return training_evaluation
            if model_type is PredictionEvaluation:
                return None
            return None

    with pytest.raises(ValueError, match="requires a persisted prediction evaluation"):
        persist_model_promotion_decision(
            FakeSession(),
            decision_id=uuid4(),
            model_id=model_id,
            model_version="v1",
            evaluation_id=training_evaluation_id,
            decision="promoted",
            criteria_version=PROMOTION_CRITERIA_VERSION,
            decided_at=datetime.now(timezone.utc),
            reason="test promotion gate",
            evidence={"test": True},
        )


def test_deferred_promotion_decision_persists_prediction_evaluation_link():
    model_id, training_evaluation_id = uuid4(), uuid4()
    online_evaluation_id = uuid4()
    model = SimpleNamespace(model_id=model_id, model_version="v1")
    training_evaluation = SimpleNamespace(
        evaluation_id=training_evaluation_id,
        model_id=model_id,
        model_version="v1",
    )
    online_evaluation = SimpleNamespace(
        evaluation_id=online_evaluation_id,
        model_id=model_id,
        model_version="v1",
    )

    class FakeSession:
        added = None

        def get(self, model_type, identity):
            if model_type is ModelVersion:
                return model
            if model_type is ModelEvaluation:
                return training_evaluation
            if model_type is PredictionEvaluation:
                return online_evaluation
            if model_type is ActiveModel:
                return None
            return None

        def add(self, value):
            self.added = value

        def flush(self):
            pass

    session = FakeSession()
    decision, active = persist_model_promotion_decision(
        session,
        decision_id=uuid4(),
        model_id=model_id,
        model_version="v1",
        evaluation_id=training_evaluation_id,
        prediction_evaluation_id=online_evaluation_id,
        decision="deferred",
        criteria_version="operator-review-v1",
        decided_at=datetime.now(timezone.utc),
        reason="awaiting additional final results",
        evidence={"operator": "integration-test"},
    )

    assert isinstance(decision, ModelPromotionDecision)
    assert decision.prediction_evaluation_id == online_evaluation_id
    assert session.added is decision
    assert active is None
