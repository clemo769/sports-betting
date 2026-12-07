from src.qualification import (
    MarketQualificationCandidate,
    QualificationCriteria,
    qualify_markets_both,
)


def criteria():
    return QualificationCriteria(
        version="test-policy-v1",
        minimum_validation_examples=20,
        maximum_validation_log_loss=0.8,
        maximum_calibration_error=0.15,
        minimum_feature_coverage=0.9,
        minimum_source_coverage=0.9,
        maximum_uncertainty=0.4,
    )


def candidate(identity, *, score=0.55, baseline=0.7, mode="STRICT_PRE_MATCH", **overrides):
    values = {
        "market_identity_sha256": identity,
        "model_id": "model-" + identity,
        "model_version": "v1",
        "prediction_mode": mode,
        "identity_status": "verified",
        "evaluation_status": "passed",
        "evaluation_data": {
            "evaluation_split": "validation",
            "validation_sample_count": 100,
            "validation_log_loss": score,
            "training_frequency_baseline_log_loss": baseline,
            "validation_calibration_error": 0.05,
            "feature_coverage": 1.0,
            "verified_source_coverage": 0.98,
            "prediction_uncertainty": 0.2,
            "test_log_loss": 999.0,
        },
        "prediction_valid": True,
        "prediction": {"probabilities": {"over": 0.6, "under": 0.4}},
        "unavailable_reason": None,
    }
    values.update(overrides)
    return MarketQualificationCandidate(**values)


def test_both_mode_returns_every_qualifying_market_and_separates_strongest():
    batch = qualify_markets_both(
        [candidate("b"), candidate("a", score=0.5)], criteria()
    )
    assert batch.mode == "both"
    assert len(batch.qualified) == 2
    assert batch.strongest.market_identity_sha256 == "a"
    assert not batch.abstain


def test_missing_model_is_unavailable_and_failed_evidence_is_unqualified():
    missing_model = candidate("a", model_id=None, model_version=None)
    bad_eval = candidate("b", evaluation_data={"evaluation_split": "test"})
    batch = qualify_markets_both([missing_model, bad_eval], criteria())
    assert {item.status for item in batch.decisions} == {"unavailable", "unqualified"}
    assert batch.abstain
    assert batch.strongest is None


def test_retrospective_models_never_qualify_for_strict_pre_match():
    decision = qualify_markets_both([candidate("a", mode="RETROSPECTIVE_RESEARCH")], criteria()).decisions[0]
    assert decision.status == "unavailable"
    assert "retrospective_model_not_strict_eligible" in decision.reasons


def test_missing_prediction_is_unavailable_not_unqualified():
    decision = qualify_markets_both(
        [candidate("a", prediction_valid=False, prediction=None)], criteria()
    ).decisions[0]
    assert decision.status == "unavailable"
    assert "prediction_invalid_or_missing" in decision.reasons


def test_qualification_requires_explicit_versioned_criteria():
    batch = qualify_markets_both([candidate("a")], criteria())
    assert batch.criteria["version"] == "test-policy-v1"
    assert batch.decisions[0].criteria_version == "test-policy-v1"
    assert batch.decisions[0].uncertainty["test_metrics_used_for_qualification"] is False