"""Versioned evidence-based qualification and abstention decisions."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from src.features.temporal_contract import validate_prediction_mode
from src.source_evidence import is_evidence_dict
from src.temporal import PredictionMode


@dataclass(frozen=True)
class QualificationCriteria:
    version: str
    minimum_validation_examples: int
    maximum_validation_log_loss: float
    maximum_calibration_error: float
    minimum_feature_coverage: float
    minimum_source_coverage: float
    maximum_uncertainty: float
    ranking_metric: str = "relative_validation_log_loss_improvement"

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("qualification criteria version must be non-empty")
        if self.minimum_validation_examples < 1:
            raise ValueError("minimum_validation_examples must be positive")
        for name in (
            "maximum_validation_log_loss",
            "maximum_calibration_error",
            "minimum_feature_coverage",
            "minimum_source_coverage",
            "maximum_uncertainty",
        ):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in ("maximum_calibration_error", "minimum_feature_coverage", "minimum_source_coverage", "maximum_uncertainty"):
            value = getattr(self, name)
            if value < 0 or value > 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.maximum_validation_log_loss <= 0:
            raise ValueError("maximum_validation_log_loss must be positive")
        if self.ranking_metric != "relative_validation_log_loss_improvement":
            raise ValueError("unsupported cross-market ranking metric")

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "minimum_validation_examples": self.minimum_validation_examples,
            "maximum_validation_log_loss": self.maximum_validation_log_loss,
            "maximum_calibration_error": self.maximum_calibration_error,
            "minimum_feature_coverage": self.minimum_feature_coverage,
            "minimum_source_coverage": self.minimum_source_coverage,
            "maximum_uncertainty": self.maximum_uncertainty,
            "ranking_metric": self.ranking_metric,
        }


@dataclass(frozen=True)
class MarketQualificationCandidate:
    market_identity_sha256: str
    model_id: str | None
    model_version: str | None
    prediction_mode: str | PredictionMode | None
    identity_status: str
    evaluation_status: str | None
    evaluation_data: Mapping[str, Any] | None
    prediction_valid: bool
    prediction: Mapping[str, Any] | None
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class QualificationDecision:
    market_identity_sha256: str
    status: str
    qualified: bool
    reasons: tuple[str, ...]
    uncertainty: Mapping[str, Any]
    criteria_version: str
    model_id: str | None
    model_version: str | None
    prediction: Mapping[str, Any] | None
    ranking_score: float | None


@dataclass(frozen=True)
class QualificationBatch:
    mode: str
    decisions: tuple[QualificationDecision, ...]
    qualified: tuple[QualificationDecision, ...]
    strongest: QualificationDecision | None
    abstain: bool
    criteria: Mapping[str, Any]


def qualify_candidate(
    candidate: MarketQualificationCandidate,
    criteria: QualificationCriteria,
) -> QualificationDecision:
    reasons: list[str] = []
    if candidate.unavailable_reason:
        return _decision(candidate, "unavailable", False, (candidate.unavailable_reason,), {}, criteria, None)
    if candidate.model_id is None or candidate.model_version is None:
        return _decision(candidate, "unavailable", False, ("eligible_model_missing",), {}, criteria, None)
    try:
        mode = validate_prediction_mode(candidate.prediction_mode)
    except ValueError:
        return _decision(candidate, "unavailable", False, ("prediction_mode_unknown",), {}, criteria, None)
    if mode is not PredictionMode.STRICT_PRE_MATCH:
        return _decision(candidate, "unavailable", False, ("retrospective_model_not_strict_eligible",), {}, criteria, None)
    if candidate.identity_status != "verified":
        reasons.append("market_identity_unverified")
    if candidate.evaluation_status != "passed":
        reasons.append("evaluation_not_passed")
    if not candidate.prediction_valid or not is_evidence_dict(candidate.prediction):
        return _decision(
            candidate,
            "unavailable",
            False,
            (*reasons, "prediction_invalid_or_missing"),
            {},
            criteria,
            None,
        )

    evaluation = candidate.evaluation_data
    if not is_evidence_dict(evaluation):
        reasons.append("validation_evidence_missing")
        return _decision(candidate, "unqualified", False, tuple(reasons), {}, criteria, None)
    if evaluation.get("evaluation_split") != "validation":
        reasons.append("qualification_requires_validation_only_evidence")
    sample_count = evaluation.get("validation_sample_count")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < criteria.minimum_validation_examples:
        reasons.append("validation_sample_below_criteria")
    validation_log_loss = _finite_metric(evaluation.get("validation_log_loss"))
    baseline_log_loss = _finite_metric(evaluation.get("training_frequency_baseline_log_loss"))
    calibration_error = _finite_metric(evaluation.get("validation_calibration_error"))
    feature_coverage = _finite_metric(evaluation.get("feature_coverage"))
    source_coverage = _finite_metric(evaluation.get("verified_source_coverage"))
    uncertainty = _finite_metric(evaluation.get("prediction_uncertainty"))
    if validation_log_loss is None or validation_log_loss > criteria.maximum_validation_log_loss:
        reasons.append("validation_log_loss_outside_criteria")
    if baseline_log_loss is None or baseline_log_loss <= 0:
        reasons.append("training_only_baseline_missing_or_invalid")
    if calibration_error is None or calibration_error > criteria.maximum_calibration_error:
        reasons.append("calibration_evidence_outside_criteria")
    if feature_coverage is None or feature_coverage < criteria.minimum_feature_coverage:
        reasons.append("feature_coverage_below_criteria")
    if source_coverage is None or source_coverage < criteria.minimum_source_coverage:
        reasons.append("verified_source_coverage_below_criteria")
    if uncertainty is None or uncertainty > criteria.maximum_uncertainty:
        reasons.append("prediction_uncertainty_outside_criteria")

    score = None
    if validation_log_loss is not None and baseline_log_loss is not None and baseline_log_loss > 0:
        score = (baseline_log_loss - validation_log_loss) / baseline_log_loss
    qualified = not reasons
    return _decision(
        candidate,
        "qualified" if qualified else "unqualified",
        qualified,
        tuple(reasons),
        {
            "validation_sample_count": sample_count,
            "validation_log_loss": validation_log_loss,
            "training_frequency_baseline_log_loss": baseline_log_loss,
            "validation_calibration_error": calibration_error,
            "feature_coverage": feature_coverage,
            "verified_source_coverage": source_coverage,
            "prediction_uncertainty": uncertainty,
            "test_metrics_used_for_qualification": False,
        },
        criteria,
        score,
    )


def qualify_markets_both(
    candidates: Sequence[MarketQualificationCandidate],
    criteria: QualificationCriteria,
) -> QualificationBatch:
    """Return every qualifying market and a separate strongest eligible market."""
    decisions = tuple(
        qualify_candidate(candidate, criteria)
        for candidate in sorted(candidates, key=lambda item: item.market_identity_sha256)
    )
    qualified = tuple(decision for decision in decisions if decision.qualified)
    strongest = max(
        qualified,
        key=lambda decision: (decision.ranking_score if decision.ranking_score is not None else float("-inf"), decision.market_identity_sha256),
        default=None,
    )
    return QualificationBatch(
        mode="both",
        decisions=decisions,
        qualified=qualified,
        strongest=strongest,
        abstain=not qualified,
        criteria=criteria.as_dict(),
    )


def _decision(candidate, status, qualified, reasons, uncertainty, criteria, ranking_score):
    return QualificationDecision(
        market_identity_sha256=candidate.market_identity_sha256,
        status=status,
        qualified=qualified,
        reasons=tuple(reasons),
        uncertainty=uncertainty,
        criteria_version=criteria.version,
        model_id=candidate.model_id,
        model_version=candidate.model_version,
        prediction=candidate.prediction,
        ranking_score=ranking_score,
    )


def _finite_metric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
