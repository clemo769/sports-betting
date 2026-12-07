"""Prediction qualification, settlement, evaluation, and promotion services."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Iterable, Mapping
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.as_of import AsOfSelectionService
from src.db.ingestion import activate_model_version
from src.db.models import (
    ActiveModel,
    MarketDefinition,
    ModelEvaluation,
    ModelPromotionDecision,
    ModelVersion,
    Match,
    Prediction,
    PredictionAttempt,
    PredictionEvaluation,
    PredictionSettlement,
    ResultObservation,
    SourceRecord,
)
from src.db.result_finality import validate_observation_finality, validate_observation_time_evidence
from src.market_contracts import MarketContract, get_market_contract_by_identity
from src.market_identity import MarketDefinition as MarketIdentity
from src.qualification import QualificationDecision
from src.source_evidence import is_evidence_dict
from src.features.benchmark_market_models import _paired_event_group_log_loss_improvement
from src.features.temporal_contract import validate_prediction_mode, validate_timezone_aware_utc

PROMOTION_CRITERIA_VERSION = "paired-event-group-baseline-v1"


@dataclass(frozen=True)
class PredictionEvaluationCriteria:
    version: str
    minimum_final_predictions: int
    bootstrap_repetitions: int = 500
    random_seed: int = 42

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("prediction evaluation criteria version must be non-empty")
        if self.minimum_final_predictions < 2:
            raise ValueError("minimum_final_predictions must be at least two")
        if self.bootstrap_repetitions < 1:
            raise ValueError("bootstrap_repetitions must be positive")
        if isinstance(self.random_seed, bool) or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer")

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "minimum_final_predictions": self.minimum_final_predictions,
            "bootstrap_repetitions": self.bootstrap_repetitions,
            "random_seed": self.random_seed,
        }


def persist_qualification_decision(
    session: Session,
    *,
    attempt_id: UUID,
    match_id: UUID,
    market_identity_sha256: str,
    prediction_mode: str,
    prediction_cutoff: datetime,
    attempt_revision: int,
    decision: QualificationDecision,
    criteria: Mapping[str, Any],
    prediction_id: UUID | None,
    sport_code: str = "football",
) -> PredictionAttempt:
    mode = validate_prediction_mode(prediction_mode)
    if decision.market_identity_sha256 != market_identity_sha256:
        raise ValueError("qualification market identity does not match persistence input")
    if decision.status not in {"qualified", "unqualified", "abstained", "unavailable"}:
        raise ValueError("unsupported qualification decision status")
    if decision.qualified != (decision.status == "qualified"):
        raise ValueError("qualification status and qualified flag disagree")
    if decision.status in {"qualified", "unqualified"} and prediction_id is None:
        raise ValueError("valid prediction decisions require prediction_id")
    if decision.status in {"abstained", "unavailable"} and prediction_id is not None:
        raise ValueError("abstention/unavailable decisions cannot reference a prediction")
    if session.get(MarketDefinition, market_identity_sha256) is None:
        raise ValueError("qualification market identity is not registered")
    if prediction_id is not None:
        prediction = session.get(Prediction, prediction_id)
        if prediction is None or prediction.match_id != match_id:
            raise ValueError("qualification prediction must exist and belong to the same match")
        if prediction.market_identity_sha256 != market_identity_sha256:
            raise ValueError("qualification prediction market identity mismatch")
        if decision.model_id is not None and str(prediction.model_id) != decision.model_id:
            raise ValueError("qualification model_id does not match the persisted prediction")
        if decision.model_version is not None and prediction.model_version != decision.model_version:
            raise ValueError("qualification model_version does not match the persisted prediction")
    model_id = UUID(decision.model_id) if decision.model_id is not None else None
    model_version = decision.model_version
    if (model_id is None) != (model_version is None):
        raise ValueError("qualification model_id and model_version must be supplied together")
    if model_id is not None and session.get(ModelVersion, (model_id, model_version)) is None:
        raise ValueError("qualification model version does not exist")
    ranking_score = decision.ranking_score
    if ranking_score is not None and not math.isfinite(float(ranking_score)):
        raise ValueError("qualification ranking_score must be finite or None")
    criteria_dict = dict(criteria)
    if criteria_dict.get("version") != decision.criteria_version:
        raise ValueError("qualification criteria version mismatch")
    existing = session.get(PredictionAttempt, attempt_id)
    fields = {
        "match_id": match_id,
        "sport_code": sport_code,
        "market_identity_sha256": market_identity_sha256,
        "prediction_mode": mode.value,
        "prediction_cutoff": prediction_cutoff,
        "attempt_revision": attempt_revision,
        "status": decision.status,
        "prediction_id": prediction_id,
        "criteria_version": decision.criteria_version,
        "criteria": criteria_dict,
        "reasons": list(decision.reasons),
        "uncertainty": dict(decision.uncertainty),
        "model_id": model_id,
        "model_version": model_version,
        "ranking_score": ranking_score,
    }
    if existing is not None:
        if any(getattr(existing, field) != value for field, value in fields.items()):
            raise ValueError("prediction attempt is immutable")
        return existing
    item = PredictionAttempt(attempt_id=attempt_id, **fields)
    session.add(item)
    session.flush()
    return item


def persist_prediction_settlement(
    session: Session,
    *,
    settlement_id: UUID,
    prediction_id: UUID,
    result_observation_id: UUID,
) -> PredictionSettlement:
    """Append a pending/provisional/final settlement from verified result evidence."""
    prediction = session.get(Prediction, prediction_id)
    observation = session.get(ResultObservation, result_observation_id)
    if prediction is None or observation is None:
        raise ValueError("settlement requires an existing prediction and result observation")
    if prediction.match_id != observation.match_id:
        raise ValueError("result observation must belong to the predicted match")
    source_record = (
        session.get(SourceRecord, observation.source_record_id)
        if observation.source_record_id is not None else None
    )
    finality = validate_observation_finality(observation.result_data, source_record)
    observation_time_status = validate_observation_time_evidence(observation.result_data, observation.observed_at)

    contract: MarketContract = _contract_for_prediction(session, prediction)
    settlement_payload: dict[str, Any] | None = None
    if observation.observation_status not in {"observed", "resolved"}:
        status = "provisional"
        reason = f"result_observation_status_{observation.observation_status}"
    elif finality.get("status") != "final" or observation_time_status != "verified":
        status = "pending"
        reason = "result_finality_or_observation_time_unverified"
    else:
        result_values = _canonical_result_values(observation.result_data)
        outcome = contract.result_outcome(result_values)
        settlement = contract.settle(result_values, prediction.prediction)
        settlement_payload = {
            "market_identity_sha256": prediction.market_identity_sha256,
            "selection": prediction.prediction,
            "outcome": outcome,
            "settlement": settlement,
            "probability_order": list(contract.outcomes),
        }
        reason = None
        status = "final"

    prior_rows = list(session.scalars(
        select(PredictionSettlement)
        .where(PredictionSettlement.prediction_id == prediction_id)
        .order_by(PredictionSettlement.settlement_revision)
    ))
    if prior_rows:
        prior = prior_rows[-1]
        if prior.result_observation_id == result_observation_id and prior.settlement_status == status and prior.settlement_result == settlement_payload:
            return prior
    revision = prior_rows[-1].settlement_revision + 1 if prior_rows else 1
    supersedes_id = prior_rows[-1].settlement_id if prior_rows else None
    if status == "final" and any(row.settlement_status == "final" for row in prior_rows):
        status = "corrected"
    item = PredictionSettlement(
        settlement_id=settlement_id,
        prediction_id=prediction_id,
        result_observation_id=result_observation_id,
        settlement_revision=revision,
        settlement_status=status,
        settlement_result=settlement_payload,
        supersedes_settlement_id=supersedes_id,
        settled_at=datetime.now(timezone.utc) if status in {"final", "corrected"} else None,
        reason=reason,
    )
    session.add(item)
    session.flush()
    return item


def settle_predictions_for_observation(
    session: Session,
    *,
    result_observation_id: UUID,
) -> tuple[PredictionSettlement, ...]:
    """Append settlement revisions for predictions tied to one observed result."""
    observation = session.get(ResultObservation, result_observation_id)
    if observation is None:
        raise ValueError(f"result observation {result_observation_id} does not exist")
    predictions = session.scalars(
        select(Prediction)
        .where(
            Prediction.match_id == observation.match_id,
            Prediction.status.in_(("generated", "published")),
        )
        .order_by(Prediction.predicted_at, Prediction.prediction_id)
    )
    return tuple(
        persist_prediction_settlement(
            session,
            settlement_id=uuid4(),
            prediction_id=prediction.prediction_id,
            result_observation_id=result_observation_id,
        )
        for prediction in predictions
    )


def evaluate_prediction_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    class_order: tuple[str, ...],
    prediction_mode: str,
    abstention_attempts: int = 0,
    unevaluated_attempts: int = 0,
) -> dict[str, Any]:
    """Evaluate final-settled predictions for one mode and one market only."""
    mode = validate_prediction_mode(prediction_mode)
    examples = list(rows)
    y_true: list[int] = []
    y_prob: list[list[float]] = []
    y_pred: list[int] = []
    for row in examples:
        if row.get("prediction_mode") != mode.value:
            raise ValueError("evaluation rows cannot mix prediction modes")
        if row.get("settlement_status") not in {"final", "corrected"}:
            continue
        outcome = row.get("outcome")
        if outcome not in class_order:
            raise ValueError(f"settled outcome {outcome!r} is not in this market class order")
        probabilities = row.get("probabilities")
        if not is_evidence_dict(probabilities) or set(probabilities) != set(class_order):
            raise ValueError("prediction probability classes do not match market class order")
        vector = [float(probabilities[label]) for label in class_order]
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in vector) or not math.isclose(sum(vector), 1.0, abs_tol=1e-6):
            raise ValueError("prediction probabilities must be finite, bounded, and sum to one")
        actual = class_order.index(outcome)
        y_true.append(actual)
        y_prob.append(vector)
        y_pred.append(int(np.argmax(vector)))
    if not y_true:
        total_attempts = abstention_attempts + unevaluated_attempts
        return {
            "prediction_mode": mode.value,
            "sample_count": 0,
            "abstention_count": abstention_attempts,
            "unevaluated_count": unevaluated_attempts,
            "coverage": 0.0,
            "abstention_rate": abstention_attempts / total_attempts if total_attempts else 0.0,
            "log_loss": None,
            "brier_score": None,
            "accuracy": None,
            "calibration_bins": [],
        }
    probabilities_array = np.asarray(y_prob, dtype=float)
    labels = list(range(len(class_order)))
    try:
        computed_log_loss = float(log_loss(y_true, probabilities_array, labels=labels))
    except ValueError:
        computed_log_loss = None
    one_hot = np.eye(len(class_order))[np.asarray(y_true)]
    brier = float(np.mean(np.sum((probabilities_array - one_hot) ** 2, axis=1)))
    confidence = probabilities_array.max(axis=1)
    correctness = np.asarray(y_pred) == np.asarray(y_true)
    calibration = []
    for low, high in ((0.0, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.0000001)):
        mask = (confidence >= low) & (confidence < high)
        if mask.any():
            calibration.append({"lower": low, "upper": high, "count": int(mask.sum()), "mean_confidence": float(confidence[mask].mean()), "accuracy": float(correctness[mask].mean())})
    total_attempts = len(y_true) + abstention_attempts + unevaluated_attempts
    return {
        "prediction_mode": mode.value,
        "sample_count": len(y_true),
        "abstention_count": abstention_attempts,
        "unevaluated_count": unevaluated_attempts,
        "coverage": len(y_true) / total_attempts if total_attempts else 0.0,
        "abstention_rate": abstention_attempts / total_attempts if total_attempts else 0.0,
        "log_loss": computed_log_loss,
        "brier_score": brier,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "calibration_bins": calibration,
    }


def evaluate_market_settlements(
    session: Session,
    *,
    market_identity_sha256: str,
    prediction_mode: str,
) -> dict[str, Any]:
    """Aggregate the latest settlement revision for each prediction in one market."""
    mode = validate_prediction_mode(prediction_mode)
    contract = get_market_contract_by_identity(market_identity_sha256)
    settlement_rows = session.execute(
        select(Prediction, PredictionSettlement)
        .join(PredictionSettlement, PredictionSettlement.prediction_id == Prediction.prediction_id)
        .where(
            Prediction.market_identity_sha256 == market_identity_sha256,
            Prediction.prediction_mode == mode.value,
        )
        .order_by(Prediction.prediction_id, PredictionSettlement.settlement_revision)
    ).all()
    latest_settlement: dict[UUID, tuple[Prediction, PredictionSettlement]] = {}
    for prediction, settlement in settlement_rows:
        latest_settlement[prediction.prediction_id] = (prediction, settlement)

    attempts = session.scalars(
        select(PredictionAttempt)
        .where(
            PredictionAttempt.market_identity_sha256 == market_identity_sha256,
            PredictionAttempt.prediction_mode == mode.value,
        )
        .order_by(PredictionAttempt.match_id, PredictionAttempt.attempt_revision)
    )
    latest_attempt: dict[UUID, PredictionAttempt] = {}
    for attempt in attempts:
        latest_attempt[attempt.match_id] = attempt
    abstention_count = sum(attempt.status != "qualified" for attempt in latest_attempt.values())
    qualified_prediction_ids = {
        attempt.prediction_id
        for attempt in latest_attempt.values()
        if attempt.status == "qualified" and attempt.prediction_id is not None
    }

    evaluation_rows: list[dict[str, Any]] = []
    final_count = pending_count = 0
    for prediction, settlement in latest_settlement.values():
        if prediction.prediction_id not in qualified_prediction_ids:
            continue
        if settlement.settlement_status in {"final", "corrected"}:
            final_count += 1
            result = settlement.settlement_result
            outcome = result.get("outcome") if isinstance(result, dict) else None
            evaluation_rows.append({
                "prediction_mode": prediction.prediction_mode,
                "settlement_status": settlement.settlement_status,
                "outcome": outcome,
                "probabilities": prediction.probabilities,
            })
        else:
            pending_count += 1
    pending_count += len(qualified_prediction_ids - set(latest_settlement))

    metrics = evaluate_prediction_rows(
        evaluation_rows,
        class_order=contract.label_classes,
        prediction_mode=mode.value,
        abstention_attempts=abstention_count,
        unevaluated_attempts=pending_count,
    )
    return {
        "market_identity_sha256": market_identity_sha256,
        "market_key": contract.key,
        "class_order": list(contract.label_classes),
        "prediction_mode": mode.value,
        "qualified_prediction_count": len(qualified_prediction_ids),
        "prediction_count_with_settlement": len(latest_settlement),
        "latest_final_settlement_count": final_count,
        "qualified_unsettled_prediction_count": pending_count,
        "latest_market_abstention_count": abstention_count,
        "metrics": metrics,
    }


def evaluate_and_persist_market_predictions(
    session: Session,
    *,
    model_id: UUID,
    model_version: str,
    market_identity_sha256: str,
    prediction_mode: str,
    evaluation_period_start: datetime,
    evaluation_period_end: datetime,
    criteria: PredictionEvaluationCriteria,
) -> PredictionEvaluation:
    """Evaluate settled qualified predictions, compare their training baseline, and persist evidence."""
    mode = validate_prediction_mode(prediction_mode)
    period_start = validate_timezone_aware_utc(evaluation_period_start, "evaluation_period_start")
    period_end = validate_timezone_aware_utc(evaluation_period_end, "evaluation_period_end")
    if period_start > period_end:
        raise ValueError("evaluation_period_start must not follow evaluation_period_end")
    model = session.get(ModelVersion, (model_id, model_version))
    if model is None:
        raise ValueError("prediction evaluation model version does not exist")
    if (
        model.market_identity_status != "verified"
        or model.market_identity_sha256 != market_identity_sha256
    ):
        raise ValueError("prediction evaluation market identity differs from registered model")
    contract = get_market_contract_by_identity(market_identity_sha256)
    configuration_reference = model.configuration_reference
    configuration = (
        configuration_reference.get("configuration")
        if is_evidence_dict(configuration_reference) else None
    )
    target_definition = configuration.get("target_definition") if is_evidence_dict(configuration) else None
    if not is_evidence_dict(target_definition) or target_definition.get("class_order") != list(contract.label_classes):
        raise ValueError("registered model class order does not match the market contract")

    attempts = session.execute(
        select(PredictionAttempt, Match)
        .join(Match, Match.match_id == PredictionAttempt.match_id)
        .where(
            PredictionAttempt.model_id == model_id,
            PredictionAttempt.model_version == model_version,
            PredictionAttempt.market_identity_sha256 == market_identity_sha256,
            PredictionAttempt.prediction_mode == mode.value,
            Match.event_time >= period_start,
            Match.event_time <= period_end,
        )
        .order_by(
            PredictionAttempt.match_id,
            PredictionAttempt.prediction_cutoff,
            PredictionAttempt.attempt_revision,
        )
    ).all()
    latest_attempts: dict[UUID, tuple[PredictionAttempt, Match]] = {}
    for attempt, match in attempts:
        latest_attempts[match.match_id] = (attempt, match)
    abstention_count = sum(
        attempt.status in {"unqualified", "unavailable", "abstained"}
        for attempt, _ in latest_attempts.values()
    )
    qualified_attempts = [
        (attempt, match)
        for attempt, match in latest_attempts.values()
        if attempt.status == "qualified" and attempt.prediction_id is not None
    ]
    qualified_prediction_ids = [attempt.prediction_id for attempt, _ in qualified_attempts]
    settlements_by_prediction: dict[UUID, PredictionSettlement] = {}
    if qualified_prediction_ids:
        settlement_rows = session.scalars(
            select(PredictionSettlement)
            .where(PredictionSettlement.prediction_id.in_(qualified_prediction_ids))
            .order_by(PredictionSettlement.prediction_id, PredictionSettlement.settlement_revision)
        )
        for settlement in settlement_rows:
            settlements_by_prediction[settlement.prediction_id] = settlement

    training_evaluation = session.scalar(
        select(ModelEvaluation)
        .where(
            ModelEvaluation.model_id == model_id,
            ModelEvaluation.model_version == model_version,
        )
        .order_by(ModelEvaluation.created_at.desc(), ModelEvaluation.evaluation_id)
        .limit(1)
    )
    baseline_values = (
        training_evaluation.metrics.get("training_frequency_baseline_probabilities")
        if training_evaluation is not None and is_evidence_dict(training_evaluation.metrics)
        else None
    )
    baseline_available = (
        isinstance(baseline_values, list)
        and len(baseline_values) == len(contract.label_classes)
        and all(_finite_metric(value) is not None and 0 <= float(value) <= 1 for value in baseline_values)
        and math.isclose(sum(float(value) for value in baseline_values), 1.0, abs_tol=1e-6)
    )
    if not baseline_available:
        baseline_values = None

    candidate_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    event_group_ids: list[datetime] = []
    prediction_evidence: list[dict[str, Any]] = []
    unevaluated_count = 0
    for attempt, match in qualified_attempts:
        prediction = session.get(Prediction, attempt.prediction_id)
        if prediction is None or prediction.match_id != match.match_id:
            raise ValueError("qualified prediction attempt references a missing or mismatched prediction")
        settlement = settlements_by_prediction.get(prediction.prediction_id)
        if settlement is None or settlement.settlement_status not in {"final", "corrected"}:
            unevaluated_count += 1
            continue
        result = settlement.settlement_result
        outcome = result.get("outcome") if is_evidence_dict(result) else None
        if outcome not in contract.label_classes:
            raise ValueError(f"settlement outcome {outcome!r} is outside the market class order")
        candidate_row = {
            "prediction_mode": prediction.prediction_mode,
            "settlement_status": settlement.settlement_status,
            "outcome": outcome,
            "probabilities": prediction.probabilities,
        }
        candidate_rows.append(candidate_row)
        if baseline_values is not None:
            baseline_rows.append({
                **candidate_row,
                "probabilities": {
                    label: float(baseline_values[index])
                    for index, label in enumerate(contract.label_classes)
                },
            })
        event_group_ids.append(match.event_time)

        observation = session.get(ResultObservation, settlement.result_observation_id)
        source_record = (
            session.get(SourceRecord, observation.source_record_id)
            if observation is not None and observation.source_record_id is not None else None
        )
        if observation is None or observation.match_id != match.match_id:
            raise ValueError("settlement result observation is missing or belongs to another match")
        finality = validate_observation_finality(observation.result_data, source_record)
        observation_time = validate_observation_time_evidence(observation.result_data, observation.observed_at)
        if finality.get("status") != "final" or observation_time != "verified":
            raise ValueError("prediction evaluation requires verified final result evidence")
        prediction_evidence.append({
            "prediction_id": str(prediction.prediction_id),
            "attempt_id": str(attempt.attempt_id),
            "settlement_id": str(settlement.settlement_id),
            "settlement_revision": settlement.settlement_revision,
            "result_observation_id": str(observation.result_observation_id),
            "source_record_id": str(source_record.source_record_id) if source_record else None,
            "source_revision": source_record.source_revision if source_record else None,
            "source_available_at": source_record.source_available_ts.isoformat() if source_record and source_record.source_available_ts else None,
            "source_snapshot_id": AsOfSelectionService._raw_reference(source_record).get("source_snapshot_id") if source_record else None,
            "source_snapshot_sha256": (
                AsOfSelectionService._raw_reference(source_record).get("source_snapshot_sha256")
                or AsOfSelectionService._raw_reference(source_record).get("snapshot_sha256")
            ) if source_record else None,
        })

    candidate_metrics = evaluate_prediction_rows(
        candidate_rows,
        class_order=contract.label_classes,
        prediction_mode=mode.value,
        abstention_attempts=abstention_count,
        unevaluated_attempts=unevaluated_count,
    )
    baseline_metrics = (
        evaluate_prediction_rows(
            baseline_rows,
            class_order=contract.label_classes,
            prediction_mode=mode.value,
            abstention_attempts=abstention_count,
            unevaluated_attempts=unevaluated_count,
        )
        if baseline_available else {"status": "unavailable", "reason": "training baseline probabilities missing"}
    )
    if candidate_rows and baseline_available:
        labels = [contract.label_classes.index(row["outcome"]) for row in candidate_rows]
        candidate_probabilities = np.asarray([
            [float(row["probabilities"][label]) for label in contract.label_classes]
            for row in candidate_rows
        ], dtype=float)
        baseline_probabilities = np.tile(
            np.asarray(baseline_values, dtype=float), (len(candidate_rows), 1)
        )
        comparison = _paired_event_group_log_loss_improvement(
            np.asarray(labels, dtype=int),
            candidate_probabilities,
            baseline_probabilities,
            np.asarray(event_group_ids, dtype=object),
            tuple(range(len(contract.label_classes))),
            criteria.bootstrap_repetitions,
            criteria.random_seed,
        )
    else:
        comparison = {
            "status": "unavailable",
            "reason": "no final settled predictions or no training-frequency baseline",
            "meaningful_predictive_improvement": False,
        }
    sample_count = int(candidate_metrics["sample_count"])
    evaluation_status = (
        "insufficient_data" if sample_count < criteria.minimum_final_predictions
        else "passed" if comparison.get("meaningful_predictive_improvement") is True
        else "failed"
    )
    evaluation_reference = {
        "market_identity_sha256": market_identity_sha256,
        "model_id": str(model_id),
        "model_version": model_version,
        "prediction_mode": mode.value,
        "evaluation_period_start": period_start.isoformat(),
        "evaluation_period_end": period_end.isoformat(),
        "prediction_evidence": prediction_evidence,
        "attempt_ids": sorted(str(attempt.attempt_id) for attempt, _ in latest_attempts.values()),
        "training_evaluation_id": str(training_evaluation.evaluation_id) if training_evaluation else None,
        "criteria": criteria.as_dict(),
    }
    hash_payload = {
        "evaluation_data_reference": evaluation_reference,
        "metrics": candidate_metrics,
        "baseline_metrics": baseline_metrics,
        "comparison": comparison,
        "evaluation_status": evaluation_status,
    }
    evaluation_sha256 = hashlib.sha256(json.dumps(
        hash_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    existing = session.scalar(select(PredictionEvaluation).where(
        PredictionEvaluation.evaluation_sha256 == evaluation_sha256
    ))
    if existing is not None:
        return existing
    ordered_event_times = sorted(event_group_ids)
    evaluation = PredictionEvaluation(
        evaluation_id=uuid5(NAMESPACE_URL, f"prediction-evaluation:{evaluation_sha256}"),
        model_id=model_id,
        model_version=model_version,
        market_identity_sha256=market_identity_sha256,
        prediction_mode=mode.value,
        evaluation_period_start=period_start,
        evaluation_period_end=period_end,
        evaluation_sha256=evaluation_sha256,
        evaluation_data_reference=evaluation_reference,
        metrics=candidate_metrics,
        baseline_metrics=baseline_metrics,
        comparison=comparison,
        evaluation_status=evaluation_status,
        criteria_version=criteria.version,
    )
    session.add(evaluation)
    session.flush()
    return evaluation


def persist_model_promotion_decision(
    session: Session,
    *,
    decision_id: UUID,
    model_id: UUID,
    model_version: str,
    evaluation_id: UUID,
    prediction_evaluation_id: UUID | None = None,
    decision: str,
    criteria_version: str,
    decided_at: datetime,
    reason: str,
    evidence: Mapping[str, Any],
    activated_by: str | None = None,
) -> tuple[ModelPromotionDecision, ActiveModel | None]:
    if decision not in {"promoted", "rejected", "deferred"}:
        raise ValueError("promotion decision must be promoted, rejected, or deferred")
    if not criteria_version.strip() or not reason.strip() or not is_evidence_dict(evidence):
        raise ValueError("promotion decisions require criteria version, reason, and evidence")
    model = session.get(ModelVersion, (model_id, model_version))
    evaluation = session.get(ModelEvaluation, evaluation_id)
    if model is None or evaluation is None or (evaluation.model_id, evaluation.model_version) != (model_id, model_version):
        raise ValueError("promotion evaluation must belong to the selected model version")
    prediction_evaluation = (
        session.get(PredictionEvaluation, prediction_evaluation_id)
        if prediction_evaluation_id is not None else None
    )
    if prediction_evaluation_id is not None and (
        prediction_evaluation is None
        or prediction_evaluation.model_id != model_id
        or prediction_evaluation.model_version != model_version
    ):
        raise ValueError("prediction evaluation must belong to the selected model version")
    computed_evidence = None
    if decision == "promoted":
        if criteria_version != PROMOTION_CRITERIA_VERSION:
            raise ValueError("promotion criteria version is unsupported")
        if prediction_evaluation is None:
            raise ValueError("model promotion requires a persisted prediction evaluation")
        computed_evidence = validate_model_promotion_eligibility(model, evaluation)
        computed_evidence["prediction_evaluation"] = validate_prediction_evaluation_for_promotion(
            model, prediction_evaluation
        )
    payload = {
        "model_id": model_id,
        "model_version": model_version,
        "evaluation_id": evaluation_id,
        "prediction_evaluation_id": prediction_evaluation_id,
        "decision": decision,
        "criteria_version": criteria_version,
        "decided_at": decided_at,
        "reason": reason,
        "evidence": {
            "criteria_evidence": computed_evidence,
            "operator_evidence": dict(evidence),
        } if computed_evidence is not None else dict(evidence),
    }
    existing = session.get(ModelPromotionDecision, decision_id)
    if existing is not None:
        if any(getattr(existing, field) != value for field, value in payload.items()):
            raise ValueError("model promotion decision is immutable")
        return existing, session.get(ActiveModel, model_id)
    record = ModelPromotionDecision(decision_id=decision_id, **payload)
    session.add(record)
    session.flush()
    active = None
    if decision == "promoted":
        if evaluation.evaluation_status != "passed":
            raise ValueError("model promotion requires a passed evaluation")
        active = activate_model_version(
            session,
            model_id=model_id,
            model_version=model_version,
            evaluation_id=evaluation_id,
            activated_at=decided_at,
            activation_reason=reason,
            activated_by=activated_by,
        )
    return record, active


def validate_prediction_evaluation_for_promotion(
    model: ModelVersion,
    evaluation: PredictionEvaluation,
) -> dict[str, Any]:
    if (
        evaluation.model_id != model.model_id
        or evaluation.model_version != model.model_version
        or evaluation.market_identity_sha256 != model.market_identity_sha256
        or evaluation.prediction_mode != "STRICT_PRE_MATCH"
    ):
        raise ValueError("prediction evaluation identity differs from the selected strict model")
    if evaluation.evaluation_status != "passed":
        raise ValueError("model promotion requires a passed prediction evaluation")
    comparison = evaluation.comparison
    interval = comparison.get("paired_event_group_bootstrap_95_ci") if is_evidence_dict(comparison) else None
    lower_bound = _finite_metric(interval.get("lower")) if is_evidence_dict(interval) else None
    if (
        not is_evidence_dict(comparison)
        or comparison.get("meaningful_predictive_improvement") is not True
        or lower_bound is None
        or lower_bound <= 0
    ):
        raise ValueError("prediction evaluation does not establish improvement over its baseline")
    return {
        "evaluation_id": str(evaluation.evaluation_id),
        "evaluation_sha256": evaluation.evaluation_sha256,
        "evaluation_status": evaluation.evaluation_status,
        "prediction_mode": evaluation.prediction_mode,
        "market_identity_sha256": evaluation.market_identity_sha256,
        "comparison": comparison,
    }


def validate_model_promotion_eligibility(
    model: ModelVersion,
    evaluation: ModelEvaluation,
) -> dict[str, Any]:
    """Require strict lineage, validation selection and paired test evidence for promotion."""
    training_reference = model.training_data_reference
    configuration = model.configuration_reference
    training_configuration = (
        configuration.get("configuration") if is_evidence_dict(configuration) else None
    )
    evaluation_configuration = evaluation.evaluation_configuration
    metrics = evaluation.metrics
    if (
        not is_evidence_dict(training_reference)
        or training_reference.get("prediction_mode") != "STRICT_PRE_MATCH"
        or training_reference.get("synthetic_test_fixture") is True
        or model.market_identity_status != "verified"
        or not model.artifact_content_hash
    ):
        raise ValueError("model lacks strict production-eligible training lineage")
    if not is_evidence_dict(training_configuration) or not is_evidence_dict(evaluation_configuration):
        raise ValueError("promotion requires serialized training and evaluation configurations")
    if evaluation_configuration.get("promotion_criteria_version") != PROMOTION_CRITERIA_VERSION:
        raise ValueError("evaluation was not assessed using the current promotion criteria")
    if evaluation_configuration.get("test_metrics_used_for_selection") is not False:
        raise ValueError("test metrics must not be used for candidate selection")
    if metrics.get("selected_validation_candidate") != "xgboost":
        raise ValueError("the strict candidate did not beat the baseline on validation")
    validation_loss = _finite_metric(metrics.get("validation_log_loss"))
    baseline_loss = _finite_metric(metrics.get("training_frequency_baseline_log_loss"))
    if validation_loss is None or baseline_loss is None or validation_loss >= baseline_loss:
        raise ValueError("validation log loss does not beat the training-frequency baseline")
    comparison = metrics.get("paired_test_comparison_vs_training_frequency_baseline")
    interval = comparison.get("paired_event_group_bootstrap_95_ci") if is_evidence_dict(comparison) else None
    lower_bound = _finite_metric(interval.get("lower")) if is_evidence_dict(interval) else None
    if (
        comparison.get("meaningful_predictive_improvement") is not True
        if is_evidence_dict(comparison) else True
    ) or lower_bound is None or lower_bound <= 0:
        raise ValueError("paired test bootstrap does not establish improvement over the baseline")
    if evaluation.evaluation_status != "passed" or model.evaluation_status != "passed":
        raise ValueError("only a passed model evaluation can be promoted")
    if evaluation.market_identity_sha256 != model.market_identity_sha256:
        raise ValueError("promotion market identity differs between model and evaluation")
    if evaluation.artifact_content_hash != model.artifact_content_hash:
        raise ValueError("promotion artifact hash differs between model and evaluation")
    return {
        "criteria_version": PROMOTION_CRITERIA_VERSION,
        "selected_validation_candidate": "xgboost",
        "validation_log_loss": validation_loss,
        "training_frequency_baseline_log_loss": baseline_loss,
        "test_metrics_used_for_selection": False,
        "paired_test_comparison": comparison,
        "evaluation_dataset_sha256": evaluation.evaluation_dataset_sha256,
        "training_dataset_sha256": evaluation.training_dataset_sha256,
        "market_identity_sha256": evaluation.market_identity_sha256,
        "artifact_content_hash": evaluation.artifact_content_hash,
    }


def _contract_for_prediction(session: Session, prediction: Prediction) -> MarketContract:
    if prediction.market_identity_status != "verified" or prediction.market_identity_sha256 is None:
        raise ValueError("prediction has no verified market identity and cannot be settled")
    definition = session.get(MarketDefinition, prediction.market_identity_sha256)
    if definition is None:
        raise ValueError("prediction market definition is missing")
    return get_market_contract_by_identity(definition.identity_sha256)


def _canonical_result_values(result_data: Mapping[str, Any]) -> dict[str, Any]:
    values = dict(result_data)
    stats = result_data.get("fdco_stats")
    if is_evidence_dict(stats):
        mappings = {
            "hc": "home_corners", "ac": "away_corners",
            "hy": "home_yellows", "ay": "away_yellows",
            "hr": "home_reds", "ar": "away_reds",
            "hthg": "half_time_home_goals", "htag": "half_time_away_goals",
        }
        for source_key, result_key in mappings.items():
            if source_key in stats and stats[source_key] is not None:
                values[result_key] = stats[source_key]
    return values


def _finite_metric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None