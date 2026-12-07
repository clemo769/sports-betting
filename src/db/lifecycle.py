"""Prediction qualification, settlement, evaluation, and promotion services."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Mapping
from uuid import UUID, uuid4

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.ingestion import activate_model_version
from src.db.models import (
    ActiveModel,
    MarketDefinition,
    ModelEvaluation,
    ModelPromotionDecision,
    ModelVersion,
    Prediction,
    PredictionAttempt,
    PredictionSettlement,
    ResultObservation,
    SourceRecord,
)
from src.db.result_finality import validate_observation_finality, validate_observation_time_evidence
from src.market_contracts import MarketContract, get_market_contract_by_identity
from src.market_identity import MarketDefinition as MarketIdentity
from src.qualification import QualificationDecision
from src.source_evidence import is_evidence_dict
from src.features.temporal_contract import validate_prediction_mode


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


def persist_model_promotion_decision(
    session: Session,
    *,
    decision_id: UUID,
    model_id: UUID,
    model_version: str,
    evaluation_id: UUID,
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
    payload = {
        "model_id": model_id,
        "model_version": model_version,
        "evaluation_id": evaluation_id,
        "decision": decision,
        "criteria_version": criteria_version,
        "decided_at": decided_at,
        "reason": reason,
        "evidence": dict(evidence),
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