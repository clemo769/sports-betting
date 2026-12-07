"""Independent per-fixture, per-market strict prediction orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence
from uuid import UUID

from src.market_contracts import MarketContract, REQUIRED_MARKETS
from src.features.temporal_contract import validate_prediction_mode, validate_prediction_timing
from src.qualification import (
    MarketQualificationCandidate,
    QualificationBatch,
    QualificationCriteria,
    qualify_markets_both,
)
from src.temporal import PredictionMode


@dataclass(frozen=True)
class FeatureArtifact:
    feature_set_id: UUID
    feature_version: str
    feature_generation_version: str
    schema_version: str
    feature_payload: Mapping[str, Any]
    source_data_reference: Mapping[str, Any]
    scheduled_event_time: datetime


@dataclass(frozen=True)
class EligibleModel:
    model_id: UUID
    model_version: str
    feature_version: str
    prediction_mode: str
    identity_status: str
    evaluation_status: str
    evaluation_data: Mapping[str, Any] | None
    opaque: Any = None


@dataclass(frozen=True)
class MarketAttemptOutput:
    match_id: UUID
    market_identity_sha256: str
    status: str
    prediction_id: UUID | None
    reasons: tuple[str, ...]
    probabilities: Mapping[str, float] | None
    model_id: UUID | None = None
    model_version: str | None = None
    uncertainty: Mapping[str, Any] | None = None
    ranking_score: float | None = None


@dataclass(frozen=True)
class FixturePredictionOutput:
    match_id: UUID
    prediction_cutoff: datetime
    attempts: tuple[MarketAttemptOutput, ...]
    qualification: QualificationBatch


ModelResolver = Callable[[Any, MarketContract], EligibleModel | None]
FeatureBuilder = Callable[[Any, datetime, EligibleModel], FeatureArtifact]
Predictor = Callable[[EligibleModel, FeatureArtifact, MarketContract], Mapping[str, Any]]
PredictionWriter = Callable[[Any, EligibleModel, FeatureArtifact, MarketContract, Mapping[str, float], str, float], UUID]
AttemptWriter = Callable[[Any, MarketContract, datetime, MarketAttemptOutput, QualificationCriteria], None]


class UpcomingPredictionEngine:
    """Orchestrate independent markets without cross-market suppression."""

    def __init__(
        self,
        *,
        model_resolver: ModelResolver,
        feature_builder: FeatureBuilder,
        predictor: Predictor,
        prediction_writer: PredictionWriter,
        attempt_writer: AttemptWriter,
        markets: Mapping[str, MarketContract] | None = None,
    ):
        self.model_resolver = model_resolver
        self.feature_builder = feature_builder
        self.predictor = predictor
        self.prediction_writer = prediction_writer
        self.attempt_writer = attempt_writer
        self.markets = dict(markets or REQUIRED_MARKETS)

    def generate(
        self,
        fixtures: Sequence[Any],
        *,
        prediction_cutoffs: Mapping[UUID | str, datetime],
        criteria: QualificationCriteria,
        predicted_at: datetime,
        prediction_mode: str | PredictionMode = PredictionMode.STRICT_PRE_MATCH,
    ) -> tuple[FixturePredictionOutput, ...]:
        mode = validate_prediction_mode(prediction_mode)
        if mode is not PredictionMode.STRICT_PRE_MATCH:
            raise ValueError("upcoming fixture prediction requires STRICT_PRE_MATCH mode")
        if predicted_at.tzinfo is None or predicted_at.utcoffset() is None:
            raise ValueError("predicted_at must be timezone-aware")
        outputs: list[FixturePredictionOutput] = []
        for fixture in sorted(fixtures, key=lambda match: (match.event_time, str(match.match_id))):
            cutoff = prediction_cutoffs.get(fixture.match_id, prediction_cutoffs.get(str(fixture.match_id)))
            if cutoff is None:
                raise ValueError(f"prediction cutoff missing for fixture {fixture.match_id}")
            validate_prediction_timing(mode, cutoff, fixture.event_time, predicted_at)
            market_rows: list[MarketAttemptOutput] = []
            candidates: list[MarketQualificationCandidate] = []
            for _, contract in sorted(self.markets.items()):
                model = self.model_resolver(fixture, contract)
                if model is None:
                    attempt = MarketAttemptOutput(
                        fixture.match_id, contract.identity_sha256, "unavailable", None,
                        ("eligible_strict_model_missing",), None,
                    )
                    market_rows.append(attempt)
                    candidates.append(self._candidate(contract, None, attempt))
                    continue
                if model.prediction_mode != PredictionMode.STRICT_PRE_MATCH.value:
                    attempt = MarketAttemptOutput(
                        fixture.match_id, contract.identity_sha256, "unavailable", None,
                        ("retrospective_model_not_strict_eligible",), None,
                    )
                    market_rows.append(attempt)
                    candidates.append(self._candidate(contract, model, attempt))
                    continue
                try:
                    feature = self.feature_builder(fixture, cutoff, model)
                    if feature.feature_version != model.feature_version:
                        raise ValueError("feature_version_incompatible_with_model")
                    raw_probabilities = self.predictor(model, feature, contract)
                    probabilities = contract.validate_probabilities(raw_probabilities)
                    prediction = max(contract.outcomes, key=lambda label: probabilities[label])
                    confidence = max(probabilities.values())
                except Exception as error:
                    attempt = MarketAttemptOutput(
                        fixture.match_id, contract.identity_sha256, "unavailable", None,
                        (f"prediction_unavailable:{type(error).__name__}:{error}",), None,
                    )
                    market_rows.append(attempt)
                    candidates.append(self._candidate(contract, model, attempt))
                    continue

                prediction_id = self.prediction_writer(
                    fixture, model, feature, contract, probabilities, prediction, confidence
                )
                attempt = MarketAttemptOutput(
                    fixture.match_id, contract.identity_sha256, "valid", prediction_id, (), probabilities
                )
                market_rows.append(attempt)
                candidates.append(self._candidate(contract, model, attempt))

            qualification = qualify_markets_both(candidates, criteria)
            decisions_by_identity = {
                decision.market_identity_sha256: decision for decision in qualification.decisions
            }
            finalized_attempts = []
            for attempt, (_, contract) in zip(market_rows, sorted(self.markets.items())):
                decision = decisions_by_identity[attempt.market_identity_sha256]
                final_attempt = MarketAttemptOutput(
                    match_id=attempt.match_id,
                    market_identity_sha256=attempt.market_identity_sha256,
                    status=decision.status,
                    prediction_id=attempt.prediction_id,
                    reasons=decision.reasons,
                    probabilities=attempt.probabilities,
                    model_id=UUID(decision.model_id) if decision.model_id else None,
                    model_version=decision.model_version,
                    uncertainty=decision.uncertainty,
                    ranking_score=decision.ranking_score,
                )
                finalized_attempts.append(final_attempt)
                self.attempt_writer(fixture, contract, cutoff, final_attempt, criteria)
            outputs.append(FixturePredictionOutput(
                fixture.match_id,
                cutoff,
                tuple(finalized_attempts),
                qualification,
            ))
        return tuple(outputs)

    @staticmethod
    def _candidate(
        contract: MarketContract,
        model: EligibleModel | None,
        attempt: MarketAttemptOutput,
    ) -> MarketQualificationCandidate:
        return MarketQualificationCandidate(
            market_identity_sha256=contract.identity_sha256,
            model_id=str(model.model_id) if model is not None else None,
            model_version=model.model_version if model is not None else None,
            prediction_mode=model.prediction_mode if model is not None else None,
            identity_status=model.identity_status if model is not None else "unknown",
            evaluation_status=model.evaluation_status if model is not None else None,
            evaluation_data=model.evaluation_data if model is not None else None,
            prediction_valid=attempt.probabilities is not None,
            prediction={"prediction_id": str(attempt.prediction_id)} if attempt.prediction_id else None,
            unavailable_reason=attempt.reasons[0] if attempt.status == "unavailable" and attempt.reasons else None,
        )


def predict_xgboost(model: EligibleModel, feature: FeatureArtifact, market: MarketContract) -> Mapping[str, float]:
    """Load a verified registered XGBoost artifact and return contract-ordered probabilities."""
    import numpy as np
    import xgboost as xgb

    from src.models.artifact_storage import read_verified_bytes, resolve_local_artifact_uri
    from src.source_evidence import is_evidence_dict

    record = model.opaque
    configuration_reference = getattr(record, "configuration_reference", None)
    artifact_reference = getattr(record, "artifact_reference", None)
    artifact_hash = getattr(record, "artifact_content_hash", None)
    if not artifact_hash:
        raise ValueError("strict model artifact hash is missing")
    configuration = configuration_reference.get("configuration") if is_evidence_dict(configuration_reference) else None
    if not is_evidence_dict(configuration):
        raise ValueError("model training configuration is missing")
    feature_names = configuration.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError("model feature order is missing")
    target_definition = configuration.get("target_definition")
    class_order = target_definition.get("class_order") if isinstance(target_definition, Mapping) else None
    if class_order != list(market.label_classes):
        raise ValueError("model class order does not match market contract")
    missing = [name for name in feature_names if name not in feature.feature_payload]
    if missing:
        raise ValueError(f"feature payload is missing model inputs: {missing}")
    values = np.asarray(
        [[feature.feature_payload[name] if feature.feature_payload[name] is not None else np.nan for name in feature_names]],
        dtype=float,
    )
    booster = xgb.Booster()
    booster.load_model(bytearray(read_verified_bytes(resolve_local_artifact_uri(artifact_reference), artifact_hash)))
    matrix = xgb.DMatrix(values, feature_names=feature_names)
    raw_probabilities = np.asarray(booster.predict(matrix))
    if len(market.outcomes) == 2 and raw_probabilities.size == 1:
        positive = float(raw_probabilities.reshape(-1)[0])
        return {class_order[1]: positive, class_order[0]: 1.0 - positive}
    probabilities = raw_probabilities.reshape(-1)
    if probabilities.size != len(class_order):
        raise ValueError("model output class count does not match market contract")
    return {outcome: float(probabilities[index]) for index, outcome in enumerate(class_order)}