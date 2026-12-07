"""Database-backed upcoming-fixture prediction workflow."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Mapping
from uuid import uuid4

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.ingestion import persist_feature_set, persist_prediction
from src.db.lifecycle import persist_qualification_decision
from src.db.models import (
    ActiveModel,
    Match,
    ModelEvaluation,
    ModelFamily,
    ModelVersion,
    PredictionAttempt,
)
from src.features.feature_builder import build_as_of_features
from src.market_contracts import MarketContract
from src.prediction_engine import (
    EligibleModel,
    FeatureArtifact,
    MarketAttemptOutput,
    UpcomingPredictionEngine,
    predict_xgboost,
)
from src.qualification import QualificationCriteria, QualificationDecision
from src.temporal import PredictionMode


def generate_upcoming_predictions(
    session: Session,
    *,
    criteria: QualificationCriteria,
    predicted_at: datetime | None = None,
) -> tuple[Any, ...]:
    """Generate and persist independent market attempts for all future fixtures."""
    generated_at = predicted_at or datetime.now(timezone.utc)
    if generated_at.tzinfo is None or generated_at.utcoffset() is None:
        raise ValueError("predicted_at must be timezone-aware")
    fixtures = list(session.scalars(
        select(Match)
        .where(Match.status == "scheduled", Match.event_time > generated_at)
        .order_by(Match.event_time, Match.match_id)
    ))
    selector = AsOfSelectionService(AsOfSelectionRepository(session))

    def resolve_model(_fixture: Match, contract: MarketContract) -> EligibleModel | None:
        family = session.scalar(select(ModelFamily).where(
            ModelFamily.market_identity_sha256 == contract.identity_sha256,
            ModelFamily.identity_status == "verified",
        ))
        if family is None:
            return None
        active = session.get(ActiveModel, family.model_id)
        if active is None or active.market_identity_sha256 != contract.identity_sha256:
            return None
        model_record = session.get(ModelVersion, (active.model_id, active.model_version))
        evaluation = session.get(ModelEvaluation, active.evaluation_id)
        if model_record is None or evaluation is None:
            return None
        training_reference = model_record.training_data_reference
        prediction_mode = (
            training_reference.get("prediction_mode")
            if isinstance(training_reference, dict) else None
        )
        metrics = evaluation.metrics if isinstance(evaluation.metrics, dict) else {}
        qualification_metrics = {
            "evaluation_split": "validation",
            "validation_sample_count": metrics.get("validation_sample_count"),
            "validation_log_loss": metrics.get("validation_log_loss"),
            "training_frequency_baseline_log_loss": metrics.get("training_frequency_baseline_log_loss"),
            "validation_calibration_error": metrics.get("validation_calibration_error"),
            "feature_coverage": metrics.get("feature_coverage"),
            "verified_source_coverage": metrics.get("verified_source_coverage"),
            "prediction_uncertainty": metrics.get("prediction_uncertainty"),
        }
        return EligibleModel(
            model_id=model_record.model_id,
            model_version=model_record.model_version,
            feature_version=model_record.feature_version,
            prediction_mode=str(prediction_mode or ""),
            identity_status=active.identity_status,
            evaluation_status=evaluation.evaluation_status,
            evaluation_data=qualification_metrics,
            opaque=model_record,
        )

    def build_features(fixture: Match, cutoff: datetime, eligible: EligibleModel) -> FeatureArtifact:
        model_record = eligible.opaque
        configuration_reference = model_record.configuration_reference
        configuration = (
            configuration_reference.get("configuration")
            if isinstance(configuration_reference, dict) else None
        )
        if not isinstance(configuration, dict):
            raise ValueError("registered model configuration is missing")
        feature_contracts = configuration.get("feature_contracts")
        feature_generation_versions = (
            feature_contracts.get("feature_generation_versions")
            if isinstance(feature_contracts, dict) else None
        )
        feature_names = configuration.get("feature_names")
        if (
            not isinstance(feature_generation_versions, list)
            or len(feature_generation_versions) != 1
            or not isinstance(feature_names, list)
            or not feature_names
            or not model_record.feature_schema_version
        ):
            raise ValueError("registered model feature contract is incomplete")
        frame = build_as_of_features(
            [fixture],
            as_of_selector=selector,
            prediction_cutoffs={fixture.match_id: cutoff},
            prediction_mode=PredictionMode.STRICT_PRE_MATCH,
            feature_version=model_record.feature_version,
            schema_version=model_record.feature_schema_version,
            feature_generation_version=feature_generation_versions[0],
        )
        row = frame.iloc[0]
        missing = [name for name in feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"as-of feature builder omitted model inputs: {missing}")
        payload: dict[str, Any] = {}
        for name in feature_names:
            value = row[name]
            payload[name] = None if pd.isna(value) else float(value)
        source_reference = json.loads(str(row["source_data_reference_json"]))
        return FeatureArtifact(
            feature_set_id=uuid4(),
            feature_version=model_record.feature_version,
            feature_generation_version=str(row["feature_generation_version"]),
            schema_version=str(row["schema_version"]),
            feature_payload=payload,
            source_data_reference=source_reference,
            scheduled_event_time=fixture.event_time,
        )

    def write_prediction(
        fixture: Match,
        model: EligibleModel,
        feature: FeatureArtifact,
        contract: MarketContract,
        probabilities: Mapping[str, float],
        selection: str,
        confidence: float,
    ):
        cutoff = datetime.fromisoformat(str(feature.source_data_reference["prediction_cutoff"]))
        persist_feature_set(
            session,
            feature_set_id=feature.feature_set_id,
            match_id=fixture.match_id,
            prediction_cutoff=cutoff,
            feature_version=feature.feature_version,
            feature_generation_version=feature.feature_generation_version,
            source_data_reference=dict(feature.source_data_reference),
            schema_version=feature.schema_version,
            feature_payload=dict(feature.feature_payload),
            prediction_mode=PredictionMode.STRICT_PRE_MATCH,
            scheduled_event_time_at_cutoff=feature.scheduled_event_time,
        )
        prediction_id = uuid4()
        persist_prediction(
            session,
            prediction_id=prediction_id,
            match_id=fixture.match_id,
            feature_set_id=feature.feature_set_id,
            model_id=model.model_id,
            model_version=model.model_version,
            feature_version=model.feature_version,
            prediction_cutoff=cutoff,
            predicted_at=generated_at,
            prediction=selection,
            probabilities=dict(probabilities),
            confidence=confidence,
            status="generated",
            prediction_mode=PredictionMode.STRICT_PRE_MATCH,
            market_identity_sha256=contract.identity_sha256,
            sport_code=fixture.sport,
        )
        return prediction_id

    def write_attempt(
        fixture: Match,
        contract: MarketContract,
        cutoff: datetime,
        attempt: MarketAttemptOutput,
        qualification_criteria: QualificationCriteria,
    ) -> None:
        previous_revision = session.scalar(select(func.max(PredictionAttempt.attempt_revision)).where(
            PredictionAttempt.match_id == fixture.match_id,
            PredictionAttempt.market_identity_sha256 == contract.identity_sha256,
            PredictionAttempt.prediction_mode == PredictionMode.STRICT_PRE_MATCH.value,
        ))
        status = attempt.status
        decision = QualificationDecision(
            market_identity_sha256=contract.identity_sha256,
            status=status,
            qualified=status == "qualified",
            reasons=attempt.reasons,
            uncertainty=dict(attempt.uncertainty or {}),
            criteria_version=qualification_criteria.version,
            model_id=str(attempt.model_id) if attempt.model_id else None,
            model_version=attempt.model_version,
            prediction={"prediction_id": str(attempt.prediction_id)} if attempt.prediction_id else None,
            ranking_score=attempt.ranking_score,
        )
        persist_qualification_decision(
            session,
            attempt_id=uuid4(),
            match_id=fixture.match_id,
            market_identity_sha256=contract.identity_sha256,
            prediction_mode=PredictionMode.STRICT_PRE_MATCH.value,
            prediction_cutoff=cutoff,
            attempt_revision=(previous_revision or 0) + 1,
            decision=decision,
            criteria=qualification_criteria.as_dict(),
            prediction_id=attempt.prediction_id,
            sport_code=fixture.sport,
        )

    engine = UpcomingPredictionEngine(
        model_resolver=resolve_model,
        feature_builder=build_features,
        predictor=predict_xgboost,
        prediction_writer=write_prediction,
        attempt_writer=write_attempt,
    )
    cutoffs = {fixture.match_id: generated_at for fixture in fixtures}
    return engine.generate(
        fixtures,
        prediction_cutoffs=cutoffs,
        criteria=criteria,
        predicted_at=generated_at,
        prediction_mode=PredictionMode.STRICT_PRE_MATCH,
    )