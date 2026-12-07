from datetime import datetime
from decimal import Decimal
from typing import Any, Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict


PageItem = TypeVar("PageItem")


class Page(BaseModel, Generic[PageItem]):
    items: list[PageItem]
    limit: int
    offset: int


class MatchResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    match_id: UUID
    sport: str
    league: str
    season: str
    home_team: str
    away_team: str
    event_time: datetime
    status: str
    created_at: datetime
    updated_at: datetime


class SourceRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source_record_id: UUID
    source: str
    source_id: str
    source_revision: int
    source_event_ts: datetime | None
    source_available_ts: datetime | None
    source_available_ref: str | None
    ingest_ts: datetime
    original_filename: str | None
    parser_version: str | None


class ResultObservationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    result_observation_id: UUID
    source_record_id: UUID | None
    result_data: dict[str, Any]
    observed_at: datetime
    observation_status: str
    supersedes_observation_id: UUID | None
    resolution_reason: str | None
    resolved_at: datetime | None
    resolved_by: str | None


class MatchDetailResponse(MatchResponse):
    source_records: list[SourceRecordResponse]
    result_observations: list[ResultObservationResponse]


class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    prediction_id: UUID
    match_id: UUID
    feature_set_id: UUID
    model_id: UUID
    model_version: str
    feature_version: str
    sport_code: str | None = None
    market_identity_sha256: str | None = None
    prediction_cutoff: datetime
    predicted_at: datetime
    prediction: str
    probabilities: dict[str, Any]
    confidence: Decimal | None
    status: str


class PredictionAttemptResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    attempt_id: UUID
    match_id: UUID
    sport_code: str
    market_identity_sha256: str
    prediction_mode: str
    prediction_cutoff: datetime
    attempt_revision: int
    status: str
    prediction_id: UUID | None
    criteria_version: str | None
    criteria: dict[str, Any]
    reasons: list[str]
    uncertainty: dict[str, Any]
    model_id: UUID | None
    model_version: str | None
    ranking_score: Decimal | None


class UpcomingMarketPredictionResponse(BaseModel):
    market_identity_sha256: str
    status: str
    reasons: list[str]
    attempt: PredictionAttemptResponse | None
    prediction: PredictionResponse | None
    model_artifact_content_hash: str | None
    feature_set_artifact_content_hash: str | None
    source_data_reference: dict[str, Any] | None


class UpcomingFixturePredictionsResponse(BaseModel):
    match_id: UUID
    sport: str
    league: str
    season: str
    home_team: str
    away_team: str
    event_time: datetime
    output_mode: str
    market_attempts: list[UpcomingMarketPredictionResponse]
    qualified_markets: list[str]
    strongest_qualified_market_identity_sha256: str | None
    market_coverage_complete: bool
    abstained: bool | None
    abstention_reasons: list[str]


class ModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_id: UUID
    model_version: str
    model_type: str
    feature_version: str
    feature_schema_version: str | None = None
    training_run_id: UUID
    training_data_reference: dict[str, Any]
    artifact_reference: str
    artifact_content_hash: str | None = None
    configuration_reference: dict[str, Any] | None
    created_at: datetime
    evaluation_status: str