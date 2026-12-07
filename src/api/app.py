from collections.abc import Generator
from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from src.api.schemas import (
    MatchDetailResponse,
    MatchResponse,
    ModelResponse,
    Page,
    PredictionResponse,
    UpcomingFixturePredictionsResponse,
    UpcomingMarketPredictionResponse,
)
from src.db.models import FeatureSet, Match, ModelVersion, Prediction, PredictionAttempt
from src.db.repositories import MatchRepository, ModelRepository, PredictionRepository
from src.db.session import create_session_factory
from src.market_contracts import REQUIRED_MARKETS


def _validate_range(event_from: datetime | None, event_to: datetime | None) -> None:
    for field, value in (("event_from", event_from), ("event_to", event_to)):
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise HTTPException(status_code=422, detail=f"{field} must include a timezone offset")
    if event_from is not None and event_to is not None and event_from > event_to:
        raise HTTPException(status_code=422, detail="event_from must be before or equal to event_to")


def create_app(session_factory: sessionmaker[Session] | None = None) -> FastAPI:
    app = FastAPI(
        title="Sports Predictions API",
        version="0.1.0",
        description="Read-only API for persisted sports match and prediction records.",
    )
    app.state.session_factory = session_factory

    def get_session() -> Generator[Session, None, None]:
        factory = app.state.session_factory
        if factory is None:
            try:
                factory = create_session_factory()
                app.state.session_factory = factory
            except RuntimeError as error:
                raise HTTPException(status_code=503, detail="Database is not configured") from error
        with factory() as session:
            yield session

    @app.get("/health", response_model=None)
    def health(
        session: Annotated[Session, Depends(get_session)],
    ) -> dict[str, str | dict[str, str]]:
        try:
            session.execute(text("SELECT 1"))
        except Exception as error:
            raise HTTPException(status_code=503, detail="Database unavailable") from error
        return {"status": "ok", "version": app.version, "dependencies": {"database": "ok"}}

    @app.get("/matches", response_model=Page[MatchResponse])
    def list_matches(
        session: Annotated[Session, Depends(get_session)],
        league: str | None = None,
        season: str | None = None,
        event_from: datetime | None = None,
        event_to: datetime | None = None,
        status: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, list[Match] | int]:
        _validate_range(event_from, event_to)
        items = MatchRepository(session).list(
            league=league,
            season=season,
            event_from=event_from,
            event_to=event_to,
            status=status,
            limit=limit,
            offset=offset,
        )
        return {"items": items, "limit": limit, "offset": offset}

    @app.get("/matches/{match_id}", response_model=MatchDetailResponse)
    def get_match(match_id: UUID, session: Annotated[Session, Depends(get_session)]):
        match = MatchRepository(session).detail(match_id)
        if match is None:
            raise HTTPException(status_code=404, detail="Match not found")
        return match

    @app.get("/predictions", response_model=Page[PredictionResponse])
    def list_predictions(
        session: Annotated[Session, Depends(get_session)],
        match_id: UUID | None = None,
        model_id: UUID | None = None,
        feature_version: str | None = None,
        event_from: datetime | None = None,
        event_to: datetime | None = None,
        status: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, list[Prediction] | int]:
        _validate_range(event_from, event_to)
        items = PredictionRepository(session).list(
            match_id=match_id,
            model_id=model_id,
            feature_version=feature_version,
            event_from=event_from,
            event_to=event_to,
            status=status,
            limit=limit,
            offset=offset,
        )
        return {"items": items, "limit": limit, "offset": offset}

    @app.get("/predictions/{prediction_id}", response_model=PredictionResponse)
    def get_prediction(prediction_id: UUID, session: Annotated[Session, Depends(get_session)]):
        prediction = PredictionRepository(session).get(prediction_id)
        if prediction is None:
            raise HTTPException(status_code=404, detail="Prediction not found")
        return prediction

    @app.get("/models", response_model=Page[ModelResponse])
    def list_models(
        session: Annotated[Session, Depends(get_session)],
        model_type: str | None = None,
        status: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, list[ModelVersion] | int]:
        items = ModelRepository(session).list(
            model_type=model_type,
            status=status,
            limit=limit,
            offset=offset,
        )
        return {"items": items, "limit": limit, "offset": offset}

    @app.get("/models/{model_id}", response_model=list[ModelResponse])
    def get_model(
        model_id: UUID,
        session: Annotated[Session, Depends(get_session)],
        model_version: str | None = None,
    ):
        versions = ModelRepository(session).get(model_id, model_version)
        if not versions:
            raise HTTPException(status_code=404, detail="Model not found")
        return versions

    @app.get("/upcoming-predictions", response_model=list[UpcomingFixturePredictionsResponse])
    def list_upcoming_predictions(
        session: Annotated[Session, Depends(get_session)],
        cutoff: datetime | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ):
        effective_cutoff = cutoff or datetime.now(timezone.utc)
        if effective_cutoff.tzinfo is None or effective_cutoff.utcoffset() is None:
            raise HTTPException(status_code=422, detail="cutoff must include a timezone offset")
        fixtures = list(session.scalars(
            select(Match)
            .where(Match.status == "scheduled", Match.event_time > effective_cutoff)
            .order_by(Match.event_time, Match.match_id)
            .limit(limit)
        ))
        output = []
        for fixture in fixtures:
            attempts = list(session.scalars(
                select(PredictionAttempt)
                .where(
                    PredictionAttempt.match_id == fixture.match_id,
                    PredictionAttempt.prediction_mode == "STRICT_PRE_MATCH",
                    PredictionAttempt.prediction_cutoff <= effective_cutoff,
                )
                .order_by(
                    PredictionAttempt.market_identity_sha256,
                    PredictionAttempt.prediction_cutoff.desc(),
                    PredictionAttempt.attempt_revision.desc(),
                )
            ))
            latest_by_market = {}
            for attempt in attempts:
                latest_by_market.setdefault(attempt.market_identity_sha256, attempt)
            market_attempts = []
            qualified: list[tuple[str, PredictionAttempt]] = []
            reasons = []
            for _, contract in sorted(REQUIRED_MARKETS.items()):
                attempt = latest_by_market.get(contract.identity_sha256)
                if attempt is None:
                    market_attempts.append(UpcomingMarketPredictionResponse(
                        market_identity_sha256=contract.identity_sha256,
                        status="not_attempted",
                        reasons=["no_persisted_strict_attempt"],
                        attempt=None,
                        prediction=None,
                        model_artifact_content_hash=None,
                        feature_set_artifact_content_hash=None,
                        source_data_reference=None,
                    ))
                    continue
                prediction = session.get(Prediction, attempt.prediction_id) if attempt.prediction_id else None
                model = (
                    session.get(ModelVersion, (prediction.model_id, prediction.model_version))
                    if prediction is not None else None
                )
                feature_set = session.get(FeatureSet, prediction.feature_set_id) if prediction is not None else None
                if attempt.status == "qualified":
                    qualified.append((contract.identity_sha256, attempt))
                elif attempt.status in {"unqualified", "unavailable", "abstained"}:
                    reasons.extend(attempt.reasons)
                market_attempts.append(UpcomingMarketPredictionResponse(
                    market_identity_sha256=contract.identity_sha256,
                    status=attempt.status,
                    reasons=list(attempt.reasons),
                    attempt=attempt,
                    prediction=prediction,
                    model_artifact_content_hash=model.artifact_content_hash if model else None,
                    feature_set_artifact_content_hash=feature_set.artifact_content_hash if feature_set else None,
                    source_data_reference=feature_set.source_data_reference if feature_set else None,
                ))
            coverage_complete = all(
                contract.identity_sha256 in latest_by_market
                for contract in REQUIRED_MARKETS.values()
            )
            strongest = max(
                qualified,
                key=lambda pair: (
                    float(pair[1].ranking_score) if pair[1].ranking_score is not None else float("-inf"),
                    pair[0],
                ),
                default=None,
            )
            output.append(UpcomingFixturePredictionsResponse(
                match_id=fixture.match_id,
                sport=fixture.sport,
                league=fixture.league,
                season=fixture.season,
                home_team=fixture.home_team,
                away_team=fixture.away_team,
                event_time=fixture.event_time,
                output_mode="both",
                market_attempts=market_attempts,
                qualified_markets=[identity for identity, _ in qualified],
                strongest_qualified_market_identity_sha256=strongest[0] if strongest else None,
                market_coverage_complete=coverage_complete,
                abstained=(not qualified) if coverage_complete else None,
                abstention_reasons=sorted(set(reasons)) if coverage_complete and not qualified else [],
            ))
        return output

    return app


app = create_app()