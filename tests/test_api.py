from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4
import asyncio

import httpx

from src.api import app as api_module
from src.api.app import create_app
from src.db.models import Match, PredictionAttempt
from src.market_contracts import REQUIRED_MARKETS


class FakeSession:
    def execute(self, statement):
        return 1

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def factory():
    return FakeSession()


def request(app, path):
    async def send_request():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    return asyncio.run(send_request())


def match_record(match_id):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return SimpleNamespace(
        match_id=match_id,
        sport="football",
        league="premier-league",
        season="2526",
        home_team="Arsenal",
        away_team="Chelsea",
        event_time=now,
        status="scheduled",
        created_at=now,
        updated_at=now,
        source_records=[],
        result_observations=[],
    )


def test_health_reports_database_ready():
    response = request(create_app(factory), "/health")

    assert response.status_code == 200
    assert response.json()["dependencies"]["database"] == "ok"


def test_match_list_applies_filters_and_returns_page(monkeypatch):
    requested = {}

    class FakeMatchRepository:
        def __init__(self, session):
            pass

        def list(self, **kwargs):
            requested.update(kwargs)
            return [match_record(uuid4())]

    monkeypatch.setattr(api_module, "MatchRepository", FakeMatchRepository)
    response = request(create_app(factory),
        "/matches?league=premier-league&season=2526&limit=25&offset=5"
    )

    assert response.status_code == 200
    assert response.json()["limit"] == 25
    assert len(response.json()["items"]) == 1
    assert requested["league"] == "premier-league"
    assert requested["season"] == "2526"
    assert requested["limit"] == 25
    assert requested["offset"] == 5


def test_match_detail_returns_404_when_absent(monkeypatch):
    class FakeMatchRepository:
        def __init__(self, session):
            pass

        def detail(self, match_id):
            return None

    monkeypatch.setattr(api_module, "MatchRepository", FakeMatchRepository)
    response = request(create_app(factory), f"/matches/{uuid4()}")

    assert response.status_code == 404


def test_naive_event_range_is_rejected():
    response = request(create_app(factory),
        "/matches?event_from=2026-01-01T00:00:00"
    )

    assert response.status_code == 422
    assert "timezone offset" in response.json()["detail"]


def test_prediction_list_and_model_list_are_read_only_contracts(monkeypatch):
    class EmptyPredictionRepository:
        def __init__(self, session):
            pass

        def list(self, **kwargs):
            return []

    class EmptyModelRepository:
        def __init__(self, session):
            pass

        def list(self, **kwargs):
            return []

    monkeypatch.setattr(api_module, "PredictionRepository", EmptyPredictionRepository)
    monkeypatch.setattr(api_module, "ModelRepository", EmptyModelRepository)
    app = create_app(factory)
    predictions = request(app, "/predictions?status=published")
    models = request(app, "/models?status=passed")

    assert predictions.status_code == 200
    assert predictions.json() == {"items": [], "limit": 100, "offset": 0}
    assert models.status_code == 200
    assert models.json() == {"items": [], "limit": 100, "offset": 0}


def test_model_detail_returns_404_when_absent(monkeypatch):
    class EmptyModelRepository:
        def __init__(self, session):
            pass

        def get(self, model_id, model_version=None):
            return []

    monkeypatch.setattr(api_module, "ModelRepository", EmptyModelRepository)
    response = request(create_app(factory), f"/models/{uuid4()}")

    assert response.status_code == 404


def test_upcoming_predictions_returns_both_markets_and_marks_unattempted_coverage(monkeypatch):
    fixture = match_record(uuid4())
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    fixture.event_time = datetime(2026, 1, 2, tzinfo=timezone.utc)

    class UpcomingSession(FakeSession):
        def scalars(self, statement):
            entity = statement.column_descriptions[0].get("entity")
            if entity is Match:
                return [fixture]
            if entity is PredictionAttempt:
                return []
            raise AssertionError(f"unexpected query entity: {entity}")

        def get(self, _model, _identity):
            return None

    response = request(create_app(UpcomingSession), "/upcoming-predictions?cutoff=2026-01-01T00:00:00Z")

    assert response.status_code == 200
    payload = response.json()[0]
    assert payload["output_mode"] == "both"
    assert len(payload["market_attempts"]) == 7
    assert payload["market_coverage_complete"] is False
    assert payload["abstained"] is None
    assert all(item["status"] == "not_attempted" for item in payload["market_attempts"])
    assert {item["market_identity_sha256"] for item in payload["market_attempts"]} == {
        contract.identity_sha256 for contract in REQUIRED_MARKETS.values()
    }


def test_upcoming_predictions_returns_persisted_unqualified_attempt_reason():
    fixture = match_record(uuid4())
    fixture.event_time = datetime(2026, 1, 2, tzinfo=timezone.utc)
    contract = next(iter(REQUIRED_MARKETS.values()))
    attempt = SimpleNamespace(
        attempt_id=uuid4(),
        match_id=fixture.match_id,
        sport_code="football",
        market_identity_sha256=contract.identity_sha256,
        prediction_mode="STRICT_PRE_MATCH",
        prediction_cutoff=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attempt_revision=1,
        status="unavailable",
        prediction_id=None,
        criteria_version="policy-v1",
        criteria={"version": "policy-v1"},
        reasons=["eligible_strict_model_missing"],
        uncertainty={},
        model_id=None,
        model_version=None,
        ranking_score=None,
    )

    class UpcomingSession(FakeSession):
        def scalars(self, statement):
            entity = statement.column_descriptions[0].get("entity")
            if entity is Match:
                return [fixture]
            if entity is PredictionAttempt:
                return [attempt]
            raise AssertionError(f"unexpected query entity: {entity}")

        def get(self, _model, _identity):
            return None

    response = request(create_app(UpcomingSession), "/upcoming-predictions?cutoff=2026-01-01T00:00:00Z")

    assert response.status_code == 200
    payload = response.json()[0]
    failed = next(item for item in payload["market_attempts"] if item["market_identity_sha256"] == contract.identity_sha256)
    assert failed["status"] == "unavailable"
    assert failed["reasons"] == ["eligible_strict_model_missing"]
    assert len(payload["qualified_markets"]) == 0