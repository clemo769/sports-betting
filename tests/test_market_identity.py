from dataclasses import FrozenInstanceError
from decimal import Decimal
import re

import pytest

from src.market_identity import (
    IDENTITY_SPEC_VERSION,
    MarketDefinition,
    MarketIdentityError,
    SportIdentityError,
    SportPipelineUnavailableError,
    is_sport_pipeline_implemented,
    normalize_sport_code,
    require_sport_pipeline,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("football", "football"),
        (" Basketball ", "basketball"),
        ("tennis", "tennis"),
        ("baseball", "baseball"),
        ("lacrosse-7s", "lacrosse-7s"),
    ],
)
def test_sport_code_normalization_accepts_current_and_future_slugs(value, expected):
    assert normalize_sport_code(value) == expected


@pytest.mark.parametrize("value", ["", "  ", "football/soccer", "ice__hockey", "-tennis", "tennis-", "3x3-basketball"])
def test_sport_code_normalization_rejects_malformed_identifiers(value):
    with pytest.raises(SportIdentityError):
        normalize_sport_code(value)


def test_syntax_validity_is_separate_from_pipeline_capability():
    assert normalize_sport_code("lacrosse") == "lacrosse"
    assert not is_sport_pipeline_implemented("lacrosse", {"football"})
    assert is_sport_pipeline_implemented("FOOTBALL", {"football"})
    with pytest.raises(SportPipelineUnavailableError):
        require_sport_pipeline("lacrosse", {"football"})
    assert require_sport_pipeline("football", {"football"}) == "football"


def test_market_definition_is_immutable_and_returns_immutable_parameters():
    definition = MarketDefinition(
        sport_code="football",
        market_code="over_under_goals",
        variant_parameters={"line": 2.5, "period": "full_time"},
    )

    with pytest.raises(FrozenInstanceError):
        definition.market_code = "BOTH_TEAMS_TO_SCORE"
    with pytest.raises(TypeError):
        definition.variant_parameters["line"] = Decimal("3.5")
    assert definition.variant_parameters["line"] == Decimal("2.5")


def test_canonical_identity_ignores_mapping_order_and_numeric_representation():
    first = MarketDefinition(
        sport_code="football",
        market_code="FUTURE_STATISTIC",
        variant_parameters={
            "line": 2,
            "period": "full_time",
            "rules": {"home": True, "away": False},
        },
    )
    reordered = MarketDefinition(
        sport_code="football",
        market_code="FUTURE_STATISTIC",
        variant_parameters={
            "rules": {"away": False, "home": True},
            "period": "full_time",
            "line": Decimal("2.00"),
        },
    )

    assert first.canonical_json == reordered.canonical_json
    assert first.identity_sha256 == reordered.identity_sha256
    assert re.fullmatch(r"[0-9a-f]{64}", first.identity_sha256)


def test_market_identity_changes_for_each_target_defining_dimension():
    base = MarketDefinition(
        sport_code="football",
        market_code="OVER_UNDER_GOALS",
        variant_parameters={"line": 2.5, "period": "FULL_TIME"},
    )
    variants = [
        MarketDefinition(
            sport_code="football",
            market_code="OVER_UNDER_GOALS",
            variant_parameters={"line": 3.5, "period": "FULL_TIME"},
        ),
        MarketDefinition(
            sport_code="football",
            market_code="OVER_UNDER_GOALS",
            variant_parameters={"line": 2.5, "period": "FIRST_HALF"},
        ),
        MarketDefinition(
            sport_code="basketball",
            market_code="OVER_UNDER_GOALS",
            variant_parameters={"line": 2.5, "period": "FULL_TIME"},
        ),
        MarketDefinition(
            sport_code="football",
            market_code="OVER_UNDER_CORNERS",
            variant_parameters={"line": 2.5, "period": "FULL_TIME"},
        ),
        MarketDefinition(
            sport_code="football",
            market_code="OVER_UNDER_GOALS",
            identity_spec_version="v2",
            variant_parameters={"line": 2.5, "period": "FULL_TIME"},
        ),
    ]

    assert all(variant.identity_sha256 != base.identity_sha256 for variant in variants)
    assert MarketDefinition(
        sport_code="football",
        market_code="MATCH_RESULT_1X2",
        variant_parameters={"period": "FULL_TIME"},
    ).identity_sha256 != MarketDefinition(
        sport_code="football",
        market_code="BOTH_TEAMS_TO_SCORE",
        variant_parameters={"period": "FULL_TIME"},
    ).identity_sha256


@pytest.mark.parametrize(
    ("market_code", "parameters"),
    [
        ("OVER_UNDER_GOALS", {"period": "FULL_TIME"}),
        ("OVER_UNDER_GOALS", {"line": True, "period": "FULL_TIME"}),
        ("OVER_UNDER_GOALS", {"line": 0, "period": "FULL_TIME"}),
        ("OVER_UNDER_GOALS", {"line": 2.5, "period": "FULL_TIME", "team": "home"}),
        ("MATCH_RESULT_1X2", {}),
        ("MATCH_RESULT_1X2", {"period": 7}),
    ],
)
def test_known_market_definitions_reject_missing_or_invalid_variant_parameters(market_code, parameters):
    with pytest.raises(MarketIdentityError):
        MarketDefinition(
            sport_code="football",
            market_code=market_code,
            variant_parameters=parameters,
        )


def test_unknown_valid_market_code_can_be_represented_without_claiming_pipeline_support():
    definition = MarketDefinition(
        sport_code="future-sport",
        market_code="FUTURE_STATISTIC",
        identity_spec_version=IDENTITY_SPEC_VERSION,
        variant_parameters={"segment": "period-3", "line": Decimal("1.250")},
    )

    assert definition.sport_code == "future-sport"
    assert definition.market_code == "FUTURE_STATISTIC"
    assert definition.variant_parameters["line"] == Decimal("1.25")
    assert not is_sport_pipeline_implemented("future-sport", {"football"})


def test_canonical_identity_round_trips_without_reconstructing_variant_semantics():
    original = MarketDefinition(
        sport_code="football",
        market_code="OVER_UNDER_GOALS",
        identity_spec_version="v2",
        variant_parameters={"line": Decimal("2.50"), "period": "full_time"},
    )

    reconstructed = MarketDefinition.from_canonical_identity(original.canonical_identity())

    assert reconstructed.canonical_json == original.canonical_json
    assert reconstructed.identity_sha256 == original.identity_sha256


def test_market_codes_and_identity_versions_are_validated():
    with pytest.raises(MarketIdentityError, match="market_code"):
        MarketDefinition(sport_code="football", market_code="OVER-UNDER")
    with pytest.raises(MarketIdentityError, match="identity_spec_version"):
        MarketDefinition(
            sport_code="football",
            market_code="MATCH_RESULT_1X2",
            identity_spec_version="version-one",
            variant_parameters={"period": "FULL_TIME"},
        )
