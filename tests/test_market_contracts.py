import pytest

from src.market_contracts import (
    DATASET_MARKET_KEYS,
    EXPLORATORY_MARKETS,
    REQUIRED_MARKETS,
    MarketContractError,
    get_dataset_market_contracts,
    get_market_contract,
)
from src.features.build_market_datasets import MARKET_CONFIGS, market_target_identities
from src.market_identity import MarketDefinition, MarketIdentityError, resolve_legacy_phase5_market_identity


def test_required_and_exploratory_market_contract_identities_are_unique_and_stable():
    contracts = list(REQUIRED_MARKETS.values())
    contracts.extend(EXPLORATORY_MARKETS["over_under_goals_half_time_1_5"] for _ in range(1))
    contracts.extend(EXPLORATORY_MARKETS["asian_handicap_full_time"])
    assert len(REQUIRED_MARKETS) == 7
    assert len({contract.identity_sha256 for contract in contracts}) == len(contracts)
    assert all(contract.definition.sport_code == "football" for contract in contracts)
    assert all(contract.definition.identity_spec_version == "v2" for contract in contracts)
    assert all(contract.exploratory for contract in contracts if contract not in REQUIRED_MARKETS.values())


def test_dataset_market_keys_resolve_to_the_authoritative_identity_contracts():
    required_keys = {
        "market_1_ou_25", "market_2_1x2", "market_3_btts",
        "market_4_corners_ou_85", "market_5_corners_ou_95",
        "market_6_cards_unweighted_ou_35", "market_7_cards_weighted_ou_35",
    }
    assert required_keys.issubset(DATASET_MARKET_KEYS)
    for dataset_key, config in MARKET_CONFIGS.items():
        contracts = get_dataset_market_contracts(dataset_key)
        identities = market_target_identities(dataset_key)
        assert identities
        assert all(contract.definition.market_code == config["name"] for contract in contracts)
        if dataset_key != "market_5_ah":
            assert identities[config["target_col"]]["identity_sha256"] == contracts[0].identity_sha256


@pytest.mark.parametrize("market_key, result, selection, expected", [
    ("over_under_goals_full_time_2_5", {"home_goals": 2, "away_goals": 1}, "over", "won"),
    ("match_result_full_time_1x2", {"home_goals": 1, "away_goals": 1}, "draw", "won"),
    ("both_teams_to_score_full_time", {"home_goals": 0, "away_goals": 1}, "no", "won"),
    ("over_under_corners_8_5", {"home_corners": 5, "away_corners": 4}, "over", "won"),
    ("over_under_corners_9_5", {"home_corners": 5, "away_corners": 4}, "under", "won"),
    ("over_under_cards_unweighted_3_5", {"home_yellows": 2, "away_yellows": 2, "home_reds": 0, "away_reds": 0}, "over", "won"),
    ("over_under_cards_weighted_3_5", {"home_yellows": 2, "away_yellows": 1, "home_reds": 1, "away_reds": 0}, "over", "won"),
    ("over_under_goals_half_time_1_5", {"half_time_home_goals": 1, "half_time_away_goals": 1}, "over", "won"),
])
def test_market_settlement_contracts(market_key, result, selection, expected):
    contract = get_market_contract(market_key)
    assert contract.settle(result, selection) == expected


def test_asian_handicap_push_is_explicit():
    level = get_market_contract("asian_handicap_full_time", handicap_line=0.0)
    half_goal = get_market_contract("asian_handicap_full_time", handicap_line=0.5)
    result = {"home_goals": 1, "away_goals": 1}
    assert level.settle(result, "home_win") == "push"
    assert half_goal.settle(result, "home_win") == "won"
    assert "push" in level.outcomes
    assert "push" not in half_goal.outcomes


def test_probability_validation_requires_exact_class_order_and_normalization():
    contract = get_market_contract("match_result_full_time_1x2")
    assert contract.validate_probabilities({"home": 0.5, "draw": 0.25, "away": 0.25}) == {
        "home": 0.5, "draw": 0.25, "away": 0.25
    }
    with pytest.raises(MarketContractError, match="exactly the ordered outcomes"):
        contract.validate_probabilities({"home": 0.5, "away": 0.5})
    with pytest.raises(MarketContractError, match="sum to 1"):
        contract.validate_probabilities({"home": 0.5, "draw": 0.2, "away": 0.2})


def test_market_contract_does_not_settle_missing_or_invalid_final_result_fields():
    contract = get_market_contract("over_under_corners_8_5")
    with pytest.raises(MarketContractError, match="home_corners"):
        contract.settle({"home_corners": None, "away_corners": 4}, "over")


def test_legacy_soccer_v1_artifact_mapping_is_explicit_and_versioned():
    legacy = MarketDefinition(
        sport_code="soccer",
        market_code="OVER_UNDER_GOALS_FULL_TIME_2_5",
        identity_spec_version="v1",
        variant_parameters={"line": 2.5, "period": "FULL_TIME"},
    )
    resolved = resolve_legacy_phase5_market_identity(legacy.canonical_identity())
    assert resolved.sport_code == "football"
    assert resolved.identity_spec_version == "v2"
    assert resolved.identity_sha256 == REQUIRED_MARKETS["over_under_goals_full_time_2_5"].identity_sha256

    arbitrary = MarketDefinition(
        sport_code="soccer", market_code="UNRECOGNIZED", identity_spec_version="v1", variant_parameters={}
    )
    with pytest.raises(MarketIdentityError, match="not a recognized legacy"):
        resolve_legacy_phase5_market_identity(arbitrary.canonical_identity())