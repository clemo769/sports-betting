"""Authoritative market outcome and settlement contracts."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Any, Mapping

from src.market_identity import (
    ASIAN_HANDICAP_FULL_TIME_EXPLORATORY_LINES,
    ASIAN_HANDICAP_FULL_TIME_LINES,
    BOTH_TEAMS_TO_SCORE,
    MATCH_RESULT_FULL_TIME,
    OVER_UNDER_GOALS_FULL_TIME_2_5,
    OVER_UNDER_GOALS_HALF_TIME_1_5,
    PHASE_5_MARKETS,
    MarketDefinition,
)


class MarketContractError(ValueError):
    """Invalid outcome, result payload, or probability distribution."""


@dataclass(frozen=True)
class MarketContract:
    key: str
    definition: MarketDefinition
    target_column: str
    outcomes: tuple[str, ...]
    settlement_rule: str
    exploratory: bool = False

    @property
    def identity_sha256(self) -> str:
        return self.definition.identity_sha256

    @property
    def label_classes(self) -> tuple[str, ...]:
        """Class order encoded as integer labels in strict training data."""
        return tuple(reversed(self.outcomes)) if len(self.outcomes) == 2 else self.outcomes

    def settle(self, result: Mapping[str, Any], selection: str) -> str:
        if selection not in self.outcomes:
            raise MarketContractError(f"selection {selection!r} is not valid for market {self.key}")
        outcome = self.result_outcome(result)
        if self.key == "asian_handicap_full_time" and outcome == "push":
            return "push"
        return "won" if selection == outcome else "lost"

    def result_outcome(self, result: Mapping[str, Any]) -> str:
        """Return the canonical settled class, without applying a selection."""
        if self.key == "match_result_full_time_1x2":
            home, away = _required_int(result, "home_goals"), _required_int(result, "away_goals")
            return "home" if home > away else "draw" if home == away else "away"
        if self.key == "both_teams_to_score_full_time":
            home, away = _required_int(result, "home_goals"), _required_int(result, "away_goals")
            return "yes" if home > 0 and away > 0 else "no"
        if self.key == "asian_handicap_full_time":
            home, away = _required_int(result, "home_goals"), _required_int(result, "away_goals")
            adjusted = Decimal(home) + Decimal(str(self.definition.variant_parameters["line"])) - Decimal(away)
            if adjusted == 0:
                return "push"
            return "home_win" if adjusted > 0 else "home_loss"
        if self.key == "over_under_corners_8_5":
            total, line = _required_int(result, "home_corners") + _required_int(result, "away_corners"), Decimal("8.5")
        elif self.key == "over_under_corners_9_5":
            total, line = _required_int(result, "home_corners") + _required_int(result, "away_corners"), Decimal("9.5")
        elif self.key == "over_under_cards_unweighted_3_5":
            total = sum(_required_int(result, key) for key in ("home_yellows", "away_yellows", "home_reds", "away_reds"))
            line = Decimal("3.5")
        elif self.key == "over_under_cards_weighted_3_5":
            total = sum(_required_int(result, key) for key in ("home_yellows", "away_yellows")) + 2 * sum(
                _required_int(result, key) for key in ("home_reds", "away_reds")
            )
            line = Decimal("3.5")
        else:
            if self.key == "over_under_goals_half_time_1_5":
                home_key, away_key = "half_time_home_goals", "half_time_away_goals"
            else:
                home_key, away_key = "home_goals", "away_goals"
            total = _required_int(result, home_key) + _required_int(result, away_key)
            line = Decimal(str(self.definition.variant_parameters["line"]))
        return "over" if Decimal(total) > line else "under"

    def encode_outcome(self, outcome: str) -> int:
        if outcome not in self.outcomes:
            raise MarketContractError(f"outcome {outcome!r} is not valid for market {self.key}")
        if len(self.outcomes) == 2:
            return 1 if outcome == self.outcomes[0] else 0
        return self.outcomes.index(outcome)

    def validate_probabilities(self, probabilities: Mapping[str, Any]) -> dict[str, float]:
        if not isinstance(probabilities, Mapping) or set(probabilities) != set(self.outcomes):
            raise MarketContractError(
                f"market {self.key} probabilities must have exactly the ordered outcomes {self.outcomes}"
            )
        normalized: dict[str, float] = {}
        for outcome in self.outcomes:
            try:
                value = float(probabilities[outcome])
            except (TypeError, ValueError):
                raise MarketContractError(f"probability for {outcome} must be finite numeric") from None
            if not math.isfinite(value) or value < 0 or value > 1:
                raise MarketContractError(f"probability for {outcome} must be between 0 and 1")
            normalized[outcome] = value
        if not math.isclose(sum(normalized.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise MarketContractError("market probabilities must sum to 1")
        return normalized


def _required_int(result: Mapping[str, Any], key: str) -> int:
    value = result.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MarketContractError(f"final result requires non-negative integer {key}")
    return value


def _contract(key: str, definition: MarketDefinition, target: str, outcomes: tuple[str, ...], rule: str, exploratory: bool = False):
    return MarketContract(key, definition, target, outcomes, rule, exploratory)


REQUIRED_MARKETS: dict[str, MarketContract] = {
    "over_under_goals_full_time_2_5": _contract(
        "over_under_goals_full_time_2_5", PHASE_5_MARKETS["market_1_ou_25"], "label_ou_25", ("over", "under"), "home_goals + away_goals > 2.5"
    ),
    "match_result_full_time_1x2": _contract(
        "match_result_full_time_1x2", PHASE_5_MARKETS["market_2_1x2"], "label_1x2", ("home", "draw", "away"), "compare full-time home_goals and away_goals"
    ),
    "both_teams_to_score_full_time": _contract(
        "both_teams_to_score_full_time", PHASE_5_MARKETS["market_3_btts"], "label_btts", ("yes", "no"), "both teams score at least one"
    ),
    "over_under_corners_8_5": _contract(
        "over_under_corners_8_5", PHASE_5_MARKETS["market_4_corners_ou_85"], "label_corners_ou_85", ("over", "under"), "home_corners + away_corners > 8.5"
    ),
    "over_under_corners_9_5": _contract(
        "over_under_corners_9_5", PHASE_5_MARKETS["market_5_corners_ou_95"], "label_corners_ou_95", ("over", "under"), "home_corners + away_corners > 9.5"
    ),
    "over_under_cards_unweighted_3_5": _contract(
        "over_under_cards_unweighted_3_5", PHASE_5_MARKETS["market_6_cards_unweighted_ou_35"], "label_cards_unweighted_ou_35", ("over", "under"), "yellow + red cards > 3.5; each card counts one"
    ),
    "over_under_cards_weighted_3_5": _contract(
        "over_under_cards_weighted_3_5", PHASE_5_MARKETS["market_7_cards_weighted_ou_35"], "label_cards_weighted_ou_35", ("over", "under"), "yellow + 2 * red cards > 3.5"
    ),
}

EXPLORATORY_MARKETS: dict[str, MarketContract | tuple[MarketContract, ...]] = {
    "over_under_goals_half_time_1_5": _contract(
        "over_under_goals_half_time_1_5", OVER_UNDER_GOALS_HALF_TIME_1_5, "label_ht_ou_15", ("over", "under"), "half_time_home_goals + half_time_away_goals > 1.5", True
    ),
    "asian_handicap_full_time": tuple(
        _contract(
            "asian_handicap_full_time", definition, f"label_ah_{str(line).replace('.', '_').replace('-', 'm')}",
            ("home_loss", "home_win", "push") if float(line).is_integer() else ("home_loss", "home_win"),
            f"home_goals + handicap({line}) versus away_goals; equality pushes", True
        )
        for line, definition in sorted({**ASIAN_HANDICAP_FULL_TIME_LINES, **ASIAN_HANDICAP_FULL_TIME_EXPLORATORY_LINES}.items())
    ),
}

DATASET_MARKET_KEYS: dict[str, str] = {
    "market_1_ou_25": "over_under_goals_full_time_2_5",
    "market_2_1x2": "match_result_full_time_1x2",
    "market_3_btts": "both_teams_to_score_full_time",
    "market_4_corners_ou_85": "over_under_corners_8_5",
    "market_5_corners_ou_95": "over_under_corners_9_5",
    "market_6_cards_unweighted_ou_35": "over_under_cards_unweighted_3_5",
    "market_7_cards_weighted_ou_35": "over_under_cards_weighted_3_5",
    "market_4_ht_ou_15": "over_under_goals_half_time_1_5",
    "market_5_ah": "asian_handicap_full_time",
}


def get_dataset_market_contracts(dataset_key: str) -> tuple[MarketContract, ...]:
    """Resolve a dataset key to one or more exact canonical market variants."""
    semantic_key = DATASET_MARKET_KEYS.get(dataset_key)
    if semantic_key is None:
        raise MarketContractError(f"dataset market key {dataset_key!r} has no market contract")
    if semantic_key in REQUIRED_MARKETS:
        return (REQUIRED_MARKETS[semantic_key],)
    exploratory = EXPLORATORY_MARKETS.get(semantic_key)
    if isinstance(exploratory, MarketContract):
        return (exploratory,)
    if isinstance(exploratory, tuple):
        if dataset_key == "market_5_ah":
            generated_lines = set(ASIAN_HANDICAP_FULL_TIME_LINES)
            return tuple(
                contract for contract in exploratory
                if float(contract.definition.variant_parameters["line"]) in generated_lines
            )
        return exploratory
    raise MarketContractError(f"market contract {semantic_key!r} is not registered")


def get_market_contract(key: str, *, handicap_line: float | None = None) -> MarketContract:
    if key in DATASET_MARKET_KEYS:
        contracts = get_dataset_market_contracts(key)
        if len(contracts) == 1:
            if handicap_line is not None:
                raise MarketContractError(f"market {key} does not accept a handicap line")
            return contracts[0]
        if handicap_line is None:
            raise MarketContractError(f"market {key} requires a handicap line")
        for candidate in contracts:
            if float(candidate.definition.variant_parameters["line"]) == float(handicap_line):
                return candidate
        raise MarketContractError(f"handicap line {handicap_line} is not registered for {key}")
    contract = REQUIRED_MARKETS.get(key)
    if contract is not None:
        return contract
    exploratory = EXPLORATORY_MARKETS.get(key)
    if isinstance(exploratory, MarketContract):
        return exploratory
    if isinstance(exploratory, tuple):
        for candidate in exploratory:
            if float(candidate.definition.variant_parameters["line"]) == float(handicap_line):
                return candidate
    raise MarketContractError(f"unknown market contract {key!r} or missing valid handicap line")


def get_market_contract_by_identity(identity_sha256: str) -> MarketContract:
    contracts = [*REQUIRED_MARKETS.values()]
    for value in EXPLORATORY_MARKETS.values():
        contracts.extend(value if isinstance(value, tuple) else (value,))
    for contract in contracts:
        if contract.identity_sha256 == identity_sha256:
            return contract
    raise MarketContractError(f"no market contract for identity {identity_sha256!r}")