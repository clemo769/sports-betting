"""Canonical sport and market identity primitives.

Sport-code validation is syntactic only. A valid identifier does not assert
that ingestion, features, labels, or prediction are implemented for that sport.
Market definitions identify targets; they do not define settlement or prediction
behavior.
"""

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping, TypeGuard
import unicodedata

from src.source_evidence import canonical_json_bytes


IDENTITY_SPEC_VERSION = "v1"
_SPORT_CODE_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*\Z")
_MARKET_CODE_PATTERN = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*\Z")
_IDENTITY_SPEC_PATTERN = re.compile(r"v[1-9][0-9]*\Z")
_PERIOD_PATTERN = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*\Z")
_MAX_NUMERIC_DIGITS = 64
_MAX_NUMERIC_ADJUSTED_EXPONENT = 128


class SportIdentityError(ValueError):
    """A sport identifier is not a canonicalizable slug."""


class SportPipelineUnavailableError(ValueError):
    """A valid sport has no registered implementation in the supplied capability set."""


class MarketIdentityError(ValueError):
    """A market definition is malformed or incomplete."""


_KNOWN_MARKET_PARAMETERS = {
    "MATCH_RESULT_1X2": frozenset({"period"}),
    "OVER_UNDER_GOALS": frozenset({"line", "period"}),
    "BOTH_TEAMS_TO_SCORE": frozenset({"period"}),
    "OVER_UNDER_CORNERS": frozenset({"line", "period"}),
    "OVER_UNDER_CARDS": frozenset({"line", "period"}),
    "ASIAN_HANDICAP": frozenset({"line", "period"}),
    # Phase 5 market definitions from MARKET_RESEARCH_DATASETS.md
    "OVER_UNDER_GOALS_FULL_TIME_2_5": frozenset({"line", "period"}),
    "MATCH_RESULT_FULL_TIME": frozenset({"period"}),
    "OVER_UNDER_GOALS_HALF_TIME_1_5": frozenset({"line", "period"}),
    "ASIAN_HANDICAP_FULL_TIME": frozenset({"line", "period"}),
}


def normalize_sport_code(value: object) -> str:
    """Trim and lowercase a syntactically valid extensible sport slug."""
    if not isinstance(value, str):
        raise SportIdentityError("sport_code must be a string")
    normalized = value.strip().lower()
    if not normalized or _SPORT_CODE_PATTERN.fullmatch(normalized) is None:
        raise SportIdentityError(
            "sport_code must be a lowercase slug using letters, digits, and single hyphens"
        )
    return normalized


def is_sport_pipeline_implemented(
    sport_code: str,
    implemented_sports: Iterable[str],
) -> bool:
    """Check a caller-supplied capability list without embedding a closed sport enum."""
    normalized = normalize_sport_code(sport_code)
    implemented = {normalize_sport_code(candidate) for candidate in implemented_sports}
    return normalized in implemented


def require_sport_pipeline(
    sport_code: str,
    implemented_sports: Iterable[str],
) -> str:
    """Return the canonical sport code only when the caller provides a pipeline."""
    normalized = normalize_sport_code(sport_code)
    if not is_sport_pipeline_implemented(normalized, implemented_sports):
        raise SportPipelineUnavailableError(
            f"no implemented prediction pipeline for sport {normalized!r}"
        )
    return normalized


def _normalize_market_code(value: object) -> str:
    if not isinstance(value, str):
        raise MarketIdentityError("market_code must be a string")
    normalized = value.strip().upper()
    if not normalized or _MARKET_CODE_PATTERN.fullmatch(normalized) is None:
        raise MarketIdentityError(
            "market_code must use uppercase words separated by single underscores"
        )
    return normalized


def _normalize_identity_spec_version(value: object) -> str:
    if not isinstance(value, str):
        raise MarketIdentityError("identity_spec_version must be a string")
    normalized = value.strip().lower()
    if _IDENTITY_SPEC_PATTERN.fullmatch(normalized) is None:
        raise MarketIdentityError("identity_spec_version must use the form v1, v2, ...")
    return normalized


def _canonical_decimal(value: int | float | Decimal) -> str:
    if isinstance(value, bool):
        raise MarketIdentityError("boolean values are not numeric market parameters")
    if isinstance(value, float) and not math.isfinite(value):
        raise MarketIdentityError("market numeric parameters must be finite")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise MarketIdentityError("market numeric parameters must be finite decimals") from None
    if not number.is_finite():
        raise MarketIdentityError("market numeric parameters must be finite")
    if len(number.as_tuple().digits) > _MAX_NUMERIC_DIGITS:
        raise MarketIdentityError("market numeric parameter has excessive precision")
    normalized = number.normalize()
    if normalized and abs(normalized.adjusted()) > _MAX_NUMERIC_ADJUSTED_EXPONENT:
        raise MarketIdentityError("market numeric parameter has an unsupported exponent")
    if normalized == 0:
        return "0"
    return format(normalized, "f")


def _is_mapping(value: object) -> TypeGuard[Mapping[Any, Any]]:
    return isinstance(value, Mapping)


def _is_variant_array(value: object) -> TypeGuard[list[Any] | tuple[Any, ...]]:
    return isinstance(value, (list, tuple))


def _encode_variant(value: Any) -> Any:
    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["boolean", value]
    if isinstance(value, (int, float, Decimal)):
        return ["decimal", _canonical_decimal(value)]
    if isinstance(value, str):
        return ["string", unicodedata.normalize("NFC", value)]
    if _is_mapping(value):
        entries: list[list[Any]] = []
        normalized_keys: set[str] = set()
        for key, nested in value.items():
            if not isinstance(key, str) or not key:
                raise MarketIdentityError("variant parameter keys must be non-empty strings")
            canonical_key = unicodedata.normalize("NFC", key)
            if canonical_key in normalized_keys:
                raise MarketIdentityError("variant parameter keys collide after Unicode normalization")
            normalized_keys.add(canonical_key)
            entries.append([canonical_key, _encode_variant(nested)])
        entries.sort(key=lambda item: item[0])
        return ["object", entries]
    if _is_variant_array(value):
        return ["array", [_encode_variant(item) for item in value]]
    raise MarketIdentityError(f"unsupported market variant value type: {type(value).__name__}")


def _decode_variant(value: Any) -> Any:
    tag = value[0]
    if tag == "null":
        return None
    if tag == "boolean":
        return value[1]
    if tag == "decimal":
        return Decimal(value[1])
    if tag == "string":
        return value[1]
    if tag == "array":
        return tuple(_decode_variant(item) for item in value[1])
    if tag == "object":
        return MappingProxyType({key: _decode_variant(item) for key, item in value[1]})
    raise RuntimeError(f"unknown canonical variant tag {tag!r}")


def _validate_known_market_parameters(market_code: str, parameters: Mapping[str, Any]) -> None:
    required_keys = _KNOWN_MARKET_PARAMETERS.get(market_code)
    if required_keys is None:
        return
    actual_keys = set(parameters)
    missing = required_keys - actual_keys
    extra = actual_keys - required_keys
    if missing:
        raise MarketIdentityError(
            f"market {market_code} requires variant parameter(s): {', '.join(sorted(missing))}"
        )
    if extra:
        raise MarketIdentityError(
            f"market {market_code} does not define variant parameter(s): {', '.join(sorted(extra))}"
        )
    if "period" in required_keys:
        period = parameters["period"]
        if not isinstance(period, str):
            raise MarketIdentityError("period must be a canonical period string")
        if _PERIOD_PATTERN.fullmatch(period.strip().upper()) is None:
            raise MarketIdentityError("period must use uppercase words separated by single underscores")
    if "line" in required_keys:
        line = parameters["line"]
        if isinstance(line, bool) or not isinstance(line, (int, float, Decimal)):
            raise MarketIdentityError("line must be a finite number")
        # Allow zero and negative lines for Asian Handicap markets
        is_ah_market = market_code == "ASIAN_HANDICAP" or market_code.startswith("ASIAN_HANDICAP_")
        if not is_ah_market:
            if Decimal(_canonical_decimal(line)) <= 0:
                raise MarketIdentityError("line must be greater than zero")


@dataclass(frozen=True, init=False)
class MarketDefinition:
    """Immutable identity for one sport, market, spec version, and target variant."""

    sport_code: str
    market_code: str
    identity_spec_version: str
    _canonical_variant_json: str = field(repr=False)

    def __init__(
        self,
        *,
        sport_code: str,
        market_code: str,
        identity_spec_version: str = IDENTITY_SPEC_VERSION,
        variant_parameters: Mapping[str, Any] | None = None,
    ) -> None:
        normalized_sport = normalize_sport_code(sport_code)
        normalized_market = _normalize_market_code(market_code)
        normalized_spec = _normalize_identity_spec_version(identity_spec_version)
        parameters: Mapping[str, Any] = {} if variant_parameters is None else variant_parameters
        if not _is_mapping(parameters):
            raise MarketIdentityError("variant_parameters must be an object")
        _validate_known_market_parameters(normalized_market, parameters)
        normalized_parameters = dict(parameters)
        if "period" in _KNOWN_MARKET_PARAMETERS.get(normalized_market, ()):
            normalized_parameters["period"] = parameters["period"].strip().upper()
        canonical_parameters = _encode_variant(normalized_parameters)
        canonical_variant_json = canonical_json_bytes(canonical_parameters).decode("utf-8")
        object.__setattr__(self, "sport_code", normalized_sport)
        object.__setattr__(self, "market_code", normalized_market)
        object.__setattr__(self, "identity_spec_version", normalized_spec)
        object.__setattr__(self, "_canonical_variant_json", canonical_variant_json)

    @property
    def variant_parameters(self) -> Mapping[str, Any]:
        """Return a recursively immutable, normalized view of the variant parameters."""
        return _decode_variant(json.loads(self._canonical_variant_json))

    def canonical_identity(self) -> dict[str, Any]:
        """Return the typed canonical JSON object used for hashing."""
        return {
            "sport_code": self.sport_code,
            "market_code": self.market_code,
            "identity_spec_version": self.identity_spec_version,
            "variant_parameters": json.loads(self._canonical_variant_json),
        }

    @classmethod
    def from_canonical_identity(cls, identity: Mapping[str, Any]) -> "MarketDefinition":
        """Reconstruct a definition from this module's tagged canonical identity form."""
        expected_keys = {
            "sport_code",
            "market_code",
            "identity_spec_version",
            "variant_parameters",
        }
        if not _is_mapping(identity) or set(identity) != expected_keys:
            raise MarketIdentityError("canonical market identity has an invalid shape")
        parameters = _decode_variant(identity["variant_parameters"])
        if not _is_mapping(parameters):
            raise MarketIdentityError("canonical market variant parameters must be an object")
        definition = cls(
            sport_code=identity["sport_code"],
            market_code=identity["market_code"],
            identity_spec_version=identity["identity_spec_version"],
            variant_parameters=parameters,
        )
        if definition.canonical_identity() != dict(identity):
            raise MarketIdentityError("canonical market identity is not normalized")
        return definition

    @property
    def canonical_json(self) -> str:
        return canonical_json_bytes(self.canonical_identity()).decode("utf-8")

    @property
    def identity_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()


# Phase 5 market identities are v2 because canonical MATCH rows use
# sport_code="football". The earlier v1 market registry used "soccer", which
# cannot join to verified football fixtures and is retained only for an
# explicit legacy compatibility mapping below.
SOCCER = "football"
PHASE_5_IDENTITY_VERSION = "v2"


def _phase_market(market_code: str, variant_parameters: Mapping[str, Any]) -> MarketDefinition:
    return MarketDefinition(
        sport_code=SOCCER,
        market_code=market_code,
        identity_spec_version=PHASE_5_IDENTITY_VERSION,
        variant_parameters=variant_parameters,
    )


OVER_UNDER_GOALS_FULL_TIME_2_5 = _phase_market(
    "OVER_UNDER_GOALS_FULL_TIME_2_5", {"line": 2.5, "period": "FULL_TIME"}
)
MATCH_RESULT_FULL_TIME = _phase_market("MATCH_RESULT_FULL_TIME", {"period": "FULL_TIME"})
BOTH_TEAMS_TO_SCORE = _phase_market("BOTH_TEAMS_TO_SCORE", {"period": "FULL_TIME"})
OVER_UNDER_GOALS_HALF_TIME_1_5 = _phase_market(
    "OVER_UNDER_GOALS_HALF_TIME_1_5", {"line": 1.5, "period": "HALF_TIME"}
)

ASIAN_HANDICAP_FULL_TIME_LINES = {
    line: _phase_market("ASIAN_HANDICAP_FULL_TIME", {"line": line, "period": "FULL_TIME"})
    for line in (0.0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5)
}
ASIAN_HANDICAP_FULL_TIME_EXPLORATORY_LINES = {
    line: _phase_market("ASIAN_HANDICAP_FULL_TIME", {"line": line, "period": "FULL_TIME"})
    for line in (2.0, -2.0)
}

PHASE_5_MARKETS = {
    "market_1_ou_25": OVER_UNDER_GOALS_FULL_TIME_2_5,
    "market_2_1x2": MATCH_RESULT_FULL_TIME,
    "market_3_btts": BOTH_TEAMS_TO_SCORE,
    "market_4_corners_ou_85": _phase_market("OVER_UNDER_CORNERS", {"line": 8.5, "period": "FULL_TIME"}),
    "market_5_corners_ou_95": _phase_market("OVER_UNDER_CORNERS", {"line": 9.5, "period": "FULL_TIME"}),
    "market_6_cards_unweighted_ou_35": _phase_market("OVER_UNDER_CARDS_UNWEIGHTED", {"line": 3.5, "period": "FULL_TIME"}),
    "market_7_cards_weighted_ou_35": _phase_market("OVER_UNDER_CARDS_WEIGHTED", {"line": 3.5, "period": "FULL_TIME", "weighting": "yellow:1,red:2"}),
}

PHASE_5_EXPLORATORY_MARKETS: dict[str, MarketDefinition | dict[float, MarketDefinition]] = {
    "market_4_ht_ou_15": OVER_UNDER_GOALS_HALF_TIME_1_5,
    "market_5_ah": {**ASIAN_HANDICAP_FULL_TIME_LINES, **ASIAN_HANDICAP_FULL_TIME_EXPLORATORY_LINES},
}

_EXPLORATORY_MARKET_ALIASES = {
    "market_6_ht_ou_15": "market_4_ht_ou_15",
    "market_7_ah": "market_5_ah",
}


def _phase5_definitions() -> list[MarketDefinition]:
    definitions = list(PHASE_5_MARKETS.values())
    definitions.append(OVER_UNDER_GOALS_HALF_TIME_1_5)
    definitions.extend(PHASE_5_EXPLORATORY_MARKETS["market_5_ah"].values())
    return definitions


LEGACY_PHASE_5_IDENTITY_ALIASES = {
    MarketDefinition(
        sport_code="soccer",
        market_code=definition.market_code,
        identity_spec_version="v1",
        variant_parameters=definition.variant_parameters,
    ).identity_sha256: definition
    for definition in _phase5_definitions()
}


def resolve_legacy_phase5_market_identity(identity: Mapping[str, Any]) -> MarketDefinition:
    """Explicitly map a known v1 soccer identity; never apply this implicitly."""
    legacy = MarketDefinition.from_canonical_identity(identity)
    current = LEGACY_PHASE_5_IDENTITY_ALIASES.get(legacy.identity_sha256)
    if current is None:
        raise MarketIdentityError("market identity is not a recognized legacy Phase-5 identity")
    return current


def get_market_definition(market_key: str, line: object = None) -> MarketDefinition:
    """Resolve a required or exploratory dataset key and, for handicap, its line."""
    market_key = _EXPLORATORY_MARKET_ALIASES.get(market_key, market_key)
    if market_key in PHASE_5_MARKETS:
        market = PHASE_5_MARKETS[market_key]
    elif market_key in PHASE_5_EXPLORATORY_MARKETS:
        market = PHASE_5_EXPLORATORY_MARKETS[market_key]
    else:
        raise MarketIdentityError(f"Unknown Phase 5 market key: {market_key}")
    if isinstance(market, dict):
        if line is None:
            raise MarketIdentityError(f"Market {market_key} requires a line parameter")
        if isinstance(line, bool) or not isinstance(line, (int, float, Decimal)):
            raise MarketIdentityError(f"Line for {market_key} must be a number")
        line_key = float(line)
        if line_key not in market:
            raise MarketIdentityError(f"Line {line_key} not available for {market_key}")
        return market[line_key]
    if line is not None:
        raise MarketIdentityError(f"Market {market_key} does not accept a line parameter")
    return market
