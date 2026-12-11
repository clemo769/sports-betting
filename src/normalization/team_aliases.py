# Extend this mapping as new mismatches are discovered across data sources.
"""Canonical team name mapping across data sources.

Keys are canonical names (used internally and in matches_canonical.csv).
Each value is a list of known aliases used by different sources
(SofaScore, football-data.co.uk, OddsPortal, etc.).
"""
import hashlib
import json
from typing import Dict, List, Optional


TEAM_ALIAS_MAP_VERSION = "team-aliases-v2"

TEAM_ALIASES: Dict[str, List[str]] = {
    "Manchester United": ["Man United", "Man Utd", "Manchester Utd", "MUFC"],
    "Manchester City": ["Man City", "Man C", "MCFC"],
    "Tottenham Hotspur": ["Tottenham", "Spurs", "Tottenham H"],
    "Newcastle United": ["Newcastle", "Newcastle Utd", "NUFC"],
    "Wolverhampton Wanderers": ["Wolves", "Wolverhampton"],
    "Leeds United": ["Leeds"],
    "Everton": ["Everton FC"],
    "Arsenal": ["Arsenal FC"],
    "Aston Villa": ["Aston Villa FC"],
    "Brentford": ["Brentford FC"],
    "Burnley": ["Burnley FC"],
    "Chelsea": ["Chelsea FC"],
    "Crystal Palace": ["Crystal Palace FC"],
    "Fulham": ["Fulham FC"],
    "Liverpool": ["Liverpool FC"],
    "Southampton": ["Southampton FC"],
    "Brighton & Hove Albion": ["Brighton", "Brighton and Hove Albion", "Brighton H Albion"],
    "Norwich City": ["Norwich"],
    "Bournemouth": ["AFC Bournemouth"],
    "Luton": ["Luton Town"],
    "Hull City": ["Hull", "Hull City AFC"],
    "Swansea City": ["Swansea"],
    "West Ham United": ["West Ham", "West Ham Utd"],
    "Nottingham Forest": ["Nott'm Forest", "Nottm Forest", "Forest"],
    "Leicester City": ["Leicester"],
    "Sheffield United": ["Sheffield Utd", "Sheff Utd"],
    "Ipswich Town": ["Ipswich", "Ipswich Town FC"],
    "Coventry City": ["Coventry", "Coventry City FC"],
    "Sunderland": ["Sunderland AFC"],
    "Real Madrid": ["Real Madrid CF"],
    "Barcelona": ["FC Barcelona", "Barca"],
    "Atletico Madrid": ["Atlético Madrid", "Ath Madrid"],
    "Athletic Bilbao": ["Athletic Club", "Ath Bilbao"],
    "Bayern Munich": ["FC Bayern", "Bayern München", "Bayern Munchen"],
    "Borussia Dortmund": ["Dortmund", "BVB"],
    "Bayer Leverkusen": ["Leverkusen"],
    "RB Leipzig": ["Leipzig"],
    "Paris Saint-Germain": ["PSG", "Paris SG"],
    "Inter Milan": ["Inter", "Internazionale"],
    "AC Milan": ["Milan"],
    "AS Roma": ["Roma"],
    "Juventus": ["Juve"],
}

_ALIAS_TO_CANONICAL: Dict[str, str] = {
    alias.lower(): canonical
    for canonical, aliases in TEAM_ALIASES.items()
    for alias in aliases + [canonical]
}

# Provider-specific aliases are only applied when the caller supplies the
# provider (and optionally competition). They never override global aliases for
# other providers, and they are recorded in team identity evidence.
PROVIDER_TEAM_ALIASES: Dict[str, Dict[str, str]] = {
    "football-data.org": {
        "Hull City AFC": "Hull City",
        "Hull City A.F.C.": "Hull City",
    },
}

COMPETITION_TEAM_ALIASES: Dict[str, Dict[str, str]] = {}

_PROVIDER_ALIAS_TO_CANONICAL: Dict[str, Dict[str, str]] = {
    provider.casefold(): {
        alias.casefold(): canonical for alias, canonical in aliases.items()
    }
    for provider, aliases in PROVIDER_TEAM_ALIASES.items()
}
_COMPETITION_ALIAS_TO_CANONICAL: Dict[str, Dict[str, str]] = {
    competition.casefold(): {
        alias.casefold(): canonical for alias, canonical in aliases.items()
    }
    for competition, aliases in COMPETITION_TEAM_ALIASES.items()
}

TEAM_ALIAS_MAP_SHA256 = hashlib.sha256(
    json.dumps(
        {
            "global": TEAM_ALIASES,
            "provider_specific": PROVIDER_TEAM_ALIASES,
            "competition_specific": COMPETITION_TEAM_ALIASES,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
).hexdigest()


def _lookup_alias(
    name: str,
    *,
    provider: Optional[str],
    competition: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    key = name.strip().casefold()
    if competition:
        mapped = _COMPETITION_ALIAS_TO_CANONICAL.get(competition.casefold(), {}).get(key)
        if mapped is not None:
            return mapped, "competition_alias_map"
    if provider:
        mapped = _PROVIDER_ALIAS_TO_CANONICAL.get(provider.casefold(), {}).get(key)
        if mapped is not None:
            return mapped, "provider_alias_map"
    mapped = _ALIAS_TO_CANONICAL.get(key)
    if mapped is not None:
        return mapped, "global_alias_map"
    return None, None


def team_identity_evidence(
    name: Optional[str],
    *,
    strip_fc_suffix: bool = False,
    provider: Optional[str] = None,
    competition: Optional[str] = None,
    provider_team_id: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """Record the exact source label and alias rule used for its display key."""
    if not name:
        return {
            "source_name": name,
            "resolved_name": None,
            "resolution_status": "missing_source_name",
            "resolution_rule": None,
            "resolution_origin": None,
            "provider": provider,
            "competition": competition,
            "provider_team_id": provider_team_id,
            "mapping_version": TEAM_ALIAS_MAP_VERSION,
            "mapping_sha256": TEAM_ALIAS_MAP_SHA256,
        }

    source_name = str(name)
    normalized_name = source_name.strip()
    mapped_name, mapped_origin = _lookup_alias(
        normalized_name, provider=provider, competition=competition
    )
    resolved_name = mapped_name if mapped_name is not None else normalized_name
    resolution_rule = "alias_map" if mapped_name is not None else "unchanged_unmapped_name"
    resolution_origin = mapped_origin or "unchanged_unmapped_name"
    mapped_after_suffix = False
    if strip_fc_suffix and resolved_name.lower().endswith(" fc"):
        suffix_free = resolved_name[:-3].strip()
        suffix_mapping, suffix_origin = _lookup_alias(
            suffix_free, provider=provider, competition=competition
        )
        mapped_after_suffix = suffix_mapping is not None
        resolved_name = suffix_mapping or suffix_free
        resolution_rule = f"{resolution_rule}+strip_fc_suffix"
        resolution_origin = (
            f"{suffix_origin}+strip_fc_suffix"
            if suffix_mapping is not None
            else f"{resolution_origin}+strip_fc_suffix"
        )
    return {
        "source_name": source_name,
        "resolved_name": resolved_name,
        "resolution_status": (
            "mapped_with_versioned_aliases"
            if mapped_name is not None or mapped_after_suffix
            else "source_name_only"
        ),
        "resolution_rule": resolution_rule,
        "resolution_origin": resolution_origin,
        "provider": provider,
        "competition": competition,
        "provider_team_id": provider_team_id,
        "mapping_version": TEAM_ALIAS_MAP_VERSION,
        "mapping_sha256": TEAM_ALIAS_MAP_SHA256,
    }

def to_canonical(
    name: Optional[str],
    *,
    provider: Optional[str] = None,
    competition: Optional[str] = None,
) -> Optional[str]:
    """Return the canonical team name for any known alias.

    If the name isn't in the alias table, return it unchanged (rather than
    None) so unmapped teams don't silently disappear from the pipeline —
    just won't join correctly across sources until added here.
    """
    if not name:
        return name
    normalized = name.strip()
    mapped, _ = _lookup_alias(normalized, provider=provider, competition=competition)
    return mapped if mapped is not None else normalized
