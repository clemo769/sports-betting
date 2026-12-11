from src.normalization.team_aliases import team_identity_evidence, to_canonical


def test_known_aliases():
    assert to_canonical("Man United") == "Manchester United"
    assert to_canonical("Man City") == "Manchester City"


def test_premier_league_fc_variants_resolve_to_canonical_names():
    expected = {
        "Arsenal FC": "Arsenal",
        "Aston Villa FC": "Aston Villa",
        "Brentford FC": "Brentford",
        "Burnley FC": "Burnley",
        "Chelsea FC": "Chelsea",
        "Crystal Palace FC": "Crystal Palace",
        "Fulham FC": "Fulham",
        "Liverpool FC": "Liverpool",
        "Southampton FC": "Southampton",
    }
    for source_name, canonical in expected.items():
        assert to_canonical(source_name) == canonical
        evidence = team_identity_evidence(source_name, strip_fc_suffix=True)
        assert evidence["resolved_name"] == canonical
        assert evidence["resolution_status"] == "mapped_with_versioned_aliases"


def test_canonical_self():
    assert to_canonical("Manchester United") == "Manchester United"


def test_unknown_name_unchanged():
    assert to_canonical("Some Unknown FC") == "Some Unknown FC"


def test_empty_or_none():
    assert to_canonical("") == ""
    assert to_canonical(None) is None


def test_team_identity_evidence_versions_suffix_based_alias_resolution():
    evidence = team_identity_evidence("Manchester Utd FC", strip_fc_suffix=True)

    assert evidence["resolved_name"] == "Manchester United"
    assert evidence["resolution_status"] == "mapped_with_versioned_aliases"
    assert evidence["resolution_rule"] == "unchanged_unmapped_name+strip_fc_suffix"
    assert evidence["mapping_version"] == "team-aliases-v2"
    mapping_sha256 = evidence["mapping_sha256"]
    assert mapping_sha256 is not None
    assert len(mapping_sha256) == 64
