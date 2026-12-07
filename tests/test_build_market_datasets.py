import json

import pandas as pd
import pytest

from src.features.build_market_datasets import (
    MARKET_CONFIGS,
    add_market_targets,
    generate_splits_json,
    generate_target_distribution,
    get_chronological_splits,
    get_feature_columns,
    market_target_identities,
    process_market,
)
from src.market_identity import (
    ASIAN_HANDICAP_FULL_TIME_LINES,
    ASIAN_HANDICAP_FULL_TIME_EXPLORATORY_LINES,
    MarketIdentityError,
    PHASE_5_EXPLORATORY_MARKETS,
    PHASE_5_MARKETS,
    get_market_definition,
)


def _match(**overrides):
    row = {
        "match_id": "match-1",
        "match_date_utc": "2024-01-01T12:00:00Z",
        "home_goals": 0,
        "away_goals": 0,
        "HTHG": 0,
        "HTAG": 0,
        "HC": 0,
        "AC": 0,
        "HY": 0,
        "AY": 0,
        "HR": 0,
        "AR": 0,
        "home_elo": 1500.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


@pytest.mark.parametrize(
    ("market_key", "rows", "target_col", "expected"),
    [
        ("market_1_ou_25", [{"home_goals": 2, "away_goals": 0}, {"home_goals": 2, "away_goals": 1}], "label_ou_25", [0, 1]),
        ("market_2_1x2", [{"home_goals": 2, "away_goals": 1}, {"home_goals": 1, "away_goals": 1}, {"home_goals": 0, "away_goals": 1}], "label_1x2", [0, 1, 2]),
        ("market_3_btts", [{"home_goals": 0, "away_goals": 2}, {"home_goals": 1, "away_goals": 1}], "label_btts", [0, 1]),
        ("market_4_ht_ou_15", [{"HTHG": 1, "HTAG": 0}, {"HTHG": 1, "HTAG": 1}], "label_ht_ou_15", [0, 1]),
        ("market_4_corners_ou_85", [{"HC": 8, "AC": 0}, {"HC": 8, "AC": 1}], "label_corners_ou_85", [0, 1]),
        ("market_5_corners_ou_95", [{"HC": 9, "AC": 0}, {"HC": 9, "AC": 1}], "label_corners_ou_95", [0, 1]),
        ("market_6_cards_unweighted_ou_35", [{"HY": 2, "AY": 1}, {"HY": 2, "AY": 2}], "label_cards_unweighted_ou_35", [0, 1]),
        ("market_7_cards_weighted_ou_35", [{"HY": 2, "AY": 1}, {"HY": 2, "HR": 1}], "label_cards_weighted_ou_35", [0, 1]),
    ],
)
def test_required_market_targets_cover_threshold_edges(market_key, rows, target_col, expected):
    frame = pd.concat([_match(**row) for row in rows], ignore_index=True)

    targets = add_market_targets(frame, market_key)[target_col]

    assert targets.tolist() == expected


@pytest.mark.parametrize(
    ("market_key", "source_column"),
    [
        (market_key, source_column)
        for market_key, config in MARKET_CONFIGS.items()
        for source_column in config["required_source_cols"]
    ],
)
def test_missing_required_source_statistics_remain_missing_targets(market_key, source_column):
    frame = _match(**{source_column: None})

    result = add_market_targets(frame, market_key)

    target_column = MARKET_CONFIGS[market_key]["target_col"]
    assert pd.isna(result.loc[0, target_column])
    assert result[target_column].dtype == "Int8"


def test_corners_lines_have_distinct_boundary_outcomes():
    frame = pd.concat(
        [_match(HC=8, AC=0), _match(HC=9, AC=0), _match(HC=10, AC=0)],
        ignore_index=True,
    )

    over_85 = add_market_targets(frame, "market_4_corners_ou_85")
    over_95 = add_market_targets(frame, "market_5_corners_ou_95")

    assert over_85["label_corners_ou_85"].tolist() == [0, 1, 1]
    assert over_95["label_corners_ou_95"].tolist() == [0, 0, 1]


def test_weighted_and_unweighted_cards_are_distinct():
    frame = _match(HY=2, AY=0, HR=1, AR=0)

    unweighted = add_market_targets(frame, "market_6_cards_unweighted_ou_35")
    weighted = add_market_targets(frame, "market_7_cards_weighted_ou_35")

    assert unweighted["label_cards_unweighted_ou_35"].tolist() == [0]
    assert weighted["label_cards_weighted_ou_35"].tolist() == [1]


def test_asian_handicap_lines_preserve_win_loss_and_push_outcomes():
    frame = pd.concat([
        _match(home_goals=1, away_goals=1),
        _match(home_goals=2, away_goals=1),
        _match(home_goals=0, away_goals=1),
    ], ignore_index=True)

    result = add_market_targets(frame, "market_5_ah")

    labels = {
        f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m"): expected
        for line, expected in [
            (0.0, [2, 1, 0]),
            (-0.5, [0, 1, 0]),
            (0.5, [1, 1, 0]),
            (-1.0, [0, 2, 0]),
            (1.0, [1, 1, 2]),
            (-1.5, [0, 0, 0]),
            (1.5, [1, 1, 1]),
        ]
    }
    assert {
        column: result[column].astype(int).tolist()
        for column in labels
    } == labels


def test_asian_handicap_distribution_reports_pushes_separately(tmp_path):
    frame = pd.concat([
        _match(home_goals=1, away_goals=1),
        _match(home_goals=2, away_goals=1),
        _match(home_goals=0, away_goals=1),
    ], ignore_index=True)
    targeted = add_market_targets(frame, "market_5_ah")

    distribution = generate_target_distribution(
        targeted,
        "market_5_ah",
        [0, 1, 2],
        [],
        [],
        tmp_path / "distribution.csv",
    )
    line_zero = distribution[
        (distribution["target"] == "label_ah_0_0")
        & (distribution["split"] == "full")
    ].set_index("class_name")

    assert line_zero["class_count"].to_dict() == {"Loss": 1, "Push": 1, "Win": 1}


def test_feature_selection_excludes_targets_match_results_and_numeric_metadata():
    frame = _match()
    frame["label_another_market"] = 1
    frame["target_result"] = 1
    frame["match_id_numeric"] = 123
    frame["event_timestamp"] = 123
    frame["source_revision"] = 2
    frame["result_code"] = 1
    frame["post_match_rating"] = 99
    frame["HC"] = 8
    frame["home_form_last3"] = 0.5

    assert get_feature_columns(frame, "market_1_ou_25") == [
        "home_elo",
        "home_form_last3",
    ]


def test_chronological_split_reports_rows_separately_from_event_groups(tmp_path):
    frame = pd.concat(
        [
            _match(
                match_id=f"match-{index}",
                match_date_utc=f"2024-01-{index // 2 + 1:02d}T12:00:00Z",
                home_goals=index % 3,
                HC=8 if index == 0 else 0,
            )
            for index in range(20)
        ],
        ignore_index=True,
    )
    frame.loc[0, "HC"] = None
    event_groups, train, val, test = get_chronological_splits(frame)
    frame = add_market_targets(frame, "market_4_corners_ou_85")
    split_path = tmp_path / "splits.json"
    split_data = generate_splits_json(
        frame,
        "market_4_corners_ou_85",
        train,
        val,
        test,
        event_groups,
        split_path,
    )
    distribution_path = tmp_path / "target_distribution.csv"
    distribution = generate_target_distribution(
        frame,
        "market_4_corners_ou_85",
        train,
        val,
        test,
        distribution_path,
    )

    stored = json.loads(split_path.read_text(encoding="utf-8"))
    assert stored["market_identity_by_target"]["label_corners_ou_85"]["identity_sha256"] == (
        get_market_definition("market_4_corners_ou_85").identity_sha256
    )
    assert stored["dataset_summary"]["n_input_observations"] == 20
    assert stored["dataset_summary"]["n_eligible_observations"] == 19
    assert stored["dataset_summary"]["n_missing_targets"] == 1
    assert stored["train"]["n_event_groups"] == 7
    assert stored["train"]["n_input_observations"] == 14
    assert stored["train"]["n_samples"] == 13
    assert stored["train"]["n_missing_targets"] == 1
    assert stored["dataset_summary"]["exclusion_reason_counts"] == {
        "missing_source_statistics:HC": 1
    }
    train_report = distribution.loc[distribution["split"] == "train"].iloc[0]
    assert train_report["n_rows"] == 14
    assert train_report["n_eligible"] == 13
    assert train_report["n_missing_targets"] == 1
    assert len(distribution.loc[distribution["split"] == "full"]) == 1


def test_registered_market_identities_encode_lines_periods_and_card_weighting():
    assert len(PHASE_5_MARKETS) == 7
    goals = PHASE_5_MARKETS["market_1_ou_25"]
    result = PHASE_5_MARKETS["market_2_1x2"]
    btts = PHASE_5_MARKETS["market_3_btts"]
    corners_85 = PHASE_5_MARKETS["market_4_corners_ou_85"]
    corners_95 = PHASE_5_MARKETS["market_5_corners_ou_95"]
    cards_unweighted = PHASE_5_MARKETS["market_6_cards_unweighted_ou_35"]
    cards_weighted = PHASE_5_MARKETS["market_7_cards_weighted_ou_35"]

    assert goals.market_code == "OVER_UNDER_GOALS_FULL_TIME_2_5"
    assert goals.variant_parameters == {"line": 2.5, "period": "FULL_TIME"}
    assert result.market_code == "MATCH_RESULT_FULL_TIME"
    assert result.variant_parameters == {"period": "FULL_TIME"}
    assert btts.market_code == "BOTH_TEAMS_TO_SCORE"
    assert btts.variant_parameters == {"period": "FULL_TIME"}
    assert corners_85.market_code == corners_95.market_code == "OVER_UNDER_CORNERS"
    assert corners_85.variant_parameters["line"] == 8.5
    assert corners_95.variant_parameters["line"] == 9.5
    assert corners_85.variant_parameters["period"] == "FULL_TIME"
    assert corners_85.identity_sha256 != corners_95.identity_sha256
    assert cards_unweighted.market_code == "OVER_UNDER_CARDS_UNWEIGHTED"
    assert cards_weighted.market_code == "OVER_UNDER_CARDS_WEIGHTED"
    assert cards_weighted.variant_parameters["weighting"] == "yellow:1,red:2"
    assert cards_unweighted.variant_parameters["line"] == 3.5
    assert cards_weighted.variant_parameters["line"] == 3.5
    assert cards_unweighted.variant_parameters["period"] == "FULL_TIME"
    assert cards_weighted.variant_parameters["period"] == "FULL_TIME"
    assert cards_unweighted.identity_sha256 != cards_weighted.identity_sha256
    assert set(ASIAN_HANDICAP_FULL_TIME_LINES) == set(MARKET_CONFIGS["market_5_ah"]["ah_lines"])
    assert all(
        definition.market_code == "ASIAN_HANDICAP_FULL_TIME"
        and definition.variant_parameters["period"] == "FULL_TIME"
        and float(definition.variant_parameters["line"]) == line
        for line, definition in ASIAN_HANDICAP_FULL_TIME_LINES.items()
    )
    assert len(PHASE_5_EXPLORATORY_MARKETS) == 2
    assert PHASE_5_EXPLORATORY_MARKETS["market_4_ht_ou_15"].variant_parameters == {
        "line": 1.5,
        "period": "HALF_TIME",
    }
    assert set(PHASE_5_EXPLORATORY_MARKETS["market_5_ah"]) == (
        set(ASIAN_HANDICAP_FULL_TIME_LINES) | set(ASIAN_HANDICAP_FULL_TIME_EXPLORATORY_LINES)
    )
    assert get_market_definition("market_6_ht_ou_15") == get_market_definition("market_4_ht_ou_15")
    assert get_market_definition("market_7_ah", 2.0) == get_market_definition("market_5_ah", 2.0)


@pytest.mark.parametrize("market_key", MARKET_CONFIGS)
def test_each_generated_target_resolves_to_its_registered_identity(market_key):
    config = MARKET_CONFIGS[market_key]
    identities = market_target_identities(market_key)
    if market_key == "market_5_ah":
        expected = {
            f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m"):
                get_market_definition(market_key, line)
            for line in config["ah_lines"]
        }
    else:
        expected = {config["target_col"]: get_market_definition(market_key)}
    assert set(identities) == set(expected)
    assert len({item["identity_sha256"] for item in identities.values()}) == len(expected)
    for target, definition in expected.items():
        assert identities[target]["identity"] == definition.canonical_identity()
        assert identities[target]["identity_sha256"] == definition.identity_sha256


def test_exploratory_registry_rejects_missing_and_unknown_lines():
    with pytest.raises(MarketIdentityError, match="requires a line"):
        get_market_definition("market_5_ah")
    with pytest.raises(MarketIdentityError, match="not available"):
        get_market_definition("market_5_ah", 0.25)
    with pytest.raises(MarketIdentityError, match="does not accept"):
        get_market_definition("market_4_ht_ou_15", 1.5)


@pytest.mark.parametrize("market_key", ["market_4_ht_ou_15", "market_5_ah"])
def test_generated_exploratory_dataset_records_identity_for_each_target(tmp_path, market_key):
    frame = pd.concat(
        [
            _match(
                match_id=f"match-{index}",
                match_date_utc=f"2024-01-{index + 1:02d}T12:00:00Z",
                home_goals=index % 3,
                away_goals=(index + 1) % 3,
            )
            for index in range(10)
        ],
        ignore_index=True,
    )
    event_groups, train, val, test = get_chronological_splits(frame)
    process_market(frame, market_key, tmp_path, train, val, test, event_groups)

    output = tmp_path / market_key
    dataset = pd.read_parquet(output / "features.parquet")
    splits = json.loads((output / "splits.json").read_text(encoding="utf-8"))
    identities = splits["market_identity_by_target"]
    assert identities == market_target_identities(market_key)
    assert set(identities).issubset(dataset.columns)
    assert len({identity["identity_sha256"] for identity in identities.values()}) == len(identities)
