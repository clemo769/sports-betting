import pandas as pd

from src.features.build_fdco_features import build_all_features


STAT_COLUMNS = [
    "HS", "HST", "HC", "HF", "HY", "HR",
    "AS", "AST", "AC", "AF", "AY", "AR",
]


def _match(match_id, date, home, away, home_goals, away_goals, home_shots, away_shots):
    stats = {column: 0 for column in STAT_COLUMNS}
    stats.update({"HS": home_shots, "AS": away_shots})
    return {
        "match_id": match_id,
        "match_date_utc": date,
        "home_team": home,
        "away_team": away,
        "home_goals": home_goals,
        "away_goals": away_goals,
        **stats,
    }


def test_fdco_features_exclude_same_event_results_and_preserve_home_away_averages(tmp_path):
    source = pd.DataFrame([
        _match("prior", "2024-01-01T12:00:00Z", "A", "X", 2, 0, 10, 2),
        _match("target", "2024-01-08T12:00:00Z", "A", "B", 1, 0, 1, 0),
        _match("same-event", "2024-01-08T12:00:00Z", "B", "C", 0, 5, 50, 20),
    ])
    input_path = tmp_path / "source.parquet"
    output_path = tmp_path / "features.parquet"
    source.to_parquet(input_path, index=False)

    result = build_all_features(input_path, output_path).set_index("match_id")

    assert result.loc["target", "home_goals_for_avg_3"] == 2
    assert result.loc["target", "home_home_goals_for_avg_3"] == 2
    assert pd.isna(result.loc["target", "home_away_goals_for_avg_3"])
    assert result.loc["target", "home_hs_avg_3"] == 10
    assert pd.isna(result.loc["target", "away_goals_for_avg_3"])


def test_fdco_features_do_not_use_a_same_timestamp_match_as_history(tmp_path):
    frame = pd.DataFrame([
        _match("first", "2024-01-01T12:00:00Z", "A", "B", 5, 0, 20, 1),
        _match("second", "2024-01-01T12:00:00Z", "A", "C", 1, 0, 2, 1),
    ])
    input_path = tmp_path / "same_event.parquet"
    output_path = tmp_path / "features.parquet"
    frame.to_parquet(input_path, index=False)

    result = build_all_features(input_path, output_path).set_index("match_id")

    assert pd.isna(result.loc["second", "home_goals_for_avg_3"])
    assert pd.isna(result.loc["second", "home_hs_avg_3"])
    assert result.loc["second", "home_matches_last_7_days"] == 0
