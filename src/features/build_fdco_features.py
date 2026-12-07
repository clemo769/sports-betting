"""Build additional FDCO-based features with event-time anti-leakage."""
import argparse
import logging
from pathlib import Path
import sys
from typing import Any, TypedDict

import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from features.feature_builder import _event_groups, _sort_for_output


class _HistoryContext(TypedDict):
    event_times: pd.Series
    rows: list[dict[str, Any]]
    prior_indices: dict[int, list[int]]


def _history_context(matches_df: pd.DataFrame) -> _HistoryContext:
    """Cache source rows and strict prior-event indices for one feature build."""
    cache = matches_df.attrs.get("_fdco_history_context")
    if cache is None:
        event_times = pd.to_datetime(matches_df["match_date_utc"], utc=True, errors="coerce")
        rows = matches_df.to_dict("records")
        prior_indices: dict[int, list[int]] = {}
        for index, current_time in enumerate(event_times):
            if pd.isna(current_time):
                raise ValueError("match event time must be valid to build historical features")
            prior_indices[index] = np.flatnonzero(
                (event_times < current_time).to_numpy()
            ).tolist()
        cache = {
            "event_times": event_times,
            "rows": rows,
            "prior_indices": prior_indices,
        }
        matches_df.attrs["_fdco_history_context"] = cache
    return cache


def _prior_event_indices(matches_df: pd.DataFrame, idx: int) -> list[int]:
    """Return rows strictly earlier than the current event-time group."""
    return _history_context(matches_df)["prior_indices"][idx]


def compute_team_rolling_stats(
    matches_df: pd.DataFrame,
    team: str,
    idx: int,
    lookbacks: list[int],
    home_or_away: str = "both",
) -> dict[str, float]:
    """Compute rolling statistics for a team up to a specific match index."""
    history = _history_context(matches_df)
    prior_indices = history["prior_indices"][idx]
    prior_matches = []
    for i in prior_indices:
        row = history["rows"][i]
        if row["home_team"] == team:
            if home_or_away in ("both", "home"):
                prior_matches.append({
                    "goals_for": row["home_goals"],
                    "goals_against": row["away_goals"],
                    "is_home": True,
                })
        elif row["away_team"] == team:
            if home_or_away in ("both", "away"):
                prior_matches.append({
                    "goals_for": row["away_goals"],
                    "goals_against": row["home_goals"],
                    "is_home": False,
                })

    if not prior_matches:
        return {f"{k}_{lb}": np.nan for lb in lookbacks for k in [
            "goals_for_avg", "goals_against_avg", "goal_diff_avg",
            "home_goals_for_avg", "home_goals_against_avg",
            "away_goals_for_avg", "away_goals_against_avg"
        ]}

    prior_df = pd.DataFrame(prior_matches)
    results = {}

    for lb in lookbacks:
        recent = prior_df.tail(lb)
        results[f"goals_for_avg_{lb}"] = recent["goals_for"].mean()
        results[f"goals_against_avg_{lb}"] = recent["goals_against"].mean()
        results[f"goal_diff_avg_{lb}"] = (recent["goals_for"] - recent["goals_against"]).mean()

        home_recent = recent[recent["is_home"]]
        away_recent = recent[~recent["is_home"]]

        results[f"home_goals_for_avg_{lb}"] = home_recent["goals_for"].mean() if len(home_recent) > 0 else np.nan
        results[f"home_goals_against_avg_{lb}"] = home_recent["goals_against"].mean() if len(home_recent) > 0 else np.nan
        results[f"away_goals_for_avg_{lb}"] = away_recent["goals_for"].mean() if len(away_recent) > 0 else np.nan
        results[f"away_goals_against_avg_{lb}"] = away_recent["goals_against"].mean() if len(away_recent) > 0 else np.nan

    return results


def compute_opponent_adjusted_stats(
    matches_df: pd.DataFrame,
    team: str,
    idx: int,
    lookbacks: list[int],
) -> dict[str, float]:
    """Compute opponent-adjusted performance (strength of schedule adjusted)."""
    history = _history_context(matches_df)
    prior_indices = history["prior_indices"][idx]
    prior_matches = []
    for i in prior_indices:
        row = history["rows"][i]
        if row["home_team"] == team:
            opp = row["away_team"]
            prior_matches.append({
                "goals_for": row["home_goals"],
                "goals_against": row["away_goals"],
                "opponent": opp,
            })
        elif row["away_team"] == team:
            opp = row["home_team"]
            prior_matches.append({
                "goals_for": row["away_goals"],
                "goals_against": row["home_goals"],
                "opponent": opp,
            })

    if not prior_matches:
        return {f"opp_adj_goals_for_{lb}": np.nan for lb in lookbacks} | \
               {f"opp_adj_goals_against_{lb}": np.nan for lb in lookbacks} | \
               {f"opp_adj_goal_diff_{lb}": np.nan for lb in lookbacks}

    # Compute league average goals for/against per opponent up to this point
    # For each opponent, compute their average goals conceded/scored in matches before idx
    opponent_stats = {}
    for i in prior_indices:
        row = history["rows"][i]
        for opp, gf, ga in [(row["home_team"], row["home_goals"], row["away_goals"]),
                            (row["away_team"], row["away_goals"], row["home_goals"])]:
            if opp not in opponent_stats:
                opponent_stats[opp] = {"goals_for": [], "goals_against": []}
            opponent_stats[opp]["goals_for"].append(gf)
            opponent_stats[opp]["goals_against"].append(ga)

    # League averages
    all_gf = [gf for stats in opponent_stats.values() for gf in stats["goals_for"]]
    all_ga = [ga for stats in opponent_stats.values() for ga in stats["goals_against"]]
    league_avg_gf = np.mean(all_gf) if all_gf else np.nan
    league_avg_ga = np.mean(all_ga) if all_ga else np.nan

    results = {}
    for lb in lookbacks:
        recent = prior_matches[-lb:] if len(prior_matches) >= lb else prior_matches
        if not recent:
            results[f"opp_adj_goals_for_{lb}"] = np.nan
            results[f"opp_adj_goals_against_{lb}"] = np.nan
            results[f"opp_adj_goal_diff_{lb}"] = np.nan
            continue

        # Opponent-adjusted: actual - expected (league average vs that opponent)
        adj_gf_list = []
        adj_ga_list = []
        for m in recent:
            opp = m["opponent"]
            opp_stats = opponent_stats.get(opp, {"goals_against": [], "goals_for": []})
            # Expected goals for = league average goals conceded by this opponent
            opp_avg_ga = np.mean(opp_stats["goals_against"]) if opp_stats["goals_against"] else league_avg_ga
            # Expected goals against = league average goals scored by this opponent
            opp_avg_gf = np.mean(opp_stats["goals_for"]) if opp_stats["goals_for"] else league_avg_gf

            adj_gf = m["goals_for"] - opp_avg_ga
            adj_ga = m["goals_against"] - opp_avg_gf
            adj_gf_list.append(adj_gf)
            adj_ga_list.append(adj_ga)

        results[f"opp_adj_goals_for_{lb}"] = np.mean(adj_gf_list)
        results[f"opp_adj_goals_against_{lb}"] = np.mean(adj_ga_list)
        results[f"opp_adj_goal_diff_{lb}"] = np.mean(adj_gf_list) - np.mean(adj_ga_list)

    return results


def compute_rest_days(
    matches_df: pd.DataFrame,
    team: str,
    idx: int,
) -> dict[str, float]:
    """Compute rest days and fixture congestion features."""
    history = _history_context(matches_df)
    current_date = history["event_times"].loc[idx]

    # Find previous matches for this team
    prior_dates = []
    for i in history["prior_indices"][idx]:
        row = history["rows"][i]
        if row["home_team"] == team or row["away_team"] == team:
            prior_dates.append(history["event_times"].loc[i])

    if not prior_dates:
        return {
            "days_since_last_match": np.nan,
            "matches_last_7_days": 0,
            "matches_last_14_days": 0,
            "matches_last_21_days": 0,
        }

    prior_dates = sorted(prior_dates)
    last_match_date = prior_dates[-1]
    days_since = (current_date - last_match_date).total_seconds() / 86400

    matches_7 = sum(1 for d in prior_dates if (current_date - d).total_seconds() / 86400 <= 7)
    matches_14 = sum(1 for d in prior_dates if (current_date - d).total_seconds() / 86400 <= 14)
    matches_21 = sum(1 for d in prior_dates if (current_date - d).total_seconds() / 86400 <= 21)

    return {
        "days_since_last_match": days_since,
        "matches_last_7_days": matches_7,
        "matches_last_14_days": matches_14,
        "matches_last_21_days": matches_21,
    }


def compute_fdco_match_stats(
    matches_df: pd.DataFrame,
    idx: int,
) -> dict[str, float]:
    """Compute match-level FDCO statistics (shots, corners, cards, etc.) for the current match's teams."""
    history = _history_context(matches_df)
    row = history["rows"][idx]
    home_team = row["home_team"]
    away_team = row["away_team"]

    # Rolling averages of match stats for each team
    lookbacks = [3, 5, 10]
    all_stat_cols = ["HS", "HST", "HC", "HF", "HY", "HR", "AS", "AST", "AC", "AF", "AY", "AR"]

    results = {}
    prior_indices = history["prior_indices"][idx]

    for team, prefix in [(home_team, "home"), (away_team, "away")]:
        team_prior = []
        for i in prior_indices:
            r = history["rows"][i]
            if r["home_team"] == team:
                # Team played at home - use H* columns
                team_prior.append({c: r[c] for c in all_stat_cols if c.startswith("H")})
            elif r["away_team"] == team:
                # Team played away - use A* columns
                team_prior.append({c: r[c] for c in all_stat_cols if c.startswith("A")})

        if not team_prior:
            for lb in lookbacks:
                for c in all_stat_cols:
                    results[f"{prefix}_{c.lower()}_avg_{lb}"] = np.nan
            continue

        team_df = pd.DataFrame(team_prior)
        for lb in lookbacks:
            recent = team_df.tail(lb)
            for c in team_df.columns:
                results[f"{prefix}_{c.lower()}_avg_{lb}"] = recent[c].mean()

    return results


def build_all_features(
    input_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Build all additional features with event-time anti-leakage."""
    logging.info("Loading dataset from %s", input_path)
    df = pd.read_parquet(input_path)

    # Sort chronologically
    df = df.sort_values(["match_date_utc", "match_id"], kind="mergesort").reset_index(drop=True)
    logging.info("Dataset shape: %s", df.shape)
    logging.info("Date range: %s to %s", df["match_date_utc"].min(), df["match_date_utc"].max())

    # Get event groups for anti-leakage
    event_groups = list(_event_groups(df))
    logging.info("Event groups: %d", len(event_groups))

    lookbacks = [3, 5, 10]

    # We'll compute features row by row, but apply results per event group
    feature_rows = []

    for group_indices in event_groups:
        # First pass: compute features for all matches in this group
        # using only prior match data (no leakage from same group)
        group_features = []

        for idx in group_indices:
            row = df.loc[idx]
            home_team = row["home_team"]
            away_team = row["away_team"]

            features = {"match_id": row["match_id"], "match_date_utc": row["match_date_utc"]}

            # 1. Historical goals scored/conceded (rolling averages)
            home_rolling = compute_team_rolling_stats(df, home_team, idx, lookbacks, "both")
            away_rolling = compute_team_rolling_stats(df, away_team, idx, lookbacks, "both")

            for k, v in home_rolling.items():
                features[f"home_{k}"] = v
            for k, v in away_rolling.items():
                features[f"away_{k}"] = v

            # 2. Opponent-adjusted performance
            home_opp = compute_opponent_adjusted_stats(df, home_team, idx, lookbacks)
            away_opp = compute_opponent_adjusted_stats(df, away_team, idx, lookbacks)

            for k, v in home_opp.items():
                features[f"home_{k}"] = v
            for k, v in away_opp.items():
                features[f"away_{k}"] = v

            # 3. Rest days / fixture congestion
            home_rest = compute_rest_days(df, home_team, idx)
            away_rest = compute_rest_days(df, away_team, idx)

            for k, v in home_rest.items():
                features[f"home_{k}"] = v
            for k, v in away_rest.items():
                features[f"away_{k}"] = v

            # 4. FDCO match stats rolling averages
            fdco_stats = compute_fdco_match_stats(df, idx)
            for k, v in fdco_stats.items():
                features[k] = v

            group_features.append(features)

        feature_rows.extend(group_features)

    # Create feature DataFrame
    features_df = pd.DataFrame(feature_rows)

    # Merge with original data
    df.attrs.pop("_fdco_history_context", None)
    result = df.merge(features_df, on=["match_id", "match_date_utc"], how="left")

    # Sort for output
    result = _sort_for_output(result)

    logging.info("Result shape: %s", result.shape)
    logging.info("New feature columns: %d", len(result.columns) - len(df.columns))

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    logging.info("Wrote features to %s", output_path)

    return result


def evaluate_features(
    features_path: Path,
    labels_path: Path,
) -> dict:
    """Evaluate features using the corrected chronological split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score, precision_score, recall_score, f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    features_df = pd.read_parquet(features_path)
    labels_df = pd.read_csv(labels_path)

    # Merge labels
    df = features_df.merge(labels_df, on="match_id", how="inner")

    # Feature columns (exclude metadata)
    # Note: lowercase versions of FDCO stats (fthg, ftag, etc.) are also excluded
    # because they represent current-match statistics, not historical/prior-match features.
    # These are extracted by fixture_producer.py and persist in the dataset,
    # but must NOT be used as predictive features (data leakage).
    exclude_cols = {"match_id", "match_date_utc", "home_team", "away_team", "home_goals", "away_goals",
                    "season", "total_goals", "label_ou_25", "label_value", "match_date_str", "match_key",
                    "FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST", "HC", "AC",
                    "HF", "AF", "HY", "AY", "HR", "AR",
                    "fthg", "ftag", "hthg", "htag", "hs", "as", "hst", "ast", "hc", "ac", "hf", "af", "hy", "ay", "hr", "ar",
                    "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5"}
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]]

    X = df[feature_cols].values
    y = df["label_ou_25"].values

    # Group-based chronological split (70/15/15)
    from features.feature_builder import _event_groups
    event_groups = list(_event_groups(df))
    n_groups = len(event_groups)
    train_n_groups = int(0.7 * n_groups)
    val_n_groups = int(0.85 * n_groups)

    train_indices = [idx for group in event_groups[:train_n_groups] for idx in group]
    val_indices = [idx for group in event_groups[train_n_groups:val_n_groups] for idx in group]
    test_indices = [idx for group in event_groups[val_n_groups:] for idx in group]

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    # Impute and scale
    imputer = SimpleImputer(strategy="mean")
    scaler = StandardScaler()

    X_train = imputer.fit_transform(X_train)
    X_train = scaler.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_val = scaler.transform(X_val)
    X_test = imputer.transform(X_test)
    X_test = scaler.transform(X_test)

    # Train logistic regression
    clf = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    # Predictions
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Metrics
    metrics = {
        "roc_auc": roc_auc_score(y_test, y_pred_proba),
        "log_loss": log_loss(y_test, y_pred_proba),
        "brier_score": brier_score_loss(y_test, y_pred_proba),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "n_train": len(train_indices),
        "n_val": len(val_indices),
        "n_test": len(test_indices),
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
    }

    # Majority class baseline
    majority_class = 1 if y_test.mean() > 0.5 else 0
    majority_pred = np.full_like(y_test, majority_class)
    majority_proba = np.full_like(y_test, y_test.mean())

    metrics["baseline_roc_auc"] = 0.5
    metrics["baseline_log_loss"] = log_loss(y_test, majority_proba)
    metrics["baseline_brier"] = brier_score_loss(y_test, majority_proba)
    metrics["baseline_accuracy"] = accuracy_score(y_test, majority_pred)
    metrics["majority_class"] = majority_class
    metrics["majority_class_pct"] = y_test.mean() if majority_class == 1 else 1 - y_test.mean()

    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/retrospective_research_dataset_fdco.parquet")
    parser.add_argument("--output", default="data/processed/retrospective_research_dataset_enriched.parquet")
    parser.add_argument("--labels", default="data/processed/legacy_labels.csv")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if args.evaluate:
        # Evaluate existing enriched dataset
        metrics = evaluate_features(Path(args.output), Path(args.labels))
        print("\n=== EVALUATION RESULTS ===")
        for k, v in metrics.items():
            if k not in ("feature_names",):
                print(f"  {k}: {v}")
    else:
        build_all_features(Path(args.input), Path(args.output))