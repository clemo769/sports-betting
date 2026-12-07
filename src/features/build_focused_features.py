"""Build focused additional features with event-time anti-leakage for OVER_UNDER_GOALS."""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from features.feature_builder import _event_groups, _sort_for_output

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def compute_home_away_rolling_goals(
    df: pd.DataFrame,
    team: str,
    idx: int,
    lookbacks: list[int],
) -> dict[str, float]:
    """Compute rolling goals for/against at home and away."""
    home_gf = []  # goals for when home
    home_ga = []  # goals against when home
    away_gf = []  # goals for when away
    away_ga = []  # goals against when away

    for i in range(idx):
        row = df.loc[i]
        if row["home_team"] == team:
            home_gf.append(row["home_goals"])
            home_ga.append(row["away_goals"])
        elif row["away_team"] == team:
            away_gf.append(row["away_goals"])
            away_ga.append(row["home_goals"])

    results = {}
    for lb in lookbacks:
        recent_home_gf = home_gf[-lb:] if len(home_gf) >= lb else home_gf
        recent_home_ga = home_ga[-lb:] if len(home_ga) >= lb else home_ga
        recent_away_gf = away_gf[-lb:] if len(away_gf) >= lb else away_gf
        recent_away_ga = away_ga[-lb:] if len(away_ga) >= lb else away_ga

        results[f"home_goals_for_avg_{lb}"] = np.mean(recent_home_gf) if recent_home_gf else np.nan
        results[f"home_goals_against_avg_{lb}"] = np.mean(recent_home_ga) if recent_home_ga else np.nan
        results[f"away_goals_for_avg_{lb}"] = np.mean(recent_away_gf) if recent_away_gf else np.nan
        results[f"away_goals_against_avg_{lb}"] = np.mean(recent_away_ga) if recent_away_ga else np.nan

    return results


def compute_rest_features(
    df: pd.DataFrame,
    team: str,
    idx: int,
) -> dict[str, float]:
    """Compute rest days and fixture congestion."""
    current_date = pd.to_datetime(df.loc[idx, "match_date_utc"])

    prior_dates = []
    for i in range(idx):
        row = df.loc[i]
        if row["home_team"] == team or row["away_team"] == team:
            prior_dates.append(pd.to_datetime(row["match_date_utc"]))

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


def build_all_features(
    input_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Build additional features with event-time anti-leakage."""
    df = pd.read_parquet(input_path)
    df = df.sort_values(["match_date_utc", "match_id"], kind="mergesort").reset_index(drop=True)
    event_groups = list(_event_groups(df))

    lookbacks = [3, 5]
    feature_rows = []

    for group_indices in event_groups:
        group_features = []

        for idx in group_indices:
            row = df.loc[idx]
            home_team = row["home_team"]
            away_team = row["away_team"]

            features = {"match_id": row["match_id"], "match_date_utc": row["match_date_utc"]}

            # Home/away rolling goals
            home_rolling = compute_home_away_rolling_goals(df, home_team, idx, lookbacks)
            away_rolling = compute_home_away_rolling_goals(df, away_team, idx, lookbacks)

            for k, v in home_rolling.items():
                features[f"home_{k}"] = v
            for k, v in away_rolling.items():
                features[f"away_{k}"] = v

            # Rest / fixture congestion
            home_rest = compute_rest_features(df, home_team, idx)
            away_rest = compute_rest_features(df, away_team, idx)

            for k, v in home_rest.items():
                features[f"home_{k}"] = v
            for k, v in away_rest.items():
                features[f"away_{k}"] = v

            group_features.append(features)

        feature_rows.extend(group_features)

    features_df = pd.DataFrame(feature_rows)
    result = _sort_for_output(df.merge(features_df, on=["match_id", "match_date_utc"], how="left"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)

    logging.info("Result shape: %s", result.shape)
    new_cols = [c for c in result.columns if c not in df.columns]
    logging.info("New feature columns: %d", len(new_cols))
    for c in sorted(new_cols):
        non_null = result[c].notna().sum()
        print(f"  {c}: {non_null}/{len(result)} = {non_null/len(result)*100:.1f}%")

    return result


def evaluate_features(
    features_path: Path,
    labels_path: Path,
) -> dict:
    """Evaluate features using the corrected chronological split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        roc_auc_score,
        log_loss,
        brier_score_loss,
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    features_df = pd.read_parquet(features_path)
    labels_df = pd.read_csv(labels_path)

    df = features_df.merge(labels_df, on="match_id", how="inner")

    # Only use numeric columns for features - exclude ALL metadata and target columns
    exclude_cols = {"match_id", "match_date_utc", "home_team", "away_team",
                    "home_goals", "away_goals", "season", "total_goals", "label_ou_25", "label_value",
                    "match_date_str", "match_key", "market",
                    # FDCO raw columns (leakage if used as features)
                    "FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST",
                    "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
                    "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5"}
    feature_cols = [c for c in df.columns
                    if c not in exclude_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]]

    # Group-based chronological split
    event_groups = list(_event_groups(df))
    n_groups = len(event_groups)
    train_n_groups = int(0.7 * n_groups)
    val_n_groups = int(0.85 * n_groups)

    train_indices = [idx for group in event_groups[:train_n_groups] for idx in group]
    val_indices = [idx for group in event_groups[train_n_groups:val_n_groups] for idx in group]
    test_indices = [idx for group in event_groups[val_n_groups:] for idx in group]

    X_train = df.loc[train_indices, feature_cols].values
    y_train = df.loc[train_indices, "label_ou_25"].values
    X_test = df.loc[test_indices, feature_cols].values
    y_test = df.loc[test_indices, "label_ou_25"].values

    imputer = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    X_train = imputer.fit_transform(X_train)
    X_train = scaler.fit_transform(X_train)
    X_test = imputer.transform(X_test)
    X_test = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)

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
        "n_features": X_train.shape[1],
    }

    # Majority class baseline
    majority_proba = y_test.mean()
    majority_pred = 1 if majority_proba > 0.5 else 0
    majority_proba_array = np.full_like(y_test, majority_proba, dtype=float)
    majority_pred_array = np.full_like(y_test, majority_pred, dtype=int)
    metrics["baseline_roc_auc"] = 0.5
    metrics["baseline_log_loss"] = log_loss(y_test, majority_proba_array)
    metrics["baseline_brier"] = brier_score_loss(y_test, majority_proba_array)
    metrics["baseline_accuracy"] = accuracy_score(y_test, majority_pred_array)
    metrics["majority_class_pct"] = majority_proba

    return metrics


if __name__ == "__main__":
    parser = None
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/retrospective_research_dataset_fdco.parquet")
    parser.add_argument("--output", default="data/processed/retrospective_research_dataset_features.parquet")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if args.evaluate:
        metrics = evaluate_features(
            Path(args.output) if args.output else Path("data/processed/retrospective_research_dataset_features.parquet"),
            Path("data/processed/legacy_labels.csv"),
        )
        print("\n=== EVALUATION RESULTS ===")
        for k, v in metrics.items():
            if k not in ("feature_names",):
                print(f"  {k}: {v:.4f}")
    else:
        build_all_features(Path(args.input), Path(args.output))