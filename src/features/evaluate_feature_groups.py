"""Comprehensive feature group evaluation for OVER_UNDER_GOALS 2.5 market."""
import argparse
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from features.feature_builder import _event_groups, _sort_for_output

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_data():
    """Load the enriched dataset and labels."""
    features_df = pd.read_parquet("data/processed/retrospective_research_dataset_enriched.parquet")
    labels_df = pd.read_csv("data/processed/legacy_labels.csv")

    df = features_df.merge(labels_df, on="match_id", how="inner")

    # Ensure sorted chronologically
    df = df.sort_values(["match_date_utc", "match_id"], kind="mergesort").reset_index(drop=True)

    # Get event groups for anti-leakage
    event_groups = list(_event_groups(df))

    # Fixed chronological split (70/15/15 by event groups)
    n_groups = len(event_groups)
    train_n_groups = int(0.7 * n_groups)
    val_n_groups = int(0.85 * n_groups)

    train_indices = [idx for group in event_groups[:train_n_groups] for idx in group]
    val_indices = [idx for group in event_groups[train_n_groups:val_n_groups] for idx in group]
    test_indices = [idx for group in event_groups[val_n_groups:] for idx in group]

    logging.info(f"Event groups: {n_groups}, Train: {train_n_groups}, Val: {val_n_groups}, Test: {n_groups - val_n_groups}")
    logging.info(f"Train samples: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")

    return df, train_indices, val_indices, test_indices, event_groups


def get_feature_groups(df):
    """Define feature groups for evaluation."""

    # All available feature columns (excluding metadata)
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

    all_numeric_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]]

    # Group 1: Legacy features (Elo + Form)
    legacy_features = [c for c in all_numeric_cols if c in ["home_elo", "away_elo", "home_form_last3", "away_form_last3"]]

    # Group 2: FDCO goals/rest features (from build_focused_features.py - 24 features)
    fdco_goals_rest = [c for c in all_numeric_cols if any(kw in c for kw in
        ["goals_for_avg", "goals_against_avg", "goal_diff_avg",
         "home_goals_for_avg", "home_goals_against_avg",
         "away_goals_for_avg", "away_goals_against_avg",
         "days_since_last_match", "matches_last_7_days", "matches_last_14_days", "matches_last_21_days"])]

    # Group 3: Opponent-adjusted features
    opp_adj_features = [c for c in all_numeric_cols if "opp_adj" in c]

    # Group 4: FDCO match statistics (shots, corners, cards)
    fdco_match_stats = [c for c in all_numeric_cols if any(kw in c for kw in
        ["_hs_avg", "_hst_avg", "_hc_avg", "_hf_avg", "_hy_avg", "_hr_avg",
         "_as_avg", "_ast_avg", "_ac_avg", "_af_avg", "_ay_avg", "_ar_avg"])]

    # Group 5: Full expanded FDCO (all non-legacy FDCO features)
    fdco_all = [c for c in all_numeric_cols if c not in legacy_features]

    # Group 6: Full expanded without legacy
    full_no_legacy = fdco_all

    # Also create: FDCO + opponent-adjusted (goals/rest + opp_adj)
    fdco_goals_rest_opp = fdco_goals_rest + opp_adj_features

    # FDCO + match-stats (goals/rest + match_stats)
    fdco_goals_rest_stats = fdco_goals_rest + fdco_match_stats

    return {
        "1_legacy": legacy_features,
        "2_fdco_goals_rest": fdco_goals_rest,
        "3_fdco_goals_rest_opp_adj": fdco_goals_rest_opp,
        "4_fdco_goals_rest_match_stats": fdco_goals_rest_stats,
        "5_full_expanded_fdco": fdco_all,
        "6_full_no_legacy": full_no_legacy,
    }, all_numeric_cols


def evaluate_feature_group(df, train_indices, val_indices, test_indices, feature_cols, group_name):
    """Evaluate a single feature group."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score, precision_score, recall_score, f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    y = df["label_ou_25"].values

    # Check coverage
    X_all = df[feature_cols].values
    coverage = (~np.isnan(X_all)).mean(axis=0)
    valid_features = [f for f, c in zip(feature_cols, coverage) if c > 0]
    dropped = [f for f, c in zip(feature_cols, coverage) if c == 0]

    if dropped:
        logging.warning(f"  {group_name}: Dropping {len(dropped)} features with zero coverage: {dropped[:5]}...")

    if not valid_features:
        return {"error": "No valid features with coverage > 0"}

    X = df[valid_features].values

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    # Impute and scale - fit on train only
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

    # Predictions on test
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Metrics
    metrics = {
        "group": group_name,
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
        "n_features": len(valid_features),
        "n_features_raw": len(feature_cols),
        "n_dropped_zero_coverage": len(dropped),
        "coverage_pct": (coverage.mean() * 100) if len(coverage) > 0 else 0,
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

    # Feature importance (coefficients)
    if hasattr(clf, 'coef_'):
        coef_df = pd.DataFrame({
            'feature': valid_features,
            'coefficient': clf.coef_[0]
        }).sort_values('coefficient', key=abs, ascending=False)
        metrics['top_features'] = coef_df.head(15).to_dict('records')

    # Validation metrics for consistency check
    y_val_proba = clf.predict_proba(X_val)[:, 1]
    y_val_pred = (y_val_proba > 0.5).astype(int)
    metrics["val_roc_auc"] = roc_auc_score(y_val, y_val_proba)
    metrics["val_log_loss"] = log_loss(y_val, y_val_proba)
    metrics["val_accuracy"] = accuracy_score(y_val, y_val_pred)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/processed/feature_group_evaluation.csv")
    args = parser.parse_args()

    df, train_indices, val_indices, test_indices, event_groups = load_data()
    feature_groups, all_numeric = get_feature_groups(df)

    print(f"Total numeric features available: {len(all_numeric)}")
    print()

    results = []

    for group_name, feature_cols in feature_groups.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {group_name}")
        print(f"Raw features: {len(feature_cols)}")
        print(f"{'='*60}")

        metrics = evaluate_feature_group(df, train_indices, val_indices, test_indices, feature_cols, group_name)

        if "error" in metrics:
            print(f"  ERROR: {metrics['error']}")
            continue

        results.append(metrics)

        print(f"  Features used: {metrics['n_features']} (dropped {metrics['n_dropped_zero_coverage']} zero-coverage)")
        print(f"  Test ROC-AUC: {metrics['roc_auc']:.4f} (baseline: {metrics['baseline_roc_auc']:.4f})")
        print(f"  Test Log Loss: {metrics['log_loss']:.4f} (baseline: {metrics['baseline_log_loss']:.4f})")
        print(f"  Test Brier: {metrics['brier_score']:.4f} (baseline: {metrics['baseline_brier']:.4f})")
        print(f"  Test Accuracy: {metrics['accuracy']:.4f} (baseline: {metrics['baseline_accuracy']:.4f})")
        print(f"  Val ROC-AUC: {metrics['val_roc_auc']:.4f}")

        if 'top_features' in metrics:
            print(f"  Top 15 features:")
            for i, f in enumerate(metrics['top_features'][:15]):
                print(f"    {i+1}. {f['feature']}: {f['coefficient']:.4f}")

    # Summary table
    print(f"\n{'='*80}")
    print("SUMMARY COMPARISON")
    print(f"{'='*80}")
    print(f"{'Group':<35} {'Features':>8} {'Test AUC':>10} {'Val AUC':>10} {'Test LL':>10} {'Test Brier':>10} {'Test Acc':>10}")
    print(f"{'-'*80}")

    for r in results:
        print(f"{r['group']:<35} {r['n_features']:>8} {r['roc_auc']:>10.4f} {r['val_roc_auc']:>10.4f} {r['log_loss']:>10.4f} {r['brier_score']:>10.4f} {r['accuracy']:>10.4f}")

    # Save detailed results
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output, index=False)
    print(f"\nDetailed results saved to {args.output}")

    # Identify best model
    best = max(results, key=lambda x: x['roc_auc'])
    print(f"\nBest model by test ROC-AUC: {best['group']} (AUC={best['roc_auc']:.4f})")

    # Check validation consistency
    print("\nValidation consistency (test vs val AUC):")
    for r in results:
        diff = r['roc_auc'] - r['val_roc_auc']
        status = "OK" if abs(diff) < 0.05 else "DIVERGENCE"
        print(f"  {r['group']:<35} Test: {r['roc_auc']:.4f} Val: {r['val_roc_auc']:.4f} Diff: {diff:+.4f} [{status}]")


if __name__ == "__main__":
    main()