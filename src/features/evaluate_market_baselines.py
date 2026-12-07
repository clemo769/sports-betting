"""Multi-market baseline evaluation using identical chronological splits.

Evaluates all 5 markets with appropriate baseline models:
- O/U 2.5: LogisticRegression (binary)
- 1X2: Multinomial LogisticRegression (3-class)
- BTTS: LogisticRegression (binary)
- HT O/U 1.5: LogisticRegression (binary)
- Asian Handicap: LogisticRegression per line (binary), plus goal-diff Poisson baseline
"""
import argparse
import logging
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from features.feature_builder import _event_groups, _sort_for_output
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, log_loss, brier_score_loss, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.stats import poisson

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Market configurations
MARKET_CONFIGS = {
    "market_1_ou_25": {
        "name": "OVER_UNDER_GOALS_FULL_TIME_2_5",
        "target_col": "label_ou_25",
        "task_type": "binary",
        "description": "Over/Under 2.5 goals full time",
    },
    "market_2_1x2": {
        "name": "MATCH_RESULT_FULL_TIME",
        "target_col": "label_1x2",
        "task_type": "multiclass",
        "description": "Match result (1X2) full time",
    },
    "market_3_btts": {
        "name": "BOTH_TEAMS_TO_SCORE",
        "target_col": "label_btts",
        "task_type": "binary",
        "description": "Both teams to score",
    },
    "market_4_ht_ou_15": {
        "name": "OVER_UNDER_GOALS_HALF_TIME_1_5",
        "target_col": "label_ht_ou_15",
        "task_type": "binary",
        "description": "Over/Under 1.5 goals half time",
    },
    "market_5_ah": {
        "name": "ASIAN_HANDICAP_FULL_TIME",
        "target_col": "label_ah_0",
        "task_type": "binary_multi",
        "description": "Asian handicap full time (multiple lines)",
        "ah_lines": [0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5],
    },
    # Required Phase 5 markets (from PHASE_5_MARKETS)
    "market_4_corners_ou_85": {
        "name": "OVER_UNDER_CORNERS",
        "target_col": "label_corners_ou_85",
        "task_type": "binary",
        "description": "Over/Under 8.5 corners full time",
    },
    "market_5_corners_ou_95": {
        "name": "OVER_UNDER_CORNERS",
        "target_col": "label_corners_ou_95",
        "task_type": "binary",
        "description": "Over/Under 9.5 corners full time",
    },
    "market_6_cards_unweighted_ou_35": {
        "name": "OVER_UNDER_CARDS_UNWEIGHTED",
        "target_col": "label_cards_unweighted_ou_35",
        "task_type": "binary",
        "description": "Over/Under 3.5 cards full time (unweighted: yellow=1, red=1)",
    },
    "market_7_cards_weighted_ou_35": {
        "name": "OVER_UNDER_CARDS_WEIGHTED",
        "target_col": "label_cards_weighted_ou_35",
        "task_type": "binary",
        "description": "Over/Under 3.5 cards full time (weighted: yellow=1, red=2)",
    },
}


def load_market_dataset(market_dir: Path) -> tuple[pd.DataFrame, list, list, list, dict]:
    """Load market dataset and splits."""
    features_path = market_dir / "features.parquet"
    splits_path = market_dir / "splits.json"

    df = pd.read_parquet(features_path)
    with open(splits_path) as f:
        splits = json.load(f)

    train_indices = splits["train"]["sample_indices"]
    val_indices = splits["val"]["sample_indices"]
    test_indices = splits["test"]["sample_indices"]

    return df, train_indices, val_indices, test_indices, splits


def get_feature_columns(df: pd.DataFrame, market_key: str) -> list[str]:
    """Get feature columns excluding market-specific targets and metadata."""
    exclude_cols = {
        "match_id", "match_date_utc", "home_team", "away_team",
        "home_goals", "away_goals", "season", "total_goals",
        "label_ou_25", "label_1x2", "label_btts", "label_ht_ou_15",
        "label_corners_ou_85", "label_corners_ou_95",
        "label_cards_unweighted_ou_35", "label_cards_weighted_ou_35",
        "label_value", "match_date_str", "match_key",
        "FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST",
        "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
        "fthg", "ftag", "hthg", "htag", "hs", "as", "hst", "ast",
        "hc", "ac", "hf", "af", "hy", "ay", "hr", "ar",
        "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5",
        "goal_diff",  # derived from current match
    }

    # AH targets
    for line in [0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5]:
        col_name = f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m")
        exclude_cols.add(col_name)

    feature_cols = [
        c for c in df.columns
        if c not in exclude_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]
    ]

    return feature_cols


def prepare_data(df: pd.DataFrame, feature_cols: list[str], train_indices: list[int],
                 val_indices: list[int], test_indices: list[int]):
    """Prepare train/val/test splits with imputation and scaling."""
    X_all = df[feature_cols].values

    # Check coverage and drop zero-coverage features
    coverage = (~np.isnan(X_all)).mean(axis=0)
    valid_mask = coverage > 0
    valid_features = [f for f, v in zip(feature_cols, valid_mask) if v]
    dropped = [f for f, v in zip(feature_cols, valid_mask) if not v]

    if dropped:
        logging.warning(f"  Dropping {len(dropped)} features with zero coverage")

    X = df[valid_features].values

    X_train = X[train_indices]
    X_val = X[val_indices]
    X_test = X[test_indices]

    # Impute and scale - fit on train only
    imputer = SimpleImputer(strategy="mean")
    scaler = StandardScaler()

    X_train = imputer.fit_transform(X_train)
    X_train = scaler.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_val = scaler.transform(X_val)
    X_test = imputer.transform(X_test)
    X_test = scaler.transform(X_test)

    return X_train, X_val, X_test, valid_features, dropped


def evaluate_binary(y_true, y_pred_proba, y_pred, prefix=""):
    """Evaluate binary classification."""
    metrics = {
        f"{prefix}roc_auc": roc_auc_score(y_true, y_pred_proba),
        f"{prefix}log_loss": log_loss(y_true, y_pred_proba),
        f"{prefix}brier_score": brier_score_loss(y_true, y_pred_proba),
        f"{prefix}accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}f1": f1_score(y_true, y_pred, zero_division=0),
    }
    return metrics


def evaluate_multiclass(y_true, y_pred_proba, y_pred, prefix=""):
    """Evaluate multiclass classification."""
    metrics = {
        f"{prefix}log_loss": log_loss(y_true, y_pred_proba),
        f"{prefix}accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        f"{prefix}weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    # Per-class ROC-AUC (OvR)
    for cls in range(y_pred_proba.shape[1]):
        y_binary = (y_true == cls).astype(int)
        try:
            metrics[f"{prefix}roc_auc_class_{cls}"] = roc_auc_score(y_binary, y_pred_proba[:, cls])
        except ValueError:
            metrics[f"{prefix}roc_auc_class_{cls}"] = np.nan
    return metrics


def majority_baseline_binary(y_true, prefix=""):
    """Majority class baseline for binary."""
    majority_class = 1 if y_true.mean() > 0.5 else 0
    majority_pred = np.full_like(y_true, majority_class)
    majority_proba = np.full_like(y_true, y_true.mean())

    return {
        f"{prefix}baseline_roc_auc": 0.5,
        f"{prefix}baseline_log_loss": log_loss(y_true, majority_proba),
        f"{prefix}baseline_brier": brier_score_loss(y_true, majority_proba),
        f"{prefix}baseline_accuracy": accuracy_score(y_true, majority_pred),
        f"{prefix}majority_class": majority_class,
        f"{prefix}majority_class_pct": y_true.mean() if majority_class == 1 else 1 - y_true.mean(),
    }


def majority_baseline_multiclass(y_true, prefix=""):
    """Majority class baseline for multiclass."""
    majority_class = int(np.bincount(y_true).argmax())
    majority_pred = np.full_like(y_true, majority_class)
    class_probs = np.bincount(y_true) / len(y_true)
    majority_proba = np.tile(class_probs, (len(y_true), 1))

    return {
        f"{prefix}baseline_log_loss": log_loss(y_true, majority_proba),
        f"{prefix}baseline_accuracy": accuracy_score(y_true, majority_pred),
        f"{prefix}majority_class": majority_class,
    }


def poisson_goal_diff_baseline(df, train_indices, test_indices, line):
    """Poisson/Skellam baseline for Asian Handicap."""
    # Fit Poisson rates on train
    home_goals_train = df.loc[train_indices, "home_goals"].values
    away_goals_train = df.loc[train_indices, "away_goals"].values

    lambda_home = home_goals_train.mean()
    lambda_away = away_goals_train.mean()

    # Test set
    home_goals_test = df.loc[test_indices, "home_goals"].values
    away_goals_test = df.loc[test_indices, "away_goals"].values

    # Skellam: P(home - away > -line) = P(home - away + line > 0)
    # For each test match, compute probability home covers
    probs = []
    y_true = (home_goals_test + line > away_goals_test).astype(int)

    for hg, ag in zip(home_goals_test, away_goals_test):
        # Compute P(X - Y > -line) where X ~ Poisson(lambda_home), Y ~ Poisson(lambda_away)
        # This is equivalent to P(X + line > Y)
        # Sum over k: P(X = k) * P(Y < k + line)
        prob = 0.0
        max_k = int(lambda_home + 5 * np.sqrt(lambda_home)) + 5
        for k in range(max_k + 1):
            p_x = poisson.pmf(k, lambda_home)
            # P(Y < k + line)
            threshold = k + line
            if threshold <= 0:
                p_y_lt = 0.0
            else:
                p_y_lt = poisson.cdf(int(np.floor(threshold - 1e-10)), lambda_away)
            prob += p_x * p_y_lt
        probs.append(prob)

    probs = np.array(probs)
    y_pred = (probs > 0.5).astype(int)

    return evaluate_binary(y_true, probs, y_pred, prefix="poisson_")


def evaluate_market(market_key: str, market_dir: Path, output_dir: Path) -> dict:
    """Evaluate a single market."""
    config = MARKET_CONFIGS[market_key]
    logging.info("=" * 60)
    logging.info("Evaluating: %s (%s)", market_key, config["name"])
    logging.info("=" * 60)

    df, train_indices, val_indices, test_indices, splits = load_market_dataset(market_dir)
    feature_cols = get_feature_columns(df, market_key)
    logging.info("Total feature columns: %d", len(feature_cols))

    # Prepare data
    X_train, X_val, X_test, valid_features, dropped = prepare_data(
        df, feature_cols, train_indices, val_indices, test_indices
    )
    logging.info("Valid features: %d (dropped %d zero-coverage)", len(valid_features), len(dropped))

    results = {
        "market_key": market_key,
        "market_name": config["name"],
        "task_type": config["task_type"],
        "n_train": len(train_indices),
        "n_val": len(val_indices),
        "n_test": len(test_indices),
        "n_features_raw": len(feature_cols),
        "n_features_valid": len(valid_features),
        "n_dropped_zero_coverage": len(dropped),
    }

    if config["task_type"] == "binary":
        # Binary classification (O/U 2.5, BTTS, HT O/U 1.5)
        target_col = config["target_col"]
        y_train = df.loc[train_indices, target_col].values
        y_val = df.loc[val_indices, target_col].values
        y_test = df.loc[test_indices, target_col].values

        # Train LogisticRegression
        clf = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        clf.fit(X_train, y_train)

        # Test predictions
        y_test_proba = clf.predict_proba(X_test)[:, 1]
        y_test_pred = (y_test_proba > 0.5).astype(int)

        # Validation predictions
        y_val_proba = clf.predict_proba(X_val)[:, 1]
        y_val_pred = (y_val_proba > 0.5).astype(int)

        # Metrics
        results.update(evaluate_binary(y_test, y_test_proba, y_test_pred, "test_"))
        results.update(evaluate_binary(y_val, y_val_proba, y_val_pred, "val_"))
        results.update(majority_baseline_binary(y_test, "test_"))

        # Feature importance
        if hasattr(clf, 'coef_'):
            coef_df = pd.DataFrame({
                'feature': valid_features,
                'coefficient': clf.coef_[0]
            }).sort_values('coefficient', key=abs, ascending=False)
            results['top_features'] = coef_df.head(15).to_dict('records')

        logging.info("  Test ROC-AUC: %.4f (baseline: 0.5000)", results['test_roc_auc'])
        logging.info("  Test Log Loss: %.4f (baseline: %.4f)", results['test_log_loss'], results['test_baseline_log_loss'])
        logging.info("  Test Brier: %.4f (baseline: %.4f)", results['test_brier_score'], results['test_baseline_brier'])
        logging.info("  Val ROC-AUC: %.4f", results['val_roc_auc'])

    elif config["task_type"] == "multiclass":
        # 1X2 three-class
        target_col = config["target_col"]
        y_train = df.loc[train_indices, target_col].values
        y_val = df.loc[val_indices, target_col].values
        y_test = df.loc[test_indices, target_col].values

        # Train Multinomial LogisticRegression (multinomial is default for lbfgs)
        clf = LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced",
            solver="lbfgs"
        )
        clf.fit(X_train, y_train)

        # Test predictions
        y_test_proba = clf.predict_proba(X_test)
        y_test_pred = clf.predict(X_test)

        # Validation predictions
        y_val_proba = clf.predict_proba(X_val)
        y_val_pred = clf.predict(X_val)

        # Metrics
        results.update(evaluate_multiclass(y_test, y_test_proba, y_test_pred, "test_"))
        results.update(evaluate_multiclass(y_val, y_val_proba, y_val_pred, "val_"))
        results.update(majority_baseline_multiclass(y_test, "test_"))

        logging.info("  Test Accuracy: %.4f (baseline: %.4f)", results['test_accuracy'], results['test_baseline_accuracy'])
        logging.info("  Test Macro F1: %.4f", results['test_macro_f1'])
        logging.info("  Test Log Loss: %.4f (baseline: %.4f)", results['test_log_loss'], results['test_baseline_log_loss'])
        logging.info("  Val Accuracy: %.4f", results['val_accuracy'])

    elif config["task_type"] == "binary_multi":
        # Asian Handicap - multiple binary targets
        ah_results = {}

        for line in config["ah_lines"]:
            # Consistent line string formatting for column names and metric prefixes
            line_str = f"{line:.1f}".replace(".", "_").replace("-", "m")
            col_name = f"label_ah_{line_str}"
            y_train = df.loc[train_indices, col_name].values
            y_val = df.loc[val_indices, col_name].values
            y_test = df.loc[test_indices, col_name].values

            # Train LogisticRegression
            clf = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
            clf.fit(X_train, y_train)

            # Test predictions
            y_test_proba = clf.predict_proba(X_test)[:, 1]
            y_test_pred = (y_test_proba > 0.5).astype(int)

            # Validation predictions
            y_val_proba = clf.predict_proba(X_val)[:, 1]
            y_val_pred = (y_val_proba > 0.5).astype(int)

            # Metrics - use consistent line_str for prefix
            prefix_test = f"test_ah_{line_str}_"
            prefix_val = f"val_ah_{line_str}_"
            line_results = evaluate_binary(y_test, y_test_proba, y_test_pred, prefix_test)
            line_results.update(evaluate_binary(y_val, y_val_proba, y_val_pred, prefix_val))
            line_results.update(majority_baseline_binary(y_test, prefix_test))

            # Poisson baseline
            poisson_results = poisson_goal_diff_baseline(df, train_indices, test_indices, line)
            line_results.update(poisson_results)

            ah_results[f"line_{line}"] = line_results

            logging.info("  AH %.1f: Test AUC=%.4f, Val AUC=%.4f, Poisson AUC=%.4f",
                       line, line_results[f'test_ah_{line_str}_roc_auc'],
                       line_results[f'val_ah_{line_str}_roc_auc'],
                       line_results.get('poisson_roc_auc', np.nan))

        results["ah_lines"] = ah_results

    # Validation consistency check
    if config["task_type"] == "binary":
        diff = results['test_roc_auc'] - results['val_roc_auc']
        results['val_test_auc_diff'] = diff
        results['val_test_consistency'] = "OK" if abs(diff) < 0.05 else "DIVERGENCE"
        logging.info("  Val/Test AUC diff: %.4f [%s]", diff, results['val_test_consistency'])
    elif config["task_type"] == "multiclass":
        diff = results['test_accuracy'] - results['val_accuracy']
        results['val_test_acc_diff'] = diff
        results['val_test_consistency'] = "OK" if abs(diff) < 0.05 else "DIVERGENCE"
        logging.info("  Val/Test Acc diff: %.4f [%s]", diff, results['val_test_consistency'])
    elif config["task_type"] == "binary_multi":
        for line in config["ah_lines"]:
            line_res = ah_results[f"line_{line}"]
            # Use consistent line_str formatting
            line_str = f"{line:.1f}".replace(".", "_").replace("-", "m")
            diff = line_res[f'test_ah_{line_str}_roc_auc'] - line_res[f'val_ah_{line_str}_roc_auc']
            line_res[f'val_test_auc_diff'] = diff
            line_res['val_test_consistency'] = "OK" if abs(diff) < 0.05 else "DIVERGENCE"

    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-market baseline evaluation")
    parser.add_argument("--market-dir", default="data/processed/market_datasets")
    parser.add_argument("--output", default="data/processed/market_baseline_evaluation.csv")
    parser.add_argument("--markets", nargs="+", choices=list(MARKET_CONFIGS.keys()),
                       default=list(MARKET_CONFIGS.keys()))
    args = parser.parse_args()

    market_dir = Path(args.market_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = []

    for market_key in args.markets:
        market_path = market_dir / market_key
        if not market_path.exists():
            logging.warning("Market directory not found: %s", market_path)
            continue

        try:
            result = evaluate_market(market_key, market_path, output_path.parent)
            all_results.append(result)
        except Exception as e:
            logging.error("Failed to evaluate %s: %s", market_key, e, exc_info=True)

    # Save summary
    summary_rows = []
    for r in all_results:
        base_row = {
            "market_key": r["market_key"],
            "market_name": r["market_name"],
            "task_type": r["task_type"],
            "n_train": r["n_train"],
            "n_val": r["n_val"],
            "n_test": r["n_test"],
            "n_features": r["n_features_valid"],
        }

        if r["task_type"] == "binary":
            base_row.update({
                "test_roc_auc": r.get("test_roc_auc"),
                "test_log_loss": r.get("test_log_loss"),
                "test_brier": r.get("test_brier_score"),
                "test_accuracy": r.get("test_accuracy"),
                "val_roc_auc": r.get("val_roc_auc"),
                "val_test_diff": r.get("val_test_auc_diff"),
                "consistency": r.get("val_test_consistency"),
            })
        elif r["task_type"] == "multiclass":
            base_row.update({
                "test_accuracy": r.get("test_accuracy"),
                "test_macro_f1": r.get("test_macro_f1"),
                "test_log_loss": r.get("test_log_loss"),
                "val_accuracy": r.get("val_accuracy"),
                "val_test_diff": r.get("val_test_acc_diff"),
                "consistency": r.get("val_test_consistency"),
            })
        elif r["task_type"] == "binary_multi":
            for line, line_res in r["ah_lines"].items():
                line_row = base_row.copy()
                line_row.update({
                    "handicap_line": line.replace("line_", ""),
                    "test_roc_auc": line_res.get(f"test_{line}_roc_auc"),
                    "test_log_loss": line_res.get(f"test_{line}_log_loss"),
                    "test_brier": line_res.get(f"test_{line}_brier_score"),
                    "test_accuracy": line_res.get(f"test_{line}_accuracy"),
                    "val_roc_auc": line_res.get(f"val_{line}_roc_auc"),
                    "val_test_diff": line_res.get(f"val_test_auc_diff"),
                    "consistency": line_res.get("val_test_consistency"),
                    "poisson_roc_auc": line_res.get("poisson_roc_auc"),
                })
                summary_rows.append(line_row)
            continue

        summary_rows.append(base_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_path, index=False)
    logging.info("\nSummary saved to %s", output_path)

    # Print summary table
    print(f"\n{'='*100}")
    print("MULTI-MARKET BASELINE SUMMARY")
    print(f"{'='*100}")

    if r["task_type"] in ("binary", "multiclass"):
        print(f"{'Market':<25} {'Task':<12} {'Test AUC/Acc':>12} {'Val AUC/Acc':>12} {'Diff':>8} {'Consistency':>12}")
        print(f"{'-'*100}")
        for r in all_results:
            if r["task_type"] == "binary":
                print(f"{r['market_key']:<25} {r['task_type']:<12} {r.get('test_roc_auc', 0):>12.4f} {r.get('val_roc_auc', 0):>12.4f} {r.get('val_test_auc_diff', 0):>+8.4f} {r.get('val_test_consistency', 'N/A'):>12}")
            elif r["task_type"] == "multiclass":
                print(f"{r['market_key']:<25} {r['task_type']:<12} {r.get('test_accuracy', 0):>12.4f} {r.get('val_accuracy', 0):>12.4f} {r.get('val_test_acc_diff', 0):>+8.4f} {r.get('val_test_consistency', 'N/A'):>12}")

    if any(r["task_type"] == "binary_multi" for r in all_results):
        print(f"\n{'Market':<25} {'Line':<8} {'Test AUC':>10} {'Val AUC':>10} {'Poisson':>10} {'Diff':>8} {'Consistency':>12}")
        print(f"{'-'*100}")
        for r in all_results:
            if r["task_type"] == "binary_multi":
                for line, line_res in r["ah_lines"].items():
                    line_val = line.replace("line_", "")
                    line_str = f"{float(line_val):.1f}".replace(".", "_").replace("-", "m")
                    test_key = f"test_ah_{line_str}_roc_auc"
                    val_key = f"val_ah_{line_str}_roc_auc"
                    print(f"{r['market_key']:<25} {line_val:<8} {line_res.get(test_key, 0):>10.4f} {line_res.get(val_key, 0):>10.4f} {line_res.get('poisson_roc_auc', 0):>10.4f} {line_res.get(f'val_test_auc_diff', 0):>+8.4f} {line_res.get('val_test_consistency', 'N/A'):>12}")

    return 0


if __name__ == "__main__":
    sys.exit(main())