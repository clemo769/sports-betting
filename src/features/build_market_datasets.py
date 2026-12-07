"""Generate market-specific research datasets from the expanded FDCO retrospective dataset.

This script creates filtered views of the base dataset with market-specific target columns
and identical chronological splits (324/69/70 event groups) for fair comparison across markets.
"""
import argparse
import logging
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.market_identity import ASIAN_HANDICAP_FULL_TIME_LINES, MarketDefinition, get_market_definition
from src.market_contracts import get_dataset_market_contracts

sys.path.insert(0, 'src')
from features.feature_builder import _event_groups, _sort_for_output

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Market configurations
MARKET_CONFIGS: dict[str, dict[str, Any]] = {
    "market_1_ou_25": {
        "name": "OVER_UNDER_GOALS_FULL_TIME_2_5",
        "target_col": "label_ou_25",
        "target_derivation": "home_goals + away_goals >= 3",
        "required_source_cols": ["home_goals", "away_goals"],
        "description": "Over/Under 2.5 goals full time",
    },
    "market_2_1x2": {
        "name": "MATCH_RESULT_FULL_TIME",
        "target_col": "label_1x2",
        "target_derivation": "explicit mapping: home win=0, draw=1, away win=2",
        "required_source_cols": ["home_goals", "away_goals"],
        "description": "Match result (1X2) full time",
    },
    "market_3_btts": {
        "name": "BOTH_TEAMS_TO_SCORE",
        "target_col": "label_btts",
        "target_derivation": "(home_goals > 0) & (away_goals > 0)",
        "required_source_cols": ["home_goals", "away_goals"],
        "description": "Both teams to score",
    },
    "market_4_ht_ou_15": {
        "name": "OVER_UNDER_GOALS_HALF_TIME_1_5",
        "target_col": "label_ht_ou_15",
        "target_derivation": "HTHG + HTAG >= 2",
        "required_source_cols": ["HTHG", "HTAG"],
        "description": "Over/Under 1.5 goals half time",
    },
    "market_5_ah": {
        "name": "ASIAN_HANDICAP_FULL_TIME",
        "target_col": "label_ah_0_0",  # Primary line, others added as additional columns
        "target_derivation": "Multiple lines: home_goals + H > away_goals",
        "required_source_cols": ["home_goals", "away_goals"],
        "description": "Asian handicap full time (multiple lines)",
        "ah_lines": list(ASIAN_HANDICAP_FULL_TIME_LINES),
    },
    # Required Phase 5 markets (from PHASE_5_MARKETS)
    "market_4_corners_ou_85": {
        "name": "OVER_UNDER_CORNERS",
        "target_col": "label_corners_ou_85",
        "target_derivation": "HC + AC >= 9",
        "required_source_cols": ["HC", "AC"],
        "description": "Over/Under 8.5 corners full time",
        "line": 8.5,
    },
    "market_5_corners_ou_95": {
        "name": "OVER_UNDER_CORNERS",
        "target_col": "label_corners_ou_95",
        "target_derivation": "HC + AC >= 10",
        "required_source_cols": ["HC", "AC"],
        "description": "Over/Under 9.5 corners full time",
        "line": 9.5,
    },
    "market_6_cards_unweighted_ou_35": {
        "name": "OVER_UNDER_CARDS_UNWEIGHTED",
        "target_col": "label_cards_unweighted_ou_35",
        "target_derivation": "(HY + AY + HR + AR) >= 4",
        "required_source_cols": ["HY", "AY", "HR", "AR"],
        "description": "Over/Under 3.5 cards full time (unweighted: yellow=1, red=1)",
        "line": 3.5,
    },
    "market_7_cards_weighted_ou_35": {
        "name": "OVER_UNDER_CARDS_WEIGHTED",
        "target_col": "label_cards_weighted_ou_35",
        "target_derivation": "(HY + AY) + 2*(HR + AR) >= 4",
        "required_source_cols": ["HY", "AY", "HR", "AR"],
        "description": "Over/Under 3.5 cards full time (weighted: yellow=1, red=2)",
        "line": 3.5,
    },
}


def market_target_identities(market_key: str) -> dict[str, dict[str, Any]]:
    """Resolve each generated target to its registered, line-specific identity."""
    config = MARKET_CONFIGS[market_key]
    contracts = get_dataset_market_contracts(market_key)
    if market_key == "market_5_ah":
        definitions = {
            f"label_ah_{float(contract.definition.variant_parameters['line']):.1f}".replace(".", "_").replace("-", "m"):
                contract.definition
            for contract in contracts
        }
        if set(definitions) != {
            f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m")
            for line in config["ah_lines"]
        }:
            raise ValueError(f"{market_key} target lines do not match the canonical market contracts")
    else:
        definitions = {config["target_col"]: contracts[0].definition}
    for definition in definitions.values():
        if definition.market_code != config["name"]:
            raise ValueError(f"{market_key} target market code does not match the registry")
        if "line" in config and definition.variant_parameters.get("line") != config["line"]:
            raise ValueError(f"{market_key} target line does not match the registry")
    if config["target_col"] not in definitions:
        raise ValueError(f"{market_key} primary target has no registered market identity")
    return {
        target: {
            "identity": definition.canonical_identity(),
            "identity_sha256": definition.identity_sha256,
        }
        for target, definition in definitions.items()
    }


def load_base_dataset(input_path: Path) -> pd.DataFrame:
    """Load and sort the base FDCO expanded dataset."""
    logging.info("Loading dataset from %s", input_path)
    df = pd.read_parquet(input_path)

    # Sort chronologically
    df = df.sort_values(["match_date_utc", "match_id"], kind="mergesort").reset_index(drop=True)
    logging.info("Dataset shape: %s", df.shape)
    logging.info("Date range: %s to %s", df["match_date_utc"].min(), df["match_date_utc"].max())

    return df


def get_chronological_splits(df: pd.DataFrame) -> tuple[list, list, list, list]:
    """Get identical chronological splits for all markets using event groups."""
    event_groups = list(_event_groups(df))
    n_groups = len(event_groups)
    train_n_groups = int(0.7 * n_groups)
    val_n_groups = int(0.85 * n_groups)

    train_indices = [idx for group in event_groups[:train_n_groups] for idx in group]
    val_indices = [idx for group in event_groups[train_n_groups:val_n_groups] for idx in group]
    test_indices = [idx for group in event_groups[val_n_groups:] for idx in group]

    logging.info(
        "Event groups: %d, Train: %d, Val: %d, Test: %d",
        n_groups,
        train_n_groups,
        val_n_groups - train_n_groups,
        n_groups - val_n_groups,
    )
    logging.info(f"Train samples: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")

    return event_groups, train_indices, val_indices, test_indices


def add_market_targets(df: pd.DataFrame, market_key: str) -> pd.DataFrame:
    """Add market-specific target columns to the dataset."""
    config = MARKET_CONFIGS[market_key]
    df = df.copy()
    required_source_cols = config["required_source_cols"]
    missing_columns = set(required_source_cols) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{market_key} is missing required source columns: {', '.join(sorted(missing_columns))}"
        )
    non_numeric_columns = []
    for column in required_source_cols:
        converted = pd.to_numeric(df[column], errors="coerce")
        if (df[column].notna() & converted.isna()).any():
            non_numeric_columns.append(column)
        else:
            df[column] = converted
    if non_numeric_columns:
        raise TypeError(
            f"{market_key} source columns must be numeric: {', '.join(non_numeric_columns)}"
        )

    def make_target(outcome: pd.Series) -> pd.Series:
        valid = df[required_source_cols].notna().all(axis=1)
        target = pd.Series(pd.NA, index=df.index, dtype="Int8")
        target.loc[valid] = outcome.loc[valid].astype("int8")
        return target

    if market_key == "market_1_ou_25":
        # O/U 2.5 - binary: 1 if total goals >= 3
        df["label_ou_25"] = make_target(
            df["home_goals"] + df["away_goals"] >= 3
        )

    elif market_key == "market_2_1x2":
        # 1X2 - three class: 0=Home, 1=Draw, 2=Away
        valid = df[required_source_cols].notna().all(axis=1)
        target = pd.Series(pd.NA, index=df.index, dtype="Int8")
        home_goals = df.loc[valid, "home_goals"]
        away_goals = df.loc[valid, "away_goals"]
        target.loc[valid] = np.select(
            [home_goals > away_goals, home_goals == away_goals],
            [0, 1],
            default=2,
        ).astype("int8")
        df["label_1x2"] = target

    elif market_key == "market_3_btts":
        # BTTS - binary: 1 if both teams score
        df["label_btts"] = make_target(
            (df["home_goals"] > 0) & (df["away_goals"] > 0)
        )

    elif market_key == "market_4_ht_ou_15":
        # HT O/U 1.5 - binary: 1 if HT total goals >= 2
        df["label_ht_ou_15"] = make_target(df["HTHG"] + df["HTAG"] >= 2)

    elif market_key == "market_5_ah":
        # Asian Handicap - 0=loss, 1=win, 2=push
        for line in config["ah_lines"]:
            col_name = f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m")
            margin = df["home_goals"] + line - df["away_goals"]
            outcome = pd.Series(0, index=df.index, dtype="int8")
            outcome.loc[margin > 0] = 1
            outcome.loc[margin == 0] = 2
            df[col_name] = make_target(outcome)

        # Also add goal difference for potential Poisson modeling
        df["goal_diff"] = df["home_goals"] - df["away_goals"]

    elif market_key == "market_4_corners_ou_85":
        # O/U 8.5 corners - binary: 1 if total corners >= 9
        df["label_corners_ou_85"] = make_target(df["HC"] + df["AC"] >= 9)

    elif market_key == "market_5_corners_ou_95":
        # O/U 9.5 corners - binary: 1 if total corners >= 10
        df["label_corners_ou_95"] = make_target(df["HC"] + df["AC"] >= 10)

    elif market_key == "market_6_cards_unweighted_ou_35":
        # O/U 3.5 cards (unweighted) - binary: 1 if total cards >= 4
        df["label_cards_unweighted_ou_35"] = make_target(
            df["HY"] + df["AY"] + df["HR"] + df["AR"] >= 4
        )

    elif market_key == "market_7_cards_weighted_ou_35":
        # O/U 3.5 cards (weighted: yellow=1, red=2) - binary: 1 if weighted total >= 4
        df["label_cards_weighted_ou_35"] = make_target(
            (df["HY"] + df["AY"]) + 2 * (df["HR"] + df["AR"]) >= 4
        )

    return df


def get_feature_columns(df: pd.DataFrame, market_key: str) -> list[str]:
    """Get feature columns excluding market-specific targets and metadata."""
    # Base exclusion columns (metadata + current-match stats that would leak)
    exclude_cols = {
        "match_id", "match_date_utc", "home_team", "away_team",
        "home_goals", "away_goals", "season", "total_goals",
        "label_ou_25", "label_value", "match_date_str", "match_key",
        "FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST",
        "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
        "fthg", "ftag", "hthg", "htag", "hs", "as", "hst", "ast",
        "hc", "ac", "hf", "af", "hy", "ay", "hr", "ar",
        "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5",
        "goal_diff",  # derived from current match
    }

    # Targets from other markets may already exist in the source dataset.
    feature_cols = []
    for column in df.columns:
        normalized = column.lower()
        is_metadata = (
            normalized in {
                "source", "source_id", "source_record_id", "source_revision",
                "result_observation_id", "event_id", "event_time", "event_timestamp",
                "kickoff_time", "ftr", "htr", "result", "status", "id",
            }
            or "match_id" in normalized
            or normalized.endswith(("_id", "_key"))
            or "event_time" in normalized
            or normalized.endswith(("_at", "_utc", "_timestamp", "_datetime", "_date"))
            or "result" in normalized
            or "post_match" in normalized
        )
        if (
            column not in exclude_cols
            and not normalized.startswith(("label", "target"))
            and not is_metadata
            and is_numeric_dtype(df[column].dtype)
        ):
            feature_cols.append(column)

    return feature_cols


def generate_coverage_report(df: pd.DataFrame, feature_cols: list[str], train_indices: list[int], output_path: Path) -> pd.DataFrame:
    """Generate per-feature missingness report."""
    X_all = df[feature_cols].to_numpy(dtype=float, na_value=np.nan)
    train_values = df.loc[train_indices, feature_cols].to_numpy(dtype=float, na_value=np.nan)

    coverage_df = pd.DataFrame({
        "feature": feature_cols,
        "coverage_overall": (~np.isnan(X_all)).mean(axis=0),
        "coverage_train": (~np.isnan(train_values)).mean(axis=0),
        "n_missing_overall": np.isnan(X_all).sum(axis=0),
        "n_missing_train": np.isnan(train_values).sum(axis=0),
    })

    coverage_df.to_csv(output_path, index=False)
    logging.info("Coverage report saved to %s", output_path)

    return coverage_df


def generate_target_distribution(
    df: pd.DataFrame,
    market_key: str,
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    output_path: Path,
) -> pd.DataFrame:
    """Report full-dataset and split target counts without treating missing targets as negatives."""
    config = MARKET_CONFIGS[market_key]
    target_col = config["target_col"]
    split_indices = [
        ("full", list(df.index)),
        ("train", train_indices),
        ("val", val_indices),
        ("test", test_indices),
    ]
    target_columns = []
    if market_key == "market_5_ah":
        for line in config["ah_lines"]:
            target_columns.append(
                (f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m"), line)
            )
    else:
        target_columns.append((target_col, None))

    rows = []
    for column, line in target_columns:
        for split_name, indices in split_indices:
            target = df.loc[indices, column].dropna().astype(int)
            base_row = {
                "market": market_key,
                "target": column,
                "handicap_line": line,
                "split": split_name,
                "n_rows": len(indices),
                "n_eligible": len(target),
                "n_missing_targets": len(indices) - len(target),
            }
            if market_key == "market_2_1x2":
                classes = [(0, "Home"), (1, "Draw"), (2, "Away")]
            elif market_key == "market_5_ah":
                classes = [(0, "Loss"), (1, "Win"), (2, "Push")]
            else:
                classes = None

            if classes is not None:
                for cls, class_name in classes:
                    class_count = int((target == cls).sum())
                    rows.append({
                        **base_row,
                        "class": cls,
                        "class_name": class_name,
                        "n_samples": len(target),
                        "class_count": class_count,
                        "class_rate": class_count / len(target) if len(target) else np.nan,
                    })
            else:
                positive_count = int((target == 1).sum())
                negative_count = int((target == 0).sum())
                rows.append({
                    **base_row,
                    "positive_count": positive_count,
                    "negative_count": negative_count,
                    "positive_rate": positive_count / len(target) if len(target) else np.nan,
                    "negative_rate": negative_count / len(target) if len(target) else np.nan,
                })

    dist_df = pd.DataFrame(rows)

    dist_df.to_csv(output_path, index=False)
    logging.info("Target distribution saved to %s", output_path)

    return dist_df


def generate_splits_json(
    df: pd.DataFrame,
    market_key: str,
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    event_groups: list,
    output_path: Path,
) -> dict:
    """Persist eligible indices and explain target/time exclusions for each chronological split."""
    config = MARKET_CONFIGS[market_key]
    target_col = config["target_col"]
    valid_time = pd.to_datetime(df["match_date_utc"], errors="coerce").notna()
    valid_target = df[target_col].notna()
    eligible = valid_target & valid_time

    source_missing = df[config["required_source_cols"]].isna()
    exclusion_reasons = {}
    excluded_observations = []
    for index in df.index:
        missing_sources = source_missing.columns[source_missing.loc[index]].tolist()
        reasons = []
        if missing_sources:
            reasons.append(f"missing_source_statistics:{','.join(missing_sources)}")
        if not valid_time.loc[index]:
            reasons.append("missing_event_time")
        if reasons:
            reason_key = ";".join(reasons)
            exclusion_reasons[reason_key] = exclusion_reasons.get(reason_key, 0) + 1
            excluded_observations.append({
                "sample_index": int(index),
                "reasons": reasons,
            })

    splits = {
        "market_identity_by_target": market_target_identities(market_key),
        "train": {},
        "val": {},
        "test": {},
        "dataset_summary": {
            "n_input_observations": int(len(df)),
            "n_eligible_observations": int(eligible.sum()),
            "n_valid_targets": int(valid_target.sum()),
            "n_missing_targets": int((~valid_target).sum()),
            "n_excluded_observations": int((~eligible).sum()),
            "exclusion_reason_counts": exclusion_reasons,
            "excluded_observations": excluded_observations,
        },
        "total_event_groups": len(event_groups),
        "split_method": "chronological_event_groups_70_15_15",
        "description": (
            "Identical chronological event-group boundaries for all markets using "
            "_event_groups(); sample_indices include only rows with valid targets."
        ),
    }
    group_ranges = [
        ("train", 0, int(0.7 * len(event_groups)), train_indices),
        ("val", int(0.7 * len(event_groups)), int(0.85 * len(event_groups)), val_indices),
        ("test", int(0.85 * len(event_groups)), len(event_groups), test_indices),
    ]
    for name, start, end, indices in group_ranges:
        eligible_indices = [index for index in indices if bool(eligible.loc[index])]
        excluded_indices = [index for index in indices if not bool(eligible.loc[index])]
        eligible_group_indices = [
            group_index
            for group_index, group in enumerate(event_groups[start:end], start=start)
            if any(bool(eligible.loc[index]) for index in group)
        ]
        splits[name] = {
            "event_group_indices": list(range(start, end)),
            "sample_indices": eligible_indices,
            "excluded_sample_indices": excluded_indices,
            "n_event_groups": end - start,
            "n_eligible_event_groups": len(eligible_group_indices),
            "n_input_observations": len(indices),
            "n_samples": len(eligible_indices),
            "n_valid_targets": len(eligible_indices),
            "n_missing_targets": sum(not bool(valid_target.loc[index]) for index in indices),
            "n_excluded_observations": len(excluded_indices),
        }

    with open(output_path, "w") as f:
        json.dump(splits, f, indent=2)
    logging.info("Splits JSON saved to %s", output_path)

    return splits


def process_market(df: pd.DataFrame, market_key: str, base_output_dir: Path,
                   train_indices: list[int], val_indices: list[int], test_indices: list[int],
                   event_groups: list) -> dict:
    """Process a single market: add targets, save features, generate reports."""
    config = MARKET_CONFIGS[market_key]
    market_target_identities(market_key)
    output_dir = base_output_dir / market_key
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("=" * 60)
    logging.info("Processing market: %s (%s)", market_key, config["name"])
    logging.info("=" * 60)

    # Remove inherited target columns so artifacts contain only their own target.
    df_market = add_market_targets(df, market_key)
    market_target_columns = {config["target_col"]}
    if market_key == "market_5_ah":
        market_target_columns.update(
            f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m")
            for line in config["ah_lines"]
        )
    stale_target_columns = [
        column for column in df_market.columns
        if (column.startswith(("label_", "target_")) or column == "label_value")
        and column not in market_target_columns
    ]
    if stale_target_columns:
        df_market = df_market.drop(columns=stale_target_columns)

    # Get feature columns (excluding targets and metadata)
    feature_cols = get_feature_columns(df_market, market_key)
    logging.info("Feature columns: %d", len(feature_cols))

    target_col = config["target_col"]
    market_train_indices = [
        index for index in train_indices if pd.notna(df_market.loc[index, target_col])
    ]
    market_val_indices = [
        index for index in val_indices if pd.notna(df_market.loc[index, target_col])
    ]
    market_test_indices = [
        index for index in test_indices if pd.notna(df_market.loc[index, target_col])
    ]

    # Save features.parquet (all features + target)
    features_path = output_dir / "features.parquet"
    df_market.to_parquet(features_path, index=False)
    logging.info("Features saved to %s", features_path)

    # Generate coverage report
    coverage_path = output_dir / "coverage_report.csv"
    generate_coverage_report(df_market, feature_cols, market_train_indices, coverage_path)

    # Generate target distribution
    dist_path = output_dir / "target_distribution.csv"
    generate_target_distribution(
        df_market, market_key, train_indices, val_indices, test_indices, dist_path
    )

    # Generate splits.json
    splits_path = output_dir / "splits.json"
    splits = generate_splits_json(
        df_market,
        market_key,
        train_indices,
        val_indices,
        test_indices,
        event_groups,
        splits_path,
    )

    # Log target distribution summary
    if market_key == "market_5_ah":
        for line in config["ah_lines"]:
            col_name = f"label_ah_{line:.1f}".replace(".", "_").replace("-", "m")
            y_test = (
                df_market.loc[market_test_indices, col_name]
                .dropna()
                .astype(int)
                .values
            )
            outcomes = {value: int((y_test == value).sum()) for value in (0, 1, 2)}
            logging.info(
                "  AH line %.1f: Test loss=%d win=%d push=%d",
                line,
                outcomes[0],
                outcomes[1],
                outcomes[2],
            )
    else:
        target_col = config["target_col"]
        y_train = df_market.loc[market_train_indices, target_col].values
        y_val = df_market.loc[market_val_indices, target_col].values
        y_test = df_market.loc[market_test_indices, target_col].values

        if market_key == "market_2_1x2":
            for cls in [0, 1, 2]:
                logging.info("  Class %d (%s): Train=%.3f Val=%.3f Test=%.3f",
                           cls, {0: "Home", 1: "Draw", 2: "Away"}[cls],
                           (y_train == cls).mean(), (y_val == cls).mean(), (y_test == cls).mean())
        else:
            logging.info("  Target: Train pos=%.3f Val pos=%.3f Test pos=%.3f",
                       y_train.mean(), y_val.mean(), y_test.mean())

    return {
        "market_key": market_key,
        "config": config,
        "n_features": len(feature_cols),
        "n_input_observations": len(df_market),
        "n_eligible_observations": splits["dataset_summary"]["n_eligible_observations"],
        "n_valid_targets": splits["dataset_summary"]["n_valid_targets"],
        "n_missing_targets": splits["dataset_summary"]["n_missing_targets"],
        "split_counts": {
            name: {
                "n_event_groups": splits[name]["n_event_groups"],
                "n_eligible_event_groups": splits[name]["n_eligible_event_groups"],
                "n_samples": splits[name]["n_samples"],
            }
            for name in ("train", "val", "test")
        },
        "features_path": str(features_path),
        "coverage_path": str(coverage_path),
        "dist_path": str(dist_path),
        "splits_path": str(splits_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate market-specific research datasets")
    parser.add_argument("--input", default="data/processed/retrospective_research_dataset_fdco_expanded.parquet")
    parser.add_argument("--output-dir", default="data/processed/market_datasets")
    parser.add_argument("--markets", nargs="+", choices=list(MARKET_CONFIGS.keys()),
                       default=list(MARKET_CONFIGS.keys()))
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        logging.error("Input file not found: %s", input_path)
        return 1

    # Load base dataset
    df = load_base_dataset(input_path)

    # Get identical chronological splits for all markets
    event_groups, train_indices, val_indices, test_indices = get_chronological_splits(df)

    # Process each market
    results = []
    for market_key in args.markets:
        result = process_market(
            df,
            market_key,
            output_dir,
            train_indices,
            val_indices,
            test_indices,
            event_groups,
        )
        results.append(result)

    # Summary
    logging.info("\n" + "=" * 60)
    logging.info("SUMMARY")
    logging.info("=" * 60)
    for r in results:
        logging.info(
            "  %s: %d eligible of %d observations, %d features -> %s",
            r["market_key"],
            r["n_eligible_observations"],
            r["n_input_observations"],
            r["n_features"],
            r["features_path"],
        )

    logging.info("\nAll market datasets generated in %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())