"""Chronological retrospective benchmarks for the required soccer markets."""

import argparse
import hashlib
import importlib.metadata
import io
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_market_datasets import MARKET_CONFIGS, get_feature_columns
from src.market_identity import get_market_definition
from src.models.artifact_storage import sha256_file, write_immutable_bytes


REQUIRED_MARKETS = (
    "market_1_ou_25",
    "market_2_1x2",
    "market_3_btts",
    "market_4_corners_ou_85",
    "market_5_corners_ou_95",
    "market_6_cards_unweighted_ou_35",
    "market_7_cards_weighted_ou_35",
)
RANDOM_SEED = 42
FEATURE_SET_VERSION = "retrospective-fdco-features-v2"
BENCHMARK_VERSION = "market-benchmark-v2"
TRAINING_FREQUENCY_CANDIDATE = "training_frequency_baseline"
VALIDATION_CANDIDATE_ORDER = (
    TRAINING_FREQUENCY_CANDIDATE,
    "logistic_regression",
    "random_forest",
)
CLASS_LABELS: dict[str, dict[int, str]] = {
    "market_2_1x2": {0: "Home", 1: "Draw", 2: "Away"},
}


TARGET_DEFINITIONS: dict[str, dict[str, Any]] = {
    "market_1_ou_25": {"positive_class": "over", "rule": "home_goals + away_goals >= 3"},
    "market_2_1x2": {"classes": {"0": "home", "1": "draw", "2": "away"}},
    "market_3_btts": {"positive_class": "yes", "rule": "home_goals >= 1 and away_goals >= 1"},
    "market_4_corners_ou_85": {"positive_class": "over", "rule": "HC + AC >= 9"},
    "market_5_corners_ou_95": {"positive_class": "over", "rule": "HC + AC >= 10"},
    "market_6_cards_unweighted_ou_35": {
        "positive_class": "over",
        "rule": "HY + AY + HR + AR >= 4",
    },
    "market_7_cards_weighted_ou_35": {
        "positive_class": "over",
        "rule": "HY + AY + 2 * (HR + AR) >= 4",
    },
}
METRIC_CLASSES: dict[str, tuple[int, ...]] = {
    "binary": (0, 1),
    "multiclass": (0, 1, 2),
}
FORBIDDEN_EXACT_FEATURES = {
    "match_id", "match_date_utc", "home_team", "away_team", "season",
    "total_goals", "goal_diff", "home_goals", "away_goals",
    "fthg", "ftag", "hthg", "htag", "hs", "as", "hst", "ast",
    "hc", "ac", "hf", "af", "hy", "ay", "hr", "ar",
    "b365h", "b365d", "b365a", "b365>2.5", "b365<2.5",
}
FORBIDDEN_FEATURE_PATTERN = re.compile(
    r"(^label|^target|match_id|event_time|result|post_match|"
    r"(^|_)(b365h|b365d|b365a)(_|$))",
    re.IGNORECASE,
)
FDCO_STAT_NAMES = {
    "hs": "shots for the team",
    "hst": "shots on target for the team",
    "hc": "corners for the team",
    "hf": "fouls committed by the team",
    "hy": "yellow cards for the team",
    "hr": "red cards for the team",
    "as": "shots for the team",
    "ast": "shots on target for the team",
    "ac": "corners for the team",
    "af": "fouls committed by the team",
    "ay": "yellow cards for the team",
    "ar": "red cards for the team",
}
FDCO_STAT_PATTERN = re.compile(r"^(home|away)_(hs|hst|hc|hf|hy|hr|as|ast|ac|af|ay|ar)_avg_(3|5|10)$")

LEGACY_FEATURES = {"home_elo", "away_elo", "home_form_last3", "away_form_last3"}
CODE_IDENTITY_FILES = (
    "src/features/benchmark_market_models.py",
    "src/features/build_fdco_features.py",
    "src/features/build_market_datasets.py",
    "src/features/feature_builder.py",
    "src/features/feature_metadata.py",
    "src/features/temporal_contract.py",
    "src/market_identity.py",
    "src/models/artifact_storage.py",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _code_lineage(repository_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=repository_root,
        capture_output=True,
        text=True,
        check=False,
    )
    source_hashes: dict[str, str] = {}
    digest = hashlib.sha256()
    for relative_path in CODE_IDENTITY_FILES:
        path = repository_root / relative_path
        if not path.is_file():
            continue
        content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        source_hashes[relative_path] = content_hash
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(content_hash))
    return {
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "source_files": source_hashes,
        "source_files_sha256": digest.hexdigest(),
    }


def _runtime_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("scikit-learn", "pandas", "numpy", "joblib", "pyarrow"):
        versions[package] = importlib.metadata.version(package)
    return versions


def is_forbidden_feature(feature: str) -> bool:
    """Reject identifiers, targets, current-match results and post-match metadata."""
    normalized = feature.lower()
    return (
        normalized in FORBIDDEN_EXACT_FEATURES
        or normalized.endswith(("_id", "_key", "_at", "_utc", "_timestamp", "_datetime", "_date"))
        or FORBIDDEN_FEATURE_PATTERN.search(normalized) is not None
    )


def validate_feature_columns(
    dataset: pd.DataFrame,
    feature_names: list[str],
    target_column: str,
) -> None:
    """Ensure the selected numeric feature set contains no protected columns."""
    if not feature_names or len(feature_names) != len(set(feature_names)):
        raise ValueError("feature list must contain unique columns")
    missing = [name for name in feature_names if name not in dataset.columns]
    if missing:
        raise ValueError(f"feature columns are missing from the dataset: {missing}")
    forbidden = [name for name in feature_names if is_forbidden_feature(name)]
    if forbidden:
        raise ValueError(f"feature list contains leakage or metadata columns: {forbidden}")
    if target_column in feature_names:
        raise ValueError("target column cannot be used as a feature")
    non_numeric = [name for name in feature_names if not pd.api.types.is_numeric_dtype(dataset[name])]
    if non_numeric:
        raise TypeError(f"feature columns must be numeric: {non_numeric}")


def _feature_source_and_meaning(name: str) -> tuple[str, str, str]:
    if name in {"home_elo", "away_elo"}:
        side = "home" if name.startswith("home_") else "away"
        return (
            "data/processed/legacy_features.parquet; original producer and source-row lineage unavailable",
            f"Stored {side}-team Elo-like rating; the original rating parameters and historical input lineage are not recorded.",
            "The current compute_elo_series implementation does not reproduce the stored ratings from the retrospective input; the stored calculation's event-time contract is unverified.",
        )
    if name in {"home_form_last3", "away_form_last3"}:
        side = "home" if name.startswith("home_") else "away"
        return (
            "data/processed/legacy_features.parquet; original source-row lineage unavailable",
            f"Mean 3/1/0 points per match over the {side} team's last three completed matches.",
            "The current compute_form_series uses prior event-time groups, but the stored feature's full values and missingness are not reproduced from the retrospective rows.",
        )
    stat_match = FDCO_STAT_PATTERN.fullmatch(name)
    if stat_match:
        side, stat_code, lookback = stat_match.groups()
        historical_venue = "home-side" if stat_code.startswith("h") else "away-side"
        return (
            "src/features/build_fdco_features.py:compute_fdco_match_stats; "
            "data/processed/retrospective_research_dataset_fdco.parquet "
            "(football-data.co.uk statistics)",
            f"Mean {FDCO_STAT_NAMES[stat_code]} over the team's previous {lookback} matches when represented by {historical_venue} statistics; current team is {side}.",
            "Uses only matches with event timestamps strictly before the current event group.",
        )
    if "opp_adj_" in name:
        statistic = name.split("opp_adj_", 1)[1]
        return (
            "src/features/build_fdco_features.py:compute_opponent_adjusted_stats; "
            "data/processed/retrospective_research_dataset_fdco.parquet "
            "(football-data.co.uk goals)",
            f"Recent opponent-adjusted {statistic.replace('_', ' ')} over the encoded lookback window.",
            "Uses only matches with event timestamps strictly before the current event group.",
        )
    if "days_since_last_match" in name:
        side = "home" if name.startswith("home_") else "away"
        return (
            "src/features/build_fdco_features.py:compute_rest_days; "
            "data/processed/retrospective_research_dataset_fdco.parquet "
            "(football-data.co.uk match dates)",
            f"Elapsed days since the {side} team's previous match.",
            "Uses only matches with event timestamps strictly before the current event group.",
        )
    if "matches_last_" in name:
        side = "home" if name.startswith("home_") else "away"
        window_match = re.search(r"matches_last_(\d+)_days$", name)
        if window_match is None:
            raise ValueError(f"unrecognized rest-window feature: {name}")
        window = window_match.group(1)
        return (
            "src/features/build_fdco_features.py:compute_rest_days; "
            "data/processed/retrospective_research_dataset_fdco.parquet "
            "(football-data.co.uk match dates)",
            f"Number of previous matches for the {side} team in the last {window} days.",
            "Uses only matches with event timestamps strictly before the current event group.",
        )
    if "goals_for_avg_" in name or "goals_against_avg_" in name or "goal_diff_avg_" in name:
        side = "home" if name.startswith("home_") else "away"
        pieces = name.split("_")
        lookback = pieces[-1]
        stat = " ".join(pieces[1:-1]).replace("goals", "goals")
        venue = ""
        if len(pieces) > 3 and pieces[1] in {"home", "away"}:
            venue = f" while playing {pieces[1]}"
        return (
            "src/features/build_fdco_features.py:compute_team_rolling_stats; "
            "data/processed/retrospective_research_dataset_fdco.parquet "
            "(football-data.co.uk goals)",
            f"Mean {stat} over the {side} team's previous {lookback} matches{venue}.",
            "Uses only matches with event timestamps strictly before the current event group.",
        )
    raise ValueError(f"feature has no registered source/meaning mapping: {name}")


def build_feature_eligibility_report(feature_names: list[str]) -> pd.DataFrame:
    """Assess selected features against provenance and leakage requirements."""
    rows = []
    for name in feature_names:
        source, meaning, temporal_evidence = _feature_source_and_meaning(name)
        excluded_for_leakage = is_forbidden_feature(name)
        rows.append({
            "feature": name,
            "source": source,
            "meaning": meaning,
            "event_time_evidence": temporal_evidence,
            "source_availability_evidence": (
                "The FDCO input has source snapshot hashes and row content, but no verified "
                "source_available_ts, source_published_ts, first_observed_at, or "
                "snapshot_available_at. Event time and ingest time are not availability."
            ),
            "source_revision_evidence": (
                "FDCO row identity is snapshot-scoped; the adapter does not provide a "
                "provider logical match ID or verified cross-snapshot revision ordering."
            ),
            "feature_generation_lineage": (
                "The retrospective Parquet does not embed the feature-generation version "
                "or the contributing source-observation IDs."
            ),
            "feature_traceability": (
                "The retrospective feature Parquet has no source_record_id, source_revision, "
                "or per-feature source-observation references."
            ),
            "historical_cutoff_reconstruction": (
                "Cannot establish that all contributing source observations were available "
                "by a historical prediction cutoff."
            ),
            "availability_evidence": (
                "No verified feature-level source availability is retained in the retrospective "
                "market Parquet. Event time is not availability."
            ),
            "classification": (
                "EXCLUDED_DUE_TO_LEAKAGE"
                if excluded_for_leakage
                else "INSUFFICIENT_PROVENANCE"
            ),
            "eligibility_reason": (
                "Feature name indicates a protected current-match, target, identifier, or "
                "post-match field."
                if excluded_for_leakage
                else "Event-time ordering is available, but historical source availability "
                "and complete source-record traceability are not."
            ),
            "strict_pre_match_eligible": False,
        })
    return pd.DataFrame(rows)


def _feature_groups(feature_names: list[str]) -> dict[str, list[str]]:
    goals_rest = [
        name for name in feature_names
        if any(token in name for token in (
            "goals_for_avg_", "goals_against_avg_", "goal_diff_avg_",
            "days_since_last_match", "matches_last_7_days",
            "matches_last_14_days", "matches_last_21_days",
        ))
    ]
    opponent_adjusted = [name for name in feature_names if "opp_adj_" in name]
    match_stats = [name for name in feature_names if FDCO_STAT_PATTERN.fullmatch(name)]
    legacy = [name for name in feature_names if name in LEGACY_FEATURES]
    return {
        "legacy_elo_form": legacy,
        "fdco_goals_rest": goals_rest,
        "opponent_adjusted": opponent_adjusted,
        "fdco_match_stats": match_stats,
        "goals_rest_plus_opponent_adjusted": list(dict.fromkeys(goals_rest + opponent_adjusted)),
        "goals_rest_plus_match_stats": list(dict.fromkeys(goals_rest + match_stats)),
        "all_retrospective_features": list(feature_names),
    }


def load_chronological_splits(
    dataset: pd.DataFrame,
    split_path: Path,
    target_column: str,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Load exact event-group sample indices and reject overlapping or reordered splits."""
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    sample_indices = {
        name: [int(index) for index in splits[name]["sample_indices"]]
        for name in ("train", "val", "test")
    }
    all_indices = [index for indices in sample_indices.values() for index in indices]
    if len(all_indices) != len(set(all_indices)):
        raise ValueError(f"{split_path} assigns an observation to more than one split")
    if any(index < 0 or index >= len(dataset) for index in all_indices):
        raise ValueError(f"{split_path} contains an out-of-range sample index")
    expected = dataset.index[dataset[target_column].notna()].tolist()
    if sorted(all_indices) != expected:
        raise ValueError(f"{split_path} sample indices do not match valid target rows")
    if any(not sample_indices[name] for name in ("train", "val", "test")):
        raise ValueError(f"{split_path} contains an empty split")

    times = pd.to_datetime(dataset["match_date_utc"], utc=True, errors="coerce")
    if times.isna().any():
        raise ValueError("market dataset has invalid event timestamps")
    group_sets: dict[str, set[pd.Timestamp]] = {
        name: set(times.iloc[np.asarray(indices, dtype=int)].tolist())
        for name, indices in sample_indices.items()
    }
    if (
        group_sets["train"] & group_sets["val"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["val"] & group_sets["test"]
    ):
        raise ValueError("chronological split divides an event-time group")
    if max(group_sets["train"]) >= min(group_sets["val"]):
        raise ValueError("validation observations do not follow training observations")
    if max(group_sets["val"]) >= min(group_sets["test"]):
        raise ValueError("test observations do not follow validation observations")
    group_counts = {
        name: int(splits[name]["n_event_groups"])
        for name in ("train", "val", "test")
    }
    return sample_indices, group_counts


def _model_pipeline(model_name: str, seed: int) -> Pipeline:
    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=3000,
            solver="lbfgs",
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ])
    if model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", estimator),
        ])
    raise ValueError(f"unsupported benchmark model: {model_name}")


def _fit_model(
    model_name: str,
    seed: int,
    train_features: pd.DataFrame,
    train_targets: np.ndarray,
) -> tuple[Pipeline, list[str]]:
    nonempty = train_features.notna().any(axis=0)
    usable = train_features.columns[nonempty].tolist()
    if not usable:
        raise ValueError("no feature has training-set values")
    model = _model_pipeline(model_name, seed)
    model.fit(train_features[usable], train_targets)
    return model, usable


def _aligned_probabilities(
    model: Pipeline,
    feature_names: list[str],
    features: pd.DataFrame,
    classes: tuple[int, ...],
) -> np.ndarray:
    probabilities = model.predict_proba(features[feature_names])
    if probabilities.shape != (len(features), len(classes)):
        raise ValueError("model probability columns do not match the target classes")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("model probability columns do not align with target classes")
    return probabilities


def _class_distribution(y: np.ndarray, classes: tuple[int, ...]) -> dict[str, Any]:
    total = int(len(y))
    return {
        str(label): {
            "count": int(np.count_nonzero(y == label)),
            "rate": float(np.count_nonzero(y == label) / total) if total else None,
        }
        for label in classes
    }


def _calibration_bins(
    observed: np.ndarray,
    predicted: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.minimum(np.searchsorted(edges, predicted, side="right") - 1, n_bins - 1)
    indices = np.maximum(indices, 0)
    bins = []
    weighted_error = 0.0
    for index in range(n_bins):
        mask = indices == index
        count = int(mask.sum())
        if count == 0:
            continue
        mean_predicted = float(np.mean(predicted[mask]))
        observed_rate = float(np.mean(observed[mask]))
        weighted_error += (count / len(observed)) * abs(mean_predicted - observed_rate)
        bins.append({
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": count,
            "mean_predicted_probability": mean_predicted,
            "observed_rate": observed_rate,
        })
    return {"expected_calibration_error": float(weighted_error), "bins": bins}


def evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    task_type: str,
    classes: tuple[int, ...],
    predicted_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute distribution, discrimination, calibration and confusion metrics."""
    if probabilities.shape != (len(y_true), len(classes)):
        raise ValueError("probability matrix does not match the target classes")
    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-8
    ):
        raise ValueError("predicted probabilities must be finite and sum to one")
    if predicted_labels is not None:
        y_pred = np.asarray(predicted_labels)
    elif task_type == "binary":
        y_pred = (probabilities[:, classes.index(1)] >= 0.5).astype(int)
    else:
        y_pred = np.asarray(classes)[np.argmax(probabilities, axis=1)]
    result: dict[str, Any] = {
        "class_distribution": _class_distribution(y_true, classes),
        "predicted_class_distribution": _class_distribution(y_pred, classes),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(classes)).tolist(),
    }
    if task_type == "binary":
        positive = probabilities[:, classes.index(1)]
        result.update({
            "roc_auc": (
                float(roc_auc_score(y_true, positive))
                if len(np.unique(y_true)) == 2 else None
            ),
            "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "log_loss": float(log_loss(y_true, probabilities, labels=list(classes))),
            "brier_score": float(np.mean((positive - y_true) ** 2)),
            "calibration": _calibration_bins((y_true == 1).astype(float), positive),
        })
        return result
    if task_type != "multiclass":
        raise ValueError(f"unsupported task type: {task_type}")

    one_hot = np.column_stack([y_true == label for label in classes]).astype(float)
    confusion = np.asarray(result["confusion_matrix"], dtype=float)
    true_positives = np.diag(confusion)
    per_precision = np.divide(
        true_positives,
        confusion.sum(axis=0),
        out=np.zeros(len(classes), dtype=float),
        where=confusion.sum(axis=0) != 0,
    )
    per_recall = np.divide(
        true_positives,
        confusion.sum(axis=1),
        out=np.zeros(len(classes), dtype=float),
        where=confusion.sum(axis=1) != 0,
    )
    class_calibration = {
        str(label): _calibration_bins(one_hot[:, index], probabilities[:, index])
        for index, label in enumerate(classes)
    }
    result.update({
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(classes), average="macro", zero_division=0)),
        "per_class_precision": {str(label): float(per_precision[index]) for index, label in enumerate(classes)},
        "per_class_recall": {str(label): float(per_recall[index]) for index, label in enumerate(classes)},
        "log_loss": float(log_loss(y_true, probabilities, labels=list(classes))),
        "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "calibration": {
            "per_class": class_calibration,
            "macro_expected_calibration_error": float(np.mean([
                value["expected_calibration_error"] for value in class_calibration.values()
            ])),
        },
    })
    return result


def make_naive_baselines(
    train_targets: np.ndarray,
    target_count: int,
) -> dict[str, Any]:
    """Build train-derived majority and class-frequency probability baselines."""
    classes = tuple(range(target_count))
    counts = np.bincount(train_targets, minlength=target_count)
    probabilities = counts / counts.sum()
    majority_class = int(np.argmax(counts))
    return {
        "classes": classes,
        "majority_class": majority_class,
        "majority_probabilities": np.eye(target_count)[majority_class],
        "training_class_frequencies": probabilities,
        "prevalence_probabilities": probabilities,
    }


def _training_frequency_baseline(
    dataset: pd.DataFrame,
    target_column: str,
    sample_indices: dict[str, list[int]],
    target_count: int,
) -> dict[str, Any]:
    """Derive baseline probabilities exclusively from the saved training partition."""
    train_targets = dataset.loc[
        sample_indices["train"], target_column
    ].astype(int).to_numpy()
    return make_naive_baselines(train_targets, target_count)


def _select_validation_candidate(validation_log_loss: dict[str, float]) -> str:
    """Select by validation log loss only; prefer the baseline on an exact tie."""
    if set(validation_log_loss) != set(VALIDATION_CANDIDATE_ORDER):
        raise ValueError(
            "validation scores must include the training-frequency baseline, "
            "logistic regression, and random forest"
        )
    if any(
        not np.isfinite(validation_log_loss[name])
        for name in VALIDATION_CANDIDATE_ORDER
    ):
        raise ValueError("candidate validation log loss must be finite")
    return min(
        VALIDATION_CANDIDATE_ORDER,
        key=lambda name: validation_log_loss[name],
    )


def _baseline_evaluations(
    targets: np.ndarray,
    task_type: str,
    baseline: dict[str, Any],
    classes: tuple[int, ...],
) -> dict[str, Any]:
    probability_rows = np.tile(baseline["prevalence_probabilities"], (len(targets), 1))
    majority_rows = np.tile(baseline["majority_probabilities"], (len(targets), 1))
    majority_predictions = np.full(len(targets), baseline["majority_class"], dtype=int)
    return {
        "training_prevalence_probability": evaluate_predictions(
            targets, probability_rows, task_type, classes
        ),
        "majority_class_classifier": evaluate_predictions(
            targets, majority_rows, task_type, classes, majority_predictions
        ),
    }


def _paired_event_group_log_loss_improvement(
    targets: np.ndarray,
    candidate_probabilities: np.ndarray,
    baseline_probabilities: np.ndarray,
    event_group_ids: np.ndarray,
    classes: tuple[int, ...],
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    """Estimate test log-loss improvement over baseline with paired event-group resampling."""
    if (
        len(targets) != len(candidate_probabilities)
        or len(targets) != len(baseline_probabilities)
        or len(targets) != len(event_group_ids)
    ):
        raise ValueError("test targets, probabilities, and event groups must have equal lengths")
    if repetitions < 1:
        raise ValueError("bootstrap repetitions must be positive")

    group_codes, unique_groups = pd.factorize(event_group_ids, sort=False)
    group_rows = [
        np.flatnonzero(group_codes == group_index)
        for group_index in range(len(unique_groups))
    ]
    if not group_rows:
        raise ValueError("test evaluation requires at least one event group")

    baseline_loss = log_loss(
        targets, baseline_probabilities, labels=list(classes)
    )
    candidate_loss = log_loss(
        targets, candidate_probabilities, labels=list(classes)
    )
    rng = np.random.default_rng(seed)
    improvements = []
    for _ in range(repetitions):
        sampled_groups = rng.integers(0, len(group_rows), size=len(group_rows))
        sampled_rows = np.concatenate([group_rows[index] for index in sampled_groups])
        improvements.append(
            log_loss(
                targets[sampled_rows],
                baseline_probabilities[sampled_rows],
                labels=list(classes),
            )
            - log_loss(
                targets[sampled_rows],
                candidate_probabilities[sampled_rows],
                labels=list(classes),
            )
        )
    lower_95 = float(np.percentile(improvements, 2.5))
    upper_95 = float(np.percentile(improvements, 97.5))
    point_improvement = float(baseline_loss - candidate_loss)
    return {
        "log_loss_improvement_vs_training_frequency_baseline": point_improvement,
        "paired_event_group_bootstrap_95_ci": {
            "lower": lower_95,
            "upper": upper_95,
            "bootstrap_repetitions": repetitions,
            "method": "paired percentile bootstrap resampling test event-time groups",
        },
        "meaningful_predictive_improvement": lower_95 > 0.0,
        "meaningful_improvement_criterion": (
            "The 95% paired event-group bootstrap interval for baseline log loss "
            "minus candidate log loss is strictly above zero."
        ),
    }


def _bootstrap_test_intervals(
    targets: np.ndarray,
    probabilities: np.ndarray,
    task_type: str,
    classes: tuple[int, ...],
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(targets == label) for label in classes]
    if any(not len(indices) for indices in strata):
        return {}
    draws: dict[str, list[float]] = {}
    for _ in range(repetitions):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in strata
        ])
        rng.shuffle(sampled)
        metrics = evaluate_predictions(targets[sampled], probabilities[sampled], task_type, classes)
        names = ("roc_auc", "log_loss", "brier_score") if task_type == "binary" else (
            "macro_f1", "log_loss", "brier_score"
        )
        for name in names:
            value = metrics.get(name)
            if value is not None:
                draws.setdefault(name, []).append(float(value))
    return {
        name: {
            "lower_95": float(np.percentile(values, 2.5)),
            "upper_95": float(np.percentile(values, 97.5)),
            "bootstrap_repetitions": repetitions,
            "method": "class-stratified percentile bootstrap",
        }
        for name, values in draws.items()
    }


def _model_artifact_bytes(model: Pipeline) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    return buffer.getvalue()


def _save_model_artifacts(
    output_dir: Path,
    model: Pipeline,
    config: dict[str, Any],
    feature_list: dict[str, Any],
    metrics: dict[str, Any],
    lineage: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "model.joblib": _model_artifact_bytes(model),
        "config.json": _json_bytes(config),
        "feature_list.json": _json_bytes(feature_list),
        "metrics.json": _json_bytes(metrics),
        "lineage.json": _json_bytes(lineage),
    }
    hashes = {}
    for filename, content in artifacts.items():
        path = output_dir / filename
        hashes[filename] = write_immutable_bytes(path, content)
    return {
        "directory": output_dir.as_posix(),
        "artifact_hashes": hashes,
    }


def _split_metadata(
    dataset: pd.DataFrame,
    sample_indices: dict[str, list[int]],
    event_group_counts: dict[str, int],
) -> dict[str, Any]:
    result = {}
    for name, indices in sample_indices.items():
        timestamps = pd.to_datetime(dataset.iloc[indices]["match_date_utc"], utc=True)
        result[name] = {
            "observations": len(indices),
            "event_groups": event_group_counts[name],
            "first_event_time": timestamps.min().isoformat(),
            "last_event_time": timestamps.max().isoformat(),
            "sample_indices_sha256": _sha256_json(indices),
        }
    return result


def _fit_evaluate_model(
    model_name: str,
    feature_names: list[str],
    dataset: pd.DataFrame,
    target_column: str,
    sample_indices: dict[str, list[int]],
    task_type: str,
    classes: tuple[int, ...],
    seed: int,
    baseline: dict[str, Any],
    bootstrap_repetitions: int,
) -> tuple[dict[str, Any], Pipeline, list[str]]:
    train_indices = sample_indices["train"]
    val_indices = sample_indices["val"]
    test_indices = sample_indices["test"]
    full_features = dataset.loc[:, feature_names].apply(pd.to_numeric, errors="raise")
    train_targets = dataset.loc[train_indices, target_column].astype(int).to_numpy()
    val_targets = dataset.loc[val_indices, target_column].astype(int).to_numpy()
    test_targets = dataset.loc[test_indices, target_column].astype(int).to_numpy()
    train_features = full_features.loc[train_indices]
    model, usable = _fit_model(model_name, seed, train_features, train_targets)

    train_probabilities = _aligned_probabilities(
        model, usable, full_features.loc[train_indices], classes
    )
    val_probabilities = _aligned_probabilities(
        model, usable, full_features.loc[val_indices], classes
    )
    val_predictions = np.asarray(classes)[np.argmax(val_probabilities, axis=1)]
    train_metrics = evaluate_predictions(
        train_targets, train_probabilities, task_type, classes
    )
    validation_metrics = evaluate_predictions(
        val_targets, val_probabilities, task_type, classes, val_predictions
    )
    validation_baselines = _baseline_evaluations(
        val_targets, task_type, baseline, classes
    )

    test_probabilities = _aligned_probabilities(
        model, usable, full_features.loc[test_indices], classes
    )
    test_predictions = np.asarray(classes)[np.argmax(test_probabilities, axis=1)]
    test_metrics = evaluate_predictions(
        test_targets, test_probabilities, task_type, classes, test_predictions
    )
    test_baselines = _baseline_evaluations(test_targets, task_type, baseline, classes)
    test_metrics["confidence_intervals"] = _bootstrap_test_intervals(
        test_targets,
        test_probabilities,
        task_type,
        classes,
        bootstrap_repetitions,
        seed,
    )
    return {
        "training": train_metrics,
        "validation": validation_metrics,
        "validation_baselines": validation_baselines,
        "final_test": test_metrics,
        "test_baselines": test_baselines,
    }, model, usable


def _model_hyperparameters(model_name: str) -> dict[str, Any]:
    if model_name == "logistic_regression":
        return {"solver": "lbfgs", "max_iter": 3000, "C": 1.0, "class_weight": None}
    return {
        "n_estimators": 300,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "class_weight": None,
        "n_jobs": 1,
    }


def _fit_feature_group(
    group_name: str,
    feature_names: list[str],
    dataset: pd.DataFrame,
    target_column: str,
    sample_indices: dict[str, list[int]],
    task_type: str,
    classes: tuple[int, ...],
    seed: int,
) -> tuple[dict[str, Any], Pipeline, list[str]]:
    indices = sample_indices
    train_features = dataset.loc[indices["train"], feature_names].apply(
        pd.to_numeric, errors="raise"
    )
    train_targets = dataset.loc[indices["train"], target_column].astype(int).to_numpy()
    val_targets = dataset.loc[indices["val"], target_column].astype(int).to_numpy()
    test_targets = dataset.loc[indices["test"], target_column].astype(int).to_numpy()
    model, usable = _fit_model("logistic_regression", seed, train_features, train_targets)

    train_metrics = evaluate_predictions(
        train_targets,
        _aligned_probabilities(model, usable, train_features, classes),
        task_type,
        classes,
    )
    val_features = dataset.loc[indices["val"], usable].apply(pd.to_numeric, errors="raise")
    val_probabilities = _aligned_probabilities(model, usable, val_features, classes)
    validation_metrics = evaluate_predictions(
        val_targets,
        val_probabilities,
        task_type,
        classes,
    )

    test_features = dataset.loc[indices["test"], usable].apply(pd.to_numeric, errors="raise")
    test_probabilities = _aligned_probabilities(
        model, usable, test_features, classes
    )
    test_metrics = evaluate_predictions(
        test_targets,
        test_probabilities,
        task_type,
        classes,
    )
    return {
        "group": group_name,
        "feature_count": len(usable),
        "training": train_metrics,
        "validation": validation_metrics,
        "final_test": test_metrics,
    }, model, usable


def _audit_feature_set(
    dataset: pd.DataFrame,
    market_key: str,
    coverage_path: Path,
) -> list[str]:
    coverage = pd.read_csv(coverage_path)
    report_features = coverage["feature"].astype(str).tolist()
    computed_features = get_feature_columns(dataset, market_key)
    if report_features != computed_features:
        raise ValueError(f"{market_key} feature list differs from its coverage report")
    target_column = str(MARKET_CONFIGS[market_key]["target_col"])
    validate_feature_columns(dataset, report_features, target_column)
    return report_features


def run_benchmarks(
    market_dir: Path,
    output_dir: Path,
    *,
    markets: tuple[str, ...] = REQUIRED_MARKETS,
    seed: int = RANDOM_SEED,
    bootstrap_repetitions: int = 500,
) -> dict[str, Any]:
    """Run reproducible train/validation/test benchmarks for required markets."""
    invalid_markets = set(markets) - set(REQUIRED_MARKETS)
    if invalid_markets:
        raise ValueError(f"only required markets can be benchmarked: {sorted(invalid_markets)}")
    if not markets or len(markets) != len(set(markets)):
        raise ValueError("markets must be a non-empty list without duplicates")
    if isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if bootstrap_repetitions < 1:
        raise ValueError("bootstrap_repetitions must be positive")

    trained_at = datetime.now(timezone.utc).isoformat()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = output_dir / run_id
    repository_root = Path(__file__).parents[2].resolve()
    code_lineage = _code_lineage(repository_root)
    market_results: dict[str, Any] = {}
    common_event_group_indices = None
    all_feature_names: list[str] | None = None

    for market_key in markets:
        market_path = market_dir / market_key
        dataset_path = market_path / "features.parquet"
        split_path = market_path / "splits.json"
        coverage_path = market_path / "coverage_report.csv"
        for required_path in (dataset_path, split_path, coverage_path):
            if not required_path.is_file():
                raise FileNotFoundError(f"benchmark input is missing: {required_path}")
        dataset = pd.read_parquet(dataset_path)
        config: dict[str, Any] = MARKET_CONFIGS[market_key]
        target_column = str(config["target_col"])
        task_type = "multiclass" if market_key == "market_2_1x2" else "binary"
        classes = METRIC_CLASSES[task_type]
        features = _audit_feature_set(dataset, market_key, coverage_path)
        if all_feature_names is None:
            all_feature_names = features
        elif features != all_feature_names:
            raise ValueError("required market datasets do not share an identical feature list")
        feature_eligibility = build_feature_eligibility_report(features)
        sample_indices, event_group_counts = load_chronological_splits(
            dataset, split_path, target_column
        )
        split_metadata = _split_metadata(dataset, sample_indices, event_group_counts)
        if common_event_group_indices is None:
            split_file = json.loads(split_path.read_text(encoding="utf-8"))
            common_event_group_indices = {
                name: split_file[name]["event_group_indices"]
                for name in ("train", "val", "test")
            }
        else:
            split_file = json.loads(split_path.read_text(encoding="utf-8"))
            if any(
                split_file[name]["event_group_indices"] != common_event_group_indices[name]
                for name in ("train", "val", "test")
            ):
                raise ValueError("market datasets do not share the same chronological boundaries")

        target_values = dataset.loc[:, target_column]
        if target_values.isna().any():
            missing_count = int(target_values.isna().sum())
        else:
            missing_count = 0
        eligible_targets = target_values.dropna().astype(int).to_numpy()
        if not set(np.unique(eligible_targets)).issubset(set(classes)):
            raise ValueError(f"{market_key} contains target values outside {classes}")
        baseline = _training_frequency_baseline(
            dataset, target_column, sample_indices, len(classes)
        )
        feature_groups = _feature_groups(features)
        model_results = {}
        model_objects = {}
        for model_name in ("logistic_regression", "random_forest"):
            metrics, model, usable = _fit_evaluate_model(
                model_name,
                features,
                dataset,
                target_column,
                sample_indices,
                task_type,
                classes,
                seed,
                baseline,
                bootstrap_repetitions,
            )
            model_results[model_name] = metrics
            model_objects[model_name] = (model, usable)

        baseline_summary = {
            "training_class_frequencies": {
                str(index): float(value)
                for index, value in enumerate(baseline["training_class_frequencies"])
            },
            "majority_class": baseline["majority_class"],
            "training": _baseline_evaluations(
                dataset.loc[sample_indices["train"], target_column].astype(int).to_numpy(),
                task_type,
                baseline,
                classes,
            ),
            "validation": _baseline_evaluations(
                dataset.loc[sample_indices["val"], target_column].astype(int).to_numpy(),
                task_type,
                baseline,
                classes,
            ),
            "test": _baseline_evaluations(
                dataset.loc[sample_indices["test"], target_column].astype(int).to_numpy(),
                task_type,
                baseline,
                classes,
            ),
        }
        candidate_validation_metrics = {
            TRAINING_FREQUENCY_CANDIDATE: baseline_summary["validation"][
                "training_prevalence_probability"
            ],
            **{
                name: metrics["validation"]
                for name, metrics in model_results.items()
            },
        }
        candidate_test_metrics = {
            TRAINING_FREQUENCY_CANDIDATE: baseline_summary["test"][
                "training_prevalence_probability"
            ],
            **{
                name: metrics["final_test"]
                for name, metrics in model_results.items()
            },
        }
        candidate_validation_log_loss = {
            name: float(metrics["log_loss"])
            for name, metrics in candidate_validation_metrics.items()
        }
        candidate_test_log_loss = {
            name: float(metrics["log_loss"])
            for name, metrics in candidate_test_metrics.items()
        }
        selected_candidate = _select_validation_candidate(
            candidate_validation_log_loss
        )
        test_indices = sample_indices["test"]
        test_targets = dataset.loc[test_indices, target_column].astype(int).to_numpy()
        training_frequency_test_probabilities = np.tile(
            baseline["prevalence_probabilities"], (len(test_targets), 1)
        )
        if selected_candidate == TRAINING_FREQUENCY_CANDIDATE:
            selected_test_probabilities = training_frequency_test_probabilities
        else:
            selected_estimator, selected_features = model_objects[selected_candidate]
            selected_test_features = dataset.loc[
                test_indices, selected_features
            ].apply(pd.to_numeric, errors="raise")
            selected_test_probabilities = _aligned_probabilities(
                selected_estimator, selected_features, selected_test_features, classes
            )
        test_event_groups = pd.to_datetime(
            dataset.loc[test_indices, "match_date_utc"], utc=True
        ).to_numpy()
        test_predictive_improvement = _paired_event_group_log_loss_improvement(
            test_targets,
            selected_test_probabilities,
            training_frequency_test_probabilities,
            test_event_groups,
            classes,
            bootstrap_repetitions,
            seed,
        )
        group_results = {}
        group_objects = {}
        for group_name, group_features in feature_groups.items():
            if group_name == "all_retrospective_features":
                model, usable = model_objects["logistic_regression"]
                metrics = {
                    "group": group_name,
                    "feature_count": len(usable),
                    "training": model_results["logistic_regression"]["training"],
                    "validation": model_results["logistic_regression"]["validation"],
                    "final_test": model_results["logistic_regression"]["final_test"],
                }
            else:
                metrics, model, usable = _fit_feature_group(
                    group_name,
                    group_features,
                    dataset,
                    target_column,
                    sample_indices,
                    task_type,
                    classes,
                    seed,
                )
            group_results[group_name] = metrics
            group_objects[group_name] = (model, usable)
        selected_group = min(
            group_results,
            key=lambda name: (
                group_results[name]["validation"]["log_loss"],
                group_results[name]["validation"]["brier_score"],
                name,
            ),
        )

        market_definition = get_market_definition(market_key)
        identity = market_definition.canonical_identity()
        identity_json = market_definition.canonical_json
        dataset_hash = sha256_file(dataset_path)
        split_hash = sha256_file(split_path)
        market_dir_out = run_dir / market_key
        for model_name, metrics in model_results.items():
            model, usable = model_objects[model_name]
            config_data = {
                "benchmark_version": BENCHMARK_VERSION,
                "market_key": market_key,
                "market_identity": identity,
                "market_identity_canonical_json": identity_json,
                "task_type": task_type,
                "target_column": target_column,
                "target_definition": TARGET_DEFINITIONS[market_key],
                "class_labels": CLASS_LABELS.get(
                    market_key, {0: "negative", 1: "positive"}
                ),
                "model": model_name,
                "hyperparameters": _model_hyperparameters(model_name),
                "random_seed": seed,
                "runtime_versions": _runtime_versions(),
                "preprocessing": {
                    "missing_values": "median imputation",
                    "imputer_fit_rows": "training split only",
                    "scaling": "StandardScaler fit on training split only"
                    if model_name == "logistic_regression" else "not applied",
                    "all_missing_training_features": "excluded before fitting; decision uses training split only",
                    "probability_threshold": 0.5 if task_type == "binary" else None,
                },
                "feature_set_version": FEATURE_SET_VERSION,
                "feature_names": usable,
                "dropped_all_missing_training_features": sorted(set(features) - set(usable)),
                "feature_names_sha256": _sha256_json(usable),
                "dataset_sha256": dataset_hash,
                "splits_sha256": split_hash,
                "dataset_path": dataset_path.as_posix(),
                "training_timestamp": trained_at,
                "prediction_mode": "RETROSPECTIVE_RESEARCH",
                "strict_pre_match_eligible_feature_count": 0,
                "feature_eligibility_report": (
                    market_dir_out / "feature_eligibility.csv"
                ).as_posix(),
                "split_policy": {
                    "method": "saved chronological event-group splits",
                    "split_metadata": split_metadata,
                    "final_fit_splits": ["train"],
                    "test_used_for": "final evaluation only",
                },
                "selection": {
                    "candidate_selection_metric": (
                        "validation log_loss only; training-frequency baseline wins exact ties"
                    ),
                    "selected_candidate_for_market": selected_candidate,
                    "selected_model_for_market": (
                        selected_candidate if selected_candidate in model_results else None
                    ),
                    "selected_by_validation": model_name == selected_candidate,
                },
            }
            metrics["selection_model_test"] = (
                "The saved model and final test evaluation use the training-only fit; "
                "validation is used for model selection."
            )
            lineage = {
                "training_timestamp": trained_at,
                "market_key": market_key,
                "dataset_sha256": dataset_hash,
                "splits_sha256": split_hash,
                "feature_set_version": FEATURE_SET_VERSION,
                "feature_names_sha256": _sha256_json(usable),
                "prediction_mode": "RETROSPECTIVE_RESEARCH",
                "availability_status": "historical source availability unverified",
                "runtime_versions": _runtime_versions(),
                "code": code_lineage,
            }
            artifacts = _save_model_artifacts(
                market_dir_out / model_name,
                model,
                config_data,
                {"feature_names": usable, "dropped_all_missing_training_features": sorted(set(features) - set(usable))},
                metrics,
                lineage,
            )
            metrics["artifacts"] = artifacts

        for group_name, (model, usable) in group_objects.items():
            if group_name == "all_retrospective_features":
                continue
            group_dir = market_dir_out / "feature_groups" / group_name
            group_config = {
                "benchmark_version": BENCHMARK_VERSION,
                "market_key": market_key,
                "market_identity": identity,
                "target_column": target_column,
                "target_definition": TARGET_DEFINITIONS[market_key],
                "class_labels": CLASS_LABELS.get(
                    market_key, {0: "negative", 1: "positive"}
                ),
                "model": "logistic_regression",
                "model_variant": group_name,
                "hyperparameters": _model_hyperparameters("logistic_regression"),
                "random_seed": seed,
                "feature_set_version": FEATURE_SET_VERSION,
                "feature_names": usable,
                "feature_names_sha256": _sha256_json(usable),
                "dataset_sha256": dataset_hash,
                "splits_sha256": split_hash,
                "runtime_versions": _runtime_versions(),
                "training_timestamp": trained_at,
                "prediction_mode": "RETROSPECTIVE_RESEARCH",
                "split_policy": {
                    "method": "saved chronological event-group splits",
                    "split_metadata": split_metadata,
                    "final_fit_splits": ["train"],
                    "test_used_for": "final evaluation only",
                },
            }
            group_lineage = {
                "training_timestamp": trained_at,
                "market_key": market_key,
                "feature_group": group_name,
                "dataset_sha256": dataset_hash,
                "splits_sha256": split_hash,
                "feature_names_sha256": _sha256_json(usable),
                "prediction_mode": "RETROSPECTIVE_RESEARCH",
                "runtime_versions": _runtime_versions(),
                "code": code_lineage,
            }
            group_artifacts = _save_model_artifacts(
                group_dir,
                model,
                group_config,
                {"feature_names": usable},
                group_results[group_name],
                group_lineage,
            )
            group_results[group_name]["artifacts"] = group_artifacts

        feature_report_path = market_dir_out / "feature_eligibility.csv"
        write_immutable_bytes(
            feature_report_path,
            feature_eligibility.to_csv(index=False).encode("utf-8"),
        )
        market_summary = {
            "market_key": market_key,
            "market_name": str(config["name"]),
            "market_identity": identity,
            "market_identity_sha256": hashlib.sha256(identity_json.encode("utf-8")).hexdigest(),
            "task_type": task_type,
            "target_column": target_column,
            "target_definition": TARGET_DEFINITIONS[market_key],
            "class_labels": CLASS_LABELS.get(
                market_key, {0: "negative", 1: "positive"}
            ),
            "dataset_path": dataset_path.as_posix(),
            "dataset_sha256": dataset_hash,
            "observations": len(dataset),
            "valid_targets": len(eligible_targets),
            "missing_targets": missing_count,
            "feature_count": len(features),
            "strict_pre_match_eligible_feature_count": 0,
            "feature_classification_counts": {
                str(name): int(count)
                for name, count in feature_eligibility["classification"].value_counts().items()
            },
            "feature_eligibility_report": feature_report_path.as_posix(),
            "split_metadata": split_metadata,
            "target_distributions": {
                name: _class_distribution(
                    dataset.loc[indices, target_column].astype(int).to_numpy(), classes
                )
                for name, indices in sample_indices.items()
            },
            "naive_baselines": baseline_summary,
            "candidate_metrics": {
                "validation": candidate_validation_metrics,
                "final_test": candidate_test_metrics,
            },
            "model_selection": {
                "best_candidate_on_validation": selected_candidate,
                "selected_candidate": selected_candidate,
                "selected_model": (
                    selected_candidate if selected_candidate in model_results else None
                ),
                "selection_metric": "validation log_loss only",
                "candidate_validation_log_loss": candidate_validation_log_loss,
                "candidate_test_log_loss": candidate_test_log_loss,
                "test_results_used_for_selection": False,
                "selected_candidate_beats_training_frequency_baseline_on_test": (
                    candidate_test_log_loss[selected_candidate]
                    < candidate_test_log_loss[TRAINING_FREQUENCY_CANDIDATE]
                ),
                "test_predictive_improvement_assessment": test_predictive_improvement,
            },
            "models": model_results,
            "feature_group_selection": {
                "selected_group": selected_group,
                "selection_metric": "validation log_loss",
                "validation_log_loss": {
                    name: result["validation"]["log_loss"]
                    for name, result in group_results.items()
                },
                "groups": group_results,
            },
        }
        write_immutable_bytes(market_dir_out / "summary.json", _json_bytes(market_summary))
        market_results[market_key] = market_summary
        logging.info(
            "%s: selected_candidate=%s val_log_loss=%.4f, test_log_loss=%.4f, feature_count=%d",
            market_key,
            selected_candidate,
            candidate_validation_log_loss[selected_candidate],
            candidate_test_log_loss[selected_candidate],
            len(features),
        )

    assert all_feature_names is not None
    shared_eligibility = build_feature_eligibility_report(all_feature_names)
    write_immutable_bytes(
        run_dir / "feature_eligibility.csv",
        shared_eligibility.to_csv(index=False).encode("utf-8"),
    )
    report = {
        "benchmark_version": BENCHMARK_VERSION,
        "run_id": run_id,
        "training_timestamp": trained_at,
        "prediction_mode": "RETROSPECTIVE_RESEARCH",
        "strict_pre_match_training_performed": False,
        "strict_pre_match_eligible_feature_count": 0,
        "feature_set_version": FEATURE_SET_VERSION,
        "feature_count": len(all_feature_names),
        "feature_eligibility_report": (run_dir / "feature_eligibility.csv").as_posix(),
        "selection_candidates": list(VALIDATION_CANDIDATE_ORDER),
        "candidate_selection_policy": (
            "Select the lowest validation log loss; the training-frequency baseline wins "
            "exact ties. Test metrics are evaluation-only."
        ),
        "meaningful_predictive_improvement_criterion": (
            "The 95% paired event-group bootstrap interval for baseline test log loss "
            "minus selected-candidate test log loss is strictly above zero."
        ),
        "random_seed": seed,
        "bootstrap_repetitions": bootstrap_repetitions,
        "code_lineage": code_lineage,
        "markets": market_results,
    }
    write_immutable_bytes(run_dir / "benchmark_summary.json", _json_bytes(report))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-dir", type=Path, default=Path("data/processed/market_datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/market_benchmarks"))
    parser.add_argument("--markets", nargs="+", choices=REQUIRED_MARKETS, default=list(REQUIRED_MARKETS))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--bootstrap-repetitions", type=int, default=500)
    args = parser.parse_args()
    report = run_benchmarks(
        args.market_dir,
        args.output_dir,
        markets=tuple(args.markets),
        seed=args.seed,
        bootstrap_repetitions=args.bootstrap_repetitions,
    )
    print(json.dumps({
        "run_id": report["run_id"],
        "output_directory": str((args.output_dir / report["run_id"]).resolve()),
        "markets": {
            key: {
                "dataset_sha256": value["dataset_sha256"],
                "selected_candidate": value["model_selection"]["selected_candidate"],
                "test_metrics": value["candidate_metrics"]["final_test"][
                    value["model_selection"]["selected_candidate"]
                ],
            }
            for key, value in report["markets"].items()
        },
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
