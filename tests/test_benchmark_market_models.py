import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.benchmark_market_models import (
    REQUIRED_MARKETS,
    TRAINING_FREQUENCY_CANDIDATE,
    _aligned_probabilities,
    _fit_model,
    _model_artifact_bytes,
    _paired_event_group_log_loss_improvement,
    _select_validation_candidate,
    _training_frequency_baseline,
    build_feature_eligibility_report,
    evaluate_predictions,
    load_chronological_splits,
    make_naive_baselines,
    run_benchmarks,
    validate_feature_columns,
)
from src.features.build_market_datasets import MARKET_CONFIGS
from src.models.artifact_storage import sha256_file, write_immutable_bytes


def test_binary_and_multiclass_metrics_match_known_probabilities():
    binary = evaluate_predictions(
        np.array([0, 1]),
        np.array([[0.8, 0.2], [0.1, 0.9]]),
        "binary",
        (0, 1),
    )
    assert binary["roc_auc"] == 1
    assert binary["precision"] == 1
    assert binary["recall"] == 1
    assert binary["f1"] == 1
    assert binary["accuracy"] == 1
    assert binary["brier_score"] == pytest.approx(0.025)
    assert binary["confusion_matrix"] == [[1, 0], [0, 1]]
    assert binary["class_distribution"] == {
        "0": {"count": 1, "rate": 0.5},
        "1": {"count": 1, "rate": 0.5},
    }

    multiclass = evaluate_predictions(
        np.array([0, 1, 2]),
        np.eye(3),
        "multiclass",
        (0, 1, 2),
    )
    assert multiclass["macro_f1"] == 1
    assert multiclass["accuracy"] == 1
    assert multiclass["log_loss"] < 1e-10
    assert multiclass["brier_score"] == 0
    assert multiclass["per_class_precision"] == {"0": 1, "1": 1, "2": 1}
    assert multiclass["per_class_recall"] == {"0": 1, "1": 1, "2": 1}
    assert multiclass["confusion_matrix"] == np.eye(3, dtype=int).tolist()


def test_naive_baselines_use_only_training_class_frequencies():
    binary = make_naive_baselines(np.array([0, 1, 1, 1]), 2)
    assert binary["majority_class"] == 1
    assert binary["training_class_frequencies"].tolist() == [0.25, 0.75]

    multiclass = make_naive_baselines(np.array([0, 0, 1, 2, 2]), 3)
    assert multiclass["majority_class"] == 0
    assert multiclass["training_class_frequencies"].tolist() == [0.4, 0.2, 0.4]


def test_training_frequency_baseline_uses_training_partition_only():
    dataset = pd.DataFrame({"target": [0, 1, 1, 0, 0, 0, 1, 1]})
    sample_indices = {
        "train": [0, 1, 2, 3],
        "val": [4, 5],
        "test": [6, 7],
    }
    original = _training_frequency_baseline(
        dataset, "target", sample_indices, target_count=2
    )
    changed_non_training_targets = dataset.copy()
    changed_non_training_targets.loc[[4, 5, 6, 7], "target"] = [1, 1, 0, 0]
    changed = _training_frequency_baseline(
        changed_non_training_targets, "target", sample_indices, target_count=2
    )
    np.testing.assert_array_equal(
        original["prevalence_probabilities"],
        np.array([0.5, 0.5]),
    )
    np.testing.assert_array_equal(
        changed["prevalence_probabilities"],
        original["prevalence_probabilities"],
    )


@pytest.mark.parametrize(
    ("validation_log_loss", "expected"),
    [
        (
            {
                TRAINING_FREQUENCY_CANDIDATE: 0.4,
                "logistic_regression": 0.5,
                "random_forest": 0.6,
            },
            TRAINING_FREQUENCY_CANDIDATE,
        ),
        (
            {
                TRAINING_FREQUENCY_CANDIDATE: 0.5,
                "logistic_regression": 0.4,
                "random_forest": 0.6,
            },
            "logistic_regression",
        ),
        (
            {
                TRAINING_FREQUENCY_CANDIDATE: 0.5,
                "logistic_regression": 0.6,
                "random_forest": 0.4,
            },
            "random_forest",
        ),
    ],
)
def test_validation_log_loss_selects_best_candidate(validation_log_loss, expected):
    assert _select_validation_candidate(validation_log_loss) == expected


def test_validation_candidate_selection_does_not_accept_test_metrics():
    validation_log_loss = {
        TRAINING_FREQUENCY_CANDIDATE: 0.5,
        "logistic_regression": 0.6,
        "random_forest": 0.4,
    }
    first_test_log_loss = {
        TRAINING_FREQUENCY_CANDIDATE: 0.9,
        "logistic_regression": 0.1,
        "random_forest": 1.2,
    }
    second_test_log_loss = {
        TRAINING_FREQUENCY_CANDIDATE: 0.1,
        "logistic_regression": 1.2,
        "random_forest": 0.9,
    }
    assert first_test_log_loss != second_test_log_loss
    assert _select_validation_candidate(validation_log_loss) == "random_forest"
    assert _select_validation_candidate(validation_log_loss) == "random_forest"


def test_exact_validation_log_loss_tie_prefers_training_frequency_baseline():
    assert _select_validation_candidate({
        TRAINING_FREQUENCY_CANDIDATE: 0.5,
        "logistic_regression": 0.5,
        "random_forest": 0.5,
    }) == TRAINING_FREQUENCY_CANDIDATE


def test_meaningful_improvement_uses_paired_event_group_test_interval():
    targets = np.array([0, 1, 0, 1])
    baseline_probabilities = np.full((4, 2), 0.5)
    candidate_probabilities = np.array([
        [0.9, 0.1],
        [0.1, 0.9],
        [0.9, 0.1],
        [0.1, 0.9],
    ])
    result = _paired_event_group_log_loss_improvement(
        targets,
        candidate_probabilities,
        baseline_probabilities,
        np.array(["event-1", "event-1", "event-2", "event-2"]),
        (0, 1),
        repetitions=100,
        seed=5,
    )
    assert result["log_loss_improvement_vs_training_frequency_baseline"] > 0
    assert result["paired_event_group_bootstrap_95_ci"]["lower"] > 0
    assert result["meaningful_predictive_improvement"] is True


def test_saved_splits_keep_event_groups_chronological_and_reject_overlap(tmp_path):
    dataset = pd.DataFrame({
        "match_date_utc": pd.to_datetime([
            "2024-01-01T12:00Z", "2024-01-01T12:00Z",
            "2024-01-02T12:00Z", "2024-01-03T12:00Z",
            "2024-01-04T12:00Z",
        ]),
        "target": [0, 1, 0, 1, 0],
    })
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps({
        "train": {"sample_indices": [0, 1], "n_event_groups": 1},
        "val": {"sample_indices": [2, 3], "n_event_groups": 2},
        "test": {"sample_indices": [4], "n_event_groups": 1},
    }), encoding="utf-8")
    indices, groups = load_chronological_splits(dataset, split_path, "target")
    assert indices == {"train": [0, 1], "val": [2, 3], "test": [4]}
    assert groups == {"train": 1, "val": 2, "test": 1}

    split_path.write_text(json.dumps({
        "train": {"sample_indices": [0], "n_event_groups": 1},
        "val": {"sample_indices": [1, 2, 3], "n_event_groups": 2},
        "test": {"sample_indices": [4], "n_event_groups": 1},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="divides an event-time group"):
        load_chronological_splits(dataset, split_path, "target")


def test_feature_guard_rejects_targets_metadata_and_current_match_statistics():
    dataset = pd.DataFrame({
        "home_elo": [1500.0],
        "home_hc_avg_3": [4.0],
        "home_goals": [2],
        "label_market": [1],
        "match_date_utc": pd.to_datetime(["2024-01-01T12:00Z"]),
    })
    validate_feature_columns(dataset, ["home_elo", "home_hc_avg_3"], "label_market")
    for column in ("home_goals", "label_market", "match_date_utc"):
        with pytest.raises(ValueError, match="leakage or metadata"):
            validate_feature_columns(dataset, [column], "label_market")


def test_preprocessing_is_fitted_on_training_rows_only():
    training = pd.DataFrame({"feature": [0.0, 2.0, 4.0, np.nan]})
    model, _ = _fit_model("logistic_regression", 7, training, np.array([0, 0, 1, 1]))
    assert model.named_steps["imputer"].statistics_[0] == 2
    assert model.named_steps["scaler"].mean_[0] == 2
    assert model.named_steps["scaler"].n_samples_seen_ == 4


def test_binary_and_multiclass_models_produce_aligned_probabilities():
    features = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "y": [2, 1, 0, 1, 2, 0]})
    binary, binary_features = _fit_model(
        "logistic_regression",
        13,
        features[["x"]],
        np.array([0, 0, 0, 1, 1, 1]),
    )
    multi, multi_features = _fit_model(
        "logistic_regression",
        13,
        features,
        np.array([0, 1, 2, 0, 1, 2]),
    )
    assert _aligned_probabilities(binary, binary_features, features, (0, 1)).shape == (6, 2)
    assert _aligned_probabilities(multi, multi_features, features, (0, 1, 2)).shape == (6, 3)


def test_feature_eligibility_report_records_temporal_and_availability_limits():
    report = build_feature_eligibility_report([
        "home_elo",
        "home_form_last3",
        "home_goals_for_avg_3",
        "home_opp_adj_goals_for_3",
        "home_hc_avg_3",
        "home_days_since_last_match",
        "home_matches_last_7_days",
    ])
    assert len(report) == 7
    assert set(report["classification"]) == {"INSUFFICIENT_PROVENANCE"}
    assert not report["strict_pre_match_eligible"].any()
    assert report["availability_evidence"].str.contains("Event time is not availability").all()
    assert report["source_availability_evidence"].str.contains(
        "source_available_ts"
    ).all()
    assert report["source_revision_evidence"].str.contains(
        "snapshot-scoped"
    ).all()
    assert report["feature_generation_lineage"].str.contains(
        "generation version"
    ).all()
    assert report["feature_traceability"].str.contains(
        "source_record_id"
    ).all()
    assert report["historical_cutoff_reconstruction"].notna().all()
    assert "legacy_features.parquet" in report.loc[
        report["feature"].eq("home_elo"), "source"
    ].iloc[0]
    assert report["source"].notna().all()
    assert report["meaning"].notna().all()


def test_model_artifacts_reproduce_predictions_and_hashes(tmp_path):
    features = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5]})
    targets = np.array([0, 0, 0, 1, 1, 1])
    first, first_features = _fit_model("random_forest", 19, features, targets)
    second, second_features = _fit_model("random_forest", 19, features, targets)
    first_probabilities = _aligned_probabilities(first, first_features, features, (0, 1))
    second_probabilities = _aligned_probabilities(second, second_features, features, (0, 1))
    np.testing.assert_array_equal(first_probabilities, second_probabilities)

    artifact = tmp_path / "model.joblib"
    digest = write_immutable_bytes(artifact, _model_artifact_bytes(first))
    assert digest == sha256_file(artifact)


def test_market_benchmark_writes_reproducible_models_and_lineage(tmp_path):
    market_dir = tmp_path / "markets" / "market_1_ou_25"
    market_dir.mkdir(parents=True)
    dataset = pd.DataFrame({
        "match_id": [f"match-{index}" for index in range(20)],
        "match_date_utc": pd.date_range("2024-01-01", periods=20, tz="UTC"),
        "home_team": ["Home"] * 20,
        "away_team": ["Away"] * 20,
        "home_elo": np.linspace(1450, 1550, 20),
        "home_goals_for_avg_3": np.arange(20, dtype=float),
        "home_opp_adj_goals_for_3": np.arange(20, dtype=float) / 3,
        "home_hc_avg_3": np.arange(20, dtype=float) / 2,
        "label_ou_25": np.tile([0, 1], 10),
    })
    dataset.to_parquet(market_dir / "features.parquet", index=False)
    feature_columns = [
        "home_elo",
        "home_goals_for_avg_3",
        "home_opp_adj_goals_for_3",
        "home_hc_avg_3",
    ]
    pd.DataFrame({"feature": feature_columns}).to_csv(
        market_dir / "coverage_report.csv", index=False
    )
    (market_dir / "splits.json").write_text(json.dumps({
        "train": {"sample_indices": list(range(12)), "n_event_groups": 12, "event_group_indices": list(range(12))},
        "val": {"sample_indices": list(range(12, 16)), "n_event_groups": 4, "event_group_indices": list(range(12, 16))},
        "test": {"sample_indices": list(range(16, 20)), "n_event_groups": 4, "event_group_indices": list(range(16, 20))},
    }), encoding="utf-8")

    report = run_benchmarks(
        tmp_path / "markets",
        tmp_path / "artifacts",
        markets=("market_1_ou_25",),
        bootstrap_repetitions=10,
    )

    market_result = report["markets"]["market_1_ou_25"]
    assert market_result["feature_count"] == 4
    assert market_result["strict_pre_match_eligible_feature_count"] == 0
    assert market_result["candidate_metrics"]["validation"].keys() == {
        TRAINING_FREQUENCY_CANDIDATE,
        "logistic_regression",
        "random_forest",
    }
    assert market_result["candidate_metrics"]["final_test"].keys() == {
        TRAINING_FREQUENCY_CANDIDATE,
        "logistic_regression",
        "random_forest",
    }
    selected_candidate = market_result["model_selection"]["selected_candidate"]
    assert selected_candidate == market_result["model_selection"]["best_candidate_on_validation"]
    assert selected_candidate == min(
        market_result["model_selection"]["candidate_validation_log_loss"],
        key=market_result["model_selection"]["candidate_validation_log_loss"].get,
    )
    assert market_result["model_selection"]["test_results_used_for_selection"] is False
    for model_name in ("logistic_regression", "random_forest"):
        artifact = market_result["models"][model_name]["artifacts"]
        model_path = Path(artifact["directory"]) / "model.joblib"
        assert sha256_file(model_path) == artifact["artifact_hashes"]["model.joblib"]
        assert market_result["models"][model_name]["final_test"]["accuracy"] is not None
        configuration = json.loads((model_path.parent / "config.json").read_text(encoding="utf-8"))
        assert configuration["random_seed"] == 42
        assert configuration["dataset_sha256"] == market_result["dataset_sha256"]
        assert configuration["split_policy"]["final_fit_splits"] == ["train"]
        assert configuration["selection"]["selected_candidate_for_market"] == selected_candidate
        saved_model = joblib.load(model_path)
        assert saved_model.named_steps["imputer"].statistics_[0] == pytest.approx(
            dataset.loc[:11, "home_elo"].median()
        )

    changed_test_market_dir = (
        tmp_path / "markets_changed_test" / "market_1_ou_25"
    )
    changed_test_market_dir.mkdir(parents=True)
    changed_test_dataset = dataset.copy()
    changed_test_dataset.loc[16:19, "label_ou_25"] = 1
    changed_test_dataset.to_parquet(
        changed_test_market_dir / "features.parquet", index=False
    )
    pd.DataFrame({"feature": feature_columns}).to_csv(
        changed_test_market_dir / "coverage_report.csv", index=False
    )
    (changed_test_market_dir / "splits.json").write_text(
        json.dumps(json.loads((market_dir / "splits.json").read_text(encoding="utf-8"))),
        encoding="utf-8",
    )
    changed_test_report = run_benchmarks(
        tmp_path / "markets_changed_test",
        tmp_path / "artifacts_changed_test",
        markets=("market_1_ou_25",),
        bootstrap_repetitions=10,
    )
    changed_test_result = changed_test_report["markets"]["market_1_ou_25"]
    assert changed_test_result["model_selection"]["selected_candidate"] == selected_candidate
    assert changed_test_result["model_selection"]["candidate_validation_log_loss"] == (
        market_result["model_selection"]["candidate_validation_log_loss"]
    )
    assert changed_test_result["candidate_metrics"]["final_test"]["random_forest"][
        "class_distribution"
    ] != market_result["candidate_metrics"]["final_test"]["random_forest"][
        "class_distribution"
    ]


def test_all_required_markets_keep_independent_candidate_results(tmp_path):
    market_dir = tmp_path / "markets"
    features = [
        "home_elo",
        "home_goals_for_avg_3",
        "home_opp_adj_goals_for_3",
        "home_hc_avg_3",
    ]
    row_count = 30
    values = np.arange(row_count)
    dataset = pd.DataFrame({
        "match_id": [f"match-{index}" for index in values],
        "match_date_utc": pd.date_range("2024-01-01", periods=row_count, tz="UTC"),
        "home_team": ["Home"] * row_count,
        "away_team": ["Away"] * row_count,
        "home_elo": np.linspace(1450, 1550, row_count),
        "home_goals_for_avg_3": values.astype(float),
        "home_opp_adj_goals_for_3": values.astype(float) / 3,
        "home_hc_avg_3": values.astype(float) / 2,
    })
    for market_index, market_key in enumerate(REQUIRED_MARKETS):
        target_column = MARKET_CONFIGS[market_key]["target_col"]
        if market_key == "market_2_1x2":
            dataset[target_column] = values % 3
        else:
            dataset[target_column] = (values + market_index) % 2
    sample_indices = {
        "train": list(range(21)),
        "val": list(range(21, 25)),
        "test": list(range(25, 30)),
    }
    event_group_indices = {
        "train": list(range(21)),
        "val": list(range(21, 25)),
        "test": list(range(25, 30)),
    }
    split_data = {
        name: {
            "sample_indices": sample_indices[name],
            "n_event_groups": len(sample_indices[name]),
            "event_group_indices": event_group_indices[name],
        }
        for name in sample_indices
    }
    for market_key in REQUIRED_MARKETS:
        output = market_dir / market_key
        output.mkdir(parents=True)
        dataset.to_parquet(output / "features.parquet", index=False)
        pd.DataFrame({"feature": features}).to_csv(
            output / "coverage_report.csv", index=False
        )
        (output / "splits.json").write_text(
            json.dumps(split_data), encoding="utf-8"
        )

    report = run_benchmarks(
        market_dir,
        tmp_path / "artifacts",
        bootstrap_repetitions=5,
    )

    assert tuple(report["markets"]) == REQUIRED_MARKETS
    for market_key in REQUIRED_MARKETS:
        result = report["markets"][market_key]
        assert result["candidate_metrics"]["validation"].keys() == {
            TRAINING_FREQUENCY_CANDIDATE,
            "logistic_regression",
            "random_forest",
        }
        assert result["candidate_metrics"]["final_test"].keys() == {
            TRAINING_FREQUENCY_CANDIDATE,
            "logistic_regression",
            "random_forest",
        }
        assert result["model_selection"]["selected_candidate"] in {
            TRAINING_FREQUENCY_CANDIDATE,
            "logistic_regression",
            "random_forest",
        }
        assert result["model_selection"]["candidate_validation_log_loss"][
            TRAINING_FREQUENCY_CANDIDATE
        ] == pytest.approx(
            result["naive_baselines"]["validation"][
                "training_prevalence_probability"
            ]["log_loss"]
        )
