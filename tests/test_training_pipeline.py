from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from src.models import train_baseline
from src.market_identity import MarketDefinition
from src.market_contracts import REQUIRED_MARKETS


def training_frame(count=100):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame({
        "match_id": [str(index) for index in range(count)],
        "match_date_utc": [(start + timedelta(days=index)).isoformat() for index in range(count)],
        "label_value": [index % 2 for index in range(count)],
        "home_elo": list(range(count)),
        "away_elo": [index + 1000 for index in range(count)],
        "home_form_last3": [index + 2000 for index in range(count)],
        "away_form_last3": [index + 3000 for index in range(count)],
    })


def test_chronological_splits_are_disjoint_ordered_and_cover_all_rows():
    frame = training_frame()
    splits = train_baseline.chronological_split_indices(frame)

    train_start, train_end = splits["train"]
    validation_start, validation_end = splits["validation"]
    test_start, test_end = splits["test"]
    assert (train_start, validation_start, test_start, test_end) == (0, 70, 85, 100)
    assert train_end == validation_start
    assert validation_end == test_start
    assert train_end < validation_end < test_end
    assert sum(end - start for start, end in splits.values()) == len(frame)


def test_identical_event_time_group_never_crosses_a_split_boundary():
    frame = training_frame()
    frame["match_date_utc"] = [
        (datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=index // 25)).isoformat()
        for index in range(len(frame))
    ]

    splits = train_baseline.chronological_split_indices(frame)

    assert splits["train"] == (0, 50)
    assert splits["validation"] == (50, 75)
    assert splits["test"] == (75, 100)


def test_registered_model_artifact_path_is_stable_per_version_and_distinct_between_versions(tmp_path):
    model_id = uuid4()
    first, _ = train_baseline._model_output_paths(
        tmp_path,
        training_run_id=uuid4(),
        legacy_exploratory=False,
        register_model=True,
        model_id=model_id,
        model_version="v1",
    )
    same_version, _ = train_baseline._model_output_paths(
        tmp_path,
        training_run_id=uuid4(),
        legacy_exploratory=False,
        register_model=True,
        model_id=model_id,
        model_version="v1",
    )
    next_version, _ = train_baseline._model_output_paths(
        tmp_path,
        training_run_id=uuid4(),
        legacy_exploratory=False,
        register_model=True,
        model_id=model_id,
        model_version="v2",
    )

    assert first == same_version
    assert first != next_version


def test_test_segment_is_not_used_for_fitting_or_early_stopping(monkeypatch):
    frame = training_frame()
    splits = train_baseline.chronological_split_indices(frame)
    calls = {}

    class FakeMatrix:
        def __init__(self, values, label, feature_names):
            assert feature_names == [
                "home_elo", "away_elo", "home_form_last3", "away_form_last3"
            ]
            self.values = values
            self.labels = label
            self.feature_names = feature_names
            self.example_keys = values["home_elo"].tolist()

    class FakeBooster:
        best_iteration = 3

        def predict(self, matrix, iteration_range):
            calls["predicted_keys"] = matrix.example_keys
            calls["iteration_range"] = iteration_range
            return np.full(len(matrix.labels), 0.5)

    def fake_train(parameters, training_matrix, *, num_boost_round, evals, early_stopping_rounds):
        calls["parameters"] = parameters
        calls["training_keys"] = training_matrix.example_keys
        calls["eval_keys"] = [(name, matrix.example_keys) for matrix, name in evals]
        calls["num_boost_round"] = num_boost_round
        calls["early_stopping_rounds"] = early_stopping_rounds
        return FakeBooster()

    monkeypatch.setattr(train_baseline.xgb, "DMatrix", FakeMatrix)
    monkeypatch.setattr(train_baseline.xgb, "train", fake_train)

    _, _, metrics = train_baseline._fit_and_evaluate(
        frame,
        splits,
        parameters={"seed": 13},
        feature_names=("home_elo", "away_elo", "home_form_last3", "away_form_last3"),
    )

    assert calls["training_keys"] == list(range(*splits["train"]))
    assert calls["eval_keys"] == [("validation", list(range(*splits["validation"])))]
    assert calls["predicted_keys"] == list(range(*splits["test"]))
    assert set(calls["predicted_keys"]).isdisjoint(calls["training_keys"])
    assert set(calls["predicted_keys"]).isdisjoint(calls["eval_keys"][0][1])
    assert calls["parameters"]["seed"] == 13
    assert metrics["log_loss"] == 0.6931471805599453
    assert metrics["selected_validation_candidate"] == "training_frequency_baseline"
    assert not metrics["promotion_eligible"]
    assert metrics["test_candidate_metrics"]["class_distribution"]
    assert metrics["test_training_frequency_baseline_metrics"]["log_loss"] == pytest.approx(
        metrics["test_training_frequency_baseline_log_loss"]
    )


def test_strict_multiclass_market_uses_contract_class_order_and_objective(monkeypatch, tmp_path):
    contract = REQUIRED_MARKETS["match_result_full_time_1x2"]
    count = 30
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    content = b"verified multiclass dataset"
    dataset = pd.DataFrame({
        "match_id": [str(uuid4()) for _ in range(count)],
        "match_date_utc": [(start + timedelta(days=index)).isoformat() for index in range(count)],
        "label_value": [index % 3 for index in range(count)],
        "home_elo": [float(index) for index in range(count)],
        "away_elo": [float(index + 10) for index in range(count)],
        "home_form_last3": [float(index + 20) for index in range(count)],
        "away_form_last3": [float(index + 30) for index in range(count)],
        "feature_version": ["elo-form-v1"] * count,
        "schema_version": ["feature-schema-v1"] * count,
        "feature_generation_version": ["build-123"] * count,
        "label_cutoff": [(start + timedelta(days=index + 1)).isoformat() for index in range(count)],
        "training_example_sha256": [f"{index:064x}" for index in range(count)],
        "sport_code": [contract.definition.sport_code] * count,
        "market_identity_sha256": [contract.identity_sha256] * count,
        "market_definition_json": [contract.definition.canonical_json] * count,
        "market_key": ["market_2_1x2"] * count,
        "market_class_order_json": [json.dumps(list(contract.label_classes))] * count,
        "label_market": ["market_2_1x2"] * count,
    })
    captured = {}

    class FakeBooster:
        def save_model(self, path):
            Path(path).write_bytes(b"multiclass model")

    def fake_fit(_dataset, _splits, *, parameters, feature_names):
        captured["parameters"] = parameters
        captured["feature_names"] = feature_names
        return FakeBooster(), 2, {
            "log_loss": 1.0,
            "brier_score": 0.7,
            "roc_auc": 0.5,
            "class_order": list(contract.label_classes),
        }

    dataset_path = tmp_path / "strict.parquet"
    dataset_path.write_bytes(content)
    monkeypatch.setattr(
        train_baseline,
        "_load_training_data",
        lambda *args, **kwargs: (dataset, hashlib.sha256(content).hexdigest(), content),
    )
    monkeypatch.setattr(train_baseline, "_fit_and_evaluate", fake_fit)

    report = train_baseline.train(dataset_path, None, tmp_path / "models")

    assert captured["parameters"]["objective"] == "multi:softprob"
    assert captured["parameters"]["num_class"] == 3
    assert report["evaluation_metrics"]["class_order"] == list(contract.label_classes)


@pytest.mark.parametrize("register_model", [False, True])
def test_strict_train_persists_content_addressed_dataset_config_and_unique_artifact(
    monkeypatch, tmp_path, register_model
):
    source_bytes = b"exact strict dataset bytes"
    features_path = tmp_path / "input.parquet"
    features_path.write_bytes(source_bytes)
    count = 20
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    market_definition = MarketDefinition(
        sport_code="football",
        market_code="OVER_UNDER_GOALS",
        variant_parameters={"line": 2.5, "period": "FULL_TIME"},
    )
    dataset = pd.DataFrame({
        "match_id": [str(uuid4()) for _ in range(count)],
        "match_date_utc": [(start + timedelta(days=index)).isoformat() for index in range(count)],
        "label_value": [index % 2 for index in range(count)],
        "home_elo": [float(index) for index in range(count)],
        "away_elo": [float(index + 10) for index in range(count)],
        "home_form_last3": [float(index + 20) for index in range(count)],
        "away_form_last3": [float(index + 30) for index in range(count)],
        "feature_version": ["elo-form-v1"] * count,
        "schema_version": ["feature-schema-v1"] * count,
        "feature_generation_version": ["build-123"] * count,
        "label_cutoff": [(start + timedelta(days=index + 1)).isoformat() for index in range(count)],
        "training_example_sha256": [f"{index:064x}" for index in range(count)],
        "sport_code": [market_definition.sport_code] * count,
        "market_identity_sha256": [market_definition.identity_sha256] * count,
        "market_definition_json": [market_definition.canonical_json] * count,
    })

    class FakeBooster:
        def save_model(self, path):
            Path(path).write_bytes(b"trained-model-content")

    monkeypatch.setattr(
        train_baseline,
        "_load_training_data",
        lambda *args, **kwargs: (dataset, hashlib.sha256(source_bytes).hexdigest(), source_bytes),
    )
    monkeypatch.setattr(
        train_baseline,
        "_fit_and_evaluate",
        lambda *args, **kwargs: (
            FakeBooster(),
            4,
            {"log_loss": 0.5, "brier_score": 0.2, "roc_auc": 0.7},
        ),
    )
    monkeypatch.setattr(
        train_baseline,
        "collect_code_revision",
        lambda root: {"git_commit": "abc123", "source_files_sha256": "a" * 64},
    )
    monkeypatch.setattr(
        train_baseline,
        "collect_runtime_versions",
        lambda: {"python": "3.13", "xgboost": "3.4.1"},
    )
    monkeypatch.setattr(
        train_baseline,
        "_local_artifact_uri",
        lambda path: f"local://test-artifacts/{path.name}",
    )
    registrations = []
    monkeypatch.setattr(
        train_baseline,
        "register_model_version",
        lambda database_url, **kwargs: registrations.append(kwargs),
    )

    run = train_baseline.train(
        features_path,
        None,
        tmp_path / "models",
        random_seed=17,
        register_model=register_model,
        model_id=uuid4() if register_model else None,
        model_version="v1" if register_model else None,
        feature_version="elo-form-v1" if register_model else None,
    )

    assert features_path.read_bytes() == source_bytes
    dataset_copy = tmp_path / "models" / "datasets" / f"{run['dataset_sha256']}.parquet"
    assert dataset_copy.read_bytes() == source_bytes
    assert run["artifact_path"].is_file()
    run_directory = tmp_path / "models" / "runs" / str(run["training_run_id"])
    report = json.loads((run_directory / "evaluation.json").read_text())
    stored_configuration = json.loads(
        (run_directory / "training_configuration.json").read_text()
    )
    configuration = stored_configuration["configuration"]
    assert report["artifact_content_hash"] == run["artifact_content_hash"]
    assert configuration["random_seed"] == 17
    assert configuration["feature_names"] == list(train_baseline.TRAINING_FEATURE_COLUMNS)
    assert configuration["split_policy"]["early_stopping_dataset"] == "validation"
    assert configuration["split_policy"]["final_metrics_dataset"] == "test_only"
    assert configuration["code_revision"]["git_commit"] == "abc123"
    if register_model:
        assert len(registrations) == 1
        assert registrations[0]["evaluation_record"]["evaluation_status"] == "failed"
        assert registrations[0]["evaluation_record"]["evaluation_configuration"]["promotion_eligibility"] == (
            "failed_or_insufficient_paired_test_evidence"
        )
        assert registrations[0]["training_data_reference"]["market_identity_sha256"] == market_definition.identity_sha256
        assert registrations[0]["evaluation_record"]["evaluation_data_reference"]["market_identity_sha256"] == market_definition.identity_sha256
        assert configuration["feature_contracts"]["market_identity_sha256"] == market_definition.identity_sha256
        assert registrations[0]["evaluation_record"]["evaluation_dataset_sha256"] == run["evaluation_dataset_sha256"]
    else:
        assert not registrations


def test_required_market_training_reports_ineligibility_per_market_and_continues(monkeypatch, tmp_path):
    from scripts import train_required_markets

    calls = []

    def build_dataset(path, **kwargs):
        calls.append(("build", kwargs["market_key"]))
        if kwargs["market_key"] == "market_2_1x2":
            raise ValueError("no strict-eligible 1X2 labels")
        return pd.DataFrame({"market_key": [kwargs["market_key"]]})

    def train_market(path, labels, output, **kwargs):
        calls.append(("train", path.parent.name))
        return {
            "registered": False,
            "dataset_sha256": "a" * 64,
            "artifact_content_hash": "b" * 64,
            "training_run_id": uuid4(),
            "evaluation_metrics": {"selected_validation_candidate": "training_frequency_baseline"},
        }

    monkeypatch.setattr(train_required_markets, "build_as_of_training_dataset_from_database", build_dataset)
    monkeypatch.setattr(train_required_markets, "train", train_market)

    report = train_required_markets.run_required_market_training(
        prediction_cutoffs={"fixture": datetime(2026, 12, 1, tzinfo=timezone.utc)},
        label_cutoff="2026-12-02T00:00:00Z",
        feature_version="elo-form-v1",
        schema_version="feature-schema-v1",
        feature_generation_version="test-build-v1",
        output_dir=tmp_path / "strict-runs",
        markets=("market_1_ou_25", "market_2_1x2"),
    )

    assert report["markets"]["market_1_ou_25"]["status"] == "trained_unregistered"
    assert report["markets"]["market_2_1x2"]["status"] == "ineligible_or_failed"
    assert report["markets"]["market_2_1x2"]["error"] == "no strict-eligible 1X2 labels"
    assert report["summary"] == {
        "registered": 0,
        "trained_unregistered": 1,
        "ineligible_or_failed": 1,
    }
    assert calls == [
        ("build", "market_1_ou_25"),
        ("train", "market_1_ou_25"),
        ("build", "market_2_1x2"),
    ]
