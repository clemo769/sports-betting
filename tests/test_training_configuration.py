from src.models.training_configuration import (
    TRAINING_CONFIGURATION_VERSION,
    TrainingConfiguration,
)


def make_configuration():
    return TrainingConfiguration(
        configuration_version=TRAINING_CONFIGURATION_VERSION,
        algorithm="xgboost.xgb.train",
        model_type="xgboost",
        hyperparameters={"max_depth": 4, "eta": 0.1, "seed": 21},
        random_seed=21,
        feature_names=("home_elo", "away_elo", "home_form_last3", "away_form_last3"),
        target_definition={"market": "O/U_2.5", "rule": "total_goals > 2"},
        preprocessing={"missing_values": "replace with zero"},
        split_policy={
            "method": "chronological",
            "train": {"count": 70, "start": "2024-01-01T00:00:00+00:00", "end": "2024-07-01T00:00:00+00:00"},
            "validation": {"count": 15, "start": "2024-07-02T00:00:00+00:00", "end": "2024-10-01T00:00:00+00:00"},
            "test": {"count": 15, "start": "2024-10-02T00:00:00+00:00", "end": "2024-12-01T00:00:00+00:00"},
        },
        dataset_reference={"dataset_sha256": "a" * 64, "training_contract_version": "asof-training-v1"},
        feature_contracts={"feature_version": "elo-form-v1", "schema_version": "feature-schema-v1"},
        code_revision={"git_commit": "abc123", "source_files_sha256": "b" * 64},
        runtime_versions={"python": "3.13.0", "xgboost": "3.4.1"},
        training_timestamp="2026-11-09T12:00:00+00:00",
    )


def test_training_configuration_round_trips_with_feature_order_and_seed():
    configuration = make_configuration()

    restored = TrainingConfiguration.from_dict(configuration.to_dict())

    assert restored == configuration
    assert restored.random_seed == 21
    assert restored.feature_names == (
        "home_elo", "away_elo", "home_form_last3", "away_form_last3"
    )
    assert restored.split_policy["test"]["start"] == "2024-10-02T00:00:00+00:00"


def test_training_configuration_rejects_duplicate_or_reordered_schema_fields():
    serialized = make_configuration().to_dict()
    serialized["feature_names"] = ["home_elo", "home_elo"]

    try:
        TrainingConfiguration.from_dict(serialized)
    except ValueError as error:
        assert "feature_names" in str(error)
    else:
        raise AssertionError("duplicate feature names were accepted")
