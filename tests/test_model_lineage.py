from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pytest

from src.db import ingestion
from src.db.ingestion import (
    activate_model_version,
    persist_model_evaluation,
    persist_market_definition,
    persist_model_family,
    persist_model_version,
    persist_prediction,
    persist_training_run,
)
from src.db.models import ActiveModel, FeatureSet, Match, ModelEvaluation, ModelFamily, ModelVersion, TrainingRun
from src.market_identity import MarketDefinition as MarketIdentityDefinition
from src.models.training_configuration import (
    TRAINING_CONFIGURATION_VERSION,
    TrainingConfiguration,
)


class FakeSession:
    def __init__(self):
        self.lookup = {}
        self.added = []

    def get(self, model, identity):
        existing = self.lookup.get((model, identity))
        if existing is not None:
            return existing
        for item in reversed(self.added):
            if isinstance(item, model):
                item_identity = (
                    item.training_run_id if isinstance(item, TrainingRun)
                    else item.evaluation_id if isinstance(item, ModelEvaluation)
                    else item.model_id if isinstance(item, ActiveModel)
                    else item.identity_sha256 if isinstance(item, ingestion.MarketDefinition)
                    else (item.model_id, item.model_version)
                )
                if item_identity == identity:
                    return item
        return None

    def add(self, item):
        self.added.append(item)

    def flush(self):
        return None

    def scalar(self, statement):
        return None


SHA_DATA = "a" * 64
SHA_CONFIG = "b" * 64
SHA_ARTIFACT = "c" * 64
SHA_EVAL = "d" * 64
MARKET_DEFINITION = MarketIdentityDefinition(
    sport_code="football",
    market_code="OVER_UNDER_GOALS",
    variant_parameters={"line": 2.5, "period": "FULL_TIME"},
)


def training_run_values(training_run_id):
    training_data_reference = {
        "training_contract_version": "asof-training-v1",
        "dataset_sha256": SHA_DATA,
        "dataset_uri": f"local://models/datasets/{SHA_DATA}.parquet",
        "sport_code": MARKET_DEFINITION.sport_code,
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        "example_count": 20,
    }
    configuration_reference = {"configuration": {"seed": 10}, "configuration_sha256": SHA_CONFIG}
    return {
        "training_run_id": training_run_id,
        "training_data_reference": training_data_reference,
        "configuration_reference": configuration_reference,
        "configuration_sha256": SHA_CONFIG,
        "started_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "finished_at": datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc),
    }


def persist_test_training_run(session, training_run_id):
    persist_market_definition(session, MARKET_DEFINITION)
    return persist_training_run(
        session,
        **{
            **training_run_values(training_run_id),
            "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        },
    )


def model_version_values(model_id, model_version, training_run_id):
    run = training_run_values(training_run_id)
    return {
        "model_id": model_id,
        "model_version": model_version,
        "model_type": "xgboost",
        "feature_version": "elo-form-v1",
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        "market_identity_status": "verified",
        "training_run_id": training_run_id,
        "training_data_reference": run["training_data_reference"],
        "artifact_reference": "local://models/artifacts/model-v1/model.json",
        "artifact_content_hash": SHA_ARTIFACT,
        "feature_schema_version": "feature-schema-v1",
        "configuration_reference": run["configuration_reference"],
        "evaluation_status": "unevaluated",
    }


def evaluation_values(model_id, model_version, training_run_id, evaluation_id=None, status="passed"):
    return {
        "evaluation_id": evaluation_id or uuid4(),
        "model_id": model_id,
        "model_version": model_version,
        "training_run_id": training_run_id,
        "artifact_content_hash": SHA_ARTIFACT,
        "training_dataset_sha256": SHA_DATA,
        "evaluation_dataset_sha256": SHA_EVAL,
        "evaluation_data_reference": {
            "dataset_sha256": SHA_EVAL,
            "training_dataset_sha256": SHA_DATA,
            "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
            "match_ids": ["m1"],
        },
        "evaluation_period_start": datetime(2026, 2, 1, tzinfo=timezone.utc),
        "evaluation_period_end": datetime(2026, 3, 1, tzinfo=timezone.utc),
        "split_policy": {
            "method": "chronological",
            "final_holdout_only": True,
            "early_stopping_dataset": "validation",
            "final_metrics_dataset": "test_only",
        },
        "metrics": {"log_loss": 0.41, "brier_score": 0.13},
        "evaluation_configuration": {
            "metric_set": ["log_loss", "brier_score"],
            "final_holdout_only": True,
        },
        "feature_contracts": {
            "feature_version": "elo-form-v1",
            "schema_version": "feature-schema-v1",
            "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        },
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        "evaluation_status": status,
    }


def test_training_run_identity_is_idempotent_and_immutable():
    session = FakeSession()
    run_id = uuid4()
    values = {
        **training_run_values(run_id),
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
    }
    persist_market_definition(session, MARKET_DEFINITION)

    first = persist_training_run(session, **values)
    second = persist_training_run(session, **values)

    assert first is second
    assert len(session.added) == 2
    with pytest.raises(ValueError, match="is immutable"):
        persist_training_run(
            session,
            **{**values, "configuration_reference": {"configuration": {"seed": 99}}},
        )


def test_model_family_cannot_change_its_market_identity():
    session = FakeSession()
    model_id = uuid4()
    persist_market_definition(session, MARKET_DEFINITION)
    family = persist_model_family(
        session, model_id=model_id, market_identity_sha256=MARKET_DEFINITION.identity_sha256
    )
    session.lookup[(ModelFamily, model_id)] = family

    assert persist_model_family(
        session, model_id=model_id, market_identity_sha256=MARKET_DEFINITION.identity_sha256
    ) is family
    with pytest.raises(ValueError, match="identity is immutable"):
        persist_model_family(session, model_id=model_id)


def test_prediction_rejects_mismatched_market_and_fixture_sport():
    session = FakeSession()
    model_id, match_id, feature_set_id, run_id = uuid4(), uuid4(), uuid4(), uuid4()
    cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc)
    market = persist_market_definition(session, MARKET_DEFINITION)
    family = persist_model_family(
        session, model_id=model_id, market_identity_sha256=MARKET_DEFINITION.identity_sha256
    )
    model = ModelVersion(**model_version_values(model_id, "v1", run_id))
    feature_set = FeatureSet(
        feature_set_id=feature_set_id,
        match_id=match_id,
        feature_version=model.feature_version,
        prediction_cutoff=cutoff,
    )
    match = Match(match_id=match_id, sport="basketball")
    session.lookup.update({
        (ModelFamily, model_id): family,
        (ModelVersion, (model_id, "v1")): model,
        (FeatureSet, feature_set_id): feature_set,
        (Match, match_id): match,
        (type(market), MARKET_DEFINITION.identity_sha256): market,
    })
    values = {
        "prediction_id": uuid4(),
        "match_id": match_id,
        "feature_set_id": feature_set_id,
        "model_id": model_id,
        "model_version": "v1",
        "feature_version": model.feature_version,
        "prediction_cutoff": cutoff,
        "predicted_at": cutoff,
        "prediction": "over_2_5",
        "probabilities": {"over_2_5": 0.6},
        "confidence": 0.6,
        "status": "generated",
    }
    with pytest.raises(ValueError, match="market identity does not match"):
        persist_prediction(session, **values, market_identity_sha256="e" * 64)
    with pytest.raises(ValueError, match="market sport does not match"):
        persist_prediction(session, **values)


def test_model_evaluations_append_without_overwriting_history():
    session = FakeSession()
    run_id, model_id = uuid4(), uuid4()
    model_version = "v1"
    training_run = persist_test_training_run(session, run_id)
    model = ModelVersion(**model_version_values(model_id, model_version, run_id))
    session.lookup[(ModelVersion, (model_id, model_version))] = model
    session.lookup[(TrainingRun, run_id)] = training_run
    family = persist_model_family(
        session, model_id=model_id, market_identity_sha256=MARKET_DEFINITION.identity_sha256
    )
    session.lookup[(type(family), model_id)] = family

    first_values = evaluation_values(model_id, model_version, run_id)
    second_values = evaluation_values(model_id, model_version, run_id)
    first = persist_model_evaluation(session, **first_values)
    second = persist_model_evaluation(session, **second_values)

    assert first.evaluation_id != second.evaluation_id
    assert first.metrics == second.metrics
    assert model.evaluation_status == "passed"
    assert len([item for item in session.added if isinstance(item, ModelEvaluation)]) == 2
    with pytest.raises(ValueError, match="artifact hash"):
        persist_model_evaluation(
            session,
            **{**evaluation_values(model_id, model_version, run_id), "artifact_content_hash": "e" * 64},
        )


def test_model_version_registration_rejects_artifact_hash_mutation():
    session = FakeSession()
    model_id, training_run_id = uuid4(), uuid4()
    model_version = "v1"
    training_run = persist_test_training_run(session, training_run_id)
    model = ModelVersion(**model_version_values(model_id, model_version, training_run_id))
    session.lookup.update({
        (TrainingRun, training_run_id): training_run,
        (ModelVersion, (model_id, model_version)): model,
    })
    family = persist_model_family(
        session, model_id=model_id, market_identity_sha256=MARKET_DEFINITION.identity_sha256
    )
    session.lookup[(type(family), model_id)] = family

    with pytest.raises(ValueError, match="artifact_content_hash does not match"):
        persist_model_version(
            session,
            **{
                **{
                    key: value
                    for key, value in model_version_values(model_id, model_version, training_run_id).items()
                    if key != "market_identity_status"
                },
                "artifact_content_hash": "e" * 64,
            },
        )

    assert model.artifact_content_hash == SHA_ARTIFACT


def test_strict_model_registration_verifies_dataset_artifact_and_configuration(monkeypatch, tmp_path):
    dataset_path = tmp_path / "dataset.parquet"
    dataset_path.write_bytes(b"immutable dataset bytes")
    artifact_path = tmp_path / "model.json"
    artifact_path.write_bytes(b"immutable model bytes")
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    artifact_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    dataset_uri = f"local://models/datasets/{dataset_hash}.parquet"
    artifact_uri = "local://models/artifacts/family/v1/model.json"
    uri_to_path = {dataset_uri: dataset_path, artifact_uri: artifact_path}
    monkeypatch.setattr(ingestion, "resolve_local_artifact_uri", lambda uri: uri_to_path[uri])

    training_run_id, model_id = uuid4(), uuid4()
    feature_versions = ["elo-form-v1"]
    schema_versions = ["feature-schema-v1"]
    code_revision = {"git_commit": "abc123", "source_files_sha256": "e" * 64}
    runtime_versions = {"python": "3.13", "xgboost": "3.4.1"}
    training_data_reference = {
        "training_contract_version": "asof-training-v1",
        "dataset_uri": dataset_uri,
        "dataset_sha256": dataset_hash,
        "training_configuration_sha256": "f" * 64,
        "example_count": 12,
        "prediction_mode": "STRICT_PRE_MATCH",
        "label_market": "O/U_2.5",
        "market_key": "market_1_ou_25",
        "class_order": ["under", "over"],
        "sport_code": MARKET_DEFINITION.sport_code,
        "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        "feature_versions": feature_versions,
        "schema_versions": schema_versions,
        "code_revision": code_revision,
        "runtime_versions": runtime_versions,
    }
    configuration = TrainingConfiguration(
        configuration_version=TRAINING_CONFIGURATION_VERSION,
        algorithm="xgboost.xgb.train",
        model_type="xgboost",
        hyperparameters={"seed": 13},
        random_seed=13,
        feature_names=("home_elo", "away_elo", "home_form_last3", "away_form_last3"),
        target_definition={
            "market": "market_1_ou_25",
            "label_market": "O/U_2.5",
            "class_order": ["under", "over"],
        },
        preprocessing={"missing_values": "replace with zero"},
        split_policy={"method": "chronological"},
        dataset_reference={
            "dataset_uri": dataset_uri,
            "dataset_sha256": dataset_hash,
            "training_run_id": str(training_run_id),
            "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        },
        feature_contracts={
            "feature_versions": feature_versions,
            "schema_versions": schema_versions,
            "market_identity_sha256": MARKET_DEFINITION.identity_sha256,
        },
        code_revision=code_revision,
        runtime_versions=runtime_versions,
        training_timestamp="2026-11-09T12:00:00+00:00",
    ).to_dict()
    configuration_reference = {
        "configuration": configuration,
        "configuration_sha256": hashlib.sha256(
            json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    training_data_reference["training_configuration_sha256"] = configuration_reference[
        "configuration_sha256"
    ]
    session = FakeSession()
    persist_market_definition(session, MARKET_DEFINITION)
    persist_training_run(
        session,
        training_run_id=training_run_id,
        training_data_reference=training_data_reference,
        configuration_reference=configuration_reference,
        configuration_sha256=configuration_reference["configuration_sha256"],
        started_at=datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc),
        finished_at=datetime(2026, 11, 9, 12, 5, tzinfo=timezone.utc),
        market_identity_sha256=MARKET_DEFINITION.identity_sha256,
    )

    model = persist_model_version(
        session,
        model_id=model_id,
        model_version="v1",
        model_type="xgboost",
        feature_version="elo-form-v1",
        training_run_id=training_run_id,
        training_data_reference=training_data_reference,
        artifact_reference=artifact_uri,
        artifact_content_hash=artifact_hash,
        feature_schema_version="feature-schema-v1",
        configuration_reference=configuration_reference,
        market_identity_sha256=MARKET_DEFINITION.identity_sha256,
    )

    assert model.artifact_content_hash == artifact_hash
    assert model.feature_schema_version == "feature-schema-v1"


def test_activation_requires_a_passed_evaluation_and_tracks_family_pointer():
    session = FakeSession()
    run_id, model_id = uuid4(), uuid4()
    model_version = "v1"
    training_run = persist_test_training_run(session, run_id)
    model = ModelVersion(**model_version_values(model_id, model_version, run_id))
    model.evaluation_status = "passed"
    family = persist_model_family(
        session, model_id=model_id, market_identity_sha256=MARKET_DEFINITION.identity_sha256
    )
    session.lookup.update({
        (TrainingRun, run_id): training_run,
        (ModelVersion, (model_id, model_version)): model,
        (type(family), model_id): family,
    })
    failed = ModelEvaluation(**evaluation_values(model_id, model_version, run_id, status="failed"))
    failed.identity_status = "verified"
    session.lookup[(ModelEvaluation, failed.evaluation_id)] = failed

    with pytest.raises(ValueError, match="passed evaluation"):
        activate_model_version(
            session,
            model_id=model_id,
            model_version=model_version,
            evaluation_id=failed.evaluation_id,
            activated_at=datetime.now(timezone.utc),
            activation_reason="test activation",
        )

    passed = ModelEvaluation(**evaluation_values(model_id, model_version, run_id, status="passed"))
    passed.identity_status = "verified"
    session.lookup[(ModelEvaluation, passed.evaluation_id)] = passed
    model.training_data_reference = {
        **model.training_data_reference,
        "synthetic_test_fixture": True,
    }
    with pytest.raises(ValueError, match="synthetic training evidence"):
        activate_model_version(
            session,
            model_id=model_id,
            model_version=model_version,
            evaluation_id=passed.evaluation_id,
            activated_at=datetime.now(timezone.utc),
            activation_reason="synthetic test activation must fail",
        )

    model.training_data_reference.pop("synthetic_test_fixture")
    active = activate_model_version(
        session,
        model_id=model_id,
        model_version=model_version,
        evaluation_id=passed.evaluation_id,
        activated_at=datetime.now(timezone.utc),
        activation_reason="approved evaluation",
    )
    assert isinstance(active, ActiveModel)
    assert active.model_version == model_version
    assert active.evaluation_id == passed.evaluation_id
