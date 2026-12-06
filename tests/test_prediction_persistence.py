from datetime import datetime, timezone
import hashlib
import json
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from scripts import persist_predictions
from src.db.models import ModelVersion
from src.models.artifact_storage import sha256_file
from src.models.training_configuration import (
    TRAINING_CONFIGURATION_VERSION,
    TrainingConfiguration,
)


def test_persist_predictions_maps_manifest_features_and_model_output(monkeypatch, tmp_path):
    match_id = uuid4()
    source_record_id = uuid4()
    artifact_path = tmp_path / "baseline.json"
    artifact_path.write_bytes(b"fake xgboost artifact")
    training_configuration = TrainingConfiguration(
        configuration_version=TRAINING_CONFIGURATION_VERSION,
        algorithm="xgboost.xgb.train",
        model_type="xgboost",
        hyperparameters={"best_iteration": 11},
        random_seed=20261109,
        feature_names=tuple(persist_predictions.FEATURE_COLUMNS),
        target_definition={"market": "O/U_2.5", "rule": "total_goals > 2"},
        preprocessing={"missing_value_strategy": "replace with zero"},
        split_policy={"method": "chronological"},
        dataset_reference={
            "dataset_sha256": "a" * 64,
            "dataset_uri": "local://models/datasets/" + "a" * 64 + ".parquet",
        },
        feature_contracts={
            "feature_versions": ["features-v1"],
            "schema_versions": ["feature-schema-v1"],
        },
        code_revision={"source_files_sha256": "b" * 64},
        runtime_versions={"python": "3.13"},
        training_timestamp="2026-01-01T12:00:00+00:00",
    ).to_dict()
    configuration_reference = {
        "configuration": training_configuration,
        "configuration_sha256": hashlib.sha256(
            json.dumps(training_configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    model = SimpleNamespace(
        model_id=uuid4(),
        model_version="v1.0",
        model_type="xgboost",
        feature_version="features-v1",
        training_run_id=uuid4(),
        training_data_reference={"source": "test-run", "schema_versions": ["feature-schema-v1"]},
        artifact_reference="local://models/test/baseline.json",
        artifact_content_hash=sha256_file(artifact_path),
        feature_schema_version="feature-schema-v1",
        configuration_reference=configuration_reference,
        evaluation_status="unevaluated",
    )
    captured = {}

    class FakeSession:
        def get(self, model_type, identity):
            assert model_type is ModelVersion
            assert identity == (model.model_id, model.model_version)
            return model

    class SessionContext:
        def __enter__(self):
            return FakeSession()

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    class FakeBooster:
        def load_model(self, content):
            assert bytes(content) == artifact_path.read_bytes()

        def predict(self, matrix, iteration_range):
            assert matrix[1] == list(persist_predictions.FEATURE_COLUMNS)
            assert iteration_range == (0, 12)
            return np.array([0.7])

    monkeypatch.setattr(persist_predictions, "session_scope", lambda database_url: SessionContext())
    monkeypatch.setattr(persist_predictions, "_resolve_local_artifact_uri", lambda reference: artifact_path)
    monkeypatch.setattr(persist_predictions.xgb, "Booster", FakeBooster)
    monkeypatch.setattr(
        persist_predictions.xgb,
        "DMatrix",
        lambda values, feature_names: (values, feature_names),
    )
    monkeypatch.setattr(
        persist_predictions,
        "persist_prediction_batch",
        lambda session, **kwargs: captured.update(kwargs),
    )

    feature_path = tmp_path / "features.parquet"
    cutoff = "2026-01-01T12:00:00+00:00"
    scheduled_event_time = "2026-01-01T15:00:00+00:00"
    observation_id = uuid4()
    source_availability_evidence = [{
        "source_record_id": str(source_record_id),
        "source": "test-provider",
        "legacy_source_id": "test:1",
        "snapshot_row_identity": "snapshot-row-v1:test-row",
        "snapshot_id": "source-snapshot-1",
        "snapshot_sha256": "a" * 64,
        "availability_basis": "verified_access",
        "source_available_at": "2026-01-01T11:00:00+00:00",
        "availability_status": "verified",
        "row_content_sha256": "b" * 64,
    }]
    target_metadata = {
        "match_id": str(match_id),
        "availability_status": "verified",
        "fields": {
            "scheduled_event_time": {
                "value": scheduled_event_time,
                "status": "source_row_evidence",
                "evidence": [],
            }
        },
    }
    prior_metadata = [{
        "match_id": str(uuid4()),
        "availability_status": "verified",
        "fields": {"scheduled_event_time": {
            "value": "2025-12-01T15:00:00+00:00",
            "status": "source_row_evidence",
            "evidence": [],
        }},
    }]
    result_finality_evidence = [{
        "result_observation_id": str(observation_id),
        "source_record_id": str(source_record_id),
        "finality_status": "final",
        "observation_time_status": "verified",
    }]
    source_record_ids = [str(source_record_id)]
    result_observation_ids = [str(observation_id)]
    snapshot_ids = ["source-snapshot-1"]
    selection_identity = {
        "match_id": str(match_id),
        "prediction_mode": "STRICT_PRE_MATCH",
        "prediction_cutoff": cutoff,
        "scheduled_event_time_at_cutoff": scheduled_event_time,
        "target_match_metadata": target_metadata,
        "prior_match_metadata": prior_metadata,
        "result_finality_evidence": result_finality_evidence,
        "source_availability_evidence": source_availability_evidence,
        "source_record_ids": source_record_ids,
        "result_observation_ids": result_observation_ids,
        "source_snapshot_ids": snapshot_ids,
    }
    selection_hash = hashlib.sha256(
        json.dumps(selection_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    source_data_reference = {
        "snapshot_id": f"asof-selection-sha256:{selection_hash}",
        "prediction_mode": "STRICT_PRE_MATCH",
        "prediction_cutoff": cutoff,
        "scheduled_event_time_at_cutoff": scheduled_event_time,
        "source_record_ids": source_record_ids,
        "snapshot_ids": snapshot_ids,
        "result_observation_ids": result_observation_ids,
        "source_availability_evidence": source_availability_evidence,
        "target_match_metadata": target_metadata,
        "prior_match_metadata": prior_metadata,
        "result_finality_evidence": result_finality_evidence,
    }
    pd.DataFrame([{
        "match_id": str(match_id),
        "home_elo": 1510.0,
        "away_elo": 1490.0,
        "home_form_last3": np.nan,
        "away_form_last3": 1.5,
        "prediction_cutoff": cutoff,
        "prediction_mode": "STRICT_PRE_MATCH",
        "scheduled_event_time": scheduled_event_time,
        "source_record_ids_json": json.dumps(source_record_ids),
        "result_observation_ids_json": json.dumps(result_observation_ids),
        "source_data_reference_json": json.dumps(source_data_reference, sort_keys=True),
        "feature_generation_version": "git:abc123",
        "schema_version": "feature-schema-v1",
    }]).to_parquet(feature_path, index=False)
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        str(match_id): {
                "prediction_cutoff": "2026-01-01T12:00:00Z",
                "feature_generation_version": "git:abc123",
                "schema_version": "feature-schema-v1",
                "snapshot_id": source_data_reference["snapshot_id"],
                "source_record_ids": source_record_ids,
        }
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    count = persist_predictions.persist_predictions(
        feature_path,
        manifest_path,
        model_id=model.model_id,
        model_version=model.model_version,
        decision_threshold=0.8,
        database_url="postgresql://test",
    )

    assert count == 1
    assert captured["match_id"] == match_id
    assert captured["feature_version"] == "features-v1"
    assert captured["feature_generation_version"] == "git:abc123"
    assert captured["prediction_cutoff"] == datetime.fromisoformat(cutoff)
    assert captured["prediction_mode"] == "STRICT_PRE_MATCH"
    assert captured["scheduled_event_time_at_cutoff"] == datetime.fromisoformat(scheduled_event_time)
    assert captured["source_data_reference"] == source_data_reference
    assert captured["artifact_content_hash"] == model.artifact_content_hash
    assert captured["feature_schema_version"] == model.feature_schema_version

    manifest[str(match_id)]["source_record_ids"] = [str(uuid4())]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest source_record_ids do not match feature evidence"):
        persist_predictions.persist_predictions(
            feature_path,
            manifest_path,
            model_id=model.model_id,
            model_version=model.model_version,
            decision_threshold=0.8,
            database_url="postgresql://test",
        )

    manifest[str(match_id)]["source_record_ids"] = source_record_ids
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    artifact_path.write_bytes(b"corrupted model artifact")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        persist_predictions.persist_predictions(
            feature_path,
            manifest_path,
            model_id=model.model_id,
            model_version=model.model_version,
            decision_threshold=0.8,
            database_url="postgresql://test",
        )
    assert captured["feature_payload"] == {
        "home_elo": 1510.0,
        "away_elo": 1490.0,
        "home_form_last3": None,
        "away_form_last3": 1.5,
    }
    assert captured["prediction"] == "under_2_5"
    assert captured["probabilities"]["over_2_5"] == 0.7
    assert captured["probabilities"]["under_2_5"] == pytest.approx(0.3)
    assert captured["confidence"] == pytest.approx(0.3)
    assert captured["status"] == "generated"
