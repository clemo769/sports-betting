"""Generate XGBoost predictions and persist them with explicit provenance."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import xgboost as xgb

from src.db.ingestion import persist_prediction_batch
from src.db.models import ModelVersion
from src.db.session import session_scope
from src.features.temporal_contract import validate_prediction_mode, validate_timezone_aware_utc
from src.models.artifact_storage import read_verified_bytes, resolve_local_artifact_uri
from src.models.training_configuration import TrainingConfiguration


FEATURE_COLUMNS = ("home_elo", "away_elo", "home_form_last3", "away_form_last3")
MANIFEST_FIELDS = (
    "prediction_cutoff",
    "feature_generation_version",
    "schema_version",
    "snapshot_id",
    "source_record_ids",
)


def _resolve_local_artifact_uri(reference: str) -> Path:
    return resolve_local_artifact_uri(reference)


def _verified_training_configuration(model: ModelVersion) -> dict[str, Any]:
    reference = model.configuration_reference
    if not isinstance(reference, dict) or not isinstance(reference.get("configuration"), dict):
        raise ValueError("registered model lacks a serialized training configuration")
    configuration = reference["configuration"]
    expected_hash = reference.get("configuration_sha256")
    actual_hash = hashlib.sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if expected_hash != actual_hash:
        raise ValueError("registered model training configuration hash mismatch")
    parsed = TrainingConfiguration.from_dict(configuration)
    if list(parsed.feature_names) != list(FEATURE_COLUMNS):
        raise ValueError("registered model feature ordering does not match the prediction writer")
    return configuration


def _load_manifest(path: Path, match_ids: set[str]) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object keyed by canonical match_id")

    missing = match_ids - manifest.keys()
    extra = manifest.keys() - match_ids
    if missing or extra:
        raise ValueError(
            f"manifest match IDs must exactly match feature rows; missing={sorted(missing)[:3]}, "
            f"extra={sorted(extra)[:3]}"
        )

    for match_id, metadata in manifest.items():
        if not isinstance(metadata, dict):
            raise ValueError(f"manifest entry for {match_id} must be a JSON object")
        absent = [field for field in MANIFEST_FIELDS if field not in metadata]
        if absent:
            raise ValueError(f"manifest entry for {match_id} is missing: {', '.join(absent)}")
        for field in ("feature_generation_version", "schema_version", "snapshot_id"):
            if not isinstance(metadata[field], str) or not metadata[field].strip():
                raise ValueError(f"manifest {field} for {match_id} must be a non-empty string")
        if not isinstance(metadata["source_record_ids"], list):
            raise ValueError(f"manifest source_record_ids for {match_id} must be a list")
        try:
            cutoff = datetime.fromisoformat(str(metadata["prediction_cutoff"]).replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"manifest prediction_cutoff for {match_id} must be an ISO timestamp") from None
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError(f"manifest prediction_cutoff for {match_id} must include a timezone offset")
        metadata["prediction_cutoff"] = cutoff
    return manifest


def persist_predictions(
    features_path: Path,
    manifest_path: Path,
    *,
    model_id: UUID,
    model_version: str,
    decision_threshold: float,
    database_url: str | None = None,
) -> int:
    decision_threshold = float(decision_threshold)
    if not math.isfinite(decision_threshold) or not 0 <= decision_threshold <= 1:
        raise ValueError("decision_threshold must be between 0 and 1")

    features = pd.read_parquet(features_path)
    required_columns = {"match_id", *FEATURE_COLUMNS}
    required_columns.update({
        "prediction_cutoff",
        "prediction_mode",
        "scheduled_event_time",
        "source_record_ids_json",
        "result_observation_ids_json",
        "source_data_reference_json",
        "feature_generation_version",
        "schema_version",
    })
    absent_columns = required_columns.difference(features.columns)
    if absent_columns:
        raise ValueError(f"feature file is missing columns: {', '.join(sorted(absent_columns))}")
    if features["match_id"].isna().any():
        raise ValueError("feature rows require match_id values")
    features = features.copy()
    features["match_id"] = features["match_id"].astype(str)
    if features["match_id"].duplicated().any():
        raise ValueError("feature file contains duplicate match_id values")
    for match_id in features["match_id"]:
        try:
            UUID(match_id)
        except ValueError:
            raise ValueError(f"feature match_id {match_id!r} is not a UUID") from None

    manifest = _load_manifest(manifest_path, set(features["match_id"]))
    feature_contracts = {}
    for _, row in features.iterrows():
        match_id = row["match_id"]
        metadata = manifest[match_id]
        try:
            feature_cutoff = datetime.fromisoformat(
                str(row["prediction_cutoff"]).replace("Z", "+00:00")
            )
            scheduled_event_time = datetime.fromisoformat(
                str(row["scheduled_event_time"]).replace("Z", "+00:00")
            )
        except (TypeError, ValueError):
            raise ValueError(f"feature row {match_id} has invalid temporal timestamps") from None
        feature_cutoff = validate_timezone_aware_utc(feature_cutoff, "feature prediction_cutoff")
        scheduled_event_time = validate_timezone_aware_utc(
            scheduled_event_time, "feature scheduled_event_time"
        )
        mode = validate_prediction_mode(row["prediction_mode"])
        if metadata["prediction_cutoff"].astimezone(timezone.utc) != feature_cutoff:
            raise ValueError(f"manifest cutoff does not match feature row for {match_id}")
        if metadata["feature_generation_version"] != row["feature_generation_version"]:
            raise ValueError(f"manifest feature_generation_version does not match feature row for {match_id}")
        if metadata["schema_version"] != row["schema_version"]:
            raise ValueError(f"manifest schema_version does not match feature row for {match_id}")
        if "prediction_mode" in metadata and validate_prediction_mode(metadata["prediction_mode"]) is not mode:
            raise ValueError(f"manifest prediction_mode does not match feature row for {match_id}")
        if "scheduled_event_time_at_cutoff" in metadata:
            manifest_event_time = datetime.fromisoformat(
                str(metadata["scheduled_event_time_at_cutoff"]).replace("Z", "+00:00")
            )
            if validate_timezone_aware_utc(manifest_event_time, "manifest scheduled_event_time") != scheduled_event_time:
                raise ValueError(f"manifest scheduled event time does not match feature row for {match_id}")

        try:
            source_data_reference = json.loads(str(row["source_data_reference_json"]))
            row_source_record_ids = json.loads(str(row["source_record_ids_json"]))
            row_observation_ids = json.loads(str(row["result_observation_ids_json"]))
        except (TypeError, ValueError):
            raise ValueError(f"feature row {match_id} contains invalid evidence JSON") from None
        if not isinstance(source_data_reference, dict):
            raise ValueError(f"feature row {match_id} source_data_reference must be an object")
        if source_data_reference.get("snapshot_id") != metadata["snapshot_id"]:
            raise ValueError(f"manifest snapshot_id does not match feature evidence for {match_id}")
        if source_data_reference.get("source_record_ids") != metadata["source_record_ids"]:
            raise ValueError(f"manifest source_record_ids do not match feature evidence for {match_id}")
        if source_data_reference.get("source_record_ids") != row_source_record_ids:
            raise ValueError(f"feature source_record_ids_json does not match full evidence for {match_id}")
        if source_data_reference.get("result_observation_ids") != row_observation_ids:
            raise ValueError(f"feature result_observation_ids_json does not match full evidence for {match_id}")
        if source_data_reference.get("prediction_mode") != mode.value:
            raise ValueError(f"feature evidence prediction_mode does not match feature row for {match_id}")
        if validate_timezone_aware_utc(
            datetime.fromisoformat(str(source_data_reference.get("prediction_cutoff")).replace("Z", "+00:00")),
            "source_data_reference prediction_cutoff",
        ) != feature_cutoff:
            raise ValueError(f"feature evidence prediction_cutoff does not match feature row for {match_id}")
        if validate_timezone_aware_utc(
            datetime.fromisoformat(str(source_data_reference.get("scheduled_event_time_at_cutoff")).replace("Z", "+00:00")),
            "source_data_reference scheduled_event_time_at_cutoff",
        ) != scheduled_event_time:
            raise ValueError(f"feature evidence scheduled event time does not match feature row for {match_id}")
        feature_contracts[match_id] = (source_data_reference, mode, scheduled_event_time, feature_cutoff)

    feature_values = features[list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="raise").fillna(0)
    if not np.isfinite(feature_values.to_numpy(dtype=float)).all():
        raise ValueError("feature values must be finite after missing values are filled with zero")

    with session_scope(database_url) as session:
        registered_model = session.get(ModelVersion, (model_id, model_version))
        if registered_model is None:
            raise ValueError(f"registered model {model_id}/{model_version} does not exist")
        if registered_model.model_type != "xgboost":
            raise ValueError(f"model type {registered_model.model_type!r} is not supported")
        if not registered_model.artifact_content_hash:
            raise ValueError("registered model has no artifact hash")
        configuration = _verified_training_configuration(registered_model)
        schema_versions = registered_model.training_data_reference.get("schema_versions", [])
        if (
            not registered_model.feature_schema_version
            or registered_model.feature_schema_version not in schema_versions
            or set(features["schema_version"].astype(str)) != {registered_model.feature_schema_version}
        ):
            raise ValueError("feature file schema does not match the registered model schema")
        artifact_path = _resolve_local_artifact_uri(registered_model.artifact_reference)
        if not artifact_path.is_file():
            raise FileNotFoundError(f"registered model artifact not found: {artifact_path}")
        artifact_content = read_verified_bytes(artifact_path, registered_model.artifact_content_hash)

        booster = xgb.Booster()
        booster.load_model(bytearray(artifact_content))
        model_configuration = configuration["hyperparameters"]
        best_iteration = model_configuration.get("best_iteration")
        if best_iteration is None:
            iteration_range = (0, 0)
        elif isinstance(best_iteration, bool) or not isinstance(best_iteration, int) or best_iteration < 0:
            raise ValueError("registered model best_iteration must be a non-negative integer")
        else:
            iteration_range = (0, best_iteration + 1)
        probabilities = booster.predict(
            xgb.DMatrix(feature_values, feature_names=list(FEATURE_COLUMNS)),
            iteration_range=iteration_range,
        )
        if len(probabilities) != len(features):
            raise ValueError("model output count does not match feature row count")

        predicted_at = datetime.now(timezone.utc)
        for (_, row), probability_over in zip(features.iterrows(), probabilities):
            probability_over = float(probability_over)
            if not math.isfinite(probability_over) or not 0 <= probability_over <= 1:
                raise ValueError("model returned a probability outside [0, 1]")
            match_id = UUID(row["match_id"])
            metadata = manifest[row["match_id"]]
            source_data_reference, prediction_mode, scheduled_event_time, prediction_cutoff = feature_contracts[
                row["match_id"]
            ]
            predicts_over = probability_over >= decision_threshold
            payload = {
                column: None if pd.isna(value) else float(value)
                for column, value in zip(FEATURE_COLUMNS, features.loc[row.name, list(FEATURE_COLUMNS)])
            }
            persist_prediction_batch(
                session,
                match_id=match_id,
                feature_set_id=uuid4(),
                feature_version=registered_model.feature_version,
                feature_version_model=registered_model.feature_version,
                feature_generation_version=metadata["feature_generation_version"],
                source_data_reference=source_data_reference,
                schema_version=metadata["schema_version"],
                feature_payload=payload,
                prediction_mode=prediction_mode.value,
                scheduled_event_time_at_cutoff=scheduled_event_time,
                model_id=registered_model.model_id,
                model_version=registered_model.model_version,
                model_type=registered_model.model_type,
                training_run_id=registered_model.training_run_id,
                training_data_reference=registered_model.training_data_reference,
                artifact_reference=registered_model.artifact_reference,
                configuration_reference=registered_model.configuration_reference,
                evaluation_status=registered_model.evaluation_status,
                artifact_content_hash=registered_model.artifact_content_hash,
                feature_schema_version=registered_model.feature_schema_version,
                prediction_id=uuid4(),
                prediction_cutoff=prediction_cutoff,
                predicted_at=predicted_at,
                prediction="over_2_5" if predicts_over else "under_2_5",
                probabilities={
                    "over_2_5": probability_over,
                    "under_2_5": 1.0 - probability_over,
                },
                confidence=probability_over if predicts_over else 1.0 - probability_over,
                status="generated",
            )
    return len(features)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model-id", required=True, type=UUID)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--decision-threshold", required=True, type=float)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()
    try:
        count = persist_predictions(
            args.features,
            args.manifest,
            model_id=args.model_id,
            model_version=args.model_version,
            decision_threshold=args.decision_threshold,
            database_url=args.database_url,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"predictions_persisted: {count}")


if __name__ == "__main__":
    main()