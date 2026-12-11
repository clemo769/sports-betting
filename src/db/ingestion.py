"""Persist linker output without inventing source timestamp semantics."""
from collections import defaultdict
from collections.abc import Iterable, Mapping
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.as_of import AsOfSelectionService
from src.db.match_metadata import refresh_canonical_event_time
from src.db.models import (
    ActiveModel,
    CaptureRun,
    FeatureSet,
    Match,
    MarketDefinition,
    ModelFamily,
    ModelEvaluation,
    ModelVersion,
    Prediction,
    ResultObservation,
    SourceRecord,
    SourceRegistryEntry,
    TrainingRun,
)
from src.db.repositories import MatchRepository, SourceRecordRepository
from src.db.result_finality import (
    capture_observation_time,
    derive_provider_result_finality,
    explicit_non_final_result_evidence,
    validate_observation_finality,
    validate_observation_time_evidence,
)
from src.features.temporal_contract import (
    resolve_source_available_at,
    validate_availability_basis,
    validate_prediction_mode,
    validate_prediction_timing,
    validate_sha256_hash,
    validate_timezone_aware_utc,
)
from src.models.artifact_storage import read_verified_bytes, resolve_local_artifact_uri
from src.models.training_configuration import TrainingConfiguration
from src.market_identity import MarketDefinition as MarketIdentityDefinition
from src.source_evidence import (
    canonical_json_bytes,
    is_evidence_dict,
    is_evidence_list,
    persisted_snapshot_row_id,
)
from src.temporal import PredictionMode


def _require_aware(value: object, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime")
    return value


def _aware_source_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None and value.utcoffset() is not None else None
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None and parsed.utcoffset() is not None else None
    return None


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if math.isnan(value):
            return None
    except (TypeError, ValueError):
        pass
    text_value = str(value)
    return text_value if text_value.strip() else None


def _goal_value(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if math.isnan(value):
            return None
        goals = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if goals < 0 or goals != value:
        raise ValueError(f"goal value must be a non-negative integer, got {value!r}")
    return goals


def _reference_without_team_normalization(raw_reference: Any) -> Any:
    """Normalize adapter-only team alias output for immutability comparison."""
    if raw_reference is None:
        return None
    if isinstance(raw_reference, dict):
        reference = raw_reference
    else:
        try:
            reference = json.loads(str(raw_reference))
        except (TypeError, ValueError):
            return raw_reference
    if not is_evidence_dict(reference):
        return raw_reference
    evidence = reference.get("source_row_evidence")
    if not is_evidence_dict(evidence):
        return canonical_json_bytes(reference)
    adapter = evidence.get("adapter_enrichment")
    if not is_evidence_dict(adapter):
        return canonical_json_bytes(reference)
    normalized_adapter = dict(adapter)
    normalized_adapter.pop("team_identity", None)
    normalized_evidence = dict(evidence)
    normalized_evidence["adapter_enrichment"] = normalized_adapter
    normalized_reference = dict(reference)
    normalized_reference["source_row_evidence"] = normalized_evidence
    return canonical_json_bytes(normalized_reference)


def _require_nonempty(value: Any, field_name: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{field_name} must be a non-empty string")
    return str(value)


def _require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not is_evidence_dict(value):
        raise ValueError(f"{field_name} must be a dictionary")
    return value


def _validate_finality_declaration(declaration: Any, finality: dict[str, Any]) -> None:
    if declaration is None:
        return
    if isinstance(declaration, str):
        try:
            declaration = ast.literal_eval(declaration)
        except (SyntaxError, ValueError):
            raise ValueError("result_finality string must contain a mapping") from None
    if not is_evidence_dict(declaration):
        raise ValueError("result_finality must be a mapping")
    if declaration.get("status") != finality["status"]:
        raise ValueError("adapter result_finality status conflicts with source-row evidence")
    if declaration.get("evidence_basis") not in {None, finality.get("evidence_basis")}:
        raise ValueError("adapter result_finality basis conflicts with source-row evidence")
    if declaration.get("evidence_fields") is not None and declaration.get("evidence_fields") != finality.get("evidence_fields"):
        raise ValueError("adapter result_finality fields conflict with source-row evidence")


def _result_payload_without_capture_time(result_data: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in result_data.items()
        if key not in {"observation_time_evidence", "timestamp_claims"}
    }


def _result_fact_values(result_data: dict[str, Any]) -> dict[str, Any]:
    values = {
        key: result_data.get(key)
        for key in ("home_goals", "away_goals")
        if result_data.get(key) is not None
    }
    stats = result_data.get("fdco_stats")
    if isinstance(stats, dict):
        observed_stats = {key: value for key, value in stats.items() if value is not None}
        if observed_stats:
            values["fdco_stats"] = observed_stats
    return values


def _source_revision(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("source_revision must be a positive integer")
    try:
        revision = int(value)
        integral = float(value) == revision
    except (TypeError, ValueError, OverflowError):
        raise ValueError("source_revision must be a positive integer") from None
    if not integral or revision < 1:
        raise ValueError("source_revision must be a positive integer")
    return revision


def _reference_timestamp(value: Any, field_name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"{field_name} must be an ISO timezone-aware timestamp") from None
    return validate_timezone_aware_utc(value, field_name)


def _reference_source_evidence(source_data_reference: dict[str, Any]) -> dict[str, dict[str, Any]]:
    evidence_by_id: dict[str, dict[str, Any]] = {}

    def add_evidence(item: Any) -> None:
        if not is_evidence_dict(item):
            raise ValueError("source metadata evidence entries must be objects")
        source_record_id = item.get("source_record_id")
        if not isinstance(source_record_id, str) or not source_record_id:
            raise ValueError("source metadata evidence requires source_record_id")
        try:
            UUID(source_record_id)
        except ValueError:
            raise ValueError("source metadata evidence source_record_id must be a UUID") from None
        status = item.get("availability_status")
        if status not in {"verified", "unknown"}:
            raise ValueError("source metadata evidence availability_status must be verified or unknown")
        available_at = item.get("source_available_at")
        normalized_at = _reference_timestamp(available_at, "source_available_at") if available_at is not None else None
        if status == "verified" and normalized_at is None:
            raise ValueError("verified source metadata evidence requires source_available_at")
        if status == "unknown" and normalized_at is not None:
            raise ValueError("unknown source metadata evidence cannot include source_available_at")
        normalized = dict(item)
        normalized["snapshot_id"] = item.get("snapshot_id") or item.get("source_snapshot_id")
        normalized["snapshot_sha256"] = item.get("snapshot_sha256") or item.get("source_snapshot_sha256")
        normalized["_available_at"] = normalized_at
        previous = evidence_by_id.get(source_record_id)
        if previous is not None and (
            previous["availability_status"] != status
            or previous["_available_at"] != normalized_at
            or previous.get("snapshot_id") != normalized.get("snapshot_id")
            or previous.get("snapshot_sha256") != normalized.get("snapshot_sha256")
        ):
            raise ValueError(f"conflicting provenance entries for source_record_id {source_record_id}")
        evidence_by_id[source_record_id] = normalized

    availability_rows = source_data_reference.get("source_availability_evidence")
    if not is_evidence_list(availability_rows):
        raise ValueError("source_data_reference.source_availability_evidence must be a list")
    for item in availability_rows:
        add_evidence(item)

    metadata_values = [source_data_reference.get("target_match_metadata")]
    prior_metadata = source_data_reference.get("prior_match_metadata")
    if not is_evidence_list(prior_metadata):
        raise ValueError("source_data_reference.prior_match_metadata must be a list")
    metadata_values.extend(prior_metadata)
    for metadata in metadata_values:
        if not is_evidence_dict(metadata) or not is_evidence_dict(metadata.get("fields")):
            raise ValueError("match metadata snapshots must contain a fields object")
        for field in metadata["fields"].values():
            if not is_evidence_dict(field) or not is_evidence_list(field.get("evidence")):
                raise ValueError("match metadata fields must contain evidence arrays")
            for item in field["evidence"]:
                add_evidence(item)
    return evidence_by_id


def feature_set_artifact_sha256(
    *,
    match_id: UUID,
    prediction_cutoff: datetime,
    feature_version: str,
    feature_generation_version: str,
    schema_version: str,
    source_data_reference: dict[str, Any],
    feature_payload: dict[str, Any],
    prediction_mode: str | None,
    scheduled_event_time_at_cutoff: datetime | None,
) -> str:
    """Hash the canonical persisted feature payload and its exact temporal/evidence context."""
    payload = {
        "artifact_schema": "feature-set-canonical-json-v1",
        "match_id": str(match_id),
        "prediction_cutoff": validate_timezone_aware_utc(
            prediction_cutoff, "prediction_cutoff"
        ).isoformat(),
        "feature_version": feature_version,
        "feature_generation_version": feature_generation_version,
        "schema_version": schema_version,
        "source_data_reference": source_data_reference,
        "feature_payload": feature_payload,
        "prediction_mode": prediction_mode,
        "scheduled_event_time_at_cutoff": (
            validate_timezone_aware_utc(
                scheduled_event_time_at_cutoff, "scheduled_event_time_at_cutoff"
            ).isoformat()
            if scheduled_event_time_at_cutoff is not None else None
        ),
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _validate_complete_source_reference(
    session: Session,
    *,
    source_data_reference: dict[str, Any],
    match_id: UUID,
    prediction_cutoff: datetime,
    prediction_mode: str | PredictionMode,
    scheduled_event_time_at_cutoff: datetime,
) -> None:
    mode = validate_prediction_mode(prediction_mode)
    cutoff = validate_timezone_aware_utc(prediction_cutoff, "prediction_cutoff")
    scheduled_time = validate_timezone_aware_utc(
        scheduled_event_time_at_cutoff, "scheduled_event_time_at_cutoff"
    )
    if source_data_reference.get("prediction_mode") != mode.value:
        raise ValueError("source_data_reference prediction_mode does not match persistence input")
    if _reference_timestamp(source_data_reference.get("prediction_cutoff"), "source_data_reference.prediction_cutoff") != cutoff:
        raise ValueError("source_data_reference prediction_cutoff does not match persistence input")
    if _reference_timestamp(
        source_data_reference.get("scheduled_event_time_at_cutoff"),
        "source_data_reference.scheduled_event_time_at_cutoff",
    ) != scheduled_time:
        raise ValueError("source_data_reference scheduled event time does not match persistence input")
    if mode is PredictionMode.STRICT_PRE_MATCH and cutoff >= scheduled_time:
        raise ValueError("STRICT_PRE_MATCH requires prediction_cutoff < scheduled_event_time")

    snapshot_id = source_data_reference.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id.startswith("asof-selection-sha256:"):
        raise ValueError("source_data_reference.snapshot_id must identify the as-of selection hash")
    target_metadata = source_data_reference.get("target_match_metadata")
    if not is_evidence_dict(target_metadata) or target_metadata.get("match_id") != str(match_id):
        raise ValueError("source_data_reference target metadata must belong to the persisted match")
    target_fields = target_metadata.get("fields")
    if not is_evidence_dict(target_fields):
        raise ValueError("target metadata fields must be an object")
    target_event_field = target_fields.get("scheduled_event_time")
    if not is_evidence_dict(target_event_field) or target_event_field.get("value") is None:
        raise ValueError("target metadata must contain a resolved scheduled event time")
    if _reference_timestamp(target_event_field["value"], "target metadata scheduled_event_time") != scheduled_time:
        raise ValueError("target metadata scheduled event time does not match the persisted value")

    prior_metadata = source_data_reference["prior_match_metadata"]
    prior_ids: set[str] = set()
    for metadata in prior_metadata:
        if not is_evidence_dict(metadata) or not isinstance(metadata.get("match_id"), str):
            raise ValueError("prior_match_metadata entries require match_id")
        prior_match_id = metadata["match_id"]
        if prior_match_id == str(match_id) or prior_match_id in prior_ids:
            raise ValueError("prior_match_metadata contains the target or duplicate matches")
        prior_ids.add(prior_match_id)
        fields = metadata.get("fields")
        event_field = fields.get("scheduled_event_time") if is_evidence_dict(fields) else None
        if not is_evidence_dict(event_field) or event_field.get("value") is None:
            raise ValueError("prior match metadata requires a resolved scheduled event time")
        event_time = _reference_timestamp(event_field["value"], "prior scheduled_event_time")
        if event_time >= scheduled_time or event_time >= cutoff:
            raise ValueError("prior match event time must precede target event and prediction cutoff")

    source_record_ids = source_data_reference.get("source_record_ids")
    observation_ids = source_data_reference.get("result_observation_ids")
    snapshot_ids = source_data_reference.get("snapshot_ids")
    finality_rows = source_data_reference.get("result_finality_evidence")
    if not is_evidence_list(source_record_ids) or not is_evidence_list(observation_ids) or not is_evidence_list(snapshot_ids):
        raise ValueError("source_data_reference identifiers must be arrays")
    if not is_evidence_list(finality_rows):
        raise ValueError("source_data_reference.result_finality_evidence must be a list")
    if len(set(source_record_ids)) != len(source_record_ids) or len(set(observation_ids)) != len(observation_ids):
        raise ValueError("source_data_reference identifiers must be unique")
    finality_by_id: dict[str, dict[str, Any]] = {}
    for item in finality_rows:
        if not is_evidence_dict(item) or not isinstance(item.get("result_observation_id"), str):
            raise ValueError("result_finality_evidence entries require result_observation_id")
        observation_id = item["result_observation_id"]
        if observation_id in finality_by_id:
            raise ValueError("result_finality_evidence contains duplicate observations")
        finality_by_id[observation_id] = item
    if set(finality_by_id) != set(observation_ids):
        raise ValueError("result_finality_evidence must correspond exactly to result_observation_ids")

    evidence_by_id = _reference_source_evidence(source_data_reference)
    if not set(source_record_ids).issubset(evidence_by_id):
        raise ValueError("source_record_ids are missing availability evidence")
    for source_record_id, item in evidence_by_id.items():
        source_record = session.get(SourceRecord, UUID(source_record_id))
        if source_record is None:
            raise ValueError(f"source_record_id {source_record_id} does not exist")
        if mode is PredictionMode.STRICT_PRE_MATCH and AsOfSelectionService.is_synthetic_source_record(source_record):
            raise ValueError(f"source_record_id {source_record_id} is synthetic and cannot support strict features")
        capture_evidence = item.get("capture_evidence")
        if capture_evidence is not None:
            _validate_capture_evidence(session, source_record, capture_evidence)
        expected_available_at = item["_available_at"]
        actual_available_at, _, _ = AsOfSelectionService.source_record_availability(source_record)
        if actual_available_at != expected_available_at:
            raise ValueError(f"source_record_id {source_record_id} availability differs from feature evidence")
        if item["availability_status"] == "unknown":
            if mode is PredictionMode.STRICT_PRE_MATCH:
                raise ValueError(f"source_record_id {source_record_id} has unknown availability")
        elif expected_available_at is None or expected_available_at > cutoff:
            raise ValueError(f"source_record_id {source_record_id} was unavailable at prediction_cutoff")
        if item.get("snapshot_id") is not None:
            raw_reference = source_record.raw_reference
            if raw_reference is not None:
                try:
                    decoded_reference = json.loads(raw_reference)
                except (TypeError, ValueError):
                    decoded_reference = None
            else:
                decoded_reference = None
            reference = decoded_reference if is_evidence_dict(decoded_reference) else {}
            if reference.get("source_snapshot_id") != item["snapshot_id"]:
                raise ValueError(f"source_record_id {source_record_id} snapshot ID differs from feature evidence")
            reference_sha256 = reference.get("source_snapshot_sha256") or reference.get("snapshot_sha256")
            if reference_sha256 != item.get("snapshot_sha256"):
                raise ValueError(f"source_record_id {source_record_id} snapshot hash differs from feature evidence")
            if item.get("snapshot_row_identity"):
                stored_identity = persisted_snapshot_row_id(
                    source_record.raw_reference,
                    source=source_record.source,
                    legacy_source_id=source_record.source_id,
                    snapshot_id=item["snapshot_id"],
                    snapshot_sha256=item.get("snapshot_sha256"),
                )
                if stored_identity != item["snapshot_row_identity"]:
                    raise ValueError(f"source_record_id {source_record_id} row identity differs from feature evidence")



    capture_metadata = [target_metadata, *prior_metadata]
    verified_capture_references: set[tuple[str, str]] = set()
    for metadata in capture_metadata:
        fields = metadata.get("fields") if is_evidence_dict(metadata) else None
        if not is_evidence_dict(fields):
            continue
        for field in fields.values():
            evidence_rows = field.get("evidence") if is_evidence_dict(field) else None
            if not is_evidence_list(evidence_rows):
                continue
            for evidence in evidence_rows:
                capture_evidence = evidence.get("capture_evidence") if is_evidence_dict(evidence) else None
                source_record_id = evidence.get("source_record_id") if is_evidence_dict(evidence) else None
                if not is_evidence_dict(capture_evidence) or not isinstance(source_record_id, str):
                    continue
                capture_id = capture_evidence.get("capture_id")
                if not isinstance(capture_id, str):
                    raise ValueError("capture evidence requires capture_id")
                key = (source_record_id, capture_id)
                if key in verified_capture_references:
                    continue
                source_record = session.get(SourceRecord, UUID(source_record_id))
                if source_record is None:
                    raise ValueError(f"capture evidence source_record_id {source_record_id} does not exist")
                if mode is PredictionMode.STRICT_PRE_MATCH and AsOfSelectionService.is_synthetic_source_record(source_record):
                    raise ValueError(f"source_record_id {source_record_id} is synthetic and cannot support strict features")
                _validate_capture_evidence(session, source_record, capture_evidence)
                verified_capture_references.add(key)

    for observation_id, item in finality_by_id.items():
        try:
            observation_uuid = UUID(observation_id)
        except ValueError:
            raise ValueError("result_observation_id must be a UUID") from None
        observation = session.get(ResultObservation, observation_uuid)
        if observation is None:
            raise ValueError(f"result_observation_id {observation_id} does not exist")
        if observation.match_id not in {UUID(value) for value in prior_ids}:
            raise ValueError("result observation match is absent from prior_match_metadata")
        if item.get("source_record_id") != (str(observation.source_record_id) if observation.source_record_id else None):
            raise ValueError("result finality evidence source_record_id does not match the observation")
        source_record = (
            session.get(SourceRecord, observation.source_record_id)
            if observation.source_record_id else None
        )
        finality = validate_observation_finality(observation.result_data, source_record)
        observation_time_status = validate_observation_time_evidence(observation.result_data, observation.observed_at)
        if item.get("finality_status") != finality["status"]:
            raise ValueError("result finality evidence does not match the persisted observation")
        if item.get("observation_time_status") != observation_time_status:
            raise ValueError("result observation-time evidence does not match the persisted observation")
        if mode is PredictionMode.STRICT_PRE_MATCH and (
            finality["status"] != "final" or observation_time_status != "verified"
        ):
            raise ValueError("STRICT_PRE_MATCH requires final results and verified observation time")
        if observation.observed_at > cutoff:
            raise ValueError(f"result_observation_id {observation_id} is after prediction_cutoff")

    identity: dict[str, Any] = {
        "match_id": str(match_id),
        "prediction_mode": mode.value,
        "prediction_cutoff": cutoff.isoformat(),
        "scheduled_event_time_at_cutoff": scheduled_time.isoformat(),
        "target_match_metadata": target_metadata,
        "prior_match_metadata": prior_metadata,
        "result_finality_evidence": finality_rows,
        "source_availability_evidence": source_data_reference["source_availability_evidence"],
        "source_record_ids": source_record_ids,
        "result_observation_ids": observation_ids,
        "source_snapshot_ids": snapshot_ids,
    }
    computed_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if snapshot_id != f"asof-selection-sha256:{computed_hash}":
        raise ValueError("source_data_reference selection hash does not match its evidence")


def _validate_capture_evidence(
    session: Session,
    source_record: SourceRecord,
    capture_evidence: object,
) -> None:
    if not is_evidence_dict(capture_evidence) or capture_evidence.get("schema_version") != "source-capture-evidence-v1":
        raise ValueError("capture_evidence has an unsupported schema")
    try:
        capture_id = UUID(str(capture_evidence.get("capture_id")))
    except (TypeError, ValueError):
        raise ValueError("capture_evidence.capture_id must be a UUID") from None
    capture = session.get(CaptureRun, capture_id)
    if capture is None or capture.status != "succeeded":
        raise ValueError("capture_evidence must reference a persisted successful capture")
    source_id = str(source_record.source_record_id)
    if source_id not in capture.source_record_ids:
        raise ValueError("capture run does not reference the source record")
    registration = session.get(SourceRegistryEntry, capture.source_key)
    if registration is None:
        raise ValueError("capture source registration is missing")

    expected_fields = {
        "capture_id": str(capture.capture_id),
        "source_key": capture.source_key,
        "manifest_sha256": capture.manifest_sha256,
        "snapshot_sha256": capture.snapshot_sha256,
        "manifest_path": str(Path(capture.manifest_path).resolve()) if capture.manifest_path else None,
        "reliability_class": registration.reliability_class,
        "provenance_class": registration.provenance_class,
    }
    mismatched_fields = [
        key for key, value in expected_fields.items()
        if capture_evidence.get(key) != value
    ]
    if mismatched_fields:
        raise ValueError(
            "capture_evidence does not match the persisted capture and registry: "
            + ", ".join(mismatched_fields)
        )
    observed_at = _reference_timestamp(
        capture_evidence.get("capture_observed_at"), "capture_evidence.capture_observed_at"
    )
    if observed_at != validate_timezone_aware_utc(capture.capture_observed_at, "capture_run.capture_observed_at"):
        raise ValueError("capture_evidence.capture_observed_at differs from the persisted capture")
    if not isinstance(capture_evidence.get("synthetic_test_fixture"), bool):
        raise ValueError("capture_evidence.synthetic_test_fixture must be boolean")

    reference = AsOfSelectionService._raw_reference(source_record)
    if reference.get("capture_evidence") != dict(capture_evidence):
        raise ValueError("capture_evidence differs from the immutable source record reference")
    if not capture.manifest_path or not capture.manifest_sha256:
        raise ValueError("persisted capture is missing its manifest identity")
    manifest_path = Path(capture.manifest_path)
    manifest_hash = capture.manifest_sha256
    manifest_bytes = read_verified_bytes(manifest_path, manifest_hash)
    sidecar_path = manifest_path.with_suffix(manifest_path.suffix + ".sha256")
    if not sidecar_path.is_file() or sidecar_path.read_text(encoding="ascii").strip() != manifest_hash:
        raise ValueError("capture manifest hash sidecar is missing or inconsistent")
    manifest = json.loads(manifest_bytes)
    if (
        not is_evidence_dict(manifest)
        or manifest.get("capture_id") != str(capture_id)
        or manifest.get("source_key") != capture.source_key
        or manifest.get("status") != "succeeded"
        or manifest.get("manifest_version") != "source-capture-run-v1"
        or manifest.get("snapshot_sha256") != capture.snapshot_sha256
    ):
        raise ValueError("capture manifest does not match the persisted capture run")
    metadata = manifest.get("metadata") if is_evidence_dict(manifest.get("metadata")) else {}
    expected_synthetic = bool(metadata.get("synthetic_test_fixture")) or any(
        "synthetic" in value.casefold()
        for value in (registration.reliability_class, registration.provenance_class)
    )
    if capture_evidence.get("synthetic_test_fixture") is not expected_synthetic:
        raise ValueError("capture synthetic classification does not match its registry and manifest")
    if not capture.snapshot_path or not capture.snapshot_sha256:
        raise ValueError("persisted capture is missing its snapshot identity")
    snapshot_bytes = read_verified_bytes(Path(capture.snapshot_path), capture.snapshot_sha256)
    if not snapshot_bytes:
        raise ValueError("captured source snapshot cannot be empty")


def _validate_source_availability(
    session: Session,
    source_record_ids: list[Any],
    prediction_cutoff: datetime,
    prediction_mode: PredictionMode | None = None,
    source_data_reference: dict[str, Any] | None = None,
) -> None:
    evidence_by_id = (
        _reference_source_evidence(source_data_reference)
        if source_data_reference is not None and prediction_mode is not None
        else {}
    )
    for source_record_id in source_record_ids:
        if not isinstance(source_record_id, str):
            raise ValueError("source_data_reference.source_record_ids must contain UUID strings")
        try:
            source_record_uuid = UUID(source_record_id)
        except ValueError:
            raise ValueError(
                f"source_data_reference contains invalid source_record_id {source_record_id!r}"
            ) from None
        source_record = session.get(SourceRecord, source_record_uuid)
        if source_record is None:
            raise ValueError(f"source_record_id {source_record_id} does not exist")
        if prediction_mode is not None:
            resolved_at, _, _ = AsOfSelectionService.source_record_availability(source_record)
            if resolved_at is None:
                if (
                    prediction_mode is PredictionMode.RETROSPECTIVE_RESEARCH
                    and evidence_by_id.get(source_record_id, {}).get("availability_status") == "unknown"
                ):
                    continue
                raise ValueError(
                    f"source_record_id {source_record_id} has unverified or conflicting availability"
                )
            if source_record.source_available_ts is None or resolved_at != source_record.source_available_ts:
                raise ValueError(
                    f"source_record_id {source_record_id} has unverified or conflicting availability"
                )
        if source_record.source_available_ts is None:
            if (
                prediction_mode is PredictionMode.RETROSPECTIVE_RESEARCH
                and evidence_by_id.get(source_record_id, {}).get("availability_status") == "unknown"
            ):
                continue
            raise ValueError(f"source_record_id {source_record_id} has unknown availability")
        available_at = _require_aware(
            source_record.source_available_ts,
            f"source_record_id {source_record_id} source_available_ts",
        )
        if available_at > prediction_cutoff:
            raise ValueError(
                f"source_record_id {source_record_id} was unavailable at prediction_cutoff"
            )


def persist_feature_set(
    session: Session,
    *,
    feature_set_id: UUID,
    match_id: UUID,
    prediction_cutoff: datetime,
    feature_version: str,
    feature_generation_version: str,
    source_data_reference: dict[str, Any],
    schema_version: str,
    feature_payload: dict[str, Any],
    prediction_mode: str | PredictionMode | None = None,
    scheduled_event_time_at_cutoff: datetime | None = None,
    artifact_content_hash: str | None = None,
) -> FeatureSet:
    """Persist one immutable feature-set instance tied to a match and cutoff."""
    prediction_cutoff = _require_aware(prediction_cutoff, "prediction_cutoff")
    feature_version = _require_nonempty(feature_version, "feature_version")
    feature_generation_version = _require_nonempty(
        feature_generation_version, "feature_generation_version"
    )
    schema_version = _require_nonempty(schema_version, "schema_version")
    source_data_reference = _require_mapping(source_data_reference, "source_data_reference")
    feature_payload = _require_mapping(feature_payload, "feature_payload")
    snapshot_id = source_data_reference.get("snapshot_id")
    source_record_ids = source_data_reference.get("source_record_ids")
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise ValueError("source_data_reference.snapshot_id must be a non-empty string")
    if not is_evidence_list(source_record_ids):
        raise ValueError("source_data_reference.source_record_ids must be a list")
    mode = validate_prediction_mode(prediction_mode) if prediction_mode is not None else None
    if ("prediction_mode" in source_data_reference) != (mode is not None):
        raise ValueError("prediction_mode must be supplied explicitly for evidence-aware feature sets")
    if mode is not None:
        if scheduled_event_time_at_cutoff is None:
            raise ValueError("evidence-aware feature sets require scheduled_event_time_at_cutoff")
        _validate_complete_source_reference(
            session,
            source_data_reference=source_data_reference,
            match_id=match_id,
            prediction_cutoff=prediction_cutoff,
            prediction_mode=mode,
            scheduled_event_time_at_cutoff=scheduled_event_time_at_cutoff,
        )
    else:
        scheduled_event_time_at_cutoff = None
    computed_artifact_hash = feature_set_artifact_sha256(
        match_id=match_id,
        prediction_cutoff=prediction_cutoff,
        feature_version=feature_version,
        feature_generation_version=feature_generation_version,
        schema_version=schema_version,
        source_data_reference=source_data_reference,
        feature_payload=feature_payload,
        prediction_mode=mode.value if mode is not None else None,
        scheduled_event_time_at_cutoff=scheduled_event_time_at_cutoff,
    )
    if artifact_content_hash is not None and artifact_content_hash != computed_artifact_hash:
        raise ValueError("feature artifact hash does not match canonical feature-set content")
    artifact_content_hash = computed_artifact_hash
    _validate_source_availability(
        session,
        source_record_ids,
        prediction_cutoff,
        mode,
        source_data_reference,
    )

    existing = session.get(FeatureSet, feature_set_id)
    if existing is not None:
        immutable_fields: dict[str, object] = {
            "match_id": match_id,
            "prediction_cutoff": prediction_cutoff,
            "feature_version": feature_version,
            "feature_generation_version": feature_generation_version,
            "source_data_reference": source_data_reference,
            "schema_version": schema_version,
            "feature_payload": feature_payload,
            "prediction_mode": mode.value if mode is not None else None,
            "scheduled_event_time_at_cutoff": scheduled_event_time_at_cutoff,
        }
        if existing.artifact_content_hash is not None:
            immutable_fields["artifact_content_hash"] = artifact_content_hash
        for field_name, expected_value in immutable_fields.items():
            if getattr(existing, field_name) != expected_value:
                raise ValueError(
                    f"feature set {feature_set_id} is immutable: "
                    f"{field_name} does not match the stored value"
                )
        return existing

    item = FeatureSet(
        feature_set_id=feature_set_id,
        match_id=match_id,
        prediction_cutoff=prediction_cutoff,
        feature_version=feature_version,
        feature_generation_version=feature_generation_version,
        source_data_reference=source_data_reference,
        schema_version=schema_version,
        feature_payload=feature_payload,
        prediction_mode=mode.value if mode is not None else None,
        scheduled_event_time_at_cutoff=scheduled_event_time_at_cutoff,
        artifact_content_hash=artifact_content_hash,
    )
    session.add(item)
    session.flush()
    return item


def persist_market_definition(
    session: Session,
    definition: MarketIdentityDefinition,
) -> MarketDefinition:
    """Persist one canonical market definition without creating identity duplicates."""
    identity = definition.canonical_identity()
    values: dict[str, Any] = {
        "identity_sha256": definition.identity_sha256,
        "sport_code": definition.sport_code,
        "market_code": definition.market_code,
        "identity_spec_version": definition.identity_spec_version,
        "canonical_variant": identity["variant_parameters"],
    }
    existing = session.get(MarketDefinition, definition.identity_sha256)
    if existing is not None:
        for field_name, expected_value in values.items():
            if getattr(existing, field_name) != expected_value:
                raise ValueError(f"market definition {definition.identity_sha256} is immutable")
        return existing
    equivalent = session.scalar(select(MarketDefinition).where(
        MarketDefinition.sport_code == definition.sport_code,
        MarketDefinition.market_code == definition.market_code,
        MarketDefinition.identity_spec_version == definition.identity_spec_version,
        MarketDefinition.canonical_variant == identity["variant_parameters"],
    ))
    if equivalent is not None:
        raise ValueError("canonical market definition already exists under a different identity hash")
    item = MarketDefinition(**values)
    session.add(item)
    session.flush()
    return item


def persist_model_family(
    session: Session,
    *,
    model_id: UUID,
    market_identity_sha256: str | None = None,
) -> ModelFamily:
    """Bind an existing family ID to one immutable market or preserve it as unknown."""
    market_identity_sha256 = validate_sha256_hash(market_identity_sha256, "market_identity_sha256")
    identity_status = "verified" if market_identity_sha256 is not None else "unknown"
    if market_identity_sha256 is not None:
        market_definition = session.get(MarketDefinition, market_identity_sha256)
        if market_definition is None:
            raise ValueError(f"market identity {market_identity_sha256} does not exist")
    existing = session.get(ModelFamily, model_id)
    if existing is not None:
        if (
            existing.market_identity_sha256 != market_identity_sha256
            or existing.identity_status != identity_status
        ):
            raise ValueError(f"model family {model_id} identity is immutable")
        return existing
    item = ModelFamily(
        model_id=model_id,
        market_identity_sha256=market_identity_sha256,
        identity_status=identity_status,
    )
    session.add(item)
    session.flush()
    return item


def persist_training_run(
    session: Session,
    *,
    training_run_id: UUID,
    training_data_reference: dict[str, Any],
    configuration_reference: dict[str, Any],
    configuration_sha256: str,
    started_at: datetime,
    finished_at: datetime,
    market_identity_sha256: str | None = None,
) -> TrainingRun:
    """Persist immutable training inputs and configuration before model registration."""
    training_data_reference = _require_mapping(training_data_reference, "training_data_reference")
    configuration_reference = _require_mapping(configuration_reference, "configuration_reference")
    validated_configuration_sha256 = validate_sha256_hash(configuration_sha256, "configuration_sha256")
    if validated_configuration_sha256 is None:
        raise ValueError("configuration_sha256 is required")
    configuration_sha256 = validated_configuration_sha256
    started_at = validate_timezone_aware_utc(started_at, "training_run.started_at")
    finished_at = validate_timezone_aware_utc(finished_at, "training_run.finished_at")
    if finished_at < started_at:
        raise ValueError("training_run.finished_at cannot precede started_at")
    dataset_sha256 = validate_sha256_hash(
        training_data_reference.get("dataset_sha256"), "dataset_sha256"
    )
    market_identity_sha256 = validate_sha256_hash(
        market_identity_sha256, "market_identity_sha256"
    )
    dataset_uri = training_data_reference.get("dataset_uri")
    if dataset_sha256 is None or not isinstance(dataset_uri, str) or not dataset_uri.startswith("local://"):
        raise ValueError("strict training runs require a local content-addressed dataset URI")

    existing = session.get(TrainingRun, training_run_id)
    identity_status = "verified" if market_identity_sha256 is not None else "unknown"
    if market_identity_sha256 is not None:
        market_definition = session.get(MarketDefinition, market_identity_sha256)
        if market_definition is None:
            raise ValueError(f"market identity {market_identity_sha256} does not exist")
        if (
            training_data_reference.get("market_identity_sha256") != market_identity_sha256
            or training_data_reference.get("sport_code") != market_definition.sport_code
        ):
            raise ValueError("training run sport/market identity does not match the dataset reference")
    immutable_values: dict[str, Any] = {
        "dataset_sha256": dataset_sha256,
        "dataset_uri": dataset_uri,
        "market_identity_sha256": market_identity_sha256,
        "identity_status": identity_status,
        "training_data_reference": training_data_reference,
        "configuration_reference": configuration_reference,
        "configuration_sha256": configuration_sha256,
        "status": "completed" if identity_status == "verified" else "legacy_unverified",
        "started_at": started_at,
        "finished_at": finished_at,
    }
    if existing is not None:
        for field_name, expected_value in immutable_values.items():
            if getattr(existing, field_name) != expected_value:
                raise ValueError(f"training run {training_run_id} is immutable: {field_name} differs")
        return existing

    item = TrainingRun(training_run_id=training_run_id, **immutable_values)
    session.add(item)
    session.flush()
    return item


def persist_model_version(
    session: Session,
    *,
    model_id: UUID,
    model_version: str,
    model_type: str,
    feature_version: str,
    training_run_id: UUID,
    training_data_reference: dict[str, Any],
    artifact_reference: str,
    configuration_reference: dict[str, Any] | None = None,
    evaluation_status: str = "unevaluated",
    artifact_content_hash: str | None = None,
    feature_schema_version: str | None = None,
    market_identity_sha256: str | None = None,
) -> ModelVersion:
    """Persist one model version in the model family registry."""
    model_version = _require_nonempty(model_version, "model_version")
    model_type = _require_nonempty(model_type, "model_type")
    feature_version = _require_nonempty(feature_version, "feature_version")
    artifact_reference = _require_nonempty(artifact_reference, "artifact_reference")
    artifact_content_hash = validate_sha256_hash(artifact_content_hash, "artifact_content_hash")
    market_identity_sha256 = validate_sha256_hash(
        market_identity_sha256, "market_identity_sha256"
    )
    identity_status = "verified" if market_identity_sha256 is not None else "unknown"
    if feature_schema_version is not None:
        feature_schema_version = _require_nonempty(feature_schema_version, "feature_schema_version")
    training_data_reference = _require_mapping(training_data_reference, "training_data_reference")
    if configuration_reference is not None:
        configuration_reference = _require_mapping(
            configuration_reference, "configuration_reference"
        )
    allowed_statuses = {"unevaluated", "passed", "failed", "retired"}
    if evaluation_status not in allowed_statuses:
        raise ValueError(
            f"evaluation_status must be one of {sorted(allowed_statuses)}, got {evaluation_status!r}"
        )
    if artifact_content_hash is not None and evaluation_status != "unevaluated":
        raise ValueError("strict model evaluation status can only change through model evaluation records")
    if artifact_content_hash is not None and session.get(ModelVersion, (model_id, model_version)) is None:
        if feature_schema_version is None:
            raise ValueError("strict model registration requires feature_schema_version")
        if market_identity_sha256 is None:
            raise ValueError("strict model registration requires a verified market identity")
        if (
            training_data_reference.get("training_contract_version") != "asof-training-v1"
            or training_data_reference.get("prediction_mode") != PredictionMode.STRICT_PRE_MATCH.value
            or not isinstance(training_data_reference.get("label_market"), str)
            or not training_data_reference.get("label_market")
            or not isinstance(training_data_reference.get("market_key"), str)
            or not isinstance(training_data_reference.get("class_order"), list)
            or len(training_data_reference.get("class_order", [])) < 2
            or training_data_reference.get("feature_versions") != [feature_version]
            or training_data_reference.get("schema_versions") != [feature_schema_version]
            or training_data_reference.get("market_identity_sha256") != market_identity_sha256
        ):
            raise ValueError("strict model registration requires a complete compatible training reference")
        configuration = configuration_reference.get("configuration") if configuration_reference else None
        configuration_sha256 = configuration_reference.get("configuration_sha256") if configuration_reference else None
        if not is_evidence_dict(configuration):
            raise ValueError("strict model registration requires a serialized training configuration")
        serialized_configuration = json.dumps(
            configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if hashlib.sha256(serialized_configuration).hexdigest() != configuration_sha256:
            raise ValueError("training configuration hash does not match serialized content")
        parsed_configuration = TrainingConfiguration.from_dict(configuration)
        if (
            parsed_configuration.model_type != model_type
            or parsed_configuration.dataset_reference.get("dataset_sha256")
            != training_data_reference.get("dataset_sha256")
            or parsed_configuration.dataset_reference.get("dataset_uri")
            != training_data_reference.get("dataset_uri")
            or parsed_configuration.dataset_reference.get("training_run_id")
            != str(training_run_id)
            or parsed_configuration.feature_contracts.get("feature_versions") != [feature_version]
            or parsed_configuration.feature_contracts.get("schema_versions") != [feature_schema_version]
            or parsed_configuration.feature_contracts.get("market_identity_sha256") != market_identity_sha256
            or training_data_reference.get("training_configuration_sha256") != configuration_sha256
            or training_data_reference.get("code_revision") != parsed_configuration.code_revision
            or training_data_reference.get("runtime_versions") != parsed_configuration.runtime_versions
        ):
            raise ValueError("model registration lineage does not match its training configuration")
        dataset_reference = training_data_reference.get("dataset_uri")
        dataset_content = read_verified_bytes(
            resolve_local_artifact_uri(dataset_reference),
            training_data_reference.get("dataset_sha256"),
        )
        if not dataset_content:
            raise ValueError("registered training dataset cannot be empty")
        read_verified_bytes(
            resolve_local_artifact_uri(artifact_reference),
            artifact_content_hash,
        )

    existing = session.get(ModelVersion, (model_id, model_version))
    if existing is not None:
        immutable_fields: dict[str, object] = {
            "model_type": model_type,
            "feature_version": feature_version,
            "training_run_id": training_run_id,
            "training_data_reference": training_data_reference,
            "artifact_reference": artifact_reference,
            "artifact_content_hash": artifact_content_hash,
            "feature_schema_version": feature_schema_version,
            "market_identity_sha256": market_identity_sha256,
            "market_identity_status": identity_status,
            "configuration_reference": configuration_reference,
        }
        for field_name, expected_value in immutable_fields.items():
            if getattr(existing, field_name) != expected_value:
                raise ValueError(
                    f"model version {model_id}/{model_version} is immutable: "
                    f"{field_name} does not match the registered value"
                )
        if artifact_content_hash is not None:
            training_run = session.get(TrainingRun, training_run_id)
            if training_run is None or training_run.status != "completed":
                raise ValueError("strict model registration requires a completed training_run")
            if (
                training_run.training_data_reference != training_data_reference
                or training_run.configuration_reference != configuration_reference
            ):
                raise ValueError("registered model lineage does not match its training_run")
        if existing.evaluation_status == "retired" and evaluation_status != "retired":
            raise ValueError("retired model versions cannot return to an earlier lifecycle state")
        if evaluation_status != "unevaluated" and existing.evaluation_status != evaluation_status:
            existing.evaluation_status = evaluation_status
            session.flush()
        return existing

    training_run = session.get(TrainingRun, training_run_id)
    if training_run is None:
        if artifact_content_hash is not None or feature_schema_version is not None or market_identity_sha256 is not None:
            raise ValueError("strict model registration requires a persisted training_run")
        legacy_run = TrainingRun(
            training_run_id=training_run_id,
            training_data_reference={"lineage_status": "legacy_unverified"},
            status="legacy_unverified",
        )
        session.add(legacy_run)
        session.flush()
    elif artifact_content_hash is not None:
        if training_run.status != "completed":
            raise ValueError("strict model registration requires a completed training_run")
        if (
            training_run.market_identity_sha256 != market_identity_sha256
            or training_run.identity_status != "verified"
            or training_run.training_data_reference != training_data_reference
        ):
            raise ValueError("model training_data_reference must match the persisted training_run")
        if training_run.configuration_reference != configuration_reference:
            raise ValueError("model configuration_reference must match the persisted training_run")

    family = persist_model_family(
        session,
        model_id=model_id,
        market_identity_sha256=market_identity_sha256,
    )
    if family.identity_status != identity_status:
        raise ValueError("model family identity status differs from model version")

    item = ModelVersion(
        model_id=model_id,
        model_version=model_version,
        model_type=model_type,
        feature_version=feature_version,
        market_identity_sha256=market_identity_sha256,
        market_identity_status=identity_status,
        training_run_id=training_run_id,
        training_data_reference=training_data_reference,
        artifact_reference=artifact_reference,
        artifact_content_hash=artifact_content_hash,
        feature_schema_version=feature_schema_version,
        configuration_reference=configuration_reference,
        evaluation_status=evaluation_status,
    )
    session.add(item)
    session.flush()
    return item


def persist_prediction(
    session: Session,
    *,
    prediction_id: UUID,
    match_id: UUID,
    feature_set_id: UUID,
    model_id: UUID,
    model_version: str,
    feature_version: str,
    prediction_cutoff: datetime,
    predicted_at: datetime,
    prediction: str,
    probabilities: dict[str, Any],
    confidence: float | None,
    status: str,
    prediction_mode: str | PredictionMode | None = None,
    market_identity_sha256: str | None = None,
    sport_code: str | None = None,
) -> Prediction:
    """Persist one prediction for a match using a specific feature-set and model revision."""
    prediction_cutoff = _require_aware(prediction_cutoff, "prediction_cutoff")
    predicted_at = _require_aware(predicted_at, "predicted_at")
    model_version = _require_nonempty(model_version, "model_version")
    feature_version = _require_nonempty(feature_version, "feature_version")
    prediction_text = _require_nonempty(prediction, "prediction")
    probabilities = _require_mapping(probabilities, "probabilities")

    feature_set = session.get(FeatureSet, feature_set_id)
    if feature_set is None:
        raise ValueError(f"feature_set_id {feature_set_id} does not exist")
    if feature_set.match_id != match_id:
        raise ValueError("feature_set_id must belong to the same match as the prediction")
    if feature_set.feature_version != feature_version:
        raise ValueError("prediction feature_version must match the referenced feature_set")
    if feature_set.prediction_cutoff != prediction_cutoff:
        raise ValueError("prediction_cutoff must match the referenced feature_set")
    mode = validate_prediction_mode(prediction_mode) if prediction_mode is not None else None
    if feature_set.prediction_mode is not None and mode is None:
        raise ValueError("prediction_mode is required to match the referenced feature_set")
    if feature_set.prediction_mode != (mode.value if mode is not None else None):
        raise ValueError("prediction_mode must match the referenced feature_set")
    if mode is PredictionMode.STRICT_PRE_MATCH:
        if feature_set.scheduled_event_time_at_cutoff is None:
            raise ValueError("strict feature set is missing scheduled_event_time_at_cutoff")
        validate_prediction_timing(
            mode,
            prediction_cutoff,
            feature_set.scheduled_event_time_at_cutoff,
            predicted_at,
        )

    model_record = session.get(ModelVersion, (model_id, model_version))
    if model_record is None:
        raise ValueError(f"model version {model_id}/{model_version} does not exist")
    if model_record.feature_version != feature_version:
        raise ValueError("prediction feature_version must match the referenced model version")
    family = session.get(ModelFamily, model_id)
    identity_sha256 = market_identity_sha256
    prediction_sport = sport_code
    if family is not None and family.identity_status == "verified":
        if (
            model_record.market_identity_status != "verified"
            or model_record.market_identity_sha256 != family.market_identity_sha256
        ):
            raise ValueError("prediction model version market identity differs from its family")
        if identity_sha256 is not None and identity_sha256 != family.market_identity_sha256:
            raise ValueError("prediction market identity does not match the model version")
        identity_sha256 = family.market_identity_sha256
        market_definition = session.get(MarketDefinition, identity_sha256)
        match = session.get(Match, match_id)
        if market_definition is None or match is None or market_definition.sport_code != match.sport:
            raise ValueError("prediction market sport does not match the target fixture")
        if prediction_sport is not None and prediction_sport != match.sport:
            raise ValueError("prediction sport_code does not match the target fixture")
        prediction_sport = match.sport
        identity_status = "verified"
    else:
        if identity_sha256 is not None or prediction_sport is not None:
            raise ValueError("unclassified model families cannot generate verified-market predictions")
        identity_status = "unknown"
    if mode is PredictionMode.STRICT_PRE_MATCH and (
        not model_record.artifact_content_hash or identity_status != "verified"
    ):
        raise ValueError("strict predictions require a verified market identity and model artifact hash")

    allowed_statuses = {"generated", "superseded", "invalid", "published"}
    if status not in allowed_statuses:
        raise ValueError(f"status must be one of {sorted(allowed_statuses)}, got {status!r}")
    if confidence is not None:
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            raise ValueError("confidence must be numeric or None") from None
        if not math.isfinite(confidence_value) or confidence_value < 0 or confidence_value > 1:
            raise ValueError("confidence must be between 0 and 1")
    else:
        confidence_value = None

    existing = session.get(Prediction, prediction_id)
    if existing is not None:
        immutable_fields: dict[str, object] = {
            "match_id": match_id,
            "feature_set_id": feature_set_id,
            "model_id": model_id,
            "model_version": model_version,
            "feature_version": feature_version,
            "prediction_cutoff": prediction_cutoff,
            "predicted_at": predicted_at,
            "prediction": prediction_text,
            "probabilities": probabilities,
            "confidence": confidence_value,
            "status": status,
            "prediction_mode": mode.value if mode is not None else None,
            "market_identity_sha256": identity_sha256,
            "sport_code": prediction_sport,
            "market_identity_status": identity_status,
        }
        for field_name, expected_value in immutable_fields.items():
            if getattr(existing, field_name) != expected_value:
                raise ValueError(
                    f"prediction {prediction_id} is immutable: "
                    f"{field_name} does not match the stored value"
                )
        return existing

    item = Prediction(
        prediction_id=prediction_id,
        match_id=match_id,
        feature_set_id=feature_set_id,
        model_id=model_id,
        model_version=model_version,
        feature_version=feature_version,
        prediction_cutoff=prediction_cutoff,
        predicted_at=predicted_at,
        prediction=prediction_text,
        probabilities=probabilities,
        confidence=confidence_value,
        status=status,
        prediction_mode=mode.value if mode is not None else None,
        sport_code=prediction_sport,
        market_identity_sha256=identity_sha256,
        market_identity_status=identity_status,
    )
    session.add(item)
    session.flush()
    return item


def persist_prediction_batch(
    session: Session,
    *,
    match_id: UUID,
    feature_set_id: UUID,
    feature_version: str,
    feature_version_model: str | None = None,
    feature_generation_version: str,
    source_data_reference: dict[str, Any],
    schema_version: str,
    feature_payload: dict[str, Any],
    model_id: UUID,
    model_version: str,
    model_type: str,
    training_run_id: UUID,
    training_data_reference: dict[str, Any],
    artifact_reference: str,
    configuration_reference: dict[str, Any] | None,
    evaluation_status: str,
    artifact_content_hash: str | None = None,
    feature_schema_version: str | None = None,
    prediction_id: UUID,
    prediction_cutoff: datetime,
    predicted_at: datetime,
    prediction: str,
    probabilities: dict[str, Any],
    confidence: float | None,
    status: str,
    prediction_mode: str | PredictionMode | None = None,
    scheduled_event_time_at_cutoff: datetime | None = None,
) -> tuple[FeatureSet, ModelVersion, Prediction]:
    """Persist a single feature-set, model-version, and prediction atomically."""
    match = session.get(Match, match_id)
    if match is None:
        raise ValueError(f"match_id {match_id} does not exist")

    prediction_cutoff = _require_aware(prediction_cutoff, "prediction_cutoff")
    feature_version = _require_nonempty(feature_version, "feature_version")

    model_feature_version = (
        _require_nonempty(feature_version_model, "feature_version_model")
        if feature_version_model is not None
        else feature_version
    )
    if feature_version != model_feature_version:
        raise ValueError(
            "feature_version mismatch between feature_set and model_version: "
            f"{feature_version} != {model_feature_version}"
        )

    model_version_record = session.get(ModelVersion, (model_id, model_version))
    if model_version_record is not None:
        registered_metadata: dict[str, object] = {
            "model_type": model_type,
            "feature_version": model_feature_version,
            "training_run_id": training_run_id,
            "training_data_reference": training_data_reference,
            "artifact_reference": artifact_reference,
            "artifact_content_hash": artifact_content_hash,
            "feature_schema_version": feature_schema_version,
            "configuration_reference": configuration_reference,
            "evaluation_status": evaluation_status,
        }
        for field_name, expected_value in registered_metadata.items():
            if getattr(model_version_record, field_name) != expected_value:
                raise ValueError(
                    f"registered model version metadata mismatch for {field_name}"
                )

    source_data_reference = _require_mapping(source_data_reference, "source_data_reference")
    source_record_ids = source_data_reference.get("source_record_ids")
    if not is_evidence_list(source_record_ids):
        raise ValueError("source_data_reference.source_record_ids must be a list")

    feature_set = persist_feature_set(
        session,
        feature_set_id=feature_set_id,
        match_id=match_id,
        prediction_cutoff=prediction_cutoff,
        feature_version=feature_version,
        feature_generation_version=feature_generation_version,
        source_data_reference=source_data_reference,
        schema_version=schema_version,
        feature_payload=feature_payload,
        prediction_mode=prediction_mode,
        scheduled_event_time_at_cutoff=scheduled_event_time_at_cutoff,
    )
    if model_version_record is None:
        model_version_record = persist_model_version(
            session,
            model_id=model_id,
            model_version=model_version,
            model_type=model_type,
            feature_version=model_feature_version,
            training_run_id=training_run_id,
            training_data_reference=training_data_reference,
            artifact_reference=artifact_reference,
            configuration_reference=configuration_reference,
            evaluation_status=evaluation_status,
            artifact_content_hash=artifact_content_hash,
            feature_schema_version=feature_schema_version,
            market_identity_sha256=training_data_reference.get("market_identity_sha256"),
        )

    prediction_record = persist_prediction(
        session,
        prediction_id=prediction_id,
        match_id=match_id,
        feature_set_id=feature_set_id,
        model_id=model_id,
        model_version=model_version,
        feature_version=feature_version,
        prediction_cutoff=prediction_cutoff,
        predicted_at=predicted_at,
        prediction=prediction,
        probabilities=probabilities,
        confidence=confidence,
        status=status,
        prediction_mode=prediction_mode,
    )
    session.flush()
    return feature_set, model_version_record, prediction_record


def persist_model_evaluation(
    session: Session,
    *,
    evaluation_id: UUID,
    model_id: UUID,
    model_version: str,
    training_run_id: UUID,
    artifact_content_hash: str,
    training_dataset_sha256: str,
    evaluation_dataset_sha256: str,
    evaluation_data_reference: dict[str, Any],
    evaluation_period_start: datetime,
    evaluation_period_end: datetime,
    split_policy: dict[str, Any],
    metrics: dict[str, Any],
    evaluation_configuration: dict[str, Any],
    feature_contracts: dict[str, Any],
    evaluation_status: str,
    market_identity_sha256: str | None = None,
) -> ModelEvaluation:
    """Append an evaluation tied to exact immutable model and dataset identities."""
    model = session.get(ModelVersion, (model_id, model_version))
    if model is None:
        raise ValueError(f"model version {model_id}/{model_version} does not exist")
    market_identity_sha256 = validate_sha256_hash(
        market_identity_sha256, "market_identity_sha256"
    )
    identity_status = "verified" if market_identity_sha256 is not None else "unknown"
    if (
        model.market_identity_sha256 != market_identity_sha256
        or model.market_identity_status != identity_status
    ):
        raise ValueError("evaluation market identity must match the registered model family")
    if model.training_run_id != training_run_id:
        raise ValueError("evaluation training_run_id must match the registered model")
    if not model.artifact_content_hash or model.artifact_content_hash != artifact_content_hash:
        raise ValueError("evaluation artifact hash must match the registered model")
    training_run = session.get(TrainingRun, training_run_id)
    if training_run is None or training_run.status != "completed":
        raise ValueError("evaluation requires a completed training run")
    if training_run.dataset_sha256 != training_dataset_sha256:
        raise ValueError("evaluation training dataset hash must match the training run")
    if (
        training_run.market_identity_sha256 != market_identity_sha256
        or training_run.identity_status != identity_status
    ):
        raise ValueError("evaluation market identity must match the training run")
    for field_name, value in (
        ("artifact_content_hash", artifact_content_hash),
        ("training_dataset_sha256", training_dataset_sha256),
        ("evaluation_dataset_sha256", evaluation_dataset_sha256),
    ):
        if validate_sha256_hash(value, field_name) is None:
            raise ValueError(f"{field_name} is required")
    evaluation_data_reference = _require_mapping(evaluation_data_reference, "evaluation_data_reference")
    split_policy = _require_mapping(split_policy, "split_policy")
    metrics = _require_mapping(metrics, "metrics")
    evaluation_configuration = _require_mapping(evaluation_configuration, "evaluation_configuration")
    feature_contracts = _require_mapping(feature_contracts, "feature_contracts")
    if (
        evaluation_data_reference.get("dataset_sha256") != evaluation_dataset_sha256
        or evaluation_data_reference.get("training_dataset_sha256") != training_dataset_sha256
        or evaluation_data_reference.get("market_identity_sha256") != market_identity_sha256
    ):
        raise ValueError("evaluation data reference hashes do not match evaluation identity")
    if (
        split_policy.get("early_stopping_dataset") != "validation"
        or split_policy.get("final_metrics_dataset") != "test_only"
        or evaluation_configuration.get("final_holdout_only") is not True
    ):
        raise ValueError("evaluation must use validation for selection and a test-only final holdout")
    feature_versions = feature_contracts.get("feature_versions", [feature_contracts.get("feature_version")])
    schema_versions = feature_contracts.get("schema_versions", [feature_contracts.get("schema_version")])
    if (
        model.feature_version not in feature_versions
        or model.feature_schema_version not in schema_versions
    ):
        raise ValueError("evaluation feature contracts do not match the registered model")
    for field_name, value in (
        ("evaluation_data_reference", evaluation_data_reference),
        ("split_policy", split_policy),
        ("metrics", metrics),
        ("evaluation_configuration", evaluation_configuration),
        ("feature_contracts", feature_contracts),
    ):
        try:
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            raise ValueError(f"{field_name} must contain finite JSON values") from None
    period_start = validate_timezone_aware_utc(evaluation_period_start, "evaluation_period_start")
    period_end = validate_timezone_aware_utc(evaluation_period_end, "evaluation_period_end")
    if period_start > period_end:
        raise ValueError("evaluation_period_start must not follow evaluation_period_end")
    if evaluation_status not in {"passed", "failed"}:
        raise ValueError("evaluation_status must be passed or failed")

    existing = session.get(ModelEvaluation, evaluation_id)
    values: dict[str, Any] = {
        "model_id": model_id,
        "model_version": model_version,
        "training_run_id": training_run_id,
        "market_identity_sha256": market_identity_sha256,
        "identity_status": identity_status,
        "artifact_content_hash": artifact_content_hash,
        "training_dataset_sha256": training_dataset_sha256,
        "evaluation_dataset_sha256": evaluation_dataset_sha256,
        "evaluation_data_reference": evaluation_data_reference,
        "evaluation_period_start": period_start,
        "evaluation_period_end": period_end,
        "split_policy": split_policy,
        "metrics": metrics,
        "evaluation_configuration": evaluation_configuration,
        "feature_contracts": feature_contracts,
        "evaluation_status": evaluation_status,
    }
    if existing is not None:
        for field_name, expected_value in values.items():
            if getattr(existing, field_name) != expected_value:
                raise ValueError(f"model evaluation {evaluation_id} is immutable: {field_name} differs")
        return existing

    item = ModelEvaluation(evaluation_id=evaluation_id, **values)
    session.add(item)
    if model.evaluation_status != "retired":
        model.evaluation_status = evaluation_status
    session.flush()
    return item


def activate_model_version(
    session: Session,
    *,
    model_id: UUID,
    model_version: str,
    evaluation_id: UUID,
    activated_at: datetime,
    activation_reason: str,
    activated_by: str | None = None,
) -> ActiveModel:
    """Point a model family at a version backed by a passing evaluation."""
    model = session.get(ModelVersion, (model_id, model_version))
    if model is None:
        raise ValueError(f"model version {model_id}/{model_version} does not exist")
    if (
        is_evidence_dict(model.training_data_reference)
        and model.training_data_reference.get("synthetic_test_fixture") is True
    ):
        raise ValueError("synthetic training evidence cannot be activated")
    family = session.get(ModelFamily, model_id)
    if (
        family is None
        or family.identity_status != "verified"
        or family.market_identity_sha256 is None
        or model.market_identity_status != "verified"
        or model.market_identity_sha256 != family.market_identity_sha256
    ):
        raise ValueError("only verified market-identified model families can be activated")
    evaluation = session.get(ModelEvaluation, evaluation_id)
    if evaluation is None or (evaluation.model_id, evaluation.model_version) != (model_id, model_version):
        raise ValueError("active model evaluation must belong to the selected model version")
    if evaluation.training_run_id != model.training_run_id:
        raise ValueError("active model evaluation training_run_id must match the model version")
    if (
        evaluation.identity_status != "verified"
        or evaluation.market_identity_sha256 != family.market_identity_sha256
    ):
        raise ValueError("active model evaluation market identity must match its model family")
    if evaluation.evaluation_status != "passed" or model.evaluation_status != "passed":
        raise ValueError("only a model version with a passed evaluation can be activated")
    if evaluation.artifact_content_hash != model.artifact_content_hash:
        raise ValueError("active model evaluation artifact hash differs from the registered model")
    activated_at = validate_timezone_aware_utc(activated_at, "activated_at")
    activation_reason = _require_nonempty(activation_reason, "activation_reason")
    activated_by = _optional_text(activated_by)

    active = session.get(ActiveModel, model_id)
    if active is not None:
        active.model_version = model_version
        active.market_identity_sha256 = family.market_identity_sha256
        active.identity_status = "verified"
        active.evaluation_id = evaluation_id
        active.activated_at = activated_at
        active.activated_by = activated_by
        active.activation_reason = activation_reason
        session.flush()
        return active
    active = ActiveModel(
        model_id=model_id,
        model_version=model_version,
        market_identity_sha256=family.market_identity_sha256,
        identity_status="verified",
        evaluation_id=evaluation_id,
        activated_at=activated_at,
        activated_by=activated_by,
        activation_reason=activation_reason,
    )
    session.add(active)
    session.flush()
    return active


def persist_result_observation(
    session: Session,
    *,
    result_observation_id: UUID,
    match_id: UUID,
    result_data: dict[str, Any],
    observed_at: datetime,
    observation_status: str,
    source_record_id: UUID | None = None,
    supersedes_observation_id: UUID | None = None,
    result_finality: dict[str, Any] | None = None,
    resolution_reason: str | None = None,
    resolved_at: datetime | None = None,
    resolved_by: str | None = None,
) -> ResultObservation:
    """Append one result observation or correction without mutating history."""
    match = session.get(Match, match_id)
    if match is None:
        raise ValueError(f"match_id {match_id} does not exist")
    if session.get(ResultObservation, result_observation_id) is not None:
        raise ValueError(f"result_observation_id {result_observation_id} already exists")

    allowed_statuses = {"observed", "superseded", "disputed", "resolved"}
    if observation_status not in allowed_statuses:
        raise ValueError(
            f"observation_status must be one of {sorted(allowed_statuses)}, "
            f"got {observation_status!r}"
        )
    caller_observed_at = _require_aware(observed_at, "observed_at")
    captured_at = datetime.now(timezone.utc)
    if caller_observed_at > captured_at:
        raise ValueError("observed_at cannot be in the future")
    result_data = _require_mapping(result_data, "result_data")

    source_record = None
    if source_record_id is not None:
        source_record = session.get(SourceRecord, source_record_id)
        if source_record is None:
            raise ValueError(f"source_record_id {source_record_id} does not exist")
        if source_record.match_id != match_id:
            raise ValueError("source_record_id must belong to the same match as the observation")
        if source_record.source_event_ts is not None:
            source_event_time = _require_aware(source_record.source_event_ts, "source_event_ts")
            if caller_observed_at < source_event_time:
                raise ValueError("observed_at cannot precede source_event_ts")
            if captured_at < source_event_time:
                raise ValueError("application capture time cannot precede source_event_ts")
        if source_record.source_available_ts is not None:
            source_available_at = _require_aware(source_record.source_available_ts, "source_available_ts")
            if caller_observed_at < source_available_at:
                raise ValueError("observed_at cannot precede source_available_ts")
            if captured_at < source_available_at:
                raise ValueError("application capture time cannot precede source_available_ts")

    result_data = dict(result_data)
    timestamp_claims = dict(result_data.get("timestamp_claims", {}))
    timestamp_claims["caller_reported_observed_at"] = caller_observed_at.isoformat()
    timestamp_claims["caller_reported_observed_at_status"] = "unverified"
    result_data["timestamp_claims"] = timestamp_claims
    result_data["observation_time_evidence"] = capture_observation_time(
        captured_at,
        caller_reported_at=caller_observed_at,
    )
    observed_at = captured_at
    if result_finality is not None:
        if not is_evidence_dict(result_finality):
            raise ValueError("result_finality must be a dictionary")
        finality_status = result_finality.get("status")
        if finality_status == "non_final":
            if source_record is None:
                raise ValueError("non-final result evidence requires a linked source record")
            normalized_finality = explicit_non_final_result_evidence(
                source_record_id=source_record.source_record_id,
                raw_reference=source_record.raw_reference,
                evidence_basis=result_finality.get("evidence_basis"),
                evidence_fields=result_finality.get("evidence_fields"),
            )
        elif finality_status == "unknown":
            normalized_finality: dict[str, Any] = {
                "schema_version": "result-finality-v1",
                "status": "unknown",
                "reason": result_finality.get("reason") or "finality_not_established",
                "evidence_basis": result_finality.get("evidence_basis"),
                "evidence_fields": result_finality.get("evidence_fields", []),
                "evidence_values": {},
                "source_record_id": str(source_record_id) if source_record_id else None,
                "snapshot_row_identity": None,
                "row_content_sha256": None,
            }
        elif finality_status == "final":
            if source_record is None:
                raise ValueError("final result evidence requires a linked source record")
            normalized_finality = derive_provider_result_finality(
                source=source_record.source,
                source_record_id=source_record.source_record_id,
                raw_reference=source_record.raw_reference,
                result_data=result_data,
            )
            if normalized_finality["status"] != "final":
                raise ValueError("source record does not verify final result evidence")
        else:
            raise ValueError("result_finality status must be final, non_final, or unknown")
        result_data["result_finality"] = normalized_finality
    elif source_record is not None:
        result_data["result_finality"] = derive_provider_result_finality(
            source=source_record.source,
            source_record_id=source_record.source_record_id,
            raw_reference=source_record.raw_reference,
            result_data=result_data,
        )
    else:
        result_data["result_finality"] = {
            "schema_version": "result-finality-v1",
            "status": "unknown",
            "reason": "source_record_unavailable",
            "evidence_basis": None,
            "evidence_fields": [],
            "evidence_values": {},
            "source_record_id": None,
            "snapshot_row_identity": None,
            "row_content_sha256": None,
        }

    if supersedes_observation_id is not None:
        if supersedes_observation_id == result_observation_id:
            raise ValueError("an observation cannot supersede itself")
        prior_observation = session.get(ResultObservation, supersedes_observation_id)
        if prior_observation is None:
            raise ValueError(f"supersedes_observation_id {supersedes_observation_id} does not exist")
        if prior_observation.match_id != match_id:
            raise ValueError("superseded observation must belong to the same match")

    if observation_status in {"superseded", "disputed", "resolved"}:
        resolution_reason = _require_nonempty(resolution_reason, "resolution_reason")
    caller_resolved_at = _require_aware(resolved_at, "resolved_at") if resolved_at is not None else None
    if caller_resolved_at is not None:
        if caller_resolved_at > captured_at:
            raise ValueError("resolved_at cannot be in the future")
        timestamp_claims["caller_reported_resolved_at"] = caller_resolved_at.isoformat()
        timestamp_claims["caller_reported_resolved_at_status"] = "unverified"
    if observation_status == "resolved":
        if caller_resolved_at is None:
            raise ValueError("resolved_at must be a timezone-aware datetime")
        resolved_at = captured_at
        resolved_by = _require_nonempty(resolved_by, "resolved_by")
    else:
        resolved_at = None

    item = ResultObservation(
        result_observation_id=result_observation_id,
        match_id=match_id,
        source_record_id=source_record_id,
        result_data=result_data,
        observed_at=observed_at,
        observation_status=observation_status,
        supersedes_observation_id=supersedes_observation_id,
        resolution_reason=resolution_reason,
        resolved_at=resolved_at,
        resolved_by=resolved_by,
    )
    session.add(item)
    session.flush()
    return item


def persist_linked_records(
    session: Session,
    records: Iterable[Mapping[str, Any]],
    event_times: Mapping[str | UUID, datetime],
) -> dict[str, int]:
    """Persist matches and source records in the caller's transaction.

    ``event_times`` is an explicit mapping from canonical match ID to a verified,
    timezone-aware event instant. Naive source-local dates are never promoted to
    UTC. This function does not commit; the caller owns transaction boundaries.
    """
    rows = [dict(record) for record in records]
    batch_time = datetime.now(timezone.utc)
    source_identities: list[tuple[str, str, int]] = []
    for row in rows:
        source = str(row.get("source") or "").strip()
        source_id = str(row.get("source_id") or "").strip()
        source_snapshot_sha256 = validate_sha256_hash(
            _optional_text(row.get("source_snapshot_sha256")),
            "source_snapshot_sha256",
        )
        stored_source_id = persisted_snapshot_row_id(
            _optional_text(row.get("raw_reference")),
            source=source,
            legacy_source_id=source_id,
            snapshot_id=_optional_text(row.get("source_snapshot_id")),
            snapshot_sha256=source_snapshot_sha256,
        )
        source_identities.append((
            source,
            stored_source_id,
            _source_revision(row.get("source_revision", 1)),
        ))
    if len(source_identities) != len(set(source_identities)):
        raise ValueError(
            "input contains duplicate source and source_id identities for the same source_revision"
        )

    matched_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("match_status") == "matched":
            canonical_id = str(row.get("canonical_match_id") or "")
            if not canonical_id:
                raise ValueError("matched records require canonical_match_id")
            matched_groups[canonical_id].append(row)

    prepared_matches: dict[UUID, Match] = {}
    for canonical_id, group in matched_groups.items():
        sources = {str(row.get("source") or "").strip() for row in group}
        sources.discard("")
        existing_match = session.get(Match, UUID(canonical_id))
        if len(sources) < 2 and existing_match is None:
            raise ValueError(
                f"new canonical match {canonical_id} requires two independent sources"
            )
        event_time = event_times.get(canonical_id)
        if event_time is None:
            try:
                event_time = event_times.get(UUID(canonical_id))
            except ValueError:
                pass
        if event_time is None:
            raise ValueError(f"missing verified event time for canonical match {canonical_id}")
        event_time = _require_aware(event_time, f"event_times[{canonical_id}]")
        first = group[0]
        required = ("league", "season", "home_team", "away_team")
        if any(not first.get(field) for field in required):
            raise ValueError(f"canonical match {canonical_id} is missing required match fields")
        match_id = UUID(canonical_id)
        completed = any(
            _goal_value(row.get("home_goals")) is not None
            and _goal_value(row.get("away_goals")) is not None
            for row in group
        )
        if existing_match is not None:
            if (
                existing_match.league != str(first["league"])
                or existing_match.season != str(first["season"])
                or existing_match.home_team.strip().lower() != str(first["home_team"]).strip().lower()
                or existing_match.away_team.strip().lower() != str(first["away_team"]).strip().lower()
            ):
                raise ValueError(f"canonical match {canonical_id} conflicts with its existing identity")
            if completed and existing_match.status != "cancelled":
                existing_match.status = "completed"
            continue
        prepared_matches[match_id] = Match(
            match_id=match_id,
            sport="football",
            league=str(first["league"]),
            season=str(first["season"]),
            home_team=str(first["home_team"]),
            away_team=str(first["away_team"]),
            event_time=event_time,
            status="completed" if completed else "scheduled",
        )

    match_repository = MatchRepository(session)
    source_repository = SourceRecordRepository(session)
    inserted_matches = 0
    inserted_source_records = 0
    linked_existing_source_records = 0
    inserted_result_observations = 0

    for match_id, match in prepared_matches.items():
        existing = match_repository.get(match_id)
        if existing is None:
            session.add(match)
            inserted_matches += 1
        elif (
            existing.league != match.league
            or existing.season != match.season
            or existing.home_team.strip().lower() != match.home_team.strip().lower()
            or existing.away_team.strip().lower() != match.away_team.strip().lower()
            or existing.event_time != match.event_time
        ):
            raise ValueError(f"canonical match {match_id} conflicts with the persisted match")

    for row in rows:
        source = str(row.get("source") or "").strip()
        source_id = str(row.get("source_id") or "").strip()
        revision = _source_revision(row.get("source_revision", 1))
        if not source or not source_id:
            raise ValueError("every source record requires source and source_id")
        linked_match_id = None
        if row.get("match_status") == "matched":
            linked_match_id = UUID(str(row["canonical_match_id"]))
        event_at = _aware_source_timestamp(row.get("source_event_ts"))
        available_at = _aware_source_timestamp(row.get("source_available_ts"))
        published_at = _aware_source_timestamp(row.get("source_published_ts"))
        first_observed_at = _aware_source_timestamp(row.get("first_observed_at"))
        snapshot_available_at = _aware_source_timestamp(row.get("snapshot_available_at"))
        availability_basis = _optional_text(row.get("availability_basis"))
        source_snapshot_id = _optional_text(row.get("source_snapshot_id"))
        snapshot_sha256 = validate_sha256_hash(
            _optional_text(row.get("source_snapshot_sha256")),
            "source_snapshot_sha256",
        )
        if availability_basis is not None:
            validate_availability_basis(availability_basis)
            evidence_available_at = resolve_source_available_at(
                availability_basis=availability_basis,
                source_available_ts=available_at,
                source_published_ts=published_at,
                first_observed_at=first_observed_at,
                snapshot_available_at=snapshot_available_at,
                snapshot_id=source_snapshot_id,
                snapshot_sha256=snapshot_sha256,
                source_record_id=str(uuid5(NAMESPACE_URL, f"{source}:{source_id}:{revision}")),
            )
            if available_at is None:
                available_at = evidence_available_at
            elif evidence_available_at != available_at:
                raise ValueError(
                    f"source availability evidence conflicts with source_available_ts for {source}:{source_id}"
                )
        if available_at is not None and available_at > batch_time:
            raise ValueError(f"source availability timestamp is in the future for {source}:{source_id}")
        raw_reference = _optional_text(row.get("raw_reference"))
        source_fields: dict[str, Any] = {
            "source_event_ts": event_at,
            "source_available_ts": available_at,
            "source_published_ts": published_at,
            "first_observed_at": first_observed_at,
            "snapshot_available_at": snapshot_available_at,
            "availability_basis": availability_basis,
            "source_available_ref": _optional_text(row.get("source_available_ref")),
            "raw_reference": raw_reference,
            "original_filename": _optional_text(row.get("original_filename")),
            "parser_version": _optional_text(row.get("parser_version")),
        }
        stored_source_id = persisted_snapshot_row_id(
            raw_reference,
            source=source,
            legacy_source_id=source_id,
            snapshot_id=source_snapshot_id,
            snapshot_sha256=snapshot_sha256,
        )
        source_record_id = uuid5(NAMESPACE_URL, f"{source}:{stored_source_id}:{revision}")
        existing_record = source_repository.find_identity(source, stored_source_id, revision)
        if existing_record is not None:
            if (
                existing_record.raw_reference != source_fields["raw_reference"]
                and _reference_without_team_normalization(existing_record.raw_reference)
                == _reference_without_team_normalization(source_fields["raw_reference"])
            ):
                # Alias resolution is adapter enrichment, not a provider update.
                # Preserve the immutable stored reference rather than rewriting it.
                source_fields["raw_reference"] = existing_record.raw_reference
            for field_name, expected_value in source_fields.items():
                if getattr(existing_record, field_name) != expected_value:
                    raise ValueError(
                        f"source record {source}:{source_id} revision {revision} is immutable; "
                        "provider updates require a new source_revision"
                    )
            if (
                existing_record.match_id is None
                and linked_match_id is not None
            ):
                existing_record.match_id = linked_match_id
                linked_existing_source_records += 1
            elif (
                existing_record.match_id is not None
                and linked_match_id is not None
                and existing_record.match_id != linked_match_id
            ):
                raise ValueError(f"source record {source}:{source_id} is linked to a different match")
            source_record_id = existing_record.source_record_id
        else:
            session.add(
                SourceRecord(
                    source_record_id=source_record_id,
                    source=source,
                    source_id=stored_source_id,
                    source_revision=revision,
                    match_id=linked_match_id,
                    source_event_ts=event_at,
                    source_available_ts=available_at,
                    source_published_ts=published_at,
                    first_observed_at=first_observed_at,
                    snapshot_available_at=snapshot_available_at,
                    availability_basis=availability_basis,
                    source_available_ref=source_fields["source_available_ref"],
                    ingest_ts=batch_time,
                    raw_reference=source_fields["raw_reference"],
                    original_filename=source_fields["original_filename"],
                    parser_version=source_fields["parser_version"],
                )
            )
            inserted_source_records += 1

        home_goals = _goal_value(row.get("home_goals"))
        away_goals = _goal_value(row.get("away_goals"))
        # Extract FDCO stats if present (for football-data.co.uk source)
        fdco_stats = row.get("fdco_stats")
        if linked_match_id is not None and home_goals is not None and away_goals is not None:
            result_data: dict[str, Any] = {"home_goals": home_goals, "away_goals": away_goals}
            if fdco_stats and isinstance(fdco_stats, dict):
                # Include all 8 FDCO statistics categories with provenance
                result_data["fdco_stats"] = fdco_stats
            if event_at is not None and batch_time < event_at:
                raise ValueError(f"result observation for {source}:{source_id} was ingested before source_event_ts")
            finality = derive_provider_result_finality(
                source=source,
                source_record_id=source_record_id,
                raw_reference=raw_reference,
                result_data=result_data,
            )
            _validate_finality_declaration(row.get("result_finality"), finality)
            result_data["result_finality"] = finality
            result_data["observation_time_evidence"] = capture_observation_time(batch_time)
            session.flush()
            logical_source_record_ids = [
                candidate.source_record_id
                for candidate in session.scalars(select(SourceRecord).where(
                    SourceRecord.match_id == linked_match_id,
                    SourceRecord.source == source,
                ))
                if isinstance(candidate, SourceRecord) and candidate.source_id == source_id
            ]
            prior_observations = list(session.scalars(
                select(ResultObservation)
                .where(ResultObservation.source_record_id.in_(logical_source_record_ids))
                .order_by(ResultObservation.observed_at, ResultObservation.result_observation_id)
            )) if logical_source_record_ids else []
            prior_observations.extend(session.scalars(
                select(ResultObservation).where(
                    ResultObservation.source_record_id == source_record_id
                )
            ))
            prior_observations.sort(
                key=lambda item: (item.observed_at, str(item.result_observation_id))
            )
            prior_observation = prior_observations[-1] if prior_observations else None
            supersedes_observation_id = None
            if prior_observation is not None:
                previous_facts = _result_fact_values(prior_observation.result_data)
                current_facts = _result_fact_values(result_data)
                facts_changed = any(
                    key not in previous_facts or previous_facts[key] != value
                    for key, value in current_facts.items()
                )
                if prior_observation.source_record_id == source_record_id and facts_changed:
                    raise ValueError(
                        f"source record {source}:{source_id} revision {revision} has conflicting result data; "
                        "provider updates require a new source_revision"
                    )
                previous_finality = prior_observation.result_data.get("result_finality")
                previous_time = prior_observation.result_data.get("observation_time_evidence")
                prior_is_verified_final = (
                    is_evidence_dict(previous_finality)
                    and previous_finality.get("status") == "final"
                    and is_evidence_dict(previous_time)
                    and previous_time.get("status") == "verified"
                )
                if not facts_changed and prior_is_verified_final:
                    continue
                supersedes_observation_id = prior_observation.result_observation_id
            observation_id = uuid5(
                NAMESPACE_URL,
                f"result:{source}:{stored_source_id}:{revision}:{home_goals}:{away_goals}",
            )
            if session.get(ResultObservation, observation_id) is None:
                session.add(
                    ResultObservation(
                        result_observation_id=observation_id,
                        match_id=linked_match_id,
                        source_record_id=source_record_id,
                        result_data=result_data,
                        observed_at=batch_time,
                        observation_status="observed",
                        supersedes_observation_id=supersedes_observation_id,
                    )
                )
                inserted_result_observations += 1

    session.flush()
    canonical_schedules_updated = 0
    for canonical_id in matched_groups:
        match = session.get(Match, UUID(canonical_id))
        if match is not None and refresh_canonical_event_time(
            session, match, updated_at=batch_time
        ) is not None:
            canonical_schedules_updated += 1
    session.flush()
    return {
        "matches_inserted": inserted_matches,
        "source_records_inserted": inserted_source_records,
        "source_records_linked": linked_existing_source_records,
        "result_observations_inserted": inserted_result_observations,
        "canonical_schedules_updated": canonical_schedules_updated,
    }