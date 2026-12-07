"""Persistence helpers for source registrations and capture-run manifests."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.ingestion import persist_linked_records
from src.db.models import CaptureRun, SourceRecord, SourceRegistryEntry
from src.ingestion.source_registry import CaptureResult, SourceRegistration
from src.models.artifact_storage import read_verified_bytes
from src.source_evidence import persisted_snapshot_row_id


def persist_source_registration(session: Session, registration: SourceRegistration) -> SourceRegistryEntry:
    values = {
        "provider": registration.provider,
        "coverage": {"sport": registration.sport, "competitions": list(registration.competitions)},
        "data_types": list(registration.data_types),
        "adapter_entrypoint": registration.adapter_entrypoint,
        "reliability_class": registration.reliability_class,
        "provenance_class": registration.provenance_class,
        "availability_capabilities": list(registration.availability_capabilities),
        "capture_interval_seconds": (
            int(registration.capture_interval.total_seconds())
            if registration.capture_interval is not None else None
        ),
        "enabled": registration.enabled,
    }
    current = session.get(SourceRegistryEntry, registration.source_key)
    if current is None:
        current = SourceRegistryEntry(source_key=registration.source_key, **values)
        session.add(current)
    else:
        for field, value in values.items():
            setattr(current, field, value)
        current.updated_at = datetime.now(timezone.utc)
    session.flush()
    return current


def persist_capture_run(
    session: Session,
    *,
    registration: SourceRegistration,
    result: CaptureResult,
    records: tuple[Mapping[str, Any], ...],
    manifest: Mapping[str, Any],
) -> CaptureRun:
    """Persist source rows and the exact capture result inside caller transaction."""
    manifest_bytes = read_verified_bytes(result.manifest_path, result.manifest_sha256)
    sidecar_path = result.manifest_path.with_suffix(result.manifest_path.suffix + ".sha256")
    if not sidecar_path.is_file() or sidecar_path.read_text(encoding="ascii").strip() != result.manifest_sha256:
        raise ValueError("capture manifest hash sidecar is missing or inconsistent")
    verified_manifest = json.loads(manifest_bytes)
    if not isinstance(verified_manifest, dict) or verified_manifest != dict(manifest):
        raise ValueError("persisted capture manifest differs from its verified bytes")
    if (
        verified_manifest.get("capture_id") != result.capture_id
        or verified_manifest.get("source_key") != registration.source_key
        or verified_manifest.get("status") != result.status
    ):
        raise ValueError("persisted capture identity does not match its verified manifest")
    if result.snapshot_sha256 is not None:
        snapshot_path = verified_manifest.get("snapshot_path")
        if not isinstance(snapshot_path, str) or not snapshot_path:
            raise ValueError("captured snapshot path is missing from its manifest")
        if manifest.get("snapshot_sha256") != result.snapshot_sha256:
            raise ValueError("captured snapshot hash does not match its manifest")
        read_verified_bytes(Path(snapshot_path), result.snapshot_sha256)
    persist_source_registration(session, registration)
    if result.status == "succeeded" and records:
        persist_linked_records(session, records, {})

    source_record_ids: list[str] = []
    if result.status == "succeeded":
        for record in records:
            source = str(record["source"]).strip()
            legacy_id = str(record["source_id"]).strip()
            snapshot_hash = record.get("source_snapshot_sha256")
            stored_id = persisted_snapshot_row_id(
                record.get("raw_reference"),
                source=source,
                legacy_source_id=legacy_id,
                snapshot_id=record.get("source_snapshot_id"),
                snapshot_sha256=snapshot_hash,
            )
            revision = int(record.get("source_revision", 1))
            row = session.scalar(select(SourceRecord).where(
                SourceRecord.source == source,
                SourceRecord._source_id == stored_id,
                SourceRecord.source_revision == revision,
            ))
            if row is None:
                raise RuntimeError(f"persisted source record {source}:{legacy_id} was not found")
            source_record_ids.append(str(row.source_record_id))

    source_record_ids = sorted(set(source_record_ids))
    metadata_json = dict(manifest.get("metadata", {}))
    metadata_json["previous_capture_id_reference"] = manifest.get("previous_capture_id")
    metadata_json["duplicate_of_capture_id_reference"] = manifest.get("duplicate_of_capture_id")
    previous_capture_id = _uuid_or_none(manifest.get("previous_capture_id"))
    duplicate_of_capture_id = _uuid_or_none(manifest.get("duplicate_of_capture_id"))
    if previous_capture_id is not None and session.get(CaptureRun, previous_capture_id) is None:
        previous_capture_id = None
    if duplicate_of_capture_id is not None and session.get(CaptureRun, duplicate_of_capture_id) is None:
        duplicate_of_capture_id = None
    values = {
        "source_key": registration.source_key,
        "status": result.status,
        "capture_observed_at": result.capture_observed_at,
        "snapshot_sha256": result.snapshot_sha256,
        "snapshot_path": str(manifest.get("snapshot_path")) if manifest.get("snapshot_path") else None,
        "manifest_path": str(result.manifest_path),
        "manifest_sha256": result.manifest_sha256,
        "record_count": result.record_count,
        "source_record_ids": source_record_ids,
        "metadata_json": metadata_json,
        "previous_capture_id": previous_capture_id,
        "duplicate_of_capture_id": duplicate_of_capture_id,
        "error": result.error,
    }
    existing = session.get(CaptureRun, UUID(result.capture_id))
    if existing is not None:
        for field, value in values.items():
            if getattr(existing, field) != value:
                raise ValueError(f"capture run {result.capture_id} is immutable: {field} differs")
        return existing
    run = CaptureRun(capture_id=UUID(result.capture_id), **values)
    session.add(run)
    session.flush()
    return run


def _uuid_or_none(value: Any) -> UUID | None:
    if value is None:
        return None
    return UUID(str(value))


def list_registered_sources(session: Session) -> list[dict[str, Any]]:
    entries = list(session.scalars(select(SourceRegistryEntry).order_by(SourceRegistryEntry.source_key)))
    output: list[dict[str, Any]] = []
    for entry in entries:
        latest = session.scalar(
            select(CaptureRun)
            .where(CaptureRun.source_key == entry.source_key)
            .order_by(CaptureRun.capture_observed_at.desc(), CaptureRun.capture_id.desc())
            .limit(1)
        )
        last_success = session.scalar(
            select(CaptureRun)
            .where(
                CaptureRun.source_key == entry.source_key,
                CaptureRun.status.in_(("succeeded", "duplicate")),
            )
            .order_by(CaptureRun.capture_observed_at.desc(), CaptureRun.capture_id.desc())
            .limit(1)
        )
        last_failure = session.scalar(
            select(CaptureRun)
            .where(CaptureRun.source_key == entry.source_key, CaptureRun.status == "failed")
            .order_by(CaptureRun.capture_observed_at.desc(), CaptureRun.capture_id.desc())
            .limit(1)
        )
        output.append({
            "source_key": entry.source_key,
            "provider": entry.provider,
            "coverage": entry.coverage,
            "data_types": entry.data_types,
            "adapter_entrypoint": entry.adapter_entrypoint,
            "reliability_class": entry.reliability_class,
            "provenance_class": entry.provenance_class,
            "availability_capabilities": entry.availability_capabilities,
            "capture_interval_seconds": entry.capture_interval_seconds,
            "enabled": entry.enabled,
            "capture_status": latest.status if latest is not None else "never_captured",
            "last_successful_capture": last_success.capture_observed_at.isoformat() if last_success else None,
            "last_failure": {
                "capture_id": str(last_failure.capture_id),
                "capture_observed_at": last_failure.capture_observed_at.isoformat(),
                "error": last_failure.error,
            } if last_failure else None,
        })
    return output