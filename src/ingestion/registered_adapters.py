"""Adapters that expose existing providers through the capture registry contract."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pandas as pd

from scripts.fetch_openfootball import fetch_matches
from src.ingestion.fixture_producer import produce_fixture_records
from src.ingestion.openfootball_capture import verify_openfootball_capture
from src.ingestion.source_registry import CaptureArtifact
from src.source_evidence import persisted_snapshot_row_id
from src.temporal import load_venue_metadata


def openfootball_adapter(
    *, season: str, league: str, capture_root: Path, venue_metadata_path: Path | None = None
):
    """Return an adapter that captures the pinned source file and parses rows."""
    def capture() -> CaptureArtifact:
        provider_capture_root = Path(capture_root) / "provider-openfootball"
        venue_metadata = load_venue_metadata(venue_metadata_path) if venue_metadata_path else None
        output_path = fetch_matches(
            season,
            league,
            provider_capture_root / "processed",
            venue_metadata=venue_metadata,
            capture_dir=provider_capture_root,
        )
        frame = pd.read_csv(output_path)
        rows = frame.astype(object).where(pd.notna(frame), None)
        records = tuple(rows.to_dict(orient="records"))
        if not records:
            raise ValueError("OpenFootball capture produced no match records")
        capture_id = str(records[0].get("capture_id") or "")
        capture_manifest_path = str(records[0].get("capture_manifest_path") or "")
        capture_manifest_sha256 = str(records[0].get("capture_manifest_sha256") or "")
        provider_capture = {
            "capture_id": capture_id,
            "capture_manifest_path": capture_manifest_path,
            "capture_manifest_sha256": capture_manifest_sha256,
            "snapshot_path": str(records[0].get("captured_snapshot_path") or ""),
            "snapshot_sha256": str(records[0].get("source_snapshot_sha256") or ""),
            "capture_observed_at": str(records[0].get("capture_observed_at") or ""),
        }
        verified_manifest = verify_openfootball_capture(
            provider_capture, capture_dir=provider_capture_root
        )
        snapshot_path = Path(provider_capture["snapshot_path"])
        content = snapshot_path.read_bytes()
        if len({record.get("source_commit_sha") for record in records}) != 1:
            raise ValueError("OpenFootball capture rows disagree on provider revision metadata")
        source_record_ids = [_source_record_id(record) for record in records]
        metadata: dict[str, Any] = {
            "provider_snapshot_id": verified_manifest["source_snapshot_id"],
            "provider_commit_sha": verified_manifest["source_commit_sha"],
            "provider_commit_timestamp": verified_manifest["provider_commit_timestamp"],
            "provider_publication_timestamp": None,
            "provider_capture_manifest_path": capture_manifest_path,
            "provider_capture_manifest_sha256": capture_manifest_sha256,
            "provider_record_count": len(records),
            "availability_status": "unknown",
            "availability_interpretation": "repository commit time is a file update bound, not per-fixture publication evidence",
        }
        return CaptureArtifact(
            content=content,
            metadata=metadata,
            records=records,
            lineage={
                "source_record_ids": tuple(source_record_ids),
                "canonical_match_ids": tuple(
                    sorted({str(row["canonical_match_id"]) for row in records if row.get("canonical_match_id")})
                ),
                "feature_set_ids": (),
            },
        )
    return capture


def fdco_file_adapter(
    *, csv_path: Path, league: str = "premier-league", venue_metadata_path: Path | None = None
):
    """Return an adapter over one explicit immutable local FDCO source file."""
    source_path = Path(csv_path)
    venue_metadata = load_venue_metadata(venue_metadata_path) if venue_metadata_path else None

    def capture() -> CaptureArtifact:
        content = source_path.read_bytes()
        records = tuple(produce_fixture_records(
            source_path,
            league=league,
            venue_metadata=venue_metadata,
        ))
        source_ids = tuple(_source_record_id(record) for record in records)
        return CaptureArtifact(
            content=content,
            metadata={
                "source_snapshot_id": records[0]["source_snapshot_id"] if records else None,
                "source_snapshot_sha256": records[0]["source_snapshot_sha256"] if records else None,
                "source_publication_timestamp": None,
                "availability_status": "unknown",
                "availability_interpretation": "FDCO file does not establish publication time; capture time is not substituted",
                "source_path": str(source_path.resolve()),
            },
            records=records,
            lineage={"source_record_ids": source_ids, "canonical_match_ids": (), "feature_set_ids": ()},
        )
    return capture


def _source_record_id(record: dict[str, Any]) -> str:
    source = str(record["source"])
    source_id = str(record["source_id"])
    raw_reference = record.get("raw_reference")
    snapshot_id = record.get("source_snapshot_id")
    snapshot_sha256 = record.get("source_snapshot_sha256")
    if isinstance(raw_reference, str):
        try:
            parsed = json.loads(raw_reference)
            snapshot_id = parsed.get("source_snapshot_id", snapshot_id)
            snapshot_sha256 = parsed.get("source_snapshot_sha256", snapshot_sha256)
        except (TypeError, ValueError):
            pass
    stored_id = persisted_snapshot_row_id(
        raw_reference,
        source=source,
        legacy_source_id=source_id,
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot_sha256,
    )
    revision = int(record.get("source_revision", 1))
    return str(uuid5(NAMESPACE_URL, f"{source}:{stored_id}:{revision}"))