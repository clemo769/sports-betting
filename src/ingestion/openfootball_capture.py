"""Append-only capture of exact OpenFootball responses."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from src.features.temporal_contract import validate_sha256_hash, validate_timezone_aware_utc
from src.models.artifact_storage import read_verified_bytes, sha256_bytes, write_immutable_bytes
from src.source_evidence import canonical_json_bytes, is_evidence_dict, is_evidence_list


def capture_openfootball_snapshot(
    *,
    content: bytes,
    snapshot_id: str,
    source_file_path: str,
    commit_sha: str,
    commit_timestamp: str,
    capture_dir: Path,
) -> dict[str, str]:
    """Preserve response bytes and an independent record of this fetch."""
    observed_at = datetime.now(timezone.utc)
    provider_updated_at = datetime.fromisoformat(commit_timestamp.replace("Z", "+00:00"))
    if provider_updated_at.tzinfo is None or provider_updated_at.utcoffset() is None:
        raise ValueError("commit timestamp must be timezone-aware")
    provider_updated_at = provider_updated_at.astimezone(timezone.utc)
    if provider_updated_at > observed_at:
        raise ValueError("provider commit timestamp is later than capture time")

    payload: object = json.loads(content)
    if not is_evidence_dict(payload) or not is_evidence_list(payload.get("matches")):
        raise ValueError("OpenFootball snapshot must contain a matches list")
    if not all(is_evidence_dict(row) for row in payload["matches"]):
        raise ValueError("OpenFootball matches must be objects")

    digest = sha256_bytes(content)
    snapshot_path = capture_dir / "snapshots" / f"{digest}.json"
    write_immutable_bytes(snapshot_path, content)
    capture_id = str(uuid4())
    manifest_path = capture_dir / "captures" / f"{capture_id}.json"
    manifest: dict[str, object] = {
        "schema_version": "openfootball-capture-v1",
        "capture_id": capture_id,
        "source": "openfootball",
        "source_repository": "openfootball/football.json",
        "source_file_path": source_file_path,
        "source_snapshot_id": snapshot_id,
        "source_commit_sha": commit_sha,
        "provider_commit_timestamp": provider_updated_at.isoformat(),
        "provider_publication_timestamp": None,
        "capture_observed_at": observed_at.isoformat(),
        "snapshot_sha256": digest,
        "snapshot_path": str(snapshot_path.resolve()),
    }
    manifest_sha256 = write_immutable_bytes(manifest_path, canonical_json_bytes(manifest))
    return {
        "capture_id": capture_id,
        "capture_observed_at": observed_at.isoformat(),
        "snapshot_path": str(snapshot_path.resolve()),
        "snapshot_sha256": digest,
        "capture_manifest_path": str(manifest_path.resolve()),
        "capture_manifest_sha256": manifest_sha256,
    }


def verify_openfootball_capture(
    capture: dict[str, str], *, capture_dir: Path
) -> dict[str, object]:
    """Verify a capture's manifest and bytes without claiming source availability."""
    capture_id = str(UUID(capture["capture_id"]))
    manifest_hash = validate_sha256_hash(capture["capture_manifest_sha256"], "manifest SHA-256")
    snapshot_hash = validate_sha256_hash(capture["snapshot_sha256"], "snapshot SHA-256")
    if manifest_hash is None or snapshot_hash is None:
        raise ValueError("capture hashes are required")
    manifest_path = (capture_dir / "captures" / f"{capture_id}.json").resolve()
    snapshot_path = (capture_dir / "snapshots" / f"{snapshot_hash}.json").resolve()
    if Path(capture["capture_manifest_path"]).resolve() != manifest_path:
        raise ValueError("capture manifest path does not match capture ID")
    if Path(capture["snapshot_path"]).resolve() != snapshot_path:
        raise ValueError("capture snapshot path does not match content hash")
    manifest: object = json.loads(read_verified_bytes(manifest_path, manifest_hash))
    if not is_evidence_dict(manifest):
        raise ValueError("capture manifest must be an object")
    expected = {
        "schema_version": "openfootball-capture-v1",
        "capture_id": capture_id,
        "source": "openfootball",
        "source_repository": "openfootball/football.json",
        "provider_publication_timestamp": None,
        "snapshot_sha256": snapshot_hash,
        "snapshot_path": str(snapshot_path),
        "capture_observed_at": capture["capture_observed_at"],
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("capture manifest does not match capture evidence")
    for key in ("source_file_path", "source_snapshot_id", "source_commit_sha"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"capture manifest requires {key}")
    try:
        observed = datetime.fromisoformat(capture["capture_observed_at"].replace("Z", "+00:00"))
        commit = datetime.fromisoformat(manifest["provider_commit_timestamp"].replace("Z", "+00:00"))
    except (KeyError, AttributeError, ValueError):
        raise ValueError("capture manifest requires valid timestamps") from None
    observed = validate_timezone_aware_utc(observed, "capture_observed_at")
    commit = validate_timezone_aware_utc(commit, "provider_commit_timestamp")
    if commit > observed:
        raise ValueError("provider commit timestamp is later than capture time")
    payload: object = json.loads(read_verified_bytes(snapshot_path, snapshot_hash))
    if (
        not is_evidence_dict(payload)
        or not is_evidence_list(payload.get("matches"))
        or not all(is_evidence_dict(row) for row in payload["matches"])
    ):
        raise ValueError("OpenFootball snapshot must contain a list of match objects")
    return manifest
