"""Source registry and append-only manual/scheduled capture orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from uuid import UUID, uuid4

from src.models.artifact_storage import read_verified_bytes, sha256_bytes, write_immutable_bytes
from src.source_evidence import canonical_json_bytes, is_evidence_dict


@dataclass(frozen=True)
class SourceRegistration:
    source_key: str
    provider: str
    sport: str
    competitions: tuple[str, ...]
    data_types: tuple[str, ...]
    adapter_entrypoint: str
    reliability_class: str
    provenance_class: str
    availability_capabilities: tuple[str, ...]
    capture_interval: timedelta | None
    enabled: bool = True


@dataclass(frozen=True)
class CaptureArtifact:
    content: bytes
    metadata: Mapping[str, Any]
    records: tuple[Mapping[str, Any], ...] = ()
    lineage: Mapping[str, tuple[str, ...]] | None = None


@dataclass(frozen=True)
class CaptureResult:
    capture_id: str
    source_key: str
    status: str
    capture_observed_at: datetime
    snapshot_sha256: str | None
    manifest_path: Path
    manifest_sha256: str
    record_count: int
    error: str | None = None


CaptureAdapter = Callable[[], CaptureArtifact]
PersistCapture = Callable[[SourceRegistration, CaptureResult, tuple[Mapping[str, Any], ...]], None]


class SourceRegistry:
    """Immutable source configuration plus status derived from capture manifests."""

    def __init__(self, registrations: Iterable[SourceRegistration]):
        items = tuple(registrations)
        by_key = {item.source_key: item for item in items}
        if len(by_key) != len(items):
            raise ValueError("source_key values must be unique")
        if any(not item.source_key.strip() or not item.provider.strip() for item in items):
            raise ValueError("source_key and provider must be non-empty")
        self._registrations = by_key

    def list(self) -> tuple[SourceRegistration, ...]:
        return tuple(self._registrations[key] for key in sorted(self._registrations))

    def get(self, source_key: str) -> SourceRegistration:
        try:
            return self._registrations[source_key]
        except KeyError:
            raise KeyError(f"unknown source {source_key!r}") from None

    def due_sources(self, capture_root: Path, *, now: datetime | None = None) -> tuple[SourceRegistration, ...]:
        current = _utc(now or datetime.now(timezone.utc), "now")
        due: list[SourceRegistration] = []
        for registration in self.list():
            if not registration.enabled or registration.capture_interval is None:
                continue
            latest = _latest_source_run(capture_root, registration.source_key)
            if latest is None or latest.get("status") not in {"succeeded", "duplicate"}:
                due.append(registration)
                continue
            last_success = _parse_timestamp(latest["capture_observed_at"])
            if current >= last_success + registration.capture_interval:
                due.append(registration)
        return tuple(due)

    def status(self, capture_root: Path, source_key: str) -> dict[str, Any]:
        registration = self.get(source_key)
        runs = _source_runs(capture_root, source_key)
        successes = [run for run in runs if run.get("status") in {"succeeded", "duplicate"}]
        failures = [run for run in runs if run.get("status") == "failed"]
        latest = runs[-1] if runs else None
        return {
            "source_key": source_key,
            "enabled": registration.enabled,
            "capture_status": latest.get("status", "never_captured") if latest else "never_captured",
            "last_successful_capture": successes[-1].get("capture_observed_at") if successes else None,
            "last_failure": failures[-1] if failures else None,
            "last_run": latest,
        }


def default_source_registry() -> SourceRegistry:
    """Registered providers. football-data.org is enabled only when its API token
    is configured; unauthenticated capture is deliberately impossible.
    """
    return SourceRegistry((
        SourceRegistration(
            source_key="openfootball.premier-league",
            provider="openfootball",
            sport="football",
            competitions=("premier-league",),
            data_types=("fixtures", "results"),
            adapter_entrypoint="src.ingestion.openfootball_capture",
            reliability_class="community-curated",
            provenance_class="versioned-public-repository-snapshot",
            availability_capabilities=("repository_commit_update", "first_observed_at_capture"),
            capture_interval=timedelta(days=1),
        ),
        SourceRegistration(
            source_key="football-data.co.uk.local-files",
            provider="football-data.co.uk",
            sport="football",
            competitions=("premier-league",),
            data_types=("fixtures", "results", "match-statistics"),
            adapter_entrypoint="src.ingestion.fixture_producer",
            reliability_class="community-published-historical-data",
            provenance_class="local-file-snapshot-availability-unknown",
            availability_capabilities=("capture_time_only", "first_observed_at_capture"),
            capture_interval=None,
        ),
        SourceRegistration(
            source_key="football-data.co.uk.premier-league-current",
            provider="football-data.co.uk",
            sport="football",
            competitions=("premier-league",),
            data_types=("fixtures", "results", "match-statistics"),
            adapter_entrypoint="src.ingestion.registered_adapters.fdco_download_adapter",
            reliability_class="public-community-compiled-csv",
            provenance_class="versioned-response-snapshot-publication-time-unknown",
            availability_capabilities=("first_observed_at_capture",),
            capture_interval=timedelta(hours=6),
        ),
        SourceRegistration(
            source_key="football-data.org.premier-league",
            provider="football-data.org",
            sport="football",
            competitions=("premier-league",),
            data_types=("fixtures", "results"),
            adapter_entrypoint="src.ingestion.football_data_org_capture.football_data_org_adapter",
            reliability_class="official-authenticated-api",
            provenance_class="versioned-api-response-snapshot",
            availability_capabilities=("first_observed_at_capture",),
            capture_interval=timedelta(hours=6),
            enabled=bool(os.environ.get("FOOTBALL_DATA_ORG_TOKEN")),
        ),
    ))


class CaptureOrchestrator:
    """Run registered adapters, preserve immutable evidence, and persist records.

    The registry has no daemon or implicit network activity. ``run_due`` and
    ``run_source`` are explicit manual entry points suitable for a later
    scheduler. Adapter publication timestamps are opaque metadata and are never
    replaced by the capture clock.
    """

    def __init__(
        self,
        registry: SourceRegistry,
        capture_root: Path,
        adapters: Mapping[str, CaptureAdapter],
        *,
        persist: PersistCapture | None = None,
    ):
        self.registry = registry
        self.capture_root = Path(capture_root)
        self.adapters = dict(adapters)
        self.persist = persist

    def run_due(self, *, now: datetime | None = None) -> tuple[CaptureResult, ...]:
        return tuple(
            self.run_source(registration.source_key, now=now)
            for registration in self.registry.due_sources(self.capture_root, now=now)
        )

    def run_source(self, source_key: str, *, now: datetime | None = None) -> CaptureResult:
        registration = self.registry.get(source_key)
        if not registration.enabled:
            raise ValueError(f"source {source_key!r} is disabled")
        adapter = self.adapters.get(source_key)
        if adapter is None:
            raise ValueError(f"no capture adapter configured for source {source_key!r}")
        capture_id = str(uuid4())
        captured_at = _utc(now or datetime.now(timezone.utc), "capture time")
        try:
            artifact = adapter()
            if not isinstance(artifact, CaptureArtifact) or not isinstance(artifact.content, bytes):
                raise TypeError("capture adapter must return CaptureArtifact with bytes content")
            content_hash = sha256_bytes(artifact.content)
            prior = _prior_capture(self.capture_root, registration.source_key, content_hash)
            snapshot_path = self.capture_root / "snapshots" / f"{content_hash}.bin"
            write_immutable_bytes(snapshot_path, artifact.content)
            status = "duplicate" if prior is not None else "succeeded"
            record_count = 0 if prior is not None else len(artifact.records)
            previous_run = _latest_source_run(self.capture_root, source_key)
            manifest = {
                "manifest_version": "source-capture-run-v1",
                "capture_id": capture_id,
                "source_key": registration.source_key,
                "provider": registration.provider,
                "status": status,
                "capture_observed_at": captured_at.isoformat(),
                "snapshot_sha256": content_hash,
                "snapshot_path": str(snapshot_path.resolve()),
                "metadata": dict(artifact.metadata),
                "record_count": record_count,
                "lineage": _normalize_lineage(artifact.lineage) if prior is None else {},
                "duplicate_of_capture_id": prior.get("capture_id") if prior else None,
                "previous_capture_id": previous_run.get("capture_id") if previous_run else None,
            }
            result = self._write_run(capture_id, source_key, captured_at, status, content_hash, manifest, record_count)
            self.verify(result)
            if status in {"succeeded", "duplicate"} and self.persist is not None:
                try:
                    records = (
                        attach_capture_evidence(registration, result, artifact)
                        if status == "succeeded" else ()
                    )
                    self.persist(registration, result, records)
                except Exception as error:
                    failure_id = str(uuid4())
                    failed = {
                        "manifest_version": "source-capture-run-v1",
                        "capture_id": failure_id,
                        "source_key": registration.source_key,
                        "provider": registration.provider,
                        "status": "failed",
                        "failure_stage": "persistence",
                        "capture_observed_at": captured_at.isoformat(),
                        "snapshot_sha256": content_hash,
                        "captured_run_id": capture_id,
                        "record_count": 0,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                    failed_result = self._write_run(
                        failure_id, source_key, captured_at, "failed", content_hash, failed, 0, str(error)
                    )
                    self.verify(failed_result)
                    return failed_result
            return result
        except Exception as error:
            failed_manifest = {
                "manifest_version": "source-capture-run-v1",
                "capture_id": capture_id,
                "source_key": registration.source_key,
                "provider": registration.provider,
                "status": "failed",
                "capture_observed_at": captured_at.isoformat(),
                "snapshot_sha256": None,
                "record_count": 0,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            result = self._write_run(capture_id, source_key, captured_at, "failed", None, failed_manifest, 0, str(error))
            self.verify(result)
            if self.persist is not None:
                try:
                    self.persist(registration, result, ())
                except Exception:
                    pass
            return result

    def verify(self, result: CaptureResult) -> dict[str, Any]:
        manifest_bytes = read_verified_bytes(result.manifest_path, result.manifest_sha256)
        digest_path = result.manifest_path.with_suffix(result.manifest_path.suffix + ".sha256")
        if not digest_path.is_file() or digest_path.read_text(encoding="ascii").strip() != result.manifest_sha256:
            raise ValueError("capture run manifest hash sidecar is missing or inconsistent")
        manifest = json.loads(manifest_bytes)
        if not is_evidence_dict(manifest):
            raise ValueError("capture run manifest must be an object")
        if manifest.get("capture_id") != result.capture_id or manifest.get("source_key") != result.source_key:
            raise ValueError("capture run manifest identity mismatch")
        if manifest.get("status") != result.status:
            raise ValueError("capture run manifest status mismatch")
        if result.snapshot_sha256 is not None:
            snapshot = self.capture_root / "snapshots" / f"{result.snapshot_sha256}.bin"
            read_verified_bytes(snapshot, result.snapshot_sha256)
            if manifest.get("snapshot_sha256") != result.snapshot_sha256:
                raise ValueError("capture manifest snapshot hash mismatch")
        return manifest

    def _write_run(
        self,
        capture_id: str,
        source_key: str,
        captured_at: datetime,
        status: str,
        snapshot_sha256: str | None,
        manifest: dict[str, Any],
        record_count: int,
        error: str | None = None,
    ) -> CaptureResult:
        path = self.capture_root / "runs" / f"{capture_id}.json"
        digest = write_immutable_bytes(path, canonical_json_bytes(manifest))
        write_immutable_bytes(path.with_suffix(path.suffix + ".sha256"), digest.encode("ascii"))
        return CaptureResult(capture_id, source_key, status, captured_at, snapshot_sha256, path, digest, record_count, error)


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _parse_timestamp(value: str) -> datetime:
    return _utc(datetime.fromisoformat(value.replace("Z", "+00:00")), "capture timestamp")


def _source_runs(capture_root: Path, source_key: str) -> list[dict[str, Any]]:
    directory = Path(capture_root) / "runs"
    if not directory.exists():
        return []
    runs = []
    for path in directory.glob("*.json"):
        try:
            digest_path = path.with_suffix(path.suffix + ".sha256")
            if not digest_path.is_file():
                raise ValueError(f"capture manifest hash sidecar missing: {path}")
            digest = digest_path.read_text(encoding="ascii").strip()
            manifest = json.loads(read_verified_bytes(path, digest))
        except (OSError, ValueError):
            raise ValueError(f"capture run manifest failed verification: {path}") from None
        if is_evidence_dict(manifest) and manifest.get("source_key") == source_key:
            runs.append(manifest)
    return sorted(runs, key=lambda item: (item.get("capture_observed_at", ""), item.get("capture_id", "")))


def _latest_source_run(capture_root: Path, source_key: str) -> dict[str, Any] | None:
    runs = _source_runs(capture_root, source_key)
    return runs[-1] if runs else None


def _prior_capture(capture_root: Path, source_key: str, snapshot_sha256: str) -> dict[str, Any] | None:
    return next(
        (run for run in reversed(_source_runs(capture_root, source_key))
         if run.get("status") in {"succeeded", "duplicate"} and run.get("snapshot_sha256") == snapshot_sha256),
        None,
    )


def _normalize_lineage(lineage: Mapping[str, tuple[str, ...]] | None) -> dict[str, list[str]]:
    if lineage is None:
        return {}
    allowed = {"source_record_ids", "canonical_match_ids", "feature_set_ids"}
    if set(lineage) - allowed:
        raise ValueError(f"unsupported capture lineage keys: {sorted(set(lineage) - allowed)}")
    normalized: dict[str, list[str]] = {}
    for key, values in lineage.items():
        if not isinstance(values, (tuple, list)) or any(not isinstance(value, str) or not value for value in values):
            raise ValueError(f"capture lineage {key} must be a sequence of non-empty strings")
        if len(values) != len(set(values)):
            raise ValueError(f"capture lineage {key} contains duplicates")
        normalized[key] = list(values)
    return normalized


def attach_capture_evidence(
    registration: SourceRegistration,
    result: CaptureResult,
    artifact: CaptureArtifact,
) -> tuple[dict[str, Any], ...]:
    """Bind captured source rows to their immutable manifest and observation time."""
    synthetic = bool(artifact.metadata.get("synthetic_test_fixture")) or any(
        "synthetic" in value.casefold()
        for value in (registration.reliability_class, registration.provenance_class)
    )
    capture_reference = {
        "schema_version": "source-capture-evidence-v1",
        "capture_id": result.capture_id,
        "source_key": registration.source_key,
        "manifest_path": str(result.manifest_path.resolve()),
        "manifest_sha256": result.manifest_sha256,
        "snapshot_sha256": result.snapshot_sha256,
        "capture_observed_at": result.capture_observed_at.isoformat(),
        "reliability_class": registration.reliability_class,
        "provenance_class": registration.provenance_class,
        "synthetic_test_fixture": synthetic,
    }
    records: list[dict[str, Any]] = []
    for source_record in artifact.records:
        record = dict(source_record)
        raw_reference = record.get("raw_reference")
        if isinstance(raw_reference, str):
            reference = json.loads(raw_reference)
        elif isinstance(raw_reference, Mapping):
            reference = dict(raw_reference)
        else:
            reference = {}
        row_snapshot_sha256 = (
            record.get("source_snapshot_sha256")
            or reference.get("source_snapshot_sha256")
            or reference.get("snapshot_sha256")
        )
        if row_snapshot_sha256 is not None and row_snapshot_sha256 != result.snapshot_sha256:
            raise ValueError("capture bytes do not match the source row snapshot SHA-256")
        reference["capture_evidence"] = capture_reference
        record["raw_reference"] = json.dumps(
            reference, sort_keys=True, separators=(",", ":")
        )

        if (
            "first_observed_at_capture" in registration.availability_capabilities
            and record.get("availability_basis") is None
            and record.get("source_available_ts") is None
            and record.get("first_observed_at") is None
        ):
            observed_at = result.capture_observed_at.isoformat()
            record.update({
                "availability_basis": "first_observed",
                "first_observed_at": observed_at,
                "source_available_ts": observed_at,
                "source_available_ref": f"capture-manifest-sha256:{result.manifest_sha256}",
            })
            row_evidence = reference.get("source_row_evidence")
            if isinstance(row_evidence, dict):
                availability = row_evidence.get("availability")
                if isinstance(availability, dict):
                    availability.update({
                        "status": "verified",
                        "basis": "first_observed",
                        "available_at": observed_at,
                        "snapshot_available_at": None,
                        "provider_published_at": None,
                        "available_ref": record["source_available_ref"],
                        "interpretation": (
                            "The application first observed these exact bytes at capture time; "
                            "this is not provider publication time."
                        ),
                    })
                    record["raw_reference"] = json.dumps(
                        reference, sort_keys=True, separators=(",", ":")
                    )
        records.append(record)
    return tuple(records)


_attach_capture_evidence = attach_capture_evidence