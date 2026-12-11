"""List and manually execute registered source captures."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID

from src.db.capture_registry import list_registered_sources, persist_capture_run
from src.db.session import session_scope
from scripts.fetch_openfootball import fdco_season
from scripts.link_captured_sources import link_latest_captures
from src.ingestion.registered_adapters import (
    fdco_download_adapter,
    fdco_file_adapter,
    fdco_records_from_snapshot,
    openfootball_adapter,
    source_record_id,
)
from src.ingestion.football_data_org_capture import (
    football_data_org_adapter,
    football_data_org_records_from_snapshot,
)
from src.ingestion.source_registry import (
    CaptureArtifact,
    CaptureOrchestrator,
    CaptureResult,
    attach_capture_evidence,
    default_source_registry,
)
from src.models.artifact_storage import read_verified_bytes


def _adapter_for(source_key: str, args: argparse.Namespace):
    if source_key == "openfootball.premier-league":
        return openfootball_adapter(
            season=args.season,
            league=args.league,
            capture_root=args.capture_root,
            venue_metadata_path=args.venue_metadata,
        )
    if source_key == "football-data.co.uk.local-files":
        if args.fdco_file is None:
            raise ValueError("FDCO capture requires --fdco-file")
        return fdco_file_adapter(
            csv_path=args.fdco_file,
            league=args.league,
            venue_metadata_path=args.venue_metadata,
        )
    if source_key == "football-data.co.uk.premier-league-current":
        return fdco_download_adapter(
            season=args.season,
            league=args.league,
            capture_root=args.capture_root,
            venue_metadata_path=args.venue_metadata,
        )
    if source_key == "football-data.org.premier-league":
        return football_data_org_adapter(
            season=args.season,
            league=args.league,
            capture_root=args.capture_root,
            venue_metadata_path=args.venue_metadata,
        )
    raise ValueError(f"no adapter implementation for source {source_key!r}")


def _persist_callback(database_url: str):
    def persist(registration, result: CaptureResult, records) -> None:
        manifest = json.loads(result.manifest_path.read_bytes())
        with session_scope(database_url) as session:
            persist_capture_run(
                session,
                registration=registration,
                result=result,
                records=records,
                manifest=manifest,
            )
    return persist


def _read_capture_manifest(capture_root: Path, capture_id: str) -> tuple[CaptureResult, dict[str, Any]]:
    path = capture_root / "runs" / f"{capture_id}.json"
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not path.is_file() or not sidecar.is_file():
        raise ValueError(f"capture {capture_id} manifest or hash sidecar is missing")
    digest = sidecar.read_text(encoding="ascii").strip()
    manifest = json.loads(read_verified_bytes(path, digest))
    if not isinstance(manifest, dict):
        raise ValueError(f"capture {capture_id} manifest is not an object")
    if manifest.get("capture_id") != capture_id:
        raise ValueError(f"capture {capture_id} manifest identity mismatch")
    observed_at = datetime.fromisoformat(
        str(manifest["capture_observed_at"]).replace("Z", "+00:00")
    )
    result = CaptureResult(
        capture_id=capture_id,
        source_key=str(manifest["source_key"]),
        status=str(manifest["status"]),
        capture_observed_at=observed_at,
        snapshot_sha256=manifest.get("snapshot_sha256"),
        manifest_path=path,
        manifest_sha256=digest,
        record_count=int(manifest.get("record_count", 0)),
        error=manifest.get("error"),
    )
    return result, manifest


def _recover_fdco_capture(capture_id: str, args: argparse.Namespace, registry, root: Path) -> dict[str, Any]:
    result, manifest = _read_capture_manifest(root, capture_id)
    if result.status != "succeeded":
        raise ValueError(f"capture {capture_id} is {result.status!r}; only succeeded captures can be recovered")
    registration = registry.get(result.source_key)
    if registration.source_key != "football-data.co.uk.premier-league-current":
        raise ValueError(f"recovery is not implemented for source {registration.source_key!r}")
    if result.snapshot_sha256 is None:
        raise ValueError("succeeded capture is missing its snapshot SHA-256")
    snapshot_value = manifest.get("snapshot_path")
    if not isinstance(snapshot_value, str) or not snapshot_value:
        raise ValueError("capture manifest is missing its snapshot path")
    content = read_verified_bytes(Path(snapshot_value), result.snapshot_sha256)

    metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
    season = str(metadata.get("season") or args.season)
    season_code = str(metadata.get("season_code") or fdco_season(season))
    provider_filename = str(metadata.get("provider_filename") or "E0.csv")
    league = str(metadata.get("league") or args.league)

    records = fdco_records_from_snapshot(
        content=content,
        season_code=season_code,
        league=league,
        source_filename=provider_filename,
        snapshot_label=Path(snapshot_value).name,
        venue_metadata_path=args.venue_metadata,
    )
    if len(records) != result.record_count:
        raise ValueError(
            f"recovered FDCO row count {len(records)} differs from captured count {result.record_count}"
        )
    lineage = manifest.get("lineage") if isinstance(manifest.get("lineage"), dict) else {}
    expected_ids = [str(value) for value in lineage.get("source_record_ids", [])]
    actual_ids = [source_record_id(dict(record)) for record in records]
    if len(actual_ids) != len(expected_ids) or sorted(actual_ids) != sorted(expected_ids):
        raise ValueError("recovered FDCO rows do not match the capture lineage source_record_ids")

    artifact = CaptureArtifact(
        content=content,
        metadata=metadata,
        records=records,
        lineage={
            key: tuple(str(value) for value in lineage.get(key, []))
            for key in ("source_record_ids", "canonical_match_ids", "feature_set_ids")
        },
    )
    records_with_evidence = attach_capture_evidence(registration, result, artifact)
    with session_scope(args.database_url) as session:
        saved = persist_capture_run(
            session,
            registration=registration,
            result=result,
            records=records_with_evidence,
            manifest=manifest,
        )
        canonical_linking = link_latest_captures(session, league=league, season=season)
    return {
        "capture_id": str(saved.capture_id),
        "source_key": saved.source_key,
        "status": saved.status,
        "capture_observed_at": saved.capture_observed_at.isoformat(),
        "snapshot_sha256": saved.snapshot_sha256,
        "record_count": saved.record_count,
        "source_record_ids": len(saved.source_record_ids),
        "canonical_linking": canonical_linking,
    }


def _recover_football_data_org_capture(
    capture_id: str, args: argparse.Namespace, registry, root: Path
) -> dict[str, Any]:
    result, manifest = _read_capture_manifest(root, capture_id)
    if result.status != "succeeded":
        raise ValueError(f"capture {capture_id} is {result.status!r}; only succeeded captures can be recovered")
    registration = registry.get(result.source_key)
    if registration.source_key != "football-data.org.premier-league":
        raise ValueError(f"recovery is not implemented for source {registration.source_key!r}")
    if result.snapshot_sha256 is None:
        raise ValueError("succeeded capture is missing its snapshot SHA-256")
    snapshot_value = manifest.get("snapshot_path")
    if not isinstance(snapshot_value, str) or not snapshot_value:
        raise ValueError("capture manifest is missing its snapshot path")
    content = read_verified_bytes(Path(snapshot_value), result.snapshot_sha256)

    metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
    season = str(metadata.get("season") or args.season)
    league = str(metadata.get("league") or args.league)
    http_status = metadata.get("http_status")
    http_etag = metadata.get("http_etag_claim")

    parsed_metadata, records = football_data_org_records_from_snapshot(
        content=content,
        season=season,
        league=league,
        captured_at=result.capture_observed_at,
        http_status=http_status if isinstance(http_status, int) else None,
        http_etag=http_etag if isinstance(http_etag, str) else None,
    )
    if len(records) != result.record_count:
        raise ValueError(
            f"recovered football-data.org row count {len(records)} differs from captured count {result.record_count}"
        )
    lineage = manifest.get("lineage") if isinstance(manifest.get("lineage"), dict) else {}
    expected_ids = [str(value) for value in lineage.get("source_record_ids", [])]
    actual_ids = [source_record_id(dict(record)) for record in records]
    if len(actual_ids) != len(expected_ids) or sorted(actual_ids) != sorted(expected_ids):
        raise ValueError(
            "recovered football-data.org rows do not match the capture lineage source_record_ids"
        )

    artifact = CaptureArtifact(
        content=content,
        metadata=parsed_metadata,
        records=records,
        lineage={
            key: tuple(str(value) for value in lineage.get(key, []))
            for key in ("source_record_ids", "canonical_match_ids", "feature_set_ids")
        },
    )
    records_with_evidence = attach_capture_evidence(registration, result, artifact)
    with session_scope(args.database_url) as session:
        saved = persist_capture_run(
            session,
            registration=registration,
            result=result,
            records=records_with_evidence,
            manifest=manifest,
        )
        canonical_linking = link_latest_captures(session, league=league, season=season)
    return {
        "capture_id": str(saved.capture_id),
        "source_key": saved.source_key,
        "status": saved.status,
        "capture_observed_at": saved.capture_observed_at.isoformat(),
        "snapshot_sha256": saved.snapshot_sha256,
        "record_count": saved.record_count,
        "source_record_ids": len(saved.source_record_ids),
        "canonical_linking": canonical_linking,
    }


def _result_payload(result: CaptureResult) -> dict[str, Any]:
    return {
        "capture_id": result.capture_id,
        "source_key": result.source_key,
        "status": result.status,
        "capture_observed_at": result.capture_observed_at.isoformat(),
        "snapshot_sha256": result.snapshot_sha256,
        "manifest_path": str(result.manifest_path),
        "manifest_sha256": result.manifest_sha256,
        "record_count": result.record_count,
        "error": result.error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, default=Path("data/captures"))
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--season", default="2026-27")
    parser.add_argument("--league", default="premier-league")
    parser.add_argument("--venue-metadata", type=Path, default=None)
    parser.add_argument("--fdco-file", type=Path, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    list_parser = subparsers.add_parser("list", help="list configured sources")
    list_parser.add_argument("--database", action="store_true", help="read persisted registry status from DATABASE_URL")
    status_parser = subparsers.add_parser("status", help="show a source's last local capture status")
    status_parser.add_argument("source_key")
    status_parser.add_argument("--database", action="store_true")
    capture_parser = subparsers.add_parser("capture", help="manually capture one source")
    capture_parser.add_argument("source_key")
    subparsers.add_parser("run-due", help="run registered sources currently due for capture")
    verify_parser = subparsers.add_parser("verify", help="verify a local capture manifest and snapshot")
    verify_parser.add_argument("capture_id")
    recover_parser = subparsers.add_parser(
        "recover",
        help="replay an existing successful capture from verified local evidence, without downloading",
    )
    recover_parser.add_argument("capture_id")
    args = parser.parse_args()

    registry = default_source_registry()
    root = args.capture_root
    if args.command in {"list", "status"} and args.database:
        if not args.database_url:
            parser.error("--database requires --database-url or DATABASE_URL")
        with session_scope(args.database_url) as session:
            entries = list_registered_sources(session)
        if args.command == "status":
            entries = [item for item in entries if item["source_key"] == args.source_key]
            if not entries:
                raise SystemExit(f"source {args.source_key!r} is not registered in the database")
        print(json.dumps(entries, indent=2, default=str))
        return 0
    if args.command == "list":
        output = []
        for registration in registry.list():
            output.append({
                "source_key": registration.source_key,
                "provider": registration.provider,
                "sport": registration.sport,
                "competitions": registration.competitions,
                "data_types": registration.data_types,
                "adapter_entrypoint": registration.adapter_entrypoint,
                "reliability_class": registration.reliability_class,
                "provenance_class": registration.provenance_class,
                "availability_capabilities": registration.availability_capabilities,
                "capture_interval_seconds": (
                    registration.capture_interval.total_seconds()
                    if registration.capture_interval is not None else None
                ),
                "enabled": registration.enabled,
            })
        print(json.dumps(output, indent=2))
        return 0
    if args.command == "status":
        print(json.dumps(registry.status(root, args.source_key), indent=2))
        return 0
    if args.command == "verify":
        capture_id = str(UUID(args.capture_id))
        result, _ = _read_capture_manifest(root, capture_id)
        verifier = CaptureOrchestrator(registry, root, {})
        verified = verifier.verify(result)
        print(json.dumps({"status": "verified", "capture_id": capture_id, "manifest": verified}, indent=2))
        return 0

    if args.command == "recover":
        if not args.database_url:
            parser.error("recover requires --database-url or DATABASE_URL")
        capture_id = str(UUID(args.capture_id))
        result, _ = _read_capture_manifest(root, capture_id)
        recover_handlers = {
            "football-data.co.uk.premier-league-current": _recover_fdco_capture,
            "football-data.org.premier-league": _recover_football_data_org_capture,
        }
        recover = recover_handlers.get(result.source_key)
        if recover is None:
            raise SystemExit(f"recovery is not implemented for source {result.source_key!r}")
        payload = recover(capture_id, args, registry, root)
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if not args.database_url:
        parser.error("capture/run-due requires --database-url or DATABASE_URL")
    selected = {}
    if args.command == "capture":
        selected[args.source_key] = _adapter_for(args.source_key, args)
    elif args.command == "run-due":
        selected["openfootball.premier-league"] = _adapter_for("openfootball.premier-league", args)
        selected["football-data.co.uk.premier-league-current"] = _adapter_for(
            "football-data.co.uk.premier-league-current", args
        )
        selected["football-data.org.premier-league"] = _adapter_for(
            "football-data.org.premier-league", args
        )
        if args.fdco_file is not None:
            selected["football-data.co.uk.local-files"] = _adapter_for("football-data.co.uk.local-files", args)
    orchestrator = CaptureOrchestrator(
        registry,
        root,
        selected,
        persist=_persist_callback(args.database_url),
    )
    results = (
        (orchestrator.run_source(args.source_key),)
        if args.command == "capture"
        else orchestrator.run_due()
    )
    with session_scope(args.database_url) as session:
        canonical_linking = link_latest_captures(
            session,
            league=args.league,
            season=args.season,
        )
    print(json.dumps({
        "captures": [_result_payload(result) for result in results],
        "canonical_linking": canonical_linking,
    }, indent=2, default=str))
    return 0 if all(result.status in {"succeeded", "duplicate"} for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
