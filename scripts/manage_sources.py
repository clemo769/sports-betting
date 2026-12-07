"""List and manually execute registered source captures."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID

from src.db.capture_registry import list_registered_sources, persist_capture_run
from src.db.session import session_scope
from src.ingestion.registered_adapters import fdco_file_adapter, openfootball_adapter
from src.ingestion.source_registry import CaptureOrchestrator, CaptureResult, default_source_registry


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
        path = root / "runs" / f"{capture_id}.json"
        digest_path = path.with_suffix(path.suffix + ".sha256")
        manifest_bytes = path.read_bytes()
        digest = digest_path.read_text(encoding="ascii").strip()
        result_manifest = json.loads(manifest_bytes)
        result = CaptureResult(
            capture_id=capture_id,
            source_key=result_manifest["source_key"],
            status=result_manifest["status"],
            capture_observed_at=__import__("datetime").datetime.fromisoformat(
                result_manifest["capture_observed_at"].replace("Z", "+00:00")
            ),
            snapshot_sha256=result_manifest.get("snapshot_sha256"),
            manifest_path=path,
            manifest_sha256=digest,
            record_count=int(result_manifest.get("record_count", 0)),
            error=result_manifest.get("error"),
        )
        verifier = CaptureOrchestrator(registry, root, {})
        verified = verifier.verify(result)
        print(json.dumps({"status": "verified", "capture_id": capture_id, "manifest": verified}, indent=2))
        return 0

    if not args.database_url:
        parser.error("capture/run-due requires --database-url or DATABASE_URL")
    selected = {}
    if args.command == "capture":
        selected[args.source_key] = _adapter_for(args.source_key, args)
    elif args.command == "run-due":
        selected["openfootball.premier-league"] = _adapter_for("openfootball.premier-league", args)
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
    print(json.dumps([_result_payload(result) for result in results], indent=2))
    return 0 if all(result.status in {"succeeded", "duplicate"} for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
