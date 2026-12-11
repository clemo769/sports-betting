"""Build strict prospective market datasets from persisted pre-match snapshots."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.fetch_openfootball import fdco_season
from src.db.session import session_scope
from src.features.prospective_training import (
    MARKET_KEYS,
    STRICT_PROSPECTIVE_DATASET_KIND,
    build_market_dataset_from_snapshots,
    load_strict_snapshots,
    persist_market_dataset,
    verify_market_dataset_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--league", default="premier-league")
    parser.add_argument("--season", required=True, help="Season such as 2026-27")
    parser.add_argument("--label-cutoff", default=None, help="ISO-8601 UTC label cutoff")
    parser.add_argument("--feature-version", default=None)
    parser.add_argument("--schema-version", default=None)
    parser.add_argument("--feature-generation-version", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    label_cutoff = (
        datetime.fromisoformat(args.label_cutoff.replace("Z", "+00:00"))
        if args.label_cutoff else datetime.now(timezone.utc)
    )
    if label_cutoff.tzinfo is None or label_cutoff.utcoffset() is None:
        parser.error("--label-cutoff must be timezone-aware")
    label_cutoff = label_cutoff.astimezone(timezone.utc)
    season_code = fdco_season(args.season)
    summary = {
        "dataset_kind": STRICT_PROSPECTIVE_DATASET_KIND,
        "label_cutoff": label_cutoff.isoformat(),
        "league": args.league,
        "season": args.season,
        "output_dir": str(args.output_dir) if args.output_dir is not None else None,
        "markets": {},
    }
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    with session_scope(args.database_url) as session:
        snapshots = load_strict_snapshots(
            session,
            league=args.league,
            season_code=season_code,
            feature_version=args.feature_version,
            schema_version=args.schema_version,
            feature_generation_version=args.feature_generation_version,
        )
        for market_key in MARKET_KEYS:
            report = build_market_dataset_from_snapshots(
                session,
                league=args.league,
                season_code=season_code,
                market_key=market_key,
                label_cutoff=label_cutoff,
                feature_version=args.feature_version,
                schema_version=args.schema_version,
                feature_generation_version=args.feature_generation_version,
            )
            rows = report.pop("rows")
            market_summary = {
                **report,
                "snapshot_matches_available": len(snapshots),
            }
            if args.output_dir is not None:
                manifest = persist_market_dataset(
                    rows,
                    market_key=market_key,
                    league=args.league,
                    season=season_code,
                    output_dir=args.output_dir,
                    exclusions=report.get("exclusions"),
                    candidate_snapshots=report.get("candidate_snapshots", 0),
                    considered_snapshots=report.get("considered_snapshots", 0),
                    stale_selected_snapshots=report.get("stale_selected_snapshots", 0),
                )
                market_summary["persisted_manifest"] = str(
                    args.output_dir / market_key / "manifest.json"
                )
                market_summary["persisted_status"] = manifest["status"]
                market_summary["persisted_row_count"] = manifest["row_count"]
                market_summary["dataset_sha256"] = manifest["dataset_sha256"]
            summary["markets"][market_key] = market_summary
    if args.output_dir is not None:
        verification_failures = []
        for market_key in MARKET_KEYS:
            verification = verify_market_dataset_manifest(
                args.output_dir / market_key / "manifest.json",
                market_key=market_key,
                league=args.league,
                season=season_code,
            )
            summary["markets"][market_key]["artifact_verified"] = verification["valid"]
            if not verification["valid"]:
                verification_failures.append(
                    f"{market_key}: {verification['reason']}"
                )
        summary["artifact_verification_failures"] = verification_failures
        report_path = args.output_dir / "prospective_training_report.json"
        report_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    if args.output_dir is not None and summary["artifact_verification_failures"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
