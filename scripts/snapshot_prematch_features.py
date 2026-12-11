"""Persist immutable strict pre-match feature snapshots for upcoming fixtures."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from scripts.fetch_openfootball import fdco_season
from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.ingestion import feature_set_artifact_sha256, persist_feature_set
from src.db.models import FeatureSet, Match
from src.db.session import create_session_factory
from src.features.feature_builder import build_as_of_features
from src.features.training_data import TRAINING_FEATURE_COLUMNS
from src.market_contracts import DATASET_MARKET_KEYS
from src.temporal import PredictionMode

DEFAULT_FEATURE_VERSION = "strict-prematch-base-features-v1"
DEFAULT_SCHEMA_VERSION = "features-v1"
DEFAULT_GENERATION_VERSION = "strict-prematch-snapshot-h5-v1"
APPLICABLE_MARKETS = tuple(sorted(DATASET_MARKET_KEYS))
SOURCE_REFERENCE_KEYS = (
    "prediction_mode",
    "prediction_cutoff",
    "scheduled_event_time_at_cutoff",
    "snapshot_id",
    "source_record_ids",
    "result_observation_ids",
)


def _timestamp(value: Any, field: str) -> datetime:
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def snapshot_evidence_fingerprint(source_data_reference: dict[str, Any]) -> str:
    """Deterministic fingerprint of the exact pre-match evidence selection."""
    return hashlib.sha256(
        json.dumps(
            source_data_reference,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def snapshot_horizon_is_valid(*, created_at: datetime, cutoff: datetime) -> bool:
    """A strict snapshot must be persisted strictly before its own cutoff."""
    return created_at.astimezone(timezone.utc) < cutoff.astimezone(timezone.utc)


def _json_feature_value(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if pd.isna(value):
        return None
    return float(value)


def _feature_payload(
    match: Match,
    *,
    cutoff: datetime,
    feature_row: dict[str, Any],
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
) -> dict[str, Any]:
    return {
        "schema_version": "strict-prematch-feature-payload-v1",
        "feature_version": feature_version,
        "schema_version_definition": schema_version,
        "feature_generation_version": feature_generation_version,
        "feature_columns": list(TRAINING_FEATURE_COLUMNS),
        "features": {
            name: _json_feature_value(feature_row.get(name))
            for name in TRAINING_FEATURE_COLUMNS
        },
        "match_id": str(match.match_id),
        "league": match.league,
        "season": match.season,
        "kickoff_utc": match.event_time.astimezone(timezone.utc).isoformat(),
        "prediction_cutoff": cutoff.isoformat(),
        "dataset_identity": "strict-prematch-base-features-v1",
        "applicable_markets": list(APPLICABLE_MARKETS),
    }


def build_snapshot_payload(
    match: Match,
    *,
    selector: AsOfSelectionService,
    cutoff_offset_seconds: int,
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
) -> dict[str, Any]:
    if cutoff_offset_seconds < 1:
        raise ValueError("cutoff_offset_seconds must be positive")
    if match.event_time.tzinfo is None or match.event_time.utcoffset() is None:
        raise ValueError("match event_time must be timezone-aware")
    event_time_utc = match.event_time.astimezone(timezone.utc)
    cutoff = event_time_utc - timedelta(seconds=cutoff_offset_seconds)
    if cutoff >= event_time_utc:
        raise ValueError("strict cutoff must precede kickoff")
    frame = build_as_of_features(
        [match],
        as_of_selector=selector,
        prediction_cutoffs={match.match_id: cutoff},
        prediction_mode=PredictionMode.STRICT_PRE_MATCH,
        feature_version=feature_version,
        schema_version=schema_version,
        feature_generation_version=feature_generation_version,
    )
    if len(frame) != 1:
        raise ValueError(f"feature builder returned {len(frame)} rows for match {match.match_id}")
    feature_row = frame.iloc[0].to_dict()
    feature_values = {
        name: _json_feature_value(feature_row.get(name))
        for name in TRAINING_FEATURE_COLUMNS
    }
    missing = sorted(name for name, value in feature_values.items() if value is None)
    if missing:
        raise ValueError(
            f"strict pre-match features are incomplete for match {match.match_id}: {', '.join(missing)}"
        )
    source_data_reference = json.loads(str(feature_row["source_data_reference_json"]))
    for key in SOURCE_REFERENCE_KEYS:
        if key not in source_data_reference:
            raise ValueError(
                f"source_data_reference is missing {key} for match {match.match_id}"
            )
    if source_data_reference.get("prediction_mode") != PredictionMode.STRICT_PRE_MATCH.value:
        raise ValueError("feature row is not STRICT_PRE_MATCH")
    if _timestamp(source_data_reference["prediction_cutoff"], "source cutoff") != cutoff:
        raise ValueError("feature row cutoff does not match requested cutoff")
    scheduled_event_time = _timestamp(
        source_data_reference["scheduled_event_time_at_cutoff"],
        "scheduled_event_time_at_cutoff",
    )
    if scheduled_event_time != event_time_utc:
        raise ValueError("feature row scheduled event time does not match canonical kickoff")
    feature_payload = _feature_payload(
        match,
        cutoff=cutoff,
        feature_row=feature_row,
        feature_version=feature_version,
        schema_version=schema_version,
        feature_generation_version=feature_generation_version,
    )
    artifact_hash = feature_set_artifact_sha256(
        match_id=match.match_id,
        prediction_cutoff=cutoff,
        feature_version=feature_version,
        feature_generation_version=feature_generation_version,
        schema_version=schema_version,
        source_data_reference=source_data_reference,
        feature_payload=feature_payload,
        prediction_mode=PredictionMode.STRICT_PRE_MATCH.value,
        scheduled_event_time_at_cutoff=event_time_utc,
    )
    feature_set_id = uuid5(
        NAMESPACE_URL,
        f"strict-prematch-feature-set:{artifact_hash}",
    )
    return {
        "feature_set_id": feature_set_id,
        "match_id": match.match_id,
        "prediction_cutoff": cutoff,
        "scheduled_event_time_at_cutoff": event_time_utc,
        "source_data_reference": source_data_reference,
        "feature_payload": feature_payload,
        "artifact_hash": artifact_hash,
    }


def persist_snapshot(
    session,
    payload: dict[str, Any],
    *,
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
) -> FeatureSet:
    return persist_feature_set(
        session,
        feature_set_id=payload["feature_set_id"],
        match_id=payload["match_id"],
        prediction_cutoff=payload["prediction_cutoff"],
        feature_version=feature_version,
        feature_generation_version=feature_generation_version,
        source_data_reference=payload["source_data_reference"],
        schema_version=schema_version,
        feature_payload=payload["feature_payload"],
        prediction_mode=PredictionMode.STRICT_PRE_MATCH,
        scheduled_event_time_at_cutoff=payload["scheduled_event_time_at_cutoff"],
        artifact_content_hash=payload["artifact_hash"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--league", default="premier-league")
    parser.add_argument("--season", required=True, help="Season such as 2026-27")
    parser.add_argument("--cutoff-offset-seconds", type=int, default=1)
    parser.add_argument("--feature-version", default=DEFAULT_FEATURE_VERSION)
    parser.add_argument("--schema-version", default=DEFAULT_SCHEMA_VERSION)
    parser.add_argument("--feature-generation-version", default=DEFAULT_GENERATION_VERSION)
    parser.add_argument("--max-fixtures", type=int, default=None)
    args = parser.parse_args()
    if args.cutoff_offset_seconds < 1:
        parser.error("--cutoff-offset-seconds must be positive")
    if args.max_fixtures is not None and args.max_fixtures < 1:
        parser.error("--max-fixtures must be positive")

    season_code = fdco_season(args.season)
    now = datetime.now(timezone.utc)
    summary = {
        "candidates": 0,
        "created": 0,
        "already_present": 0,
        "skipped_after_cutoff": 0,
        "failed": 0,
        "failures": [],
        "snapshots": [],
    }
    factory = create_session_factory(args.database_url)
    with factory() as session:
        matches = list(session.scalars(
            select(Match)
            .where(
                Match.league == args.league,
                Match.season == season_code,
                Match.status == "scheduled",
                Match.event_time > now,
            )
            .order_by(Match.event_time, Match.match_id)
        ))
        if args.max_fixtures is not None:
            matches = matches[: args.max_fixtures]
        summary["candidates"] = len(matches)
        selector = AsOfSelectionService(AsOfSelectionRepository(session))
        for match in matches:
            match_id = match.match_id
            try:
                event_time_utc = match.event_time.astimezone(timezone.utc)
                cutoff = event_time_utc - timedelta(seconds=args.cutoff_offset_seconds)
                if not snapshot_horizon_is_valid(
                    created_at=datetime.now(timezone.utc), cutoff=cutoff
                ):
                    summary["skipped_after_cutoff"] += 1
                    continue
                payload = build_snapshot_payload(
                    match,
                    selector=selector,
                    cutoff_offset_seconds=args.cutoff_offset_seconds,
                    feature_version=args.feature_version,
                    schema_version=args.schema_version,
                    feature_generation_version=args.feature_generation_version,
                )
                existing = session.get(FeatureSet, payload["feature_set_id"])
                try:
                    # A savepoint makes concurrent/idempotent insertion safe without
                    # discarding unrelated pending work in this session.
                    with session.begin_nested():
                        item = persist_snapshot(
                            session,
                            payload,
                            feature_version=args.feature_version,
                            schema_version=args.schema_version,
                            feature_generation_version=args.feature_generation_version,
                        )
                    session.commit()
                except IntegrityError:
                    session.rollback()
                    item = session.get(FeatureSet, payload["feature_set_id"])
                    if item is None:
                        raise
                    existing = item
                    session.commit()
                if existing is None:
                    summary["created"] += 1
                else:
                    summary["already_present"] += 1
                if len(summary["snapshots"]) < 10:
                    source_reference = payload["source_data_reference"]
                    source_ids = source_reference.get("source_record_ids", [])
                    observation_ids = source_reference.get("result_observation_ids", [])
                    summary["snapshots"].append({
                        "match_id": str(item.match_id),
                        "feature_set_id": str(item.feature_set_id),
                        "prediction_cutoff": item.prediction_cutoff.isoformat(),
                        "scheduled_event_time_at_cutoff": item.scheduled_event_time_at_cutoff.isoformat() if item.scheduled_event_time_at_cutoff else None,
                        "artifact_content_hash": item.artifact_content_hash,
                        "evidence_fingerprint": snapshot_evidence_fingerprint(source_reference),
                        "source_record_count": len(source_ids) if isinstance(source_ids, list) else None,
                        "result_observation_count": len(observation_ids) if isinstance(observation_ids, list) else None,
                        "created_at": item.created_at.isoformat() if item.created_at else None,
                    })
            except Exception as error:  # noqa: BLE001
                session.rollback()
                summary["failed"] += 1
                summary["failures"].append({
                    "match_id": str(match_id),
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
