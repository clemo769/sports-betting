"""Build strict market datasets from immutable pre-match feature snapshots."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID

import pandas as pd
from sqlalchemy import select

from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.models import FeatureSet, Match, ResultObservation, SourceRecord
from src.features.training_data import (
    TRAINING_FEATURE_COLUMNS,
    build_as_of_training_dataset,
    validate_training_dataset,
)
from src.source_evidence import canonical_json_bytes
from src.temporal import PredictionMode

STRICT_PROSPECTIVE_DATASET_KIND = "strict_prospective_v1"
PROSPECTIVE_MARKET_MANIFEST_SCHEMA = "prospective-market-dataset-manifest-v1"
PROSPECTIVE_DATASET_CONTENT_SCHEMA = "prospective-market-dataset-content-v1"

MARKET_KEYS = (
    "market_1_ou_25",
    "market_2_1x2",
    "market_3_btts",
    "market_4_corners_ou_85",
    "market_5_corners_ou_95",
    "market_6_cards_unweighted_ou_35",
    "market_7_cards_weighted_ou_35",
)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(timezone.utc)


def select_prematch_snapshot(
    snapshots: list[FeatureSet],
    match: Match,
) -> tuple[FeatureSet | None, str | None]:
    """Select the latest valid snapshot strictly before the canonical kickoff.

    Validity requires a strict mode, a recorded schedule, a cutoff before that
    schedule, persistence before the cutoff, and a schedule equal to the current
    canonical kickoff. Older snapshots superseded by a schedule revision are
    rejected with an explicit reason rather than treated as malformed.
    """
    kickoff = _utc(match.event_time)
    valid: list[FeatureSet] = []
    saw_schedule_superseded = False
    saw_cutoff_violation = False
    saw_invalid_payload = False
    for snapshot in sorted(
        snapshots,
        key=lambda item: (item.created_at or datetime.min.replace(tzinfo=timezone.utc), str(item.feature_set_id)),
    ):
        if snapshot.prediction_mode != PredictionMode.STRICT_PRE_MATCH.value:
            continue
        if snapshot.scheduled_event_time_at_cutoff is None or snapshot.created_at is None:
            continue
        scheduled = _utc(snapshot.scheduled_event_time_at_cutoff)
        cutoff = _utc(snapshot.prediction_cutoff)
        created_at = _utc(snapshot.created_at)
        if cutoff >= scheduled:
            saw_cutoff_violation = True
            continue
        if created_at >= cutoff:
            saw_cutoff_violation = True
            continue
        if scheduled != kickoff:
            saw_schedule_superseded = True
            continue
        try:
            feature_row_from_snapshot(snapshot)
        except (ValueError, TypeError):
            saw_invalid_payload = True
            continue
        valid.append(snapshot)
    if valid:
        return valid[-1], None
    if saw_schedule_superseded:
        return None, "snapshot_schedule_superseded"
    if saw_invalid_payload:
        return None, "snapshot_payload_invalid"
    if saw_cutoff_violation:
        return None, "no_pre_kickoff_feature_snapshot"
    return None, "no_pre_kickoff_feature_snapshot"


def _snapshot_evidence_horizon(snapshot: FeatureSet) -> datetime | None:
    reference = snapshot.source_data_reference if isinstance(snapshot.source_data_reference, dict) else {}
    rows = reference.get("source_availability_evidence")
    if not isinstance(rows, list):
        return None
    values: list[datetime] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw = item.get("source_available_at")
        if not isinstance(raw, str) or not raw:
            continue
        try:
            values.append(_utc(datetime.fromisoformat(raw.replace("Z", "+00:00"))))
        except ValueError:
            continue
    return max(values) if values else None


def snapshot_staleness(session, snapshot: FeatureSet) -> dict[str, Any]:
    """Compare a snapshot's evidence horizon with currently eligible source evidence."""
    cutoff = _utc(snapshot.prediction_cutoff)
    latest: datetime | None = None
    for record in session.scalars(
        select(SourceRecord).where(SourceRecord.match_id == snapshot.match_id)
    ):
        if AsOfSelectionService.is_synthetic_source_record(record):
            continue
        try:
            available_at, _, _ = AsOfSelectionService.source_record_availability(record)
        except ValueError:
            continue
        if available_at is None:
            continue
        available_at = _utc(available_at)
        if available_at > cutoff:
            continue
        if latest is None or available_at > latest:
            latest = available_at
    horizon = _snapshot_evidence_horizon(snapshot)
    comparison = horizon or _utc(snapshot.created_at)
    stale = latest is not None and latest > comparison
    return {
        "stale": stale,
        "evidence_horizon": comparison.isoformat(),
        "latest_eligible_source_available_at": latest.isoformat() if latest else None,
    }


def _normalized_dataset_records(rows: pd.DataFrame) -> list[dict[str, Any]]:
    if rows.empty:
        return []
    frame = rows
    if "training_example_sha256" in frame.columns:
        frame = frame.sort_values("training_example_sha256", kind="mergesort")
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def canonical_dataset_sha256(rows: pd.DataFrame) -> str:
    payload = {
        "schema": PROSPECTIVE_DATASET_CONTENT_SCHEMA,
        "rows": _normalized_dataset_records(rows),
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _unique_column(rows: pd.DataFrame, column: str) -> list[str]:
    if rows.empty or column not in rows.columns:
        return []
    return sorted({str(value) for value in rows[column].tolist() if value is not None and str(value)})


def _json_array_column(rows: pd.DataFrame, column: str) -> list[str]:
    if rows.empty or column not in rows.columns:
        return []
    values: set[str] = set()
    for raw in rows[column].tolist():
        if not isinstance(raw, str) or not raw:
            continue
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, list):
            values.update(str(item) for item in parsed if item is not None)
    return sorted(values)


def build_market_dataset_manifest(
    rows: pd.DataFrame,
    *,
    market_key: str,
    league: str,
    season: str,
    exclusions: Mapping[str, int] | None = None,
    candidate_snapshots: int = 0,
    considered_snapshots: int = 0,
    stale_selected_snapshots: int = 0,
) -> dict[str, Any]:
    row_count = int(len(rows))
    dataset_sha = canonical_dataset_sha256(rows)
    market_identity = _unique_column(rows, "market_identity_sha256")
    feature_versions = _unique_column(rows, "feature_version")
    schema_versions = _unique_column(rows, "schema_version")
    generation_versions = _unique_column(rows, "feature_generation_version")
    class_distribution: dict[str, int] = {}
    if row_count and "label_value" in rows.columns:
        class_distribution = {
            str(key): int(value)
            for key, value in rows["label_value"].value_counts().sort_index().items()
        }
    return {
        "schema_version": PROSPECTIVE_MARKET_MANIFEST_SCHEMA,
        "dataset_kind": STRICT_PROSPECTIVE_DATASET_KIND,
        "status": "persisted" if row_count else "empty",
        "market_key": market_key,
        "market_identity_sha256": market_identity[0] if len(market_identity) == 1 else None,
        "league": league,
        "season": season,
        "row_count": row_count,
        "dataset_sha256": dataset_sha if row_count else None,
        "artifact": f"dataset-{dataset_sha}.parquet" if row_count else None,
        "artifact_sha256": None,
        "artifact_size_bytes": None,
        "feature_columns": list(TRAINING_FEATURE_COLUMNS),
        "feature_versions": feature_versions,
        "schema_versions": schema_versions,
        "feature_generation_versions": generation_versions,
        "prediction_cutoffs": _unique_column(rows, "prediction_cutoff"),
        "scheduled_event_times": _unique_column(rows, "scheduled_event_time"),
        "label_cutoffs": _unique_column(rows, "label_cutoff"),
        "match_ids": _unique_column(rows, "match_id"),
        "feature_set_ids": _unique_column(rows, "feature_set_id"),
        "training_example_sha256": _unique_column(rows, "training_example_sha256"),
        "source_record_ids": _json_array_column(rows, "source_record_ids_json"),
        "result_observation_ids": _json_array_column(rows, "result_observation_ids_json"),
        "class_distribution": class_distribution,
        "exclusions": dict(sorted((exclusions or {}).items())),
        "candidate_snapshots": int(candidate_snapshots),
        "considered_snapshots": int(considered_snapshots),
        "stale_selected_snapshots": int(stale_selected_snapshots),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _verify_artifact_contents(market_dir: Path, manifest: Mapping[str, Any]) -> None:
    artifact_name = manifest.get("artifact")
    row_count = manifest.get("row_count")
    dataset_sha = manifest.get("dataset_sha256")
    if not isinstance(artifact_name, str) or not artifact_name:
        raise ValueError("persisted market manifest lacks an artifact name")
    artifact_path = market_dir / artifact_name
    if not artifact_path.exists():
        raise ValueError(f"persisted market artifact is missing: {artifact_path}")
    expected_file_sha = manifest.get("artifact_sha256")
    if isinstance(expected_file_sha, str) and expected_file_sha:
        if _sha256_file(artifact_path) != expected_file_sha:
            raise ValueError(f"persisted market artifact hash mismatch: {artifact_path}")
    stored = pd.read_parquet(artifact_path)
    if len(stored) != row_count:
        raise ValueError(f"persisted market artifact row count mismatch: {artifact_path}")
    if canonical_dataset_sha256(stored) != dataset_sha:
        raise ValueError(f"persisted market dataset identity mismatch: {artifact_path}")
    missing = [name for name in TRAINING_FEATURE_COLUMNS if name not in stored.columns]
    if missing:
        raise ValueError(
            f"persisted market artifact lacks feature columns: {', '.join(missing)}"
        )


def persist_market_dataset(
    rows: pd.DataFrame,
    *,
    market_key: str,
    league: str,
    season: str,
    output_dir: str | Path,
    exclusions: Mapping[str, int] | None = None,
    candidate_snapshots: int = 0,
    considered_snapshots: int = 0,
    stale_selected_snapshots: int = 0,
) -> dict[str, Any]:
    """Persist one immutable market dataset plus its deterministic manifest."""
    market_dir = Path(output_dir) / market_key
    market_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_market_dataset_manifest(
        rows,
        market_key=market_key,
        league=league,
        season=season,
        exclusions=exclusions,
        candidate_snapshots=candidate_snapshots,
        considered_snapshots=considered_snapshots,
        stale_selected_snapshots=stale_selected_snapshots,
    )
    if manifest["status"] == "persisted":
        artifact_path = market_dir / str(manifest["artifact"])
        if not artifact_path.exists():
            temporary = artifact_path.with_name(f".{artifact_path.name}.tmp")
            rows.to_parquet(temporary, index=False)
            os.replace(temporary, artifact_path)
        manifest["artifact_sha256"] = _sha256_file(artifact_path)
        manifest["artifact_size_bytes"] = artifact_path.stat().st_size
        _verify_artifact_contents(market_dir, manifest)
    manifest_path = market_dir / "manifest.json"
    payload = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False).encode("utf-8")
    if not manifest_path.exists() or manifest_path.read_bytes() != payload:
        _atomic_write_bytes(manifest_path, payload)
    return manifest


def verify_market_dataset_manifest(
    manifest_path: str | Path,
    *,
    market_key: str | None = None,
    league: str | None = None,
    season: str | None = None,
) -> dict[str, Any]:
    """Validate a persisted market artifact and return its verified summary."""
    path = Path(manifest_path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest is not a JSON object")
        if manifest.get("schema_version") != PROSPECTIVE_MARKET_MANIFEST_SCHEMA:
            raise ValueError("unsupported market manifest schema")
        if manifest.get("dataset_kind") != STRICT_PROSPECTIVE_DATASET_KIND:
            raise ValueError("market manifest is not strict prospective data")
        if market_key is not None and manifest.get("market_key") != market_key:
            raise ValueError("market manifest key mismatch")
        if league is not None and manifest.get("league") != league:
            raise ValueError("market manifest league mismatch")
        if season is not None and manifest.get("season") != season:
            raise ValueError("market manifest season mismatch")
        row_count = int(manifest.get("row_count") or 0)
        if manifest.get("status") == "persisted":
            _verify_artifact_contents(path.parent, manifest)
        elif manifest.get("status") == "empty":
            if row_count != 0:
                raise ValueError("empty market manifest has a non-zero row count")
        else:
            raise ValueError("unknown market manifest status")
        return {
            "valid": True,
            "reason": None,
            "manifest_path": str(path),
            "row_count": row_count,
            "dataset_sha256": manifest.get("dataset_sha256"),
            "artifact": manifest.get("artifact"),
            "artifact_path": (
                str(path.parent / str(manifest["artifact"]))
                if manifest.get("artifact") else None
            ),
            "manifest": manifest,
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return {
            "valid": False,
            "reason": str(error),
            "manifest_path": str(path),
            "row_count": 0,
            "dataset_sha256": None,
            "artifact": None,
            "artifact_path": None,
            "manifest": None,
        }


def feature_row_from_snapshot(feature_set: FeatureSet) -> dict[str, Any]:
    """Convert one persisted strict feature set into a training feature row."""
    if feature_set.prediction_mode != PredictionMode.STRICT_PRE_MATCH.value:
        raise ValueError(f"feature set {feature_set.feature_set_id} is not STRICT_PRE_MATCH")
    if feature_set.scheduled_event_time_at_cutoff is None:
        raise ValueError(f"feature set {feature_set.feature_set_id} lacks scheduled event time")
    payload = feature_set.feature_payload if isinstance(feature_set.feature_payload, dict) else {}
    features = payload.get("features") if isinstance(payload.get("features"), dict) else {}
    missing = [
        name for name in TRAINING_FEATURE_COLUMNS
        if features.get(name) is None
    ]
    if missing:
        raise ValueError(
            f"feature set {feature_set.feature_set_id} is missing features: {', '.join(missing)}"
        )
    source_reference = (
        feature_set.source_data_reference
        if isinstance(feature_set.source_data_reference, dict) else {}
    )
    return {
        "feature_set_id": str(feature_set.feature_set_id),
        "match_id": str(feature_set.match_id),
        "match_date_utc": feature_set.scheduled_event_time_at_cutoff.isoformat(),
        "scheduled_event_time": feature_set.scheduled_event_time_at_cutoff.isoformat(),
        "prediction_cutoff": feature_set.prediction_cutoff.isoformat(),
        "prediction_mode": feature_set.prediction_mode,
        "feature_version": feature_set.feature_version,
        "schema_version": feature_set.schema_version,
        "feature_generation_version": feature_set.feature_generation_version,
        "source_data_reference_json": json.dumps(
            source_reference, sort_keys=True, separators=(",", ":")
        ),
        "source_record_ids_json": json.dumps(
            source_reference.get("source_record_ids", []), separators=(",", ":")
        ),
        "result_observation_ids_json": json.dumps(
            source_reference.get("result_observation_ids", []), separators=(",", ":")
        ),
        "source_availability_evidence_json": json.dumps(
            source_reference.get("source_availability_evidence", []),
            sort_keys=True,
            separators=(",", ":"),
        ),
        "target_match_metadata_json": json.dumps(
            source_reference.get("target_match_metadata", {}),
            sort_keys=True,
            separators=(",", ":"),
        ),
        "prior_match_metadata_json": json.dumps(
            source_reference.get("prior_match_metadata", []),
            sort_keys=True,
            separators=(",", ":"),
        ),
        "result_finality_evidence_json": json.dumps(
            source_reference.get("result_finality_evidence", []),
            sort_keys=True,
            separators=(",", ":"),
        ),
        "excluded_source_records_json": "[]",
        "unresolved_temporal_issues_json": "[]",
        "unknown_availability": False,
        "unknown_result_finality": False,
        "unknown_observation_time": False,
        **{
            name: float(features[name])
            for name in TRAINING_FEATURE_COLUMNS
        },
    }


def _reason_code(error: Exception) -> str:
    message = str(error).casefold()
    if "missing features" in message:
        return "missing_required_features"
    if "feature row" in message or "feature snapshot" in message or "source_data_reference" in message:
        return "feature_payload_invalid"
    if "no eligible result observation" in message:
        return "no_verified_final_result"
    if "required fields" in message or "missing" in message and "label" in message:
        return "missing_market_statistics"
    if "conflict" in message:
        return "conflicting_final_result"
    if "availability" in message:
        return "label_availability_ineligible"
    if "finality" in message:
        return "label_finality_ineligible"
    if "observation time" in message:
        return "label_observation_time_ineligible"
    if "prior metadata" in message:
        return "feature_prior_metadata_ineligible"
    return f"{type(error).__name__.casefold()}"


def load_strict_snapshots(
    session,
    *,
    league: str,
    season_code: str,
    feature_version: str | None = None,
    schema_version: str | None = None,
    feature_generation_version: str | None = None,
) -> dict[UUID, list[FeatureSet]]:
    statement = (
        select(FeatureSet)
        .join(Match, FeatureSet.match_id == Match.match_id)
        .where(
            Match.league == league,
            Match.season == season_code,
            FeatureSet.prediction_mode == PredictionMode.STRICT_PRE_MATCH.value,
        )
        .order_by(FeatureSet.created_at, FeatureSet.feature_set_id)
    )
    if feature_version is not None:
        statement = statement.where(FeatureSet.feature_version == feature_version)
    if schema_version is not None:
        statement = statement.where(FeatureSet.schema_version == schema_version)
    if feature_generation_version is not None:
        statement = statement.where(
            FeatureSet.feature_generation_version == feature_generation_version
        )
    snapshots: dict[UUID, list[FeatureSet]] = {}
    for item in session.scalars(statement):
        snapshots.setdefault(item.match_id, []).append(item)
    return snapshots


def build_market_dataset_from_snapshots(
    session,
    *,
    league: str,
    season_code: str,
    market_key: str,
    label_cutoff: datetime,
    feature_version: str | None = None,
    schema_version: str | None = None,
    feature_generation_version: str | None = None,
) -> dict[str, Any]:
    snapshots_by_match = load_strict_snapshots(
        session,
        league=league,
        season_code=season_code,
        feature_version=feature_version,
        schema_version=schema_version,
        feature_generation_version=feature_generation_version,
    )
    matches_by_id = {
        match.match_id: match
        for match in session.scalars(
            select(Match).where(Match.league == league, Match.season == season_code)
        )
    }
    matches_with_results = set(session.scalars(
        select(ResultObservation.match_id).distinct()
    ))
    selector = AsOfSelectionService(AsOfSelectionRepository(session))
    exclusions: Counter[str] = Counter()
    rows: list[pd.DataFrame] = []
    considered = 0
    stale_selected = 0
    for match_id, snapshots in sorted(snapshots_by_match.items(), key=lambda item: str(item[0])):
        match = matches_by_id.get(match_id)
        if match is None:
            exclusions["match_not_found"] += 1
            continue
        if match.status == "cancelled":
            exclusions["fixture_cancelled"] += 1
            continue
        snapshot, exclusion = select_prematch_snapshot(snapshots, match)
        if snapshot is None:
            exclusions[exclusion or "no_pre_kickoff_feature_snapshot"] += 1
            continue
        considered += 1
        if snapshot_staleness(session, snapshot)["stale"]:
            stale_selected += 1
        if match_id not in matches_with_results:
            exclusions["no_verified_final_result"] += 1
            continue
        try:
            feature_row = feature_row_from_snapshot(snapshot)
            dataset = build_as_of_training_dataset(
                [match],
                as_of_selector=selector,
                prediction_cutoffs={match_id: snapshot.prediction_cutoff},
                label_cutoff=label_cutoff,
                feature_version=snapshot.feature_version,
                schema_version=snapshot.schema_version,
                feature_generation_version=snapshot.feature_generation_version,
                market_key=market_key,
                feature_rows={str(match_id): feature_row},
            )
            rows.append(dataset)
        except Exception as error:  # noqa: BLE001
            exclusions[_reason_code(error)] += 1
    if rows:
        result = validate_training_dataset(pd.concat(rows, ignore_index=True))
    else:
        result = pd.DataFrame()
    class_distribution = {}
    if not result.empty:
        class_distribution = {
            str(key): int(value)
            for key, value in result["label_value"].value_counts().sort_index().items()
        }
    return {
        "market_key": market_key,
        "candidate_snapshots": sum(len(items) for items in snapshots_by_match.values()),
        "candidate_matches_with_snapshots": len(snapshots_by_match),
        "considered_snapshots": considered,
        "stale_selected_snapshots": stale_selected,
        "eligible_training_examples": int(len(result)),
        "exclusions": dict(sorted(exclusions.items())),
        "class_distribution": class_distribution,
        "rows": result,
    }
