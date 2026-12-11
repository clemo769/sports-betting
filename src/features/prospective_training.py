"""Build strict market datasets from immutable pre-match feature snapshots."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from typing import Any, Mapping
from uuid import UUID

import pandas as pd
from sqlalchemy import select

from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.models import FeatureSet, Match, ResultObservation
from src.features.training_data import (
    TRAINING_FEATURE_COLUMNS,
    build_as_of_training_dataset,
    validate_training_dataset,
)
from src.temporal import PredictionMode

MARKET_KEYS = (
    "market_1_ou_25",
    "market_2_1x2",
    "market_3_btts",
    "market_4_corners_ou_85",
    "market_5_corners_ou_95",
    "market_6_cards_unweighted_ou_35",
    "market_7_cards_weighted_ou_35",
)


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
    for match_id, snapshots in sorted(snapshots_by_match.items(), key=lambda item: str(item[0])):
        match = matches_by_id.get(match_id)
        if match is None:
            exclusions["match_not_found"] += 1
            continue
        # Select the latest pre-kickoff snapshot. Only snapshots created before
        # kickoff can represent what was genuinely knowable before the match.
        eligible_snapshots = [
            snapshot for snapshot in snapshots
            if snapshot.prediction_cutoff < match.event_time
            and snapshot.created_at < match.event_time
        ]
        if not eligible_snapshots:
            exclusions["no_pre_kickoff_feature_snapshot"] += 1
            continue
        snapshot = eligible_snapshots[-1]
        considered += 1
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
        "candidate_snapshots": len(snapshots_by_match),
        "considered_snapshots": considered,
        "eligible_training_examples": int(len(result)),
        "exclusions": dict(sorted(exclusions.items())),
        "class_distribution": class_distribution,
        "rows": result,
    }
