"""Report capture health and strict evidence readiness from persisted database records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pandas as pd
from sqlalchemy import func, select

from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.capture_registry import list_registered_sources
from src.db.lifecycle import validate_observation_finality
from src.db.models import CaptureRun, Match, PredictionAttempt, ResultObservation, SourceRecord
from src.db.result_finality import validate_observation_time_evidence
from src.db.session import session_scope
from src.features.feature_builder import build_as_of_features
from src.features.training_data import (
    TRAINING_FEATURE_COLUMNS,
    _market_result_values,
    build_as_of_training_dataset,
    validate_training_dataset,
)
from src.market_contracts import DATASET_MARKET_KEYS, REQUIRED_MARKETS
from src.models.artifact_storage import read_verified_bytes
from scripts.fetch_openfootball import fdco_season
from src.temporal import PredictionMode


REQUIRED_DATASET_MARKETS = (
    "market_1_ou_25",
    "market_2_1x2",
    "market_3_btts",
    "market_4_corners_ou_85",
    "market_5_corners_ou_95",
    "market_6_cards_unweighted_ou_35",
    "market_7_cards_weighted_ou_35",
)


def _reference(record: SourceRecord) -> dict[str, Any]:
    if not record.raw_reference:
        return {}
    try:
        value = json.loads(record.raw_reference)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _is_synthetic(record: SourceRecord) -> bool:
    return AsOfSelectionService.is_synthetic_source_record(record)


def _verified_schedule_cutoff(record: SourceRecord) -> datetime | None:
    if record.availability_basis != "first_observed" or record.source_available_ts is None:
        return None
    if _is_synthetic(record):
        return None
    reference = _reference(record)
    evidence = reference.get("source_row_evidence")
    schedule = evidence.get("schedule_enrichment") if isinstance(evidence, dict) else None
    values = schedule.get("values") if isinstance(schedule, dict) else None
    if not isinstance(values, list) or not any(
        isinstance(item, dict) and item.get("kickoff_utc") for item in values
    ):
        return None
    try:
        available_at, _, _ = AsOfSelectionService.source_record_availability(record)
    except ValueError:
        return None
    if available_at is None or record.source_event_ts is None or available_at >= record.source_event_ts:
        return None
    return available_at


def _latest_snapshot_record_ids(session, capture: CaptureRun) -> list[UUID]:
    current = capture
    visited: set[UUID] = set()
    while current.capture_id not in visited:
        visited.add(current.capture_id)
        if current.source_record_ids:
            return [UUID(str(value)) for value in current.source_record_ids]
        if current.duplicate_of_capture_id is None:
            break
        prior = session.get(CaptureRun, current.duplicate_of_capture_id)
        if prior is None:
            break
        current = prior
    return []


def _capture_health(session, *, now: datetime) -> dict[str, Any]:
    registrations = list_registered_sources(session)
    all_records = list(session.scalars(select(SourceRecord)))
    all_observations = list(session.scalars(select(ResultObservation)))
    records_by_id = {record.source_record_id: record for record in all_records}
    observations_by_source: dict[str, list[ResultObservation]] = defaultdict(list)
    for observation in all_observations:
        source = records_by_id.get(observation.source_record_id) if observation.source_record_id else None
        if source is not None:
            observations_by_source[source.source].append(observation)

    source_reports = []
    for registration in registrations:
        runs = list(session.scalars(
            select(CaptureRun)
            .where(CaptureRun.source_key == registration["source_key"])
            .order_by(CaptureRun.capture_observed_at, CaptureRun.capture_id)
        ))
        last_attempt = runs[-1] if runs else None
        successful = [run for run in runs if run.status in {"succeeded", "duplicate"}]
        last_success = successful[-1] if successful else None
        failures = [run for run in runs if run.status == "failed"]
        verified_manifest = False
        snapshot_bytes_verified = False
        latest_record_ids: list[UUID] = []
        if last_success is not None:
            try:
                read_verified_bytes(Path(last_success.manifest_path), last_success.manifest_sha256)
                verified_manifest = True
                latest_record_ids = _latest_snapshot_record_ids(session, last_success)
                if last_success.snapshot_path and last_success.snapshot_sha256:
                    read_verified_bytes(Path(last_success.snapshot_path), last_success.snapshot_sha256)
                    snapshot_bytes_verified = True
            except (OSError, ValueError):
                verified_manifest = False
        latest_records = [records_by_id[identity] for identity in latest_record_ids if identity in records_by_id]
        useful_rows = [
            record for record in latest_records
            if record.match_id is not None
            and _verified_schedule_cutoff(record) is not None
        ]
        source_name = registration["provider"]
        source_observations = observations_by_source.get(source_name, [])
        final_results = 0
        corners_complete = 0
        cards_complete = 0
        for observation in source_observations:
            source = records_by_id.get(observation.source_record_id) if observation.source_record_id else None
            if source is None or _is_synthetic(source):
                continue
            try:
                finality = validate_observation_finality(observation.result_data, source)
                time_status = validate_observation_time_evidence(observation.result_data, observation.observed_at)
            except ValueError:
                continue
            if finality.get("status") != "final" or time_status != "verified":
                continue
            final_results += 1
            stats = observation.result_data.get("fdco_stats", {})
            if isinstance(stats, dict):
                if all(stats.get(key) is not None for key in ("hc", "ac")):
                    corners_complete += 1
                if all(stats.get(key) is not None for key in ("hy", "ay", "hr", "ar")):
                    cards_complete += 1

        source_records = [record for record in all_records if record.source == source_name]
        snapshots_by_fixture: dict[tuple[UUID | None, str], set[str]] = defaultdict(set)
        rejection_counts: Counter[str] = Counter()
        for record in source_records:
            reference = _reference(record)
            snapshot_id = reference.get("source_snapshot_id") or reference.get("snapshot_id")
            snapshots_by_fixture[(record.match_id, record.source_id)].add(str(snapshot_id or "unknown"))
            if _is_synthetic(record):
                rejection_counts["synthetic_test_fixture"] += 1
            if record.availability_basis is None:
                rejection_counts["unknown_availability"] += 1
            elif record.availability_basis == "provider_publication" and record.source_available_ts is None:
                rejection_counts["publication_not_accessibility"] += 1
            if (
                record.source_available_ts is not None
                and record.source_event_ts is not None
                and record.source_available_ts > record.source_event_ts
            ):
                rejection_counts["first_observed_after_event"] += 1
            if record.match_id is None:
                rejection_counts["unlinked_canonical_match"] += 1
        revisions_detected = sum(len(snapshots) > 1 for snapshots in snapshots_by_fixture.values())
        last_status = last_attempt.status if last_attempt is not None else "never_captured"
        interval = registration.get("capture_interval_seconds")
        overdue = bool(
            interval is not None
            and (
                last_success is None
                or (now - last_success.capture_observed_at).total_seconds() >= interval
            )
        )
        if last_attempt is not None and last_attempt.status == "failed":
            health_status = "failed_last_attempt"
        elif overdue:
            health_status = "capture_overdue"
        elif not verified_manifest or not snapshot_bytes_verified:
            health_status = "capture_evidence_not_verifiable"
        elif not useful_rows:
            health_status = "no_useful_canonical_fixture_data"
        elif source_name == "football-data.co.uk" and not (final_results or corners_complete or cards_complete):
            health_status = "fixture_data_captured_stats_not_yet_available"
        else:
            health_status = "useful_data_captured"
        source_reports.append({
            **registration,
            "health_status": health_status,
            "last_attempted_capture": last_attempt.capture_observed_at.isoformat() if last_attempt else None,
            "last_attempt_status": last_status,
            "last_successful_capture": last_success.capture_observed_at.isoformat() if last_success else None,
            "capture_failure_count": len(failures),
            "capture_overdue": overdue,
            "last_failure": {
                "capture_id": str(failures[-1].capture_id),
                "capture_observed_at": failures[-1].capture_observed_at.isoformat(),
                "error": failures[-1].error,
            } if failures else None,
            "verified_snapshot_manifest": verified_manifest,
            "verified_snapshot_bytes": snapshot_bytes_verified,
            "latest_snapshot_record_count": len(latest_records),
            "canonical_fixture_record_count": len(useful_rows),
            "final_result_observation_count": final_results,
            "complete_corner_observation_count": corners_complete,
            "missing_corner_observation_count": max(0, final_results - corners_complete),
            "complete_card_observation_count": cards_complete,
            "missing_card_observation_count": max(0, final_results - cards_complete),
            "distinct_snapshots_per_fixture_detected": revisions_detected,
            "evidence_rejected_by_reason": dict(sorted(rejection_counts.items())),
        })

    matches = list(session.scalars(select(Match)))
    upcoming = [match for match in matches if match.status == "scheduled" and match.event_time > now]
    final_observation_count = sum(
        1 for observation in all_observations
        if is_final_observation(observation, records_by_id)
    )
    return {
        "generated_at": now.isoformat(),
        "registered_sources": source_reports,
        "coverage": {
            "canonical_match_count": len(matches),
            "upcoming_scheduled_match_count": len(upcoming),
            "result_observation_count": len(all_observations),
            "verified_final_result_observation_count": final_observation_count,
            "prediction_attempt_count": session.scalar(select(func.count()).select_from(PredictionAttempt)) or 0,
        },
    }


def is_final_observation(observation: ResultObservation, records_by_id: dict[UUID, SourceRecord]) -> bool:
    source = records_by_id.get(observation.source_record_id) if observation.source_record_id else None
    if source is None or _is_synthetic(source):
        return False
    try:
        return (
            validate_observation_finality(observation.result_data, source).get("status") == "final"
            and validate_observation_time_evidence(observation.result_data, observation.observed_at) == "verified"
        )
    except ValueError:
        return False


def _market_value_map(result_data: dict[str, Any]) -> dict[str, Any]:
    values = dict(result_data)
    stats = result_data.get("fdco_stats")
    if isinstance(stats, dict):
        values.update({
            "home_corners": stats.get("hc"), "away_corners": stats.get("ac"),
            "home_yellows": stats.get("hy"), "away_yellows": stats.get("ay"),
            "home_reds": stats.get("hr"), "away_reds": stats.get("ar"),
            "half_time_home_goals": stats.get("hthg"), "half_time_away_goals": stats.get("htag"),
        })
    return values


def _candidate_cutoff(records: list[SourceRecord]) -> datetime | None:
    candidates = [
        cutoff for record in records
        if (cutoff := _verified_schedule_cutoff(record)) is not None
    ]
    return min(candidates) if candidates else None


def _reason_code(error: Exception) -> str:
    message = str(error).casefold()
    for key in (
        "synthetic", "unknown_source_availability", "availability", "finality",
        "observation_time", "schedule", "conflict", "no eligible", "source",
    ):
        if key in message:
            return key.replace(" ", "_")
    return type(error).__name__.casefold()


def _evidence_readiness(
    session,
    *,
    league: str,
    season: str,
    now: datetime,
    minimum_training_examples: int,
) -> dict[str, Any]:
    matches = list(session.scalars(select(Match).where(Match.league == league, Match.season == fdco_season(season))))
    records = list(session.scalars(select(SourceRecord).where(SourceRecord.match_id.is_not(None))))
    records_by_match: dict[UUID, list[SourceRecord]] = defaultdict(list)
    for record in records:
        if record.match_id is not None:
            records_by_match[record.match_id].append(record)
    selector = AsOfSelectionService(AsOfSelectionRepository(session))
    cutoffs = {
        match.match_id: cutoff
        for match in matches
        if (cutoff := _candidate_cutoff(records_by_match.get(match.match_id, []))) is not None
    }
    feature_rows: dict[UUID, dict[str, Any]] = {}
    feature_reasons: Counter[str] = Counter()
    for match in matches:
        cutoff = cutoffs.get(match.match_id)
        if cutoff is None:
            feature_reasons["no_verified_prospective_schedule_cutoff"] += 1
            continue
        try:
            frame = build_as_of_features(
                [match],
                as_of_selector=selector,
                prediction_cutoffs={match.match_id: cutoff},
                prediction_mode=PredictionMode.STRICT_PRE_MATCH,
                feature_version="prospective-readiness-v1",
                schema_version="prospective-readiness-v1",
                feature_generation_version="readiness-report-v1",
            )
            row = frame.iloc[0].to_dict()
            reference = json.loads(str(row["source_data_reference_json"]))
            source_ids = reference.get("source_record_ids")
            availability = reference.get("source_availability_evidence")
            if not isinstance(source_ids, list) or not source_ids:
                feature_reasons["no_eligible_pre_match_source_records"] += 1
                continue
            if not isinstance(availability, list) or any(
                not isinstance(item, dict) or item.get("availability_status") != "verified"
                for item in availability
            ):
                feature_reasons["feature_availability_unverified"] += 1
                continue
            feature_rows[match.match_id] = row
        except Exception as error:
            feature_reasons[_reason_code(error)] += 1

    label_rows_by_match: dict[UUID, list[dict[str, Any]]] = {}
    label_reasons: Counter[str] = Counter()
    matches_with_result_observations = set(session.scalars(select(ResultObservation.match_id)))
    for match in matches:
        if match.match_id not in matches_with_result_observations:
            label_rows_by_match[match.match_id] = []
            label_reasons["no_defensible_final_label"] += 1
            continue
        try:
            selection = selector.select_target_result(match, label_cutoff=now)
            selected = []
            for observation in selection.selected_result_observations:
                source = next((row for row in records_by_match.get(match.match_id, [])
                               if row.source_record_id == observation.source_record_id), None)
                if source is None or _is_synthetic(source):
                    continue
                if (
                    observation.finality_status != "final"
                    or observation.observation_time_status != "verified"
                    or observation.availability_status != "verified"
                ):
                    continue
                selected.append({"observation": observation, "source": source})
            label_rows_by_match[match.match_id] = selected
            if not selected:
                label_reasons["no_defensible_final_label"] += 1
        except Exception as error:
            label_rows_by_match[match.match_id] = []
            label_reasons[_reason_code(error)] += 1

    market_reports = {}
    for market_key in REQUIRED_DATASET_MARKETS:
        contract = REQUIRED_MARKETS[DATASET_MARKET_KEYS[market_key]]
        complete_stats: set[UUID] = set()
        label_available: set[UUID] = set()
        for match in matches:
            valid_outcomes = set()
            for item in label_rows_by_match.get(match.match_id, []):
                try:
                    valid_outcomes.add(contract.result_outcome(_market_value_map(item["observation"].result_data)))
                except ValueError:
                    continue
            if valid_outcomes:
                complete_stats.add(match.match_id)
            if len(valid_outcomes) == 1:
                label_available.add(match.match_id)

        eligible_examples = []
        exclusions: Counter[str] = Counter()
        for match in matches:
            if match.match_id not in cutoffs:
                exclusions["no_verified_prospective_schedule_cutoff"] += 1
                continue
            if match.match_id not in feature_rows:
                exclusions["pre_match_feature_evidence_ineligible"] += 1
                continue
            if match.match_id not in label_available:
                exclusions["label_unavailable_or_incomplete"] += 1
                continue
            try:
                dataset = build_as_of_training_dataset(
                    [match],
                    as_of_selector=selector,
                    prediction_cutoffs={match.match_id: cutoffs[match.match_id]},
                    label_cutoff=now,
                    feature_version="prospective-readiness-v1",
                    schema_version="prospective-readiness-v1",
                    feature_generation_version="readiness-report-v1",
                    market_key=market_key,
                )
                dataset = validate_training_dataset(dataset)
                if dataset.empty:
                    exclusions["strict_dataset_empty"] += 1
                elif not all(pd.notna(dataset.iloc[0].get(column)) for column in TRAINING_FEATURE_COLUMNS):
                    exclusions["required_feature_values_missing"] += 1
                else:
                    eligible_examples.append(dataset.iloc[0])
            except Exception as error:
                exclusions[_reason_code(error)] += 1

        event_dates = [pd.Timestamp(row["match_date_utc"]).date().isoformat() for row in eligible_examples]
        count = len(eligible_examples)
        market_reports[market_key] = {
            "market_identity_sha256": contract.identity_sha256,
            "canonical_matches_available": len(matches),
            "matches_with_complete_target_statistics": len(complete_stats),
            "matches_with_defensible_label_availability": len(label_available),
            "matches_with_eligible_pre_match_feature_evidence": len(feature_rows),
            "matches_excluded": len(matches) - count,
            "exclusion_reasons": dict(sorted(exclusions.items())),
            "complete_strict_training_examples": count,
            "earliest_eligible_event_date": min(event_dates) if event_dates else None,
            "latest_eligible_event_date": max(event_dates) if event_dates else None,
            "training_readiness": (
                "enough_evidence_to_attempt_training"
                if count >= minimum_training_examples
                else "accumulating_evidence" if count else "no_eligible_examples"
            ),
            "minimum_training_examples": minimum_training_examples,
            "model_activation_performed": False,
        }
    return {
        "league": league,
        "season": season,
        "label_cutoff": now.isoformat(),
        "match_count": len(matches),
        "eligible_schedule_cutoff_count": len(cutoffs),
        "pre_match_feature_exclusion_reasons": dict(sorted(feature_reasons.items())),
        "label_exclusion_reasons": dict(sorted(label_reasons.items())),
        "markets": market_reports,
    }


def build_report(session, *, league: str, season: str, minimum_training_examples: int) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    health = _capture_health(session, now=now)
    readiness = _evidence_readiness(
        session,
        league=league,
        season=season,
        now=now,
        minimum_training_examples=minimum_training_examples,
    )
    return {"source_health": health, "evidence_readiness": readiness}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--league", default="premier-league")
    parser.add_argument("--season", required=True, help="Season such as 2026-27")
    parser.add_argument("--minimum-training-examples", type=int, default=100)
    args = parser.parse_args()
    if args.minimum_training_examples < 1:
        parser.error("--minimum-training-examples must be positive")
    with session_scope(args.database_url) as session:
        report = build_report(
            session,
            league=args.league,
            season=args.season,
            minimum_training_examples=args.minimum_training_examples,
        )
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()