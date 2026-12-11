"""Report capture health and strict evidence readiness from persisted database records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID

from sqlalchemy import func, select

from src.db.as_of import AsOfSelectionRepository, AsOfSelectionService
from src.db.capture_registry import list_registered_sources
from src.db.lifecycle import validate_observation_finality
from src.db.models import CaptureRun, Match, PredictionAttempt, ResultObservation, SourceRecord
from src.db.result_finality import validate_observation_time_evidence
from src.db.session import session_scope
from src.features.prospective_training import (
    feature_row_from_snapshot,
    load_strict_snapshots,
    snapshot_staleness,
    verify_market_dataset_manifest,
)
from src.features.training_data import _market_result_values
from src.market_contracts import DATASET_MARKET_KEYS, REQUIRED_MARKETS
from src.models.artifact_storage import read_verified_bytes
from scripts.fetch_openfootball import fdco_season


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
            "source_record_count": len(all_records),
            "capture_run_count": session.scalar(
                select(func.count()).select_from(CaptureRun)
            ) or 0,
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


def _reason_code(error: Exception) -> str:
    message = str(error).casefold()
    for key in (
        "synthetic", "unknown_source_availability", "availability", "finality",
        "observation_time", "schedule", "conflict", "no eligible", "source",
    ):
        if key in message:
            return key.replace(" ", "_")
    return type(error).__name__.casefold()


def _as_utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _snapshot_lifecycle(
    session,
    *,
    matches: list[Match],
    snapshots_by_match: dict[UUID, list[Any]],
) -> dict[str, Any]:
    matches_by_id = {match.match_id: match for match in matches}
    counts: Counter[str] = Counter()
    per_match: dict[str, dict[str, Any]] = {}
    for match_id, snapshots in snapshots_by_match.items():
        match = matches_by_id.get(match_id)
        if match is None:
            counts["orphan_snapshots"] += len(snapshots)
            continue
        kickoff = _as_utc(match.event_time, "match.event_time")
        valid = []
        schedule_superseded = 0
        for snapshot in snapshots:
            counts["strict_snapshot_count"] += 1
            if snapshot.scheduled_event_time_at_cutoff is None or snapshot.created_at is None:
                counts["snapshot_missing_horizon"] += 1
                continue
            cutoff = _as_utc(snapshot.prediction_cutoff, "prediction_cutoff")
            scheduled = _as_utc(
                snapshot.scheduled_event_time_at_cutoff,
                "scheduled_event_time_at_cutoff",
            )
            created_at = _as_utc(snapshot.created_at, "snapshot.created_at")
            if cutoff >= scheduled or created_at >= cutoff:
                counts["snapshot_cutoff_violation"] += 1
                continue
            if scheduled != kickoff:
                schedule_superseded += 1
                counts["snapshot_schedule_superseded"] += 1
                continue
            try:
                feature_row_from_snapshot(snapshot)
            except (ValueError, TypeError) as error:
                counts["snapshot_invalid_payload"] += 1
                per_match.setdefault(str(match_id), {"invalid_payload_reasons": Counter()})[
                    "invalid_payload_reasons"
                ][_reason_code(error)] += 1
                continue
            valid.append(snapshot)
        counts["valid_pre_match_snapshot_count"] += len(valid)
        if valid:
            counts["matches_with_valid_snapshot"] += 1
            for snapshot in valid:
                if snapshot_staleness(session, snapshot)["stale"]:
                    counts["stale_snapshot_count"] += 1
            latest = valid[-1]
            staleness = snapshot_staleness(session, latest)
            if staleness["stale"]:
                counts["matches_with_stale_latest_snapshot"] += 1
            per_match[str(match_id)] = {
                "snapshot_count": len(snapshots),
                "valid_snapshot_count": len(valid),
                "latest_feature_set_id": str(latest.feature_set_id),
                "latest_stale": staleness["stale"],
                "latest_evidence_horizon": staleness["evidence_horizon"],
                "latest_eligible_source_available_at": staleness["latest_eligible_source_available_at"],
            }
        else:
            counts["matches_without_valid_snapshot"] += 1
            if schedule_superseded:
                counts["matches_with_schedule_superseded_only"] += 1
    counts["matches_without_valid_snapshot"] += sum(
        1 for match in matches if match.match_id not in snapshots_by_match
    )
    return {"counts": dict(sorted(counts.items())), "per_match": per_match}


def _persisted_market_dataset(
    dataset_dir: Path | None,
    *,
    market_key: str,
    league: str,
    season_code: str,
) -> dict[str, Any]:
    if dataset_dir is None:
        return {
            "status": "not_configured",
            "valid": False,
            "reason": "dataset directory was not provided",
            "row_count": 0,
            "dataset_sha256": None,
            "artifact_path": None,
            "manifest_path": None,
            "manifest_modified_at": None,
            "manifest": None,
        }
    manifest_path = dataset_dir / market_key / "manifest.json"
    verification = verify_market_dataset_manifest(
        manifest_path,
        market_key=market_key,
        league=league,
        season=season_code,
    )
    if not verification["valid"]:
        return {
            "status": "invalid",
            "valid": False,
            "reason": verification["reason"],
            "row_count": 0,
            "dataset_sha256": None,
            "artifact_path": None,
            "manifest_path": verification["manifest_path"],
            "manifest_modified_at": None,
            "manifest": None,
        }
    manifest = verification["manifest"] or {}
    manifest_modified_at = (
        datetime.fromtimestamp(manifest_path.stat().st_mtime, timezone.utc).isoformat()
        if manifest_path.exists() else None
    )
    return {
        "status": manifest.get("status", "unknown"),
        "valid": True,
        "reason": None,
        "row_count": verification["row_count"],
        "dataset_sha256": verification["dataset_sha256"],
        "artifact_path": verification["artifact_path"],
        "manifest_path": verification["manifest_path"],
        "manifest_modified_at": manifest_modified_at,
        "manifest": manifest,
    }


def _parse_iso(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _iso_max(values: list[Any]) -> str | None:
    parsed = [item for item in (_parse_iso(value) for value in values) if item is not None]
    return max(parsed).isoformat() if parsed else None


def _sum_reasons(exclusions: Mapping[str, Any], names: set[str]) -> int:
    return sum(int(value) for key, value in exclusions.items() if key in names)


def _monitor_metrics(report: Mapping[str, Any]) -> dict[str, Any]:
    readiness = report.get("evidence_readiness") if isinstance(report.get("evidence_readiness"), dict) else {}
    aggregate = readiness.get("aggregate") if isinstance(readiness.get("aggregate"), dict) else {}
    markets = readiness.get("markets") if isinstance(readiness.get("markets"), dict) else {}
    aggregate_metrics = {
        "total_fixtures_observed": int(aggregate.get("total_fixtures_observed") or readiness.get("match_count") or 0),
        "upcoming_fixtures": int(aggregate.get("upcoming_fixtures") or 0),
        "completed_fixtures": int(aggregate.get("completed_fixtures") or 0),
        "cancelled_fixtures": int(aggregate.get("cancelled_fixtures") or 0),
        "valid_pre_match_snapshots": int(aggregate.get("valid_pre_match_snapshots") or 0),
        "stale_snapshots": int(aggregate.get("stale_snapshots") or 0),
        "fixtures_with_verified_final_results": int(
            aggregate.get("fixtures_with_verified_final_results") or 0
        ),
        "paired_snapshot_result_fixtures": int(
            aggregate.get("paired_snapshot_result_fixtures") or 0
        ),
        "persisted_strict_training_rows": int(
            aggregate.get("persisted_strict_training_rows") or 0
        ),
        "valid_market_datasets": int(aggregate.get("valid_market_datasets") or 0),
        "total_exclusions": int(aggregate.get("total_exclusions") or 0),
        "sources_failed_last_attempt": int(aggregate.get("sources_failed_last_attempt") or 0),
        "sources_overdue": int(aggregate.get("sources_overdue") or 0),
        "sources_evidence_unverifiable": int(
            aggregate.get("sources_evidence_unverifiable") or 0
        ),
    }
    market_metrics: dict[str, Any] = {}
    for market_key, item in markets.items():
        if not isinstance(item, dict):
            continue
        exclusions = item.get("exclusion_reasons") if isinstance(item.get("exclusion_reasons"), dict) else {}
        persisted_dataset = item.get("persisted_dataset") if isinstance(item.get("persisted_dataset"), dict) else {}
        market_metrics[market_key] = {
            "persisted_strict_training_rows": int(
                item.get("persisted_strict_training_examples")
                or item.get("strict_eligible_training_rows")
                or 0
            ),
            "valid_pre_match_snapshots": int(item.get("valid_pre_match_snapshots") or 0),
            "fixtures_with_verified_final_results": int(
                item.get("fixtures_with_verified_final_results")
                or item.get("matches_with_complete_target_statistics")
                or 0
            ),
            "paired_snapshot_result_fixtures": int(
                item.get("paired_snapshot_result_fixtures") or 0
            ),
            "excluded_rows": int(
                item.get("excluded_rows") or sum(int(value) for value in exclusions.values())
            ),
            "conflicting_final_results": int(item.get("conflicting_final_results") or 0),
            "exclusions": {str(key): int(value) for key, value in exclusions.items()},
            "dataset_sha256": (
                item.get("dataset_artifact_sha256")
                or persisted_dataset.get("dataset_sha256")
            ),
        }
    return {"aggregate": aggregate_metrics, "markets": market_metrics}


def compare_prospective_reports(
    current: Mapping[str, Any],
    previous: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compare monitoring counts without inventing history when no prior report exists."""
    current_metrics = _monitor_metrics(current)
    previous_metrics = _monitor_metrics(previous) if previous is not None else None
    current_generated = (
        current.get("source_health", {}).get("generated_at")
        if isinstance(current.get("source_health"), dict) else None
    )
    previous_generated = (
        previous.get("source_health", {}).get("generated_at")
        if previous is not None and isinstance(previous.get("source_health"), dict) else None
    )
    comparison: dict[str, Any] = {
        "previous_available": previous is not None,
        "current_generated_at": current_generated,
        "previous_generated_at": previous_generated,
        "aggregate": {},
        "markets": {},
    }
    for key, current_value in current_metrics["aggregate"].items():
        previous_value = (
            previous_metrics["aggregate"].get(key) if previous_metrics is not None else None
        )
        comparison["aggregate"][key] = {
            "current": current_value,
            "previous": previous_value,
            "delta": current_value - previous_value if previous_value is not None else None,
        }
    for market_key, current_values in current_metrics["markets"].items():
        previous_values = (
            previous_metrics["markets"].get(market_key) if previous_metrics is not None else None
        )
        market_comparison: dict[str, Any] = {}
        for key, current_value in current_values.items():
            if key == "exclusions":
                continue
            previous_value = previous_values.get(key) if previous_values is not None else None
            if key == "dataset_sha256":
                market_comparison[key] = {
                    "current": current_value,
                    "previous": previous_value,
                    "changed": (
                        previous_value is not None
                        and current_value is not None
                        and previous_value != current_value
                    ),
                }
            else:
                market_comparison[key] = {
                    "current": current_value,
                    "previous": previous_value,
                    "delta": current_value - previous_value if previous_value is not None else None,
                }
        current_exclusions = current_values.get("exclusions", {})
        previous_exclusions = (
            previous_values.get("exclusions", {}) if previous_values is not None else {}
        )
        market_comparison["exclusions"] = {}
        for reason in sorted(set(current_exclusions) | set(previous_exclusions)):
            current_count = int(current_exclusions.get(reason, 0))
            previous_count = int(previous_exclusions.get(reason, 0)) if previous_values is not None else None
            market_comparison["exclusions"][reason] = {
                "current": current_count,
                "previous": previous_count,
                "delta": current_count - previous_count if previous_count is not None else None,
            }
        comparison["markets"][market_key] = market_comparison
    return comparison


def _write_json_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(payload + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_previous_health(history_dir: Path) -> dict[str, Any] | None:
    candidates = [history_dir / "latest.json"]
    candidates.extend(sorted(history_dir.glob("prospective-health-*.json"), reverse=True))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _evidence_readiness(
    session,
    *,
    league: str,
    season: str,
    now: datetime,
    minimum_training_examples: int,
    dataset_dir: Path | None,
) -> dict[str, Any]:
    season_code = fdco_season(season)
    matches = list(session.scalars(
        select(Match).where(Match.league == league, Match.season == season_code)
    ))
    records = list(session.scalars(select(SourceRecord).where(SourceRecord.match_id.is_not(None))))
    records_by_match: dict[UUID, list[SourceRecord]] = defaultdict(list)
    for record in records:
        if record.match_id is not None:
            records_by_match[record.match_id].append(record)
    selector = AsOfSelectionService(AsOfSelectionRepository(session))

    snapshots_by_match = load_strict_snapshots(
        session,
        league=league,
        season_code=season_code,
    )
    snapshot_lifecycle = _snapshot_lifecycle(
        session,
        matches=matches,
        snapshots_by_match=snapshots_by_match,
    )
    records_by_source_id = {record.source_record_id: record for record in records}
    verified_final_observations = sum(
        1 for observation in session.scalars(select(ResultObservation))
        if is_final_observation(observation, records_by_source_id)
    )
    latest_capture = session.scalar(
        select(CaptureRun)
        .where(CaptureRun.status.in_(("succeeded", "duplicate")))
        .order_by(CaptureRun.capture_observed_at.desc(), CaptureRun.capture_id.desc())
        .limit(1)
    )
    latest_capture_at = latest_capture.capture_observed_at.isoformat() if latest_capture else None
    latest_snapshot_at = _iso_max([
        snapshot.created_at
        for snapshots in snapshots_by_match.values()
        for snapshot in snapshots
        if snapshot.created_at is not None
    ])
    upcoming_fixtures = [
        match for match in matches
        if match.status == "scheduled" and match.event_time is not None and match.event_time > now
    ]
    completed_fixtures = [match for match in matches if match.status == "completed"]
    cancelled_fixtures = [match for match in matches if match.status == "cancelled"]
    valid_snapshot_match_ids = {
        UUID(match_id)
        for match_id, item in snapshot_lifecycle["per_match"].items()
        if int(item.get("valid_snapshot_count") or 0) > 0
    }
    aggregate_complete_stats: set[UUID] = set()
    aggregate_label_available: set[UUID] = set()
    aggregate_conflicts: set[UUID] = set()
    total_persisted_rows = 0
    total_exclusions = 0
    total_missing_features = 0
    total_missing_evidence = 0
    valid_market_datasets = 0
    latest_dataset_builds: list[str] = []
    missing_feature_reasons = {
        "missing_required_features",
        "feature_payload_invalid",
    }
    missing_evidence_reasons = {
        "no_verified_final_result",
        "missing_market_statistics",
        "label_availability_ineligible",
        "label_finality_ineligible",
        "label_observation_time_ineligible",
        "feature_prior_metadata_ineligible",
    }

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
        conflicting: set[UUID] = set()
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
            elif len(valid_outcomes) > 1:
                conflicting.add(match.match_id)

        persisted = _persisted_market_dataset(
            dataset_dir,
            market_key=market_key,
            league=league,
            season_code=season_code,
        )
        persisted_rows = int(persisted["row_count"]) if persisted["valid"] else 0
        manifest = persisted["manifest"] or {}
        exclusions = (
            manifest.get("exclusions")
            if isinstance(manifest.get("exclusions"), dict)
            else {}
        )
        excluded_rows = sum(int(value) for value in exclusions.values())
        missing_features = _sum_reasons(exclusions, missing_feature_reasons)
        missing_evidence = _sum_reasons(exclusions, missing_evidence_reasons)
        event_times = manifest.get("scheduled_event_times") or []
        event_dates = sorted(
            str(value)[:10] for value in event_times if isinstance(value, str) and value
        )
        if not persisted["valid"]:
            readiness = (
                "no_persisted_dataset"
                if dataset_dir is None
                else "dataset_invalid"
            )
        elif manifest.get("status") == "empty" or persisted_rows == 0:
            readiness = "no_eligible_examples"
        elif persisted_rows >= minimum_training_examples:
            readiness = "enough_evidence_to_attempt_training"
        else:
            readiness = "accumulating_evidence"
        aggregate_complete_stats.update(complete_stats)
        aggregate_label_available.update(label_available)
        aggregate_conflicts.update(conflicting)
        total_persisted_rows += persisted_rows
        total_exclusions += excluded_rows
        total_missing_features += missing_features
        total_missing_evidence += missing_evidence
        if persisted["valid"]:
            valid_market_datasets += 1
        if persisted["manifest_modified_at"]:
            latest_dataset_builds.append(persisted["manifest_modified_at"])
        market_reports[market_key] = {
            "market_identity_sha256": contract.identity_sha256,
            "total_fixtures_observed": len(matches),
            "upcoming_fixtures": len(upcoming_fixtures),
            "completed_fixtures": len(completed_fixtures),
            "cancelled_fixtures": len(cancelled_fixtures),
            "canonical_matches_available": len(matches),
            "matches_with_complete_target_statistics": len(complete_stats),
            "matches_with_defensible_label_availability": len(label_available),
            "fixtures_with_verified_final_results": len(complete_stats),
            "strict_snapshots": snapshot_lifecycle["counts"].get("strict_snapshot_count", 0),
            "valid_pre_match_snapshots": snapshot_lifecycle["counts"].get(
                "valid_pre_match_snapshot_count", 0
            ),
            "stale_snapshots": snapshot_lifecycle["counts"].get("stale_snapshot_count", 0),
            "schedule_superseded_snapshots": snapshot_lifecycle["counts"].get(
                "snapshot_schedule_superseded", 0
            ),
            "matches_with_valid_snapshot": snapshot_lifecycle["counts"].get(
                "matches_with_valid_snapshot", 0
            ),
            "matches_without_valid_snapshot": snapshot_lifecycle["counts"].get(
                "matches_without_valid_snapshot", 0
            ),
            "paired_snapshot_result_fixtures": len(valid_snapshot_match_ids & label_available),
            "conflicting_final_results": len(conflicting),
            "persisted_dataset": {
                key: persisted[key]
                for key in (
                    "status",
                    "valid",
                    "reason",
                    "row_count",
                    "dataset_sha256",
                    "artifact_path",
                    "manifest_path",
                    "manifest_modified_at",
                )
            },
            "persisted_strict_training_examples": persisted_rows,
            "strict_eligible_training_rows": persisted_rows,
            "excluded_rows": excluded_rows,
            "missing_required_features": missing_features,
            "missing_source_evidence": missing_evidence,
            "stale_selected_snapshots": int(manifest.get("stale_selected_snapshots") or 0),
            "latest_successful_capture": latest_capture_at,
            "latest_successful_snapshot": latest_snapshot_at,
            "latest_successful_dataset_build": persisted["manifest_modified_at"],
            "dataset_artifact_sha256": persisted["dataset_sha256"],
            "artifact_integrity_status": (
                "verified" if persisted["valid"]
                else ("not_configured" if dataset_dir is None else "invalid")
            ),
            "exclusion_reasons": exclusions,
            "earliest_eligible_event_date": event_dates[0] if event_dates else None,
            "latest_eligible_event_date": event_dates[-1] if event_dates else None,
            "training_readiness": readiness,
            "readiness_basis": "persisted_strict_prospective_dataset",
            "minimum_training_examples": minimum_training_examples,
            "model_activation_performed": False,
        }
    return {
        "league": league,
        "season": season,
        "label_cutoff": now.isoformat(),
        "match_count": len(matches),
        "verified_final_result_observations": verified_final_observations,
        "snapshot_lifecycle": snapshot_lifecycle,
        "label_exclusion_reasons": dict(sorted(label_reasons.items())),
        "readiness_basis": "persisted_strict_prospective_dataset",
        "aggregate": {
            "total_fixtures_observed": len(matches),
            "upcoming_fixtures": len(upcoming_fixtures),
            "completed_fixtures": len(completed_fixtures),
            "cancelled_fixtures": len(cancelled_fixtures),
            "strict_snapshots": snapshot_lifecycle["counts"].get("strict_snapshot_count", 0),
            "valid_pre_match_snapshots": snapshot_lifecycle["counts"].get(
                "valid_pre_match_snapshot_count", 0
            ),
            "stale_snapshots": snapshot_lifecycle["counts"].get("stale_snapshot_count", 0),
            "fixtures_with_verified_final_results": len(aggregate_complete_stats),
            "paired_snapshot_result_fixtures": len(
                valid_snapshot_match_ids & aggregate_label_available
            ),
            "persisted_strict_training_rows": total_persisted_rows,
            "valid_market_datasets": valid_market_datasets,
            "total_exclusions": total_exclusions,
            "missing_required_features": total_missing_features,
            "missing_source_evidence": total_missing_evidence,
            "conflicting_final_results": len(aggregate_conflicts),
            "latest_successful_capture": latest_capture_at,
            "latest_successful_snapshot": latest_snapshot_at,
            "latest_successful_dataset_build": _iso_max(latest_dataset_builds),
        },
        "markets": market_reports,
    }


def build_report(
    session,
    *,
    league: str,
    season: str,
    minimum_training_examples: int,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    health = _capture_health(session, now=now)
    readiness = _evidence_readiness(
        session,
        league=league,
        season=season,
        now=now,
        minimum_training_examples=minimum_training_examples,
        dataset_dir=dataset_dir,
    )
    sources = health.get("registered_sources", [])
    readiness["aggregate"].update({
        "registered_source_count": len(sources),
        "sources_failed_last_attempt": sum(
            1 for source in sources if source.get("last_attempt_status") == "failed"
        ),
        "sources_overdue": sum(1 for source in sources if source.get("capture_overdue")),
        "sources_evidence_unverifiable": sum(
            1 for source in sources
            if not source.get("verified_snapshot_manifest")
            or not source.get("verified_snapshot_bytes")
        ),
    })
    return {"source_health": health, "evidence_readiness": readiness}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--league", default="premier-league")
    parser.add_argument("--season", required=True, help="Season such as 2026-27")
    parser.add_argument("--minimum-training-examples", type=int, default=100)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Directory containing persisted per-market prospective datasets and manifests",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the JSON health report",
    )
    parser.add_argument(
        "--history-dir",
        type=Path,
        help="Optional durable directory for timestamped health reports and growth comparison",
    )
    args = parser.parse_args()
    if args.minimum_training_examples < 1:
        parser.error("--minimum-training-examples must be positive")
    with session_scope(args.database_url) as session:
        report = build_report(
            session,
            league=args.league,
            season=args.season,
            minimum_training_examples=args.minimum_training_examples,
            dataset_dir=args.dataset_dir,
        )
        previous = _load_previous_health(args.history_dir) if args.history_dir else None
        report["growth"] = compare_prospective_reports(report, previous)
        payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
        if args.output is not None:
            _write_json_atomic(args.output, payload)
        if args.history_dir is not None:
            generated_at = _parse_iso(report.get("source_health", {}).get("generated_at"))
            timestamp = (generated_at or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S%fZ")
            _write_json_atomic(
                args.history_dir / f"prospective-health-{timestamp}.json",
                payload,
            )
            _write_json_atomic(args.history_dir / "latest.json", payload)
        print(payload)


if __name__ == "__main__":
    main()