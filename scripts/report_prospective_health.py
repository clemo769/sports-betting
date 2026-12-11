"""Report capture health and strict evidence readiness from persisted database records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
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
            "manifest": None,
        }
    verification = verify_market_dataset_manifest(
        dataset_dir / market_key / "manifest.json",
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
            "manifest": None,
        }
    manifest = verification["manifest"] or {}
    return {
        "status": manifest.get("status", "unknown"),
        "valid": True,
        "reason": None,
        "row_count": verification["row_count"],
        "dataset_sha256": verification["dataset_sha256"],
        "artifact_path": verification["artifact_path"],
        "manifest_path": verification["manifest_path"],
        "manifest": manifest,
    }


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

        persisted = _persisted_market_dataset(
            dataset_dir,
            market_key=market_key,
            league=league,
            season_code=season_code,
        )
        persisted_rows = int(persisted["row_count"]) if persisted["valid"] else 0
        manifest = persisted["manifest"] or {}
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
        market_reports[market_key] = {
            "market_identity_sha256": contract.identity_sha256,
            "canonical_matches_available": len(matches),
            "matches_with_complete_target_statistics": len(complete_stats),
            "matches_with_defensible_label_availability": len(label_available),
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
                )
            },
            "persisted_strict_training_examples": persisted_rows,
            "stale_selected_snapshots": int(manifest.get("stale_selected_snapshots") or 0),
            "exclusion_reasons": (
                manifest.get("exclusions")
                if isinstance(manifest.get("exclusions"), dict)
                else {}
            ),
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
        payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
        print(payload)


if __name__ == "__main__":
    main()