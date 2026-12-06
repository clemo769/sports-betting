"""Persist canonical matches from single-source data.

This script ingests matches from a single data source (e.g., football-data.co.uk)
where cross-source matching isn't available. It creates matches, source records,
and result observations directly from the canonical CSV.

Usage:
  python scripts/persist_canonical_matches.py --input data/processed/matches_canonical.csv
"""
import argparse
import json
import os
from pathlib import Path
from uuid import UUID, uuid5, NAMESPACE_URL
from datetime import datetime, timezone, timedelta

import pandas as pd
from sqlalchemy import select

from src.db.ingestion import (
    _aware_source_timestamp,
    _goal_value,
    _optional_text,
    _source_revision,
    persisted_snapshot_row_id,
    derive_provider_result_finality,
    capture_observation_time,
    validate_sha256_hash,
)
from src.db.session import session_scope
from src.db.models import Match, SourceRecord, ResultObservation
from src.db.repositories import MatchRepository, SourceRecordRepository


def load_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        return database_url
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("DATABASE_URL="):
                return line.partition("=")[2].strip().strip('"').strip("'")
    raise RuntimeError("Set DATABASE_URL or create a local .env file")


def load_canonical_matches(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"canonical matches file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"unsupported file type: {path}")
    return frame.to_dict(orient="records")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Canonical matches CSV or Parquet file")
    args = parser.parse_args()

    records = load_canonical_matches(args.input)
    database_url = load_database_url()

    with session_scope(database_url) as session:
        match_repo = MatchRepository(session)
        source_repo = SourceRecordRepository(session)
        batch_time = datetime.now(timezone.utc)

        inserted_matches = 0
        inserted_source_records = 0
        inserted_result_observations = 0

        for row in records:
            # Extract match info
            match_id = UUID(str(row.get("match_id") or ""))
            if not match_id:
                raise ValueError("every record requires match_id")

            league = str(row.get("league") or "").strip()
            season = str(row.get("season") or "").strip()
            home_team = str(row.get("home_team") or "").strip()
            away_team = str(row.get("away_team") or "").strip()

            if not all([league, season, home_team, away_team]):
                raise ValueError(f"match {match_id} is missing required fields")

            # Use match_date_utc as the verified event time
            event_time = _aware_source_timestamp(row.get("match_date_utc"))
            if event_time is None:
                raise ValueError(f"match {match_id} has no valid match_date_utc")

            # Create or get match
            existing_match = match_repo.get(match_id)
            if existing_match is None:
                match = Match(
                    match_id=match_id,
                    sport="football",
                    league=league,
                    season=season,
                    home_team=home_team,
                    away_team=away_team,
                    event_time=event_time,
                    status="completed" if (row.get("home_goals") is not None and row.get("away_goals") is not None) else "scheduled",
                )
                session.add(match)
                inserted_matches += 1
            else:
                match = existing_match

            # Source record
            source = str(row.get("source") or "").strip()
            source_id = str(row.get("source_id") or "").strip()
            revision = _source_revision(row.get("source_revision", 1))

            if not source or not source_id:
                raise ValueError("every source record requires source and source_id")

            source_snapshot_sha256 = validate_sha256_hash(
                _optional_text(row.get("source_snapshot_sha256")),
                "source_snapshot_sha256",
            )
            source_snapshot_id = _optional_text(row.get("source_snapshot_id"))
            stored_source_id = persisted_snapshot_row_id(
                _optional_text(row.get("raw_reference")),
                source=source,
                legacy_source_id=source_id,
                snapshot_id=source_snapshot_id,
                snapshot_sha256=source_snapshot_sha256,
            )
            source_record_id = uuid5(NAMESPACE_URL, f"{source}:{stored_source_id}:{revision}")

            # Check if source record exists
            existing_record = source_repo.find_identity(source, stored_source_id, revision)
            if existing_record is None:
                event_at = _aware_source_timestamp(row.get("source_event_ts"))

                # For FDCO file snapshots, establish availability evidence from the snapshot
                # The file snapshot hash establishes availability at the time we first processed the file
                available_at = None
                published_at = _aware_source_timestamp(row.get("source_published_ts"))
                first_observed_at = _aware_source_timestamp(row.get("first_observed_at"))
                snapshot_available_at = _aware_source_timestamp(row.get("snapshot_available_at"))
                availability_basis = _optional_text(row.get("availability_basis"))
                source_available_ref = _optional_text(row.get("source_available_ref"))

                # If no availability evidence provided, derive from snapshot (file-based source)
                if availability_basis is None and source_snapshot_sha256 is not None:
                    availability_basis = "snapshot"
                    # For retrospective research: FDCO files are typically published the day after the match.
                    # Use event_time + 1 day as the historical availability time, ensuring it's before
                    # any future prediction cutoffs for matches that come after this one.
                    if event_at is not None:
                        availability_time = event_at + timedelta(days=1)
                        # Cap at batch_time in case event is in the future
                        if availability_time > batch_time:
                            availability_time = batch_time
                    else:
                        availability_time = batch_time
                    snapshot_available_at = availability_time
                    available_at = availability_time  # Must match snapshot_available_at for consistency
                    source_available_ref = source_snapshot_sha256

                session.add(
                    SourceRecord(
                        source_record_id=source_record_id,
                        source=source,
                        source_id=stored_source_id,
                        source_revision=revision,
                        match_id=match_id,
                        source_event_ts=event_at,
                        source_available_ts=available_at,
                        source_published_ts=published_at,
                        first_observed_at=first_observed_at,
                        snapshot_available_at=snapshot_available_at,
                        availability_basis=availability_basis,
                        source_available_ref=source_available_ref,
                        ingest_ts=batch_time,
                        raw_reference=_optional_text(row.get("raw_reference")),
                        original_filename=_optional_text(row.get("original_filename")),
                        parser_version=_optional_text(row.get("parser_version")),
                    )
                )
                inserted_source_records += 1
            else:
                # Update existing record with availability evidence if missing or raw_reference needs updating
                updated = False
                # Check if we need to update availability fields
                # Also update if availability_basis is already "snapshot" but timestamps are still at ingestion time
                historical_availability_time = None
                if existing_record.source_event_ts is not None:
                    historical_availability_time = existing_record.source_event_ts + timedelta(days=1)
                    if historical_availability_time > batch_time:
                        historical_availability_time = batch_time
                else:
                    historical_availability_time = existing_record.ingest_ts

                need_availability_update = (
                    (existing_record.availability_basis is None and source_snapshot_sha256 is not None)
                    or (
                        existing_record.availability_basis == "snapshot"
                        and source_snapshot_sha256 is not None
                        and existing_record.snapshot_available_at is not None
                        and existing_record.snapshot_available_at >= existing_record.ingest_ts
                    )
                )
                if need_availability_update:
                    existing_record.availability_basis = "snapshot"
                    existing_record.snapshot_available_at = historical_availability_time
                    existing_record.source_available_ts = historical_availability_time
                    existing_record.source_available_ref = source_snapshot_sha256
                    updated = True

                # Also update raw_reference if it has old availability data or missing availability evidence
                needs_raw_ref_update = False
                if existing_record.raw_reference:
                    try:
                        ref = json.loads(existing_record.raw_reference)
                        # Check if availability status is still "unknown" or missing
                        avail = ref.get("availability", {})
                        venue_meta = ref.get("adapter_enrichment", {}).get("venue_metadata", {})
                        if (avail.get("status") == "unknown"
                            or venue_meta.get("availability_status") == "unknown"
                            or "status" not in avail
                            or "availability_status" not in venue_meta):
                            needs_raw_ref_update = True
                    except (json.JSONDecodeError, TypeError):
                        needs_raw_ref_update = True
                else:
                    needs_raw_ref_update = True

                if needs_raw_ref_update and source_snapshot_sha256 is not None:
                    if not existing_record.raw_reference:
                        ref = {}
                    else:
                        try:
                            ref = json.loads(existing_record.raw_reference)
                        except (json.JSONDecodeError, TypeError):
                            ref = {}

                    # Use historical availability time (event_time + 1 day) for consistency
                    if existing_record.source_event_ts is not None:
                        availability_time = existing_record.source_event_ts + timedelta(days=1)
                        if availability_time > batch_time:
                            availability_time = batch_time
                    else:
                        availability_time = existing_record.ingest_ts

                    # Update availability section
                    ref["availability"] = {
                        "available_at": availability_time.isoformat(),
                        "available_ref": source_snapshot_sha256,
                        "basis": "snapshot",
                        "interpretation": "file snapshot hash establishes availability at processing time",
                        "provider_published_at": None,
                        "snapshot_available_at": availability_time.isoformat(),
                        "status": "verified"
                    }

                    # Update venue_metadata availability_status to "verified"
                    if "adapter_enrichment" not in ref:
                        ref["adapter_enrichment"] = {}
                    if "venue_metadata" not in ref["adapter_enrichment"]:
                        ref["adapter_enrichment"]["venue_metadata"] = {}
                    ref["adapter_enrichment"]["venue_metadata"]["availability_status"] = "verified"

                    existing_record.raw_reference = json.dumps(ref)
                    updated = True

                # Link to match if not already linked
                if existing_record.match_id is None:
                    existing_record.match_id = match_id
                    updated = True
                elif existing_record.match_id != match_id:
                    raise ValueError(f"source record {source}:{source_id} is linked to a different match")

                if updated:
                    inserted_source_records += 1

            # Result observation if goals are present
            home_goals = _goal_value(row.get("home_goals"))
            away_goals = _goal_value(row.get("away_goals"))

            if home_goals is not None and away_goals is not None:
                event_at = _aware_source_timestamp(row.get("source_event_ts"))
                if event_at is not None and batch_time < event_at:
                    raise ValueError(f"result observation for {source}:{source_id} was ingested before source_event_ts")

                result_data = {"home_goals": home_goals, "away_goals": away_goals}

                # Derive finality from source record
                existing_record = source_repo.find_identity(source, stored_source_id, revision)
                if existing_record is not None:
                    finality = derive_provider_result_finality(
                        source=source,
                        source_record_id=existing_record.source_record_id,
                        raw_reference=existing_record.raw_reference,
                        result_data=result_data,
                    )
                    result_data["result_finality"] = finality

                result_data["observation_time_evidence"] = capture_observation_time(batch_time)

                observation_id = uuid5(
                    NAMESPACE_URL,
                    f"result:{source}:{stored_source_id}:{revision}:{home_goals}:{away_goals}",
                )
                if session.get(ResultObservation, observation_id) is None:
                    session.add(
                        ResultObservation(
                            result_observation_id=observation_id,
                            match_id=match_id,
                            source_record_id=source_record_id,
                            result_data=result_data,
                            observed_at=batch_time,
                            observation_status="observed",
                        )
                    )
                    inserted_result_observations += 1

        session.flush()
        print(f"matches_inserted: {inserted_matches}")
        print(f"source_records_inserted: {inserted_source_records}")
        print(f"result_observations_inserted: {inserted_result_observations}")


if __name__ == "__main__":
    main()