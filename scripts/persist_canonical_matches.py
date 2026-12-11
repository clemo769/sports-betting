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
from datetime import datetime, timezone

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


FDCO_STAT_KEYS = ("hthg", "htag", "hc", "ac", "hy", "ay", "hr", "ar")


def _json_object(value: object) -> dict:
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _stat_number(value: object) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return int(number) if number >= 0 and number.is_integer() else None


def _raw_content_values(raw_reference: object) -> dict[str, object]:
    reference = _json_object(raw_reference)
    evidence = reference.get("source_row_evidence")
    row = evidence.get("row") if isinstance(evidence, dict) else None
    raw = row.get("raw_content") if isinstance(row, dict) else None
    if not isinstance(raw, dict):
        return {}
    columns = raw.get("columns")
    values = raw.get("values")
    if isinstance(columns, list) and isinstance(values, list) and len(columns) == len(values):
        return {str(name).strip().casefold(): value for name, value in zip(columns, values)}
    return {str(key).strip().casefold(): value for key, value in raw.items()}


def extract_fdco_stats(row: dict) -> dict[str, int | None] | None:
    """Return FDCO match statistics from the row or its persisted raw evidence."""
    explicit = _json_object(row.get("fdco_stats"))
    if explicit:
        stats = {key: _stat_number(explicit.get(key)) for key in FDCO_STAT_KEYS}
    else:
        raw = _raw_content_values(row.get("raw_reference"))
        stats = {key: _stat_number(raw.get(key)) for key in FDCO_STAT_KEYS}
    if all(value is None for value in stats.values()):
        return None
    return stats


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
        linked_source_records = 0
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

            event_at = _aware_source_timestamp(row.get("source_event_ts"))
            available_at = _aware_source_timestamp(row.get("source_available_ts"))
            published_at = _aware_source_timestamp(row.get("source_published_ts"))
            first_observed_at = _aware_source_timestamp(row.get("first_observed_at"))
            snapshot_available_at = _aware_source_timestamp(row.get("snapshot_available_at"))
            availability_basis = _optional_text(row.get("availability_basis"))
            source_fields = {
                "source_event_ts": event_at,
                "source_available_ts": available_at,
                "source_published_ts": published_at,
                "first_observed_at": first_observed_at,
                "snapshot_available_at": snapshot_available_at,
                "availability_basis": availability_basis,
                "source_available_ref": _optional_text(row.get("source_available_ref")),
                "raw_reference": _optional_text(row.get("raw_reference")),
                "original_filename": _optional_text(row.get("original_filename")),
                "parser_version": _optional_text(row.get("parser_version")),
            }

            existing_record = source_repo.find_identity(source, stored_source_id, revision)
            if existing_record is not None:
                for field_name, expected_value in source_fields.items():
                    if getattr(existing_record, field_name) != expected_value:
                        raise ValueError(
                            f"source record {source}:{source_id} revision {revision} is immutable; "
                            "provider updates require a new source_revision"
                        )
                if existing_record.match_id is None:
                    existing_record.match_id = match_id
                    linked_source_records += 1
                elif existing_record.match_id != match_id:
                    raise ValueError(f"source record {source}:{source_id} is linked to a different match")
                source_record_id = existing_record.source_record_id
            else:
                session.add(
                    SourceRecord(
                        source_record_id=source_record_id,
                        source=source,
                        source_id=stored_source_id,
                        source_revision=revision,
                        match_id=match_id,
                        ingest_ts=batch_time,
                        **source_fields,
                    )
                )
                inserted_source_records += 1

            # Result observation if goals are present
            home_goals = _goal_value(row.get("home_goals"))
            away_goals = _goal_value(row.get("away_goals"))

            if home_goals is not None and away_goals is not None:
                event_at = _aware_source_timestamp(row.get("source_event_ts"))
                if event_at is not None and batch_time < event_at:
                    raise ValueError(f"result observation for {source}:{source_id} was ingested before source_event_ts")

                result_data = {"home_goals": home_goals, "away_goals": away_goals}
                if source == "football-data.co.uk":
                    fdco_stats = extract_fdco_stats(row)
                    if fdco_stats is not None:
                        result_data["fdco_stats"] = fdco_stats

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
        print(f"source_records_linked: {linked_source_records}")
        print(f"result_observations_inserted: {inserted_result_observations}")


if __name__ == "__main__":
    main()