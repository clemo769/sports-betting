#!/usr/bin/env python
"""Parse all FDCO CSV files and combine into single canonical matches and labels."""
import pandas as pd
from pathlib import Path
import argparse
import sys
from typing import Any

# Import the parse function from the original script
sys.path.insert(0, str(Path(__file__).parent))
from parse_fdco_csv import parse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw/football-data-co-uk", type=Path)
    parser.add_argument("--venue-metadata", default="data/venue_metadata.csv", type=Path)
    parser.add_argument("--outdir", default="data/processed", type=Path)
    parser.add_argument("--league", default="premier-league")
    args = parser.parse_args()

    raw_dir = args.raw_dir
    venue_metadata_path = args.venue_metadata
    outdir = args.outdir

    # Find all premier league CSV files
    csv_files = sorted(raw_dir.glob("premier-league_*.csv"))
    if not csv_files:
        print(f"No premier league CSV files found in {raw_dir}")
        return 1

    all_matches: list[dict[str, Any]] = []
    all_labels: list[dict[str, Any]] = []
    all_unresolved: list[dict[str, Any]] = []

    for csv_file in csv_files:
        print(f"Parsing {csv_file.name}...")
        from src.temporal import load_venue_metadata
        metadata = load_venue_metadata(venue_metadata_path) if venue_metadata_path else None

        # Call the parse function and capture outputs
        df = pd.read_csv(csv_file, dtype={"Date": "string", "Time": "string"})
        with csv_file.open("r", encoding="utf-8-sig", newline="") as source_file:
            import csv as csv_module
            raw_csv_rows = list(csv_module.reader(source_file))
        raw_columns = raw_csv_rows[0]
        raw_rows = [row for row in raw_csv_rows[1:] if row]

        from src.normalization.team_aliases import team_identity_evidence, to_canonical
        from src.source_evidence import build_source_row_evidence
        from src.temporal import resolve_local_event_time, resolve_venue_timezone
        import hashlib
        import json
        import uuid
        from datetime import datetime, timezone

        PARSER_VERSION = "parse_fdco_csv_v2"
        snapshot_sha256 = hashlib.sha256(csv_file.read_bytes()).hexdigest()
        source_snapshot_id = f"fdco:{csv_file.name}:sha256:{snapshot_sha256}"
        ingest_ts = datetime.now(timezone.utc).isoformat()

        out_matches: list[dict[str, Any]] = []
        out_labels: list[dict[str, Any]] = []
        unresolved_event_times: list[dict[str, Any]] = []

        for row_index, (_, row) in enumerate(df.iterrows()):
            match_id = str(uuid.uuid4())
            home_source_name = row.get("HomeTeam")
            away_source_name = row.get("AwayTeam")
            home_identity = team_identity_evidence(home_source_name)
            away_identity = team_identity_evidence(away_source_name)
            home = to_canonical(home_source_name)
            away = to_canonical(away_source_name)
            raw_date_value = row.get("Date")
            raw_time_value = row.get("Time") if "Time" in df.columns else None
            raw_date = None if pd.isna(raw_date_value) else str(raw_date_value)
            raw_time = None if raw_time_value is None or pd.isna(raw_time_value) else str(raw_time_value)
            source = "football-data.co.uk"
            source_id = f"{csv_file.name}:{row_index}"
            venue = dict((metadata or {}).get(source_id, {}))
            venue_name = venue.get("venue_name") or _column_value(row, "venue", "ground", "stadium")
            venue_country = venue.get("venue_country") or _column_value(row, "venue_country", "country")
            venue_timezone = venue.get("venue_timezone") or _column_value(
                row, "venue_timezone", "venue time zone", "timezone"
            )
            timezone_name, timezone_basis = resolve_venue_timezone(
                league=args.league,
                venue_name=venue_name,
                venue_country=venue_country,
                venue_timezone=venue_timezone,
            )
            local_event_time = _local_event_time(raw_date, raw_time)
            resolution_error = None
            event_time = None
            if local_event_time is None:
                resolution_error = "missing_or_invalid_date_time"
            elif timezone_name is None:
                resolution_error = timezone_basis
            else:
                try:
                    event_time = resolve_local_event_time(local_event_time, timezone_name)
                except ValueError as error:
                    resolution_error = str(error)

            if event_time is None:
                unresolved_event_times.append({
                    "source_id": source_id,
                    "original_filename": csv_file.name,
                    "source_event_date_raw": raw_date,
                    "source_event_time_raw": raw_time,
                    "venue_name": venue_name,
                    "venue_country": venue_country,
                    "venue_timezone": timezone_name,
                    "resolution_error": resolution_error,
                })

            home_goals = _goal(row.get("FTHG"))
            away_goals = _goal(row.get("FTAG"))

            raw_reference = json.dumps({
                "provider": source,
                "source_snapshot_id": source_snapshot_id,
                "source_snapshot_sha256": snapshot_sha256,
                "original_filename": csv_file.name,
                "row_index": row_index,
                "source_event_date_raw": raw_date,
                "source_event_time_raw": raw_time,
                "venue_name": venue_name,
                "venue_country": venue_country,
                "venue_timezone": timezone_name,
                "timezone_resolution_basis": timezone_basis if event_time is not None else None,
                "event_time_resolution_error": resolution_error,
                "source_row_evidence": build_source_row_evidence(
                    source=source,
                    legacy_source_id=source_id,
                    snapshot_id=source_snapshot_id,
                    snapshot_sha256=snapshot_sha256,
                    source_repository=None,
                    source_file_path=None,
                    filename=csv_file.name,
                    row_locator={"type": "csv_data_record_index", "value": row_index},
                    raw_row_content={"columns": raw_columns, "values": raw_rows[row_index]},
                    availability={
                        "status": "unknown",
                        "basis": None,
                        "available_at": None,
                        "snapshot_available_at": None,
                        "provider_published_at": None,
                        "available_ref": None,
                        "interpretation": "file snapshot hash does not establish availability time",
                    },
                    logical_identity_unavailable_reason=(
                        "FDCO rows do not provide a stable provider-issued match identifier"
                    ),
                    adapter_enrichment={
                        "venue_metadata": {
                            "values": venue or None,
                            "availability_status": "unknown" if venue else "not_supplied",
                            "content_hash": None,
                        },
                        "team_identity": {
                            "home": home_identity,
                            "away": away_identity,
                        },
                    },
                ),
            }, sort_keys=True)
            event_time_text = event_time.isoformat() if event_time is not None else None

            out_matches.append({
                "match_id": match_id,
                "league": args.league,
                "season": csv_file.stem.split("_")[-1],
                "match_date_utc": event_time_text,
                "source_event_date_raw": raw_date,
                "source_event_time_raw": raw_time,
                "venue_name": venue_name,
                "venue_country": venue_country,
                "venue_timezone": timezone_name,
                "timezone_resolution_basis": timezone_basis if event_time is not None else None,
                "event_time_resolution_error": resolution_error,
                "home_team": home,
                "away_team": away,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "result_finality": {
                    "status": "final" if home_goals is not None and away_goals is not None else "unknown",
                    "evidence_basis": "fdco_full_time_goal_fields",
                    "evidence_fields": ["FTHG", "FTAG"],
                    "reason": None if home_goals is not None and away_goals is not None else "full_time_goals_missing",
                },
                "source": source,
                "source_id": source_id,
                "source_event_ts": event_time_text,
                "source_published_ts": None,
                "source_available_ts": None,
                "first_observed_at": None,
                "snapshot_available_at": None,
                "availability_basis": None,
                "source_available_ref": None,
                "source_snapshot_id": source_snapshot_id,
                "source_snapshot_sha256": snapshot_sha256,
                "snapshot_row_identity": json.loads(raw_reference)["source_row_evidence"]["identity"]["snapshot_scoped_row_id"],
                "ingest_ts": ingest_ts,
                "original_filename": csv_file.name,
                "parser_version": PARSER_VERSION,
                "raw_reference": raw_reference,
            })

            if home_goals is not None and away_goals is not None:
                total = home_goals + away_goals
                labels = {
                    "O/U_2.5": 1 if total > 2.5 else 0,
                    "BTTS": 1 if (home_goals > 0 and away_goals > 0) else 0,
                }
                for market, val in labels.items():
                    out_labels.append({
                        "match_id": match_id,
                        "market": market,
                        "label_value": val,
                        "source": source,
                        "source_id": source_id,
                        "ingest_ts": ingest_ts,
                    })

        all_matches.extend(out_matches)
        all_labels.extend(out_labels)
        all_unresolved.extend(unresolved_event_times)
        print(f"  Resolved {len(out_matches) - len(unresolved_event_times)} of {len(out_matches)} event times")

    # Write combined outputs
    outdir.mkdir(parents=True, exist_ok=True)
    matches_df = pd.DataFrame(all_matches)
    labels_df = pd.DataFrame(all_labels)
    matches_path = outdir / "matches_canonical.csv"
    labels_path = outdir / "labels.csv"
    matches_df.to_csv(matches_path, index=False)
    labels_df.to_csv(labels_path, index=False)
    unresolved_path = outdir / "unresolved_event_times.csv"
    pd.DataFrame(
        all_unresolved,
        columns=[
            "source_id",
            "original_filename",
            "source_event_date_raw",
            "source_event_time_raw",
            "venue_name",
            "venue_country",
            "venue_timezone",
            "resolution_error",
        ],
    ).to_csv(unresolved_path, index=False)

    print(f"\nCombined: {len(all_matches)} matches, {len(all_labels)} labels")
    print(f"Written to {matches_path} and {labels_path}")

def _column_value(row: pd.Series, *names: str) -> str | None:
    columns = {str(column).strip().casefold(): column for column in row.index}
    for name in names:
        column = columns.get(name.casefold())
        if column is not None:
            value = row.get(column)
            if value is not None and not pd.isna(value) and str(value).strip():
                return str(value).strip()
    return None

def _goal(value: Any) -> int | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not parsed.is_integer() or parsed < 0:
        return None
    return int(parsed)

def _local_event_time(raw_date: str | None, raw_time: str | None):
    if not raw_date or not raw_time:
        return None
    parsed = pd.to_datetime(f"{raw_date} {raw_time}", dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        return None
    local_time = parsed.to_pydatetime()
    if local_time.tzinfo is not None and local_time.utcoffset() is not None:
        return None
    return local_time

if __name__ == "__main__":
    main()