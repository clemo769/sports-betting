"""Historical fixture snapshot producer for football-data.co.uk season CSVs.

This is the smallest working producer that connects fixture snapshot files to the
existing SourceRecord and schedule metadata architecture. It mirrors the
established ``scripts/parse_fdco_csv.py`` pattern and adds the one missing
capability: writing ``schedule_enrichment`` into source-row evidence at the
TOP LEVEL of the evidence dict, which is the only location the Request-1 parser
extension in ``src/db/match_metadata.py`` reads it from.

Design invariants (constraints honoured):

* Reuse only — ``build_source_row_evidence``, ``team_identity_evidence``,
  ``to_canonical``, ``resolve_local_event_time``, ``resolve_venue_timezone``,
  ``load_venue_metadata``, and ``persist_linked_records``. No parallel
  implementations, no schema changes, no training-data changes.

* Availability is UNKNOWN — the FDCO season CSVs carry no publication or
  availability timestamp in their content. File mtime, download date and the
  current time are ingestion metadata, never source evidence (requirement 8).
  ``availability_basis=None`` means STRICT_PRE_MATCH excludes these records via
  ``unknown_source_availability``; RETROSPECTIVE_RESEARCH may still select them
  but only with an explicit unknown-availability issue. Successful ingestion
  therefore does NOT make these records eligible for strict historical
  pre-match predictions — that distinction is deliberate and preserved.

* Unlinked state — rows are produced with ``match_status="unmatched"`` and no
  ``canonical_match_id``. ``persist_linked_records`` inserts a SourceRecord with
  ``match_id=None`` and creates no Match/ResultObservation. The existing linker
  (``src/linking/match_linker.py``) is the only thing that can establish
  canonical match identities across independent sources.

* One immutable source record per available fixture row, ``source_revision=1``.
  No schedule revisions are invented where historical snapshots do not exist:
  the FDCO files are single-snapshot (one revision per fixture), so the
  point-in-time revision selector has nothing to select among yet. The
  ``schedule_enrichment.values`` list carries exactly one revision.

* Each produced record is consumable by ``source_record_metadata`` and
  ``resolve_match_metadata``: top-level ``schedule_enrichment`` yields
  ``schedule_revision``, ``schedule_revision_status`` and ``scheduled_time``,
  while ``adapter_enrichment.team_identity.{side}`` yields canonical team names.
"""

import csv
import hashlib
import io
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.normalization.team_aliases import team_identity_evidence, to_canonical
from src.source_evidence import build_source_row_evidence, canonical_content_sha256
from src.temporal import (
    resolve_competition_timezone,
    resolve_local_event_time,
    resolve_venue_timezone,
)

# parser version for provenance
PARSER_VERSION = "fixture_producer_v1"

SOURCE = "football-data.co.uk"

# schedule_enrichment.availability_status must stay "unknown" until a verified
# availability instant is supplied by real source evidence; it never implies
# that a revision was observable at a specific historical moment.
SCHEDULE_AVAILABILITY_STATUS = "unknown"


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


def _extract_fdco_stats(row: pd.Series) -> dict[str, int | None]:
    """Extract all 8 FDCO statistics categories (16 columns: home/away for each)."""
    return {
        # Full-time goals (already handled separately but included for completeness)
        "fthg": _goal(row.get("FTHG")),
        "ftag": _goal(row.get("FTAG")),
        # Half-time goals
        "hthg": _goal(row.get("HTHG")),
        "htag": _goal(row.get("HTAG")),
        # Shots
        "hs": _goal(row.get("HS")),
        "as": _goal(row.get("AS")),
        # Shots on target
        "hst": _goal(row.get("HST")),
        "ast": _goal(row.get("AST")),
        # Corners
        "hc": _goal(row.get("HC")),
        "ac": _goal(row.get("AC")),
        # Fouls
        "hf": _goal(row.get("HF")),
        "af": _goal(row.get("AF")),
        # Yellow cards
        "hy": _goal(row.get("HY")),
        "ay": _goal(row.get("AY")),
        # Red cards
        "hr": _goal(row.get("HR")),
        "ar": _goal(row.get("AR")),
    }


def _local_event_time(raw_date: str | None, raw_time: str | None) -> datetime | None:
    if not raw_date or not raw_time:
        return None
    parsed = pd.to_datetime(f"{raw_date} {raw_time}", dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        return None
    local_time = parsed.to_pydatetime()
    if local_time.tzinfo is not None and local_time.utcoffset() is not None:
        return None
    return local_time


def _season_from_filename(filename: str) -> str:
    """Derive ``2526``-style season from ``premier-league_2223.csv``-style name.

    The FDCO filename convention is ``<league>_<YY><YY>.csv`` where the two
    YY pairs are the start and end year of the season (e.g. ``2223`` -> ``2223``).
    The rest of the pipeline stores season as the four-digit start-year pair.
    """
    stem = Path(filename).stem
    return stem.split("_")[-1]


def produce_fixture_records(
    csv_path: Path,
    *,
    content: bytes | None = None,
    league: str = "premier-league",
    venue_metadata: Mapping[str, Mapping[str, str]] | None = None,
    source_filename: str | None = None,
    season: str | None = None,
) -> list[dict[str, Any]]:
    """Build unlinked source-record row dicts for one FDCO season CSV.

    Returns the row-dict contract that ``persist_linked_records`` already
    consumes (minus the matched-group keys: ``match_status`` is ``"unmatched"``
    and no ``canonical_match_id``). Each fixture row produces exactly one
    immutable source record at ``source_revision=1`` with unknown availability.

    When ``content`` is supplied the exact immutable snapshot bytes are parsed
    without reading or rewriting the provider file. ``csv_path`` is then only a
    filename label; it need not exist.

    This function does not touch the database; the caller passes the rows to
    ``persist_linked_records(session, records, event_times)`` (or to the linker
    first, to establish canonical match identities).
    """
    csv_path = Path(csv_path)
    if content is None and not csv_path.exists():
        raise FileNotFoundError(f"fixture snapshot file not found: {csv_path}")
    raw_bytes = content if content is not None else csv_path.read_bytes()

    df = pd.read_csv(io.BytesIO(raw_bytes), dtype={"Date": "string", "Time": "string"})
    raw_csv_rows = list(csv.reader(io.StringIO(raw_bytes.decode("utf-8-sig"))))
    if not raw_csv_rows:
        raise ValueError("CSV source is empty")
    raw_columns = raw_csv_rows[0]
    raw_rows = [row for row in raw_csv_rows[1:] if row]
    if len(raw_rows) != len(df):
        raise ValueError("CSV raw-row evidence does not align with parsed source rows")

    # Normalize column names
    df.rename(columns={c: c.strip() for c in df.columns}, inplace=True)
    required = ["Date", "HomeTeam", "AwayTeam"]
    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    filename = source_filename or csv_path.name
    snapshot_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    source_snapshot_id = f"fdco:{filename}:sha256:{snapshot_sha256}"
    season = season or _season_from_filename(csv_path.name)
    ingest_ts = datetime.now(timezone.utc)

    records: list[dict[str, Any]] = []
    for row_index, (_, row) in enumerate(df.iterrows()):
        home_source_name = str(row.get("HomeTeam")).strip()
        away_source_name = str(row.get("AwayTeam")).strip()
        home_identity = team_identity_evidence(home_source_name)
        away_identity = team_identity_evidence(away_source_name)
        home = to_canonical(home_source_name)
        away = to_canonical(away_source_name)

        raw_date_value = row.get("Date")
        raw_time_value = row.get("Time") if "Time" in df.columns else None
        raw_date = None if pd.isna(raw_date_value) else str(raw_date_value)
        raw_time = None if raw_time_value is None or pd.isna(raw_time_value) else str(raw_time_value)

        source_id = f"{filename}:{row_index}"
        venue = dict((venue_metadata or {}).get(source_id, {}))
        venue_name = venue.get("venue_name") or _column_value(row, "venue", "ground", "stadium")
        venue_country = venue.get("venue_country") or _column_value(row, "venue_country", "country")
        venue_timezone = venue.get("venue_timezone") or _column_value(
            row, "venue_timezone", "venue time zone", "timezone"
        )
        timezone_name, timezone_basis = resolve_venue_timezone(
            league=league,
            venue_name=venue_name,
            venue_country=venue_country,
            venue_timezone=venue_timezone,
        )
        if timezone_name is None and timezone_basis in {"missing_venue", "missing_venue_timezone"}:
            timezone_name, timezone_basis = resolve_competition_timezone(
                league=league,
                venue_country=venue_country,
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

        home_goals = _goal(row.get("FTHG"))
        away_goals = _goal(row.get("FTAG"))
        fdco_stats = _extract_fdco_stats(row)

        # One revision per snapshot. The FDCO files are single-snapshot, so there
        # is no historical revision chain to select among; inventing revisions
        # where snapshots do not exist would fabricate evidence.
        revision = 1
        schedule_values: list[dict[str, Any]] = [
            {
                "revision": source_snapshot_id,
                # kickoff_utc is the fixture's scheduled kickoff as a resolved UTC
                # instant; it is a source-value, never a publication timestamp.
                "kickoff_utc": event_time.isoformat() if event_time is not None else None,
                "home_team": home_source_name,
                "away_team": away_source_name,
                # No actual_kickoff_utc: this is a fixture snapshot, not a result.
            }
        ]

        evidence = build_source_row_evidence(
            source=SOURCE,
            legacy_source_id=source_id,
            snapshot_id=source_snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository=None,
            source_file_path=None,
            filename=filename,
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
        )
        # CRITICAL: schedule_enrichment is set at the TOP LEVEL of the evidence
        # dict, NOT nested inside adapter_enrichment. match_metadata.source_record_metadata
        # reads evidence.get("schedule_enrichment") at line 191.
        evidence["schedule_enrichment"] = {
            "availability_status": SCHEDULE_AVAILABILITY_STATUS,
            "content_hash": canonical_content_sha256(schedule_values),
            "values": schedule_values,
        }

        raw_reference = json.dumps({
            "provider": SOURCE,
            "source_snapshot_id": source_snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "original_filename": filename,
            "row_index": row_index,
            "source_event_date_raw": raw_date,
            "source_event_time_raw": raw_time,
            "venue_name": venue_name,
            "venue_country": venue_country,
            "venue_timezone": timezone_name,
            "timezone_resolution_basis": timezone_basis if event_time is not None else None,
            "event_time_resolution_error": resolution_error,
            "source_row_evidence": evidence,
        }, sort_keys=True)

        records.append({
            # Unlinked state: match_status is "unmatched" and there is NO
            # canonical_match_id. persist_linked_records inserts a SourceRecord
            # with match_id=None; the existing linker establishes canonical
            # matches across independent sources.
            "match_status": "unmatched",
            "league": league,
            "season": season,
            "home_team": home,
            "away_team": away,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "fdco_stats": fdco_stats,
            "result_finality": {
                "status": "final" if home_goals is not None and away_goals is not None else "unknown",
                "evidence_basis": "fdco_full_time_goal_fields",
                "evidence_fields": ["FTHG", "FTAG"],
                "reason": None if home_goals is not None and away_goals is not None else "full_time_goals_missing",
            },
            "source": SOURCE,
            "source_id": source_id,
            "source_revision": revision,
            # Unknown availability by design: no publication/availability instant
            # exists in the file content, and ingestion metadata (mtime, download
            # date, now()) is never source evidence. STRICT_PRE_MATCH therefore
            # excludes these records via unknown_source_availability.
            "source_event_ts": event_time.isoformat() if event_time is not None else None,
            "source_published_ts": None,
            "source_available_ts": None,
            "first_observed_at": None,
            "snapshot_available_at": None,
            "availability_basis": None,
            "source_available_ref": None,
            "source_snapshot_id": source_snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "ingest_ts": ingest_ts.isoformat(),
            "original_filename": csv_path.name,
            "parser_version": PARSER_VERSION,
            "raw_reference": raw_reference,
        })

    return records
