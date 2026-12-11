"""Link the latest persisted OpenFootball and FDCO snapshots to canonical fixtures."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from typing import Any
from uuid import UUID

import pandas as pd
from sqlalchemy import select

from scripts.fetch_openfootball import fdco_season
from src.db.ingestion import persist_linked_records
from src.db.models import CaptureRun, Match, SourceRecord
from src.db.session import session_scope
from src.linking.match_linker import canonical_team_name, link_matches
from src.normalization.team_aliases import to_canonical


SOURCE_KEYS = (
    "openfootball.premier-league",
    "football-data.co.uk.premier-league-current",
    "football-data.org.premier-league",
)


def _reference(record: SourceRecord) -> dict[str, Any]:
    if not record.raw_reference:
        return {}
    try:
        value = json.loads(record.raw_reference)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _raw_fields(reference: dict[str, Any]) -> dict[str, Any]:
    evidence = reference.get("source_row_evidence")
    row = evidence.get("row") if isinstance(evidence, dict) else None
    raw = row.get("raw_content") if isinstance(row, dict) else None
    if not isinstance(raw, dict):
        return {}
    columns, values = raw.get("columns"), raw.get("values")
    if isinstance(columns, list) and isinstance(values, list) and len(columns) == len(values):
        return {str(name).strip().casefold(): value for name, value in zip(columns, values)}
    return {str(key).strip().casefold(): value for key, value in raw.items()}


def _team_names(reference: dict[str, Any], raw: dict[str, Any]) -> tuple[str | None, str | None]:
    evidence = reference.get("source_row_evidence")
    adapter = evidence.get("adapter_enrichment") if isinstance(evidence, dict) else None
    identities = adapter.get("team_identity") if isinstance(adapter, dict) else None
    home_identity = identities.get("home") if isinstance(identities, dict) else None
    away_identity = identities.get("away") if isinstance(identities, dict) else None
    home = home_identity.get("resolved_name") if isinstance(home_identity, dict) else None
    away = away_identity.get("resolved_name") if isinstance(away_identity, dict) else None
    home = home or raw.get("hometeam") or raw.get("team1")
    away = away or raw.get("awayteam") or raw.get("team2")
    return to_canonical(str(home)) if home else None, to_canonical(str(away)) if away else None


def _number(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return int(parsed) if parsed >= 0 and parsed.is_integer() else None


def source_record_to_link_row(
    record: SourceRecord,
    *,
    league: str,
    season: str,
) -> dict[str, Any]:
    reference = _reference(record)
    raw = _raw_fields(reference)
    home, away = _team_names(reference, raw)
    row: dict[str, Any] = {
        "source": record.source,
        "source_id": record.source_id,
        "source_revision": record.source_revision,
        "source_snapshot_id": reference.get("source_snapshot_id"),
        "source_snapshot_sha256": reference.get("source_snapshot_sha256") or reference.get("snapshot_sha256"),
        "source_event_ts": record.source_event_ts,
        "source_available_ts": record.source_available_ts,
        "source_published_ts": record.source_published_ts,
        "first_observed_at": record.first_observed_at,
        "snapshot_available_at": record.snapshot_available_at,
        "availability_basis": record.availability_basis,
        "source_available_ref": record.source_available_ref,
        "ingest_ts": record.ingest_ts,
        "original_filename": record.original_filename,
        "parser_version": record.parser_version,
        "raw_reference": record.raw_reference,
        "league": league,
        "season": season,
        "home_team": home,
        "away_team": away,
        "match_date_utc": record.source_event_ts,
        "provider_fixture_status": reference.get("fixture_status") or reference.get("status"),
        "match_status": "unmatched",
        "canonical_match_id": None,
    }
    if record.source == "football-data.co.uk":
        row["home_goals"] = _number(raw.get("fthg"))
        row["away_goals"] = _number(raw.get("ftag"))
        row["fdco_stats"] = {
            key: _number(raw.get(key))
            for key in ("hthg", "htag", "hc", "ac", "hy", "ay", "hr", "ar")
        }
    elif record.source == "openfootball":
        score = raw.get("score")
        score = score if isinstance(score, dict) else {}
        full_time = score.get("ft")
        half_time = score.get("ht")
        if isinstance(full_time, list) and len(full_time) == 2:
            row["home_goals"], row["away_goals"] = map(_number, full_time)
        if isinstance(half_time, list) and len(half_time) == 2:
            row["fdco_stats"] = {"hthg": _number(half_time[0]), "htag": _number(half_time[1])}
    elif record.source == "football-data.org":
        score = reference.get("score")
        score = score if isinstance(score, dict) else {}
        full_time = score.get("fullTime")
        half_time = score.get("halfTime")
        if isinstance(full_time, dict):
            row["home_goals"] = _number(full_time.get("home"))
            row["away_goals"] = _number(full_time.get("away"))
        if isinstance(half_time, dict):
            row["fdco_stats"] = {
                "hthg": _number(half_time.get("home")),
                "htag": _number(half_time.get("away")),
            }
    return row


def _latest_capture(session, source_key: str, expected_season: str) -> CaptureRun | None:
    captures = session.scalars(
        select(CaptureRun)
        .where(
            CaptureRun.source_key == source_key,
            CaptureRun.status.in_(("succeeded", "duplicate")),
        )
        .order_by(CaptureRun.capture_observed_at.desc(), CaptureRun.capture_id.desc())
    )
    for capture in captures:
        metadata_season = capture.metadata_json.get("season") or capture.metadata_json.get("season_code")
        if metadata_season == expected_season:
            return capture
    return None


def _effective_record_ids(session, capture: CaptureRun) -> list[str]:
    current = capture
    visited: set[UUID] = set()
    while current.capture_id not in visited:
        visited.add(current.capture_id)
        if current.source_record_ids:
            return [str(value) for value in current.source_record_ids]
        if current.duplicate_of_capture_id is None:
            break
        previous = session.get(CaptureRun, current.duplicate_of_capture_id)
        if previous is None:
            break
        current = previous
    return []


def _fixture_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("league") or "").casefold(),
        str(row.get("season") or "").casefold(),
        (canonical_team_name(row.get("home_team")) or "").casefold(),
        (canonical_team_name(row.get("away_team")) or "").casefold(),
    )


def link_latest_captures(session, *, league: str, season: str) -> dict[str, Any]:
    """Link current source snapshots, reusing unique canonical IDs across schedule changes."""
    season_code = fdco_season(season)
    source_rows: list[dict[str, Any]] = []
    capture_details: dict[str, Any] = {}
    for source_key in SOURCE_KEYS:
        capture = _latest_capture(session, source_key, season)
        if capture is None:
            capture_details[source_key] = {"status": "no_successful_capture_for_season", "records": 0}
            continue
        records = [
            session.get(SourceRecord, UUID(record_id))
            for record_id in _effective_record_ids(session, capture)
        ]
        rows = [
            source_record_to_link_row(record, league=league, season=season_code)
            for record in records if record is not None
        ]
        source_rows.extend(rows)
        capture_details[source_key] = {
            "capture_id": str(capture.capture_id),
            "status": capture.status,
            "snapshot_sha256": capture.snapshot_sha256,
            "records": len(rows),
        }

    if not source_rows:
        return {"status": "no_source_records", "source_captures": capture_details, "linked": 0}

    linked = link_matches(pd.DataFrame(source_rows)).to_dict(orient="records")
    match_status_counts = Counter(str(row.get("match_status") or "unknown") for row in linked)
    matching_reason_counts = Counter(str(row.get("matching_reason") or "unknown") for row in linked)
    unmatched_examples = [
        {
            "source": row.get("source"),
            "league": row.get("league"),
            "season": row.get("season"),
            "home_team": row.get("home_team"),
            "away_team": row.get("away_team"),
            "match_date_utc": str(row.get("match_date_utc")),
            "reason": row.get("matching_reason"),
        }
        for row in linked if row.get("match_status") != "matched"
    ][:12]
    existing_matches = list(session.scalars(select(Match).where(
        Match.league == league,
        Match.season == season_code,
    )))
    existing_by_fixture: dict[tuple[str, str, str, str], list[Match]] = defaultdict(list)
    for match in existing_matches:
        existing_by_fixture[_fixture_key({
            "league": match.league,
            "season": match.season,
            "home_team": match.home_team,
            "away_team": match.away_team,
        })].append(match)
    existing_sources_by_match: dict[UUID, set[str]] = defaultdict(set)
    existing_match_ids = [match.match_id for match in existing_matches]
    if existing_match_ids:
        for record in session.scalars(select(SourceRecord).where(
            SourceRecord.match_id.in_(existing_match_ids)
        )):
            existing_sources_by_match[record.match_id].add(record.source)

    event_times: dict[str, datetime] = {}
    for row in linked:
        candidates = existing_by_fixture.get(_fixture_key(row), [])
        if row.get("match_status") != "matched":
            # A conflict may be linked only as a schedule revision for a source
            # that already contributed to the unique existing canonical fixture.
            # A conflicting source with no prior link must stay unmatched.
            if (
                len(candidates) == 1
                and str(row.get("source")) in existing_sources_by_match.get(candidates[0].match_id, set())
            ):
                existing = candidates[0]
                row["canonical_match_id"] = str(existing.match_id)
                row["match_status"] = "matched"
                event_times[str(existing.match_id)] = existing.event_time
            continue
        if len(candidates) == 1:
            existing = candidates[0]
            row["canonical_match_id"] = str(existing.match_id)
            row["match_status"] = "matched"
            event_times[str(existing.match_id)] = existing.event_time
        elif len(candidates) > 1:
            row["canonical_match_id"] = ""
            row["match_status"] = "ambiguous"
        else:
            canonical_id = str(row["canonical_match_id"])
            event_value = row.get("match_date_utc")
            if event_value is not None and not pd.isna(event_value):
                event_times[canonical_id] = pd.Timestamp(event_value).to_pydatetime()

    counts = persist_linked_records(session, linked, event_times)
    return {
        "status": "linked",
        "season": season_code,
        "source_captures": capture_details,
        "records_considered": len(linked),
        "linker_match_status_counts": dict(sorted(match_status_counts.items())),
        "linker_matching_reason_counts": dict(sorted(matching_reason_counts.items())),
        "unmatched_examples": unmatched_examples,
        "canonical_matches_available": len(existing_matches) + counts["matches_inserted"],
        **counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--league", default="premier-league")
    parser.add_argument("--season", required=True, help="Season such as 2026-27")
    args = parser.parse_args()
    if args.league != "premier-league":
        parser.error("only premier-league is currently supported")
    with session_scope(args.database_url) as session:
        report = link_latest_captures(session, league=args.league, season=args.season)
        print(json.dumps(report, sort_keys=True, indent=2, default=str))


if __name__ == "__main__":
    main()