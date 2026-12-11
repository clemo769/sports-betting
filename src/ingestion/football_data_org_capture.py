"""football-data.org v4 capture adapter for Premier League fixtures.

This adapter captures the public football-data.org v4 competition matches feed as
exact immutable response bytes and converts each match row into the existing
source-record contract. It is intentionally read-only with respect to history:
changed provider data requires a new source_revision and is never merged into an
existing persisted row.

Authentication
--------------
The free football-data.org tier requires an ``X-Auth-Token`` header. The token
is read from ``FOOTBALL_DATA_ORG_TOKEN`` and is never logged or persisted.
Without the token the adapter raises before any network request.

Provider fields preserved
-------------------------
* ``id`` is the provider-issued match identifier and is recorded as a verified
  provider logical identity.
* ``utcDate`` is recorded as the source event time (already UTC).
* ``lastUpdated`` is used for the schedule revision value when present.
* The complete provider match object is retained under ``provider_payload`` in
  ``raw_reference``; top-level result-finality contract fields reference the
  exact provider paths ``status`` and ``score.fullTime.*``.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from scripts.fetch_openfootball import _request_with_retry, fdco_season
from src.ingestion.registered_adapters import source_record_id
from src.ingestion.source_registry import CaptureArtifact
from src.normalization.team_aliases import team_identity_evidence, to_canonical
from src.source_evidence import build_source_row_evidence, canonical_content_sha256

SOURCE = "football-data.org"
PARSER_VERSION = "football_data_org_capture_v1"
BASE_URL = "https://api.football-data.org/v4/competitions/PL/matches"


def _season_year(season: str) -> str:
    start_year = str(season).split("-", 1)[0]
    if not start_year.isdigit() or len(start_year) != 4:
        raise ValueError(f"football-data.org requires a YYYY-YYYY season, got {season!r}")
    return start_year


def _parse_utc_instant(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return text if text.endswith("Z") else parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


def _parse_epoch_seconds(value: Any) -> int | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return int(parsed.timestamp())


def _goal_scores(score: Any) -> tuple[int | None, int | None]:
    full_time = score.get("fullTime") if isinstance(score, dict) else None
    if not isinstance(full_time, dict):
        return None, None
    return _optional_int(full_time.get("home")), _optional_int(full_time.get("away"))


_FIXTURE_STATUS_MAP = {
    "SCHEDULED": "scheduled",
    "TIMED": "scheduled",
    "IN_PLAY": "in_play",
    "PAUSED": "in_play",
    "FINISHED": "completed",
    "POSTPONED": "postponed",
    "SUSPENDED": "postponed",
    "CANCELLED": "cancelled",
    "CANCELED": "cancelled",
    "AWARDED": "cancelled",
}


def _normalize_fixture_status(status: str) -> str:
    return _FIXTURE_STATUS_MAP.get(status.upper(), status.casefold() or "unknown")


def _is_upcoming(event_text: str | None, now: datetime) -> bool:
    if not event_text:
        return False
    parsed = datetime.fromisoformat(event_text.replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc) >= now


def _parse_football_data_org_content(
    *,
    content: bytes,
    season: str,
    league: str,
    captured_at: datetime,
    http_status: int | None,
    http_etag: str | None,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Parse verified response bytes into metadata and deterministic source rows."""
    if captured_at.tzinfo is None or captured_at.utcoffset() is None:
        raise ValueError("captured_at must be timezone-aware")
    season_year = _season_year(season)
    season_code = fdco_season(season)
    if not content.strip():
        raise ValueError("football-data.org returned an empty season feed")

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError("football-data.org response is not valid JSON") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("matches"), list):
        raise ValueError("football-data.org response does not contain a matches list")

    snapshot_sha256 = hashlib.sha256(content).hexdigest()
    source_snapshot_id = f"football-data.org:{league}:{season}:sha256:{snapshot_sha256}"
    matches: list[dict[str, Any]] = payload["matches"]

    now = captured_at.astimezone(timezone.utc)
    last_updated_values: list[int] = []

    records: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        if not isinstance(match, dict):
            continue
        match_id = match.get("id")
        if not isinstance(match_id, (int, str)) or str(match_id).strip() == "":
            continue
        match_id_str = str(match_id)
        source_id = f"{SOURCE}:{match_id_str}"

        home_team_obj = match.get("homeTeam") or {}
        away_team_obj = match.get("awayTeam") or {}
        home_source_name = str(home_team_obj.get("name") or "").strip()
        away_source_name = str(away_team_obj.get("name") or "").strip()
        if not home_source_name or not away_source_name:
            continue
        home_team_id = home_team_obj.get("id")
        away_team_id = away_team_obj.get("id")
        home_team_id_text = str(home_team_id) if home_team_id is not None else None
        away_team_id_text = str(away_team_id) if away_team_id is not None else None

        event_time_text = _parse_utc_instant(match.get("utcDate"))
        status = str(match.get("status") or "").strip()
        fixture_status = _normalize_fixture_status(status)
        score = match.get("score") or {}
        home_goals, away_goals = _goal_scores(score)
        last_updated = match.get("lastUpdated")
        revision = _parse_epoch_seconds(last_updated) or 1
        if last_updated and isinstance(last_updated, str):
            parsed = _parse_epoch_seconds(last_updated)
            if parsed is not None:
                last_updated_values.append(parsed)

        timezone_name = "UTC"
        timezone_basis = "provider_utc_date_utc"
        resolution_error = None

        home_identity = team_identity_evidence(
            home_source_name,
            strip_fc_suffix=True,
            provider=SOURCE,
            competition=league,
            provider_team_id=home_team_id_text,
        )
        away_identity = team_identity_evidence(
            away_source_name,
            strip_fc_suffix=True,
            provider=SOURCE,
            competition=league,
            provider_team_id=away_team_id_text,
        )

        schedule_values: list[dict[str, Any]] = [
            {
                "revision": source_snapshot_id,
                "kickoff_utc": event_time_text,
                "home_team": home_source_name,
                "away_team": away_source_name,
                "provider_match_id": match_id_str,
                "lastUpdated": last_updated,
                "status": status,
                "matchday": match.get("matchday"),
                "stage": match.get("stage"),
                "score": score,
            }
        ]

        availability: dict[str, Any] = {
            "status": "unknown",
            "basis": None,
            "available_at": None,
            "snapshot_available_at": None,
            "provider_published_at": None,
            "available_ref": match_id_str,
            "interpretation": (
                "football-data.org response bytes are captured at application time; "
                "match.lastUpdated is a data change bound, not provider publication evidence."
            ),
        }

        evidence = build_source_row_evidence(
            source=SOURCE,
            legacy_source_id=source_id,
            snapshot_id=source_snapshot_id,
            snapshot_sha256=snapshot_sha256,
            source_repository="https://www.football-data.org/",
            source_file_path=f"/v4/competitions/PL/matches?season={season_year}",
            filename=f"PL_{season_year}.json",
            row_locator={"type": "matches_array_index", "value": index},
            raw_row_content=match,
            availability=availability,
            logical_identity_unavailable_reason=(
                "football-data.org provider-issued match id"
            ),
            adapter_enrichment={
                "venue_metadata": {
                    "values": None,
                    "availability_status": "not_supplied",
                    "content_hash": None,
                },
                "team_identity": {
                    "home": home_identity,
                    "away": away_identity,
                },
                "result_finality_contract": {
                    "schema_version": "source-result-finality-contract-v1",
                    "status_field": "status",
                    "final_value": "FINISHED",
                    "home_score_field": "score.fullTime.home",
                    "away_score_field": "score.fullTime.away",
                    "evidence_basis": "football-data.org score.fullTime",
                },
            },
        )
        evidence["identity"] = {
            "snapshot_scoped_row_id": evidence["identity"]["snapshot_scoped_row_id"],
            "provider_logical_record_id": match_id_str,
            "provider_logical_record_status": "verified",
            "provider_logical_record_evidence": {
                "basis": "football-data.org provider-issued match id",
                "reference": f"https://www.football-data.org/client/matches/{match_id_str}",
            },
        }
        revision_ordering_status = "verified" if last_updated else "unavailable"
        evidence["revision"] = {
            "value": revision,
            "evidence_basis": "football-data.org match.lastUpdated" if last_updated else "not_supplied_by_adapter",
            "ordering_status": revision_ordering_status,
            "ordering_evidence_ref": last_updated if last_updated else None,
            "supersedes_snapshot_row_identity": None,
            "update_contract": "complete_replacement" if last_updated else None,
        }
        evidence["schedule_enrichment"] = {
            "availability_status": "unknown",
            "content_hash": canonical_content_sha256(schedule_values),
            "values": schedule_values,
        }

        raw_reference = json.dumps({
            "provider": SOURCE,
            "source_snapshot_id": source_snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "season": season,
            "season_code": season_code,
            "match_id": match_id_str,
            "home_provider_team_id": home_team_id_text,
            "away_provider_team_id": away_team_id_text,
            "source_event_date_raw": event_time_text[:10] if event_time_text else None,
            "source_event_time_raw": event_time_text[11:16] if event_time_text else None,
            "venue_name": None,
            "venue_country": None,
            "venue_timezone": timezone_name,
            "timezone_resolution_basis": timezone_basis,
            "event_time_resolution_error": resolution_error,
            "status": status,
            "fixture_status": fixture_status,
            "lastUpdated": last_updated,
            "score": score,
            "provider_payload": match,
            "source_row_evidence": evidence,
        }, sort_keys=True)

        result_finality_status = "final" if home_goals is not None and away_goals is not None else "unknown"
        records.append({
            "match_status": "unmatched",
            "canonical_match_id": None,
            "league": league,
            "season": season_code,
            "home_team": to_canonical(home_source_name, provider=SOURCE, competition=league),
            "away_team": to_canonical(away_source_name, provider=SOURCE, competition=league),
            "home_provider_team_id": home_team_id_text,
            "away_provider_team_id": away_team_id_text,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "result_finality": {
                "status": result_finality_status,
                "evidence_basis": "football-data.org score.fullTime",
                "evidence_fields": ["status", "score.fullTime.home", "score.fullTime.away"],
                "reason": (
                    None
                    if home_goals is not None and away_goals is not None
                    else "source_result_status_not_final"
                ),
            },
            "source": SOURCE,
            "source_id": source_id,
            "source_revision": revision,
            "source_event_ts": event_time_text,
            "source_published_ts": None,
            "source_available_ts": None,
            "first_observed_at": None,
            "snapshot_available_at": None,
            "availability_basis": None,
            "source_available_ref": None,
            "source_snapshot_id": source_snapshot_id,
            "source_snapshot_sha256": snapshot_sha256,
            "ingest_ts": now.isoformat(),
            "original_filename": f"PL_{season_year}.json",
            "parser_version": PARSER_VERSION,
            "raw_reference": raw_reference,
            "match_id": match_id_str,
            "matchday": match.get("matchday"),
            "stage": match.get("stage"),
            "provider_status": status,
            "fixture_status": fixture_status,
            "provider_payload": match,
        })

    if not records:
        raise ValueError("football-data.org season feed produced no match records")

    publication_ts = None
    if last_updated_values:
        publication_ts = datetime.fromtimestamp(max(last_updated_values), tz=timezone.utc).isoformat()

    metadata = {
        "league": league,
        "season": season,
        "season_code": season_code,
        "provider": SOURCE,
        "source_url": f"{BASE_URL}?season={season_year}",
        "provider_filename": f"PL_{season_year}.json",
        "provider_snapshot_id": source_snapshot_id,
        "provider_snapshot_sha256": snapshot_sha256,
        "provider_publication_timestamp": None,
        "provider_data_last_updated": publication_ts,
        "http_status": http_status,
        "http_etag_claim": http_etag,
        "http_header_timestamp_status": "unverified_metadata_only",
        "availability_status": "unknown_until_first_observed_capture",
        "provider_match_count": len(matches),
        "parsed_match_count": len(records),
        "upcoming_match_count": sum(1 for record in records if _is_upcoming(record["source_event_ts"], now)),
        "snapshot_parse_count": len(records),
    }
    return metadata, tuple(records)


def _capture_football_data_org(
    *,
    season: str,
    capture_root: Path,
    league: str = "premier-league",
    venue_metadata_path: Path | None = None,
):
    """Return an adapter that captures the football-data.org PL season feed."""
    token = os.environ.get("FOOTBALL_DATA_ORG_TOKEN")
    if not token or not token.strip():
        raise ValueError("FOOTBALL_DATA_ORG_TOKEN is required for football-data.org captures")

    season_year = _season_year(season)
    url = f"{BASE_URL}?season={season_year}"
    headers = {
        "X-Auth-Token": token.strip(),
        "User-Agent": "sports-predictions/0.1 (research capture)",
        "Accept": "application/json",
    }

    response = _request_with_retry(url, headers=headers, timeout=45)
    response.raise_for_status()
    content = response.content

    metadata, records = _parse_football_data_org_content(
        content=content,
        season=season,
        league=league,
        captured_at=datetime.now(timezone.utc),
        http_status=response.status_code,
        http_etag=response.headers.get("ETag"),
    )
    source_record_ids = tuple(source_record_id(dict(record)) for record in records)
    return CaptureArtifact(
        content=content,
        metadata=metadata,
        records=records,
        lineage={
            "source_record_ids": source_record_ids,
            "canonical_match_ids": (),
            "feature_set_ids": (),
        },
    )


def football_data_org_records_from_snapshot(
    *,
    content: bytes,
    season: str,
    league: str = "premier-league",
    captured_at: datetime | None = None,
    http_status: int | None = None,
    http_etag: str | None = None,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Parse verified snapshot bytes without any network access."""
    return _parse_football_data_org_content(
        content=content,
        season=season,
        league=league,
        captured_at=captured_at or datetime.now(timezone.utc),
        http_status=http_status,
        http_etag=http_etag,
    )



def football_data_org_adapter(
    *,
    season: str,
    capture_root: Path,
    league: str = "premier-league",
    venue_metadata_path: Path | None = None,
):
    """Return a capture callable compatible with the source registry contract."""
    def capture() -> CaptureArtifact:
        return _capture_football_data_org(
            season=season,
            capture_root=capture_root,
            league=league,
            venue_metadata_path=venue_metadata_path,
        )

    return capture


__all__ = [
    "football_data_org_adapter",
    "football_data_org_records_from_snapshot",
    "SOURCE",
    "PARSER_VERSION",
]
