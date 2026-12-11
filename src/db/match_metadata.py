"""Resolve historical match metadata from cutoff-eligible source-row evidence."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any
from uuid import UUID

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.models import Match, SourceRecord
from src.features.temporal_contract import (
    resolve_source_available_at,
    validate_timezone_aware_utc,
)
from src.normalization.team_aliases import team_identity_evidence
from src.source_evidence import is_evidence_dict, is_evidence_list
from src.temporal import resolve_local_event_time


@dataclass(frozen=True)
class MetadataField:
    value: Any
    status: str
    evidence: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        value = self.value.isoformat() if isinstance(self.value, datetime) else self.value
        return {
            "value": value,
            "status": self.status,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class ResolvedMatchMetadata:
    match_id: UUID
    fields: dict[str, MetadataField]
    availability_status: str

    def field(self, name: str) -> MetadataField:
        return self.fields[name]

    @property
    def event_time(self) -> datetime | None:
        value = self.field("scheduled_event_time").value
        return value if isinstance(value, datetime) else None

    @property
    def home_team(self) -> str | None:
        return (
            self.field("home_team_canonical_name").value
            or self.field("home_team_source_name").value
        )

    @property
    def away_team(self) -> str | None:
        return (
            self.field("away_team_canonical_name").value
            or self.field("away_team_source_name").value
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "match_id": str(self.match_id),
            "availability_status": self.availability_status,
            "fields": {
                name: self.fields[name].as_dict()
                for name in sorted(self.fields)
            },
        }


_FIELDS = (
    "home_team_source_name",
    "away_team_source_name",
    "home_team_canonical_name",
    "away_team_canonical_name",
    "scheduled_date_raw",
    "scheduled_time_raw",
    "scheduled_event_time",
    "schedule_revision",
    "schedule_revision_status",
    "scheduled_time",
    "original_scheduled_time",
    "actual_event_time",
    "venue_name",
    "venue_country",
    "venue_timezone",
    "timezone_resolution_basis",
    "match_status",
)


def _reference(record: SourceRecord) -> dict[str, Any]:
    value = record.raw_reference
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return parsed if is_evidence_dict(parsed) else {}
    return {}


def _raw_row_fields(evidence: dict[str, Any]) -> dict[str, Any]:
    row = evidence.get("row")
    content = row.get("raw_content") if is_evidence_dict(row) else None
    if is_evidence_dict(content):
        columns = content.get("columns")
        values = content.get("values")
        if is_evidence_list(columns) and is_evidence_list(values) and len(columns) == len(values):
            return {
                str(column).strip().casefold(): value
                for column, value in zip(columns, values)
            }
        return {str(key).strip().casefold(): value for key, value in content.items()}
    return {}


def _nonempty(value: Any) -> Any | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _pick(raw: dict[str, Any], reference: dict[str, Any], *names: str) -> Any | None:
    for name in names:
        key = name.casefold()
        if key in raw:
            value = _nonempty(raw[key])
            if value is not None and not isinstance(value, (dict, list)):
                return value
        if name in reference:
            value = _nonempty(reference[name])
            if value is not None and not isinstance(value, (dict, list)):
                return value
    return None


def _raw_venue_value(raw: dict[str, Any], *names: str) -> Any | None:
    venue = raw.get("venue")
    if not is_evidence_dict(venue):
        return None
    return _pick(venue, {}, *names)


def _team_field(
    evidence: dict[str, Any],
    raw: dict[str, Any],
    side: str,
    *source_names: str,
    provider: str | None = None,
    competition: str | None = None,
) -> tuple[Any | None, Any | None, str, dict[str, Any] | None]:
    adapter = evidence.get("adapter_enrichment")
    team_identity = adapter.get("team_identity") if is_evidence_dict(adapter) else None
    identity = team_identity.get(side) if is_evidence_dict(team_identity) else None
    source_name = None
    canonical_name = None
    status = "unresolved"
    identity_details = None
    if is_evidence_dict(identity):
        source_name = _nonempty(identity.get("source_name"))
        canonical_name = _nonempty(identity.get("resolved_name"))
        if identity.get("mapping_version") and identity.get("mapping_sha256"):
            status = identity.get("resolution_status", "unresolved")
        identity_details = identity
    if source_name is None:
        source_name = _pick(raw, {}, *source_names)
    if canonical_name is None:
        status = "alias_resolution_unavailable"

    # Immutable source-row evidence may have been generated with an older alias
    # registry. Re-resolve only names whose stored evidence did not establish a
    # canonical alias, using the current deterministic provider/competition scope.
    # Original provider names and provider team IDs are preserved in the evidence.
    if source_name is not None and (
        canonical_name is None
        or status in {"source_name_only", "alias_resolution_unavailable"}
    ):
        provider_team_id = (
            identity_details.get("provider_team_id")
            if is_evidence_dict(identity_details) else None
        )
        if competition is None and is_evidence_dict(identity_details):
            competition = _nonempty(identity_details.get("competition"))
        current_identity = team_identity_evidence(
            source_name,
            strip_fc_suffix=True,
            provider=provider,
            competition=competition,
            provider_team_id=provider_team_id,
        )
        if current_identity.get("resolution_status") == "mapped_with_versioned_aliases":
            reconciled = dict(identity_details) if is_evidence_dict(identity_details) else {}
            reconciled.update({
                "stored_resolution_status": status,
                "stored_resolved_name": canonical_name,
                "stored_mapping_version": reconciled.get("mapping_version"),
                "stored_mapping_sha256": reconciled.get("mapping_sha256"),
                "canonical_reconciliation": "current_alias_registry",
            })
            for key in (
                "resolved_name",
                "resolution_status",
                "resolution_rule",
                "resolution_origin",
                "mapping_version",
                "mapping_sha256",
            ):
                reconciled[key] = current_identity.get(key)
            canonical_name = _nonempty(current_identity.get("resolved_name"))
            status = str(current_identity["resolution_status"])
            identity_details = reconciled
    return source_name, canonical_name, status, identity_details


def source_record_metadata(record: SourceRecord, availability_status: str) -> tuple[dict[str, tuple[Any | None, str]], dict[str, Any]]:
    """Extract evidence from one source row; never read fields from Match."""
    reference = _reference(record)
    evidence = reference.get("source_row_evidence")
    if not is_evidence_dict(evidence):
        evidence = {}
    raw = _raw_row_fields(evidence)
    # Extract schedule revision fields for versioned schedule handling.
    # The values list carries one revision per source record; use the first dict item.
    schedule_kickoff = None
    schedule_kickoff_status = "unresolved"
    actual_event_time = None
    actual_event_status = "unresolved"
    schedule_enrichment = evidence.get("schedule_enrichment")
    if is_evidence_dict(schedule_enrichment):
        schedule_values = schedule_enrichment.get("values")
        if is_evidence_list(schedule_values):
            for schedule_item in schedule_values:
                if not is_evidence_dict(schedule_item):
                    continue
                schedule_revision = schedule_item.get("revision")
                if isinstance(schedule_revision, (int, str)):
                    raw["schedule_revision"] = str(schedule_revision)
                    raw["schedule_revision_status"] = "source_row_evidence"
                kickoff = schedule_item.get("kickoff_utc")
                if kickoff is not None:
                    try:
                        if isinstance(kickoff, str):
                            kickoff = datetime.fromisoformat(kickoff)
                        schedule_kickoff = validate_timezone_aware_utc(kickoff, "kickoff_utc")
                        schedule_kickoff_status = "source_row_evidence"
                    except (TypeError, ValueError):
                        schedule_kickoff = None
                        schedule_kickoff_status = "invalid_kickoff_utc"
                actual_kickoff = schedule_item.get("actual_kickoff_utc") or schedule_item.get("actual_event_time")
                if actual_kickoff is not None:
                    try:
                        if isinstance(actual_kickoff, str):
                            actual_kickoff = datetime.fromisoformat(actual_kickoff)
                        actual_event_time = validate_timezone_aware_utc(actual_kickoff, "actual_event_time")
                        actual_event_status = "source_row_evidence"
                    except (TypeError, ValueError):
                        actual_event_time = None
                        actual_event_status = "invalid_actual_event_time"
                break
    # Preserve schedule availability as evidence, not as authoritative DB timestamp
    raw["schedule_available_at"] = record.source_available_ts
    if record.source_available_ts is not None:
        try:
            raw["schedule_available_at"] = validate_timezone_aware_utc(record.source_available_ts, "schedule_available_at")
        except ValueError:
            raw["schedule_available_at"] = None
    adapter = evidence.get("adapter_enrichment")
    adapter = adapter if is_evidence_dict(adapter) else {}
    venue_enrichment = adapter.get("venue_metadata")
    venue_enrichment = venue_enrichment if is_evidence_dict(venue_enrichment) else {}
    sidecar_values = venue_enrichment.get("values")
    sidecar_unknown = bool(sidecar_values) and venue_enrichment.get("availability_status") != "verified"

    home_source, home_canonical, home_status, home_identity = _team_field(
        evidence, raw, "home", "HomeTeam", "team1", "home_team", provider=record.source
    )
    away_source, away_canonical, away_status, away_identity = _team_field(
        evidence, raw, "away", "AwayTeam", "team2", "away_team", provider=record.source
    )
    if home_status == "source_name_only":
        home_canonical = None
    if away_status == "source_name_only":
        away_canonical = None

    event_time = None
    event_time_status = "unresolved"
    if record.source_event_ts is not None:
        try:
            event_time = validate_timezone_aware_utc(record.source_event_ts, "source_event_ts")
            event_time_status = "resolved_from_persisted_source_event_ts"
        except ValueError:
            event_time = None
            event_time_status = "invalid_source_event_ts"

    date_raw = _pick(raw, reference, "Date", "date", "source_event_date_raw")
    time_raw = _pick(raw, reference, "Time", "time", "source_event_time_raw")
    raw_timezone_name = (
        _pick(raw, {}, "venue_timezone", "timezone", "time zone", "tz")
        or _raw_venue_value(raw, "venue_timezone", "timezone", "timeZone", "tz")
    )
    timezone_name = raw_timezone_name or _pick(
        {}, reference, "venue_timezone", "timezone", "time zone", "tz"
    )
    timezone_basis = _pick(raw, reference, "timezone_resolution_basis")
    raw_venue_name = _pick(raw, {}, "venue_name", "venue", "ground", "stadium")
    raw_venue_name = raw_venue_name or _raw_venue_value(raw, "venue_name", "name", "stadium")
    raw_venue_country = _pick(raw, {}, "venue_country", "country")
    raw_venue_country = raw_venue_country or _raw_venue_value(raw, "venue_country", "country")
    if sidecar_unknown and isinstance(sidecar_values, dict):
        timezone_name = raw_timezone_name
        reference_venue_name = raw_venue_name
        reference_venue_country = raw_venue_country
        if raw_timezone_name is None:
            timezone_basis = None
    else:
        reference_venue_name = raw_venue_name or _pick(
            {}, reference, "venue_name", "venue", "ground", "stadium"
        )
        reference_venue_country = raw_venue_country or _pick(
            {}, reference, "venue_country", "country"
        )

    if sidecar_unknown:
        event_time = None
        event_time_status = "unknown_venue_metadata_availability"

    if event_time is None and date_raw is not None and time_raw is not None and timezone_name is not None:
        try:
            local_time = pd.to_datetime(f"{date_raw} {time_raw}", dayfirst="/" in str(date_raw), errors="raise").to_pydatetime()
            if local_time.tzinfo is None or local_time.utcoffset() is None:
                event_time = resolve_local_event_time(local_time, str(timezone_name))
                event_time_status = "resolved_from_raw_schedule_and_recorded_timezone"
        except (TypeError, ValueError, OverflowError):
            event_time = None
            event_time_status = "raw_schedule_unresolved"

    status_raw = _pick(raw, {}, "fixture_status", "event_status", "status")
    venue_status = "source_row_evidence" if reference_venue_name or reference_venue_country else (
        "unknown_availability" if sidecar_unknown else "unresolved"
    )
    timezone_status = "source_row_evidence" if raw_timezone_name else (
        "unknown_availability" if sidecar_unknown else "unresolved"
    )

    values: dict[str, tuple[Any | None, str]] = {
        "home_team_source_name": (home_source, "source_row_evidence" if home_source is not None else "unresolved"),
        "away_team_source_name": (away_source, "source_row_evidence" if away_source is not None else "unresolved"),
        "home_team_canonical_name": (home_canonical, home_status),
        "away_team_canonical_name": (away_canonical, away_status),
        "scheduled_date_raw": (str(date_raw) if date_raw is not None else None, "source_row_evidence" if date_raw is not None else "unresolved"),
        "scheduled_time_raw": (str(time_raw) if time_raw is not None else None, "source_row_evidence" if time_raw is not None else "unresolved"),
        "scheduled_event_time": (event_time, event_time_status),
        "schedule_revision": (
            str(raw.get("schedule_revision")) if raw.get("schedule_revision") is not None else None,
            "source_row_evidence" if raw.get("schedule_revision") is not None else "unresolved",
        ),
        "schedule_revision_status": (
            "source_row_evidence" if raw.get("schedule_revision") is not None else None,
            "source_row_evidence" if raw.get("schedule_revision") is not None else "unresolved",
        ),
        # Per-record schedule kickoff (revision-scoped) and actual event time.
        "scheduled_time": (schedule_kickoff, schedule_kickoff_status),
        "original_scheduled_time": (schedule_kickoff, schedule_kickoff_status),
        "actual_event_time": (actual_event_time, actual_event_status),
        "venue_name": (reference_venue_name, venue_status),
        "venue_country": (reference_venue_country, venue_status if reference_venue_country is not None else "unresolved"),
        "venue_timezone": (timezone_name, timezone_status),
        "timezone_resolution_basis": (timezone_basis, "source_row_evidence" if timezone_basis is not None else "unresolved"),
        "match_status": (str(status_raw) if status_raw is not None else None, "source_row_evidence" if status_raw is not None else "unresolved"),
    }
    snapshot = evidence.get("snapshot")
    snapshot = snapshot if is_evidence_dict(snapshot) else {}
    row = evidence.get("row")
    row = row if is_evidence_dict(row) else {}
    row_identity = evidence.get("identity")
    row_identity = row_identity if is_evidence_dict(row_identity) else {}
    evidence_ref: dict[str, Any] = {
        "source_record_id": str(record.source_record_id),
        "source": record.source,
        "legacy_source_id": record.source_id,
        "snapshot_row_identity": row_identity.get("snapshot_scoped_row_id"),
        "snapshot_id": snapshot.get("snapshot_id") or reference.get("source_snapshot_id"),
        "snapshot_sha256": snapshot.get("snapshot_sha256") or reference.get("source_snapshot_sha256"),
        "availability_basis": record.availability_basis,
        "source_available_at": record.source_available_ts.isoformat() if record.source_available_ts else None,
        "availability_status": availability_status,
        "row_content_sha256": row.get("content_sha256"),
        "capture_evidence": reference.get("capture_evidence"),
        "team_identity": {
            "home": home_identity,
            "away": away_identity,
        },
    }
    return values, evidence_ref


_SCHEDULE_TIME_FIELDS = frozenset({
    "scheduled_time",
    "original_scheduled_time",
    "actual_event_time",
    "schedule_revision",
    "schedule_revision_status",
})


def _record_authoritative_availability(record: SourceRecord) -> datetime | None:
    """Resolve the authoritative availability instant, mirroring as_of._availability.

    Returns None when the availability basis cannot establish verified accessibility
    (e.g. provider publication alone), so such records never contribute a schedule
    revision to a resolved kickoff.
    """
    reference = _reference(record)
    source_snapshot_sha256 = reference.get("source_snapshot_sha256") or reference.get("snapshot_sha256")
    source_snapshot_id = reference.get("source_snapshot_id") or reference.get("snapshot_id")
    try:
        return resolve_source_available_at(
            availability_basis=record.availability_basis,
            source_available_ts=record.source_available_ts,
            source_published_ts=record.source_published_ts,
            first_observed_at=record.first_observed_at,
            snapshot_available_at=record.snapshot_available_at,
            snapshot_id=source_snapshot_id,
            snapshot_sha256=source_snapshot_sha256,
            source_record_id=str(record.source_record_id),
        )
    except ValueError:
        return None


def _resolve_group(
    entries: list[tuple[Any, dict[str, Any]]],
) -> MetadataField:
    """Resolve a single availability-timestamp group into one metadata field.

    Conflicting values within the group are never chosen arbitrarily; the group
    resolves to an explicit ``conflict`` status.
    """
    canonical_values = {
        json.dumps(
            value.isoformat() if isinstance(value, datetime) else value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        for value, _ in entries
    }
    evidence_refs = tuple(sorted(
        (evidence_ref for _, evidence_ref in entries),
        key=lambda item: (item["source"], item["source_record_id"]),
    ))
    if len(canonical_values) > 1:
        return MetadataField(None, "conflict", evidence_refs)
    value, _ = entries[0]
    status = "source_row_evidence" if len(entries) == 1 else "corroborated"
    return MetadataField(value, status, evidence_refs)


def resolve_match_metadata(
    match_id: UUID,
    candidates: list[tuple[SourceRecord, str]],
    prediction_cutoff: datetime | None = None,
) -> ResolvedMatchMetadata:
    """Resolve each field by agreement among cutoff-eligible row snapshots.

    Schedule revisions are selected by authoritative availability: the revision
    with the greatest verified availability at or before ``prediction_cutoff``
    determines ``scheduled_time``; the earliest availability group determines the
    immutable ``original_scheduled_time``. Conflicting kickoffs within the selected
    group resolve to an explicit ``conflict`` status rather than an arbitrary pick.
    """
    per_field: dict[str, list[tuple[Any, str, dict[str, Any]]]] = {
        name: [] for name in _FIELDS if name not in _SCHEDULE_TIME_FIELDS
    }
    availability_statuses: set[str] = set()
    # (authoritative_available_at, kickoff, actual_event_time, revision, evidence_ref)
    revision_entries: list[tuple[datetime, Any, Any, Any, dict[str, Any]]] = []
    for record, availability_status in candidates:
        # Filter by schedule availability if cutoff provided
        if prediction_cutoff is not None:
            schedule_available_at = record.source_available_ts
            if schedule_available_at is not None:
                try:
                    available_at = validate_timezone_aware_utc(schedule_available_at, "schedule_available_at")
                    if available_at > prediction_cutoff:
                        # Source not available at cutoff, exclude
                        continue
                except ValueError:
                    # Invalid timestamp, treat as unavailable
                    continue
        # Proceed with processing
        values, evidence_ref = source_record_metadata(record, availability_status)
        availability_statuses.add(availability_status)
        for name, (value, status) in values.items():
            if name in _SCHEDULE_TIME_FIELDS:
                continue
            if value is not None:
                per_field[name].append((value, status, evidence_ref))
        # Schedule revision selection is gated by authoritative availability; a
        # record that cannot establish verified accessibility never contributes a
        # kickoff (requirement: missing/unverified availability stays unresolved).
        authoritative_available_at = _record_authoritative_availability(record)
        kickoff = values.get("scheduled_time", (None, None))[0]
        if authoritative_available_at is not None and kickoff is not None:
            if prediction_cutoff is not None and authoritative_available_at > prediction_cutoff:
                continue
            actual_event = values.get("actual_event_time", (None, None))[0]
            revision = values.get("schedule_revision", (None, None))[0]
            revision_entries.append((authoritative_available_at, kickoff, actual_event, revision, evidence_ref))

    fields: dict[str, MetadataField] = {}
    for name, observations in per_field.items():
        if not observations:
            fields[name] = MetadataField(None, "unresolved", ())
            continue
        canonical_values = {
            json.dumps(
                value.isoformat() if isinstance(value, datetime) else value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            for value, _, _ in observations
        }
        evidence_refs = tuple(sorted(
            (evidence_ref for _, _, evidence_ref in observations),
            key=lambda item: (item["source"], item["source_record_id"]),
        ))
        if len(canonical_values) > 1:
            fields[name] = MetadataField(None, "conflict", evidence_refs)
            continue
        value, _, _ = observations[0]
        statuses = {status for _, status, _ in observations}
        status = next(iter(statuses)) if len(statuses) == 1 else "corroborated"
        fields[name] = MetadataField(value, status, evidence_refs)

    # Schedule time fields resolve by availability grouping, not blanket agreement.
    if revision_entries:
        groups: dict[datetime, list[tuple[Any, Any, Any, dict[str, Any]]]] = {}
        for available_at, kickoff, actual_event, revision, evidence_ref in revision_entries:
            groups.setdefault(available_at, []).append((kickoff, actual_event, revision, evidence_ref))
        latest_available_at = max(groups)
        earliest_available_at = min(groups)
        latest_group = groups[latest_available_at]

        fields["scheduled_time"] = _resolve_group(
            [(kickoff, evidence_ref) for kickoff, _, _, evidence_ref in latest_group]
        )
        fields["scheduled_event_time"] = fields["scheduled_time"]
        fields["original_scheduled_time"] = _resolve_group(
            [(kickoff, evidence_ref) for kickoff, _, _, evidence_ref in groups[earliest_available_at]]
        )
        # schedule_revision reflects the selected (latest) availability group only.
        revision_values = [(revision, evidence_ref) for _, _, revision, evidence_ref in latest_group if revision is not None]
        if revision_values:
            fields["schedule_revision"] = _resolve_group(revision_values)
            fields["schedule_revision_status"] = MetadataField(
                fields["schedule_revision"].status if fields["schedule_revision"].value is not None else None,
                "source_row_evidence" if fields["schedule_revision"].value is not None else "unresolved",
                fields["schedule_revision"].evidence,
            )
        else:
            fields["schedule_revision"] = MetadataField(None, "unresolved", ())
            fields["schedule_revision_status"] = MetadataField(None, "unresolved", ())
        actual_entries = [
            (actual_event, evidence_ref)
            for _, _, actual_event, _, evidence_ref in revision_entries
            if actual_event is not None
        ]
        if actual_entries:
            actual_groups: dict[datetime, list[tuple[Any, dict[str, Any]]]] = {}
            for available_at, _, actual_event, _, evidence_ref in revision_entries:
                if actual_event is not None:
                    actual_groups.setdefault(available_at, []).append((actual_event, evidence_ref))
            fields["actual_event_time"] = _resolve_group(actual_groups[max(actual_groups)])
        else:
            fields["actual_event_time"] = MetadataField(None, "unresolved", ())
    else:
        fields["scheduled_time"] = MetadataField(None, "unresolved", ())
        fields["original_scheduled_time"] = MetadataField(None, "unresolved", ())
        fields["actual_event_time"] = MetadataField(None, "unresolved", ())
        fields["schedule_revision"] = MetadataField(None, "unresolved", ())
        fields["schedule_revision_status"] = MetadataField(None, "unresolved", ())

    if availability_statuses == {"verified"}:
        overall_availability = "verified"
    elif "unknown" in availability_statuses:
        overall_availability = "contains_unknown_availability"
    elif availability_statuses:
        overall_availability = "mixed_availability"
    else:
        overall_availability = "unresolved"
    return ResolvedMatchMetadata(match_id, fields, overall_availability)


def refresh_canonical_event_time(
    session: Session,
    match: Match,
    *,
    updated_at: datetime | None = None,
) -> datetime | None:
    """Move the canonical kickoff to the latest verified schedule revision.

    ``Match.event_time`` is the canonical current schedule, not a historical
    snapshot. The original kickoff and every revision remain immutable in
    ``SourceRecord`` evidence; this function only projects the latest verified
    revision onto the canonical row. A conflict or a missing authoritative
    revision leaves the canonical value unchanged.

    Returns the new event time when the canonical row was updated, else ``None``.
    """
    records = [
        record
        for record in session.scalars(
            select(SourceRecord).where(SourceRecord.match_id == match.match_id)
        )
        if isinstance(record, SourceRecord)
    ]
    candidates: list[tuple[SourceRecord, str]] = []
    for record in records:
        reference = _reference(record)
        try:
            available_at = resolve_source_available_at(
                availability_basis=record.availability_basis,
                source_available_ts=record.source_available_ts,
                source_published_ts=record.source_published_ts,
                first_observed_at=record.first_observed_at,
                snapshot_available_at=record.snapshot_available_at,
                snapshot_id=reference.get("source_snapshot_id"),
                snapshot_sha256=reference.get("source_snapshot_sha256"),
                source_record_id=str(record.source_record_id),
            )
        except ValueError:
            continue
        if available_at is not None:
            candidates.append((record, "verified"))
    if not candidates:
        return None
    resolved = resolve_match_metadata(match.match_id, candidates)
    resolved_event_time = resolved.event_time
    if resolved_event_time is None or resolved_event_time == match.event_time:
        return None
    match.event_time = resolved_event_time
    match.updated_at = updated_at or datetime.now(timezone.utc)
    return resolved_event_time
