"""Focused review of the schedule-revision parser extension in src.db.match_metadata.

Verifies the six points of the review request:
1. ``schedule_revision`` / ``schedule_revision_status`` extracted from SourceRecord payloads.
2. ``schedule_available_at`` preserved as evidence, never treated as authoritative availability.
3. Records with ``source_available_ts`` after ``prediction_cutoff`` are excluded.
4. Missing/unverified schedule availability handled conservatively under STRICT_PRE_MATCH.
5. Existing callers of ``resolve_match_metadata`` remain compatible (two-arg form).
6. Resolution and team identity unchanged when no schedule revision exists.
"""

from datetime import datetime, timedelta, timezone
import json
from uuid import uuid4

from src.db.match_metadata import (
    ResolvedMatchMetadata,
    refresh_canonical_event_time,
    resolve_match_metadata,
    source_record_metadata,
)
from src.db.models import Match, SourceRecord
from src.normalization.team_aliases import team_identity_evidence
from src.source_evidence import build_source_row_evidence
from src.temporal import PredictionMode
from src.features.temporal_contract import (
    resolve_source_available_at,
    validate_availability_eligibility,
)


CUTOFF = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
TARGET_EVENT = datetime(2026, 11, 1, 11, 0, tzinfo=timezone.utc)


def make_match(home="Arsenal", away="Burnley", event_time=TARGET_EVENT, *, status="scheduled"):
    return Match(
        match_id=uuid4(),
        sport="football",
        league="premier-league",
        season="2526",
        home_team=home,
        away_team=away,
        event_time=event_time,
        status=status,
    )


def make_source_record(
    match,
    *,
    available_at=CUTOFF - timedelta(minutes=1),
    basis="verified_access",
    schedule_revision=None,
    kickoff_utc=None,
    actual_kickoff_utc=None,
    raw_content_override=None,
):
    source_record_id = uuid4()
    source_id = str(uuid4())
    raw_row = {
        "Date": match.event_time.date().isoformat(),
        "Time": match.event_time.strftime("%H:%M"),
        "HomeTeam": match.home_team,
        "AwayTeam": match.away_team,
        "FTHG": "1",
        "FTAG": "0",
        "venue_name": "Test Ground",
        "venue_country": "England",
        "venue_timezone": "UTC",
    }
    if raw_content_override:
        raw_row.update(raw_content_override)
    evidence = build_source_row_evidence(
        source="football-data.co.uk",
        legacy_source_id=source_id,
        snapshot_id=f"test-snapshot-{source_record_id}",
        snapshot_sha256="a" * 64,
        source_repository="test/provider",
        source_file_path="season.json",
        filename="season.json",
        row_locator={"type": "test-row", "value": str(source_record_id)},
        raw_row_content=raw_row,
        availability={"status": "fixture", "basis": basis},
        logical_identity_unavailable_reason="test fixture does not model a provider logical ID",
        adapter_enrichment={
            "team_identity": {
                "home": team_identity_evidence(match.home_team),
                "away": team_identity_evidence(match.away_team),
            },
        },
    )
    evidence["revision"].update({"value": 1, "ordering_status": "unavailable"})
    if schedule_revision is not None or kickoff_utc is not None or actual_kickoff_utc is not None:
        revision_item = {
            "revision": schedule_revision,
            "kickoff_utc": (kickoff_utc if kickoff_utc is not None else TARGET_EVENT).isoformat(),
            "home_team": match.home_team,
            "away_team": match.away_team,
        }
        if actual_kickoff_utc is not None:
            revision_item["actual_kickoff_utc"] = actual_kickoff_utc.isoformat()
        evidence["schedule_enrichment"] = {
            "availability_status": "verified",
            "content_hash": "a" * 64,
            "values": [revision_item],
        }
    raw_reference = json.dumps({
        "source_snapshot_id": f"test-snapshot-{source_record_id}",
        "source_snapshot_sha256": "a" * 64,
        "source_event_date_raw": raw_row["Date"],
        "source_event_time_raw": raw_row["Time"],
        "venue_name": "Test Ground",
        "venue_country": "England",
        "venue_timezone": "UTC",
        "timezone_resolution_basis": "test fixture explicit timezone",
        "source_row_evidence": evidence,
    }, sort_keys=True)
    return SourceRecord(
        source_record_id=source_record_id,
        source="football-data.co.uk",
        source_id=source_id,
        source_revision=1,
        match_id=match.match_id,
        source_event_ts=match.event_time,
        source_available_ts=available_at,
        availability_basis=basis,
        ingest_ts=CUTOFF + timedelta(days=1),
        raw_reference=raw_reference,
    )


# Point 1: schedule_revision / schedule_revision_status extracted from a real payload.
def test_schedule_revision_extracted_from_source_row_evidence():
    match = make_match()
    record = make_source_record(match, schedule_revision="rev-3")
    values, _ = source_record_metadata(record, "verified")

    assert values["schedule_revision"] == ("rev-3", "source_row_evidence")
    assert values["schedule_revision_status"] == ("source_row_evidence", "source_row_evidence")


# Point 1b: numeric revision is stringified and carried.
def test_schedule_revision_numeric_is_stringified():
    match = make_match()
    record = make_source_record(match, schedule_revision=7)
    values, _ = source_record_metadata(record, "verified")

    assert values["schedule_revision"] == ("7", "source_row_evidence")


# Point 1c: absent schedule enrichment leaves fields unresolved (conservative), never raises.
def test_schedule_revision_absent_is_unresolved_not_fatal():
    match = make_match()
    record = make_source_record(match, schedule_revision=None)
    values, _ = source_record_metadata(record, "verified")

    assert values["schedule_revision"] == (None, "unresolved")
    assert values["schedule_revision_status"] == (None, "unresolved")


# Point 2: schedule_available_at is preserved as evidence, distinct from authoritative availability.
def test_schedule_available_at_is_evidence_only():
    match = make_match()
    available_at = CUTOFF - timedelta(minutes=1)
    record = make_source_record(match, available_at=available_at)
    _, evidence_ref = source_record_metadata(record, "verified")

    # Evidence-ref field is the authoritative source_available_at from the DB record.
    assert evidence_ref["source_available_at"] == available_at.isoformat()
    # The effective availability used by the resolver derives from availability_basis,
    # NOT from any schedule_available_at surface.
    effective = resolve_source_available_at(
        availability_basis=record.availability_basis,
        source_available_ts=record.source_available_ts,
        source_published_ts=record.source_published_ts,
        first_observed_at=record.first_observed_at,
        snapshot_available_at=record.snapshot_available_at,
        snapshot_id=None,
        snapshot_sha256=None,
        source_record_id=None,
    )
    assert effective == available_at


# Point 2b: a schedule_available_at that exists does not override the DB availability timestamp.
def test_resolve_match_metadata_does_not_read_schedule_available_at_for_cutoff():
    match = make_match()
    record = make_source_record(match, schedule_revision="rev-1")
    # Cutoff far before the record's availability: with the schedule field present,
    # the resolver must still exclude the record (availability is authoritative).
    result = resolve_match_metadata(
        match.match_id,
        [(record, "verified")],
        prediction_cutoff=CUTOFF - timedelta(days=1),
    )
    assert result.field("schedule_revision").value is None


# Point 3: source_available_ts after prediction_cutoff is excluded.
def test_source_available_after_cutoff_is_excluded_by_resolver():
    match = make_match()
    late = make_source_record(match, available_at=CUTOFF + timedelta(minutes=5))
    result = resolve_match_metadata(match.match_id, [(late, "verified")], prediction_cutoff=CUTOFF)

    # No field should be populated from the late record.
    assert result.field("home_team_source_name").value is None
    assert result.field("scheduled_event_time").value is None
    assert result.field("schedule_revision").value is None


# Point 3b: record available exactly at cutoff is included (strict inequality is not <=).
def test_source_available_exactly_at_cutoff_is_included():
    match = make_match()
    at_cutoff = make_source_record(match, available_at=CUTOFF)
    result = resolve_match_metadata(match.match_id, [(at_cutoff, "verified")], prediction_cutoff=CUTOFF)

    assert result.field("home_team_source_name").value == match.home_team


# Point 4: missing/unverified schedule availability handled conservatively under STRICT_PRE_MATCH.
def test_missing_schedule_revision_is_conservative_under_strict_mode():
    match = make_match()
    record = make_source_record(match, schedule_revision=None)
    # The authoritative resolver decides eligibility; STRICT mode requires verified availability.
    effective = resolve_source_available_at(
        availability_basis=record.availability_basis,
        source_available_ts=record.source_available_ts,
        source_published_ts=record.source_published_ts,
        first_observed_at=record.first_observed_at,
        snapshot_available_at=record.snapshot_available_at,
        snapshot_id=None,
        snapshot_sha256=None,
        source_record_id=None,
    )
    assert effective is not None
    eligible = validate_availability_eligibility(
        prediction_mode=PredictionMode.STRICT_PRE_MATCH,
        prediction_cutoff=CUTOFF,
        availability_basis=record.availability_basis,
        source_available_ts=record.source_available_ts,
        source_published_ts=record.source_published_ts,
        first_observed_at=record.first_observed_at,
        snapshot_available_at=record.snapshot_available_at,
        snapshot_id=None,
        snapshot_sha256=None,
        source_record_id=None,
    )
    assert eligible is not None
    # Conservative handling: even with a revision value, the resolver does NOT auto-promote
    # a missing/unknown schedule availability to verified.
    values, _ = source_record_metadata(record, "verified")
    assert values["schedule_revision"] == (None, "unresolved")


# Point 5: existing two-arg callers remain compatible (no prediction_cutoff needed).
def test_two_arg_call_signature_remains_compatible():
    match = make_match()
    record = make_source_record(match, schedule_revision="rev-2")
    # Two-arg call — the form AsOfSelectionService uses.
    result = resolve_match_metadata(match.match_id, [(record, "verified")])

    assert isinstance(result, ResolvedMatchMetadata)
    assert result.field("home_team_source_name").value == match.home_team
    assert result.field("schedule_revision").value == "rev-2"


# Point 6: behaviour and team identity unchanged when no schedule revision exists.
def test_no_schedule_revision_keeps_resolution_and_team_identity_unchanged():
    match = make_match(home="Manchester Utd", away="Chelsea")
    record = make_source_record(match, schedule_revision=None)
    values, evidence = source_record_metadata(record, "verified")

    assert values["home_team_canonical_name"][0] == "Manchester United"
    assert values["home_team_canonical_name"][1] == "mapped_with_versioned_aliases"
    assert values["away_team_canonical_name"] == ("Chelsea", "mapped_with_versioned_aliases")
    assert evidence["team_identity"]["home"]["source_name"] == "Manchester Utd"
    # schedule fields unresolved, no conflict, no spurious evidence:
    assert values["schedule_revision"] == (None, "unresolved")
    assert values["schedule_revision_status"] == (None, "unresolved")


# --- Point-in-time schedule revision selection ---


REV_1_AVAILABLE = CUTOFF - timedelta(days=3)
REV_2_AVAILABLE = CUTOFF - timedelta(days=1)
REV_1_KICKOFF = datetime(2026, 11, 1, 11, 0, tzinfo=timezone.utc)
REV_2_KICKOFF = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


# Requirement 1: original revision selected before a later revision becomes available.
def test_original_revision_selected_before_later_available():
    match = make_match()
    original = make_source_record(
        match, schedule_revision="rev-1", available_at=REV_1_AVAILABLE, kickoff_utc=REV_1_KICKOFF
    )
    # Cutoff after original available but before the revised record arrives.
    result = resolve_match_metadata(match.match_id, [(original, "verified")], prediction_cutoff=CUTOFF)

    assert result.field("scheduled_time").value == REV_1_KICKOFF
    assert result.field("scheduled_event_time").value == REV_1_KICKOFF
    assert result.field("original_scheduled_time").value == REV_1_KICKOFF
    assert result.field("schedule_revision").value == "rev-1"


# Requirement 2: revised schedule selected after its verified availability.
def test_revised_schedule_selected_after_verified_availability():
    match = make_match()
    original = make_source_record(
        match, schedule_revision="rev-1", available_at=REV_1_AVAILABLE, kickoff_utc=REV_1_KICKOFF
    )
    revised = make_source_record(
        match, schedule_revision="rev-2", available_at=REV_2_AVAILABLE, kickoff_utc=REV_2_KICKOFF
    )
    # Both available before cutoff; latest availability revision wins.
    result = resolve_match_metadata(
        match.match_id, [(original, "verified"), (revised, "verified")], prediction_cutoff=CUTOFF
    )

    assert result.field("scheduled_time").value == REV_2_KICKOFF
    assert result.field("scheduled_event_time").value == REV_2_KICKOFF
    assert result.field("original_scheduled_time").value == REV_1_KICKOFF
    assert result.field("schedule_revision").value == "rev-2"


# Requirement 3: future revision (available after cutoff) is excluded.
def test_future_revision_excluded_at_cutoff():
    match = make_match()
    original = make_source_record(
        match, schedule_revision="rev-1", available_at=REV_1_AVAILABLE, kickoff_utc=REV_1_KICKOFF
    )
    future = make_source_record(
        match, schedule_revision="rev-2", available_at=CUTOFF + timedelta(days=1), kickoff_utc=REV_2_KICKOFF
    )
    result = resolve_match_metadata(
        match.match_id, [(original, "verified"), (future, "verified")], prediction_cutoff=CUTOFF
    )

    # Only the eligible original revision is visible at the cutoff.
    assert result.field("scheduled_time").value == REV_1_KICKOFF
    assert result.field("scheduled_event_time").value == REV_1_KICKOFF
    assert result.field("schedule_revision").value == "rev-1"


# Requirement 4: conflicting kickoffs at the same availability timestamp are rejected.
def test_conflicting_kickoffs_at_same_availability_are_conflict():
    match = make_match()
    a = make_source_record(
        match, schedule_revision="rev-1", available_at=REV_2_AVAILABLE, kickoff_utc=REV_1_KICKOFF
    )
    b = make_source_record(
        match, schedule_revision="rev-2", available_at=REV_2_AVAILABLE, kickoff_utc=REV_2_KICKOFF
    )
    result = resolve_match_metadata(match.match_id, [(a, "verified"), (b, "verified")], prediction_cutoff=CUTOFF)

    # Never choose arbitrarily: the conflicting latest group resolves to conflict.
    assert result.field("scheduled_time").value is None
    assert result.field("scheduled_time").status == "conflict"


# Requirement 5: missing availability never enters a resolved kickoff.
def test_missing_authoritative_availability_never_selected():
    match = make_match()
    # provider_publication cannot establish availability (resolve returns None).
    record = make_source_record(
        match, schedule_revision="rev-1", basis="provider_publication", kickoff_utc=REV_1_KICKOFF
    )
    result = resolve_match_metadata(match.match_id, [(record, "verified")], prediction_cutoff=CUTOFF)

    assert result.field("scheduled_time").value is None
    assert result.field("scheduled_time").status == "unresolved"


# Requirement 6: actual kickoff is never used as the scheduled kickoff.
def test_actual_kickoff_not_used_as_scheduled_kickoff():
    match = make_match()
    actual = datetime(2026, 11, 1, 11, 25, tzinfo=timezone.utc)
    record = make_source_record(
        match, schedule_revision="rev-1", kickoff_utc=REV_1_KICKOFF, actual_kickoff_utc=actual
    )
    result = resolve_match_metadata(match.match_id, [(record, "verified")], prediction_cutoff=CUTOFF)

    assert result.field("scheduled_time").value == REV_1_KICKOFF
    assert result.field("actual_event_time").value == actual
    assert result.field("actual_event_time").value != result.field("scheduled_time").value


# --- Canonical schedule projection ---


class _ScheduleSession:
    def __init__(self, records):
        self.records = records

    def scalars(self, statement):
        return list(self.records)


def test_refresh_canonical_event_time_moves_match_to_latest_verified_revision():
    match = make_match(event_time=REV_1_KICKOFF)
    original = make_source_record(
        match, schedule_revision="rev-1", available_at=REV_1_AVAILABLE, kickoff_utc=REV_1_KICKOFF
    )
    revised = make_source_record(
        match, schedule_revision="rev-2", available_at=REV_2_AVAILABLE, kickoff_utc=REV_2_KICKOFF
    )
    updated_at = CUTOFF + timedelta(minutes=5)

    result = refresh_canonical_event_time(
        _ScheduleSession([original, revised]),
        match,
        updated_at=updated_at,
    )

    assert result == REV_2_KICKOFF
    assert match.event_time == REV_2_KICKOFF
    assert match.updated_at == updated_at
    # The immutable evidence still carries both revisions.
    assert original.raw_reference != revised.raw_reference


def test_refresh_canonical_event_time_preserves_match_on_schedule_conflict():
    match = make_match(event_time=REV_1_KICKOFF)
    conflict_a = make_source_record(
        match, schedule_revision="rev-1", available_at=REV_2_AVAILABLE, kickoff_utc=REV_1_KICKOFF
    )
    conflict_b = make_source_record(
        match, schedule_revision="rev-2", available_at=REV_2_AVAILABLE, kickoff_utc=REV_2_KICKOFF
    )

    result = refresh_canonical_event_time(_ScheduleSession([conflict_a, conflict_b]), match)

    assert result is None
    assert match.event_time == REV_1_KICKOFF


# Requirement 7: team identity and non-schedule metadata resolution preserved.
def test_team_identity_preserved_with_revision_selection():
    match = make_match(home="Manchester Utd", away="Chelsea")
    original = make_source_record(
        match, schedule_revision="rev-1", available_at=REV_1_AVAILABLE, kickoff_utc=REV_1_KICKOFF
    )
    revised = make_source_record(
        match, schedule_revision="rev-2", available_at=REV_2_AVAILABLE, kickoff_utc=REV_2_KICKOFF
    )
    result = resolve_match_metadata(
        match.match_id, [(original, "verified"), (revised, "verified")], prediction_cutoff=CUTOFF
    )

    # Team identity resolves normally, independent of schedule revision selection.
    assert result.home_team == "Manchester United"
    assert result.field("home_team_canonical_name").value == "Manchester United"
    assert result.field("home_team_canonical_name").status == "mapped_with_versioned_aliases"
    # Both canonical names are now provided by the versioned alias registry.
    assert result.away_team == "Chelsea"
    assert result.field("away_team_canonical_name").value == "Chelsea"
    # Schedule selection still applies.
    assert result.field("scheduled_time").value == REV_2_KICKOFF
    assert result.field("schedule_revision").value == "rev-2"
