from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sys
from uuid import uuid4

import pandas as pd
import pytest

from scripts import persist_canonical_matches
from src.db.models import SourceRecord


SOURCE_SNAPSHOT_SHA256 = "a" * 64


class FakeSession:
    def __init__(self):
        self.added = []

    def add(self, entity):
        self.added.append(entity)

    def get(self, entity_type, entity_id):
        return None

    def flush(self):
        return None


def _run_persister(
    monkeypatch,
    tmp_path,
    *,
    match_id=None,
    existing_record=None,
    source_available_ts=None,
):
    match_id = match_id or uuid4()
    event_time = datetime(2024, 1, 1, 15, 0, tzinfo=timezone.utc)
    raw_reference = json.dumps({
        "source_snapshot_id": "fdco:test-snapshot",
        "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA256,
        "availability": {
            "status": "unknown",
            "available_at": None,
            "basis": None,
        },
    }, sort_keys=True)
    row = {
        "match_id": str(match_id),
        "league": "premier-league",
        "season": "2324",
        "match_date_utc": event_time.isoformat(),
        "source_event_ts": event_time.isoformat(),
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "home_goals": None,
        "away_goals": None,
        "source": "football-data.co.uk",
        "source_id": "fdco:test-row",
        "source_snapshot_id": "fdco:test-snapshot",
        "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA256,
        "source_available_ts": source_available_ts,
        "source_published_ts": None,
        "first_observed_at": None,
        "snapshot_available_at": None,
        "availability_basis": None,
        "source_available_ref": None,
        "raw_reference": raw_reference,
        "original_filename": "premier-league_2324.csv",
        "parser_version": "parse_fdco_csv_v2",
    }
    input_path = tmp_path / "matches.csv"
    pd.DataFrame([row]).to_csv(input_path, index=False)
    session = FakeSession()
    match = object()

    class FakeMatchRepository:
        def __init__(self, _session):
            pass

        def get(self, _match_id):
            return match

    class FakeSourceRecordRepository:
        def __init__(self, _session):
            pass

        def find_identity(self, _source, _stored_source_id, _revision):
            return existing_record

    @contextmanager
    def fake_session_scope(_database_url):
        yield session

    monkeypatch.setattr(persist_canonical_matches, "load_database_url", lambda: "unused")
    monkeypatch.setattr(persist_canonical_matches, "session_scope", fake_session_scope)
    monkeypatch.setattr(persist_canonical_matches, "MatchRepository", FakeMatchRepository)
    monkeypatch.setattr(
        persist_canonical_matches, "SourceRecordRepository", FakeSourceRecordRepository
    )
    monkeypatch.setattr(sys, "argv", ["persist_canonical_matches", "--input", str(input_path)])
    persist_canonical_matches.main()
    return session, row, match_id, event_time


def test_snapshot_hash_without_availability_does_not_create_timestamp(monkeypatch, tmp_path):
    session, row, _, _ = _run_persister(monkeypatch, tmp_path)

    source_record = next(item for item in session.added if isinstance(item, SourceRecord))
    assert source_record.source_available_ts is None
    assert source_record.source_published_ts is None
    assert source_record.first_observed_at is None
    assert source_record.snapshot_available_at is None
    assert source_record.availability_basis is None
    assert source_record.source_available_ref is None
    assert source_record.raw_reference == row["raw_reference"]


def test_existing_source_revision_and_unknown_availability_are_immutable(
    monkeypatch, tmp_path
):
    match_id = uuid4()
    event_time = datetime(2024, 1, 1, 15, 0, tzinfo=timezone.utc)
    raw_reference = json.dumps({
        "source_snapshot_id": "fdco:test-snapshot",
        "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA256,
        "availability": {"status": "unknown", "available_at": None, "basis": None},
    }, sort_keys=True)
    existing = SourceRecord(
        source_record_id=uuid4(),
        source="football-data.co.uk",
        source_id="fdco:test-row",
        source_revision=1,
        match_id=match_id,
        source_event_ts=event_time,
        source_available_ts=None,
        source_published_ts=None,
        first_observed_at=None,
        snapshot_available_at=None,
        availability_basis=None,
        source_available_ref=None,
        ingest_ts=datetime(2024, 1, 2, tzinfo=timezone.utc),
        raw_reference=raw_reference,
        original_filename="premier-league_2324.csv",
        parser_version="parse_fdco_csv_v2",
    )

    session, _, _, _ = _run_persister(
        monkeypatch, tmp_path, match_id=match_id, existing_record=existing
    )

    assert existing.source_available_ts is None
    assert existing.snapshot_available_at is None
    assert existing.availability_basis is None
    assert existing.raw_reference == raw_reference
    assert not any(isinstance(item, SourceRecord) for item in session.added)


def test_existing_source_revision_rejects_changed_availability(monkeypatch, tmp_path):
    match_id = uuid4()
    event_time = datetime(2024, 1, 1, 15, 0, tzinfo=timezone.utc)
    existing = SourceRecord(
        source_record_id=uuid4(),
        source="football-data.co.uk",
        source_id="fdco:test-row",
        source_revision=1,
        match_id=match_id,
        source_event_ts=event_time,
        source_available_ts=None,
        source_published_ts=None,
        first_observed_at=None,
        snapshot_available_at=None,
        availability_basis=None,
        source_available_ref=None,
        ingest_ts=datetime(2024, 1, 2, tzinfo=timezone.utc),
        raw_reference="unchanged",
        original_filename="premier-league_2324.csv",
        parser_version="parse_fdco_csv_v2",
    )

    with pytest.raises(ValueError, match="immutable"):
        _run_persister(
            monkeypatch,
            tmp_path,
            match_id=match_id,
            existing_record=existing,
            source_available_ts="2024-01-02T00:00:00Z",
        )
