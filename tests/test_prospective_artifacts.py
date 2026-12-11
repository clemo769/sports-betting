from datetime import datetime, timedelta, timezone
import json
from uuid import uuid4

import pandas as pd
import pytest

from scripts.report_prospective_health import (
    _persisted_market_dataset,
    _snapshot_lifecycle,
)
from src.db.models import FeatureSet, Match
from src.features.prospective_training import (
    TRAINING_FEATURE_COLUMNS,
    _reason_code,
    build_market_dataset_from_snapshots,
    canonical_dataset_sha256,
    persist_market_dataset,
    select_prematch_snapshot,
    verify_market_dataset_manifest,
)


KICKOFF = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
CUTOFF = KICKOFF - timedelta(minutes=1)


def _match(*, event_time=KICKOFF) -> Match:
    return Match(
        match_id=uuid4(),
        sport="football",
        league="premier-league",
        season="2627",
        home_team="Arsenal",
        away_team="Chelsea",
        event_time=event_time,
        status="scheduled",
    )


def _snapshot(
    match: Match,
    *,
    created_at: datetime,
    cutoff: datetime = CUTOFF,
    scheduled: datetime = KICKOFF,
    prediction_mode: str = "STRICT_PRE_MATCH",
    features: dict[str, float | None] | None = None,
) -> FeatureSet:
    return FeatureSet(
        feature_set_id=uuid4(),
        match_id=match.match_id,
        prediction_cutoff=cutoff,
        feature_version="strict-prematch-base-features-v1",
        feature_generation_version="strict-prematch-snapshot-h5-v1",
        schema_version="features-v1",
        source_data_reference={
            "prediction_mode": prediction_mode,
            "prediction_cutoff": cutoff.isoformat(),
            "scheduled_event_time_at_cutoff": scheduled.isoformat(),
            "snapshot_id": str(uuid4()),
            "source_record_ids": [],
            "result_observation_ids": [],
        },
        feature_payload={
            "features": features
            if features is not None
            else {name: 1500.0 for name in TRAINING_FEATURE_COLUMNS}
        },
        prediction_mode=prediction_mode,
        scheduled_event_time_at_cutoff=scheduled,
        created_at=created_at,
    )


class _NoSourceSession:
    def scalars(self, statement):
        return []


def test_select_prematch_snapshot_uses_latest_valid_revision_and_rejects_cutoff_violations():
    match = _match()
    superseded = _snapshot(
        match,
        created_at=KICKOFF - timedelta(hours=4),
        cutoff=KICKOFF - timedelta(hours=3, minutes=1),
        scheduled=KICKOFF - timedelta(hours=3),
    )
    older_valid = _snapshot(
        match,
        created_at=KICKOFF - timedelta(hours=2),
        cutoff=KICKOFF - timedelta(hours=1, minutes=1),
    )
    created_after_cutoff = _snapshot(
        match,
        created_at=CUTOFF,
    )
    latest_valid = _snapshot(
        match,
        created_at=KICKOFF - timedelta(minutes=20),
    )

    selected, reason = select_prematch_snapshot(
        [superseded, older_valid, created_after_cutoff, latest_valid],
        match,
    )

    assert reason is None
    assert selected is latest_valid


def test_select_prematch_snapshot_reports_schedule_supersession():
    match = _match(event_time=KICKOFF + timedelta(hours=1))
    selected, reason = select_prematch_snapshot(
        [_snapshot(match, created_at=KICKOFF - timedelta(hours=2))],
        match,
    )

    assert selected is None
    assert reason == "snapshot_schedule_superseded"


def test_snapshot_lifecycle_counts_invalid_superseded_and_valid_snapshots():
    match = _match()
    valid = _snapshot(match, created_at=KICKOFF - timedelta(minutes=30))
    superseded = _snapshot(
        match,
        created_at=KICKOFF - timedelta(hours=2),
        cutoff=KICKOFF - timedelta(hours=1, minutes=1),
        scheduled=KICKOFF - timedelta(hours=1),
    )
    after_cutoff = _snapshot(match, created_at=CUTOFF + timedelta(seconds=1))
    bad_payload = _snapshot(
        match,
        created_at=KICKOFF - timedelta(minutes=10),
        features={name: None for name in TRAINING_FEATURE_COLUMNS},
    )

    lifecycle = _snapshot_lifecycle(
        _NoSourceSession(),
        matches=[match, _match()],
        snapshots_by_match={match.match_id: [valid, superseded, after_cutoff, bad_payload]},
    )

    counts = lifecycle["counts"]
    assert counts["strict_snapshot_count"] == 4
    assert counts["valid_pre_match_snapshot_count"] == 1
    assert counts["snapshot_schedule_superseded"] == 1
    assert counts["snapshot_cutoff_violation"] == 1
    assert counts["snapshot_invalid_payload"] == 1
    assert counts["matches_with_valid_snapshot"] == 1
    assert counts["matches_without_valid_snapshot"] == 1


def _rows() -> pd.DataFrame:
    records = []
    for index in range(3):
        records.append({
            "training_example_sha256": f"{index + 1:x}" * 64,
            "match_id": str(uuid4()),
            "market_identity_sha256": "a" * 64,
            "feature_version": "strict-prematch-base-features-v1",
            "schema_version": "features-v1",
            "feature_generation_version": "strict-prematch-snapshot-h5-v1",
            "prediction_cutoff": CUTOFF.isoformat(),
            "scheduled_event_time": KICKOFF.isoformat(),
            "label_cutoff": (KICKOFF + timedelta(days=1)).isoformat(),
            "label_value": index % 2,
            "source_record_ids_json": json.dumps([str(uuid4())]),
            "result_observation_ids_json": json.dumps([str(uuid4())]),
            **{name: 1500.0 + index for name in TRAINING_FEATURE_COLUMNS},
        })
    return pd.DataFrame(records)


def test_persist_market_dataset_creates_verifiable_immutable_artifact(tmp_path):
    rows = _rows()
    manifest = persist_market_dataset(
        rows,
        market_key="market_1_ou_25",
        league="premier-league",
        season="2627",
        output_dir=tmp_path,
    )

    verification = verify_market_dataset_manifest(
        tmp_path / "market_1_ou_25" / "manifest.json",
        market_key="market_1_ou_25",
        league="premier-league",
        season="2627",
    )

    assert manifest["status"] == "persisted"
    assert manifest["row_count"] == 3
    assert verification["valid"] is True
    assert verification["row_count"] == 3
    assert verification["dataset_sha256"] == canonical_dataset_sha256(rows)
    assert (tmp_path / "market_1_ou_25" / manifest["artifact"]).exists()


def test_dataset_identity_is_order_independent_and_day_filename_is_content_addressed(tmp_path):
    rows = _rows()
    reversed_rows = rows.iloc[::-1].reset_index(drop=True)

    assert canonical_dataset_sha256(rows) == canonical_dataset_sha256(reversed_rows)
    first = persist_market_dataset(
        rows, market_key="market_1_ou_25", league="premier-league", season="2627", output_dir=tmp_path
    )
    second = persist_market_dataset(
        reversed_rows,
        market_key="market_1_ou_25",
        league="premier-league",
        season="2627",
        output_dir=tmp_path,
    )

    assert first["artifact"] == second["artifact"]
    assert first["dataset_sha256"] == second["dataset_sha256"]


def test_verify_market_dataset_rejects_tampered_artifact(tmp_path):
    manifest = persist_market_dataset(
        _rows(),
        market_key="market_1_ou_25",
        league="premier-league",
        season="2627",
        output_dir=tmp_path,
    )
    artifact = tmp_path / "market_1_ou_25" / manifest["artifact"]
    artifact.write_bytes(artifact.read_bytes() + b"tampered")

    verification = verify_market_dataset_manifest(
        tmp_path / "market_1_ou_25" / "manifest.json"
    )

    assert verification["valid"] is False
    assert "hash mismatch" in verification["reason"]


def test_empty_dataset_is_persisted_as_a_verifiable_empty_manifest(tmp_path):
    empty = pd.DataFrame(columns=["training_example_sha256", *TRAINING_FEATURE_COLUMNS])
    manifest = persist_market_dataset(
        empty,
        market_key="market_2_1x2",
        league="premier-league",
        season="2627",
        output_dir=tmp_path,
    )

    verification = verify_market_dataset_manifest(
        tmp_path / "market_2_1x2" / "manifest.json",
        market_key="market_2_1x2",
    )

    assert manifest["status"] == "empty"
    assert manifest["artifact"] is None
    assert verification["valid"] is True
    assert verification["row_count"] == 0


def test_health_reads_readiness_from_verified_persisted_manifest(tmp_path):
    persist_market_dataset(
        _rows(),
        market_key="market_1_ou_25",
        league="premier-league",
        season="2627",
        output_dir=tmp_path,
    )

    persisted = _persisted_market_dataset(
        tmp_path,
        market_key="market_1_ou_25",
        league="premier-league",
        season_code="2627",
    )

    assert persisted["valid"] is True
    assert persisted["status"] == "persisted"
    assert persisted["row_count"] == 3
    assert persisted["manifest"]["market_key"] == "market_1_ou_25"


def test_health_marks_invalid_or_missing_artifacts_as_not_ready(tmp_path):
    missing = _persisted_market_dataset(
        tmp_path,
        market_key="market_1_ou_25",
        league="premier-league",
        season_code="2627",
    )

    persist_market_dataset(
        _rows(),
        market_key="market_1_ou_25",
        league="premier-league",
        season="2627",
        output_dir=tmp_path,
    )
    manifest_path = tmp_path / "market_1_ou_25" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["row_count"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    tampered = _persisted_market_dataset(
        tmp_path,
        market_key="market_1_ou_25",
        league="premier-league",
        season_code="2627",
    )

    assert missing["valid"] is False
    assert missing["status"] == "invalid"
    assert tampered["valid"] is False
    assert tampered["status"] == "invalid"


def test_select_prematch_snapshot_rejects_non_strict_mode():
    match = _match()
    retrospective = _snapshot(
        match,
        created_at=KICKOFF - timedelta(minutes=30),
        prediction_mode="RETROSPECTIVE_RESEARCH",
    )

    selected, reason = select_prematch_snapshot([retrospective], match)

    assert selected is None
    assert reason == "no_pre_kickoff_feature_snapshot"


def test_reason_code_distinguishes_feature_failures_from_other_value_errors():
    assert _reason_code(ValueError("feature set x is missing features: home_elo")) == (
        "missing_required_features"
    )
    assert _reason_code(ValueError("feature row x lacks source evidence")) == (
        "feature_payload_invalid"
    )


class _CancelledMatchSession:
    def __init__(self, match):
        self.match = match

    def scalars(self, statement):
        return [self.match] if "from match" in str(statement).casefold() else []


def test_cancelled_fixture_is_explicitly_excluded_from_market_datasets(monkeypatch):
    match = _match()
    match.status = "cancelled"
    snapshot = _snapshot(match, created_at=KICKOFF - timedelta(minutes=30))
    monkeypatch.setattr(
        "src.features.prospective_training.load_strict_snapshots",
        lambda *args, **kwargs: {match.match_id: [snapshot]},
    )

    report = build_market_dataset_from_snapshots(
        _CancelledMatchSession(match),
        league="premier-league",
        season_code="2627",
        market_key="market_1_ou_25",
        label_cutoff=KICKOFF + timedelta(days=1),
    )

    assert report["eligible_training_examples"] == 0
    assert report["exclusions"] == {"fixture_cancelled": 1}
