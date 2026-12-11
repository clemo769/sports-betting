from datetime import datetime, timedelta, timezone
import json
import pytest
import pandas as pd

from src.db.as_of import AsOfSelectionService
from src.db.models import Match
from src.features import training_data as training_data_module
from src.features.training_data import build_as_of_training_dataset
from src.temporal import PredictionMode

from tests.test_as_of_feature_generation import (
    FakeAsOfRepository,
    NAMESPACE_URL,
    uuid5,
    make_match,
    make_source_record,
    make_observation,
)


def _build_service_with_targets(target_match, source_records_with_matches, observations_with_matches):
    service = AsOfSelectionService(
        FakeAsOfRepository(
            [target_match],
            source_records_with_matches,
            observations_with_matches,
        )
    )
    return service


def _add_target_label(target_match, source_rows, observations, label_cutoff):
    """Add a label source record and observation for the target match (like training_fixture does)."""
    # Create the source record
    label_source = make_source_record(
        target_match,
        available_at=label_cutoff - timedelta(hours=1),
        source_id="training-fixture:target-label",
        source_record_id=uuid5(NAMESPACE_URL, f"target-label:{target_match.match_id}"),
    )
    # The source record needs to be added to source_rows
    source_rows.append((label_source, target_match))

    # Create the observation
    label_observation = make_observation(
        target_match,
        label_source,
        2,
        1,
        observed_at=label_cutoff - timedelta(minutes=30),
    )
    label_observation.result_observation_id = uuid5(
        NAMESPACE_URL, f"target-label-observation:{target_match.match_id}"
    )
    # The observation needs to be added to observations
    observations.append((label_observation, target_match))


def _build_training_dataset(target_match, service, prediction_cutoff, label_cutoff):
    return build_as_of_training_dataset(
        [target_match],
        as_of_selector=service,
        prediction_cutoffs={str(target_match.match_id): prediction_cutoff},
        label_cutoff=label_cutoff,
        feature_version="elo-form-v1",
        schema_version="feature-schema-v1",
        feature_generation_version="test-build",
    )


def test_database_training_builder_forwards_market_and_handicap_line(monkeypatch, tmp_path):
    calls = {}
    target = object()

    class FakeSessionContext:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    class FakeEngine:
        def dispose(self):
            calls["disposed"] = True

    class FakeFactory:
        kw = {"bind": FakeEngine()}

        def __call__(self):
            return FakeSessionContext()

    class FakeMatchRepository:
        def __init__(self, _session):
            pass

        def list(self, **_kwargs):
            return [target]

    monkeypatch.setattr(training_data_module, "create_session_factory", lambda _url: FakeFactory())
    monkeypatch.setattr(training_data_module, "MatchRepository", FakeMatchRepository)
    monkeypatch.setattr(training_data_module, "AsOfSelectionRepository", lambda session: session)
    monkeypatch.setattr(training_data_module, "AsOfSelectionService", lambda repository: repository)
    monkeypatch.setattr(
        training_data_module,
        "build_as_of_training_dataset",
        lambda matches, **kwargs: calls.update(matches=matches, **kwargs) or pd.DataFrame({"market_key": [kwargs["market_key"]]}),
    )
    monkeypatch.setattr(training_data_module, "write_immutable_bytes", lambda *_args: None)

    dataset = training_data_module.build_as_of_training_dataset_from_database(
        tmp_path / "strict.parquet",
        prediction_cutoffs={"fixture": datetime(2026, 12, 1, tzinfo=timezone.utc)},
        label_cutoff=datetime(2026, 12, 2, tzinfo=timezone.utc),
        feature_version="elo-form-v1",
        schema_version="feature-schema-v1",
        feature_generation_version="test-build-v1",
        market_key="market_5_ah",
        handicap_line=0.5,
        database_url="unused-test-url",
    )

    assert dataset.loc[0, "market_key"] == "market_5_ah"
    assert calls["market_key"] == "market_5_ah"
    assert calls["handicap_line"] == 0.5
    assert calls["disposed"]


def test_target_metadata_can_be_resolved_retrospectively():
    """Test that target metadata can be resolved using the as_of selector (RETROSPECTIVE_RESEARCH mode)."""
    target_match = make_match("TeamA", "TeamB", datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc))
    target_match.match_id = uuid5(NAMESPACE_URL, "target-match-test")
    historical_match = make_match("TeamA", "TeamC", datetime(2024, 12, 2, 15, 0, tzinfo=timezone.utc))
    historical_match.match_id = uuid5(NAMESPACE_URL, "historical-match-test")

    # Target metadata needs a source record available BEFORE the prediction cutoff (but after event_time)
    target_source_record = make_source_record(
        target_match,
        available_at=datetime(2024, 12, 30, 10, 0, tzinfo=timezone.utc),
        source_id="training-fixture:target-schedule",
        source_record_id=uuid5(NAMESPACE_URL, "target-schedule-test"),
    )

    historical_source_record = make_source_record(
        historical_match,
        available_at=datetime(2024, 12, 15, 10, 0, tzinfo=timezone.utc),
        source_id="training-fixture:history-result",
        source_record_id=uuid5(NAMESPACE_URL, "history-result-test"),
    )

    historical_observation = make_observation(
        historical_match,
        historical_source_record,
        2,
        1,
    )
    historical_observation.result_observation_id = uuid5(
        NAMESPACE_URL, "history-observation-test"
    )

    all_source_rows = [(target_source_record, target_match), (historical_source_record, historical_match)]
    all_observation_rows = [(historical_observation, historical_match)]

    prediction_cutoff = datetime(2025, 1, 1, 14, 0, tzinfo=timezone.utc)
    label_cutoff = datetime(2025, 1, 1, 16, 0, tzinfo=timezone.utc)
    # The crucial part: the target match must also have label evidence (source record + observation)
    _add_target_label(target_match, all_source_rows, all_observation_rows, label_cutoff)

    service = _build_service_with_targets(target_match, all_source_rows, all_observation_rows)

    features = _build_training_dataset(target_match, service, prediction_cutoff, label_cutoff)

    assert len(features) == 1
    assert "label_value" in features.columns
    target_row = features.iloc[0]
    # label_value should be a binary integer (1 when home_goals + away_goals > 2)
    # Note: numpy int64 is returned, so convert to int for comparison
    assert int(target_row["label_value"]) in {0, 1}


def test_training_label_retains_schedule_revision_after_prediction_cutoff():
    target_event = datetime(2025, 1, 1, 11, 0, tzinfo=timezone.utc)
    revised_event = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    target_match = make_match("TeamA", "TeamB", target_event)
    target_match.match_id = uuid5(NAMESPACE_URL, "target-rescheduled-training-test")
    history = make_match("TeamA", "TeamC", datetime(2024, 12, 2, 15, 0, tzinfo=timezone.utc))
    history.match_id = uuid5(NAMESPACE_URL, "history-rescheduled-training-test")

    original_schedule = make_source_record(
        target_match,
        available_at=datetime(2024, 12, 30, 9, 0, tzinfo=timezone.utc),
        source_id="fixture:original-schedule",
        source_record_id=uuid5(NAMESPACE_URL, "original-schedule"),
    )
    revised_schedule = make_source_record(
        target_match,
        available_at=datetime(2025, 1, 1, 10, 30, tzinfo=timezone.utc),
        source_id="fixture:revised-schedule",
        source_record_id=uuid5(NAMESPACE_URL, "revised-schedule"),
    )
    for record, revision, kickoff in (
        (original_schedule, "snapshot-original", target_event),
        (revised_schedule, "snapshot-revised", revised_event),
    ):
        reference = json.loads(record.raw_reference)
        reference["source_row_evidence"]["schedule_enrichment"] = {
            "availability_status": "unknown",
            "content_hash": revision,
            "values": [{
                "revision": revision,
                "kickoff_utc": kickoff.isoformat(),
                "home_team": "TeamA",
                "away_team": "TeamB",
            }],
        }
        record.raw_reference = json.dumps(reference, sort_keys=True)

    history_source = make_source_record(
        history,
        available_at=datetime(2024, 12, 10, 12, 0, tzinfo=timezone.utc),
        source_id="fixture:history-rescheduled-training",
        source_record_id=uuid5(NAMESPACE_URL, "history-rescheduled-training"),
    )
    history_observation = make_observation(
        history,
        history_source,
        2,
        1,
        observed_at=datetime(2024, 12, 2, 18, 0, tzinfo=timezone.utc),
    )
    target_label_source = make_source_record(
        target_match,
        available_at=datetime(2025, 1, 1, 14, 0, tzinfo=timezone.utc),
        source_id="fixture:rescheduled-target-label",
        source_record_id=uuid5(NAMESPACE_URL, "rescheduled-target-label"),
    )
    target_label_observation = make_observation(
        target_match,
        target_label_source,
        2,
        1,
        observed_at=datetime(2025, 1, 1, 14, 30, tzinfo=timezone.utc),
    )
    sources = [
        (original_schedule, target_match),
        (revised_schedule, target_match),
        (history_source, history),
        (target_label_source, target_match),
    ]
    observations = [
        (history_observation, history),
        (target_label_observation, target_match),
    ]
    cutoff = datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc)
    label_cutoff = datetime(2025, 1, 1, 16, 0, tzinfo=timezone.utc)
    service = _build_service_with_targets(target_match, sources, observations)

    dataset = _build_training_dataset(target_match, service, cutoff, label_cutoff)

    assert len(dataset) == 1
    evidence = json.loads(dataset.iloc[0]["label_evidence_json"])
    assert evidence["scheduled_event_time_at_prediction_cutoff"] == target_event.isoformat()
    assert evidence["scheduled_event_time_at_label_cutoff"] == revised_event.isoformat()


def test_nan_values_for_home_goals_away_goals_in_target_row():
    """Verify target result fields (home_goals/away_goals) are excluded from feature matrix."""
    target_match = make_match("TeamA", "TeamB", datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc))
    target_match.match_id = uuid5(NAMESPACE_URL, "target-nan-test")
    historical_match = make_match("TeamA", "TeamC", datetime(2024, 12, 2, 15, 0, tzinfo=timezone.utc))
    historical_match.match_id = uuid5(NAMESPACE_URL, "historical-nan-test")

    target_source_record = make_source_record(
        target_match,
        available_at=datetime(2024, 12, 30, 10, 0, tzinfo=timezone.utc),
        source_id="training-fixture:target-schedule-nan",
        source_record_id=uuid5(NAMESPACE_URL, "target-schedule-nan-test"),
    )

    historical_source_record = make_source_record(
        historical_match,
        available_at=datetime(2024, 12, 15, 10, 0, tzinfo=timezone.utc),
        source_id="training-fixture:history-result-nan",
        source_record_id=uuid5(NAMESPACE_URL, "history-result-nan-test"),
    )

    historical_observation = make_observation(
        historical_match,
        historical_source_record,
        2,
        1,
    )
    historical_observation.result_observation_id = uuid5(
        NAMESPACE_URL, "history-observation-nan-test"
    )

    all_source_rows = [(target_source_record, target_match), (historical_source_record, historical_match)]
    all_observation_rows = [(historical_observation, historical_match)]

    prediction_cutoff = datetime(2025, 1, 1, 14, 0, tzinfo=timezone.utc)
    label_cutoff = datetime(2025, 1, 1, 16, 0, tzinfo=timezone.utc)
    _add_target_label(target_match, all_source_rows, all_observation_rows, label_cutoff)

    service = _build_service_with_targets(target_match, all_source_rows, all_observation_rows)

    features = _build_training_dataset(target_match, service, prediction_cutoff, label_cutoff)

    # Target result fields should NOT be in the feature columns
    assert "home_goals" not in features.columns
    assert "away_goals" not in features.columns
    # But the feature columns that DO exist should be present
    assert "home_elo" in features.columns
    assert "away_elo" in features.columns
    assert "home_form_last3" in features.columns
    assert "away_form_last3" in features.columns


def test_prior_match_results_excluded_when_source_not_available_at_prediction_cutoff():
    """Verify unavailable historical sources are excluded at prediction cutoff and recorded in excluded_source_records_json."""
    target_match = make_match("TeamA", "TeamB", datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc))
    target_match.match_id = uuid5(NAMESPACE_URL, "target-unavailable-history-test")
    historical_match = make_match("TeamA", "TeamC", datetime(2024, 12, 2, 15, 0, tzinfo=timezone.utc))
    historical_match.match_id = uuid5(NAMESPACE_URL, "historical-unavailable-history-test")

    target_source_record = make_source_record(
        target_match,
        available_at=datetime(2024, 12, 30, 10, 0, tzinfo=timezone.utc),
        source_id="training-fixture:target-schedule-unavailable-history",
        source_record_id=uuid5(NAMESPACE_URL, "target-schedule-unavailable-history-test"),
    )

    # Historical source record available AFTER prediction_cutoff (14:00) - should be excluded
    # Ensure it's a historical event (scheduled before target match)
    historical_match.event_time = datetime(2024, 12, 2, 15, 0, tzinfo=timezone.utc)
    historical_source_record = make_source_record(
        historical_match,
        available_at=datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc),  # after prediction_cutoff (14:00)
        source_id="training-fixture:history-result-unavailable-history",
        source_record_id=uuid5(NAMESPACE_URL, "history-result-unavailable-history-test"),
    )
    # Give it a verifiable logical ID so it doesn't get skipped by Revision resolution
    from tests.test_as_of_feature_generation import mark_unordered_logical_revision
    mark_unordered_logical_revision(historical_source_record, "logical-historical-1", "snap-hist-1")

    historical_observation = make_observation(
        historical_match,
        historical_source_record,
        2,
        1,
    )
    historical_observation.result_observation_id = uuid5(
        NAMESPACE_URL, "history-observation-unavailable-history-test"
    )

    # Also add a target label source that IS available AFTER scheduled event (e.g. 15:30)
    # but BEFORE label cutoff (16:00). It must NOT be available before prediction cutoff (14:00)
    # to test that build_as_of_training_dataset properly excludes it from features
    # but includes it in labels.
    target_label_source_record = make_source_record(
        target_match,
        available_at=datetime(2025, 1, 1, 15, 30, tzinfo=timezone.utc),  # after event (15:00), before label_cutoff (16:00)
        source_id="training-fixture:target-label-available",
        source_record_id=uuid5(NAMESPACE_URL, "target-label-available-test"),
    )
    target_label_observation = make_observation(
        target_match,
        target_label_source_record,
        2,
        1,
        observed_at=datetime(2025, 1, 1, 15, 45, tzinfo=timezone.utc),
    )
    target_label_observation.result_observation_id = uuid5(
        NAMESPACE_URL, "target-label-observation-available-test"
    )

    all_source_rows = [(target_source_record, target_match), (target_label_source_record, target_match), (historical_source_record, historical_match)]
    all_observation_rows = [(historical_observation, historical_match), (target_label_observation, target_match)]

    prediction_cutoff = datetime(2025, 1, 1, 14, 0, tzinfo=timezone.utc)
    label_cutoff = datetime(2025, 1, 1, 16, 0, tzinfo=timezone.utc)

    service = _build_service_with_targets(target_match, all_source_rows, all_observation_rows)

    features = _build_training_dataset(target_match, service, prediction_cutoff, label_cutoff)

    # Verify the historical source was excluded and recorded in excluded_source_records_json
    assert len(features) == 1
    target_row = features.iloc[0]

    # Check excluded_source_records_json contains the historical source record
    # It should ALSO contain the target label source record because it was available after prediction_cutoff (14:00)
    import json
    excluded_sources = json.loads(target_row["excluded_source_records_json"])
    assert len(excluded_sources) == 2

    # One is historical, one is target label
    source_record_ids = {s["source_record_id"] for s in excluded_sources}
    assert str(historical_source_record.source_record_id) in source_record_ids
    assert str(target_label_source_record.source_record_id) in source_record_ids

    for s in excluded_sources:
        assert s["reason"] == "source_available_after_cutoff"


def test_unknown_availability_status_properly_handled():
    """Confirm unknown availability status on target-label evidence at label_cutoff is rejected."""
    target_match = make_match("TeamA", "TeamB", datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc))
    target_match.match_id = uuid5(NAMESPACE_URL, "target-unknown-label-test")
    historical_match = make_match("TeamA", "TeamC", datetime(2024, 12, 2, 15, 0, tzinfo=timezone.utc))
    historical_match.match_id = uuid5(NAMESPACE_URL, "historical-unknown-label-test")

    target_source_record = make_source_record(
        target_match,
        available_at=datetime(2024, 12, 30, 10, 0, tzinfo=timezone.utc),
        source_id="training-fixture:target-schedule-unknown-label",
        source_record_id=uuid5(NAMESPACE_URL, "target-schedule-unknown-label-test"),
    )
    from tests.test_as_of_feature_generation import mark_unordered_logical_revision
    mark_unordered_logical_revision(target_source_record, "logical-target-1", "snap-target-1")

    # Target label source record with NO availability basis (which means unknown)
    target_label_source_record = make_source_record(
        target_match,
        available_at=datetime(2025, 1, 1, 15, 30, tzinfo=timezone.utc),
        basis=None,
        source_id="training-fixture:target-label-unknown",
        source_record_id=uuid5(NAMESPACE_URL, "target-label-unknown-test"),
    )
    mark_unordered_logical_revision(target_label_source_record, "logical-target-label-1", "snap-target-label-1")

    # We must also ensure the AS-OF selector sees this as "unknown" in the observation.
    # The validation logic in build_as_of_training_dataset checks observation.availability_status directly.
    target_label_observation = make_observation(
        target_match,
        target_label_source_record,
        2,
        1,
        observed_at=datetime(2025, 1, 1, 15, 45, tzinfo=timezone.utc),
    )
    target_label_observation.result_observation_id = uuid5(
        NAMESPACE_URL, "target-label-observation-unknown-test"
    )
    # Force the observation's availability_status to something that is NOT "verified"
    target_label_observation.availability_status = "unknown"

    # Historical source record available before prediction_cutoff - this should work
    historical_source_record = make_source_record(
        historical_match,
        available_at=datetime(2024, 12, 15, 10, 0, tzinfo=timezone.utc),
        source_id="training-fixture:history-result-unknown-label",
        source_record_id=uuid5(NAMESPACE_URL, "history-result-unknown-label-test"),
    )

    historical_observation = make_observation(
        historical_match,
        historical_source_record,
        2,
        1,
    )
    historical_observation.result_observation_id = uuid5(
        NAMESPACE_URL, "history-observation-unknown-label-test"
    )

    all_source_rows = [(target_source_record, target_match), (target_label_source_record, target_match), (historical_source_record, historical_match)]
    all_observation_rows = [(historical_observation, historical_match), (target_label_observation, target_match)]

    prediction_cutoff = datetime(2025, 1, 1, 14, 0, tzinfo=timezone.utc)
    label_cutoff = datetime(2025, 1, 1, 16, 0, tzinfo=timezone.utc)

    service = _build_service_with_targets(target_match, all_source_rows, all_observation_rows)

    # Should raise ValueError because target label observation has unknown availability status
    with pytest.raises(ValueError, match="retrospective_unknown_availability"):
        _build_training_dataset(target_match, service, prediction_cutoff, label_cutoff)


def test_strict_pre_match_rejects_target_result_without_retrospective_research():
    """Verify STRICT_PRE_MATCH mode rejects target result selection without RETROSPECTIVE_RESEARCH mode."""
    target_match = make_match("TeamA", "TeamB", datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc))
    target_match.match_id = uuid5(NAMESPACE_URL, "target-include-test")

    label_cutoff = datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc)

    service = _build_service_with_targets(target_match, [], [])

    with pytest.raises(ValueError, match="requires RETROSPECTIVE_RESEARCH mode"):
        service.select(
            target_match,
            prediction_cutoff=label_cutoff,
            prediction_mode=PredictionMode.STRICT_PRE_MATCH,
            include_target_result=True,
        )