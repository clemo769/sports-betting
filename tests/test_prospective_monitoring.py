import json

from scripts.report_prospective_health import (
    _load_previous_health,
    compare_prospective_reports,
)


def _report(
    *,
    generated_at: str,
    rows: int,
    snapshots: int,
    exclusions: dict[str, int],
    dataset_sha256: str | None = "a" * 64,
) -> dict:
    return {
        "source_health": {"generated_at": generated_at},
        "evidence_readiness": {
            "match_count": 10,
            "aggregate": {
                "total_fixtures_observed": 10,
                "upcoming_fixtures": 3,
                "completed_fixtures": 6,
                "cancelled_fixtures": 1,
                "valid_pre_match_snapshots": snapshots,
                "stale_snapshots": 0,
                "fixtures_with_verified_final_results": 6,
                "paired_snapshot_result_fixtures": rows,
                "persisted_strict_training_rows": rows,
                "valid_market_datasets": 1,
                "total_exclusions": sum(exclusions.values()),
            },
            "markets": {
                "market_1_ou_25": {
                    "persisted_strict_training_examples": rows,
                    "valid_pre_match_snapshots": snapshots,
                    "fixtures_with_verified_final_results": 6,
                    "paired_snapshot_result_fixtures": rows,
                    "excluded_rows": sum(exclusions.values()),
                    "conflicting_final_results": 0,
                    "exclusion_reasons": exclusions,
                    "dataset_artifact_sha256": dataset_sha256,
                }
            },
        },
    }


def test_growth_report_computes_deltas_from_prior_report():
    previous = _report(
        generated_at="2026-12-01T00:00:00+00:00",
        rows=2,
        snapshots=2,
        exclusions={"no_verified_final_result": 1},
    )
    current = _report(
        generated_at="2026-12-02T00:00:00+00:00",
        rows=5,
        snapshots=3,
        exclusions={
            "no_verified_final_result": 2,
            "missing_required_features": 1,
        },
        dataset_sha256="b" * 64,
    )

    growth = compare_prospective_reports(current, previous)

    assert growth["previous_available"] is True
    assert growth["current_generated_at"] == "2026-12-02T00:00:00+00:00"
    assert growth["aggregate"]["persisted_strict_training_rows"]["delta"] == 3
    assert growth["markets"]["market_1_ou_25"]["persisted_strict_training_rows"]["delta"] == 3
    assert growth["markets"]["market_1_ou_25"]["exclusions"]["no_verified_final_result"]["delta"] == 1
    assert growth["markets"]["market_1_ou_25"]["exclusions"]["missing_required_features"] == {
        "current": 1,
        "previous": 0,
        "delta": 1,
    }
    assert growth["markets"]["market_1_ou_25"]["dataset_sha256"]["changed"] is True


def test_growth_report_does_not_fabricate_previous_values_without_history():
    current = _report(
        generated_at="2026-12-02T00:00:00+00:00",
        rows=5,
        snapshots=3,
        exclusions={"no_verified_final_result": 2},
    )

    growth = compare_prospective_reports(current, None)

    assert growth["previous_available"] is False
    assert growth["previous_generated_at"] is None
    assert growth["aggregate"]["persisted_strict_training_rows"] == {
        "current": 5,
        "previous": None,
        "delta": None,
    }
    assert all(
        value["previous"] is None and value["delta"] is None
        for value in growth["markets"]["market_1_ou_25"]["exclusions"].values()
    )


def test_history_loader_prefers_latest_and_ignores_corrupt_reports(tmp_path):
    expected = _report(
        generated_at="2026-12-02T00:00:00+00:00",
        rows=5,
        snapshots=3,
        exclusions={},
    )
    (tmp_path / "prospective-health-20261201T000000000000Z.json").write_text(
        json.dumps({"old": True}), encoding="utf-8"
    )
    (tmp_path / "latest.json").write_text(json.dumps(expected), encoding="utf-8")

    assert _load_previous_health(tmp_path) == expected

    (tmp_path / "latest.json").write_text("{not-json", encoding="utf-8")
    assert _load_previous_health(tmp_path) == {"old": True}
