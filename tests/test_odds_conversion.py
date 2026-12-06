from datetime import datetime, timezone
import json
import os
from pathlib import Path

from scripts.normalize_odds import extract_from_snapshot
from src.utils.odds import implied_prob, normalize_implied_probs


def test_implied_prob_valid():
    prob = implied_prob(2.0)
    assert prob is not None
    assert abs(prob - 0.5) < 1e-9


def test_implied_prob_invalid():
    assert implied_prob(0) is None
    assert implied_prob(-1) is None


def test_normalize_overround():
    probs: list[float | None] = [0.5, 0.4, None]
    norm = normalize_implied_probs(probs)
    assert abs(sum([p for p in norm if p is not None]) - 1.0) < 1e-9


def test_snapshot_timestamp_remains_naive_utc(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({"url": "fixture", "odds": [{"price": 2.0}]}), encoding="utf-8")
    os.utime(path, (1700000000, 1700000000))

    rows = extract_from_snapshot(path)

    assert rows[0]["timestamp"] == datetime.fromtimestamp(1700000000, timezone.utc).replace(
        tzinfo=None
    ).isoformat()
    assert rows[0]["price"] == 2.0
