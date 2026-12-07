from src.db.lifecycle import evaluate_prediction_rows
from src.market_contracts import get_market_contract


def test_evaluation_uses_final_settlements_and_market_class_order():
    contract = get_market_contract("market_2_1x2")
    class_order = contract.label_classes
    rows = [
        {
            "prediction_mode": "STRICT_PRE_MATCH",
            "settlement_status": "final",
            "outcome": "home",
            "probabilities": {"home": 0.8, "draw": 0.1, "away": 0.1},
        },
        {
            "prediction_mode": "STRICT_PRE_MATCH",
            "settlement_status": "pending",
            "outcome": "away",
            "probabilities": {"home": 0.1, "draw": 0.1, "away": 0.8},
        },
    ]

    metrics = evaluate_prediction_rows(
        rows,
        class_order=class_order,
        prediction_mode="STRICT_PRE_MATCH",
        abstention_attempts=1,
        unevaluated_attempts=1,
    )

    assert metrics["sample_count"] == 1
    assert metrics["accuracy"] == 1.0
    assert metrics["abstention_count"] == 1
    assert metrics["coverage"] == 1 / 3
    assert metrics["unevaluated_count"] == 1


def test_asian_handicap_push_is_a_settled_probability_class():
    contract = get_market_contract("market_5_ah", handicap_line=0.0)
    probabilities = {
        outcome: 0.8 if outcome == "push" else 0.1
        for outcome in contract.label_classes
    }
    result = {
        "prediction_mode": "STRICT_PRE_MATCH",
        "settlement_status": "final",
        "outcome": "push",
        "probabilities": probabilities,
    }

    metrics = evaluate_prediction_rows(
        [result],
        class_order=contract.label_classes,
        prediction_mode="STRICT_PRE_MATCH",
    )

    assert metrics["sample_count"] == 1
    assert metrics["accuracy"] == 1.0
