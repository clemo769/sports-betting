"""Report settled metrics or persist strict online model evaluation evidence."""
import argparse
from datetime import datetime
import json
from uuid import UUID

from src.db.lifecycle import (
    PredictionEvaluationCriteria,
    evaluate_and_persist_market_predictions,
    evaluate_market_settlements,
)
from src.db.session import session_scope
from src.temporal import PREDICTION_MODE_VALUES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="Database URL; defaults to DATABASE_URL")
    parser.add_argument("--market-identity-sha256")
    parser.add_argument("--prediction-mode", choices=PREDICTION_MODE_VALUES)
    parser.add_argument("--model-id", type=UUID)
    parser.add_argument("--model-version")
    parser.add_argument("--period-start", help="Timezone-aware ISO-8601 event-time bound")
    parser.add_argument("--period-end", help="Timezone-aware ISO-8601 event-time bound")
    parser.add_argument("--criteria-version", default="online-settled-baseline-v1")
    parser.add_argument("--minimum-final-predictions", type=int, default=30)
    parser.add_argument("--bootstrap-repetitions", type=int, default=500)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()
    online_arguments = (args.model_id, args.model_version, args.period_start, args.period_end)
    if any(value is not None for value in online_arguments):
        if any(value is None for value in online_arguments) or not args.market_identity_sha256:
            parser.error("online evaluation requires model ID/version, market identity and both period bounds")
        try:
            period_start = datetime.fromisoformat(args.period_start.replace("Z", "+00:00"))
            period_end = datetime.fromisoformat(args.period_end.replace("Z", "+00:00"))
        except ValueError as exc:
            parser.error(f"invalid ISO-8601 period bound: {exc}")
        criteria = PredictionEvaluationCriteria(
            version=args.criteria_version,
            minimum_final_predictions=args.minimum_final_predictions,
            bootstrap_repetitions=args.bootstrap_repetitions,
            random_seed=args.random_seed,
        )
        with session_scope(args.database_url) as session:
            evaluation = evaluate_and_persist_market_predictions(
                session,
                model_id=args.model_id,
                model_version=args.model_version,
                market_identity_sha256=args.market_identity_sha256,
                prediction_mode=args.prediction_mode or "STRICT_PRE_MATCH",
                evaluation_period_start=period_start,
                evaluation_period_end=period_end,
                criteria=criteria,
            )
            print(json.dumps({
                "evaluation_id": str(evaluation.evaluation_id),
                "evaluation_sha256": evaluation.evaluation_sha256,
                "evaluation_status": evaluation.evaluation_status,
                "metrics": evaluation.metrics,
                "baseline_metrics": evaluation.baseline_metrics,
                "comparison": evaluation.comparison,
            }, sort_keys=True, indent=2, allow_nan=False))
        return
    if not args.market_identity_sha256 or not args.prediction_mode:
        parser.error("settlement reports require --market-identity-sha256 and --prediction-mode")
    with session_scope(args.database_url) as session:
        report = evaluate_market_settlements(
            session,
            market_identity_sha256=args.market_identity_sha256,
            prediction_mode=args.prediction_mode,
        )
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
