"""Report market-scoped metrics for the latest persisted settlement revisions."""
import argparse
import json

from src.db.lifecycle import evaluate_market_settlements
from src.db.session import session_scope
from src.temporal import PREDICTION_MODE_VALUES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="Database URL; defaults to DATABASE_URL")
    parser.add_argument("--market-identity-sha256", required=True)
    parser.add_argument("--prediction-mode", required=True, choices=PREDICTION_MODE_VALUES)
    args = parser.parse_args()
    with session_scope(args.database_url) as session:
        report = evaluate_market_settlements(
            session,
            market_identity_sha256=args.market_identity_sha256,
            prediction_mode=args.prediction_mode,
        )
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
