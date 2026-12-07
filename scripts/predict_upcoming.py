"""Generate strict predictions for upcoming fixtures using active models."""
import argparse
from datetime import datetime, timezone

from src.db.session import session_scope
from src.prediction_service import generate_upcoming_predictions
from src.qualification import QualificationCriteria


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="Database URL; defaults to DATABASE_URL")
    parser.add_argument("--criteria-version", required=True)
    parser.add_argument("--minimum-validation-examples", required=True, type=int)
    parser.add_argument("--maximum-validation-log-loss", required=True, type=float)
    parser.add_argument("--maximum-calibration-error", required=True, type=float)
    parser.add_argument("--minimum-feature-coverage", required=True, type=float)
    parser.add_argument("--minimum-source-coverage", required=True, type=float)
    parser.add_argument("--maximum-uncertainty", required=True, type=float)
    args = parser.parse_args()
    criteria = QualificationCriteria(
        version=args.criteria_version,
        minimum_validation_examples=args.minimum_validation_examples,
        maximum_validation_log_loss=args.maximum_validation_log_loss,
        maximum_calibration_error=args.maximum_calibration_error,
        minimum_feature_coverage=args.minimum_feature_coverage,
        minimum_source_coverage=args.minimum_source_coverage,
        maximum_uncertainty=args.maximum_uncertainty,
    )
    with session_scope(args.database_url) as session:
        outputs = generate_upcoming_predictions(
            session,
            criteria=criteria,
            predicted_at=datetime.now(timezone.utc),
        )
        print(f"fixtures={len(outputs)} attempts={sum(len(item.attempts) for item in outputs)}")


if __name__ == "__main__":
    main()