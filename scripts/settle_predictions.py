"""Append settlement revisions for predictions from explicit result observations."""
import argparse
from uuid import UUID

from src.db.lifecycle import settle_predictions_for_observation
from src.db.session import session_scope


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="Database URL; defaults to DATABASE_URL")
    parser.add_argument(
        "--result-observation-id",
        action="append",
        required=True,
        type=UUID,
        help="Persisted result observation to settle against; may be repeated",
    )
    args = parser.parse_args()
    with session_scope(args.database_url) as session:
        settled = 0
        for observation_id in args.result_observation_id:
            settlements = settle_predictions_for_observation(
                session,
                result_observation_id=observation_id,
            )
            settled += len(settlements)
            print(f"result_observation_id={observation_id} settlements={len(settlements)}")
        print(f"total_settlements={settled}")


if __name__ == "__main__":
    main()
