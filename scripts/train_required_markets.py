"""Build, train and optionally register strict candidates for required markets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID, uuid4

from src.features.feature_builder import load_prediction_cutoffs
from src.features.training_data import build_as_of_training_dataset_from_database
from src.market_contracts import DATASET_MARKET_KEYS, REQUIRED_MARKETS
from src.models.train_baseline import train


REQUIRED_DATASET_MARKETS = (
    "market_1_ou_25",
    "market_2_1x2",
    "market_3_btts",
    "market_4_corners_ou_85",
    "market_5_corners_ou_95",
    "market_6_cards_unweighted_ou_35",
    "market_7_cards_weighted_ou_35",
)


def run_required_market_training(
    *,
    prediction_cutoffs: Mapping[Any, Any],
    label_cutoff: str,
    feature_version: str,
    schema_version: str,
    feature_generation_version: str,
    output_dir: Path,
    database_url: str | None = None,
    markets: tuple[str, ...] = REQUIRED_DATASET_MARKETS,
    register_model: bool = False,
    model_ids: Mapping[str, UUID] | None = None,
    model_version: str | None = None,
    random_seed: int = 20261109,
) -> dict[str, Any]:
    unknown = set(markets) - set(REQUIRED_DATASET_MARKETS)
    if unknown or not markets or len(markets) != len(set(markets)):
        raise ValueError(f"markets must be unique required market keys; invalid={sorted(unknown)}")
    if register_model:
        if not model_version or model_ids is None or set(markets) - set(model_ids):
            raise ValueError("registration requires model_version and a model ID for each selected market")

    report: dict[str, Any] = {
        "run_id": str(uuid4()),
        "prediction_mode": "STRICT_PRE_MATCH",
        "markets": {},
    }
    for market_key in markets:
        market_identity = REQUIRED_MARKETS[DATASET_MARKET_KEYS[market_key]].identity_sha256
        market_dir = output_dir / market_key
        dataset_path = market_dir / "strict-training.parquet"
        try:
            dataset = build_as_of_training_dataset_from_database(
                dataset_path,
                prediction_cutoffs=prediction_cutoffs,
                label_cutoff=label_cutoff,
                feature_version=feature_version,
                schema_version=schema_version,
                feature_generation_version=feature_generation_version,
                market_key=market_key,
                database_url=database_url,
            )
            if dataset.empty:
                raise ValueError("no strict-eligible training rows were produced")
            result = train(
                dataset_path,
                None,
                market_dir / "model",
                register_model=register_model,
                database_url=database_url,
                model_id=model_ids[market_key] if register_model and model_ids else None,
                model_version=model_version,
                feature_version=feature_version if register_model else None,
                random_seed=random_seed,
            )
            report["markets"][market_key] = {
                "status": "registered" if result["registered"] else "trained_unregistered",
                "market_identity_sha256": market_identity,
                "example_count": len(dataset),
                "dataset_sha256": result["dataset_sha256"],
                "artifact_content_hash": result["artifact_content_hash"],
                "training_run_id": str(result["training_run_id"]),
                "evaluation_metrics": result["evaluation_metrics"],
            }
        except Exception as error:
            report["markets"][market_key] = {
                "status": "ineligible_or_failed",
                "market_identity_sha256": market_identity,
                "error_type": type(error).__name__,
                "error": str(error),
            }
    report["summary"] = {
        "registered": sum(item["status"] == "registered" for item in report["markets"].values()),
        "trained_unregistered": sum(item["status"] == "trained_unregistered" for item in report["markets"].values()),
        "ineligible_or_failed": sum(item["status"] == "ineligible_or_failed" for item in report["markets"].values()),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-cutoffs", required=True, type=Path)
    parser.add_argument("--label-cutoff", required=True)
    parser.add_argument("--feature-version", required=True)
    parser.add_argument("--schema-version", required=True)
    parser.add_argument("--feature-generation-version", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/strict_market_runs"))
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--markets", nargs="+", choices=REQUIRED_DATASET_MARKETS, default=list(REQUIRED_DATASET_MARKETS))
    parser.add_argument("--register-model", action="store_true")
    parser.add_argument("--model-id-map", type=Path)
    parser.add_argument("--model-version")
    parser.add_argument("--random-seed", type=int, default=20261109)
    args = parser.parse_args()

    model_ids = None
    if args.model_id_map is not None:
        raw_mapping = json.loads(args.model_id_map.read_text(encoding="utf-8"))
        if not isinstance(raw_mapping, dict):
            parser.error("--model-id-map must be a JSON object mapping market keys to UUIDs")
        try:
            model_ids = {key: UUID(value) for key, value in raw_mapping.items()}
        except (TypeError, ValueError):
            parser.error("--model-id-map values must be UUID strings")
    if args.register_model and (model_ids is None or not args.model_version):
        parser.error("--register-model requires --model-id-map and --model-version")

    report = run_required_market_training(
        prediction_cutoffs=load_prediction_cutoffs(args.prediction_cutoffs),
        label_cutoff=args.label_cutoff,
        feature_version=args.feature_version,
        schema_version=args.schema_version,
        feature_generation_version=args.feature_generation_version,
        output_dir=args.output_dir,
        database_url=args.database_url,
        markets=tuple(args.markets),
        register_model=args.register_model,
        model_ids=model_ids,
        model_version=args.model_version,
        random_seed=args.random_seed,
    )
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    if report["summary"]["ineligible_or_failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
