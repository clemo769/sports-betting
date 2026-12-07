"""Persist a versioned promotion decision for one registered model evaluation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import UUID, uuid4

from src.db.lifecycle import PROMOTION_CRITERIA_VERSION, persist_model_promotion_decision
from src.db.models import ModelEvaluation, ModelVersion, PredictionEvaluation
from src.db.session import session_scope
from src.source_evidence import is_evidence_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="Database URL; defaults to DATABASE_URL")
    parser.add_argument("--model-id", required=True, type=UUID)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--training-evaluation-id", "--evaluation-id", required=True, dest="training_evaluation_id", type=UUID)
    parser.add_argument("--prediction-evaluation-id", type=UUID)
    parser.add_argument("--decision", required=True, choices=("promoted", "rejected", "deferred"))
    parser.add_argument("--reason", required=True)
    parser.add_argument("--activated-by")
    parser.add_argument("--evidence-json", type=Path)
    args = parser.parse_args()
    if args.decision == "promoted" and args.prediction_evaluation_id is None:
        parser.error("promoted decisions require --prediction-evaluation-id")
    operator_evidence = {}
    if args.evidence_json is not None:
        operator_evidence = json.loads(args.evidence_json.read_text(encoding="utf-8"))
        if not is_evidence_dict(operator_evidence):
            parser.error("--evidence-json must contain a JSON object")
    with session_scope(args.database_url) as session:
        model = session.get(ModelVersion, (args.model_id, args.model_version))
        evaluation = session.get(ModelEvaluation, args.training_evaluation_id)
        prediction_evaluation = (
            session.get(PredictionEvaluation, args.prediction_evaluation_id)
            if args.prediction_evaluation_id else None
        )
        if model is None or evaluation is None:
            raise ValueError("registered model version and evaluation must exist")
        if args.prediction_evaluation_id and prediction_evaluation is None:
            raise ValueError("prediction evaluation must exist")
        decision, active = persist_model_promotion_decision(
            session,
            decision_id=uuid4(),
            model_id=args.model_id,
            model_version=args.model_version,
            evaluation_id=args.training_evaluation_id,
            prediction_evaluation_id=args.prediction_evaluation_id,
            decision=args.decision,
            criteria_version=PROMOTION_CRITERIA_VERSION,
            decided_at=datetime.now(timezone.utc),
            reason=args.reason,
            evidence=operator_evidence,
            activated_by=args.activated_by,
        )
        print(json.dumps({
            "decision_id": str(decision.decision_id),
            "decision": decision.decision,
            "criteria_version": decision.criteria_version,
            "prediction_evaluation_id": str(decision.prediction_evaluation_id) if decision.prediction_evaluation_id else None,
            "active_model_version": active.model_version if active else None,
        }, sort_keys=True))


if __name__ == "__main__":
    main()