"""Train reproducible XGBoost runs from strict evidence-aware datasets."""
import hashlib
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import re
import pandas as pd
import xgboost as xgb
from pathlib import Path
import logging
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID, uuid4
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

from src.db.ingestion import (
    persist_model_evaluation,
    persist_model_version,
    persist_training_run,
)
from src.db.session import session_scope
from src.models.artifact_storage import (
    read_verified_bytes,
    sha256_bytes,
    sha256_file,
    write_immutable_bytes,
)
from src.features.training_data import (
    TRAINING_DATA_CONTRACT_VERSION,
    TRAINING_FEATURE_COLUMNS,
    validate_training_dataset,
)
from src.models.training_configuration import (
    TRAINING_CONFIGURATION_VERSION,
    TrainingConfiguration,
    collect_code_revision,
    collect_runtime_versions,
)
from src.source_evidence import is_evidence_dict


def prepare_training_data(
    features_path: Path,
    labels_path: Path | None = None,
    *,
    legacy_exploratory: bool = False,
):
    """Load a strict evidence-aware artifact or explicitly requested legacy data."""
    return _load_training_data(
        features_path,
        labels_path,
        legacy_exploratory=legacy_exploratory,
    )[0]


def load_strict_training_dataset(features_path: Path) -> tuple[pd.DataFrame, str, bytes]:
    """Hash the exact Parquet bytes before parsing and return that consumed snapshot."""
    content = read_verified_bytes(features_path)
    content_hash = sha256_bytes(content)
    dataset = validate_training_dataset(pd.read_parquet(BytesIO(content)))
    return dataset, content_hash, content


def verify_strict_training_dataset(features_path: Path, expected_sha256: str) -> None:
    """Detect source-file replacement after strict training consumed its byte snapshot."""
    if sha256_file(features_path) != expected_sha256:
        raise ValueError("training dataset changed after it was consumed")


def _model_output_paths(
    out_dir: Path,
    *,
    training_run_id: UUID,
    legacy_exploratory: bool,
    register_model: bool,
    model_id: UUID | None,
    model_version: str | None,
) -> tuple[Path, Path]:
    run_directory = out_dir / "runs" / str(training_run_id)
    if legacy_exploratory:
        return run_directory / "legacy-exploratory-model.json", run_directory
    if not register_model:
        return run_directory / "model.json", run_directory
    safe_version = re.sub(r"[^A-Za-z0-9._-]+", "_", model_version or "")
    if safe_version in {"", ".", ".."}:
        raise ValueError("model_version cannot form an artifact directory")
    version_digest = hashlib.sha256(f"{model_id}:{model_version}".encode("utf-8")).hexdigest()[:12]
    model_path = (
        out_dir
        / "artifacts"
        / str(model_id)
        / f"{safe_version}-{version_digest}"
        / "model.json"
    )
    return model_path, run_directory


def _local_artifact_uri(path: Path) -> str:
    repository_root = Path(__file__).parents[2].resolve()
    try:
        relative_path = path.resolve().relative_to(repository_root)
    except ValueError:
        raise ValueError("registered artifacts must be stored within the repository artifact root") from None
    return f"local://{relative_path.as_posix()}"


def chronological_split_indices(dataset: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Return chronological ranges without splitting an identical event-time group."""
    count = len(dataset)
    if count < 3:
        raise ValueError("training requires at least three examples for train/validation/test splits")
    event_times = pd.to_datetime(dataset["match_date_utc"], utc=True, errors="coerce")
    if event_times.isna().any():
        raise ValueError("chronological training splits require valid match event times")
    group_starts = [0]
    group_starts.extend(
        index
        for index in range(1, count)
        if event_times.iloc[index] != event_times.iloc[index - 1]
    )
    if len(group_starts) < 3:
        raise ValueError("training requires at least three distinct event-time groups")
    train_candidates = group_starts[1:-1]
    train_end = min(train_candidates, key=lambda value: (abs(value / count - 0.70), value))
    validation_candidates = [value for value in group_starts if train_end < value < count]
    validation_end = min(
        validation_candidates,
        key=lambda value: (abs(value / count - 0.85), value),
    )
    return {
        "train": (0, train_end),
        "validation": (train_end, validation_end),
        "test": (validation_end, count),
    }


def _split_boundary(dataset: pd.DataFrame, start: int, end: int) -> dict[str, object]:
    segment = dataset.iloc[start:end]
    event_times = pd.to_datetime(segment["match_date_utc"], utc=True)
    return {
        "count": len(segment),
        "first_match_id": str(segment.iloc[0]["match_id"]),
        "last_match_id": str(segment.iloc[-1]["match_id"]),
        "first_event_time": event_times.iloc[0].isoformat(),
        "last_event_time": event_times.iloc[-1].isoformat(),
    }


def _fit_and_evaluate(
    dataset: pd.DataFrame,
    split_indices: dict[str, tuple[int, int]],
    *,
    parameters: dict[str, Any],
    feature_names: tuple[str, ...],
    num_boost_round: int = 100,
    early_stopping_rounds: int = 10,
):
    train_start, train_end = split_indices["train"]
    validation_start, validation_end = split_indices["validation"]
    test_start, test_end = split_indices["test"]
    if train_start != 0 or train_end != validation_start or validation_end != test_start:
        raise ValueError("chronological split ranges must be contiguous and ordered")

    def matrix_for(segment: pd.DataFrame) -> xgb.DMatrix:
        values = segment.loc[:, list(feature_names)].apply(pd.to_numeric, errors="raise").fillna(0)
        return xgb.DMatrix(
            values,
            label=segment["label_value"].astype(int),
            feature_names=list(feature_names),
        )

    training_matrix = matrix_for(dataset.iloc[train_start:train_end])
    validation_matrix = matrix_for(dataset.iloc[validation_start:validation_end])
    test_matrix = matrix_for(dataset.iloc[test_start:test_end])
    booster = xgb.train(
        parameters,
        training_matrix,
        num_boost_round=num_boost_round,
        evals=[(validation_matrix, "validation")],
        early_stopping_rounds=early_stopping_rounds,
    )
    best_iteration = getattr(booster, "best_iteration", None)
    iteration_range = (0, best_iteration + 1) if best_iteration is not None else (0, 0)
    test_labels = dataset.iloc[test_start:test_end]["label_value"].astype(int).reset_index(drop=True)
    test_probabilities = booster.predict(test_matrix, iteration_range=iteration_range)
    metrics: dict[str, float | None] = {
        "log_loss": float(log_loss(test_labels, test_probabilities)),
        "brier_score": float(brier_score_loss(test_labels, test_probabilities)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(test_labels, test_probabilities))
    except ValueError:
        metrics["roc_auc"] = None
    return booster, best_iteration, metrics


def _load_training_data(
    features_path: Path,
    labels_path: Path | None,
    *,
    legacy_exploratory: bool,
) -> tuple[pd.DataFrame, str | None, bytes | None]:
    if not legacy_exploratory:
        if labels_path is not None:
            raise ValueError("separate legacy labels require legacy_exploratory=True")
        dataset, content_hash, content = load_strict_training_dataset(features_path)
        return dataset, content_hash, content
    if labels_path is None:
        raise ValueError("legacy exploratory training requires a labels CSV")
    feats = pd.read_parquet(features_path)
    labels = pd.read_csv(labels_path)
    lab = labels[labels["market"] == "O/U_2.5"][["match_id", "label_value"]]
    df = feats.merge(lab, on="match_id", how="inner")
    return (
        df.sort_values(["match_date_utc", "match_id"], kind="mergesort").reset_index(drop=True),
        None,
        None,
    )


def register_model_version(
    database_url: str | None,
    *,
    model_id: UUID,
    model_version: str,
    feature_version: str,
    training_run_id: UUID,
    training_data_reference: object,
    artifact_path: Path,
    artifact_content_hash: str,
    feature_schema_version: str,
    configuration_reference: object,
    evaluation_record: object,
):
    if not is_evidence_dict(training_data_reference) or not is_evidence_dict(configuration_reference):
        raise ValueError("model registration requires an evidence-aware training dataset reference")
    if not is_evidence_dict(evaluation_record):
        raise ValueError("model registration requires an evaluation record")
    if training_data_reference.get("training_contract_version") != TRAINING_DATA_CONTRACT_VERSION:
        raise ValueError("model registration requires an evidence-aware training dataset reference")
    if not re.fullmatch(r"[0-9a-f]{64}", str(training_data_reference.get("dataset_sha256", ""))):
        raise ValueError("model registration requires the training dataset SHA-256")
    if (
        isinstance(training_data_reference.get("example_count"), bool)
        or not isinstance(training_data_reference.get("example_count"), int)
        or training_data_reference["example_count"] < 1
        or not isinstance(training_data_reference.get("dataset_uri"), str)
        or not training_data_reference["dataset_uri"].startswith("local://")
        or training_data_reference.get("prediction_mode") != "STRICT_PRE_MATCH"
        or training_data_reference.get("label_market") != "O/U_2.5"
        or training_data_reference.get("feature_versions") != [feature_version]
    ):
        raise ValueError("model registration training reference does not match the strict dataset contract")
    if sha256_file(artifact_path) != artifact_content_hash:
        raise ValueError("model artifact hash does not match artifact bytes")
    evaluation_data_reference = evaluation_record.get("evaluation_data_reference")
    if (
        not is_evidence_dict(evaluation_data_reference)
        or evaluation_record.get("evaluation_dataset_sha256") != evaluation_data_reference.get("dataset_sha256")
        or evaluation_data_reference.get("training_dataset_sha256") != training_data_reference["dataset_sha256"]
        or evaluation_record.get("evaluation_status") not in {"passed", "failed"}
    ):
        raise ValueError("model registration evaluation record does not match dataset identities")
    configuration = configuration_reference.get("configuration")
    configuration_sha256 = configuration_reference.get("configuration_sha256")
    parsed_configuration = TrainingConfiguration.from_dict(configuration)
    if not isinstance(configuration_sha256, str) or hashlib.sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest() != configuration_sha256:
        raise ValueError("training configuration hash does not match its serialized content")
    if (
        parsed_configuration.dataset_reference.get("dataset_sha256")
        != training_data_reference["dataset_sha256"]
        or parsed_configuration.dataset_reference.get("dataset_uri")
        != training_data_reference["dataset_uri"]
        or training_data_reference.get("training_configuration_sha256") != configuration_sha256
        or training_data_reference.get("code_revision") != parsed_configuration.code_revision
        or training_data_reference.get("runtime_versions") != parsed_configuration.runtime_versions
    ):
        raise ValueError("training configuration dataset hash does not match registration reference")
    if feature_version not in parsed_configuration.feature_contracts.get("feature_versions", []):
        raise ValueError("registered feature_version is absent from training configuration")
    if feature_schema_version not in parsed_configuration.feature_contracts.get("schema_versions", []):
        raise ValueError("registered feature_schema_version is absent from training configuration")
    if evaluation_record.get("evaluation_data_reference", {}).get("dataset_sha256") != (
        evaluation_record.get("evaluation_dataset_sha256")
    ):
        raise ValueError("evaluation dataset reference hash does not match its identity")
    with session_scope(database_url) as session:
        persist_training_run(
            session,
            training_run_id=training_run_id,
            training_data_reference=training_data_reference,
            configuration_reference=configuration_reference,
            configuration_sha256=configuration_sha256,
            started_at=datetime.fromisoformat(parsed_configuration.training_timestamp),
            finished_at=datetime.now(timezone.utc),
        )
        registered_model = persist_model_version(
            session,
            model_id=model_id,
            model_version=model_version,
            model_type="xgboost",
            feature_version=feature_version,
            training_run_id=training_run_id,
            training_data_reference=training_data_reference,
            artifact_reference=_local_artifact_uri(artifact_path),
            artifact_content_hash=artifact_content_hash,
            feature_schema_version=feature_schema_version,
            configuration_reference=configuration_reference,
            evaluation_status="unevaluated",
        )
        persist_model_evaluation(
            session,
            evaluation_id=evaluation_record["evaluation_id"],
            model_id=model_id,
            model_version=model_version,
            training_run_id=training_run_id,
            artifact_content_hash=artifact_content_hash,
            training_dataset_sha256=training_data_reference["dataset_sha256"],
            evaluation_dataset_sha256=evaluation_record["evaluation_dataset_sha256"],
            evaluation_data_reference=evaluation_record["evaluation_data_reference"],
            evaluation_period_start=evaluation_record["evaluation_period_start"],
            evaluation_period_end=evaluation_record["evaluation_period_end"],
            split_policy=parsed_configuration.split_policy,
            metrics=evaluation_record["metrics"],
            evaluation_configuration=evaluation_record["evaluation_configuration"],
            feature_contracts=parsed_configuration.feature_contracts,
            evaluation_status=evaluation_record["evaluation_status"],
        )
        return registered_model


def train(
    features_path: Path,
    labels_path: Path | None,
    out_dir: Path,
    *,
    legacy_exploratory: bool = False,
    register_model: bool = False,
    database_url: str | None = None,
    model_id: UUID | None = None,
    model_version: str | None = None,
    feature_version: str | None = None,
    random_seed: int = 20261109,
):
    if legacy_exploratory and register_model:
        raise ValueError("legacy exploratory training cannot register a model")
    if register_model and (model_id is None or not model_version or not feature_version):
        raise ValueError("model registration requires model_id, model_version, and feature_version")

    df, dataset_sha256, dataset_content = _load_training_data(
        features_path,
        labels_path,
        legacy_exploratory=legacy_exploratory,
    )
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    training_run_id = uuid4()
    training_timestamp = datetime.now(timezone.utc).isoformat()
    immutable_dataset_path = None
    dataset_uri = None
    if not legacy_exploratory:
        immutable_dataset_path = out_dir / "datasets" / f"{dataset_sha256}.parquet"
        write_immutable_bytes(immutable_dataset_path, dataset_content)
        dataset_uri = _local_artifact_uri(immutable_dataset_path)
        feature_versions = sorted(set(df["feature_version"].astype(str)))
        if len(feature_versions) != 1:
            raise ValueError("strict training requires exactly one feature_version")
        if feature_version is not None and feature_version != feature_versions[0]:
            raise ValueError("registered feature_version does not match the training dataset")
    split_indices = chronological_split_indices(df)
    split_policy = {
        "method": "chronological",
        "sort_keys": ["match_date_utc", "match_id"],
        "proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "early_stopping_dataset": "validation",
        "final_metrics_dataset": "test_only",
        **{
            name: _split_boundary(df, start, end)
            for name, (start, end) in split_indices.items()
        },
    }
    code_revision = collect_code_revision(Path(__file__).parents[2])
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "eta": 0.1,
        "max_depth": 4,
        "seed": random_seed,
        "nthread": 1,
        "tree_method": "hist",
    }
    bst, best_iteration, metrics = _fit_and_evaluate(
        df,
        split_indices,
        parameters=params,
        feature_names=TRAINING_FEATURE_COLUMNS,
    )

    if legacy_exploratory:
        dataset_reference = {
            "legacy_exploratory": True,
            "features_path": str(features_path.resolve()),
            "features_sha256": sha256_file(features_path),
            "labels_path": str(labels_path.resolve()),
            "labels_sha256": sha256_file(labels_path),
        }
        feature_contracts = {"training_contract_version": "LEGACY_EXPLORATORY_NOT_EVIDENCE_SAFE"}
    else:
        dataset_reference = {
            "dataset_uri": dataset_uri,
            "dataset_sha256": dataset_sha256,
            "training_contract_version": TRAINING_DATA_CONTRACT_VERSION,
            "example_count": len(df),
        }
        feature_contracts = {
            "training_contract_version": TRAINING_DATA_CONTRACT_VERSION,
            "feature_versions": sorted(set(df["feature_version"].astype(str))),
            "schema_versions": sorted(set(df["schema_version"].astype(str))),
            "feature_generation_versions": sorted(
                set(df["feature_generation_version"].astype(str))
            ),
            "prediction_mode": "STRICT_PRE_MATCH",
            "label_contract": {"market": "O/U_2.5", "rule": "total_goals > 2"},
        }
    configuration = TrainingConfiguration(
        configuration_version=TRAINING_CONFIGURATION_VERSION,
        algorithm="xgboost.xgb.train",
        model_type="xgboost",
        hyperparameters={
            **params,
            "num_boost_round": 100,
            "early_stopping_rounds": 10,
            "best_iteration": int(best_iteration) if best_iteration is not None else None,
        },
        random_seed=random_seed,
        feature_names=TRAINING_FEATURE_COLUMNS,
        target_definition={"market": "O/U_2.5", "positive_class": "over_2.5", "rule": "total_goals > 2"},
        preprocessing={"missing_value_strategy": "replace with zero"},
        split_policy=split_policy,
        dataset_reference={**dataset_reference, "training_run_id": str(training_run_id)},
        feature_contracts=feature_contracts,
        code_revision=code_revision,
        runtime_versions=collect_runtime_versions(),
        training_timestamp=training_timestamp,
    )
    configuration_reference = configuration.to_dict()
    configuration_json = json.dumps(
        configuration_reference, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    configuration_sha256 = hashlib.sha256(configuration_json).hexdigest()
    stored_configuration = {
        "configuration": configuration_reference,
        "configuration_sha256": configuration_sha256,
    }
    ll = metrics["log_loss"]
    bs = metrics["brier_score"]
    auc = metrics["roc_auc"]
    test_start, test_end = split_indices["test"]
    test_match_ids = df.iloc[test_start:test_end]["match_id"].reset_index(drop=True)
    y_test_series = df.iloc[test_start:test_end]["label_value"].astype(int).reset_index(drop=True)

    if not legacy_exploratory:
        verify_strict_training_dataset(features_path, dataset_sha256)
        read_verified_bytes(immutable_dataset_path, dataset_sha256)

    # Bookmaker baseline: try to read football-data.co.uk CSVs and evaluate Over 2.5 odds if available
    try:
        from pathlib import Path as _P
        fd_dir = _P("data/raw/football-data-co-uk")
        if legacy_exploratory and fd_dir.exists():
            import glob
            fpaths = list(fd_dir.glob("*.csv"))
            if fpaths:
                fd = pd.concat([pd.read_csv(p, dayfirst=True) for p in fpaths], ignore_index=True)
                # normalise column names
                fd_cols = {c.lower(): c for c in fd.columns}
                # expected columns: Date, HomeTeam, AwayTeam, B365>2.5, B365<2.5, Avg>2.5, Avg<2.5
                # find over/under odds column
                over_col = None
                under_col = None
                for k in fd.columns:
                    if k.lower().replace(" ", "") in ("b365>2.5", "b365>2.5"):
                        over_col = k
                    if k.lower().replace(" ", "") in ("b365<2.5", "b365<2.5"):
                        under_col = k
                if over_col is None or under_col is None:
                    # try avg columns
                    for k in fd.columns:
                        if ">2.5" in k and "avg" in k.lower():
                            over_col = over_col or k
                        if "<2.5" in k and "avg" in k.lower():
                            under_col = under_col or k

                if over_col and under_col:
                    # prepare fd mapping: parse date and canonicalize team names
                    fd["Date"] = pd.to_datetime(fd["Date"], dayfirst=True, errors="coerce")
                    # canonicalization helper (import local function)
                    try:
                        from ..normalization.team_aliases import to_canonical
                    except Exception:
                        def to_canonical(x):
                            return x

                    fd["home_team_canon"] = fd["HomeTeam"].apply(to_canonical)
                    fd["away_team_canon"] = fd["AwayTeam"].apply(to_canonical)

                    # build mapping from matches (by date, home, away) to match_id
                    matches = pd.read_csv("data/processed/matches_canonical.csv", parse_dates=["match_date_utc"]) 
                    matches["d_date"] = pd.to_datetime(matches["match_date_utc"]).dt.normalize()
                    fd["d_date"] = fd["Date"].dt.normalize()
                    merge = fd.merge(matches, left_on=["d_date", "home_team_canon", "away_team_canon"], right_on=["d_date", "home_team", "away_team"], how="inner")
                    if not merge.empty:
                        # compute implied prob for Over 2.5
                        def safe_inv(x):
                            try:
                                x = float(x)
                                return 1.0 / x if x > 0 else None
                            except Exception:
                                return None

                        merge["imp_over"] = merge[over_col].apply(safe_inv)
                        merge["imp_under"] = merge[under_col].apply(safe_inv)
                        merge = merge.dropna(subset=["imp_over", "imp_under"])
                        if not merge.empty:
                            merge["sum_imp"] = merge["imp_over"] + merge["imp_under"]
                            merge["book_over_prob"] = merge["imp_over"] / merge["sum_imp"]
                            # align with our test set match_ids
                            bk = merge[merge["match_id"].isin(test_match_ids)][["match_id", "book_over_prob"]].set_index("match_id")
                            if not bk.empty:
                                prob_list = test_match_ids.map(bk["book_over_prob"]).to_list()
                                # filter only where bookmaker prob exists
                                import numpy as _np
                                idx = [i for i, v in enumerate(prob_list) if not (_np.isnan(v) or v is None)]
                                if idx:
                                    y_test_arr = y_test_series.iloc[idx]
                                    probs = _np.array([prob_list[i] for i in idx], dtype=float)
                                    ll_book = log_loss(y_test_arr, probs)
                                    try:
                                        auc_book = roc_auc_score(y_test_arr, probs)
                                    except ValueError:
                                        auc_book = None
                                else:
                                    ll_book = None
                                    auc_book = None
                            else:
                                ll_book = None
                                auc_book = None
                        else:
                            ll_book = None
                            auc_book = None
                    else:
                        ll_book = None
                        auc_book = None
                else:
                    ll_book = None
                    auc_book = None
            else:
                ll_book = None
                auc_book = None
        else:
            ll_book = None
            auc_book = None
    except Exception:
        ll_book = None
        auc_book = None

    model_path, run_directory = _model_output_paths(
        out_dir,
        training_run_id=training_run_id,
        legacy_exploratory=legacy_exploratory,
        register_model=register_model,
        model_id=model_id,
        model_version=model_version,
    )
    run_directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".model-write-", dir=run_directory) as temporary_directory:
        temporary_model_path = Path(temporary_directory) / "model.json"
        bst.save_model(str(temporary_model_path))
        artifact_content_hash = write_immutable_bytes(model_path, temporary_model_path.read_bytes())
    metrics_path = run_directory / "evaluation.json"
    report = {
        "training_contract": (
            "LEGACY_EXPLORATORY_NOT_EVIDENCE_SAFE"
            if legacy_exploratory else TRAINING_DATA_CONTRACT_VERSION
        ),
        "training_run_id": str(training_run_id),
        "dataset_reference": dataset_reference,
        "configuration_sha256": configuration_sha256,
        "artifact_reference": _local_artifact_uri(model_path) if register_model else str(model_path),
        "artifact_content_hash": artifact_content_hash,
        "evaluation_dataset": split_policy["test"],
        "evaluation_metrics": {
            **metrics,
            "bookmaker_log_loss": ll_book,
            "bookmaker_roc_auc": auc_book,
        },
    }
    report_bytes = json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    write_immutable_bytes(metrics_path, report_bytes)
    configuration_path = run_directory / "training_configuration.json"
    write_immutable_bytes(
        configuration_path,
        json.dumps(stored_configuration, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"),
    )

    if register_model:
        verify_strict_training_dataset(features_path, dataset_sha256)
        label_cutoffs = sorted(set(df["label_cutoff"].astype(str)))
        test_example_hashes = df.iloc[test_start:test_end]["training_example_sha256"].astype(str).tolist()
        test_match_ids = df.iloc[test_start:test_end]["match_id"].astype(str).tolist()
        evaluation_data_reference = {
            "dataset_sha256": None,
            "training_dataset_sha256": dataset_sha256,
            "match_ids": test_match_ids,
            "training_example_sha256": test_example_hashes,
            "period_start": split_policy["test"]["first_event_time"],
            "period_end": split_policy["test"]["last_event_time"],
        }
        evaluation_dataset_sha256 = hashlib.sha256(
            json.dumps(
                evaluation_data_reference,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        evaluation_data_reference["dataset_sha256"] = evaluation_dataset_sha256
        evaluation_status = (
            "passed"
            if all(math.isfinite(float(metrics[name])) for name in ("log_loss", "brier_score"))
            else "failed"
        )
        evaluation_record = {
            "evaluation_id": uuid4(),
            "evaluation_dataset_sha256": evaluation_dataset_sha256,
            "evaluation_data_reference": evaluation_data_reference,
            "evaluation_period_start": datetime.fromisoformat(
                split_policy["test"]["first_event_time"]
            ),
            "evaluation_period_end": datetime.fromisoformat(
                split_policy["test"]["last_event_time"]
            ),
            "metrics": metrics,
            "evaluation_configuration": {
                "metrics": ["log_loss", "brier_score", "roc_auc"],
                "final_holdout_only": True,
                "split_policy": split_policy,
                "training_configuration_sha256": configuration_sha256,
            },
            "evaluation_status": evaluation_status,
        }
        training_data_reference = {
            "training_contract_version": TRAINING_DATA_CONTRACT_VERSION,
            "dataset_uri": dataset_uri,
            "dataset_sha256": dataset_sha256,
            "training_configuration_sha256": configuration_sha256,
            "code_revision": code_revision,
            "runtime_versions": configuration.runtime_versions,
            "example_count": len(df),
            "prediction_mode": "STRICT_PRE_MATCH",
            "label_market": "O/U_2.5",
            "label_cutoffs": label_cutoffs,
            "feature_versions": sorted(set(df["feature_version"].astype(str))),
            "schema_versions": sorted(set(df["schema_version"].astype(str))),
            "feature_generation_versions": sorted(
                set(df["feature_generation_version"].astype(str))
            ),
        }
        register_model_version(
            database_url,
            model_id=model_id,
            model_version=model_version,
            feature_version=feature_version,
            training_run_id=training_run_id,
            training_data_reference=training_data_reference,
            artifact_path=model_path,
            artifact_content_hash=artifact_content_hash,
            feature_schema_version=sorted(set(df["schema_version"].astype(str)))[0],
            configuration_reference=stored_configuration,
            evaluation_record=evaluation_record,
        )

    logging.info("Trained model saved to %s; metrics saved to %s", model_path, metrics_path)
    return {
        "training_run_id": training_run_id,
        "dataset_sha256": dataset_sha256,
        "configuration_sha256": configuration_sha256,
        "evaluation_dataset_sha256": evaluation_dataset_sha256 if register_model else None,
        "artifact_path": model_path,
        "artifact_content_hash": artifact_content_hash,
        "evaluation_metrics": metrics,
        "registered": register_model,
    }


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--training-data", type=Path, default=None)
    p.add_argument("--features", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--legacy-exploratory", action="store_true")
    p.add_argument("--out", default="models")
    p.add_argument("--register-model", action="store_true")
    p.add_argument("--database-url", default=None)
    p.add_argument("--model-id", type=UUID, default=None)
    p.add_argument("--model-version", default=None)
    p.add_argument("--feature-version", default=None)
    p.add_argument("--random-seed", type=int, default=20261109)
    args = p.parse_args()
    if args.legacy_exploratory:
        if args.training_data is not None:
            p.error("--training-data cannot be combined with --legacy-exploratory")
        if args.register_model:
            p.error("legacy exploratory training cannot register a model")
        features_path = args.features or Path("data/processed/features_batch.parquet")
        labels_path = args.labels or Path("data/processed/labels.csv")
    else:
        if args.features is not None or args.labels is not None:
            p.error("legacy --features/--labels require --legacy-exploratory")
        if args.training_data is None:
            p.error("strict training requires --training-data")
        features_path = args.training_data
        labels_path = None
    if not args.register_model and any(
        value is not None for value in (args.database_url, args.model_id, args.model_version, args.feature_version)
    ):
        p.error("--database-url and model metadata require --register-model")
    try:
        train(
            features_path,
            labels_path,
            Path(args.out),
            legacy_exploratory=args.legacy_exploratory,
            register_model=args.register_model,
            database_url=args.database_url,
            model_id=args.model_id,
            model_version=args.model_version,
            feature_version=args.feature_version,
            random_seed=args.random_seed,
        )
    except (OSError, ValueError) as error:
        p.error(str(error))
