"""Serializable training configuration and code/runtime identity."""

from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from typing import Any

from src.source_evidence import is_evidence_dict, is_evidence_list


TRAINING_CONFIGURATION_VERSION = "xgb-training-config-v1"
CODE_IDENTITY_FILES = (
    "src/models/train_baseline.py",
    "src/models/training_configuration.py",
    "src/models/artifact_storage.py",
    "src/features/training_data.py",
    "src/features/feature_builder.py",
    "src/features/temporal_contract.py",
    "src/db/as_of.py",
    "src/db/match_metadata.py",
    "src/db/result_finality.py",
    "src/db/ingestion.py",
    "src/db/models.py",
    "src/db/repositories.py",
    "src/temporal.py",
    "src/normalization/team_aliases.py",
    "src/source_evidence.py",
)


@dataclass(frozen=True)
class TrainingConfiguration:
    configuration_version: str
    algorithm: str
    model_type: str
    hyperparameters: dict[str, Any]
    random_seed: int
    feature_names: tuple[str, ...]
    target_definition: dict[str, Any]
    preprocessing: dict[str, Any]
    split_policy: dict[str, Any]
    dataset_reference: dict[str, Any]
    feature_contracts: dict[str, Any]
    code_revision: dict[str, Any]
    runtime_versions: dict[str, str]
    training_timestamp: str

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["feature_names"] = list(self.feature_names)
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return value

    @classmethod
    def from_dict(cls, value: object) -> "TrainingConfiguration":
        required = {
            "configuration_version",
            "algorithm",
            "model_type",
            "hyperparameters",
            "random_seed",
            "feature_names",
            "target_definition",
            "preprocessing",
            "split_policy",
            "dataset_reference",
            "feature_contracts",
            "code_revision",
            "runtime_versions",
            "training_timestamp",
        }
        if not is_evidence_dict(value) or set(value) != required:
            raise ValueError("training configuration fields do not match the supported contract")
        if value["configuration_version"] != TRAINING_CONFIGURATION_VERSION:
            raise ValueError("unsupported training configuration version")
        if isinstance(value["random_seed"], bool) or not isinstance(value["random_seed"], int):
            raise ValueError("training configuration random_seed must be an integer")
        feature_names = value["feature_names"]
        if (
            not is_evidence_list(feature_names)
            or not feature_names
            or any(not isinstance(name, str) or not name for name in feature_names)
            or len(feature_names) != len(set(feature_names))
        ):
            raise ValueError("training configuration feature_names must be unique non-empty strings")
        mappings = required - {
            "configuration_version",
            "algorithm",
            "model_type",
            "random_seed",
            "feature_names",
            "training_timestamp",
        }
        if any(not isinstance(value[field], dict) for field in mappings):
            raise ValueError("training configuration structured fields must be objects")
        if any(
            not isinstance(value[field], str) or not value[field]
            for field in ("algorithm", "model_type", "training_timestamp")
        ):
            raise ValueError("training configuration identifiers must be non-empty strings")
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return cls(
            configuration_version=value["configuration_version"],
            algorithm=value["algorithm"],
            model_type=value["model_type"],
            hyperparameters=value["hyperparameters"],
            random_seed=value["random_seed"],
            feature_names=tuple(feature_names),
            target_definition=value["target_definition"],
            preprocessing=value["preprocessing"],
            split_policy=value["split_policy"],
            dataset_reference=value["dataset_reference"],
            feature_contracts=value["feature_contracts"],
            code_revision=value["code_revision"],
            runtime_versions=value["runtime_versions"],
            training_timestamp=value["training_timestamp"],
        )


def collect_code_revision(repository_root: Path) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )
    source_digest = hashlib.sha256()
    included_files: list[str] = []
    for relative_path in CODE_IDENTITY_FILES:
        source_path = repository_root / relative_path
        if not source_path.is_file():
            continue
        content = source_path.read_bytes()
        source_digest.update(relative_path.encode("utf-8"))
        source_digest.update(b"\0")
        source_digest.update(hashlib.sha256(content).digest())
        included_files.append(relative_path)
    return {
        "git_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "source_files": included_files,
        "source_files_sha256": source_digest.hexdigest(),
    }


def collect_runtime_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("xgboost", "pandas", "numpy", "scikit-learn", "pyarrow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions
