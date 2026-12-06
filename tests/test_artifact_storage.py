from pathlib import Path

import pytest

from src.models import artifact_storage


def test_immutable_artifact_write_reuses_identical_content_and_rejects_replacement(tmp_path):
    artifact_path = tmp_path / "dataset.parquet"

    content_hash = artifact_storage.write_immutable_bytes(artifact_path, b"first version")

    assert artifact_storage.read_verified_bytes(artifact_path, content_hash) == b"first version"
    assert artifact_storage.write_immutable_bytes(artifact_path, b"first version") == content_hash
    with pytest.raises(FileExistsError, match="refusing to replace immutable artifact"):
        artifact_storage.write_immutable_bytes(artifact_path, b"replacement")
    assert artifact_storage.read_verified_bytes(artifact_path, content_hash) == b"first version"


def test_artifact_read_rejects_corrupted_content(tmp_path):
    artifact_path = tmp_path / "model.json"
    content_hash = artifact_storage.write_immutable_bytes(artifact_path, b"model")
    artifact_path.write_bytes(b"corrupt")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        artifact_storage.read_verified_bytes(artifact_path, content_hash)


def test_artifact_read_rejects_missing_registered_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        artifact_storage.read_verified_bytes(tmp_path / "missing-model.json", "a" * 64)


def test_interrupted_immutable_write_leaves_no_partial_artifact_or_temp_file(tmp_path, monkeypatch):
    artifact_path = tmp_path / "incomplete.parquet"

    def fail_link(source: Path, destination: Path):
        raise OSError("simulated atomic-link failure")

    monkeypatch.setattr(artifact_storage.os, "link", fail_link)
    with pytest.raises(OSError, match="simulated atomic-link failure"):
        artifact_storage.write_immutable_bytes(artifact_path, b"complete payload")

    assert not artifact_path.exists()
    assert list(tmp_path.iterdir()) == []
