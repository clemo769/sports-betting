"""Local immutable artifact writes and content verification."""

import hashlib
import os
from pathlib import Path
import tempfile


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def resolve_local_artifact_uri(reference: object) -> Path:
    if not isinstance(reference, str) or not reference.startswith("local://"):
        raise ValueError("artifact reference must use a local:// URI")
    relative_path = Path(reference.removeprefix("local://"))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("local artifact URI must remain inside the repository root")
    return Path(__file__).parents[2] / relative_path


def read_verified_bytes(path: Path, expected_sha256: str | None = None) -> bytes:
    content = path.read_bytes()
    actual_sha256 = sha256_bytes(content)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(f"artifact SHA-256 mismatch: {path}")
    return content


def write_immutable_bytes(path: Path, content: bytes) -> str:
    """Atomically create an artifact without replacing different existing content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content_sha256 = sha256_bytes(content)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            if sha256_file(path) != content_sha256:
                raise FileExistsError(f"refusing to replace immutable artifact: {path}") from None
        return content_sha256
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
