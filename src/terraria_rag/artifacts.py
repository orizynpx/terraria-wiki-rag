"""Small manifest and file-copy helpers for reproducible artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, payload: dict) -> Path:
    """Write indented UTF-8 JSON, creating parent directories as needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def read_json(path: str | Path) -> dict:
    """Read a UTF-8 JSON document."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def copy_file(source: str | Path, destination: str | Path) -> Path:
    """Copy a file, creating the destination directory if needed."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def validate_parse_manifest(
    manifest: dict,
    *,
    expected_snapshot: str,
    expected_schema_version: int = 2,
    chunks_path: str | Path | None = None,
    aliases_path: str | Path | None = None,
    verify_hashes: bool = True,
) -> list[str]:
    """Return problems with a cached parse artifact set (empty means usable)."""
    problems: list[str] = []
    if manifest.get("stage") != "parse":
        problems.append(f"unexpected stage: {manifest.get('stage')!r}")
    if manifest.get("schema_version") != expected_schema_version:
        problems.append(
            f"schema_version {manifest.get('schema_version')!r} != {expected_schema_version}"
        )
    if manifest.get("snapshot") != expected_snapshot:
        problems.append(
            f"snapshot {manifest.get('snapshot')!r} != {expected_snapshot!r}"
        )
    try:
        chunks = int(manifest.get("chunks", 0) or 0)
        aliases = int(manifest.get("aliases", 0) or 0)
    except (TypeError, ValueError):
        chunks = aliases = 0
    if chunks <= 0:
        problems.append("manifest has no chunks")
    if aliases <= 0:
        problems.append("manifest has no aliases")
    missing_pages = manifest.get("golden_missing_pages") or []
    if missing_pages:
        problems.append(f"golden pages were missing at parse time: {missing_pages}")

    for label, path, sha_key in (
        ("chunks", chunks_path, "chunks_sha256"),
        ("aliases", aliases_path, "aliases_sha256"),
    ):
        if path is None:
            continue
        file_path = Path(path)
        if not file_path.exists():
            problems.append(f"{label} file missing: {file_path}")
            continue
        expected_sha = manifest.get(sha_key)
        if verify_hashes and expected_sha and sha256_file(file_path) != expected_sha:
            problems.append(f"{label} file checksum mismatch")
    return problems
