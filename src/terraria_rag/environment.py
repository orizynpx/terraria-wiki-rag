"""Runtime detection and environment-portable helpers (Colab / Kaggle / local)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

DEFAULT_ZIM_FILENAME = "terraria.wiki.gg_en_all_full_2026-10.zim"
LLAMA_CPP_VERSION = "0.3.37"
RUNTIME_ENV_VAR = "TERRARIA_RAG_RUNTIME"
VALID_RUNTIMES = ("colab", "kaggle", "local")
KAGGLE_ENV_VARS = (
    "KAGGLE_KERNEL_RUN_TYPE",
    "KAGGLE_URL_BASE",
    "KAGGLE_DATA_PROXY_TOKEN",
    "KAGGLE_USER_SECRETS_TOKEN",
)


def _is_kaggle() -> bool:
    """Detect Kaggle without relying on a bare ``/kaggle`` directory.

    Colab runtimes can contain an unrelated ``/kaggle`` directory, while
    Kaggle always sets ``KAGGLE_*`` environment variables and has a
    ``/kaggle/working`` directory.
    """
    if any(os.environ.get(name) for name in KAGGLE_ENV_VARS):
        return True
    return Path("/kaggle/working").exists()


def _is_colab() -> bool:
    # Kaggle images can have ``google.colab`` installed and a ``/content``
    # directory, so callers must rule out Kaggle first.
    return (
        importlib.util.find_spec("google.colab") is not None
        and Path("/content").exists()
    )


def detect_runtime(override: str | None = None) -> str:
    """Return ``colab``, ``kaggle``, or ``local`` for the current process.

    Precedence:
    1. ``override`` argument, then the ``TERRARIA_RAG_RUNTIME`` env var.
    2. Kaggle (``KAGGLE_*`` env vars or ``/kaggle/working``).
    3. Colab (``google.colab`` importable and ``/content`` present).
    4. ``local`` fallback.
    """
    explicit = override if override is not None else os.environ.get(RUNTIME_ENV_VAR)
    if explicit:
        normalized = explicit.strip().lower()
        if normalized not in VALID_RUNTIMES:
            raise ValueError(
                f"Invalid runtime {explicit!r}; expected one of {VALID_RUNTIMES}."
            )
        return normalized

    if _is_kaggle():
        return "kaggle"
    if _is_colab():
        return "colab"
    return "local"


def find_kaggle_zim(
    input_root: str | Path = "/kaggle/input",
    filename: str = DEFAULT_ZIM_FILENAME,
) -> Path | None:
    """Find a ZIM file mounted anywhere under ``/kaggle/input``."""
    root = Path(input_root)
    if not root.exists():
        return None
    try:
        matches = sorted(root.rglob(filename))
    except OSError:
        return None
    return matches[0] if matches else None


def find_kaggle_artifact_source(
    input_root: str | Path = "/kaggle/input",
) -> Path | None:
    """Find a directory containing cached processed artifacts in Kaggle input."""
    root = Path(input_root)
    if not root.exists():
        return None
    try:
        manifests = sorted(root.rglob("parse_manifest.json"))
    except OSError:
        return None
    for manifest in manifests:
        parent = manifest.parent
        if (parent / "chunks.parquet").exists() and (parent / "aliases.parquet").exists():
            return parent
    return None


def select_llama_cpp_wheel_tag(cuda_version: str | None) -> str:
    """Choose a prebuilt llama-cpp-python wheel index tag for CUDA version."""
    if not cuda_version:
        return "cu124"
    parts = cuda_version.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except (TypeError, ValueError):
        return "cu124"
    if major >= 13:
        return "cu130"
    if major == 12 and minor >= 5:
        return "cu125"
    return "cu124"


def llama_cpp_install_command(
    python_executable: str,
    cuda_version: str | None,
) -> list[str]:
    """Build the pip command for the prebuilt llama-cpp-python CUDA wheel."""
    wheel_tag = select_llama_cpp_wheel_tag(cuda_version)
    return [
        python_executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--force-reinstall",
        "--no-deps",
        f"llama-cpp-python=={LLAMA_CPP_VERSION}",
        "--extra-index-url",
        f"https://abetlen.github.io/llama-cpp-python/whl/{wheel_tag}",
    ]
