"""
Shared reproducibility configuration and path helpers.

All paths are resolved from the repository root, not from the current working
directory. This keeps scripts runnable from the root, from src/, and from
workflow wrappers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "reproducibility.json"


def load_config(path: str | os.PathLike[str] | None = None) -> dict:
    config_path = Path(
        os.environ.get("THESIS_CONFIG", path or DEFAULT_CONFIG_PATH)
    ).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


CONFIG = load_config()


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def configured_dir(key: str) -> Path:
    return project_path(CONFIG["paths"][key])


def data_path(filename: str) -> Path:
    return configured_dir("data_dir") / filename


def figure_path(filename: str) -> Path:
    return configured_dir("figures_dir") / filename


def model_output_path(filename: str) -> Path:
    return configured_dir("models_dir") / filename


def result_path(filename: str) -> Path:
    return configured_dir("results_dir") / filename


def first_existing(candidates: Iterable[str | os.PathLike[str]], label: str) -> Path:
    resolved = []
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_absolute():
            path = project_path(str(path))
        resolved.append(path)
        if path.exists():
            return path
    joined = ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in resolved)
    raise FileNotFoundError(f"Missing {label}. Checked: {joined}")


def model_input_path(artifact_key: str) -> Path:
    candidates = CONFIG["artifacts"]["model_candidates"][artifact_key]
    return first_existing(candidates, artifact_key)


def embedding_map_path() -> Path:
    return project_path(CONFIG["artifacts"]["precomputed_embeddings"])


def ensure_output_dirs() -> None:
    for key in ("data_dir", "figures_dir", "models_dir", "results_dir"):
        configured_dir(key).mkdir(parents=True, exist_ok=True)
