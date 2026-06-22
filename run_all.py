"""
No-embedding reproducibility workflow.

Default command:
    python run_all.py

This verifies required artifacts, regenerates behavioral SQ1/SQ2 outputs from
Qilin, evaluates the checked-in model artifacts, and writes logs under results/.
It never calls src/text_embeddings.py and never creates embeddings_map.pkl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG, embedding_map_path, ensure_output_dirs, project_path, result_path


REQUIRED_FOR_EVALUATION = [
    "data/train_merged_text.parquet",
    "data/test_merged_text.parquet",
    "data/dqa_merged_text.parquet",
    "data/embeddings_map.pkl",
]

MANIFEST_EXTENSIONS = {
    ".csv",
    ".json",
    ".md",
    ".parquet",
    ".pdf",
    ".pkl",
    ".pth",
    ".py",
    ".sha256",
    ".tex",
    ".txt",
    ".yaml",
    ".yml",
}
MANIFEST_FILENAMES = {
    ".gitignore",
    ".python-version",
    "Makefile",
    "environment.yml",
    "requirements.txt",
}


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_category(path: Path) -> str:
    parts = path.parts
    suffix = path.suffix.lower()
    name = path.name

    if parts[0] == "data":
        if suffix in {".parquet", ".pkl"}:
            return "data"
        return "data_documentation"
    if parts[0] == "src":
        return "source"
    if suffix == ".py":
        return "source"
    if parts[0] == "config":
        return "configuration"
    if parts[0] == "figures" or suffix == ".pdf":
        return "figures"
    if parts[0] == "models":
        return "model_documentation" if suffix == ".md" else "model_artifacts"
    if parts[0] == "results":
        return "results"
    if suffix in {".pth", ".pkl"}:
        return "model_artifacts"
    if suffix in {".csv", ".tex"}:
        return "reported_tables"
    if name in MANIFEST_FILENAMES or suffix in {".md", ".yml", ".yaml", ".json"}:
        return "documentation_configuration"
    return "other"


def should_manifest(path: Path) -> bool:
    if not path.is_file():
        return False
    if any(part in {".git", "__pycache__", ".ipynb_checkpoints"} for part in path.parts):
        return False
    if path.name in {".DS_Store"} or path.suffix == ".pyc":
        return False
    if path == result_path("artifact_manifest.json"):
        return False
    return path.suffix.lower() in MANIFEST_EXTENSIONS or path.name in MANIFEST_FILENAMES


def discover_manifest_paths() -> list[Path]:
    paths = {project_path(p) for p in REQUIRED_FOR_EVALUATION}
    paths.update(project_path(p) for p in CONFIG["artifacts"]["reported_outputs"])
    for candidates in CONFIG["artifacts"]["model_candidates"].values():
        existing = next((project_path(p) for p in candidates if project_path(p).exists()), None)
        paths.add(existing or project_path(candidates[0]))

    for path in PROJECT_ROOT.rglob("*"):
        if should_manifest(path):
            paths.add(path)

    return sorted(paths, key=lambda p: rel(p))


def check_artifacts(include_hashes: bool = False) -> list[dict]:
    ensure_output_dirs()
    rows = []
    required_paths = {rel(project_path(path)) for path in REQUIRED_FOR_EVALUATION}

    for path in discover_manifest_paths():
        key = rel(path)
        item = {
            "path": key,
            "category": artifact_category(Path(key)),
            "required_for_evaluation": key in required_paths,
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else None,
        }
        if include_hashes and path.exists():
            item["sha256"] = sha256(path)
        rows.append(item)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_generation_disabled": True,
        "embedding_map": rel(embedding_map_path()),
        "manifest_scope": (
            "All reproducibility-relevant files found in the repository "
            "excluding .git, caches, .DS_Store, and this generated manifest."
        ),
        "artifacts": rows,
        "counts_by_category": {},
    }
    for row in rows:
        category = row["category"]
        report["counts_by_category"][category] = (
            report["counts_by_category"].get(category, 0) + 1
        )
    output = result_path("artifact_manifest.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    missing = [
        row["path"]
        for row in rows
        if row["required_for_evaluation"] and not row["exists"]
    ]
    if missing:
        print("Missing artifacts:")
        for path in missing:
            print(f"  - {path}")
    print(f"Wrote {rel(output)}")
    return rows


def run_step(name: str, command: list[str]) -> None:
    ensure_output_dirs()
    log_path = result_path(f"{name}.log")
    print(f"Running {name}: {' '.join(command)}")
    proc = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    log_path.write_text(
        proc.stdout + ("\nSTDERR:\n" + proc.stderr if proc.stderr else ""),
        encoding="utf-8",
    )
    print(f"Wrote {rel(log_path)}")
    if proc.returncode != 0:
        raise SystemExit(
            f"{name} failed with exit code {proc.returncode}. See {rel(log_path)}"
        )


def require_evaluation_inputs() -> None:
    missing = [p for p in REQUIRED_FOR_EVALUATION if not project_path(p).exists()]
    if missing:
        raise SystemExit(
            "Evaluation cannot run because required files are missing:\n"
            + "\n".join(f"  - {p}" for p in missing)
            + "\n\nRun python src/build_processed_data.py for parquet files, "
            "and place the supplied precomputed embeddings at data/embeddings_map.pkl. "
            "Do not regenerate embeddings for examination reproduction."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["check", "behavioral", "evaluate", "all"],
        default="all",
        help="Workflow stage to run. Default: all without embedding generation.",
    )
    parser.add_argument(
        "--hash",
        action="store_true",
        help="Also compute SHA-256 hashes for artifacts. This reads the 2.5 GB embedding file.",
    )
    args = parser.parse_args()

    rows = check_artifacts(include_hashes=args.hash)
    if args.mode == "check":
        missing = [
            row["path"]
            for row in rows
            if row["required_for_evaluation"] and not row["exists"]
        ]
        if missing:
            raise SystemExit(1)
        return

    if args.mode in {"behavioral", "all"}:
        run_step("behavioral_reproduction", [sys.executable, "src/reproduce_behavioral.py"])

    if args.mode in {"evaluate", "all"}:
        require_evaluation_inputs()
        run_step("model_evaluation", [sys.executable, "src/evaluate.py"])

    print("Workflow complete. No embeddings were generated.")


if __name__ == "__main__":
    main()
