"""
eval.artifacts - content-hash deduplication for extracted evaluation artifacts.

Files that are byte-identical to a test fixture are replaced by SHA-256 manifest
entries. Generated or modified files are kept, so the artifact directory still
shows exactly what the agent produced without storing repeated copies of large
input assets such as the game_dev normal maps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = ["dedupe_artifacts"]

MANIFEST_NAME = "_manifest.json"
_SKIP_NAMES = {".DS_Store", MANIFEST_NAME, "run.py"}
_SKIP_SUFFIXES = {".pyc", ".pyo"}
_SKIP_PARTS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _skipped(path: Path, root: Path) -> bool:
    if path.name in _SKIP_NAMES or path.suffix in _SKIP_SUFFIXES:
        return True
    return any(part in _SKIP_PARTS for part in path.relative_to(root).parts)


@lru_cache(maxsize=8)
def _fixture_index(reference_dir: str) -> dict[tuple[int, str], str]:
    """Map (size, sha256) to the fixture-relative path."""
    root = Path(reference_dir)
    index: dict[tuple[int, str], str] = {}
    for path in root.rglob("*"):
        if path.is_file() and not _skipped(path, root):
            index[(path.stat().st_size, _sha256(path))] = path.relative_to(root).as_posix()
    return index


def dedupe_artifacts(
    artifact_dir: str | Path,
    reference_dir: str | Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Replace fixture-identical artifact files with manifest entries.

    Returns the manifest. Running it twice is a no-op because the manifest is
    treated as the completed result.
    """
    root = Path(artifact_dir)
    manifest_path = root / MANIFEST_NAME
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    reference = Path(reference_dir).resolve()
    index = _fixture_index(str(reference))
    manifest: dict[str, Any] = {
        "reference_dir": str(reference),
        "files": [],
        "stored_bytes": 0,
        "deduped_bytes": 0,
    }

    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != MANIFEST_NAME):
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        digest = _sha256(path)
        source = index.get((size, digest))
        entry = {"path": relative, "sha256": digest, "size": size, "stored": source is None}
        if source is None:
            manifest["stored_bytes"] += size
        else:
            entry["source"] = source
            manifest["deduped_bytes"] += size
            if not dry_run:
                path.unlink()
        manifest["files"].append(entry)

    if not dry_run:
        for directory in sorted(
            (p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True
        ):
            try:
                directory.rmdir()
            except OSError:
                pass
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _summary(label: str, manifest: dict[str, Any]) -> str:
    return (
        f"{label}: kept {manifest['stored_bytes'] / 1e6:.1f} MB, "
        f"deduped {manifest['deduped_bytes'] / 1e6:.1f} MB"
    )


def main() -> None:
    from eval.common import get_available_tests
    from eval.config import RESULTS_DIR, TESTS_DIR
    from eval.run_harness import load_test_spec

    parser = argparse.ArgumentParser(description="Deduplicate extracted eval artifacts against test fixtures.")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Results directory to scan")
    parser.add_argument("--dry-run", action="store_true", help="Report savings without deleting files")
    args = parser.parse_args()

    fixtures = {
        load_test_spec(str(TESTS_DIR / name / "run.py")).name: TESTS_DIR / name
        for name in get_available_tests()
    }
    total_deduped = 0
    for artifact_root in sorted(Path(args.results_dir).glob("*/artifacts/*")):
        if not artifact_root.is_dir() or artifact_root.name not in fixtures:
            continue
        sample_dirs = [p for p in artifact_root.iterdir() if p.is_dir() and p.name.startswith("sample-")]
        targets = sample_dirs or [artifact_root]
        for target in targets:
            manifest = dedupe_artifacts(target, fixtures[artifact_root.name], dry_run=args.dry_run)
            total_deduped += manifest["deduped_bytes"]
            print(_summary(str(target), manifest))

    verb = "Would free" if args.dry_run else "Freed"
    print(f"{verb} {total_deduped / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
