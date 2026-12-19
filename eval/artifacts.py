"""
eval.artifacts - replace fixture-identical evaluation artifacts with symlinks.

Artifacts that are byte-identical to a test fixture are replaced by relative
symlinks to the fixture file. They still appear as normal files, but cost only
the link inode. Files the agent generated or modified are kept as real files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = ["dedupe_artifacts"]

MANIFEST_NAME = "_manifest.json"  # legacy format, migrated on sight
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


def _link(path: Path, target: Path) -> None:
    """Point an artifact path at a fixture file with a relative symlink."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    path.symlink_to(os.path.relpath(target, path.parent))


def _migrate_manifest(root: Path, reference: Path) -> dict[str, Any]:
    """Turn a legacy manifest into symlinks, then remove the manifest."""
    manifest_path = root / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = [
        entry["source"]
        for entry in manifest["files"]
        if not entry["stored"] and not (reference / entry["source"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Cannot link {root}: fixture source(s) missing: {', '.join(missing[:3])}"
        )
    summary = {"linked": 0, "kept": 0, "linked_bytes": 0, "kept_bytes": 0}
    for entry in manifest["files"]:
        path = root / entry["path"]
        if entry["stored"]:
            summary["kept"] += 1
            summary["kept_bytes"] += entry["size"]
        else:
            _link(path, reference / entry["source"])
            summary["linked"] += 1
            summary["linked_bytes"] += entry["size"]
    manifest_path.unlink()
    return summary


def dedupe_artifacts(
    artifact_dir: str | Path,
    reference_dir: str | Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Symlink artifact files that are byte-identical to test fixtures.

    Returns counts and represented bytes. Existing legacy ``_manifest.json``
    files are migrated to symlinks; new runs get symlinks directly.
    """
    root = Path(artifact_dir).resolve()
    reference = Path(reference_dir).resolve()
    manifest_path = root / MANIFEST_NAME

    if manifest_path.exists():
        if dry_run:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return {
                "linked": sum(1 for entry in manifest["files"] if not entry["stored"]),
                "kept": sum(1 for entry in manifest["files"] if entry["stored"]),
                "linked_bytes": sum(entry["size"] for entry in manifest["files"] if not entry["stored"]),
                "kept_bytes": sum(entry["size"] for entry in manifest["files"] if entry["stored"]),
            }
        return _migrate_manifest(root, reference)

    index = _fixture_index(str(reference))
    summary = {"linked": 0, "kept": 0, "linked_bytes": 0, "kept_bytes": 0}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        size = path.stat().st_size
        source = index.get((size, _sha256(path)))
        if source is None:
            summary["kept"] += 1
            summary["kept_bytes"] += size
        else:
            if not dry_run:
                _link(path, reference / source)
            summary["linked"] += 1
            summary["linked_bytes"] += size
    return summary


def main() -> None:
    from eval.common import get_available_tests
    from eval.config import RESULTS_DIR, TESTS_DIR
    from eval.run_harness import load_test_spec

    parser = argparse.ArgumentParser(description="Symlink eval artifacts that duplicate test fixtures.")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Results directory to scan")
    parser.add_argument("--dry-run", action="store_true", help="Report without changing files")
    args = parser.parse_args()

    fixtures = {}
    for name in get_available_tests():
        spec = load_test_spec(str(TESTS_DIR / name / "run.py"))
        fixtures[spec.name] = Path(spec.assets_path) if spec.assets_path else TESTS_DIR / name
    total_linked = 0
    total_kept = 0
    for artifact_root in sorted(Path(args.results_dir).glob("*/artifacts/*")):
        if not artifact_root.is_dir() or artifact_root.name not in fixtures:
            continue
        sample_dirs = [p for p in artifact_root.iterdir() if p.is_dir() and p.name.startswith("sample-")]
        for target in sample_dirs or [artifact_root]:
            summary = dedupe_artifacts(target, fixtures[artifact_root.name], dry_run=args.dry_run)
            total_linked += summary["linked_bytes"]
            total_kept += summary["kept_bytes"]
            if summary["linked"] or summary["kept"]:
                print(
                    f"{target}: linked {summary['linked']} files "
                    f"({summary['linked_bytes'] / 1e6:.1f} MB), kept {summary['kept']} files "
                    f"({summary['kept_bytes'] / 1e6:.1f} MB)"
                )

    verb = "Would link" if args.dry_run else "Linked"
    print(f"{verb} {total_linked / 1e9:.2f} GB of fixture content by reference; kept {total_kept / 1e9:.2f} GB on disk")


if __name__ == "__main__":
    main()
