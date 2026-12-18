from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

IGNORED = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    ".cache",
    ".tmp",
    ".DS_Store",
    ".nav-env-pool-source.json",
}


def entries(root: Path):
    root = root.resolve(strict=True)

    def walk(directory, prefix=""):
        for path in sorted(directory.iterdir()):
            if path.name in IGNORED or path.suffix in {".pyc", ".pyo"}:
                continue
            name = prefix + path.name
            if name == "WorldWalker-Harness" and path.is_symlink():
                yield from walk(path.resolve(strict=True), name + "/")
            elif path.is_symlink():
                yield name, b"link\0" + os.readlink(path).encode()
            elif path.is_file():
                yield name, b"file\0" + hashlib.sha256(path.read_bytes()).digest()
            elif path.is_dir():
                yield from walk(path, name + "/")

    return walk(root)


def source_digest(root: Path | str) -> str:
    digest = hashlib.sha256()
    for name, value in entries(Path(root)):
        digest.update(name.encode() + b"\0" + value + b"\0")
    return digest.hexdigest()


def copy_source(root: Path | str, target: Path, expected: str) -> None:
    root = Path(root).resolve(strict=True)
    if target.resolve().is_relative_to(root) or root.is_relative_to(target.resolve()):
        raise ValueError("Snapshot and source must be separate directories")
    if source_digest(root) != expected:
        raise ValueError("Source content differs from the selected SHA-256")
    ignore = shutil.ignore_patterns(
        ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".cache", ".tmp", "*.pyc", ".DS_Store"
    )
    shutil.copytree(root, target, symlinks=True, dirs_exist_ok=True, ignore=ignore)
    harness = root / "WorldWalker-Harness"
    destination = target / "WorldWalker-Harness"
    if harness.is_symlink():
        destination.unlink()
        shutil.copytree(harness.resolve(strict=True), destination, symlinks=True, ignore=ignore)
    if source_digest(root) != expected or source_digest(target) != expected:
        raise ValueError("Source changed while preparing the isolated runtime")


if __name__ == "__main__":
    import sys

    print(source_digest(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]))
