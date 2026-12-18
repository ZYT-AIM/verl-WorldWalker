# Copyright 2026 The verl contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import hashlib
import json
import os
import shutil
import stat
import time
from pathlib import Path
from uuid import uuid4

PENDING = "environment-pending.json"
MANIFEST = "environment-manifest.json"
COMPLETE = "environment-complete.json"
CONTROL_FILES = {PENDING, MANIFEST, COMPLETE}
RL_FILES = {"episode.json", "tokens.json.gz", "archive-complete.json"}
OPTIONAL_CONTENTS = {"tokens", "events", "workspace", "controller"}


def parse_contents(value: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(value, str):
        parts = value.split(",")
    elif isinstance(value, list | tuple):
        parts = value
    else:
        raise ValueError("archive_contents must be native, full, or comma-separated artifact names")
    if not parts or any(not isinstance(part, str) or not part.strip() for part in parts):
        raise ValueError("archive_contents must not be empty")
    selected = {part.strip() for part in parts}
    if selected - (OPTIONAL_CONTENTS | {"summary", "native", "full"}):
        raise ValueError(f"Unknown archive_contents: {sorted(selected)}")
    if selected & {"native", "full"}:
        if len(selected) != 1:
            raise ValueError("native and full cannot be combined with other archive contents")
        return tuple(selected)
    return tuple(sorted(selected | {"summary"}))


def keeps(contents: tuple[str, ...], category: str) -> bool:
    return "full" in contents or category in contents


def retain_environment_contents(directory: Path, contents: tuple[str, ...]) -> None:
    if "full" in contents:
        return
    retained = CONTROL_FILES | RL_FILES | {"events.jsonl", "result.json"}
    if "events" in contents:
        retained |= {"agent-events.jsonl"}
    if "workspace" in contents:
        retained |= {"workspace"}
    if "controller" in contents:
        retained |= {"controller", "controller.log"}
    for path in directory.iterdir():
        if path.name in retained:
            continue
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)


def session_directory(root: Path, session_id: str, archive_dir: str | None = None) -> Path:
    if archive_dir is None:
        return Path(root).resolve() / session_id
    if not isinstance(archive_dir, str):
        raise ValueError("archive_dir must be an absolute path ending with session_id")
    path = Path(archive_dir)
    if not path.is_absolute() or path.name != session_id or ".." in path.parts:
        raise ValueError("archive_dir must be an absolute path ending with session_id, without '..'")
    return path.parent.resolve() / path.name


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def begin_environment_archive(directory: Path, session_id: str) -> None:
    atomic_json(
        directory / PENDING,
        {"scope": "environment", "session_id": session_id, "complete": False, "created_at": time.time()},
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finish_environment_archive(
    directory: Path, session_id: str, status: str, contents: str | list[str] | tuple[str, ...] = "full"
) -> dict:
    contents = parse_contents(contents)
    if contents == ("native",):
        raise ValueError("native output does not publish an environment archive")
    for required in ("events.jsonl", "result.json"):
        if not (directory / required).is_file():
            raise FileNotFoundError(f"Missing required environment artifact: {directory / required}")
    retain_environment_contents(directory, contents)
    entries = []

    def visit(folder: Path) -> None:
        for path in sorted(folder.iterdir()):
            relative = path.relative_to(directory).as_posix()
            if folder == directory and (
                path.name in CONTROL_FILES | RL_FILES
                or any(path.name.startswith(f".{name}.") or path.name.startswith(f"{name}.") for name in RL_FILES)
            ):
                continue
            before = path.lstat()
            if stat.S_ISLNK(before.st_mode):
                entries.append({"path": relative, "kind": "symlink", "target": os.readlink(path)})
            elif stat.S_ISDIR(before.st_mode):
                entries.append({"path": relative, "kind": "directory"})
                visit(path)
            elif stat.S_ISREG(before.st_mode):
                digest = sha256_file(path)
                after = path.lstat()
                if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                    after.st_dev,
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                ):
                    raise RuntimeError(f"Environment artifact changed during hashing: {relative}")
                entries.append({"path": relative, "kind": "file", "size": before.st_size, "sha256": digest})
            else:
                entries.append({"path": relative, "kind": "special", "mode": stat.S_IFMT(before.st_mode)})

    visit(directory)
    manifest = directory / MANIFEST
    atomic_json(
        manifest,
        {
            "schema_version": 1,
            "scope": "environment",
            "session_id": session_id,
            "artifact_dir": str(directory),
            "runtime_finished": True,
            "status": status,
            "contents": list(contents),
            "files": entries,
        },
    )
    result = {
        "scope": "environment",
        "complete": True,
        "contents": list(contents),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "marker": str(directory / COMPLETE),
    }
    (directory / PENDING).unlink()
    atomic_json(directory / COMPLETE, {**result, "session_id": session_id, "status": status})
    return result
