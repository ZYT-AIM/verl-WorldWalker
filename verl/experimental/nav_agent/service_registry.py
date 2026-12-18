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

"""Filesystem worker discovery for the navigation environment pool.

Run this file directly using the CPU image's Python. It imports only the standard
library and never changes gateway sessions or starts renderer/model work.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import errno
import fcntl
import json
import logging
import math
import os
import re
import signal
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener
from uuid import UUID, uuid4

LOG = logging.getLogger(__name__)
SESSION_STATUSES = {"running", "queued", "completed", "failed", "cancelled"}
MAX_RECORD_BYTES = 65536


def validate_worker_id(worker_id: str) -> str:
    if not isinstance(worker_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", worker_id):
        raise ValueError("worker_id must be a safe filename of 1 to 128 characters")
    return worker_id


def _url(value: str) -> str:
    if not isinstance(value, str) or any(ord(char) <= 32 or ord(char) == 127 for char in value):
        raise ValueError("Worker URL must be a string")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Worker URL must be an absolute HTTP origin without credentials")
    _ = parsed.port
    return value.rstrip("/")


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path, *, reject_symlink: bool = False) -> dict:
    for attempt in range(3):
        try:
            if reject_symlink and path.is_symlink():
                raise ValueError("Worker registry records cannot be symlinks")
            with path.open("rb") as stream:
                contents = stream.read(MAX_RECORD_BYTES + 1)
            if attempt:
                LOG.info("Recovered stale registry read for %s on attempt %s", path, attempt + 1)
            break
        except OSError as exc:
            if exc.errno != errno.ESTALE or attempt == 2:
                raise
            time.sleep(0.02 * (2**attempt))
    if len(contents) > MAX_RECORD_BYTES:
        raise ValueError("Registry record exceeds size limit")
    value = json.loads(contents)
    if not isinstance(value, dict):
        raise ValueError("Registry record must be an object")
    return value


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _valid_record(record: dict, worker_id: str) -> bool:
    if (
        type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or record.get("worker_id") != worker_id
        or not _count(record.get("capacity"))
        or not _count(record.get("active_sessions"))
        or type(record.get("ready")) is not bool
        or type(record.get("draining")) is not bool
        or (record["ready"] and record["capacity"] == 0)
        or type(record.get("heartbeat")) not in (int, float)
        or not math.isfinite(record["heartbeat"])
        or record["heartbeat"] < 0
        or not isinstance(record.get("source_sha"), str)
        or not record["source_sha"]
        or not isinstance(record.get("hostname"), str)
        or not record["hostname"]
        or type(record.get("pid")) is not int
        or record["pid"] <= 0
        or not isinstance(record.get("incarnation"), str)
    ):
        return False
    validate_worker_id(worker_id)
    UUID(record["incarnation"])
    _url(record.get("url"))
    return True


def read_workers(
    root,
    max_age: float = 10,
    now: float | None = None,
    *,
    include_unready: bool = False,
    worker_id: str | None = None,
) -> list[dict]:
    if not math.isfinite(max_age) or max_age <= 0:
        raise ValueError("max_age must be positive and finite")
    now = time.time() if now is None else now
    if not math.isfinite(now):
        raise ValueError("now must be finite")
    if worker_id is not None:
        validate_worker_id(worker_id)
        paths = [Path(root) / "workers" / f"{worker_id}.json"]
    else:
        paths = sorted((Path(root) / "workers").glob("*.json"))
    records = []
    for path in paths:
        try:
            record = _read_json(path, reject_symlink=True)
            if not _valid_record(record, path.stem):
                continue
            if not -max_age <= now - record["heartbeat"] <= max_age:
                continue
            if record["ready"] or include_unready:
                records.append(record)
        except FileNotFoundError:
            LOG.debug("Worker registry record is absent: %s", path)
        except OSError:
            LOG.warning("Cannot read worker registry record %s", path, exc_info=True)
        except (ValueError, TypeError):
            LOG.debug("Ignoring unreadable or invalid worker record %s", path, exc_info=True)
    return records


def set_draining(root, worker_id: str, draining: bool) -> None:
    validate_worker_id(worker_id)
    if type(draining) is not bool:
        raise ValueError("draining must be boolean")
    atomic_json(Path(root) / "controls" / f"{worker_id}.json", {"draining": draining})


def _health(url: str, timeout: float) -> dict:
    with build_opener(ProxyHandler({})).open(url + "/health", timeout=timeout) as response:
        if response.status != 200:
            raise ValueError(f"Health returned HTTP {response.status}")
        contents = response.read(MAX_RECORD_BYTES + 1)
    if len(contents) > MAX_RECORD_BYTES:
        raise ValueError("Health response exceeds size limit")
    value = json.loads(contents)
    if not isinstance(value, dict):
        raise ValueError("Health response must be an object")
    return value


class WorkerRegistration:
    def __init__(
        self,
        registry_dir,
        worker_id: str,
        gateway_url: str,
        render_url: str,
        source_sha: str,
        objectnav_render_url: str | None = None,
    ):
        self.root = Path(registry_dir)
        self.worker_id = validate_worker_id(worker_id)
        self.gateway_url = _url(gateway_url)
        self.render_url = _url(render_url)
        self.objectnav_render_url = _url(objectnav_render_url) if objectnav_render_url else None
        if not isinstance(source_sha, str) or not source_sha:
            raise ValueError("source_sha must be a nonempty string")
        self.path = self.root / "workers" / f"{worker_id}.json"
        self.record = {
            "schema_version": 1,
            "worker_id": worker_id,
            "incarnation": uuid4().hex,
            "url": self.gateway_url,
            "capacity": 0,
            "active_sessions": 0,
            "heartbeat": 0.0,
            "ready": False,
            "draining": False,
            "source_sha": source_sha,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
        }

    def publish(self, *, ready: bool) -> dict:
        self.record.update(ready=ready, heartbeat=time.time())
        atomic_json(self.path, self.record)
        return dict(self.record)

    def refresh(self, executor, *, timeout: float = 1.0) -> dict:
        ready = True
        try:
            self.record["draining"] = _read_json(self.root / "controls" / f"{self.worker_id}.json")["draining"]
            if type(self.record["draining"]) is not bool:
                raise ValueError("draining control must be boolean")
        except FileNotFoundError:
            self.record["draining"] = False
        except (OSError, ValueError, KeyError, TypeError):
            ready = False
            self.record["draining"] = True
            LOG.exception("Invalid draining control for worker %s", self.worker_id)
        gateway_future = executor.submit(_health, self.gateway_url, timeout)
        renderer_future = executor.submit(_health, self.render_url, timeout)
        objectnav_future = (
            executor.submit(_health, self.objectnav_render_url, timeout) if self.objectnav_render_url else None
        )
        try:
            gateway = gateway_future.result()
            if (
                gateway.get("ok") is not True
                or type(gateway.get("archive_protocol_version")) is not int
                or gateway["archive_protocol_version"] != 1
                or not _count(gateway.get("capacity"))
                or gateway["capacity"] == 0
                or not isinstance(gateway.get("sessions"), dict)
                or not all(key in SESSION_STATUSES and _count(value) for key, value in gateway["sessions"].items())
            ):
                raise ValueError("Gateway health/schema is not ready")
            self.record["capacity"] = gateway["capacity"]
            self.record["active_sessions"] = sum(gateway["sessions"].get(key, 0) for key in ("running", "queued"))
        except Exception:
            ready = False
            LOG.exception("Gateway health failed for worker %s", self.worker_id)
        try:
            renderer = renderer_future.result()
            self.record["render_health"] = {"mp3d": {"health": render_snapshot(renderer)}}
            if renderer.get("ok") is not True:
                raise ValueError("Renderer health is not ready")
        except Exception as exc:
            ready = False
            self.record["render_health"] = {"mp3d": {"error": f"{type(exc).__name__}: {exc}"}}
            LOG.exception("Renderer health failed for worker %s", self.worker_id)
        if objectnav_future is not None:
            try:
                self.record["render_health"]["objectnav"] = {"health": render_snapshot(objectnav_future.result())}
            except Exception as exc:
                self.record["render_health"]["objectnav"] = {"error": f"{type(exc).__name__}: {exc}"}
        return self.publish(ready=ready)

    def publish_unready(self) -> None:
        try:
            self.publish(ready=False)
        except OSError:
            LOG.exception("Cannot publish unready state for %s; its last lease will expire", self.worker_id)

    def run(self, stop: threading.Event, *, interval: float = 2.0, timeout: float = 1.0) -> None:
        if any(not math.isfinite(value) or value <= 0 for value in (interval, timeout)):
            raise ValueError("Heartbeat interval/timeout must be positive and finite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.publish_unready()
                with concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="nav-health") as executor:
                    while not stop.is_set():
                        started = time.monotonic()
                        try:
                            self.refresh(executor, timeout=timeout)
                        except OSError:
                            LOG.exception("Cannot publish worker heartbeat for %s; retrying", self.worker_id)
                        stop.wait(max(0, interval - (time.monotonic() - started)))
            finally:
                self.publish_unready()


def render_snapshot(health):
    fields = (
        "ok",
        "requests",
        "failed",
        "queue_seconds",
        "render_seconds",
        "active",
        "queued",
        "cache_capacity",
        "cached_scenes",
        "pid",
        "scene_loads",
        "evictions",
        "pending",
    )
    result = {key: health[key] for key in fields if key in health}
    if isinstance(result.get("cached_scenes"), list):
        result["cached_scenes"] = len(result["cached_scenes"])
    result["workers"] = [
        {key: worker[key] for key in ("pid", "worker_pid", "scene_loads", "evictions", "pending") if key in worker}
        for worker in health.get("workers", [])[:256]
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-dir", type=Path, required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--gateway-url")
    parser.add_argument("--render-url")
    parser.add_argument("--objectnav-render-url")
    parser.add_argument("--source-sha")
    parser.add_argument("--set-draining", choices=("true", "false"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.set_draining is not None:
        set_draining(args.registry_dir, args.worker_id, args.set_draining == "true")
        return
    if not all((args.gateway_url, args.render_url, args.source_sha)):
        parser.error("worker registration requires --gateway-url, --render-url, and --source-sha")
    registration = WorkerRegistration(
        args.registry_dir,
        args.worker_id,
        args.gateway_url,
        args.render_url,
        args.source_sha,
        objectnav_render_url=args.objectnav_render_url,
    )
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    registration.run(stop)


if __name__ == "__main__":
    main()
