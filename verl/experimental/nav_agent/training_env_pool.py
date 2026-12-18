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

"""Prepare, check and stop the environment supervisor owned by a training shell."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import re
import select
import signal
import socket
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

LEASE_SECONDS = 10


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def process_identity(pid: int) -> dict:
    path = Path("/proc") / str(pid)
    fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": pid,
        "parent": int(fields[1]),
        "start_ticks": int(fields[19]),
        "state": fields[0],
        "argv": [part.decode() for part in (path / "cmdline").read_bytes().split(b"\0") if part],
    }


def prepare(
    source_repo: Path, log_root: Path, owner_pid: int, *, expected_workers: int = 8, worker_capacity: int = 128
) -> Path:
    if expected_workers < 1:
        raise ValueError("expected_workers must be positive")
    if worker_capacity < 1:
        raise ValueError("worker_capacity must be positive")
    hostname = socket.gethostname()
    match = re.fullmatch(r"(dlc[a-z0-9]+)-(?:submitter(?:-[a-z0-9]+)?|head-[0-9]+)", hostname)
    if match is None:
        raise ValueError("Launch the training environment pool from this DLC submitter or head")
    repo = source_repo.resolve(strict=True)
    if __package__:
        from .source_tree import source_digest
    else:
        from source_tree import source_digest
    sha = source_digest(repo)
    supervisor = repo / "verl/experimental/nav_agent/ray_pool_supervisor.py"
    if "--gpu-workers-only" not in supervisor.read_text():
        raise ValueError("The selected commit does not support colocated GPU-worker services")
    root = log_root.resolve() / "environment-pool"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="launch-", dir=root))
    owner = process_identity(owner_pid)
    config = {
        "source_repo": str(repo),
        "source_sha": sha,
        "job_id": match[1],
        "pool_root": str(directory / "pool"),
        "pool_dir": str(directory / "pool" / match[1]),
        "owner_pid": owner_pid,
        "owner_start_ticks": owner["start_ticks"],
        "expected_workers": expected_workers,
        "worker_capacity": worker_capacity,
        "controller_worker_rank": (
            int(os.environ["NAV_TRAINING_CONTROLLER_WORKER"])
            if os.environ.get("NAV_TRAINING_CONTROLLER_WORKER")
            else None
        ),
        "created_at": time.time(),
        "supervisor": str(supervisor),
    }
    if config["controller_worker_rank"] not in (None, expected_workers):
        raise ValueError("The controller must be the Worker immediately after all training Workers")
    if Path(config["pool_dir"]).exists():
        raise FileExistsError("Refusing an existing job pool directory")
    atomic_json(directory / "config.json", config)
    (directory / "source-sha").write_text(sha + "\n")
    return directory


def bind_supervisor(directory: Path, pid: int) -> tuple[dict, dict]:
    config = json.loads((directory / "config.json").read_text())
    owner = process_identity(config["owner_pid"])
    if owner["start_ticks"] != config["owner_start_ticks"]:
        raise ValueError("Training shell identity changed")
    identity = process_identity(pid)
    if identity["state"] == "Z":
        raise ProcessLookupError("Environment supervisor already exited")
    expected = [
        config["supervisor"],
        "--source-repo",
        config["source_repo"],
        "--source-sha",
        config["source_sha"],
        "--pool-root",
        config["pool_root"],
        "--gpu-workers-only",
        "--expected-parent",
        str(config["owner_pid"]),
    ]
    if identity["parent"] != config["owner_pid"] or identity["argv"][1:] != expected:
        raise ValueError("Refusing an unrelated supervisor process")
    receipt = directory / "process.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if any(saved[key] != identity[key] for key in ("pid", "start_ticks", "parent", "argv")):
            raise ValueError("Supervisor process identity changed")
    else:
        atomic_json(receipt, identity)
    return config, identity


def check_health(health: dict, config: dict, *, now: float | None = None) -> None:
    now = time.time() if now is None else now
    count, capacity = config["expected_workers"], config["worker_capacity"]
    if (
        health.get("ok") is not True
        or health.get("archive_protocol_version") != 1
        or health.get("routing_protocol_version") != 1
        or health.get("accepting_workers") != count
        or health.get("capacity") != count * capacity
    ):
        raise ValueError("The colocated pool has not reached its required capacity")
    workers = health.get("workers", [])
    expected = {f"{config['job_id']}-worker-{index}" for index in range(count)}
    if len(workers) != count or {worker.get("worker_id") for worker in workers} != expected:
        raise ValueError("Pool worker identities differ from this training job")
    for worker in workers:
        if (
            worker.get("hostname") != worker["worker_id"]
            or worker.get("source_sha") != config["source_sha"]
            or worker.get("capacity") != capacity
            or worker.get("ready") is not True
            or worker.get("accepting") is not True
            or worker.get("draining") is not False
            or not -LEASE_SECONDS <= now - float(worker.get("heartbeat", 0)) <= LEASE_SECONDS
        ):
            raise ValueError("Pool contains an unready, stale or incompatible worker")


def router_url(config: dict) -> str:
    root = Path(config["pool_dir"]) / "nodes" / f"{config['job_id']}-head-0"
    identities = list(root.glob("attempt-*/identity.json"))
    if len(identities) != 1:
        raise ValueError("Exactly one head router identity is required")
    identity = json.loads(identities[0].read_text())
    if (
        identity.get("source_sha") != config["source_sha"]
        or identity.get("worker_id") != f"{config['job_id']}-head-0"
        or identity.get("router_only") is not True
        or identity.get("time", 0) < config["created_at"]
    ):
        raise ValueError("Router identity does not belong to this launch")
    url = identity["pool_url"]
    parsed = urlsplit(url)
    if parsed.scheme != "http" or not parsed.hostname or parsed.port is None or parsed.path not in ("", "/"):
        raise ValueError("Invalid router origin")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or any(char.isspace() for char in url):
        raise ValueError("Invalid router origin")
    return url.rstrip("/")


def controller_url(config: dict) -> str:
    identity = json.loads((Path(config["pool_dir"]) / "controller/identity.json").read_text())
    worker = f"{config['job_id']}-worker-{config['controller_worker_rank']}"
    if (
        identity.get("worker_id") != worker
        or identity.get("source_sha") != config["source_sha"]
        or identity.get("time", 0) < config["created_at"]
    ):
        raise ValueError("Controller identity does not belong to the reserved Worker in this launch")
    parsed = urlsplit(identity["url"])
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.port != 28910
        or parsed.path
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Invalid dedicated controller origin")
    return identity["url"] + "/v1"


def wait_ready(directory: Path, pid: int, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    last_error = "Supervisor has not initialized"
    opener = build_opener(ProxyHandler({}))
    while time.monotonic() < deadline:
        try:
            config, _ = bind_supervisor(directory, pid)
        except (FileNotFoundError, ProcessLookupError) as exc:
            raise RuntimeError("Environment supervisor exited; inspect supervisor.log") from exc
        try:
            url = router_url(config)
            with opener.open(url + "/health", timeout=3) as response:
                health = json.load(response)
            check_health(health, config)
            if config.get("controller_worker_rank") is not None:
                controller = controller_url(config)
                with opener.open(controller.removesuffix("/v1") + "/health", timeout=3) as response:
                    if response.status != 200:
                        raise ValueError("Dedicated controller is not ready")
                (directory / "controller-url").write_text(controller + "\n")
            atomic_json(directory / "ready.json", {"time": time.time(), "url": url, "health": health})
            return url
        except (FileNotFoundError, ProcessLookupError):
            if not Path(f"/proc/{pid}").exists():
                raise RuntimeError("Environment supervisor exited; inspect supervisor.log") from None
            last_error = "Waiting for the head router identity"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            last_error = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"Environment pool readiness timed out: {last_error}")


def stop_waiter(directory: Path, config: dict, supervisor_pid: int, waiter_pid: int) -> None:
    try:
        descriptor = os.pidfd_open(waiter_pid)
    except ProcessLookupError:
        return
    try:
        identity = process_identity(waiter_pid)
        prefix = [
            str(Path(config["source_repo"]) / "verl/experimental/nav_agent/training_env_pool.py"),
            "wait",
            "--directory",
            str(directory),
            "--pid",
            str(supervisor_pid),
            "--timeout",
        ]
        if identity["parent"] != config["owner_pid"]:
            raise ValueError("Readiness process is not this shell's child")
        if identity["state"] != "Z":
            if identity["argv"][1:-1] != prefix:
                raise ValueError("Refusing an unrelated readiness process")
            with contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        poll = select.poll()
        poll.register(descriptor, select.POLLIN)
        if not poll.poll(5000):
            raise TimeoutError("Readiness child did not exit")
    finally:
        os.close(descriptor)


def record_training(directory: Path, pid: int) -> None:
    config = json.loads((directory / "config.json").read_text())
    if process_identity(config["owner_pid"])["start_ticks"] != config["owner_start_ticks"]:
        raise ValueError("Training shell identity changed")
    try:
        identity = process_identity(pid)
    except FileNotFoundError:
        identity = {"pid": pid, "exited_before_record": True}
    else:
        if identity["parent"] != config["owner_pid"]:
            raise ValueError("Training process is not this shell's child")
    print(identity.get("start_ticks", ""), flush=True)
    atomic_json(directory / "training-process.json", identity)


def exec_training(expected_parent: int, argv: list[str]) -> None:
    if not argv:
        raise ValueError("A training command is required")
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    if os.getppid() != expected_parent:
        raise RuntimeError("Training shell exited before its child started")
    os.execvp(argv[0], argv)


def stop_training(directory: Path, config: dict, pid: int, start_ticks: int | None = None) -> None:
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        identity = process_identity(pid)
        saved = (
            {"pid": pid, "start_ticks": start_ticks}
            if start_ticks is not None
            else json.loads((directory / "training-process.json").read_text())
        )
        if identity["parent"] != config["owner_pid"] or any(
            saved.get(key) != identity[key] for key in ("pid", "start_ticks")
        ):
            raise ValueError("Refusing an unrelated training process")
        if identity["state"] != "Z":
            with contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                signal.pidfd_send_signal(descriptor, signal.SIGCONT)
        poll = select.poll()
        poll.register(descriptor, select.POLLIN)
        if not poll.poll(30000):
            raise TimeoutError("Training child did not exit after TERM; it was not force-killed")
    finally:
        os.close(descriptor)


def stop(
    directory: Path,
    pid: int,
    timeout: float = 150,
    *,
    waiter_pid: int | None = None,
    training_pid: int | None = None,
    training_start_ticks: int | None = None,
) -> None:
    deadline = time.monotonic() + timeout
    config = json.loads((directory / "config.json").read_text())
    if process_identity(config["owner_pid"])["start_ticks"] != config["owner_start_ticks"]:
        raise ValueError("Training shell identity changed")
    training_error = None
    if training_pid is not None:
        try:
            stop_training(directory, config, training_pid, training_start_ticks)
        except Exception as exc:
            training_error = exc
    if waiter_pid is not None:
        stop_waiter(directory, config, pid, waiter_pid)
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        descriptor = None
    try:
        if descriptor is not None:
            identity = process_identity(pid)
            if identity["state"] == "Z":
                config = json.loads((directory / "config.json").read_text())
                if identity["parent"] != config["owner_pid"]:
                    raise ValueError("Exited supervisor is not this shell's child")
            else:
                config, identity = bind_supervisor(directory, pid)
            if identity["state"] != "Z":
                with contextlib.suppress(ProcessLookupError):
                    signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                    signal.pidfd_send_signal(descriptor, signal.SIGCONT)
            poll = select.poll()
            poll.register(descriptor, select.POLLIN)
            if not poll.poll(max(1, int((deadline - time.monotonic()) * 1000))):
                raise TimeoutError("Supervisor did not finish cleanup; it was not force-killed")
        else:
            config = json.loads((directory / "config.json").read_text())
        registry = Path(config["pool_dir"]) / "registry/workers"
        while time.monotonic() < deadline:
            live = []
            for path in registry.glob("*.json"):
                record = json.loads(path.read_text())
                if record.get("ready") and time.time() - float(record["heartbeat"]) <= LEASE_SECONDS:
                    live.append(record["worker_id"])
            if not live:
                atomic_json(
                    directory / "stopped.json",
                    {
                        "time": time.time(),
                        "supervisor_pid": pid,
                        "fresh_ready_workers": [],
                        "training_cleanup_error": str(training_error) if training_error else None,
                    },
                )
                if training_error is not None:
                    raise RuntimeError("Pool stopped but training child cleanup failed") from training_error
                return
            time.sleep(0.25)
        raise TimeoutError("Supervisor exited but worker readiness leases remain active")
    finally:
        if descriptor is not None:
            os.close(descriptor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("--source-repo", type=Path, required=True)
    create.add_argument("--log-root", type=Path, required=True)
    create.add_argument("--owner-pid", type=int, required=True)
    create.add_argument("--expected-workers", type=int, default=8)
    create.add_argument("--worker-capacity", type=int, default=128)
    execute = commands.add_parser("exec-training")
    execute.add_argument("--expected-parent", type=int, required=True)
    execute.add_argument("argv", nargs=argparse.REMAINDER)
    for command in ("wait", "stop", "record-training"):
        sub = commands.add_parser(command)
        sub.add_argument("--directory", type=Path, required=True)
        sub.add_argument("--pid", type=int, required=True)
        sub.add_argument("--timeout", type=float, default=900 if command == "wait" else 150)
        if command == "stop":
            sub.add_argument("--waiter-pid", type=int)
            sub.add_argument("--training-pid", type=int)
            sub.add_argument("--training-start-ticks", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        print(
            prepare(
                args.source_repo,
                args.log_root,
                args.owner_pid,
                expected_workers=args.expected_workers,
                worker_capacity=args.worker_capacity,
            )
        )
    elif args.command == "exec-training":
        exec_training(args.expected_parent, args.argv[1:] if args.argv[:1] == ["--"] else args.argv)
    elif args.timeout <= 0:
        parser.error("timeout must be positive")
    elif args.command == "wait":
        print(wait_ready(args.directory, args.pid, args.timeout))
    elif args.command == "record-training":
        record_training(args.directory, args.pid)
    else:
        stop(
            args.directory,
            args.pid,
            args.timeout,
            waiter_pid=args.waiter_pid,
            training_pid=args.training_pid,
            training_start_ticks=args.training_start_ticks,
        )


if __name__ == "__main__":
    main()
