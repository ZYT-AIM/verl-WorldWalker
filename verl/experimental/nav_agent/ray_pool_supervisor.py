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

"""Run one frozen CPU pool launcher per live node of a native DLC RayJob.

The DLC Default scaling strategy allocates nodes; this driver only discovers
them. It does not create resource demand, restart Ray, or migrate sessions.
Execute this file directly from the reviewed source snapshot on the submitter.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

LOG = logging.getLogger(__name__)
HEAD_RESOURCE = "node:__internal_head__"
SNAPSHOT_NAME = "nav-env-pool"
SNAPSHOT_MARKER = ".nav-env-pool-source.json"
SNAPSHOT_LOCK = Path("/tmp/nav-env-pool.lock")
SERVICE_ENV = (
    "WORLDWALKER_SEARCH_BIN",
    "WORLDWALKER_EGRESS_PROFILE",
    "NAV_CONTROLLER_MODEL_PATH",
    "WORLDWALKER_DATA_ROOT",
    "WORLDWALKER_RUNTIME",
    "WORLDWALKER_VIEW_SETTING",
    "WORLDWALKER_OBJECTNAV_CATALOG",
    "WORLDWALKER_NAV_VENV",
    "WORLDWALKER_VLN_DATA",
    "PPU_SDK",
    "CUDA_PATH",
    "CUDA_HOME",
    "LD_LIBRARY_PATH",
    "LIBRARY_PATH",
    "PATH",
    "SGLANG_MM_PRECOMPUTE_HASH",
    "NAV_SERVICE_PORT",
    "NAV_RENDER_PORT",
    "NAV_OBJECTNAV_RENDER_MANIFEST",
    "NAV_OBJECTNAV_RENDER_PORT",
    "NAV_OBJECTNAV_RENDER_WORKERS",
    "NAV_OBJECTNAV_RENDER_CACHE_SIZE",
    "NAV_POOL_PORT",
    "NAV_SESSION_CAPACITY",
    "NAV_RENDER_WORKERS",
    "NAV_RENDER_CACHE_SIZE",
    "NAV_RENDER_QUEUE_SIZE",
    "VLN_RENDER_THREADS_PER_WORKER",
    "NODE_BIN",
)


def job_from_hostname(hostname: str) -> str:
    match = re.fullmatch(r"(dlc[a-z0-9]+)-(?:(?:head|worker|master)-[0-9]+|submitter(?:-[a-z0-9]+)?)", hostname)
    if match is None:
        raise ValueError(f"Not a DLC RayJob hostname: {hostname!r}")
    return match[1]


def node_plan(
    nodes: list[dict],
    *,
    gpu_workers_only: bool = False,
    controller_worker: str | None = None,
    environment_workers: list[str] | None = None,
) -> dict[str, dict]:
    alive = [node for node in nodes if node.get("Alive")]
    heads = [node for node in alive if node.get("Resources", {}).get(HEAD_RESOURCE, 0) > 0]
    if len(heads) != 1:
        raise RuntimeError(f"Expected one live Ray head, found {len(heads)}")
    result = {}
    for node in alive:
        if gpu_workers_only and node is not heads[0] and node.get("Resources", {}).get("GPU", 0) <= 0:
            continue
        if (
            gpu_workers_only
            and environment_workers is not None
            and node is not heads[0]
            and node.get("NodeManagerHostname") not in environment_workers
            and node.get("NodeManagerHostname") != controller_worker
        ):
            continue
        node_id = node["NodeID"]
        if not node_id or node_id in result:
            raise ValueError("Missing or duplicate Ray node identity")
        result[node_id] = {
            "node_id": node_id,
            "rank": 0 if node is heads[0] else 1,
            "ray_address": node["NodeManagerAddress"],
        }
        if gpu_workers_only:
            result[node_id]["router_only"] = node is heads[0]
        if controller_worker and node.get("NodeManagerHostname") == controller_worker:
            if node is heads[0] or node.get("Resources", {}).get("GPU", 0) != 16:
                raise ValueError("The dedicated controller requires one 16-GPU Worker")
            result[node_id]["controller"] = True
    return result


def archive_snapshot(source_repo: str, source_sha: str, *, directory: str = "/tmp") -> Path:
    if __package__:
        from .source_tree import copy_source, source_digest
    else:
        from source_tree import copy_source, source_digest
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha):
        raise ValueError("A source SHA-256 is required")
    if source_digest(source_repo) != source_sha:
        raise ValueError("Source content identity mismatch")
    snapshot = Path(directory) / SNAPSHOT_NAME
    if (
        snapshot.is_symlink()
        or Path(source_repo).resolve().is_relative_to(snapshot.resolve())
        or snapshot.resolve().is_relative_to(Path(source_repo).resolve())
    ):
        raise ValueError("Snapshot must be a real directory separate from the source repository")
    if snapshot.exists():
        try:
            previous = json.loads((snapshot / SNAPSHOT_MARKER).read_text())
        except (OSError, ValueError) as exc:
            raise FileExistsError(f"Refusing to replace an unrecognized snapshot directory: {snapshot}") from exc
        if not isinstance(previous, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(previous.get("source_sha", ""))):
            raise FileExistsError(f"Refusing to replace an unrecognized snapshot directory: {snapshot}")
        shutil.rmtree(snapshot)
    snapshot.mkdir()
    copy_source(source_repo, snapshot, source_sha)
    (snapshot / SNAPSHOT_MARKER).write_text(json.dumps({"source_sha": source_sha}) + "\n")
    if not (snapshot / "scripts/nav_agent/start_env_pool.sh").is_file():
        raise ValueError("Snapshot does not contain the pool launcher")
    pi = snapshot / "WorldWalker-Harness/third_party/pi-agent"
    if not (pi / "packages/coding-agent/dist/index.js").is_file():
        raise ValueError("Build pi with scripts/nav_agent/prepare_runtime.sh first")
    return snapshot


def validate_ray_cleanup_config(config: dict, environment: dict) -> dict:
    effective = {}
    for key, default in (
        ("kill_child_processes_on_worker_exit", True),
        ("kill_child_processes_on_worker_exit_with_raylet_subreaper", False),
    ):
        raw = config.get(key, environment.get("RAY_" + key, str(default).lower()))
        if raw is True or raw == "true":
            effective[key] = True
        elif raw is False or raw == "false":
            effective[key] = False
        else:
            raise ValueError(f"Unrecognized Ray cleanup configuration for {key}: {raw!r}")
        if effective[key]:
            raise ValueError(f"Ray {key} would bypass the owned service guardian")
    return effective


def _prctl(option: int, value: int) -> None:
    if ctypes.CDLL(None, use_errno=True).prctl(option, value, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _children() -> dict[int, int]:
    parents = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                parents[int(entry.name)] = int(fields[1])
            except (FileNotFoundError, ProcessLookupError):
                pass
    descendants = {os.getpid()}
    while True:
        discovered = {pid for pid, parent in parents.items() if parent in descendants}
        if discovered <= descendants:
            return {pid: parents[pid] for pid in descendants if pid != os.getpid()}
        descendants.update(discovered)


def _signal_children(sig: int) -> None:
    for pid in _children():
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            if pid in _children():
                signal.pidfd_send_signal(fd, sig)
                if sig == signal.SIGTERM:
                    signal.pidfd_send_signal(fd, signal.SIGCONT)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)


def _reap() -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                return
        except ChildProcessError:
            return


def worker_guardian(expected_parent: int, launcher: str, shutdown_seconds: float) -> int:
    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    _prctl(1, signal.SIGTERM)
    _prctl(36, 1)
    if os.getppid() != expected_parent or stopping.is_set():
        raise RuntimeError("Ray parent exited before the guardian was armed")
    process = subprocess.Popen(["bash", launcher])
    try:
        while process.poll() is None and not stopping.wait(0.1):
            pass
        return process.returncode if process.returncode is not None else 0
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.send_signal(signal.SIGCONT)
        deadline = time.monotonic() + shutdown_seconds
        while time.monotonic() < deadline:
            process.poll()
            _reap()
            if not _children():
                break
            time.sleep(0.05)
        if _children():
            _signal_children(signal.SIGTERM)
            time.sleep(0.1)
            _signal_children(signal.SIGKILL)
        deadline = time.monotonic() + 5
        while _children() and time.monotonic() < deadline:
            _signal_children(signal.SIGKILL)
            _reap()
            time.sleep(0.05)
        _reap()
        if _children():
            raise RuntimeError("Owned service processes did not exit; refusing a silent cleanup success")


class NodeService:
    def __init__(self, settings: dict, plan: dict):
        import ray
        from ray._private.state import state

        self.process = None
        self.log = None
        self.shutdown_seconds = settings["shutdown_seconds"]
        self.controller_directory = str(Path(settings["pool_dir"]) / "controller")
        hostname = socket.gethostname()
        if job_from_hostname(hostname) != settings["job_id"]:
            raise ValueError("Refusing to start a service outside the requested DLC job")
        expected_role = "head" if plan["rank"] == 0 else "worker"
        if not re.fullmatch(rf"{re.escape(settings['job_id'])}-{expected_role}-[0-9]+", hostname):
            raise ValueError("Ray head marker and DLC hostname role disagree")
        if ray.get_runtime_context().get_node_id() != plan["node_id"]:
            raise ValueError("Hard node affinity was not honored")
        if plan.get("controller") and (hostname != settings["controller_worker"] or len(ray.get_gpu_ids()) != 16):
            raise ValueError("The dedicated controller must own all 16 GPUs of its designated Worker")
        cleanup_config = validate_ray_cleanup_config(state.get_system_config(), os.environ)
        locks = []
        try:
            for path in (f"/tmp/nav-env-pool-{settings['job_id']}.lock", SNAPSHOT_LOCK):
                lock = open(path, "a+")
                locks.append(lock)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            snapshot = archive_snapshot(settings["source_repo"], settings["source_sha"])
            environment = os.environ.copy()
            environment.update(settings["service_environment"])
            environment.update(
                NAV_POOL_DIR=settings["pool_dir"],
                NAV_POOL_SOURCE_SHA=settings["source_sha"],
                NAV_POOL_WORKER_ID=hostname,
                NAV_POOL_RANK=str(plan["rank"]),
                NAV_POOL_ROUTER_ONLY="1" if plan.get("router_only", False) else "0",
                CUDA_VISIBLE_DEVICES="",
                PYTHONDONTWRITEBYTECODE="1",
                TMPDIR=str(snapshot / ".tmp"),
                XDG_CACHE_HOME=str(snapshot / ".cache"),
            )
            if plan.get("controller"):
                environment.update(
                    CUDA_VISIBLE_DEVICES=",".join(str(int(i)) for i in ray.get_gpu_ids()),
                    NAV_CONTROLLER_DIRECTORY=str(Path(settings["pool_dir"]) / "controller"),
                    NAV_CONTROLLER_SOURCE_SHA=settings["source_sha"],
                )
            environment.pop("NAV_SERVICE_HOST", None)
            for path in (environment["TMPDIR"], environment["XDG_CACHE_HOME"]):
                Path(path).mkdir()
            logs = Path(settings["pool_dir"], "supervisor", plan["node_id"])
            logs.mkdir(parents=True, exist_ok=True)
            self.log = (logs / f"actor-{os.getpid()}.log").open("x")
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    str(snapshot / "verl/experimental/nav_agent/ray_pool_supervisor.py"),
                    "--worker",
                    "--expected-parent",
                    str(os.getpid()),
                    "--launcher",
                    str(
                        snapshot
                        / "scripts/nav_agent"
                        / ("start_training_controller.sh" if plan.get("controller") else "start_env_pool.sh")
                    ),
                    "--shutdown-seconds",
                    str(self.shutdown_seconds),
                ],
                env=environment,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=tuple(lock.fileno() for lock in locks),
            )
            self.identity = {
                **plan,
                "hostname": hostname,
                "actor_pid": os.getpid(),
                "guardian_pid": self.process.pid,
                "snapshot": str(snapshot),
                "source_sha": settings["source_sha"],
                "ray_version": ray.__version__,
                "ray_cleanup_config": cleanup_config,
                "status": "starting_not_accepted",
            }
        finally:
            for lock in reversed(locks):
                lock.close()

    def status(self) -> dict:
        code = self.process.poll()
        result = {**self.identity, "status": "running_not_accepted" if code is None else "exited", "exit_code": code}
        if self.identity.get("controller") and code is None:
            try:
                identity = json.loads((Path(self.controller_directory) / "identity.json").read_text())
                with build_opener(ProxyHandler({})).open(identity["url"] + "/health", timeout=3) as response:
                    result["model_ready"] = response.status == 200
                result["controller_url"] = identity["url"] + "/v1"
            except (OSError, ValueError, KeyError, TypeError):
                result["model_ready"] = False
        return result

    def stop(self) -> dict:
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            self.process.send_signal(signal.SIGCONT)
            self.process.wait(timeout=self.shutdown_seconds + 10)
        if self.log is not None:
            self.log.close()
        return self.status()


def _record_discovery(path: Path, states: dict) -> None:
    try:
        with path.open("a") as events:
            events.write(json.dumps({"time": time.time(), "nodes": states}, sort_keys=True) + "\n")
    except OSError:
        LOG.warning("Could not write Ray pool discovery; retrying on the next poll", exc_info=True)


def _kill_actor(ray, actor) -> None:
    try:
        ray.kill(actor, no_restart=True)
    except Exception:
        LOG.warning(
            "Could not kill the removed/failed actor; its guardian still owns parent-death cleanup", exc_info=True
        )


def supervise(settings: dict, *, poll_seconds: float = 2) -> None:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    ray.init(address="auto", namespace=f"nav-env-pool-{settings['job_id']}")
    remote = ray.remote(
        num_cpus=0,
        num_gpus=0,
        max_restarts=0,
        max_task_retries=0,
        runtime_env={"env_vars": {"RAY_kill_child_processes_on_worker_exit": "false"}},
    )(NodeService)
    actors, pending, states = {}, {}, {}
    logs = Path(settings["pool_dir"], "supervisor")
    logs.mkdir(parents=True, exist_ok=True)
    lock = (logs / "driver.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    metrics_monitor = None
    try:
        if settings.get("tensorboard_dir"):
            spec = importlib.util.spec_from_file_location(
                "nav_render_metrics", Path(__file__).with_name("render_metrics.py")
            )
            metrics_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(metrics_module)
            metrics_monitor = metrics_module.RenderMetricsMonitor(
                Path(settings["pool_dir"]) / "registry",
                settings["tensorboard_dir"],
                logs,
            ).start()
        discovery = logs / f"discovery-{time.time_ns()}.jsonl"
        try:
            while not stopping.is_set():
                plans = node_plan(
                    ray.nodes(),
                    gpu_workers_only=settings.get("gpu_workers_only", False),
                    controller_worker=settings.get("controller_worker"),
                    environment_workers=settings.get("environment_workers"),
                )
                for node_id, plan in plans.items():
                    if node_id not in actors and node_id not in states:
                        actor = remote.options(
                            num_gpus=16 if plan.get("controller") else 0,
                            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
                        ).remote(settings, plan)
                        actors[node_id] = actor
                        pending[actor.status.remote()] = node_id
                        states[node_id] = {**plan, "status": "starting_not_accepted"}
                for node_id in set(actors) - set(plans):
                    _kill_actor(ray, actors.pop(node_id))
                    states[node_id] = {**states[node_id], "status": "node_lost"}
                ready, _ = ray.wait(list(pending), num_returns=len(pending), timeout=0) if pending else ([], [])
                for ref in ready:
                    node_id = pending.pop(ref)
                    try:
                        result = ray.get(ref)
                        states[node_id] = result
                        if result["exit_code"] is not None:
                            raise RuntimeError(f"Pool service exited on {node_id}: {result}")
                    except Exception as exc:
                        states[node_id] = {**states[node_id], "status": "failed", "error": str(exc)}
                        if node_id in plans and (plans[node_id]["rank"] == 0 or plans[node_id].get("controller")):
                            _record_discovery(discovery, states)
                            raise
                        if node_id in actors:
                            _kill_actor(ray, actors.pop(node_id))
                        LOG.warning("Isolated failed Ray worker %s: %s", node_id, exc)
                inflight = set(pending.values())
                for node_id, actor in actors.items():
                    if node_id not in inflight:
                        pending[actor.status.remote()] = node_id
                _record_discovery(discovery, states)
                stopping.wait(poll_seconds)
        finally:
            _record_discovery(discovery, states)
    finally:
        if metrics_monitor is not None:
            metrics_monitor.close()
        try:
            refs = []
            for actor in actors.values():
                try:
                    refs.append(actor.stop.remote())
                except Exception:
                    LOG.exception("Could not request actor cleanup")
            if refs:
                ready, remaining = ray.wait(refs, num_returns=len(refs), timeout=settings["shutdown_seconds"] + 20)
                for ref in ready:
                    try:
                        ray.get(ref)
                    except Exception:
                        LOG.exception("Actor reported a cleanup failure")
                if remaining:
                    LOG.error("%s actor cleanup RPCs did not finish before the deadline", len(remaining))
        finally:
            for actor in actors.values():
                _kill_actor(ray, actor)
            ray.shutdown()
            lock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo")
    parser.add_argument("--source-sha")
    parser.add_argument("--pool-root")
    parser.add_argument("--job-id")
    parser.add_argument(
        "--gpu-workers-only",
        action="store_true",
        help="Run CPU environments on GPU Workers and only the router on the Head",
    )
    parser.add_argument("--shutdown-seconds", type=float, default=30)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--expected-parent", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--launcher", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.shutdown_seconds <= 0 or args.shutdown_seconds > 300:
        parser.error("shutdown-seconds must be in (0, 300]")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.worker:
        if not args.expected_parent or not args.launcher:
            parser.error("The internal worker requires its parent and launcher")
        raise SystemExit(worker_guardian(args.expected_parent, args.launcher, args.shutdown_seconds))
    if args.expected_parent is not None:
        _prctl(1, signal.SIGTERM)
        if os.getppid() != args.expected_parent:
            raise RuntimeError("Training shell exited before supervisor startup")
    if not args.source_repo or not args.source_sha or not args.pool_root:
        parser.error("source-repo, source-sha and pool-root are required")
    job_id = job_from_hostname(socket.gethostname())
    if args.job_id is not None and args.job_id != job_id:
        parser.error("Explicit job-id does not match this DLC hostname")
    if not re.fullmatch(r"[0-9a-f]{64}", args.source_sha):
        parser.error("source-sha must be a full source SHA-256")
    settings = {
        "job_id": job_id,
        "source_repo": str(Path(args.source_repo).resolve(strict=True)),
        "source_sha": args.source_sha,
        "pool_dir": str(Path(args.pool_root).resolve() / job_id),
        "shutdown_seconds": args.shutdown_seconds,
        "gpu_workers_only": args.gpu_workers_only,
        "environment_workers": (
            [f"{job_id}-worker-{rank}" for rank in range(int(os.environ["NAV_TRAINING_ENV_WORKERS"]))]
            if os.environ.get("NAV_TRAINING_ENV_WORKERS")
            else None
        ),
        "controller_worker": (
            f"{job_id}-worker-{int(os.environ['NAV_TRAINING_CONTROLLER_WORKER'])}"
            if os.environ.get("NAV_TRAINING_CONTROLLER_WORKER")
            else None
        ),
        "tensorboard_dir": os.environ.get("TENSORBOARD_DIR"),
        "service_environment": {key: os.environ[key] for key in SERVICE_ENV if key in os.environ},
    }
    supervise(settings)


if __name__ == "__main__":
    main()
