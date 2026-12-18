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


from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def request_json(url, token, payload=None, timeout=15):
    headers = {"X-VLN-Batch-Token": token}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    with build_opener(ProxyHandler({})).open(Request(url, data=data, headers=headers), timeout=timeout) as response:
        return json.load(response)


def stop_process_group(process):
    if process is None:
        return
    for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            continue
        break
    process.wait(timeout=5)


class PiRuntime:
    def __init__(self, nav_root, render_url, *, node="node", startup_timeout=900, objectnav_render_url=None):
        self.nav_root = Path(nav_root).resolve(strict=True)
        self.render_url = render_url
        self.objectnav_render_url = objectnav_render_url
        self.objectnav_catalog = None
        self.node = node
        self.startup_timeout = startup_timeout
        self.source_cache = {}
        self.source_lock = threading.Lock()

    def validate_source(self, meta, instruction):
        if __package__:
            from .data import validate_nav_episode
        else:
            from data import validate_nav_episode
        validate_nav_episode(meta)
        if meta["dataset"] in ("hm3d_v2", "hm3d_ovon"):
            if __package__:
                from .objectnav_data import load_catalog, resolve_episode
            else:
                from objectnav_data import load_catalog, resolve_episode
            with self.source_lock:
                if self.objectnav_catalog is None:
                    self.objectnav_catalog, _ = load_catalog()
                return resolve_episode(meta, instruction, self.objectnav_catalog)
        source = Path(meta["source_path"]).resolve(strict=True)
        stat = source.stat()
        identity = (str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, meta["source_sha256"])
        with self.source_lock:
            episodes = self.source_cache.get(identity)
            if episodes is None:
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                if digest != meta["source_sha256"]:
                    raise ValueError("Dataset source SHA256 no longer matches Parquet")
                with gzip.open(source, "rt", encoding="utf-8") as stream:
                    raw = json.load(stream)["episodes"]
                episodes = {str(episode["episode_id"]): episode for episode in raw}
                if len(episodes) != len(raw):
                    raise ValueError("Duplicate episode IDs in authoritative dataset")
                after = source.stat()
                if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                ):
                    raise ValueError("Dataset changed during source validation")
                self.source_cache[identity] = episodes
        authoritative = episodes[meta["episode_id"]]
        for field in ("scene_id", "start_position", "start_rotation"):
            if authoritative[field] != meta[field]:
                raise ValueError(f"Parquet {field} differs from authoritative episode")
        if authoritative["instruction"]["instruction_text"] != instruction:
            raise ValueError("Instruction differs from authoritative episode")
        from worldwalker_harness.paths import VLN_DATA

        expected = (
            VLN_DATA
            / "datasets"
            / meta["dataset"]
            / meta["split"]
            / (f"{meta['split']}_guide.json.gz" if meta["dataset"] == "rxr" else f"{meta['split']}.json.gz")
        )
        if expected.resolve(strict=True) != source:
            raise ValueError("Source path is not the pinned WorldWalker-Harness catalogue")
        return authoritative

    def _wait_evaluator_file(self, session, controller, result, *, timeout=10):
        session.log("evaluator_result", result=result)
        path = session.directory / "controller/evaluator.json"
        deadline = time.monotonic() + timeout
        detail = "file has not been read"
        while True:
            self.check_alive(session, controller)
            try:
                persisted = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                detail = f"{type(exc).__name__}: {exc}"
            else:
                if persisted == result:
                    self.check_alive(session, controller)
                    session.log("evaluator_persisted", path=str(path))
                    return
                detail = "file JSON differs from the official /batch-result response"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Official evaluator file was not persisted within {timeout}s: {path}; {detail}")
            session.cancelled.wait(min(0.05, remaining))

    def __call__(self, session):
        from worldwalker_harness.evaluation.config import CONTROLLER_CONFIG
        from worldwalker_harness.evaluation.workspace import new_workspace
        from worldwalker_harness.simulators.four_views import (
            BATCH_SNAPSHOT_TIMEOUT,
            TOOL_VIEW_SETTINGS,
            validate_snapshot,
        )

        payload = session.payload
        meta = payload["episode"]
        authoritative = self.validate_source(meta, payload["instruction"])
        dataset = meta.get("dataset", "r2r")
        objectnav = dataset in ("hm3d_v2", "hm3d_ovon")
        render_url = self.objectnav_render_url if objectnav else self.render_url
        if not render_url:
            raise ValueError("ObjectNav requires an ObjectNav mesh renderer")
        workspace = session.directory / "workspace"
        tool_setting = os.environ.get("WORLDWALKER_VIEW_SETTING", "single-view")
        if tool_setting not in TOOL_VIEW_SETTINGS:
            raise ValueError("Unsupported WorldWalker view setting")
        new_workspace(session.directory, workspace, tool_setting, isolation="workspace-public-https-v3")
        controller_output = session.directory / "controller"
        controller_output.mkdir()
        token = os.urandom(32).hex()
        model = payload["model"]
        env = os.environ.copy()
        for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE"):
            env.pop(key, None)
        for key in ("VLN_BATCH_POLICY", "VLN_TEST_MODEL_ID", "VLN_TEST_MODEL_BASE"):
            env.pop(key, None)
        env.update(
            NAV_AGENT_NAV_ROOT=str(self.nav_root),
            NAV_AGENT_CONTEXT_WINDOW=str(model.get("context_window", 131072)),
            NAV_AGENT_MAX_TOKENS=str(model.get("max_tokens", 16384)),
            VLN_BATCH_TOKEN=token,
            VLN_BATCH_OUTPUT=str(controller_output),
            VLN_BATCH_MODEL_URL=session.bridge_url,
            VLN_BATCH_CONTROLLER_MODEL_URL=payload["controller_model_url"],
            VLN_BATCH_MODEL_PROVIDER="sglang-local",
            VLN_BATCH_MODEL_ID=model["id"],
            VLN_HABITAT_RENDER_URL=render_url,
            VLN_RENDER_MODE="batch",
            VLN_RENDER_RETRY="1",
            VLN_BATCH_SEED=str(payload.get("seed", 0)),
            VLN_BATCH_INSTRUCTION=payload["instruction"],
            VLN_BATCH_MAX_TOOL_CALLS=str(payload.get("max_tool_calls", 100)),
            VLN_BATCH_TOOL_SETTING=tool_setting,
            VLN_BATCH_THINKING_LEVEL="medium",
            VLN_BATCH_ISOLATION="workspace-public-https-v3",
            VLN_BATCH_WORKSPACE=str(workspace),
            DEMO_CONFIG=str(self.nav_root / "configs/simulator.yaml"),
            DEMO_DEFAULT_MODEL="qwen35b",
            DEMO_DEFAULT_DRIVER="react",
            DEMO_DEFAULT_MODE="think",
            DEMO_MAX_TOOL_CALLS="10",
            DEMO_BACKEND="rxr" if dataset == "rxr" else "habitat",
            RXR_LANGUAGES="*",
            RXR_ROLES="guide",
            DEMO_SYSPROMPT_FILE=str(session.directory / "unused-prompt"),
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            TMPDIR=str(session.directory / "tmp"),
            XDG_CACHE_HOME=str(session.directory / "cache"),
            PYTHONPATH=str(self.nav_root / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
        )
        if objectnav:
            from worldwalker_harness.evaluation.objectnav_batch import controller_environment

            env.update(controller_environment(authoritative, controller_output, render_url))
        if model["id"] not in ("qwen3.6-35b-a3b", "qwen3.5-122b-a10b"):
            checkpoint_bases = {
                "WorldWalker-SFT-35B-A3B": "qwen3.6-35b-a3b",
                "WorldWalker-SFT-122B-A10B": "qwen3.5-122b-a10b",
            }
            env.update(
                VLN_TEST_MODEL_ID=model["id"],
                VLN_TEST_MODEL_BASE=checkpoint_bases.get(model["id"], "qwen3.5-122b-a10b"),
            )
        else:
            env.pop("VLN_TEST_MODEL_ID", None)
            env.pop("VLN_TEST_MODEL_BASE", None)
        for key in ("TMPDIR", "XDG_CACHE_HOME"):
            Path(env[key]).mkdir()
        private_hosts = ["127.0.0.1", "localhost"]
        from urllib.parse import urlsplit

        private_hosts += [urlsplit(url).hostname for url in (render_url, payload["controller_model_url"])]
        env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, private_hosts))
        controller = agent = None
        controller_log = agent_log = None
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
                url = f"http://127.0.0.1:{port}"
                env.update(PI_VLN_URL=url, VLN_BATCH_LISTEN_FD=str(listener.fileno()))
                command = [
                    "bash",
                    str(self.nav_root / "scripts/console.sh"),
                    str(port),
                    "--split",
                    meta["split"],
                    "--scene",
                    ("rxr-" if dataset == "rxr" else "") + meta["scene"],
                    "--episode_id",
                    meta["episode_id"],
                    "--out",
                    str(controller_output),
                ]
                controller_log = (session.directory / "controller.log").open("w")
                controller = subprocess.Popen(
                    command,
                    stdout=controller_log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                    pass_fds=(listener.fileno(),),
                )
            deadline = time.monotonic() + self.startup_timeout
            while True:
                self.check_alive(session, controller)
                state = frame = None
                try:
                    evaluation = request_json(url + "/batch-result", token)
                    if evaluation.get("state") == "failed":
                        raise RuntimeError("Simulator rejected episode: " + json.dumps(evaluation))
                    state = request_json(url + "/status", token)
                    frame = request_json(url + "/frame-snapshot", token)
                except (OSError, ValueError):
                    pass
                if frame and frame.get("ok") and state.get("status") == "idle":
                    if str(frame["source"]["episode_id"]) != meta["episode_id"] or not frame["source"][
                        "scene"
                    ].endswith(meta["scene"]):
                        raise RuntimeError("Simulator loaded wrong episode")
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Private navigation controller readiness timed out")
                session.cancelled.wait(0.5)
            observed = request_json(
                url + "/four-view-snapshot?setting=" + tool_setting, token, timeout=BATCH_SNAPSHOT_TIMEOUT
            )
            validate_snapshot(observed, tool_setting, frame["source"], state["episode_generation"])
            frame = observed
            actual = request_json(url + "/batch-config", token)
            if any(actual["config"].get(key) != value for key, value in CONTROLLER_CONFIG.items()):
                raise RuntimeError("Controller config differs from the evaluation contract")
            endpoint, actual_model = actual["model_endpoint"]
            normalize = lambda value: value.rstrip("/").removesuffix("/v1")
            if normalize(endpoint) != normalize(payload["controller_model_url"]) or actual_model != "Qwen3.6-35B":
                raise RuntimeError("Controller model binding mismatch")
            (controller_output / "runtime-config.json").write_text(json.dumps(actual, ensure_ascii=False, indent=2))
            (controller_output / "initial-frame.json").write_text(json.dumps(frame, ensure_ascii=False))
            session.log("controller_ready", pid=controller.pid, config=actual)
            agent_log = (session.directory / "agent-events.jsonl").open("w")
            agent = subprocess.Popen(
                [self.node, str(Path(__file__).with_name("pi_entry.mjs"))],
                cwd=workspace,
                env=env,
                stdout=agent_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while agent.poll() is None:
                self.check_alive(session, controller)
                session.cancelled.wait(0.25)
            report_path = workspace / ".runtime/agent-result.json"
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            if agent.returncode or report.get("termination") not in ("normal", "tool_limit"):
                raise RuntimeError("pi-agent did not finish normally: " + json.dumps(report))
            request_json(url + "/batch-finish", token, {})
            deadline = time.monotonic() + 180
            while True:
                self.check_alive(session, controller)
                result = request_json(url + "/batch-result", token)
                if result.get("state") in ("finished", "failed"):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Official STOP scoring timed out")
                session.cancelled.wait(0.25)
            self._wait_evaluator_file(session, controller, result)
            if result.get("state") != "finished" or result.get("reason") != "stop":
                raise RuntimeError("Official evaluator failed: " + json.dumps(result))
            metrics = result.get("metrics", {})
            if any(
                not isinstance(metrics.get(key), int | float) or not math.isfinite(metrics[key])
                for key in ("success", "spl")
            ):
                raise RuntimeError("Official success/SPL metrics missing or non-finite")
            return {
                "status": "completed",
                "metrics": metrics,
                "agent": report,
                "evaluator": result,
                "episode_uid": meta["episode_uid"],
                "artifact_dir": str(session.directory),
            }
        finally:
            try:
                stop_process_group(agent)
            finally:
                stop_process_group(controller)
                if agent_log:
                    agent_log.close()
                if controller_log:
                    controller_log.close()

    @staticmethod
    def check_alive(session, controller):
        if session.cancelled.is_set():
            raise RuntimeError("Navigation session cancelled")
        if controller.poll() is not None:
            raise RuntimeError(f"Navigation controller exited with status {controller.returncode}")
