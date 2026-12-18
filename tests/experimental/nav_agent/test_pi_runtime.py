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

"""The official evaluator's published result must settle on disk before cleanup."""

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "verl/experimental/nav_agent/pi_runtime.py"
SPEC = importlib.util.spec_from_file_location("nav_pi_runtime_test", SOURCE)
runtime_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime_module)
RESULT = {"state": "finished", "reason": "stop", "metrics": {"success": 1.0, "spl": 0.75}}


def session_fixture(tmp_path):
    events = []
    session = SimpleNamespace(directory=tmp_path, cancelled=threading.Event())
    session.log = lambda event, **fields: events.append((event, fields))
    (tmp_path / "controller").mkdir()
    controller = SimpleNamespace(poll=lambda: None, returncode=None)
    runtime = runtime_module.PiRuntime(tmp_path, "http://renderer")
    return runtime, session, controller, events


@pytest.mark.parametrize("contents", [None, "", '{"state":', json.dumps({**RESULT, "reason": "different"})])
def test_missing_partial_or_mismatched_evaluator_times_out_without_rewriting(tmp_path, contents):
    runtime, session, controller, events = session_fixture(tmp_path)
    path = tmp_path / "controller/evaluator.json"
    if contents is not None:
        path.write_text(contents)
    with pytest.raises(TimeoutError, match="Official evaluator file was not persisted"):
        runtime._wait_evaluator_file(session, controller, RESULT, timeout=0.06)
    assert events == [("evaluator_result", {"result": RESULT})]
    assert path.read_text() == contents if contents is not None else not path.exists()


def test_cancel_interrupts_file_wait_and_retains_official_result(tmp_path):
    runtime, session, controller, events = session_fixture(tmp_path)
    cancel = threading.Timer(0.02, session.cancelled.set)
    cancel.start()
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="Navigation session cancelled"):
            runtime._wait_evaluator_file(session, controller, RESULT)
    finally:
        cancel.join(timeout=1)
    assert time.monotonic() - started < 1
    assert events == [("evaluator_result", {"result": RESULT})]
    assert not (tmp_path / "controller/evaluator.json").exists()


def test_controller_exit_is_not_reported_as_persisted(tmp_path):
    runtime, session, controller, events = session_fixture(tmp_path)
    (tmp_path / "controller/evaluator.json").write_text(json.dumps(RESULT))
    controller.poll = lambda: 17
    controller.returncode = 17
    with pytest.raises(RuntimeError, match="controller exited with status 17"):
        runtime._wait_evaluator_file(session, controller, RESULT)
    assert events == [("evaluator_result", {"result": RESULT})]


@pytest.mark.parametrize("setting", ["single-view", "three-view", "four-view"])
@pytest.mark.parametrize("tool_budget", [None, 50])
def test_actual_runtime_waits_for_original_writer_before_stopping_controller(
    tmp_path, monkeypatch, tool_budget, setting
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "WorldWalker-Harness/src"))
    monkeypatch.setenv("WORLDWALKER_VIEW_SETTING", setting)
    from worldwalker_harness.simulators.four_views import TOOL_VIEW_SETTINGS

    order = []
    session = SimpleNamespace(
        directory=tmp_path,
        cancelled=threading.Event(),
        payload={
            "episode": {"episode_id": "1", "episode_uid": "uid", "split": "train", "scene": "scene"},
            "instruction": "Go forward",
            "model": {"id": "qwen3.6-35b-a3b"},
            "controller_model_url": "http://controller/v1",
        },
        bridge_url="http://bridge/v1",
    )
    result_logged = threading.Event()
    if tool_budget is not None:
        session.payload["max_tool_calls"] = tool_budget
    monkeypatch.setenv("VLN_BATCH_MAX_TOOL_CALLS", "999")
    session_events = []

    def log(event, **fields):
        session_events.append((event, fields))
        order.append(event)
        if event == "evaluator_result":
            result_logged.set()

    session.log = log
    runtime = runtime_module.PiRuntime(tmp_path, "http://renderer")
    monkeypatch.setattr(runtime, "validate_source", lambda *args: None)
    config = ModuleType("worldwalker_harness.evaluation.config")
    config.CONTROLLER_CONFIG = {}
    workspace_module = ModuleType("worldwalker_harness.evaluation.workspace")

    def new_workspace(run, path, *args, **kwargs):
        (path / ".runtime").mkdir(parents=True)
        (path / ".runtime/agent-result.json").write_text(json.dumps({"termination": "normal"}))

    workspace_module.new_workspace = new_workspace
    monkeypatch.setitem(sys.modules, "worldwalker_harness.evaluation.config", config)
    monkeypatch.setitem(sys.modules, "worldwalker_harness.evaluation.workspace", workspace_module)
    controller = SimpleNamespace(pid=101, poll=lambda: None, returncode=None)
    agent = SimpleNamespace(pid=102, poll=lambda: 0, returncode=0)
    processes = iter((controller, agent))

    def popen(*args, **kwargs):
        assert kwargs["env"]["VLN_BATCH_MAX_TOOL_CALLS"] == str(tool_budget or 100)
        assert kwargs["env"]["DEMO_MAX_TOOL_CALLS"] == "10"
        return next(processes)

    monkeypatch.setattr(runtime_module.subprocess, "Popen", popen)
    path = tmp_path / "controller/evaluator.json"
    finish_requested = False
    writer_errors = []

    def writer():
        try:
            assert result_logged.wait(2), "Runtime never recorded the official HTTP result"
            # A real writer first creates/truncates, then publishes partial JSON,
            # then closes its completed JSON. The runtime must tolerate each.
            time.sleep(0.02)
            path.write_text('{"state":')
            order.append("file_partial")
            time.sleep(0.06)
            path.write_text(json.dumps(RESULT))
            order.append("file_complete")
        except BaseException as exc:
            writer_errors.append(exc)

    thread = threading.Thread(target=writer)

    def request(url, token, payload=None, timeout=None):
        nonlocal finish_requested
        if url.endswith("/batch-finish"):
            finish_requested = True
            path.write_text("")
            thread.start()
            return {}
        if url.endswith("/batch-result"):
            return RESULT if finish_requested else {"state": "pending"}
        if url.endswith("/status"):
            return {"status": "idle", "episode_generation": 2}
        if url.endswith("/frame-snapshot"):
            return {"ok": True, "source": {"episode_id": "1", "scene": "scene", "seq": 3}}
        if url.endswith("/four-view-snapshot?setting=" + setting):
            return {
                "ok": True,
                "source": {"episode_id": "1", "scene": "scene", "seq": 3, "episode_generation": 2},
                "hfov": 90,
                "views": [
                    {"view": view, "image_data": "data:image/jpeg;base64,cmF3"} for view in TOOL_VIEW_SETTINGS[setting]
                ],
            }
        if url.endswith("/batch-config"):
            return {"config": {}, "model_endpoint": ["http://controller/v1", "Qwen3.6-35B"]}
        raise AssertionError(url)

    monkeypatch.setattr(runtime_module, "request_json", request)

    def stop(process):
        if process is controller:
            assert json.loads(path.read_text()) == RESULT, "Controller stopped before its original file was complete"
            order.append("stop_controller")
        else:
            order.append("stop_agent")

    monkeypatch.setattr(runtime_module, "stop_process_group", stop)
    try:
        result = runtime(session)
    finally:
        result_logged.set()
        if thread.ident is not None:
            thread.join(timeout=3)
    assert not thread.is_alive() and not writer_errors
    assert result["status"] == "completed" and result["evaluator"] == RESULT
    assert next(fields["result"] for event, fields in session_events if event == "evaluator_result") == RESULT
    assert order.index("evaluator_result") < order.index("file_partial") < order.index("file_complete")
    assert order.index("file_complete") < order.index("evaluator_persisted") < order.index("stop_controller")
