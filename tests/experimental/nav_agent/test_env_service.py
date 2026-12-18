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

"""Real HTTP tests: pi's local bridge waits while a remote worker pulls work."""

import hashlib
import importlib.util
import json
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SOURCE = Path(__file__).resolve().parents[3] / "verl/experimental/nav_agent/env_service.py"
SPEC = importlib.util.spec_from_file_location("nav_env_service_test", SOURCE)
gateway = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gateway)


class FakePi:
    def __init__(self, read_timeout=10):
        self.read_timeout = read_timeout

    def __call__(self, session):
        body = {
            "model": session.payload["model"]["id"],
            "stream": True,
            "messages": [{"role": "user", "content": "<tool_response>\nimage\n</tool_response>"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "vln_move",
                        "description": "Move",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "point": {
                                    "type": "array",
                                    "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                                    "minItems": 2,
                                    "maxItems": 2,
                                }
                            },
                        },
                        "strict": False,
                    },
                }
            ],
        }
        session.original_request = body
        request = Request(
            session.bridge_url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=self.read_timeout) as response:
            session.headers_received = threading.Event()
            session.headers_received.set()
            session.stream_result = response.read().decode()
        return {"status": "completed", "metrics": {"success": 1.0, "spl": 0.75}}


class GatewayTests(unittest.TestCase):
    def test_native_mode_removes_runtime_artifacts_without_archiving_or_changing_reward(self):
        observed = {}

        def runtime(session):
            observed["directory"] = session.directory
            (session.directory / "workspace").mkdir()
            (session.directory / "workspace/image.jpg").write_bytes(b"temporary observation")
            session.log("model_request", body={"messages": ["large history"]})
            assert not (session.directory / "events.jsonl").exists()
            return {"status": "completed", "metrics": {"success": 1.0, "spl": 0.75}}

        self.manager.runtime = runtime
        self.create("native", archive_contents=["native"])
        session = self.manager.get("native")
        assert session.finished.wait(3)
        cleanup = self.call("/sessions/native", method="DELETE")
        assert cleanup["finished"] and cleanup["artifact_dir"] is None
        assert cleanup["archive"]["retained"] is False
        assert cleanup["archive"]["runtime_finished"] is True
        assert cleanup["archive"]["complete"] is False
        assert not observed["directory"].parent.exists()
        assert list(Path(self.directory.name).iterdir()) == []
        assert session.result["metrics"] == {"success": 1.0, "spl": 0.75}

    def test_native_mode_cleans_failed_runtime_and_preserves_error_in_memory(self):
        observed = {}

        def runtime(session):
            observed["directory"] = session.directory
            (session.directory / "partial").write_text("failed runtime artifact")
            raise RuntimeError("renderer failed")

        self.manager.runtime = runtime
        self.create("native-failed", archive_contents="native")
        session = self.manager.get("native-failed")
        assert session.finished.wait(3)
        assert session.result["status"] == "failed"
        assert session.result["error"]["message"] == "renderer failed"
        assert not observed["directory"].parent.exists()
        assert list(Path(self.directory.name).iterdir()) == []

    def test_native_cancellation_waits_for_runtime_exit_before_removing_workspace(self):
        observed = {}
        started = threading.Event()

        def runtime(session):
            observed["directory"] = session.directory
            (session.directory / "workspace").mkdir()
            started.set()
            assert session.cancelled.wait(3)
            assert session.directory.exists(), "cleanup must wait for the runtime's finally block"
            observed["exited"] = True
            return {"status": "cancelled", "metrics": {}}

        self.manager.runtime = runtime
        self.create("native-cancelled", archive_contents="native")
        assert started.wait(3)
        cleanup = self.call("/sessions/native-cancelled", method="DELETE")
        assert cleanup["finished"] and observed["exited"]
        assert not observed["directory"].parent.exists()

    def test_unknown_archive_contents_fail_before_creating_session(self):
        with self.assertRaises(HTTPError) as raised:
            self.create("bad-policy", archive_contents="token")
        assert raised.exception.code == 400
        assert not self.manager.sessions
        assert list(Path(self.directory.name).iterdir()) == []

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.manager = gateway.SessionManager(FakePi(), Path(self.directory.name), capacity=1, request_timeout=3)
        self.server = gateway.make_server(self.manager, heartbeat_interval=0.02)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.origin = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.manager.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.directory.cleanup()

    def call(self, path, data=None, method=None):
        request = Request(
            self.origin + path,
            data=None if data is None else json.dumps(data).encode(),
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    def create(self, name, **extra):
        payload = {
            "session_id": name,
            "episode": {},
            "instruction": "Go to the chair",
            "controller_model_url": "http://35b:9000/v1",
            "model": {"id": "qwen3.5-2b"},
            "seed": 0,
        }
        payload.update(extra)
        self.call("/sessions", payload)
        return payload

    def response(self):
        return {
            "id": "chatcmpl-test",
            "model": "qwen3.5-2b",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "turn left",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "vln_move", "arguments": '{"instruction":"向左转90度"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

    def test_slow_cpfs_creation_does_not_block_existing_poll_or_cleanup(self):
        self.manager.runtime = lambda _: {"status": "completed", "metrics": {"success": 1}}
        payload = self.create("settled")
        self.assertTrue(self.manager.get("settled").finished.wait(2))
        entered, release = threading.Event(), threading.Event()
        original = gateway.archive.begin_environment_archive

        def slow_begin(directory, session_id):
            if session_id == "slow-create":
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("test did not release creation")
            return original(directory, session_id)

        with patch.object(gateway.archive, "begin_environment_archive", slow_begin), ThreadPoolExecutor(4) as pool:
            try:
                new_payload = {**payload, "session_id": "slow-create"}
                created = pool.submit(self.call, "/sessions", new_payload)
                self.assertTrue(entered.wait(2))
                duplicate = pool.submit(self.call, "/sessions", new_payload)
                polled = pool.submit(self.call, "/sessions/settled/next?timeout=0")
                self.assertEqual(polled.result(timeout=1)["type"], "terminal")
                cleaned = pool.submit(self.call, "/sessions/settled?timeout=0", None, "DELETE")
                self.assertTrue(cleaned.result(timeout=1)["finished"])
            finally:
                release.set()
            self.assertEqual(created.result(timeout=2)["session_id"], duplicate.result(timeout=2)["session_id"])
        self.assertEqual(len(self.manager.sessions), 2)

    def test_http_pull_bridge_sse_and_duplicate_callback(self):
        payload = self.create("one")
        self.assertEqual(self.call("/sessions", payload)["session_id"], "one")
        pending = self.call("/sessions/one/next?timeout=2")
        self.assertEqual(pending["body"]["messages"][0]["content"], "<tool_response>\nimage\n</tool_response>")
        self.assertEqual(pending["body"]["tools"][0]["function"]["name"], "vln_move")
        original = self.manager.get("one").original_request
        self.assertEqual(json.dumps(pending["body"]), json.dumps(original))
        events = (Path(self.directory.name) / "one/events.jsonl").read_text().splitlines()
        recorded = next(json.loads(line)["body"] for line in events if json.loads(line)["event"] == "model_request")
        self.assertEqual(json.dumps(recorded), json.dumps(original))
        # Idempotency still ignores object field order; transport must not.
        reversed_body = dict(reversed(list(original.items())))
        self.assertEqual(gateway.canonical(reversed_body), gateway.canonical(original))
        self.assertEqual(self.call("/sessions/one/next?timeout=0"), pending)
        callback = {"response": self.response()}
        endpoint = "/sessions/one/responses/" + pending["request_id"]
        self.assertFalse(self.call(endpoint, callback)["duplicate"])
        self.assertTrue(self.call(endpoint, callback)["duplicate"])
        terminal = self.call("/sessions/one/next?timeout=2")
        self.assertEqual(terminal["result"]["metrics"]["spl"], 0.75)
        session = self.manager.get("one")
        self.assertIn('"index": 0', session.stream_result)
        self.assertIn('"reasoning_content": "turn left"', session.stream_result)
        self.assertTrue(session.stream_result.endswith("data: [DONE]\n\n"))
        # A completed session keeps no image-bearing prompt or complete model
        # callbacks in RAM; identical/different callback checks still work.
        self.assertIsNone(session.pending)
        self.assertIsNone(session.response)
        self.assertEqual(len(session.responses[pending["request_id"]]), 64)
        self.assertNotIn("turn left", json.dumps(session.responses))
        self.assertTrue(self.call(endpoint, callback)["duplicate"])
        callback["response"]["choices"][0]["message"]["content"] = "different"
        with self.assertRaises(HTTPError) as raised:
            self.call(endpoint, callback)
        self.assertEqual(raised.exception.code, 409)

    def test_cancellation_releases_slot_and_does_not_end_another_session(self):
        self.create("first")
        self.assertEqual(self.call("/sessions/first/next?timeout=2")["type"], "model_request")
        self.create("second")
        self.assertEqual(self.call("/sessions/second/next?timeout=0")["status"], "queued")
        self.call("/sessions/first", method="DELETE")
        self.assertEqual(self.call("/sessions/first/next?timeout=0")["result"]["status"], "cancelled")
        request = self.call("/sessions/second/next?timeout=2")
        self.assertEqual(request["type"], "model_request")
        self.call("/sessions/second/responses/" + request["request_id"], {"response": self.response()})
        self.assertEqual(self.call("/sessions/second/next?timeout=2")["result"]["status"], "completed")

    def test_engineering_error_and_unknown_callback_are_isolated(self):
        self.create("failed")
        request = self.call("/sessions/failed/next?timeout=2")
        with self.assertRaises(HTTPError) as raised:
            self.call("/sessions/failed/responses/not-admitted", {"response": self.response()})
        self.assertEqual(raised.exception.code, 409)
        error = {"type": "context_length_exceeded", "message": "131072 tokens exceeded", "token_count": 140000}
        self.call("/sessions/failed/responses/" + request["request_id"], {"error": error})
        result = self.call("/sessions/failed/next?timeout=0")["result"]
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["metrics"], {})
        self.assertEqual(result["error"], error)
        self.assertTrue(self.call("/health")["ok"])
        events = (Path(self.directory.name) / "failed/events.jsonl").read_text()
        self.assertIn("context_length_exceeded", events)
        self.assertTrue(self.manager.get("failed").finished.wait(2))
        stream = self.manager.get("failed").stream_result
        error_events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith('data: {"error"')]
        self.assertEqual(error_events, [{"error": error}])
        self.assertNotIn("HTTP/1.1 503", stream)
        self.assertIsNone(self.manager.get("failed").pending)
        self.assertIsNone(self.manager.get("failed").response)

    def test_model_timeout_returns_terminal_and_releases_capacity(self):
        self.manager.request_timeout = 0.15
        self.create("timeout")
        self.manager.get("timeout").finished.wait(2)
        result = self.call("/sessions/timeout/next?timeout=0")["result"]
        self.assertEqual(result["error"]["type"], "model_request_timeout")
        session = self.manager.get("timeout")
        self.assertGreater(session.stream_result.count(": waiting for model"), 1)
        self.assertIn('"type": "model_request_timeout"', session.stream_result)
        self.assertIsNone(session.pending)
        self.assertIsNone(session.response)
        self.assertTrue(self.manager.slots.acquire(blocking=False))
        self.manager.slots.release()

    def test_worker_lease_survives_update_but_expires_after_worker_loss(self):
        self.manager.request_timeout = 0.3
        self.create("lease")
        pending = self.call("/sessions/lease/next?timeout=2")
        session = self.manager.get("lease")
        path = "/sessions/lease/heartbeats/" + pending["request_id"]
        for _ in range(8):
            self.assertTrue(self.call(path, {})["accepted"])
            time.sleep(0.08)
        self.assertIsNone(session.result)
        self.assertEqual(session.sequence, 1)
        activity = session.model_activity
        with self.assertRaises(HTTPError) as raised:
            self.call("/sessions/lease/heartbeats/wrong-request", {})
        self.assertEqual(raised.exception.code, 409)
        self.assertEqual(session.model_activity, activity)
        self.assertTrue(session.finished.wait(2))
        self.assertEqual(session.result["error"]["type"], "model_request_timeout")
        with self.assertRaises(HTTPError) as raised:
            self.call(path, {})
        self.assertEqual(raised.exception.code, 409)
        self.assertIn("model_request_heartbeat", (session.directory / "events.jsonl").read_text())

    def test_worker_lease_does_not_execute_or_duplicate_the_model_response(self):
        self.create("lease-response")
        pending = self.call("/sessions/lease-response/next?timeout=2")
        path = "/sessions/lease-response/heartbeats/" + pending["request_id"]
        self.call(path, {})
        self.call(path, {})
        self.call("/sessions/lease-response/responses/" + pending["request_id"], {"response": self.response()})
        result = self.call("/sessions/lease-response/next?timeout=2")["result"]
        self.assertEqual(result["status"], "completed")
        session = self.manager.get("lease-response")
        self.assertEqual(session.sequence, 1)
        with self.assertRaises(HTTPError) as raised:
            self.call(path, {})
        self.assertEqual(raised.exception.code, 409)

    def test_sse_headers_and_heartbeats_keep_a_slow_generation_alive(self):
        # Delay the complete callback beyond the client's header/body timeout.
        # Headers alone are insufficient: it must keep reading SSE comments.
        self.manager.runtime = FakePi(read_timeout=0.15)
        self.create("slow")
        pending = self.call("/sessions/slow/next?timeout=2")
        session = self.manager.get("slow")
        time.sleep(0.45)
        self.assertTrue(session.headers_received.is_set())
        self.assertIsNone(session.result)
        self.assertEqual(session.sequence, 1)
        self.call("/sessions/slow/responses/" + pending["request_id"], {"response": self.response()})
        terminal = self.call("/sessions/slow/next?timeout=2")
        self.assertEqual(terminal["result"]["status"], "completed")
        self.assertGreater(session.stream_result.count(": waiting for model"), 3)
        self.assertIn('"reasoning_content": "turn left"', session.stream_result)

    def test_bridge_disconnect_cancels_only_that_session(self):
        def disconnecting_pi(session):
            address = self.server.server_address
            body = json.dumps({"model": "qwen3.5-2b", "stream": True, "messages": []}).encode()
            with socket.create_connection(address, timeout=2) as connection:
                route = session.bridge_url.removeprefix(self.origin) + "/chat/completions"
                headers = f"POST {route} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n"
                connection.sendall(headers.encode() + body)
                connection.recv(4096)
                # A reset deterministically tells the bridge its consumer died.
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            session.cancelled.wait(2)
            return {"status": "completed", "metrics": {"success": 1.0, "spl": 1.0}}

        self.manager.runtime = disconnecting_pi
        self.create("disconnected")
        session = self.manager.get("disconnected")
        self.assertTrue(session.finished.wait(2))
        self.assertEqual(session.result["error"]["type"], "bridge_disconnect")
        self.assertEqual(session.result["metrics"], {})
        self.assertIsNone(session.pending)
        self.manager.runtime = FakePi()
        self.create("healthy")
        pending = self.call("/sessions/healthy/next?timeout=2")
        self.call("/sessions/healthy/responses/" + pending["request_id"], {"response": self.response()})
        self.assertEqual(self.call("/sessions/healthy/next?timeout=2")["result"]["status"], "completed")

    def test_queued_cancellation_never_starts_runtime_and_id_conflicts(self):
        first_payload = self.create("active")
        self.call("/sessions/active/next?timeout=2")
        self.create("queued")
        self.call("/sessions/queued", method="DELETE")
        first_payload["instruction"] = "different"
        with self.assertRaises(HTTPError) as raised:
            self.call("/sessions", first_payload)
        self.assertEqual(raised.exception.code, 409)
        self.call("/sessions/active", method="DELETE")
        self.manager.get("queued").finished.wait(2)
        self.assertEqual(self.manager.get("queued").sequence, 0)

    def test_bridge_secret_and_invalid_limits_are_rejected(self):
        payload = self.create("protected")
        self.call("/sessions/protected/next?timeout=2")
        with self.assertRaises(HTTPError) as raised:
            self.call("/bridge/protected/wrong-token/v1/chat/completions", {"messages": []})
        self.assertEqual(raised.exception.code, 403)
        payload["session_id"] = "too-large"
        payload["model"]["context_window"] = 262144
        with self.assertRaises(HTTPError) as raised:
            self.call("/sessions", payload)
        self.assertEqual(raised.exception.code, 400)

    def test_tool_budget_is_validated_before_starting_session(self):
        payload = self.create("budget-valid", max_tool_calls=50)
        self.assertEqual(self.manager.get("budget-valid").payload["max_tool_calls"], 50)
        for value in (0, -1, True, 1.5, "50", None):
            with self.subTest(value=value):
                invalid = {**payload, "session_id": "budget-invalid", "max_tool_calls": value}
                with self.assertRaises(HTTPError) as raised:
                    self.call("/sessions", invalid)
                self.assertEqual(raised.exception.code, 400)
                self.assertNotIn("budget-invalid", self.manager.sessions)

    def test_direct_cpu_entry_import_does_not_load_training_dependencies(self):
        code = (
            "import runpy,sys; runpy.run_path(sys.argv[1]); "
            "assert not any(name in sys.modules for name in ('torch','ray','verl'))"
        )
        subprocess.run([sys.executable, "-I", "-c", code, str(SOURCE)], check=True, capture_output=True, text=True)

    def test_deployment_probe_checks_archive_protocol_without_model_requests(self):
        def invalid_source(session):
            raise KeyError("source_path")

        self.manager.runtime = invalid_source
        target = Path(self.directory.name).resolve() / "rollout/episodes/step_000000/deployment-probe"
        payload = self.create("deployment-probe", archive_dir=str(target))
        created = self.call("/sessions", payload)
        self.assertEqual(created["artifact_dir"], str(target))
        self.assertEqual(self.call("/health")["archive_protocol_version"], 1)
        terminal = self.call("/sessions/deployment-probe/next?timeout=2")["result"]
        self.assertEqual(terminal["status"], "failed")
        self.assertEqual(terminal["artifact_dir"], str(target))
        cleanup = self.call("/sessions/deployment-probe?timeout=2", method="DELETE")
        self.assertTrue(cleanup["finished"])
        self.assertTrue(cleanup["archive"]["complete"])
        self.assertEqual(cleanup["archive"]["scope"], "environment")
        self.assertEqual(
            cleanup["archive"]["manifest_sha256"],
            hashlib.sha256((target / "environment-manifest.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(self.manager.get("deployment-probe").sequence, 0)
        self.assertFalse((target / "archive-complete.json").exists())

    def test_archive_destination_waits_for_runtime_cleanup_and_hashes_last_write(self):
        entered = threading.Event()
        release = threading.Event()

        def slow_cleanup(session):
            entered.set()
            session.cancelled.wait(2)
            release.wait(2)
            (session.directory / "controller.log").write_text("last cleanup output")
            return {"status": "completed", "metrics": {"success": 1.0}}

        self.manager.runtime = slow_cleanup
        target = Path(self.directory.name).resolve() / "training/rollout/episodes/step_000001/archived"
        payload = self.create("archived", archive_dir=str(target))
        self.assertEqual(self.call("/sessions", payload)["artifact_dir"], str(target))
        self.assertEqual(self.call("/health")["archive_protocol_version"], 1)
        self.assertTrue(entered.wait(2))
        self.assertFalse((Path(self.directory.name) / "archived").exists())
        self.assertTrue((target / "environment-pending.json").exists())
        first = self.call("/sessions/archived?timeout=0.01", method="DELETE")
        self.assertFalse(first["finished"])
        self.assertFalse(first["archive"]["complete"])
        self.assertEqual(first["artifact_dir"], str(target))
        self.assertFalse((target / "environment-complete.json").exists())
        release.set()
        final = self.call("/sessions/archived?timeout=2", method="DELETE")
        self.assertTrue(final["finished"])
        self.assertTrue(final["archive"]["complete"])
        self.assertEqual(final["status"], "cancelled")
        self.assertEqual(final["archive"]["scope"], "environment")
        manifest = json.loads((target / "environment-manifest.json").read_text())
        log = next(item for item in manifest["files"] if item["path"] == "controller.log")
        self.assertEqual(log["sha256"], hashlib.sha256(b"last cleanup output").hexdigest())
        self.assertEqual(
            final["archive"]["manifest_sha256"],
            hashlib.sha256((target / "environment-manifest.json").read_bytes()).hexdigest(),
        )
        self.assertFalse((target / "environment-pending.json").exists())
        self.assertFalse((target / "archive-complete.json").exists())
        self.assertEqual(json.loads((target / "result.json").read_text())["artifact_dir"], str(target))

    def test_archive_error_does_not_block_sibling_and_failed_result_keeps_path(self):
        original = gateway.archive.finish_environment_archive

        def selective_failure(directory, session_id, status, contents="full"):
            if session_id == "bad-archive":
                raise OSError("simulated archive storage error")
            return original(directory, session_id, status, contents)

        def failed_runtime(session):
            raise RuntimeError("simulated environment error")

        self.manager.runtime = failed_runtime
        with patch.object(gateway.archive, "finish_environment_archive", side_effect=selective_failure):
            self.create("bad-archive")
            self.assertTrue(self.manager.get("bad-archive").finished.wait(2))
            failed = self.call("/sessions/bad-archive?timeout=2", method="DELETE")
            self.assertTrue(failed["finished"])
            self.assertEqual(failed["status"], "failed")
            self.assertFalse(failed["archive"]["complete"])
            self.assertIn("simulated archive storage error", failed["archive"]["error"]["message"])
            path = Path(failed["artifact_dir"])
            self.assertFalse((path / "environment-complete.json").exists())
            self.assertTrue((path / "environment-pending.json").exists())
            result = json.loads((path / "result.json").read_text())
            self.assertEqual(result["artifact_dir"], str(path))
            self.assertIn("archive_error", result)
            self.manager.runtime = lambda session: {"status": "completed", "metrics": {"success": 0.0}}
            self.create("archive-sibling")
            self.assertTrue(self.manager.get("archive-sibling").finished.wait(2))
            sibling = self.call("/sessions/archive-sibling?timeout=2", method="DELETE")
            self.assertTrue(sibling["archive"]["complete"])
            self.assertEqual(sibling["status"], "completed")

    def test_archive_destination_rejects_relative_wrong_leaf_and_existing_directory(self):
        for destination in ["relative/invalid", str(Path(self.directory.name) / "wrong-leaf")]:
            with self.assertRaises(HTTPError) as raised:
                self.create("invalid", archive_dir=destination)
            self.assertEqual(raised.exception.code, 400)
        target = Path(self.directory.name).resolve() / "training/existing"
        target.mkdir(parents=True)
        (target / "preserve.txt").write_text("do not overwrite")
        with self.assertRaises(HTTPError) as raised:
            self.create("existing", archive_dir=str(target))
        self.assertEqual(raised.exception.code, 409)
        self.assertEqual((target / "preserve.txt").read_text(), "do not overwrite")

    def test_stream_keeps_thinking_before_text_and_tool_calls(self):
        response = self.response()
        response["choices"][0]["message"]["content"] = "I will turn."
        deltas = [chunk["choices"][0]["delta"] for chunk in gateway.streaming_chunks(response) if chunk["choices"]]
        self.assertEqual(
            deltas[:4],
            [
                {"role": "assistant"},
                {"reasoning_content": "turn left"},
                {"content": "I will turn."},
                {"tool_calls": [{**response["choices"][0]["message"]["tool_calls"][0], "index": 0}]},
            ],
        )


if __name__ == "__main__":
    unittest.main()
