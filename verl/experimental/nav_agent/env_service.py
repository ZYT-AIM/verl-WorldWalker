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

"""CPU navigation sessions and a pull-based OpenAI bridge for verl rollouts.

The model worker only makes outbound HTTP requests.  pi, its tool sandbox and
the simulator stay on this service's host; model-visible messages never contain
the session API, reward endpoint, source dataset or bridge credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import secrets
import signal
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

if __package__:
    from . import archive
else:
    _archive_spec = importlib.util.spec_from_file_location(
        "nav_environment_archive", Path(__file__).with_name("archive.py")
    )
    archive = importlib.util.module_from_spec(_archive_spec)
    _archive_spec.loader.exec_module(archive)

LOG = logging.getLogger(__name__)
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class SessionClosed(RuntimeError):
    pass


class Conflict(ValueError):
    pass


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def wire_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def error_record(exc: BaseException) -> dict:
    return {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}


class Session:
    def __init__(self, session_id: str, payload: dict, directory: Path, request_timeout: float):
        self.id = session_id
        self.payload = payload
        self.archive_contents = archive.parse_contents(payload.get("archive_contents", "full"))
        self._temporary_directory = None
        self.artifact_dir = str(directory)
        if self.archive_contents == ("native",):
            self._temporary_directory = tempfile.TemporaryDirectory(prefix=f"nav-{session_id}-", dir="/tmp")
            directory = Path(self._temporary_directory.name) / session_id
            self.artifact_dir = None
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=False)
        if self.artifact_dir is not None:
            archive.begin_environment_archive(self.directory, session_id)
        self.request_timeout = request_timeout
        self.bridge_token = secrets.token_urlsafe(32)
        self.bridge_url = ""
        self.condition = threading.Condition(threading.RLock())
        self.cancelled = threading.Event()
        self.finished = threading.Event()
        self.status = "queued"
        self.result = None
        self.archive = {"scope": "environment", "complete": False}
        self.pending = None
        self.model_activity = 0.0
        self.responses: dict[str, str] = {}
        self.response = None
        self.sequence = 0
        self.thread = None
        self.log("created", payload=payload)

    def log(self, event: str, **fields: Any) -> None:
        if self.artifact_dir is None:
            return
        if not archive.keeps(self.archive_contents, "events"):
            if event not in {"created", "running", "terminal", "archive_error"}:
                return
            fields = {"session_id": self.id, "status": self.status, "error": fields.get("error")}
        with self.condition:
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(wire_json({"time": time.time(), "event": event, **fields}) + "\n")

    def finish(self, result: dict) -> None:
        with self.condition:
            if self.result is not None:
                return
            self.result = {**result, "session_id": self.id, "artifact_dir": self.artifact_dir}
            self.status = self.result["status"]
            self.pending = None
            self.response = None
            if self.artifact_dir is not None:
                archive.atomic_json(self.directory / "result.json", self.result)
            self.log("terminal", result=self.result)
            self.condition.notify_all()

    def finalize_archive(self) -> None:
        try:
            if self._temporary_directory is not None:
                self._temporary_directory.cleanup()
                self.archive = {
                    "scope": "environment",
                    "complete": False,
                    "retained": False,
                    "runtime_finished": True,
                    "contents": ["native"],
                }
            else:
                self.archive = archive.finish_environment_archive(
                    self.directory, self.id, self.status, self.archive_contents
                )
        except Exception as exc:
            LOG.exception("Environment archive for session %s failed", self.id)
            error = {**error_record(exc), "stage": "environment_archive", "session_id": self.id}
            self.archive = {"scope": "environment", "complete": False, "error": error}
            with self.condition:
                if self.result is not None:
                    self.result["archive_error"] = error
                if self.artifact_dir is None:
                    return
                try:
                    if self.result is not None:
                        archive.atomic_json(self.directory / "result.json", self.result)
                    archive.atomic_json(
                        self.directory / archive.PENDING,
                        {"scope": "environment", "session_id": self.id, "complete": False, "error": error},
                    )
                    self.log("archive_error", error=error)
                except Exception:
                    LOG.exception("Could not persist archive error for session %s", self.id)

    def cleanup(self, timeout: float = 30) -> dict:
        if not 0 <= timeout <= 30:
            raise ValueError("cleanup timeout must be between 0 and 30 seconds")
        self.cancel()
        finished = self.finished.wait(timeout)
        with self.condition:
            return {
                "session_id": self.id,
                "status": self.status,
                "finished": finished,
                "artifact_dir": self.artifact_dir,
                "archive": dict(self.archive),
            }

    def fail(self, error: dict) -> None:
        self.finish({"status": "failed", "metrics": {}, "error": error})
        self.cancelled.set()
        with self.condition:
            self.condition.notify_all()

    def cancel(self) -> None:
        self.finish(
            {
                "status": "cancelled",
                "metrics": {},
                "error": {"type": "cancelled", "message": "Client cancelled session"},
            }
        )
        self.cancelled.set()
        with self.condition:
            self.condition.notify_all()

    def request_model(
        self, body: dict, *, heartbeat: Callable[[], None] | None = None, heartbeat_interval: float = 15
    ) -> dict:
        with self.condition:
            if self.result is not None or self.cancelled.is_set():
                raise SessionClosed("Session has ended")
            if self.pending is not None:
                raise Conflict("pi submitted concurrent model requests in one session")
            self.sequence += 1
            request_id = f"{self.id}-{self.sequence}"
            self.pending = {"type": "model_request", "request_id": request_id, "sequence": self.sequence, "body": body}
            self.log("model_request", **self.pending)
            self.condition.notify_all()
            self.model_activity = time.monotonic()
            next_heartbeat = time.monotonic() + heartbeat_interval
            try:
                while request_id not in self.responses:
                    if self.result is not None or self.cancelled.is_set():
                        raise SessionClosed("Session ended while waiting for model")
                    now = time.monotonic()
                    remaining = self.model_activity + self.request_timeout - now
                    if remaining <= 0:
                        error = {
                            "type": "model_request_timeout",
                            "message": f"No model response or worker heartbeat within {self.request_timeout}s",
                            "request_id": request_id,
                        }
                        self.fail(error)
                        raise TimeoutError(error["message"])
                    if heartbeat is not None:
                        if now >= next_heartbeat:
                            heartbeat()
                            next_heartbeat = time.monotonic() + heartbeat_interval
                        remaining = min(remaining, next_heartbeat - now)
                    self.condition.wait(remaining)
                if self.result is not None or self.cancelled.is_set():
                    raise SessionClosed("Session ended while waiting for model")
                callback = self.response
                if "error" in callback:
                    raise SessionClosed(callback["error"].get("message", "Model worker failed"))
                return callback["response"]
            finally:
                self.pending = None
                self.response = None
                self.condition.notify_all()

    def next_request(self, timeout: float) -> dict:
        with self.condition:
            deadline = time.monotonic() + timeout
            while True:
                if self.result is not None:
                    return {"type": "terminal", "result": self.result}
                if self.pending is not None and self.pending["request_id"] not in self.responses:
                    return self.pending
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"type": "pending", "status": self.status}
                self.condition.wait(remaining)

    def renew_model_request(self, request_id: str) -> dict:
        with self.condition:
            if self.result is not None or self.cancelled.is_set():
                raise Conflict("Session has already ended")
            if self.pending is None or self.pending["request_id"] != request_id or request_id in self.responses:
                raise Conflict("Unknown or completed request_id")
            now = time.monotonic()
            if now >= self.model_activity + self.request_timeout:
                raise Conflict("Model request lease has expired")
            self.model_activity = now
            self.log("model_request_heartbeat", request_id=request_id)
            self.condition.notify_all()
            return {"accepted": True}

    def respond(self, request_id: str, callback: dict) -> dict:
        if set(callback) not in ({"response"}, {"error"}):
            raise ValueError("Exactly one response or error is required")
        if "response" in callback:
            response = callback["response"]
            if not isinstance(response, dict) or not response.get("choices"):
                raise ValueError("response must be an OpenAI chat completion with choices")
            if not isinstance(response["choices"][0].get("message"), dict):
                raise ValueError("response choice must contain message")
        elif not isinstance(callback["error"], dict) or not callback["error"].get("message"):
            raise ValueError("error must contain a message")
        fingerprint = hashlib.sha256(canonical(callback).encode()).hexdigest()
        with self.condition:
            previous = self.responses.get(request_id)
            if previous is not None:
                if previous != fingerprint:
                    raise Conflict("A different response was already submitted")
                return {"accepted": True, "duplicate": True}
            if self.result is not None:
                raise Conflict("Session has already ended")
            if self.pending is None or self.pending["request_id"] != request_id:
                raise Conflict("Unknown or out-of-order request_id")
            self.responses[request_id] = fingerprint
            self.response = callback
            self.log("model_response", request_id=request_id, callback=callback)
            if "error" in callback:
                self.fail(callback["error"])
            self.condition.notify_all()
            return {"accepted": True, "duplicate": False}


class SessionManager:
    def __init__(
        self,
        runtime: Callable[[Session], dict],
        root: Path,
        capacity: int = 16,
        request_timeout: float = 1800,
        max_sessions: int = 4096,
    ):
        if capacity < 1 or max_sessions < capacity:
            raise ValueError("capacity must be positive and max_sessions >= capacity")
        self.runtime = runtime
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self.slots = threading.BoundedSemaphore(capacity)
        self.request_timeout = request_timeout
        self.max_sessions = max_sessions
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()
        self.creation_lock = threading.Lock()
        self.bridge_origin = ""

    def create(self, payload: dict) -> Session:
        archive.parse_contents(payload.get("archive_contents", "full"))
        session_id = payload.get("session_id", "")
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            raise ValueError("session_id must contain 1..128 letters, digits, '-' or '_'")
        if not isinstance(payload.get("episode"), dict) or not isinstance(payload.get("instruction"), str):
            raise ValueError("episode and instruction are required")
        if not isinstance(payload.get("model"), dict) or not payload["model"].get("id"):
            raise ValueError("model.id is required")
        context = payload["model"].get("context_window", 131072)
        max_tool_calls = payload.get("max_tool_calls", 100)
        if type(max_tool_calls) is not int or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        maximum = payload["model"].get("max_tokens", 16384)
        if (
            type(context) is not int
            or type(maximum) is not int
            or not 1 <= maximum <= min(16384, context)
            or context > 131072
        ):
            raise ValueError("model context_window must be <=131072 and max_tokens <=16384, positive integers")
        if not isinstance(payload.get("controller_model_url"), str) or not payload["controller_model_url"].startswith(
            ("http://", "https://")
        ):
            raise ValueError("controller_model_url must be an HTTP URL")
        canonical(payload)
        with self.creation_lock:
            with self.lock:
                existing = self.sessions.get(session_id)
                if existing:
                    if canonical(existing.payload) != canonical(payload):
                        raise Conflict("session_id is already bound to a different payload")
                    return existing
                if len(self.sessions) >= self.max_sessions:
                    expired = [key for key, value in self.sessions.items() if value.finished.is_set()]
                    for key in expired[: max(1, self.max_sessions // 4)]:
                        del self.sessions[key]
                if len(self.sessions) >= self.max_sessions:
                    raise Conflict("Session queue is full")
            directory = archive.session_directory(self.root, session_id, payload.get("archive_dir"))
            if directory.exists() or directory.is_symlink():
                raise Conflict("session_id has an existing on-disk receipt; use a new ID")
            session = Session(session_id, payload, directory, self.request_timeout)
            session.bridge_url = f"{self.bridge_origin}/bridge/{session.id}/{session.bridge_token}/v1"
            with self.lock:
                self.sessions[session_id] = session
            session.thread = threading.Thread(target=self._run, args=(session,), daemon=True, name=f"nav-{session_id}")
            session.thread.start()
            return session

    def _run(self, session: Session) -> None:
        acquired = False
        try:
            while not session.cancelled.is_set():
                if self.slots.acquire(timeout=0.25):
                    acquired = True
                    break
            if not acquired or session.cancelled.is_set():
                return
            session.status = "running"
            session.log("running")
            session.finish(self.runtime(session))
        except Exception as exc:
            LOG.exception("Navigation session %s failed", session.id)
            session.fail(error_record(exc))
        finally:
            if acquired:
                self.slots.release()
            session.finalize_archive()
            session.finished.set()
            with session.condition:
                session.condition.notify_all()

    def get(self, session_id: str) -> Session:
        with self.lock:
            if session_id not in self.sessions:
                raise KeyError("Unknown session")
            return self.sessions[session_id]

    def close(self) -> None:
        with self.creation_lock, self.lock:
            sessions = list(self.sessions.values())
        for session in sessions:
            if not session.finished.is_set():
                session.cancel()
        for session in sessions:
            session.finished.wait(15)

    def health(self) -> dict:
        with self.lock:
            counts: dict[str, int] = {}
            for session in self.sessions.values():
                counts[session.status] = counts.get(session.status, 0) + 1
        return {"ok": True, "capacity": self.capacity, "sessions": counts, "archive_protocol_version": 1}


def streaming_chunks(response: dict):
    base = {
        "id": response.get("id", "chatcmpl-nav"),
        "object": "chat.completion.chunk",
        "created": response.get("created", int(time.time())),
        "model": response.get("model", "nav"),
    }
    for choice in response["choices"]:
        index = choice.get("index", 0)
        message = dict(choice["message"])
        yield {**base, "choices": [{"index": index, "delta": {"role": "assistant"}, "finish_reason": None}]}
        for name in ("reasoning_content", "reasoning", "reasoning_text", "content"):
            value = message.get(name)
            if value is not None:
                yield {**base, "choices": [{"index": index, "delta": {name: value}, "finish_reason": None}]}
        if message.get("tool_calls"):
            calls = [{**call, "index": i} for i, call in enumerate(message["tool_calls"])]
            yield {**base, "choices": [{"index": index, "delta": {"tool_calls": calls}, "finish_reason": None}]}
        yield {**base, "choices": [{"index": index, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}]}
    if response.get("usage") is not None:
        yield {**base, "choices": [], "usage": response["usage"]}


def make_server(
    manager: SessionManager, host: str = "127.0.0.1", port: int = 0, *, heartbeat_interval: float = 15
) -> ThreadingHTTPServer:
    if not 0 < heartbeat_interval < 300:
        raise ValueError("heartbeat_interval must be between 0 and pi's 300 second default idle timeout")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            LOG.debug("HTTP %s", args[1] if len(args) > 1 else "request")

        def body(self):
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 128 * 1024 * 1024:
                raise ValueError("Invalid body length")
            result = json.loads(self.rfile.read(length))
            if not isinstance(result, dict):
                raise ValueError("JSON object required")
            return result

        def reply(self, value, status=200):
            encoded = wire_json(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            self.dispatch("GET")

        def do_POST(self):
            self.dispatch("POST")

        def do_DELETE(self):
            self.dispatch("DELETE")

        def stream_model(self, session: Session, body: dict):
            self.close_connection = True

            def heartbeat():
                self.wfile.write(b": waiting for model\n\n")
                self.wfile.flush()

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                heartbeat()
                try:
                    response = session.request_model(body, heartbeat=heartbeat, heartbeat_interval=heartbeat_interval)
                    for chunk in streaming_chunks(response):
                        self.wfile.write(("data: " + wire_json(chunk) + "\n\n").encode())
                except (BrokenPipeError, ConnectionResetError):
                    raise
                except Exception as exc:
                    LOG.exception("Navigation model stream %s failed", session.id)
                    error = (session.result or {}).get("error") or error_record(exc)
                    session.fail(error)
                    self.wfile.write(("data: " + wire_json({"error": error}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError) as exc:
                LOG.warning("pi disconnected from navigation model stream %s: %s", session.id, exc)
                session.fail({**error_record(exc), "type": "bridge_disconnect"})

        def dispatch(self, method):
            try:
                parsed = urlsplit(self.path)
                parts = parsed.path.strip("/").split("/")
                if method == "GET" and parts == ["health"]:
                    return self.reply(manager.health())
                if method == "POST" and parts == ["sessions"]:
                    session = manager.create(self.body())
                    return self.reply(
                        {
                            "session_id": session.id,
                            "status": session.status,
                            "artifact_dir": session.artifact_dir,
                            "archive_contents": list(session.archive_contents),
                        },
                        201,
                    )
                if len(parts) >= 2 and parts[0] == "sessions":
                    session = manager.get(parts[1])
                    if method == "GET" and parts[2:] == ["next"]:
                        timeout = float(parse_qs(parsed.query).get("timeout", ["20"])[0])
                        if not 0 <= timeout <= 30:
                            raise ValueError("poll timeout must be between 0 and 30 seconds")
                        return self.reply(session.next_request(timeout))
                    if method == "POST" and len(parts) == 4 and parts[2] == "responses":
                        return self.reply(session.respond(parts[3], self.body()))
                    if method == "POST" and len(parts) == 4 and parts[2] == "heartbeats":
                        if self.body() != {}:
                            raise ValueError("Model worker heartbeat must have an empty body")
                        return self.reply(session.renew_model_request(parts[3]))
                    if method == "DELETE" and len(parts) == 2:
                        timeout = float(parse_qs(parsed.query).get("timeout", ["30"])[0])
                        return self.reply(session.cleanup(timeout))
                if (
                    method == "POST"
                    and len(parts) == 6
                    and parts[0] == "bridge"
                    and parts[3:] == ["v1", "chat", "completions"]
                ):
                    session = manager.get(parts[1])
                    if self.client_address[0] not in ("127.0.0.1", "::1") or not secrets.compare_digest(
                        parts[2], session.bridge_token
                    ):
                        return self.reply({"error": {"message": "Unauthorized local bridge"}}, 403)
                    body = self.body()
                    if not body.get("stream"):
                        return self.reply(session.request_model(body))
                    return self.stream_model(session, body)
                self.reply({"error": {"message": "Unknown endpoint"}}, 404)
            except (BrokenPipeError, ConnectionResetError):
                return
            except KeyError as exc:
                self.reply({"error": {"type": "not_found", "message": str(exc)}}, 404)
            except Conflict as exc:
                self.reply({"error": {"type": "conflict", "message": str(exc)}}, 409)
            except (ValueError, TypeError) as exc:
                self.reply({"error": {"type": "invalid_request", "message": str(exc)}}, 400)
            except SessionClosed as exc:
                self.reply({"error": {"type": "session_closed", "message": str(exc)}}, 503)
            except Exception as exc:
                LOG.exception("Gateway request failed")
                self.reply({"error": {"type": type(exc).__name__, "message": str(exc)}}, 500)

    class Server(ThreadingHTTPServer):
        request_queue_size = 256

    server = Server((host, port), Handler)
    server.daemon_threads = True
    manager.bridge_origin = f"http://127.0.0.1:{server.server_address[1]}"
    return server


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--capacity", type=int, default=16)
    parser.add_argument("--nav-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--render-url", default="http://127.0.0.1:7040")
    parser.add_argument("--objectnav-render-url")
    parser.add_argument("--node", default=os.environ.get("NODE_BIN", "node"))
    parser.add_argument("--request-timeout", type=float, default=1800)
    parser.add_argument("--startup-timeout", type=float, default=900)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if __package__:
        from .pi_runtime import PiRuntime
    else:
        from pi_runtime import PiRuntime
    runtime = PiRuntime(
        args.nav_root,
        args.render_url,
        node=args.node,
        startup_timeout=args.startup_timeout,
        objectnav_render_url=args.objectnav_render_url,
    )
    manager = SessionManager(runtime, args.output_root, args.capacity, args.request_timeout)
    server = make_server(manager, args.host, args.port)

    def stop_server(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    LOG.info("Navigation gateway listening on %s:%s", args.host, server.server_address[1])
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        manager.close()
        server.server_close()


if __name__ == "__main__":
    main()
