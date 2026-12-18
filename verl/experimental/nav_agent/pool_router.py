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

"""One navigation endpoint with live worker discovery and durable episode ownership."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import queue
import re
import sqlite3
import ssl
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener

if __package__:
    from .service_registry import read_workers
else:
    _spec = importlib.util.spec_from_file_location(
        "nav_service_registry", Path(__file__).with_name("service_registry.py")
    )
    _registry = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_registry)
    read_workers = _registry.read_workers

LOG = logging.getLogger(__name__)
IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
ROUTE_CACHE_SIZE = 8192
REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}-[0-9]+$")


class RoutingError(Exception):
    def __init__(self, status: int, kind: str, message: str, **details):
        super().__init__(message)
        self.status = status
        self.error = {"type": kind, "message": message, **details}


class PoolRouter:
    def __init__(
        self,
        registry_dir: Path,
        *,
        lease_seconds: float = 10,
        request_timeout: float = 35,
        scene_affinity_slots: int = 8,
    ):
        if type(scene_affinity_slots) is not int or scene_affinity_slots < 0:
            raise ValueError("scene_affinity_slots must be a nonnegative integer")
        self.root = Path(registry_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lease_seconds = lease_seconds
        self.request_timeout = request_timeout
        self.scene_affinity_slots = scene_affinity_slots
        self.ssl_context = ssl.create_default_context()
        self.ssl_context.set_alpn_protocols(["http/1.1"])
        self.ssl_context.post_handshake_auth = True
        self.lock = threading.RLock()
        self.log_lock = threading.Lock()
        self.db = sqlite3.connect(self.root / "routes.sqlite", timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS routes ("
            "session_id TEXT PRIMARY KEY, worker_id TEXT NOT NULL, incarnation TEXT NOT NULL, "
            "url TEXT NOT NULL, payload_sha TEXT NOT NULL, created REAL NOT NULL, finished INTEGER NOT NULL DEFAULT 0)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS route_load ON routes(finished, worker_id, incarnation)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS scene_affinity ("
            "worker_id TEXT NOT NULL, incarnation TEXT NOT NULL, scene_key TEXT NOT NULL, "
            "last_used REAL NOT NULL, PRIMARY KEY(worker_id, incarnation, scene_key))"
        )
        self.db.commit()
        self.routes = OrderedDict()
        self.cache_lock = threading.Lock()
        self.writes = queue.Queue()
        self.writer = threading.Thread(target=self._write_loop, daemon=True, name="nav-route-writer")
        self.writer.start()

    def close(self):
        self.writes.put(None)
        self.writer.join()
        with self.lock:
            self.db.close()

    def log(self, event: str, **fields):
        with self.log_lock, (self.root / "router-events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.time(), "event": event, **fields}, allow_nan=False) + "\n")

    def workers(self):
        return read_workers(self.root, max_age=self.lease_seconds, include_unready=True)

    def accepting(self, worker):
        if not worker["ready"] or worker["draining"]:
            return False
        control = self.root / "controls" / f"{worker['worker_id']}.json"
        try:
            value = json.loads(control.read_text())
        except FileNotFoundError:
            return True
        except (OSError, ValueError):
            return False
        return isinstance(value, dict) and value.get("draining") is False

    def health(self):
        workers = self.workers()
        accepting = [worker for worker in workers if self.accepting(worker)]
        with self.lock:
            loads = {
                (row[0], row[1]): row[2]
                for row in self.db.execute(
                    "SELECT worker_id, incarnation, COUNT(*) FROM routes "
                    "WHERE finished=0 GROUP BY worker_id, incarnation"
                )
            }
        return {
            "ok": bool(accepting),
            "archive_protocol_version": 1,
            "routing_protocol_version": 1,
            "capacity": sum(worker["capacity"] for worker in accepting),
            "accepting_workers": len(accepting),
            "sessions": {"running": sum(loads.values())},
            "workers": [
                {
                    **worker,
                    "accepting": self.accepting(worker),
                    "assigned_sessions": loads.get((worker["worker_id"], worker["incarnation"]), 0),
                }
                for worker in workers
            ],
        }

    @staticmethod
    def session_id(value):
        if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
            raise RoutingError(400, "invalid_request", "Invalid navigation session_id")
        return value

    def route(self, session_id: str, payload: dict | None = None):
        session_id = self.session_id(session_id)
        try:
            fingerprint = (
                None
                if payload is None
                else hashlib.sha256(
                    json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
                ).hexdigest()
            )
        except (ValueError, TypeError) as exc:
            raise RoutingError(400, "invalid_request", str(exc)) from exc
        with self.cache_lock:
            cached = self.routes.get(session_id)
            result = dict(cached) if cached is not None else None
            if cached is not None:
                self.routes.move_to_end(session_id)
        if result is None:
            result, created = self._write("route", session_id, fingerprint, self.scene_key(payload))
            if created:
                self.log("assigned", **result)
        if fingerprint is not None and fingerprint != result["payload_sha"]:
            raise RoutingError(409, "conflict", "session_id belongs to another payload", session_id=session_id)
        workers = read_workers(
            self.root, max_age=self.lease_seconds, include_unready=True, worker_id=result["worker_id"]
        )
        if not workers:
            raise RoutingError(
                503,
                "worker_lease_expired",
                "Original worker has no live lease; state cannot migrate",
                session_id=session_id,
                worker_id=result["worker_id"],
            )
        if workers[0]["incarnation"] != result["incarnation"]:
            self.finish(session_id)
            raise RoutingError(
                410,
                "worker_restarted",
                "Original episode worker restarted; state cannot migrate",
                session_id=session_id,
                worker_id=result["worker_id"],
            )
        return result

    @staticmethod
    def scene_key(payload):
        episode = payload.get("episode") if isinstance(payload, dict) else None
        scene = episode.get("scene_id") if isinstance(episode, dict) else None
        if not isinstance(scene, str) or not scene or len(scene) > 4096:
            return None
        return hashlib.sha256(scene.encode()).hexdigest()

    def _write(self, kind, session_id, fingerprint=None, scene_key=None):
        future = Future()
        self.writes.put((kind, session_id, fingerprint, scene_key, future))
        return future.result()

    def _write_loop(self):
        while True:
            first = self.writes.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + 0.002
            closing = False
            while len(batch) < 128:
                try:
                    item = self.writes.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if item is None:
                    closing = True
                    break
                batch.append(item)
            try:
                self._commit_batch(batch)
            except Exception as exc:
                for *_, future in batch:
                    future.set_exception(exc)
            if closing:
                return

    def _commit_batch(self, batch):
        candidates = []
        if any(kind == "route" and fingerprint is not None for kind, _, fingerprint, _, _ in batch):
            candidates = [worker for worker in self.workers() if self.accepting(worker)]
        results = []
        updates = {}
        with self.lock:
            try:
                writable = any(kind == "finish" or fingerprint is not None for kind, _, fingerprint, _, _ in batch)
                self.db.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
                counts = {
                    (item[0], item[1]): item[2]
                    for item in self.db.execute(
                        "SELECT worker_id, incarnation, COUNT(*) FROM routes "
                        "WHERE finished=0 GROUP BY worker_id, incarnation"
                    )
                }
                for kind, session_id, fingerprint, scene_key, future in batch:
                    row = self.db.execute("SELECT * FROM routes WHERE session_id=?", (session_id,)).fetchone()
                    result = dict(row) if row is not None else None
                    created = False
                    error = None
                    if kind == "finish":
                        if result is not None and not result["finished"]:
                            self.db.execute("UPDATE routes SET finished=1 WHERE session_id=?", (session_id,))
                            counts[(result["worker_id"], result["incarnation"])] -= 1
                            result["finished"] = 1
                    elif result is not None:
                        if fingerprint is not None and fingerprint != result["payload_sha"]:
                            error = RoutingError(
                                409, "conflict", "session_id belongs to another payload", session_id=session_id
                            )
                    elif fingerprint is None:
                        error = RoutingError(404, "not_found", "Unknown navigation session", session_id=session_id)
                    elif not candidates:
                        error = RoutingError(503, "no_live_worker", "No live navigation worker accepts new episodes")
                    else:

                        def load(worker):
                            assigned = counts.get((worker["worker_id"], worker["incarnation"]), 0)
                            return (max(assigned, worker["active_sessions"]) / worker["capacity"], worker["worker_id"])

                        worker = min(candidates, key=load)
                        if scene_key is not None and self.scene_affinity_slots:
                            known = {
                                (row[0], row[1])
                                for row in self.db.execute(
                                    "SELECT worker_id, incarnation FROM scene_affinity WHERE scene_key=?", (scene_key,)
                                )
                            }
                            minimum = load(worker)[0]
                            reusable = [
                                item
                                for item in candidates
                                if (item["worker_id"], item["incarnation"]) in known
                                and load(item)[0] < 1
                                and load(item)[0] < minimum + self.scene_affinity_slots / item["capacity"]
                            ]
                            if reusable:
                                worker = min(reusable, key=load)
                        result = {
                            "session_id": session_id,
                            "worker_id": worker["worker_id"],
                            "incarnation": worker["incarnation"],
                            "url": worker["url"],
                            "payload_sha": fingerprint,
                            "created": time.time(),
                            "finished": 0,
                        }
                        self.db.execute(
                            "INSERT INTO routes(session_id,worker_id,incarnation,url,payload_sha,created,finished) "
                            "VALUES(:session_id,:worker_id,:incarnation,:url,:payload_sha,:created,:finished)",
                            result,
                        )
                        key = (worker["worker_id"], worker["incarnation"])
                        counts[key] = counts.get(key, 0) + 1
                        if scene_key is not None:
                            self.db.execute(
                                "INSERT OR REPLACE INTO scene_affinity VALUES(?,?,?,?)",
                                (*key, scene_key, result["created"]),
                            )
                            self.db.execute(
                                "DELETE FROM scene_affinity WHERE worker_id=? AND (incarnation!=? OR scene_key NOT IN "
                                "(SELECT scene_key FROM scene_affinity WHERE worker_id=? AND incarnation=? "
                                "ORDER BY last_used DESC LIMIT 32))",
                                (*key, *key),
                            )
                        created = True
                    if result is not None and error is None:
                        updates[session_id] = dict(result)
                    results.append((future, result, created, error))
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
            with self.cache_lock:
                for session_id, result in updates.items():
                    self.routes[session_id] = result
                    self.routes.move_to_end(session_id)
                while len(self.routes) > ROUTE_CACHE_SIZE:
                    self.routes.popitem(last=False)
        for future, result, created, error in results:
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result((result, created))

    def finish(self, session_id):
        self._write("finish", session_id)

    def forward(self, method: str, path: str, body: bytes = b""):
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc or not path.startswith("/"):
            raise RoutingError(400, "invalid_request", "Expected a relative request path")
        parts = parsed.path.strip("/").split("/")
        payload = None
        if method == "POST" and parts == ["sessions"]:
            try:
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("Expected JSON object")
                session_id = self.session_id(payload.get("session_id"))
            except (ValueError, TypeError) as exc:
                raise RoutingError(400, "invalid_request", str(exc)) from exc
        elif (
            len(parts) >= 2
            and parts[0] == "sessions"
            and (
                (method == "GET" and parts[2:] == ["next"])
                or (method == "DELETE" and len(parts) == 2)
                or (
                    method == "POST"
                    and len(parts) == 4
                    and parts[2] in ("responses", "heartbeats")
                    and REQUEST_ID.fullmatch(parts[3])
                )
            )
        ):
            session_id = self.session_id(parts[1])
        else:
            raise RoutingError(404, "not_found", "Unknown navigation pool endpoint")
        started = time.monotonic()
        owner = self.route(session_id, payload)
        routed = time.monotonic()
        request = Request(
            owner["url"] + path,
            data=body if method == "POST" else None,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            opener = build_opener(ProxyHandler({}), HTTPSHandler(context=self.ssl_context))
            with opener.open(request, timeout=self.request_timeout) as response:
                status, result = response.status, response.read()
        except HTTPError as exc:
            status, result = exc.code, exc.read()
        except (URLError, OSError) as exc:
            details = {"session_id": session_id, "worker_id": owner["worker_id"], "url": owner["url"]}
            self.log(
                "upstream_error",
                method=method,
                path=path,
                error=repr(exc),
                route_seconds=routed - started,
                upstream_seconds=time.monotonic() - routed,
                **details,
            )
            raise RoutingError(503, "worker_unavailable", str(exc), **details) from exc
        received = time.monotonic()
        if method == "DELETE" and status < 300:
            try:
                if json.loads(result).get("finished") is True:
                    self.finish(session_id)
            except (ValueError, AttributeError):
                pass
        elif status == 404 or (payload is not None and 400 <= status < 500 and status != 429):
            self.finish(session_id)
        settled = time.monotonic()
        if routed - started > 1 or received - routed > 30 or settled - received > 1:
            self.log(
                "slow_request",
                method=method,
                path=path,
                session_id=session_id,
                worker_id=owner["worker_id"],
                status=status,
                route_seconds=routed - started,
                upstream_seconds=received - routed,
                finish_seconds=settled - received,
            )
        return status, result


def make_server(router: PoolRouter, host: str = "0.0.0.0", port: int = 8091):
    class Handler(BaseHTTPRequestHandler):
        def dispatch(self, method):
            try:
                if method == "GET" and self.path == "/health":
                    status, body = 200, json.dumps(router.health()).encode()
                else:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length < 0 or length > 64 * 1024 * 1024:
                        raise RoutingError(413, "invalid_request", "Request body too large")
                    status, body = router.forward(method, self.path, self.rfile.read(length))
            except RoutingError as exc:
                router.log("request_error", method=method, path=self.path, error=exc.error)
                status, body = exc.status, json.dumps({"error": exc.error}).encode()
            except Exception as exc:
                LOG.exception("Navigation pool request failed")
                router.log("request_error", method=method, path=self.path, error=repr(exc))
                status, body = 500, json.dumps({"error": {"type": type(exc).__name__, "message": str(exc)}}).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self.dispatch("GET")

        def do_POST(self):
            self.dispatch("POST")

        def do_DELETE(self):
            self.dispatch("DELETE")

        def log_message(self, *_args):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 256

    return Server((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-dir", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--lease-seconds", type=float, default=10)
    parser.add_argument("--request-timeout", type=float, default=35)
    parser.add_argument("--scene-affinity-slots", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    router = PoolRouter(
        args.registry_dir,
        lease_seconds=args.lease_seconds,
        request_timeout=args.request_timeout,
        scene_affinity_slots=args.scene_affinity_slots,
    )
    server = make_server(router, args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        router.close()


if __name__ == "__main__":
    main()
