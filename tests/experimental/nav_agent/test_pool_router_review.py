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

"""Independent HTTP-side evidence for ownership durability and worker fencing."""

import importlib.util
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "verl/experimental/nav_agent/pool_router.py"
SPEC = importlib.util.spec_from_file_location("test_pool_router_review_module", SOURCE)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


@pytest.fixture
def harness(tmp_path):
    calls = []
    response = {"status": 200, "body": b'{"finished":true,"archive":{"complete":true}}'}

    class Handler(BaseHTTPRequestHandler):
        def dispatch(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            # A distinct DB connection in the backend thread sees only committed data.
            with sqlite3.connect(tmp_path / "routes.sqlite") as db:
                ownership = db.execute("SELECT session_id,worker_id,incarnation FROM routes").fetchall()
            calls.append((self.command, self.path, body, ownership))
            self.send_response(response["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response["body"])))
            self.end_headers()
            self.wfile.write(response["body"])

        do_POST = do_DELETE = do_GET = dispatch

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    registry = tmp_path / "workers"
    registry.mkdir()
    record = {
        "schema_version": 1,
        "worker_id": "owner",
        "incarnation": uuid4().hex,
        "url": f"http://127.0.0.1:{server.server_port}",
        "capacity": 16,
        "active_sessions": 0,
        "heartbeat": time.time(),
        "ready": True,
        "draining": False,
        "source_sha": "a" * 40,
        "hostname": "owner",
        "pid": 1,
    }

    def publish(**changes):
        record.update(changes)
        (registry / "owner.json").write_text(json.dumps(record))

    publish()
    router = module.PoolRouter(tmp_path)
    try:
        yield router, publish, record, calls, response
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()
        router.close()


def create(router):
    body = b'{"session_id":"episode","instruction":"raw whitespace preserved"}'
    router.forward("POST", "/sessions", body)
    return body


def test_backend_observes_committed_owner_before_create(harness):
    router, _publish, record, calls, _response = harness
    body = create(router)
    assert calls == [("POST", "/sessions", body, [("episode", "owner", record["incarnation"])])]


@pytest.mark.parametrize("ready,draining", [(False, False), (True, True), (False, True)])
def test_fresh_unready_or_draining_owner_still_cleans_up(harness, ready, draining):
    router, publish, _record, calls, response = harness
    create(router)
    publish(ready=ready, draining=draining)
    assert router.forward("DELETE", "/sessions/episode?timeout=30") == (200, response["body"])
    assert calls[-1][:3] == ("DELETE", "/sessions/episode?timeout=30", b"")
    with pytest.raises(module.RoutingError) as error:
        router.forward("POST", "/sessions", b'{"session_id":"new-episode"}')
    assert error.value.status == 503
    assert len(calls) == 2


@pytest.mark.parametrize("fence,status", [("expired", 503), ("restarted", 410)])
def test_owner_fence_rejects_before_http_forward(harness, fence, status):
    router, publish, _record, calls, _response = harness
    create(router)
    if fence == "expired":
        publish(heartbeat=time.time() - 60)
    else:
        publish(incarnation=uuid4().hex)
    with pytest.raises(module.RoutingError) as error:
        router.forward("GET", "/sessions/episode/next?timeout=20")
    assert error.value.status == status
    assert len(calls) == 1


def test_upstream_http_error_body_is_not_rewritten(harness):
    router, _publish, _record, calls, response = harness
    create(router)
    response.update(status=409, body=b'{ "error" : {"message":"original conflict"} }\n')
    body = b'{ "response" : {"choices":[]} }'
    assert router.forward("POST", "/sessions/episode/responses/request-1", body) == (409, response["body"])
    assert calls[-1][:3] == ("POST", "/sessions/episode/responses/request-1", body)


def test_maximum_length_session_callback_keeps_gateway_request_id(harness):
    router, _publish, _record, calls, _response = harness
    session_id = "a" * 128
    router.forward("POST", "/sessions", json.dumps({"session_id": session_id}).encode())
    callback = f"/sessions/{session_id}/responses/{session_id}-1"
    body = b'{"text":"callback"}'
    assert router.forward("POST", callback, body)[0] == 200
    assert calls[-1][1:3] == (callback, body)
