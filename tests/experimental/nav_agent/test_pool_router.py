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

"""Exercise durable routing and real HTTP retries without model or renderer work."""

import importlib.util
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "verl/experimental/nav_agent/pool_router.py"
SPEC = importlib.util.spec_from_file_location("test_nav_pool_router", SOURCE)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def publish(root, worker_id, url="http://127.0.0.1:1", **changes):
    value = dict(
        schema_version=1,
        worker_id=worker_id,
        incarnation=uuid4().hex,
        url=url,
        capacity=16,
        active_sessions=0,
        heartbeat=time.time(),
        ready=True,
        draining=False,
        source_sha="a" * 40,
        hostname=worker_id,
        pid=1,
    )
    value.update(changes)
    directory = root / "workers"
    directory.mkdir(exist_ok=True)
    (directory / f"{worker_id}.json").write_text(json.dumps(value))
    return value


def payload(sid):
    return {"session_id": sid, "archive_dir": f"/logs/rollout/episodes/{sid}", "instruction": "Go forward"}


@pytest.fixture
def router(tmp_path):
    item = module.PoolRouter(tmp_path, request_timeout=0.2)
    yield item
    item.close()


def test_concurrent_admission_balances_before_heartbeat_and_survives_restart(tmp_path, router):
    publish(tmp_path, "a")
    publish(tmp_path, "b")
    # Two coordinator instances share the same durable database during replacement.
    second = module.PoolRouter(tmp_path)
    try:
        with ThreadPoolExecutor(16) as pool:
            rows = list(pool.map(lambda i: (router if i % 2 else second).route(str(i), payload(str(i))), range(32)))
        assert [row["worker_id"] for row in rows].count("a") == 16
        assert [row["worker_id"] for row in rows].count("b") == 16
        assert second.route("0", payload("0")) == rows[0]
        with pytest.raises(module.RoutingError) as error:
            second.route("0", {**payload("0"), "instruction": "Different task"})
        assert error.value.status == 409
    finally:
        second.close()
    resumed = module.PoolRouter(tmp_path)
    try:
        assert resumed.route("0") == rows[0]
    finally:
        resumed.close()


def test_committed_route_can_finish_while_another_transaction_holds_lock(tmp_path, router, monkeypatch):
    publish(tmp_path, "a")
    committed = threading.Event()
    resume_logging = threading.Event()
    original_log = router.log

    def delayed_log(event, **fields):
        if event == "assigned":
            committed.set()
            assert resume_logging.wait(3)
        original_log(event, **fields)

    monkeypatch.setattr(router, "log", delayed_log)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(router.route, "one", payload("one"))
        try:
            assert committed.wait(3)
            # New admissions must not starve a previously committed route's
            # logging/forwarding by repeatedly acquiring the transaction lock.
            with router.lock:
                resume_logging.set()
                assert future.result(timeout=2)["session_id"] == "one"
        finally:
            resume_logging.set()
    events = [json.loads(line) for line in (tmp_path / "router-events.jsonl").read_text().splitlines()]
    assert len(events) == 1 and events[0]["event"] == "assigned"


def test_existing_turns_do_not_wait_for_another_router_write_reservation(tmp_path, router):
    publish(tmp_path, "a")
    original = router.route("existing", payload("existing"))
    writer = sqlite3.connect(tmp_path / "routes.sqlite")
    writer.execute("BEGIN IMMEDIATE")
    try:
        with ThreadPoolExecutor(1) as pool:
            try:
                result = pool.submit(router.route, "existing")
                assert result.result(timeout=1) == original
            finally:
                writer.rollback()
    finally:
        writer.close()


def test_discovery_expiration_and_drain_only_affect_new_episodes(tmp_path, router):
    a = publish(tmp_path, "a")
    original = router.route("one", payload("one"))
    assert original["worker_id"] == "a"
    publish(tmp_path, "b")  # No router restart/config change.
    controls = tmp_path / "controls"
    controls.mkdir()
    (controls / "a.json").write_text('{"draining":true}')
    assert router.health()["accepting_workers"] == 1
    assert router.route("two", payload("two"))["worker_id"] == "b"
    assert router.route("one") == original
    publish(
        tmp_path,
        "a",
        **{k: v for k, v in a.items() if k not in {"worker_id", "url", "heartbeat"}},
        heartbeat=time.time() - 50,
    )
    with pytest.raises(module.RoutingError) as expired:
        router.route("one")
    assert expired.value.status == 503
    assert router.health()["capacity"] == 16
    (controls / "b.json").write_text('{"draining":true}')
    with pytest.raises(module.RoutingError) as error:
        router.route("three", payload("three"))
    assert error.value.status == 503
    assert router.db.execute("SELECT COUNT(*) FROM routes").fetchone()[0] == 2


def test_restarted_worker_never_recreates_old_episode(tmp_path, router):
    publish(tmp_path, "a")
    original = router.route("old", payload("old"))
    replacement = publish(tmp_path, "a")
    assert replacement["incarnation"] != original["incarnation"]
    with pytest.raises(module.RoutingError) as error:
        router.route("old", payload("old"))
    assert error.value.status == 410
    assert error.value.error["type"] == "worker_restarted"
    assert router.route("new", payload("new"))["incarnation"] == replacement["incarnation"]


@pytest.fixture
def backend():
    calls = []
    state = {"fail_create": True, "finished": False}

    class Handler(BaseHTTPRequestHandler):
        def dispatch(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            calls.append((self.command, self.path, body))
            if self.command == "POST" and self.path == "/sessions" and state["fail_create"]:
                self.connection.shutdown(2)  # An ambiguous POST may already have created the session.
                self.connection.close()
                return
            if self.command == "DELETE":
                data = json.dumps({"finished": state["finished"], "archive": {"complete": state["finished"]}}).encode()
            else:
                data = b'{"unchanged":true,"body":"original callback"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_DELETE = dispatch

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", calls, state
    server.shutdown()
    server.server_close()
    thread.join()


def test_uncertain_post_pins_retry_and_transparently_proxies_all_turns(tmp_path, router, backend):
    url, calls, state = backend
    publish(tmp_path, "a", url=url)
    body = json.dumps(payload("sample")).encode()
    with pytest.raises(module.RoutingError) as error:
        router.forward("POST", "/sessions", body)
    assert error.value.status == 503
    publish(tmp_path, "b")  # Idle newcomer must not steal the retry.
    state["fail_create"] = False
    assert router.forward("POST", "/sessions", body) == (200, b'{"unchanged":true,"body":"original callback"}')
    assert len(calls) == 2 and calls[0] == calls[1]
    response = b'{"choices":[{"message":{"role":"assistant","content":"unchanged"}}]}'
    router.forward("POST", "/sessions/sample/responses/sample-1", response)
    assert calls[-1] == ("POST", "/sessions/sample/responses/sample-1", response)
    router.forward("POST", "/sessions/sample/heartbeats/sample-1", b"{}")
    assert calls[-1] == ("POST", "/sessions/sample/heartbeats/sample-1", b"{}")
    router.forward("GET", "/sessions/sample/next?timeout=20")
    assert calls[-1][1] == "/sessions/sample/next?timeout=20"
    router.forward("DELETE", "/sessions/sample?timeout=30")
    assert router.route("sample")["finished"] == 0
    state["finished"] = True
    router.forward("DELETE", "/sessions/sample?timeout=30")
    assert router.route("sample")["finished"] == 1
    assert router.health()["sessions"]["running"] == 0
    events = [json.loads(line) for line in (tmp_path / "router-events.jsonl").read_text().splitlines()]
    assert any(event["event"] == "upstream_error" and event["session_id"] == "sample" for event in events)


@pytest.mark.parametrize(
    "path", ["/bridge/id/token/v1/chat/completions", "/sessions/../next", "/admin", "/sessions/a/../../health"]
)
def test_non_session_routes_are_not_forwarded(tmp_path, router, path):
    publish(tmp_path, "a")
    with pytest.raises(module.RoutingError):
        router.forward("GET", path)
    assert router.db.execute("SELECT COUNT(*) FROM routes").fetchone()[0] == 0


def test_existing_turns_progress_while_new_assignment_commit_is_blocked(tmp_path, router, monkeypatch):
    publish(tmp_path, "a")
    original = router.route("existing", payload("existing"))
    entered = threading.Event()
    release = threading.Event()
    connection = router.db

    class DelayedCommit:
        def __getattr__(self, name):
            return getattr(connection, name)

        def commit(self):
            entered.set()
            assert release.wait(5)
            connection.commit()

    monkeypatch.setattr(router, "db", DelayedCommit())
    with ThreadPoolExecutor(2) as pool:
        new = pool.submit(router.route, "new", payload("new"))
        try:
            assert entered.wait(2)
            assert pool.submit(router.route, "existing").result(timeout=1) == original
            with sqlite3.connect(tmp_path / "routes.sqlite") as observer:
                assert observer.execute("SELECT COUNT(*) FROM routes WHERE session_id='new'").fetchone()[0] == 0
            assert not new.done()
        finally:
            release.set()
        assert new.result(timeout=2)["session_id"] == "new"


def test_failed_commit_never_publishes_assignment_or_acknowledges_finish(tmp_path, router, monkeypatch):
    publish(tmp_path, "a")
    original = router.route("existing", payload("existing"))
    connection = router.db

    class FailedCommit:
        def __getattr__(self, name):
            return getattr(connection, name)

        def commit(self):
            raise sqlite3.OperationalError("injected durable commit failure")

    monkeypatch.setattr(router, "db", FailedCommit())
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        router.route("new", payload("new"))
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        router.finish("existing")
    assert "new" not in router.routes
    assert router.route("existing") == original
    assert connection.execute("SELECT COUNT(*) FROM routes").fetchone()[0] == 1
    monkeypatch.setattr(router, "db", connection)
    assert router.route("new", payload("new"))["session_id"] == "new"
    router.finish("existing")
    assert router.route("existing")["finished"] == 1


def test_burst_assignments_share_durable_commits(tmp_path, router):
    publish(tmp_path, "a")
    transactions = []
    router.db.set_trace_callback(transactions.append)
    with ThreadPoolExecutor(64) as pool:
        with router.lock:
            futures = [pool.submit(router.route, str(i), payload(str(i))) for i in range(64)]
            deadline = time.monotonic() + 3
            while router.writes.qsize() < 63 and time.monotonic() < deadline:
                time.sleep(0.005)
        rows = [future.result(timeout=5) for future in futures]
    assert len(rows) == 64
    assert sum(sql == "COMMIT" for sql in transactions) <= 2
    with sqlite3.connect(tmp_path / "routes.sqlite") as observer:
        assert observer.execute("SELECT COUNT(*) FROM routes").fetchone()[0] == 64


def test_evicted_ownership_reloads_from_durable_storage(tmp_path, router, monkeypatch):
    publish(tmp_path, "a")
    monkeypatch.setattr(module, "ROUTE_CACHE_SIZE", 2)
    original = router.route("one", payload("one"))
    router.route("two", payload("two"))
    router.route("three", payload("three"))
    assert len(router.routes) == 2
    assert "one" not in router.routes
    assert router.route("one") == original
    assert len(router.routes) == 2


def test_forward_does_not_reload_tls_trust_store_per_request(tmp_path, router, backend, monkeypatch):
    url, calls, state = backend
    state["fail_create"] = False
    publish(tmp_path, "a", url=url)
    assert router.ssl_context.check_hostname
    assert router.ssl_context.verify_mode == module.ssl.CERT_REQUIRED

    def unexpected_reload(*args, **kwargs):
        raise AssertionError("Request path reloaded TLS trust store")

    monkeypatch.setattr(module.ssl, "create_default_context", unexpected_reload)
    router.forward("POST", "/sessions", json.dumps(payload("one")).encode())
    router.forward("GET", "/sessions/one/next?timeout=20")
    assert len(calls) == 2


def scene_payload(sid, scene="mp3d/room/room.glb", dataset="r2r"):
    return {**payload(sid), "episode": {"scene_id": scene, "dataset": dataset}}


def test_grpo_scene_reuse_is_shared_by_concurrent_routers(tmp_path, router):
    for i in range(16):
        publish(tmp_path, f"worker-{i:02d}", capacity=64)
    second = module.PoolRouter(tmp_path)
    try:
        with ThreadPoolExecutor(8) as pool:
            rows = list(
                pool.map(lambda i: (router if i % 2 else second).route(str(i), scene_payload(str(i))), range(8))
            )
        assert len({row["worker_id"] for row in rows}) == 1
        # Another dataset on the same geometry reuses the placement hint after
        # cleanup, without sharing any session IDs or per-episode state.
        for i in range(8):
            router.finish(str(i))
        assert second.route("rxr", scene_payload("rxr", dataset="rxr"))["worker_id"] == rows[0]["worker_id"]
    finally:
        second.close()


def test_scene_affinity_preserves_capacity_and_spreads_hot_scenes(tmp_path, router):
    publish(tmp_path, "a", capacity=8)
    publish(tmp_path, "b", capacity=8)
    rows = [router.route(str(i), scene_payload(str(i))) for i in range(16)]
    assert [r["worker_id"] for r in rows[:8]] == ["a"] * 8
    assert [r["worker_id"] for r in rows[8:]] == ["b"] * 8


def test_new_scenes_balance_while_groups_reuse_eight_scenes_per_node(tmp_path, router):
    for i in range(16):
        publish(tmp_path, f"worker-{i:02d}", capacity=64)
    assignments = {}
    for group in range(128):
        scene = f"mp3d/room-{group}/room-{group}.glb"
        rows = [router.route(f"{group}-{i}", scene_payload(f"{group}-{i}", scene)) for i in range(8)]
        assert len({row["worker_id"] for row in rows}) == 1
        assignments.setdefault(rows[0]["worker_id"], set()).add(scene)
    assert len(assignments) == 16
    assert {len(scenes) for scenes in assignments.values()} == {8}


def test_scene_hint_survives_router_restart_but_not_worker_restart(tmp_path, router):
    publish(tmp_path, "a", active_sessions=1)
    publish(tmp_path, "b")
    original = router.route("first", scene_payload("first"))
    assert original["worker_id"] == "b"
    router.finish("first")
    publish(tmp_path, "a")
    second = module.PoolRouter(tmp_path)
    try:
        assert second.route("next", scene_payload("next"))["worker_id"] == "b"
        second.finish("next")
        publish(tmp_path, "b")
        assert second.route("restarted", scene_payload("restarted"))["worker_id"] == "a"
    finally:
        second.close()


def test_scene_identity_uses_asset_namespace_and_affinity_can_be_disabled(tmp_path):
    assert module.PoolRouter.scene_key(scene_payload("x", "hm3d/a/a.glb")) != module.PoolRouter.scene_key(
        scene_payload("y", "hm3d_v0.2/a/a.glb")
    )
    publish(tmp_path, "a")
    publish(tmp_path, "b")
    router = module.PoolRouter(tmp_path, scene_affinity_slots=0)
    try:
        assert router.route("one", scene_payload("one"))["worker_id"] == "a"
        assert router.route("two", scene_payload("two"))["worker_id"] == "b"
    finally:
        router.close()
