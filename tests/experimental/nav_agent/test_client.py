# Copyright 2025 Individual Contributor: verl contributors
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
import asyncio
import gc
import unittest

from aiohttp import web

from verl.experimental.nav_agent.client import GatewayError, NavigationClient, gateway_urls


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def test_gateway_pool_uses_the_same_address_parameter(self):
        self.assertEqual(gateway_urls("http://one,http://two/"), ["http://one", "http://two"])
        self.assertEqual(gateway_urls('["http://one", "https://two"]'), ["http://one", "https://two"])
        with self.assertRaises(ValueError):
            gateway_urls("http://one,")

    async def asyncSetUp(self):
        self.events = []
        self.failures = 0
        self.queries = []
        self.heartbeat_entered = asyncio.Event()
        self.heartbeat_release = asyncio.Event()

        async def handler(request):
            body = await request.json() if request.can_read_body else None
            self.events.append((request.method, request.path, body))
            self.queries.append(dict(request.query))
            if request.path == "/retry":
                self.failures += 1
                if self.failures == 1:
                    return web.json_response({"error": "transient"}, status=503)
            if request.path == "/conflict":
                return web.json_response({"error": "different payload"}, status=409)
            if "/heartbeats/" in request.path:
                if request.path.endswith("/inflight"):
                    self.heartbeat_entered.set()
                    await self.heartbeat_release.wait()
                return web.json_response({"accepted": True}, status=409 if request.path.endswith("/expired") else 200)
            if request.method == "DELETE":
                self.failures += 1
                if request.path.endswith("/delayed") and self.failures == 1:
                    await asyncio.sleep(0.1)
                return web.json_response({"finished": not request.path.endswith("/pending") or self.failures > 1})
            if request.path.endswith("/timeout/next"):
                await asyncio.sleep(0.1)
            return web.json_response({"type": "pending", "session_id": "s"})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_session_protocol(self):
        async with NavigationClient(self.url) as client:
            await client.create({"session_id": "s"})
            self.assertEqual((await client.next("s"))["type"], "pending")
            payload = {"response": {"id": "completion"}}
            await client.respond("s", "r", payload)
            await client.delete("s")
        self.assertEqual(
            [event[:2] for event in self.events],
            [
                ("POST", "/sessions"),
                ("GET", "/sessions/s/next"),
                ("POST", "/sessions/s/responses/r"),
                ("DELETE", "/sessions/s"),
            ],
        )
        self.assertEqual(self.events[2][2], payload)
        self.assertEqual(self.queries[-1], {"timeout": "30"})

    async def test_generation_lease_stops_on_completion(self):
        async with NavigationClient(self.url) as client:
            result = await client.generate_with_lease("s", "r", asyncio.sleep(0.08, result="tokens"), interval=0.01)
            self.assertEqual(result, "tokens")
            count = len(self.events)
            self.assertGreater(count, 1)
            await asyncio.sleep(0.04)
            self.assertEqual(len(self.events), count)
            self.assertTrue(all(event == ("POST", "/sessions/s/heartbeats/r", {}) for event in self.events))

    async def test_generation_lease_cancels_generation_when_gateway_rejects(self):
        stopped = asyncio.Event()

        async def generate():
            try:
                await asyncio.sleep(30)
            finally:
                stopped.set()

        async with NavigationClient(self.url) as client:
            with self.assertRaises(GatewayError):
                await client.generate_with_lease("s", "expired", generate(), interval=0.01)
        self.assertTrue(stopped.is_set())
        self.assertEqual(len(self.events), 1)

    async def test_generation_exit_drains_inflight_http_even_with_repeated_cancellation(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                self.heartbeat_entered.clear()
                self.heartbeat_release.clear()
                finished = asyncio.Event()
                generation = asyncio.Event()
                async with NavigationClient(self.url) as client:
                    original_request = client._request

                    async def request(*args, original_request=original_request, finished=finished, **kwargs):
                        result = await original_request(*args, **kwargs)
                        finished.set()
                        return result

                    client._request = request
                    task = asyncio.create_task(
                        client.generate_with_lease("s", "inflight", generation.wait(), interval=60)
                    )
                    await asyncio.wait_for(self.heartbeat_entered.wait(), timeout=2)
                    if cancel:
                        task.cancel()
                    else:
                        generation.set()
                    await asyncio.sleep(0.02)
                    if cancel:
                        task.cancel()
                        await asyncio.sleep(0.02)
                    self.assertFalse(task.done())
                    self.heartbeat_release.set()
                    if cancel:
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(task, timeout=2)
                    else:
                        self.assertTrue(await asyncio.wait_for(task, timeout=2))
                    self.assertTrue(finished.is_set())
                    # The same connection pool must remain usable afterward.
                    self.assertEqual((await client.next("s"))["type"], "pending")

    async def test_generation_cancellation_drains_lease_and_generation(self):
        stopped = asyncio.Event()

        async def generate():
            try:
                await asyncio.sleep(30)
            finally:
                stopped.set()

        async with NavigationClient(self.url) as client:
            task = asyncio.create_task(client.generate_with_lease("s", "r", generate(), interval=0.01))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(stopped.is_set())
            count = len(self.events)
            await asyncio.sleep(0.04)
            self.assertEqual(len(self.events), count)

    async def test_cleanup_wait_is_bounded_and_serialized(self):
        async with NavigationClient(self.url) as client:
            await client.delete("s", timeout=0.25)
            self.assertEqual(self.queries[-1], {"timeout": "0.25"})
            for timeout in (-1, 31, float("nan")):
                with self.assertRaises(ValueError):
                    await client.delete("s", timeout=timeout)
        self.assertEqual(len(self.events), 1)

    async def test_retry_transient_response(self):
        async with NavigationClient(self.url) as client:
            await client._request("POST", "/retry", {"same": "payload"})
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.events[0], self.events[1])

    async def test_conflicting_write_is_not_retried(self):
        async with NavigationClient(self.url) as client:
            with self.assertRaises(GatewayError):
                await client._request("POST", "/conflict", {})
        self.assertEqual(len(self.events), 1)

    async def test_cleanup_retries_lost_confirmation(self):
        async with NavigationClient(self.url, request_timeout=0.03) as client:
            self.assertTrue((await client.delete("delayed"))["finished"])
            self.assertEqual(len(client.diagnostics), 1)
            self.assertEqual(client.diagnostics[0]["exception_type"], "TimeoutError")
            self.assertTrue(client.diagnostics[0]["recovered"])
        self.assertEqual(len(self.events), 2)

    async def test_cleanup_retries_pending_runtime(self):
        async with NavigationClient(self.url) as client:
            self.assertTrue((await client.delete("pending", timeout=0))["finished"])
            self.assertTrue(client.diagnostics[0]["recovered"])
        self.assertEqual(len(self.events), 2)

    async def test_exhausted_poll_reports_endpoint_and_timeout_type(self):
        async with NavigationClient(self.url, request_timeout=0.03) as client:
            with self.assertRaisesRegex(GatewayError, "GET .*timeout/next.*3 attempts: TimeoutError"):
                await client.next("timeout")
            self.assertEqual(len(client.diagnostics), 3)
            self.assertTrue(all(not item["recovered"] for item in client.diagnostics))
            self.assertTrue(all(item["elapsed_seconds"] >= 0.02 for item in client.diagnostics))


class CreationAdmissionTests(unittest.IsolatedAsyncioTestCase):
    """Exercise admission through real HTTP connections, including queued clients."""

    async def asyncSetUp(self):
        self.clients = []
        self.tasks = []
        self.runners = []
        self.blocks = {}
        self.statuses = {}
        self.arrivals = asyncio.Queue()
        self.active_creates = 0
        self.peak_creates = 0
        self.url = await self.start_server()

    async def start_server(self):
        async def handler(request):
            if request.method == "POST" and request.path == "/sessions":
                body = await request.json()
                session_id = body["session_id"]
                self.active_creates += 1
                self.peak_creates = max(self.peak_creates, self.active_creates)
                self.arrivals.put_nowait(session_id)
                try:
                    if session_id in self.blocks:
                        await self.blocks[session_id].wait()
                    status = self.statuses.get(session_id, 200)
                    return web.json_response({"session_id": session_id}, status=status)
                finally:
                    self.active_creates -= 1
            return web.json_response({"method": request.method, "path": request.path, "finished": True})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        self.runners.append(runner)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    async def asyncTearDown(self):
        for event in self.blocks.values():
            event.set()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for client in self.clients:
            await client.__aexit__(None, None, None)
        for runner in self.runners:
            await runner.cleanup()

    async def start_create(self, session_id, *, url=None, timeout=3):
        client = NavigationClient(url or self.url, request_timeout=timeout, attempts=1)
        await client.__aenter__()
        self.clients.append(client)
        task = asyncio.create_task(client.create({"session_id": session_id}))
        self.tasks.append(task)
        return task

    async def hold_eight(self):
        for index in range(8):
            session_id = f"held-{index}"
            self.blocks[session_id] = asyncio.Event()
            await self.start_create(session_id)
        arrivals = {await asyncio.wait_for(self.arrivals.get(), 2) for _ in range(8)}
        self.assertEqual(arrivals, set(self.blocks))

    async def test_instances_share_eight_slots_and_queue_outside_http_timeout(self):
        await self.hold_eight()
        queued = [await self.start_create(f"queued-{index}", url=self.url + "/", timeout=0.15) for index in range(8)]
        # The weak registry must not lose a gate that active/queued calls own.
        gc.collect()
        await asyncio.sleep(0.35)
        self.assertTrue(self.arrivals.empty(), "A ninth HTTP create bypassed the shared admission gate")
        self.assertTrue(all(not task.done() for task in queued), "HTTP timeout started before admission")
        for event in self.blocks.values():
            event.set()
        results = await asyncio.wait_for(asyncio.gather(*self.tasks), 2)
        self.assertEqual(len({result["session_id"] for result in results}), 16)
        self.assertEqual(self.peak_creates, 8)

    async def test_other_methods_and_other_gateway_bypass_full_create_gate(self):
        await self.hold_eight()
        queued = await self.start_create("queued")
        client = self.clients[0]
        results = await asyncio.wait_for(
            asyncio.gather(client.next("existing"), client.respond("existing", "r1", {}), client.delete("existing")),
            1,
        )
        self.assertEqual([result["method"] for result in results], ["GET", "POST", "DELETE"])
        other = await self.start_create("other-gateway", url=await self.start_server())
        self.assertEqual((await asyncio.wait_for(other, 1))["session_id"], "other-gateway")
        self.assertEqual(await asyncio.wait_for(self.arrivals.get(), 1), "other-gateway")
        self.assertFalse(queued.done())
        self.assertTrue(self.arrivals.empty())

    async def test_cancelling_waiter_and_inflight_create_does_not_leak_slots(self):
        await self.hold_eight()
        cancelled_waiter = await self.start_create("cancelled-waiter")
        await asyncio.sleep(0)
        cancelled_waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await cancelled_waiter
        replacement = await self.start_create("replacement")
        self.tasks[0].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await self.tasks[0]
        self.assertEqual((await asyncio.wait_for(replacement, 1))["session_id"], "replacement")
        self.assertEqual(await asyncio.wait_for(self.arrivals.get(), 1), "replacement")
        self.assertTrue(self.arrivals.empty(), "A cancelled waiter unexpectedly sent HTTP")

    async def test_http_error_releases_a_creation_slot(self):
        await self.hold_eight()
        self.statuses["held-0"] = 409
        replacement = await self.start_create("after-error")
        self.blocks["held-0"].set()
        with self.assertRaises(GatewayError):
            await self.tasks[0]
        self.assertEqual((await asyncio.wait_for(replacement, 1))["session_id"], "after-error")
        self.assertEqual(await asyncio.wait_for(self.arrivals.get(), 1), "after-error")

    async def test_http_timeout_releases_a_creation_slot(self):
        for index in range(8):
            session_id = f"held-{index}"
            self.blocks[session_id] = asyncio.Event()
            await self.start_create(session_id, timeout=0.3 if index == 0 else 3)
        self.assertEqual({await asyncio.wait_for(self.arrivals.get(), 2) for _ in range(8)}, set(self.blocks))
        replacement = await self.start_create("after-timeout")
        with self.assertRaises(GatewayError):
            await self.tasks[0]
        self.assertEqual((await asyncio.wait_for(replacement, 1))["session_id"], "after-timeout")
        self.assertEqual(await asyncio.wait_for(self.arrivals.get(), 1), "after-timeout")


if __name__ == "__main__":
    unittest.main()
