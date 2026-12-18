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
import json
import logging
import time
from typing import Any
from urllib.parse import quote
from weakref import WeakKeyDictionary, WeakValueDictionary

import aiohttp

LOG = logging.getLogger(__name__)


class GatewayError(RuntimeError):
    pass


_creation_gates = WeakKeyDictionary()


def _creation_gate(base_url: str) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    gates = _creation_gates.setdefault(loop, WeakValueDictionary())
    gate = gates.get(base_url)
    if gate is None:
        gate = asyncio.Semaphore(8)
        gates[base_url] = gate
    return gate


def gateway_urls(value: str | list[str]) -> list[str]:
    if isinstance(value, str):
        value = json.loads(value) if value.lstrip().startswith("[") else value.split(",")
    urls = [url.strip().rstrip("/") for url in value]
    if not urls or any(not url.startswith(("http://", "https://")) for url in urls):
        raise ValueError("Navigation gateway addresses must be nonempty HTTP(S) URLs")
    return urls


class NavigationClient:
    def __init__(self, base_url: str, *, request_timeout: float = 60.0, attempts: int = 3):
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Navigation gateway URL must use http:// or https://")
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout
        self.attempts = attempts
        self.session: aiohttp.ClientSession | None = None
        self.diagnostics: list[dict] = []

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.request_timeout))
        return self

    async def __aexit__(self, *exc):
        if self.session is not None:
            await self.session.close()

    async def _request(
        self, method: str, path: str, payload: dict | None = None, *, require_finished: bool = False
    ) -> dict[str, Any]:
        if self.session is None:
            raise RuntimeError("NavigationClient must be used as an async context manager")
        failures = []
        for attempt in range(self.attempts):
            started = time.monotonic()
            try:
                async with self.session.request(method, self.base_url + path, json=payload) as response:
                    body = await response.text()
                    if response.status >= 500 or response.status == 429:
                        raise aiohttp.ClientError(f"Gateway {method} {path}: HTTP {response.status}: {body[:500]}")
                    if response.status >= 400:
                        raise GatewayError(f"Gateway {method} {path}: HTTP {response.status}: {body[:500]}")
                    result = json.loads(body) if body else {}
                    if not isinstance(result, dict):
                        raise GatewayError("Gateway response must be a JSON object")
                    if require_finished and result.get("finished") is not True:
                        raise aiohttp.ClientError("Navigation runtime/archive cleanup is still pending")
                    for failure in failures:
                        failure["recovered"] = True
                    return result
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                failure = {
                    "method": method,
                    "url": self.base_url + path,
                    "attempt": attempt + 1,
                    "elapsed_seconds": time.monotonic() - started,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "recovered": False,
                }
                failures.append(failure)
                self.diagnostics.append(failure)
                LOG.warning("Navigation gateway request attempt failed: %s", failure)
                if attempt + 1 == self.attempts:
                    raise GatewayError(
                        f"Gateway {method} {self.base_url}{path} failed after {self.attempts} attempts: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                await asyncio.sleep(min(0.25 * 2**attempt, 2.0))
        raise GatewayError("No gateway request attempts configured")

    @staticmethod
    def _path(session_id: str) -> str:
        return "/sessions/" + quote(session_id, safe="")

    async def create(self, payload: dict) -> dict:
        async with _creation_gate(self.base_url):
            return await self._request("POST", "/sessions", payload)

    async def next(self, session_id: str, timeout: int = 20) -> dict:
        return await self._request("GET", f"{self._path(session_id)}/next?timeout={timeout}")

    async def respond(self, session_id: str, request_id: str, payload: dict) -> dict:
        return await self._request("POST", f"{self._path(session_id)}/responses/{quote(request_id, safe='')}", payload)

    async def generate_with_lease(self, session_id: str, request_id: str, generate, *, interval: float = 60):
        path = f"{self._path(session_id)}/heartbeats/{quote(request_id, safe='')}"
        stop = asyncio.Event()

        async def renew():
            while not stop.is_set():
                result = await self._request("POST", path, {})
                if result.get("accepted") is not True:
                    raise GatewayError("Navigation gateway did not accept model worker heartbeat")
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                except TimeoutError:
                    pass

        generation = asyncio.create_task(generate)
        heartbeat = asyncio.create_task(renew())
        try:
            done, _ = await asyncio.wait((generation, heartbeat), return_when=asyncio.FIRST_COMPLETED)
            if generation in done:
                return generation.result()
            heartbeat.result()
        finally:
            stop.set()
            if not generation.done():
                generation.cancel()
            drain = asyncio.gather(generation, heartbeat, return_exceptions=True)
            cancelled = False
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError

    async def delete(self, session_id: str, timeout: float = 30) -> dict:
        if not 0 <= timeout <= 30:
            raise ValueError("cleanup timeout must be between 0 and 30 seconds")
        return await self._request("DELETE", f"{self._path(session_id)}?timeout={timeout}", require_finished=True)
