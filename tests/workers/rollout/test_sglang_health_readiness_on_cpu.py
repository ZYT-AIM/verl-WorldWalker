# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Run the real SGLang HTTP health handler with controlled generation dispatch."""

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest
from sglang.srt.entrypoints import http_server
from sglang.srt.managers.tokenizer_manager import ServerStatus

from verl.workers.rollout.sglang_rollout.async_sglang_server import SGLangHttpServer


class HealthTokenizerManager:
    def __init__(self):
        self.gracefully_exit = False
        self.server_status = ServerStatus.Up
        self.is_image_gen = False
        self.is_generation = True
        self.server_args = SimpleNamespace(disaggregation_mode="null")
        self.last_receive_tstamp = 0
        self.rid_to_state = {}
        self.generated = []

    async def generate_request(self, request, _context):
        self.generated.append(request.rid)
        self.last_receive_tstamp = time.time()
        yield {"output_ids": [7]}


@pytest.fixture
def health_server(monkeypatch):
    manager = HealthTokenizerManager()
    monkeypatch.setattr(http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager))
    # SGLang imports its env descriptor before this policy is configured. The
    # actual endpoint must read the updated value dynamically for this to work.
    monkeypatch.setenv("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "1")
    server = object.__new__(SGLangHttpServer)
    server.config = SimpleNamespace(free_cache_engine=True)
    return server, manager


@pytest.mark.asyncio
async def test_rollout_health_never_generates_during_readiness_sleep_or_wake(health_server):
    server, manager = health_server
    server._configure_health_endpoint()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=http_server.app), base_url="http://test") as client:
        async with asyncio.timeout(3):
            manager.server_status = ServerStatus.Starting
            assert (await client.get("/health")).status_code == 503
            manager.server_status = ServerStatus.Up
            for phase in ("awake", "sleeping", "awake"):
                # SGLang retains Up across memory offload; /health must never
                # inject generation into either side of that transition.
                manager.memory_phase = phase
                assert (await client.get("/health")).status_code == 200
            assert manager.generated == []
            manager.gracefully_exit = True
            assert (await client.get("/health")).status_code == 503
            assert manager.generated == []


@pytest.mark.asyncio
async def test_explicit_health_generate_keeps_its_existing_generation_semantics(health_server):
    server, manager = health_server
    server._configure_health_endpoint()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=http_server.app), base_url="http://test") as client:
        async with asyncio.timeout(3):
            assert (await client.get("/health_generate")).status_code == 200
    assert len(manager.generated) == 1
    assert manager.generated[0].startswith("HEALTH_CHECK_")


@pytest.mark.asyncio
async def test_resident_server_without_memory_offload_keeps_health_behavior(health_server):
    server, manager = health_server
    server.config.free_cache_engine = False
    server._configure_health_endpoint()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=http_server.app), base_url="http://test") as client:
        async with asyncio.timeout(3):
            assert (await client.get("/health")).status_code == 200
    assert len(manager.generated) == 1
