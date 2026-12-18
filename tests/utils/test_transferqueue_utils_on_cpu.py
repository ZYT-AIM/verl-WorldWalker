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

import asyncio
import gc
import os
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils import transferqueue_utils as tqu


async def _noop():
    return None


def _open_fd_count() -> int:
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("requires Linux /proc file descriptor accounting")
    return len(os.listdir("/proc/self/fd"))


def test_temp_event_loop_releases_file_descriptors():
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    tqu._shutdown_async_bridge_runtime()
    try:
        tqu._run_async_in_temp_loop(_noop)
        before = _open_fd_count()
        for _ in range(32):
            tqu._run_async_in_temp_loop(_noop)
        leaked = _open_fd_count() - before
    finally:
        tqu._shutdown_async_bridge_runtime()
        if gc_was_enabled:
            gc.enable()
        gc.collect()

    assert leaked == 0


def test_async_bridge_loop_reused_between_calls():
    tqu._shutdown_async_bridge_runtime()
    try:
        tqu._run_async_in_temp_loop(_noop)
        first_thread = tqu._ASYNC_BRIDGE_THREAD
        first_loop = tqu._ASYNC_BRIDGE_LOOP

        assert first_thread is not None
        assert first_loop is not None
        assert first_thread.is_alive()
        assert not first_loop.is_closed()

        tqu._run_async_in_temp_loop(_noop)
        assert tqu._ASYNC_BRIDGE_THREAD is first_thread
        assert tqu._ASYNC_BRIDGE_LOOP is first_loop
    finally:
        tqu._shutdown_async_bridge_runtime()


@pytest.mark.parametrize("size", [0, 1, 64, 65, 129])
def test_bounded_get_preserves_whole_samples_and_metadata(monkeypatch, size):
    tq = pytest.importorskip("transfer_queue")
    indexes = list(reversed(range(size)))
    meta = tq.BatchMeta(
        global_indexes=indexes,
        partition_ids=["train"] * size,
        field_schema={"input_ids": {}, "multi_modal_inputs": {}, "uid": {}},
        extra_info={"temperature": 0.7},
    )
    seen = []
    inflight = 0
    images = {i: torch.full((2, 3), i, dtype=torch.float32) for i in indexes}

    async def get_data(chunk):
        nonlocal inflight
        assert inflight == 0, "Chunk requests must not recreate the original concurrent transfer burst"
        inflight += 1
        await asyncio.sleep(0)
        seen.append(chunk.global_indexes)
        assert chunk.field_names == meta.field_names
        assert chunk.partition_ids == ["train"] * chunk.size
        td = TensorDict(
            {
                "input_ids": torch.nested.as_nested_tensor(
                    [torch.arange(i % 5 + 1) for i in chunk.global_indexes], layout=torch.jagged
                )
            },
            batch_size=[chunk.size],
        )
        tu.assign_non_tensor_stack(td, "uid", [str(i) for i in chunk.global_indexes])
        tu.assign_non_tensor_stack(
            td, "multi_modal_inputs", [{"pixel_values": images[i]} for i in chunk.global_indexes]
        )
        inflight -= 1
        return td

    monkeypatch.setattr(tqu.tq, "get_client", lambda: SimpleNamespace(async_get_data=get_data))
    result = asyncio.run(tqu._async_meta_to_realdata(meta))
    assert [i for chunk in seen for i in chunk] == indexes
    assert all(len(chunk) <= 64 for chunk in seen)
    assert len(seen) == (size + 63) // 64
    assert result.batch_size == (size,)
    assert tu.get(result, "temperature") == 0.7
    if size:
        assert tu.get(result, "uid") == [str(i) for i in indexes]
        for i, tokens, mm in zip(
            indexes, result["input_ids"].unbind(), tu.get(result, "multi_modal_inputs"), strict=True
        ):
            assert torch.equal(tokens, torch.arange(i % 5 + 1))
            assert mm["pixel_values"] is images[i], "Concatenation must not copy image payloads"


def test_bounded_get_propagates_failure_without_partial_batch(monkeypatch):
    tq = pytest.importorskip("transfer_queue")
    meta = tq.BatchMeta(global_indexes=list(range(129)), partition_ids=["train"] * 129)
    requests = []

    async def get_data(chunk):
        requests.append(chunk.global_indexes)
        if len(requests) == 2:
            raise TimeoutError("storage GET failed")
        return TensorDict({"tokens": torch.arange(chunk.size)}, batch_size=[chunk.size])

    monkeypatch.setattr(tqu.tq, "get_client", lambda: SimpleNamespace(async_get_data=get_data))
    with pytest.raises(TimeoutError, match="storage GET failed"):
        asyncio.run(tqu._async_meta_to_realdata(meta))
    assert requests == [list(range(64)), list(range(64, 128))]


def test_bounded_get_handles_optional_tensor_field_across_chunks(monkeypatch):
    tq = pytest.importorskip("transfer_queue")
    from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager

    values = [torch.arange(3)] * 64 + [None]
    meta = tq.BatchMeta(global_indexes=list(range(65)), partition_ids=["train"] * 65)

    async def get_data(chunk):
        packed = AsyncSimpleStorageManager._pack_field_values([values[i] for i in chunk.global_indexes])
        return TensorDict({"optional": packed}, batch_size=[chunk.size])

    monkeypatch.setattr(tqu.tq, "get_client", lambda: SimpleNamespace(async_get_data=get_data))
    result = asyncio.run(tqu._async_meta_to_realdata(meta))
    actual = tu.get(result, "optional")
    assert len(actual) == 65 and actual[-1] is None
    assert all(torch.equal(value, values[i]) for i, value in enumerate(actual[:-1]))


def test_async_queue_io_uses_one_selector_loop_under_uvloop():
    import threading

    uvloop = pytest.importorskip("uvloop")
    tqu._shutdown_async_bridge_runtime()
    seen = []

    async def queue_io():
        loop = asyncio.get_running_loop()
        seen.append((loop, threading.get_ident()))
        await asyncio.sleep(0)
        return 7

    async def caller():
        actor_loop = asyncio.get_running_loop()
        values = await asyncio.gather(*(tqu.async_transfer_queue_call(queue_io) for _ in range(128)))
        assert values == [7] * 128
        assert len({id(loop) for loop, _ in seen}) == 1
        assert len({thread for _, thread in seen}) == 1
        assert isinstance(seen[0][0], asyncio.SelectorEventLoop)
        assert seen[0][0] is not actor_loop

    try:
        uvloop.run(caller())
    finally:
        tqu._shutdown_async_bridge_runtime()


def test_queue_socket_churn_with_concurrent_uvloop_http():
    import zmq
    import zmq.asyncio

    uvloop = pytest.importorskip("uvloop")
    tqu._shutdown_async_bridge_runtime()
    state = {}

    async def start_queue():
        context = zmq.asyncio.Context()
        server = context.socket(zmq.ROUTER)
        port = server.bind_to_random_port("tcp://127.0.0.1")

        async def echo():
            while True:
                frames = await server.recv_multipart()
                await server.send_multipart(frames)

        state.update(context=context, server=server, port=port, task=asyncio.create_task(echo()))

    async def queue_call(payload):
        socket = state["context"].socket(zmq.DEALER)
        try:
            socket.connect(f"tcp://127.0.0.1:{state['port']}")
            await socket.send(payload)
            assert await socket.recv() == payload
        finally:
            socket.close(linger=0)

    async def stop_queue():
        state["task"].cancel()
        await asyncio.gather(state["task"], return_exceptions=True)
        state["server"].close(linger=0)
        state["context"].term()

    async def caller():
        async def http(reader, writer):
            try:
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(http, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        async def request(i):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
                await writer.drain()
                await tqu.async_transfer_queue_call(queue_call, str(i).encode())
                assert (await reader.read()).startswith(b"HTTP/1.1 200")
            finally:
                writer.close()
                await writer.wait_closed()

        try:
            for round_id in range(8):
                await asyncio.wait_for(asyncio.gather(*(request(round_id * 64 + i) for i in range(64))), timeout=30)
        finally:
            server.close()
            await server.wait_closed()

    try:
        tqu._run_async_in_temp_loop(start_queue)
        uvloop.run(caller())
    finally:
        if state:
            tqu._run_async_in_temp_loop(stop_queue)
        tqu._shutdown_async_bridge_runtime()
