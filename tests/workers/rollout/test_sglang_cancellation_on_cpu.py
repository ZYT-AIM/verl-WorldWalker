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
"""A cancelled agent turn must drain only its backend request before replica sleep."""

import asyncio
import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from sglang.srt.managers.io_struct import (
    FlushCacheReqInput,
    FlushCacheReqOutput,
    ReleaseMemoryOccupationReqOutput,
)
from sglang.srt.managers.tokenizer_communicator_mixin import _Communicator
from sglang.srt.managers.tokenizer_manager import TokenizerManager

from verl.workers.rollout.replica import RolloutMode
from verl.workers.rollout.sglang_rollout import async_sglang_server
from verl.workers.rollout.sglang_rollout.async_sglang_server import SGLangHttpServer


class ControlledTokenizerManager:
    """Model scheduler dispatch, delayed abort ACK, and SGLang's queued-state leak.

    Cancelling the local generator does not stop the scheduler. Only finish()
    delivers that ACK, allowing assertions before and after backend completion.
    """

    def __init__(self):
        self.rid_to_state = {}
        self.registered = asyncio.Queue()
        self.tokenizing = asyncio.Event()
        self.tokenize_gate = asyncio.Event()
        self.tokenize_gate.set()
        self.aborted = []
        self.abort_sent = asyncio.Event()
        self.closed = set()
        self.flush_results = []
        self.flush_calls = 0
        self.release_calls = 0

    def auto_create_handle_loop(self):
        pass

    async def generate_request(self, request, _context):
        self.tokenizing.set()
        await self.tokenize_gate.wait()
        state = SimpleNamespace(finished=False, event=asyncio.Event())
        self.rid_to_state[request.rid] = state
        self.registered.put_nowait(request.rid)
        try:
            while not state.finished:
                await state.event.wait()
                if not state.finished:
                    state.event.clear()
            yield {
                "output_ids": [7],
                "meta_info": {"finish_reason": {"type": "abort" if request.rid in self.aborted else "stop"}},
            }
        finally:
            self.closed.add(request.rid)

    def abort_request(self, rid):
        # Match the real SGLang scheduler's prefix semantics, not just equality.
        self.aborted.extend(key for key in self.rid_to_state if key.startswith(rid))
        self.abort_sent.set()

    def finish(self, rid, *, queued_abort=False):
        state = self.rid_to_state[rid]
        state.finished = True
        if not queued_abort:
            del self.rid_to_state[rid]
        state.event.set()

    async def flush_cache_communicator(self, _request):
        self.flush_calls += 1
        return [SimpleNamespace(success=success) for success in self.flush_results.pop(0)]

    async def release_memory_occupation(self, _request, _context):
        assert not self.rid_to_state, "release while scheduler still owns a request"
        self.release_calls += 1


@pytest.fixture
def server(monkeypatch):
    instance = object.__new__(SGLangHttpServer)
    instance.config = SimpleNamespace(
        max_model_len=131072,
        prompt_length=114688,
        response_length=16384,
        enable_rollout_routing_replay=False,
        mtp=None,
        free_cache_engine=True,
    )
    instance.model_config = SimpleNamespace(lora_rank=0, lora={})
    instance._disaggregation_role = "null"
    instance._pd_decode_peers = []
    instance.global_steps = 0
    instance.node_rank = 0
    instance.rollout_mode = RolloutMode.HYBRID
    instance.tokenizer_manager = ControlledTokenizerManager()
    monkeypatch.setattr(
        async_sglang_server.ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_name=lambda: "cpu-test")
    )
    return instance


def start_generation(server, request_id):
    return asyncio.create_task(server.generate([1, 2], {"max_new_tokens": 4}, request_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("queued_abort", [False, True])
async def test_cancel_waits_for_own_ack_and_leaves_other_session_running(server, queued_abort):
    manager = server.tokenizer_manager
    first = start_generation(server, "a")
    first_rid = await asyncio.wait_for(manager.registered.get(), 1)
    other = start_generation(server, "ab")
    other_rid = await asyncio.wait_for(manager.registered.get(), 1)

    first.cancel()
    await asyncio.wait_for(manager.abort_sent.wait(), 1)
    assert manager.aborted == [first_rid]
    assert not first.done(), "agent returned before the GPU scheduler acknowledged abort"
    assert not other.done()
    first.cancel()  # A second timeout cannot interrupt an in-progress drain.
    await asyncio.sleep(0)
    assert not first.done()

    manager.finish(first_rid, queued_abort=queued_abort)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, 1)
    assert first_rid not in manager.rid_to_state
    assert first_rid in manager.closed
    assert other_rid in manager.rid_to_state
    assert not other.done()

    manager.finish(other_rid)
    output = await asyncio.wait_for(other, 1)
    assert output.token_ids == [7]
    assert manager.aborted == [first_rid]
    assert other_rid in manager.closed


@pytest.mark.asyncio
async def test_cancel_before_scheduler_dispatch_does_not_enqueue_late_work(server):
    manager = server.tokenizer_manager
    manager.tokenize_gate.clear()
    task = start_generation(server, "tokenizing")
    await asyncio.wait_for(manager.tokenizing.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    manager.tokenize_gate.set()
    await asyncio.sleep(0)
    assert not manager.rid_to_state
    assert manager.registered.empty()
    assert not manager.aborted


@pytest.mark.asyncio
async def test_cancel_racing_a_terminal_ack_does_not_abort_another_request(server):
    manager = server.tokenizer_manager
    task = start_generation(server, "completed")
    rid = await asyncio.wait_for(manager.registered.get(), 1)
    manager.finish(rid)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not manager.rid_to_state
    assert not manager.aborted


@pytest.mark.asyncio
async def test_sleep_waits_for_all_scheduler_ranks_to_clear_finished_batches(server):
    manager = server.tokenizer_manager
    manager.flush_results = [[True, False], [True, True]]
    await server.sleep()
    assert manager.flush_calls == 2
    assert manager.release_calls == 1
    assert not manager.aborted


@pytest.mark.asyncio
@pytest.mark.parametrize("bootstrap_enabled", [True, False])
async def test_first_sleep_receives_real_communicator_ack_before_any_generation(server, monkeypatch, bootstrap_enabled):
    """Exercise SGLang's actual lazy receiver and RPC, with only transport faked.

    The negative control reproduces startup without the bootstrap: scheduler
    replies exist but cannot reach the communicator's Event until handle_loop
    starts. Never cancel that in-flight RPC while cleaning up the test.
    """
    manager = object.__new__(TokenizerManager)
    manager.event_loop = None
    manager.asyncio_tasks = set()
    replies = asyncio.Queue()
    sent = []
    received = []

    class SchedulerTransport:
        def send_pyobj(self, request):
            sent.append(type(request))
            response = (
                FlushCacheReqOutput(success=True)
                if isinstance(request, FlushCacheReqInput)
                else ReleaseMemoryOccupationReqOutput()
            )
            # SGLang expects one ACK per scheduler rank.
            for _ in range(2):
                replies.put_nowait(response)

        async def recv_pyobj(self):
            response = await replies.get()
            received.append(type(response))
            return response

    transport = SchedulerTransport()
    manager.flush_cache_communicator = _Communicator(transport, fan_out=2)
    manager.release_memory_occupation_communicator = _Communicator(transport, fan_out=2)
    manager.recv_from_detokenizer = transport
    manager.soft_watchdog = SimpleNamespace(disable=nullcontext, feed=lambda: None)

    def dispatch(response):
        communicator = (
            manager.flush_cache_communicator
            if isinstance(response, FlushCacheReqOutput)
            else manager.release_memory_occupation_communicator
        )
        communicator.handle_recv(response)

    async def watchdog():
        await asyncio.Future()

    manager._result_dispatcher = dispatch
    manager.sigterm_watchdog = watchdog
    manager.signal_handler_class = lambda _: SimpleNamespace(
        sigterm_handler=lambda: None, running_phase_sigquit_handler=lambda: None
    )
    # Keep real auto_create_handle_loop(), but do not change pytest's signals.
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", lambda *_args: None)
    if not bootstrap_enabled:
        manager.auto_create_handle_loop = lambda: None
    server.tokenizer_manager = manager
    task = asyncio.create_task(server.sleep())
    try:
        done, _ = await asyncio.wait([task], timeout=1)
        if bootstrap_enabled:
            assert task in done, "first sleep never received the scheduler ACK"
            task.result()
            assert len(sent) == 2 and len(received) == 4
            assert replies.empty()
            existing_tasks = set(manager.asyncio_tasks)
            manager.auto_create_handle_loop()
            assert manager.asyncio_tasks == existing_tasks, "bootstrap must remain idempotent"
        else:
            assert not done and manager.event_loop is None
            assert sent == [FlushCacheReqInput] and received == [] and replies.qsize() == 2
    finally:
        # Also drains a failed positive regression without cancelling its RPC.
        TokenizerManager.auto_create_handle_loop(manager)
        await asyncio.wait_for(task, 1)
        for background_task in manager.asyncio_tasks:
            background_task.cancel()
        await asyncio.gather(*manager.asyncio_tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_idle_deadline_refuses_unsafe_memory_release(server):
    manager = server.tokenizer_manager
    manager.flush_results = [[False]]
    with pytest.raises(TimeoutError, match="refusing to release"):
        await server._wait_for_scheduler_idle(timeout=0)
    assert manager.release_calls == 0


@pytest.mark.asyncio
async def test_cancelled_sleep_finishes_pending_flush_rpc_without_releasing_memory(server):
    entered = asyncio.Event()
    acknowledged = asyncio.Event()
    rpc_cancelled = False

    async def delayed_flush(_request):
        nonlocal rpc_cancelled
        entered.set()
        try:
            await acknowledged.wait()
        except asyncio.CancelledError:
            rpc_cancelled = True
            raise
        return [SimpleNamespace(success=True)]

    server.tokenizer_manager.flush_cache_communicator = delayed_flush
    task = asyncio.create_task(server.sleep())
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    acknowledged.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not rpc_cancelled
    assert server.tokenizer_manager.release_calls == 0


@pytest.mark.asyncio
async def test_backend_ids_remain_stable_for_deterministic_callers(server):
    manager = server.tokenizer_manager
    ids = []
    for _ in range(2):
        task = start_generation(server, "stable-deterministic-request")
        rid = await asyncio.wait_for(manager.registered.get(), 1)
        ids.append(rid)
        manager.finish(rid)
        await asyncio.wait_for(task, 1)
    assert ids[0] == ids[1]


@pytest.mark.asyncio
async def test_pd_cancellation_drains_prefill_and_decode_before_returning(server, monkeypatch):
    decode = copy.copy(server)
    decode._disaggregation_role = "decode"
    decode.tokenizer_manager = ControlledTokenizerManager()
    server._disaggregation_role = "prefill"
    server._pd_bootstrap_host = "127.0.0.1"
    server._disaggregation_bootstrap_port = 1
    server._pd_decode_peers = [
        SimpleNamespace(
            generate=SimpleNamespace(
                remote=lambda *args, **kwargs: asyncio.create_task(decode.generate(*args, **kwargs))
            )
        )
    ]
    monkeypatch.setattr(async_sglang_server.ray, "cancel", lambda ref, **_kwargs: ref.cancel())
    task = start_generation(server, "pd-request")
    prefill_rid = await asyncio.wait_for(server.tokenizer_manager.registered.get(), 1)
    decode_rid = await asyncio.wait_for(decode.tokenizer_manager.registered.get(), 1)
    task.cancel()
    await asyncio.wait_for(server.tokenizer_manager.abort_sent.wait(), 1)
    await asyncio.wait_for(decode.tokenizer_manager.abort_sent.wait(), 1)
    assert not task.done()
    server.tokenizer_manager.finish(prefill_rid)
    await asyncio.sleep(0)
    assert not task.done()
    decode.tokenizer_manager.finish(decode_rid)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not server.tokenizer_manager.rid_to_state
    assert not decode.tokenizer_manager.rid_to_state
