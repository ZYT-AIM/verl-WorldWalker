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
"""Exercise cancellation over real Ray actor RPCs, without an inference model."""

import asyncio

import pytest
import ray
from omegaconf import OmegaConf

from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import TokenOutput


@ray.remote(num_cpus=0)
class ControlledGenerationActor:
    def __init__(self):
        self.requests = {}

    async def generate(self, request_id, prompt_ids, **_kwargs):
        marker = prompt_ids[0]
        request = {"cancelled": False, "finished": False, "gate": asyncio.Event()}
        self.requests[marker] = request
        try:
            await request["gate"].wait()
            return TokenOutput(token_ids=[7], log_probs=None)
        except asyncio.CancelledError:
            request["cancelled"] = True
            # Model a GPU request still executing after its Python owner was cancelled.
            await request["gate"].wait()
            raise
        finally:
            request["finished"] = True

    async def state(self, marker):
        request = self.requests.get(marker)
        return None if request is None else {key: request[key] for key in ("cancelled", "finished")}

    async def finish(self, marker):
        self.requests[marker]["gate"].set()


@pytest.fixture(scope="module")
def isolated_ray(tmp_path_factory):
    # Never attach to, kill, or reconfigure an existing training cluster.
    if ray.is_initialized():
        pytest.skip("cancellation regression requires its own CPU-only Ray cluster")
    ray.init(
        address="local",
        num_cpus=1,
        num_gpus=0,
        include_dashboard=False,
        object_store_memory=80 * 1024 * 1024,
        _temp_dir=str(tmp_path_factory.mktemp("cancel-ray")),
    )
    yield
    ray.shutdown()


async def wait_for_actor_state(actor, marker, predicate):
    async with asyncio.timeout(20):
        while True:
            state = await actor.state.remote(marker)
            if state is not None and predicate(state):
                return state
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_cancel_propagates_to_ray_and_waits_before_releasing_server(isolated_ray):
    actor = ControlledGenerationActor.remote()
    released = []
    config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "sglang"}}})
    client = LLMServerClient(config)

    async def acquire(_request_id, **_kwargs):
        return "cpu-test-server", actor

    client._acquire_server = acquire
    client._release_server = lambda server_id, request_id: released.append(request_id)
    first = asyncio.create_task(client.generate("first", prompt_ids=[1], sampling_params={}))
    other = asyncio.create_task(client.generate("other", prompt_ids=[2], sampling_params={}))
    try:
        await wait_for_actor_state(actor, 1, lambda state: not state["finished"])
        await wait_for_actor_state(actor, 2, lambda state: not state["finished"])
        first.cancel()
        await wait_for_actor_state(actor, 1, lambda state: state["cancelled"])
        assert not first.done(), "caller returned while remote cleanup was still pending"
        assert not released, "load balancer released a server with an outstanding cancelled request"
        first.cancel()
        await asyncio.sleep(0.01)
        assert not first.done()
        assert await actor.state.remote(2) == {"cancelled": False, "finished": False}

        await actor.finish.remote(1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, 20)
        assert await actor.state.remote(1) == {"cancelled": True, "finished": True}
        assert released == ["first"]
        assert not other.done()
        await actor.finish.remote(2)
        output = await asyncio.wait_for(other, 20)
        assert output.token_ids == [7]
        assert released == ["first", "other"]
    finally:
        # This actor belongs only to the isolated test cluster.
        ray.kill(actor)
        for task in (first, other):
            if not task.done():
                task.cancel()
        await asyncio.gather(first, other, return_exceptions=True)
