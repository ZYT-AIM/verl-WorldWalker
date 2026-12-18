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
"""Bind each HTTP actor's device mask before SGLang imports CUDA libraries."""

import asyncio
from types import SimpleNamespace

import pytest

from verl.workers.rollout.sglang_rollout import async_sglang_server as server_module


class RemoteMethod:
    def __init__(self, result=None):
        self.result = result

    async def remote(self, *args, **kwargs):
        return self.result


class ServerFactory:
    def __init__(self):
        self.created = []

    def options(self, **options):
        self.options_used = options
        return self

    def remote(self, **kwargs):
        self.created.append((self.options_used, kwargs))
        return SimpleNamespace(
            launch_server=RemoteMethod(),
            get_master_address=RemoteMethod(("127.0.0.1", 30001)),
            get_server_address=RemoteMethod(("127.0.0.1", 30002)),
        )


@pytest.mark.parametrize("no_ray_mask,nnodes", [(False, 1), (True, 1), (False, 2)])
def test_mask_is_set_in_worker_runtime_before_actor_constructor(monkeypatch, no_ray_mask, nnodes):
    keyword = server_module.visible_devices_keyword
    no_set = f"RAY_EXPERIMENTAL_NOSET_{keyword}"
    if no_ray_mask:
        monkeypatch.setenv(no_set, "1")
    else:
        monkeypatch.delenv(no_set, raising=False)
    platform = SimpleNamespace(
        ray_noset_envvars=lambda: [no_set],
        rollout_env_vars=lambda: {"PRESERVED_PLATFORM_SETTING": "1"},
    )
    monkeypatch.setattr(server_module, "get_platform", lambda: platform)
    replica = object.__new__(server_module.SGLangReplica)
    replica.replica_rank = 1
    replica.config = SimpleNamespace(
        tensor_model_parallel_size=8,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        ray_actor_max_concurrency=16,
    )
    replica.model_config = None
    replica.rollout_mode = None
    replica.world_size = 8
    replica.nnodes = nnodes
    replica.gpus_per_node = 16 if nnodes == 1 else 4
    replica.gpus_per_replica_node = 8 // nnodes
    replica.is_reward_model = replica.is_teacher_model = False
    replica.name_suffix = ""
    replica.servers = []
    replica.server_class = ServerFactory()
    full_mask = ",".join(map(str, range(16)))
    replica.workers = [
        SimpleNamespace(
            __ray_call__=RemoteMethod(
                (
                    f"node-{i // replica.gpus_per_replica_node}",
                    full_mask if no_ray_mask else str(i + 8 if nnodes == 1 else i % 4),
                )
            )
        )
        for i in range(8)
    ]
    asyncio.run(replica.launch_servers())
    assert len(replica.server_class.created) == nnodes
    for options, constructor in replica.server_class.created:
        expected = full_mask if no_ray_mask else ("8,9,10,11,12,13,14,15" if nnodes == 1 else "0,1,2,3")
        assert options["runtime_env"]["env_vars"][keyword] == expected
        assert constructor["cuda_visible_devices"] == expected
        assert options["runtime_env"]["env_vars"][no_set] == "1"
        assert options["runtime_env"]["env_vars"]["PRESERVED_PLATFORM_SETTING"] == "1"
        assert constructor["base_gpu_id"] == (8 if no_ray_mask else 0)
