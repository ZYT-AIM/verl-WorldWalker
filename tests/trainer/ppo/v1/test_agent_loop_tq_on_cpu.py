# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import pytest
import torch
from omegaconf import OmegaConf

import verl.trainer.ppo.v1.agent_loop_tq as agent_loop_tq_module
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ, _settle_session_tasks


def test_settle_session_tasks_waits_for_siblings_after_failure():
    async def run():
        settled = asyncio.Event()

        async def fail():
            raise RuntimeError("session failed")

        async def finish_later():
            await asyncio.sleep(0.01)
            settled.set()

        tasks = [asyncio.create_task(fail()), asyncio.create_task(finish_later())]
        errors = await _settle_session_tasks(tasks)

        assert settled.is_set()
        assert all(task.done() for task in tasks)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)

    asyncio.run(run())


_WorkerTQ = AgentLoopWorkerTQ.__ray_metadata__.modified_class


class _DummyWorker:
    _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
    _compute_position_ids = AgentLoopWorker._compute_position_ids
    _compute_score = AgentLoopWorker._compute_score
    _compute_teacher_logprobs = AgentLoopWorker._compute_teacher_logprobs
    distillation_enabled = False

    def __init__(self, topk_log_probs: int):
        self.rollout_config = OmegaConf.create({"topk_log_probs": topk_log_probs})
        self.processor = None
        self.reward_loop_worker_handles = None


def _output(extra_fields: dict) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[101, 102, 103],
        response_ids=[11, 12],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields=extra_fields,
    )


async def _postprocess(monkeypatch, worker: _DummyWorker, output: AgentLoopOutput, validate: bool):
    captured = {}

    async def async_kv_batch_put(*, keys, fields, tags, partition_id):
        captured["fields"] = fields

    monkeypatch.setattr(agent_loop_tq_module.tq, "async_kv_batch_put", async_kv_batch_put)
    await _WorkerTQ._agent_loop_postprocess(
        worker, output, validate, uid="u0", session_id=0, global_steps=1, raw_prompt=[{"role": "user", "content": "hi"}]
    )
    return captured["fields"]


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_stores_unpadded_rollout_topk(monkeypatch):
    output = _output(
        {"response_topk_ids": [[11, 13], [12, 14]], "response_topk_log_probs": [[-0.1, -2.0], [-0.2, -1.5]]}
    )

    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), output, validate=False)

    ids, log_probs = fields["rollout_topk_ids"][0], fields["rollout_topk_log_probs"][0]
    assert ids.shape == (5, 2) and ids.dtype == torch.int32
    assert log_probs.shape == (5, 2) and log_probs.dtype == torch.float32
    assert ids[2].tolist() == [11, 13] and ids[3].tolist() == [12, 14]
    assert log_probs[2].tolist() == pytest.approx([-0.1, -2.0]) and log_probs[3].tolist() == pytest.approx([-0.2, -1.5])
    assert ids[0].tolist() == [0, 1] and ids[4].tolist() == [0, 1]
    assert "response_topk_ids" not in fields["extra_fields"][0]


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_skips_rollout_topk_on_validate(monkeypatch):
    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), _output({}), validate=True)

    assert "rollout_topk_ids" not in fields.keys()
    assert "rollout_topk_log_probs" not in fields.keys()


@pytest.mark.asyncio
async def test_complete_tool_trajectory_is_one_row_with_assistant_only_loss(monkeypatch):
    output = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12, 201, 202, 203, 13, 14],
        response_mask=[1, 1, 0, 0, 0, 1, 1],
        response_logprobs=[-0.1, -0.2, 0.0, 0.0, 0.0, -0.3, -0.4],
        reward_score=0.75,
        num_turns=4,
        metrics=AgentLoopMetrics(),
    )
    captured = {}

    async def publish(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(agent_loop_tq_module.tq, "async_kv_batch_put", publish)
    await _WorkerTQ._agent_loop_postprocess(
        _DummyWorker(topk_log_probs=0), output, False, uid="episode", session_id=1, global_steps=1
    )
    assert captured["keys"] == ["episode_1_0"]
    fields = captured["fields"]
    assert len(fields) == 1
    assert fields["input_ids"][0].tolist() == [101, 102, 11, 12, 201, 202, 203, 13, 14]
    assert fields["loss_mask"][0].tolist() == [1, 1, 0, 0, 0, 1, 1]
    assert fields["response_mask"][0].tolist() == fields["loss_mask"][0].tolist()
    assert fields["rollout_log_probs"][0].tolist() == pytest.approx(output.response_logprobs)
    assert fields["rm_scores"][0].tolist() == [0, 0, 0, 0, 0, 0, 0.75]
    assert captured["tags"][0]["seq_len"] == 9


def _recovery_manager():
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ

    manager = object.__new__(AgentLoopManagerTQ)
    manager.config = manager.llm_client = manager.teacher_client = manager.reward_loop_worker_handles = None
    manager._worker_prompts = [{}]
    manager._worker_restarts = [0]
    manager._max_worker_restarts = 2
    manager._health_probes = {}
    manager._health_probe_started = {}
    manager._next_health_check = 0
    manager.agent_loop_workers = [None]
    return manager


def _prompt_row(uid, validate=False):
    import numpy as np

    from verl.utils import tensordict_utils as tu

    row = tu.get_tensordict({"uid": np.array([uid], dtype=object), "index": torch.tensor([7])})
    tu.assign_non_tensor_data(row, "global_steps", 3)
    if validate:
        tu.assign_non_tensor_data(row, "validate", True)
    return row


def test_dead_worker_recovery_preserves_finished_groups_and_dispatch_version(monkeypatch):
    from types import SimpleNamespace

    manager = _recovery_manager()
    train_row, val_row = _prompt_row("unfinished"), _prompt_row("validation", validate=True)
    manager._worker_prompts[0] = {
        ("train", "unfinished"): train_row,
        ("train", "finished"): _prompt_row("finished"),
        ("train", "consumed"): _prompt_row("consumed"),
        ("val", "validation"): val_row,
    }
    dispatched, cleared, updated, options = [], [], [], []
    worker = SimpleNamespace(
        health=SimpleNamespace(remote=lambda: "healthy"),
        generate_sequences=SimpleNamespace(remote=lambda batch: dispatched.append(batch) or "ack"),
    )
    factory = SimpleNamespace(options=lambda **kw: options.append(kw) or SimpleNamespace(remote=lambda *args: worker))
    manager.agent_loop_workers_class = factory
    monkeypatch.setattr(
        agent_loop_tq_module.ray, "nodes", lambda: [{"NodeID": "ab" * 28, "Alive": True, "Resources": {"CPU": 4}}]
    )
    monkeypatch.setattr(agent_loop_tq_module.ray, "get", lambda ref, **kw: None)
    monkeypatch.setattr(agent_loop_tq_module.tq, "kv_clear", lambda **kw: cleared.append(kw))
    monkeypatch.setattr(agent_loop_tq_module.tq, "kv_put", lambda **kw: updated.append(kw))
    metadata = {
        "train": {
            "unfinished": {"is_prompt": True, "status": "running", "global_steps": 3},
            "unfinished_0_0": {},
            "finished": {"is_prompt": True, "status": "finished", "global_steps": 2},
            "finished_0_0": {},
        },
        "val": {"validation": {"is_prompt": True, "status": "pending", "global_steps": 3}},
    }
    assert manager._recover_worker(0, metadata)
    assert cleared == [{"keys": ["unfinished_0_0"], "partition_id": "train"}]
    assert {item["key"] for item in updated} == {"unfinished", "validation"}
    assert all(item["tag"]["global_steps"] == 3 and item["tag"]["status"] == "pending" for item in updated)
    assert len(dispatched) == 2
    assert dispatched[0]["uid"][0] == "unfinished"
    assert dispatched[1]["validate"]
    assert set(manager._worker_prompts[0]) == {("train", "unfinished"), ("val", "validation")}
    assert options[0]["max_restarts"] == options[0]["max_task_retries"] == 0
    manager._worker_restarts[0] = 2
    with pytest.raises(RuntimeError, match="exceeded 2 restarts"):
        manager._recover_worker(0, metadata)


def test_health_poll_recovers_only_confirmed_dead_actor(monkeypatch):
    from types import SimpleNamespace

    from ray.exceptions import ActorDiedError

    manager = _recovery_manager()
    worker = SimpleNamespace(health=SimpleNamespace(remote=lambda: "probe"))
    manager.agent_loop_workers = [worker]
    monkeypatch.setattr(agent_loop_tq_module.ray, "wait", lambda refs, **kw: (refs, []))
    recovered = []
    manager._recover_worker = lambda index, metadata: recovered.append(index) or True

    def dead(ref):
        raise ActorDiedError()

    monkeypatch.setattr(agent_loop_tq_module.ray, "get", dead)
    assert manager.recover_workers({})
    assert recovered == [0]
    manager._next_health_check = 0

    def application_error(ref):
        raise RuntimeError("status publication failed")

    monkeypatch.setattr(agent_loop_tq_module.ray, "get", application_error)
    with pytest.raises(RuntimeError, match="publication failed"):
        manager.recover_workers({})
    assert recovered == [0]


def test_unresponsive_sampler_does_not_wait_forever(monkeypatch):
    manager = _recovery_manager()
    manager._health_probes = {0: "probe"}
    manager._health_probe_started = {0: 0}
    manager._next_health_check = 1000
    monkeypatch.setattr(agent_loop_tq_module.time, "monotonic", lambda: 301)
    monkeypatch.setattr(agent_loop_tq_module.ray, "wait", lambda refs, **kw: ([], refs))
    with pytest.raises(TimeoutError, match="refusing unsafe replay"):
        manager.recover_workers({})


def test_recovery_after_real_ray_actor_process_death(monkeypatch, tmp_path):
    import os
    import time

    import ray

    from verl.utils import tensordict_utils as tu

    if ray.is_initialized():
        pytest.skip("requires an isolated local Ray runtime")

    @ray.remote
    class Metadata:
        def __init__(self):
            self.items = {"train": {"prompt": {"is_prompt": True, "status": "pending", "global_steps": 3}}}
            self.cleared = []

        def snapshot(self):
            return self.items

        def put(self, key, partition_id, tag):
            self.items.setdefault(partition_id, {}).setdefault(key, {}).update(tag)

        def clear(self, keys, partition_id):
            for key in keys:
                self.items[partition_id].pop(key, None)
                self.cleared.append(key)

        def deleted(self):
            return self.cleared

    @ray.remote
    class Producer:
        def __init__(self, metadata, *args):
            self.metadata = metadata
            self.release = asyncio.Event()
            self.tasks = set()

        async def health(self):
            return None

        async def generate_sequences(self, batch):
            uid = str(batch["uid"][0])
            await self.metadata.put.remote(uid, "train", {"status": "running"})

            async def produce():
                await self.metadata.put.remote(uid + "_0_0", "train", {"attempt_pid": os.getpid()})
                await self.release.wait()
                await self.metadata.put.remote(uid, "train", {"status": "finished"})

            task = asyncio.create_task(produce())
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)

        async def finish(self):
            self.release.set()

    def wait_until(predicate):
        deadline = time.monotonic() + 30
        while not predicate():
            if time.monotonic() > deadline:
                raise TimeoutError("actor recovery did not settle")
            time.sleep(0.05)

    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        metadata = Metadata.remote()
        monkeypatch.setattr(
            agent_loop_tq_module.tq, "kv_clear", lambda **kwargs: ray.get(metadata.clear.remote(**kwargs))
        )
        monkeypatch.setattr(agent_loop_tq_module.tq, "kv_put", lambda **kwargs: ray.get(metadata.put.remote(**kwargs)))
        monkeypatch.setattr(agent_loop_tq_module.tq, "kv_list", lambda: ray.get(metadata.snapshot.remote()))
        manager = _recovery_manager()
        manager.config = metadata
        manager.agent_loop_workers_class = Producer
        original = Producer.remote(metadata)
        manager.agent_loop_workers = [original]
        row = _prompt_row("prompt")
        tu.assign_non_tensor_data(row, "global_steps", 3)
        manager.generate_sequences(row)
        from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync

        replay_buffer = ReplayBufferAsync(
            trainer_mode="async",
            trainer_config={},
            max_off_policy_threshold=4,
            max_off_policy_strategy="drop",
            sampler_kwargs={},
            worker_health_fn=manager.recover_workers,
        )
        snapshot = lambda: ray.get(metadata.snapshot.remote())
        wait_until(lambda: "prompt_0_0" in snapshot()["train"])
        old_pid = snapshot()["train"]["prompt_0_0"]["attempt_pid"]
        ray.kill(original, no_restart=True)

        def recovered():
            replay_buffer._sync_metadata_from_transfer_queue()
            return manager._worker_restarts[0] == 1

        wait_until(recovered)
        replacement = manager.agent_loop_workers[0]
        wait_until(lambda: snapshot()["train"].get("prompt_0_0", {}).get("attempt_pid") not in (None, old_pid))
        assert ray.get(metadata.deleted.remote()) == ["prompt_0_0"]
        assert snapshot()["train"]["prompt"]["global_steps"] == 3
        ray.get(replacement.finish.remote())
        wait_until(lambda: snapshot()["train"]["prompt"]["status"] == "finished")
        replay_buffer._sync_metadata_from_transfer_queue()
        assert replay_buffer.finished_keys["train"] == {"prompt"}
        assert manager._worker_prompts == [{}]
    finally:
        ray.shutdown()


@pytest.mark.parametrize("validate", [True, False])
def test_dispatch_chunked_batch_unwraps_validation_flag(monkeypatch, validate):
    from types import SimpleNamespace

    from verl.utils import tensordict_utils as tu

    manager = _recovery_manager()
    manager._worker_prompts = [{}, {}]
    rows = [_prompt_row("first"), _prompt_row("second")]
    batch = tu.concat_tensordict(rows)
    tu.assign_non_tensor_data(batch, "validate", validate)
    # Match the production batch: get() keeps the wrapper even after chunking.
    assert isinstance(batch.chunk(2)[0].get("validate"), agent_loop_tq_module.NonTensorData)
    dispatched = []
    worker = SimpleNamespace(generate_sequences=SimpleNamespace(remote=lambda chunk: dispatched.append(chunk) or "ack"))
    manager.agent_loop_workers = [worker, worker]
    monkeypatch.setattr(agent_loop_tq_module.ray, "get", lambda ref: None)
    manager.generate_sequences(batch)
    partition = "val" if validate else "train"
    assert list(manager._worker_prompts[0]) == [(partition, "first")]
    assert list(manager._worker_prompts[1]) == [(partition, "second")]
    assert len(dispatched) == 2
    assert all(chunk["validate"] is validate for chunk in dispatched)


@pytest.mark.parametrize("num_workers", [1, 2, 8])
@pytest.mark.parametrize("validate", [False, True])
def test_dispatch_restored_jagged_prompts_preserves_rows(monkeypatch, num_workers, validate):
    from types import SimpleNamespace

    from verl.utils import tensordict_utils as tu

    lengths = [3, 5, 2, 6, 4]
    uids = [f"restored-{i}" for i in range(len(lengths))]
    batch = tu.concat_tensordict([_prompt_row(uid) for uid in uids])
    token_rows = [torch.arange(length) + 10 * i for i, length in enumerate(lengths)]
    batch["input_ids"] = torch.nested.nested_tensor(token_rows, layout=torch.jagged)
    tu.assign_non_tensor_data(batch, "validate", validate)

    manager = _recovery_manager()
    manager._worker_prompts = [{} for _ in range(num_workers)]
    dispatched = []
    worker = SimpleNamespace(generate_sequences=SimpleNamespace(remote=lambda chunk: dispatched.append(chunk) or "ack"))
    manager.agent_loop_workers = [worker] * num_workers
    monkeypatch.setattr(agent_loop_tq_module.ray, "get", lambda ref: None)

    manager.generate_sequences(batch)

    partition = "val" if validate else "train"
    cached = {key: row for prompts in manager._worker_prompts for key, row in prompts.items()}
    assert set(cached) == {(partition, uid) for uid in uids}
    assert sum(len(chunk) for chunk in dispatched) == len(lengths)
    for i, uid in enumerate(uids):
        row = cached[partition, uid]
        assert row.batch_size == torch.Size([1])
        assert row["global_steps"] == 3
        assert row["validate"] is validate
        torch.testing.assert_close(row["input_ids"].unbind()[0], token_rows[i])
