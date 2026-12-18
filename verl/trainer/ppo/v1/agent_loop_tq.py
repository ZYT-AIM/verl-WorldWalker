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

# TODO: move this file to verl.experimental.agent_loop after V1 is stable
"""TransferQueue adapter for AgentLoopManager and AgentLoopWorker"""

import asyncio
import logging
import os
import time
from typing import Any
from uuid import uuid4

import ray
import torch
import transfer_queue as tq
from tensordict import NonTensorData, NonTensorStack, TensorDict

from verl.experimental.agent_loop import (
    AgentLoopManager,
    AgentLoopOutput,
    AgentLoopWorker,
    get_trajectory_info,
)
from verl.utils.ray_utils import auto_await
from verl.utils.tensordict_utils import concat_tensordict, list_of_dict_to_tensordict
from verl.utils.transferqueue_utils import async_transfer_queue_call

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def apply_greedy_sampling_params(params: dict[str, Any]) -> None:
    params["top_p"] = 1.0
    params["top_k"] = -1
    params["temperature"] = 0


async def _settle_session_tasks(tasks: list[asyncio.Task[Any]]) -> list[BaseException]:
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [result for result in results if isinstance(result, BaseException)]


@ray.remote
class AgentLoopWorkerTQ(AgentLoopWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()
        self.background_error = None

    def _prompt_done(self, task: asyncio.Task) -> None:
        self.background_tasks.discard(task)
        if task.cancelled():
            self.background_error = "Prompt task was cancelled before publishing its terminal status"
        elif error := task.exception():
            self.background_error = repr(error)
            logger.error(
                "Prompt task failed before publishing terminal status",
                exc_info=(type(error), error, error.__traceback__),
            )

    async def health(self) -> None:
        if self.background_error is not None:
            raise RuntimeError(f"Sampler failed to publish prompt status: {self.background_error}")

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Spawn agent loop for each sample in the batch without waiting for the results."""
        validate = batch["validate"] if "validate" in batch else False
        batch.pop("validate", None)
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )
        # the trainer never consumes the sampler head on validation rollouts
        if config.topk_log_probs and not validate:
            sampling_params["topk_log_probs"] = config.topk_log_probs

        # override sampling params for validation
        if validate:
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["top_k"] = config.val_kwargs.top_k
            sampling_params["temperature"] = config.val_kwargs.temperature

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch:
            default_agent_loop = config.agent.default_agent_loop
            batch["agent_name"] = NonTensorData(default_agent_loop)

        trajectory_info = await get_trajectory_info(batch["global_steps"], batch["index"], validate)

        # create background tasks for each sample in the batch
        for i in range(len(batch)):
            # TODO(wuxibin): add trace support
            trace_this_sample = False
            prompt = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    prompt[k] = v[i]
                elif isinstance(v, NonTensorStack):
                    prompt[k] = v[i].data
                elif isinstance(v, NonTensorData):
                    prompt[k] = v.data
                else:
                    logger.exception(f"Unsupported type {type(v)} for key {k}")

            # “fire-and-forget” background tasks
            task = asyncio.create_task(
                self._run_prompt(prompt, sampling_params, trajectory=trajectory_info[i], trace=trace_this_sample)
            )
            self.background_tasks.add(task)
            task.add_done_callback(self._prompt_done)

    async def _run_prompt(self, prompt: dict, sampling_params: dict, trajectory: dict, trace: bool = False) -> None:
        """Spawn multiple agent loops in parallel according to rollout.n or rollout.val_kwargs.n."""
        uid, partition_id = prompt["uid"], "train" if not trajectory["validate"] else "val"
        await async_transfer_queue_call(tq.async_kv_put, key=uid, partition_id=partition_id, tag={"status": "running"})
        tasks = []
        try:
            # NOTE: user can dynamically adjust n for each sample here, e.g according to task difficulty.
            config = self.config.actor_rollout_ref.rollout
            n = prompt.pop("__rollout_n__", config.n if not trajectory["validate"] else config.val_kwargs.n)
            do_sample = prompt.pop("__do_sample__", True)

            run_sampling_params = dict(sampling_params)
            if not trajectory["validate"] and not do_sample:
                apply_greedy_sampling_params(run_sampling_params)

            tasks = []
            for i in range(n):
                task = asyncio.create_task(
                    self._run_agent_loop(
                        run_sampling_params,
                        trajectory=trajectory,
                        trace=trace,
                        session_id=i,
                        _expected_num_sessions=n,
                        **prompt,
                    )
                )
                tasks.append(task)

            # Publish a terminal status only after every session settles, so no sibling can write after
            # ReplayBuffer clears a failed group.
            session_errors = await _settle_session_tasks(tasks)
            if session_errors:
                for error in session_errors:
                    logger.error(
                        f"Error in _run_prompt for uid={uid}",
                        exc_info=(type(error), error, error.__traceback__),
                    )
                status = "failure"
            else:
                status = "finished"
            await async_transfer_queue_call(tq.async_kv_put, key=uid, partition_id=partition_id, tag={"status": status})
        except Exception as e:
            logger.exception(f"Error in _run_prompt: {e}")
            if tasks:
                await _settle_session_tasks(tasks)
            await async_transfer_queue_call(
                tq.async_kv_put, key=uid, partition_id=partition_id, tag={"status": "failure"}
            )

    async def _agent_loop_postprocess(
        self, output: AgentLoopOutput | list[AgentLoopOutput], validate, **kwargs
    ) -> None:
        """Put agent loop outputs into TransferQueue."""
        uid, session_id = kwargs["uid"], kwargs["session_id"]
        outputs = output if isinstance(output, list) else [output]
        if not outputs:
            logger.warning(f"Empty output for prompt {uid}_{session_id}")
            return

        await self._compute_score(outputs, kwargs=kwargs)

        final_output = outputs[-1]
        # TODO: Support output:list[AgentLoopOutput]
        await self._compute_teacher_logprobs(
            final_output,
            prompt_ids=final_output.prompt_ids,
            response_ids=final_output.response_ids,
            validate=validate,
            sample_kwargs=kwargs,
        )

        if final_output.reward_score is not None:
            for output in outputs[:-1]:
                output.reward_score = final_output.reward_score
                output.extra_fields["reward_extra_info"] = final_output.extra_fields["reward_extra_info"]

        # NOTE: agent loop may has multiple outputs, put each output into TransferQueue.
        # key format: {uid}_{session_id}_{index}
        # - uid: raw prompt uid from dataset
        # - session_id: session id for rollout.n sampling
        # - index: index of agent loop output
        keys, fields, tags = [], [], []
        for i, output in enumerate(outputs):
            prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
            responses = torch.tensor(output.response_ids, dtype=torch.int64)
            input_ids = torch.cat([prompts, responses], dim=0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
            position_ids = self._compute_position_ids(
                input_ids.unsqueeze(0), attention_mask.unsqueeze(0), multi_modal_inputs
            ).squeeze(0)

            keys.append(f"{uid}_{session_id}_{i}")
            field = output.as_dict()
            field.update(kwargs)
            # do not store raw image/video
            field.pop("multi_modal_data", None)
            # TODO: uniform response_mask and loss_mask
            field["loss_mask"] = field["response_mask"]
            field["input_ids"] = input_ids
            field["position_ids"] = position_ids
            field["multi_modal_inputs"] = multi_modal_inputs
            fields.append(field)
            prompt_len, response_len = field["prompts"].size(0), field["responses"].size(0)
            tags.append(
                {
                    "status": "success",
                    "prompt_len": prompt_len,
                    "response_len": response_len,
                    "seq_len": prompt_len + response_len,
                    # These tags are used for off-policy staleness control, if a trajectory
                    # spans too many global steps, we need to filter it out.
                    # global_steps: which global steps this sample is from dataloader
                    "global_steps": kwargs["global_steps"],
                    # Preserve per-prompt __rollout_n__ after _run_prompt resolves it.
                    "expected_num_sessions": kwargs.get("_expected_num_sessions"),
                    # min_global_steps: start generation model weights version of this trajectory
                    "min_global_steps": field["extra_fields"].get("min_global_steps"),
                    # max_global_steps: end generation model weights version of this trajectory
                    "max_global_steps": field["extra_fields"].get("max_global_steps"),
                }
            )

        await async_transfer_queue_call(
            tq.async_kv_batch_put,
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id="train" if not validate else "val",
        )


class AgentLoopManagerTQ(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = AgentLoopWorkerTQ
        super().__init__(*args, **kwargs)
        self._worker_prompts = []
        self._worker_restarts = []
        self._health_probes = {}
        self._health_probe_started = {}
        self._next_health_check = 0.0
        self._max_worker_restarts = int(os.getenv("VERL_SAMPLER_MAX_RESTARTS", "3"))
        if self._max_worker_restarts < 0:
            raise ValueError("VERL_SAMPLER_MAX_RESTARTS must be non-negative")

    async def _init_agent_loop_workers(self):
        await super()._init_agent_loop_workers()
        self._worker_prompts = [{} for _ in self.agent_loop_workers]
        self._worker_restarts = [0 for _ in self.agent_loop_workers]

    def _recover_worker(self, index: int, metadata: dict) -> bool:
        """Called only after Ray confirms the old actor is dead, fencing its writes."""
        if self._worker_restarts[index] >= self._max_worker_restarts:
            raise RuntimeError(f"Sampler worker {index} exceeded {self._max_worker_restarts} restarts")
        self._worker_restarts[index] += 1
        self._health_probes.pop(index, None)
        self._health_probe_started.pop(index, None)
        # Do not enable transparent actor-task retries: dispatch returns before its
        # background episodes settle, and partial queue writes need explicit cleanup.
        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        if not node_ids:
            raise RuntimeError("No CPU node is available for sampler recovery")
        worker = self.agent_loop_workers_class.options(
            name=f"agent_loop_worker_recovery_{index}_{uuid4().hex[:8]}",
            max_restarts=0,
            max_task_retries=0,
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node_ids[index % len(node_ids)], soft=True
            ),
        ).remote(self.config, self.llm_client, self.teacher_client, self.reward_loop_worker_handles)
        self.agent_loop_workers[index] = worker
        # Constructor failure or an unresponsive replacement must stop the job,
        # rather than leave an apparently healthy trainer polling forever.
        ray.get(worker.health.remote(), timeout=300)
        replay = {}
        for (partition_id, uid), row in list(self._worker_prompts[index].items()):
            items = metadata.get(partition_id, {})
            tag = items.get(uid)
            if tag is None or tag.get("status") not in ("pending", "running"):
                del self._worker_prompts[index][partition_id, uid]
                continue
            partial_keys = [key for key in items if key.split("_", 1)[0] == uid and key != uid]
            if partial_keys:
                tq.kv_clear(keys=partial_keys, partition_id=partition_id)
            # Preserve dispatch version and prompt UID. Retrying must not make old
            # samples look fresh, nor combine trajectories from different attempts.
            tq.kv_put(key=uid, partition_id=partition_id, tag={**tag, "status": "pending"})
            replay.setdefault(partition_id, []).append(row)
        for rows in replay.values():
            ray.get(worker.generate_sequences.remote(concat_tensordict(rows).clone()), timeout=300)
        logger.warning(
            "Restarted dead sampler worker %d (attempt %d/%d); reissued %d unfinished prompt groups",
            index,
            self._worker_restarts[index],
            self._max_worker_restarts,
            sum(map(len, replay.values())),
        )
        return True

    def recover_workers(self, metadata: dict) -> bool:
        """Poll death notifications while the replay buffer waits for terminal groups."""
        for prompts in self._worker_prompts:
            for partition_id, uid in list(prompts):
                tag = metadata.get(partition_id, {}).get(uid)
                if tag is None or tag.get("status") in ("finished", "failure"):
                    del prompts[partition_id, uid]
        now = time.monotonic()
        if now >= self._next_health_check:
            for index, worker in enumerate(self.agent_loop_workers):
                if index not in self._health_probes:
                    self._health_probes[index] = worker.health.remote()
                    self._health_probe_started[index] = now
            self._next_health_check = now + 5
        if not self._health_probes:
            return False
        ready, _ = ray.wait(list(self._health_probes.values()), num_returns=len(self._health_probes), timeout=0)
        changed = False
        ready = set(ready)
        for index, ref in list(self._health_probes.items()):
            if ref not in ready:
                if now - self._health_probe_started[index] > 300:
                    raise TimeoutError(f"Sampler worker {index} health probe timed out; refusing unsafe replay")
                continue
            del self._health_probes[index]
            del self._health_probe_started[index]
            try:
                ray.get(ref)
            except ray.exceptions.ActorDiedError:
                changed = self._recover_worker(index, metadata) or changed
            # Other errors (including ActorUnavailableError) propagate. An actor
            # that is merely unreachable may still write; it is not safe to replay.
        return changed

    @classmethod
    @auto_await
    async def create(cls, *args, **kwargs):
        """Create agent loop manager."""
        instance = cls(*args, **kwargs)
        await instance._init_agent_loop_workers()
        return instance

    def generate_sequences(self, prompts: TensorDict) -> None:
        """
        Dispatch input batch to agent loop workers without blocking. Workers should put agent loop outputs
        into TransferQueue once an agent loop finished.

        Args:
            prompts (TensorDict): Input batch from train or validation dataset.
        """
        chunks = prompts.chunk(len(self.agent_loop_workers))
        refs = []
        for index, (worker, chunk) in enumerate(zip(self.agent_loop_workers, chunks, strict=False)):
            # Indexing unwraps NonTensorData; TensorDict.get() returns the
            # tensorclass wrapper, which deliberately rejects bool conversion.
            validate = chunk["validate"] if "validate" in chunk else False
            partition_id = "val" if validate else "train"
            for row in chunk.chunk(len(chunk)):
                self._worker_prompts[index][partition_id, str(row["uid"][0])] = row.clone()
            refs.append((index, worker.generate_sequences.remote(chunk)))
        for index, ref in refs:
            try:
                ray.get(ref)
            except ray.exceptions.ActorDiedError:
                self._recover_worker(index, tq.kv_list() or {})
