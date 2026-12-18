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
import copy
import gzip
import hashlib
import json
import logging
import os
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.experimental.nav_agent import archive
from verl.experimental.nav_agent.client import NavigationClient, gateway_urls
from verl.experimental.nav_agent.generation import (
    ContextLimitError,
    ModelLengthLimitError,
    episode_generation_budget,
    generation_budget,
    normalize_openai_messages,
    normalize_openai_tools,
    openai_completion,
    parse_qwen_tool_response,
    split_qwen_response,
    validate_token_output,
)
from verl.experimental.nav_agent.rewards import REWARD_TYPES, exception_record, score_result
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _preparation_executor(pid: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="nav-prepare")


def _token_digest(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()


def _assistant_signature(message: dict) -> dict:
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") for block in content if block.get("type") == "text" and block.get("text", "").strip()
        )
    reasoning = message.get("reasoning_content") or ""
    return {
        "role": message.get("role"),
        "content": content if content.strip() else "",
        "reasoning_content": reasoning if reasoning.strip() else "",
        "tool_calls": message.get("tool_calls") or [],
    }


@dataclass
class PolicyGeneration:
    prompt_ids: list[int]
    token_ids: list[int]
    log_probs: list[float]
    limit: int
    tools: list[dict]


@dataclass
class NavigationTrajectory:
    initial_prompt_ids: list[int] = field(default_factory=list)
    runtime_ids: list[int] = field(default_factory=list)
    response_mask: list[int] = field(default_factory=list)
    response_logprobs: list[float] = field(default_factory=list)
    wire_messages: list[dict] | None = None
    expected_assistant: dict | None = None
    tools: list[dict] = field(default_factory=list)
    template_kwargs: dict = field(default_factory=dict)
    multi_modal_data: dict = field(default_factory=dict)
    mm_processor_kwargs: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=lambda: {"generate_sequences": 0.0})
    extra_fields: dict = field(default_factory=dict)
    routed_experts: Any = None
    turns: list[dict] = field(default_factory=list)

    def append_routed_experts(self, routes: Any, total_tokens: int) -> None:
        routes = np.asarray(routes)
        captured_rows = total_tokens - 1
        if routes.ndim != 3 or routes.shape[0] not in (captured_rows, total_tokens):
            raise RuntimeError("Navigation R3 routes do not cover the full sampled token prefix")
        routes = routes[:captured_rows]
        previous = self.routed_experts
        if previous is not None:
            if previous.shape[1:] != routes.shape[1:] or len(previous) > len(routes):
                raise RuntimeError("Navigation R3 route shape changed between turns")
            routes = np.concatenate((previous, routes[len(previous) :]), axis=0)
        self.routed_experts = routes

    def output(self, session_id: str) -> AgentLoopOutput:
        if not self.turns:
            raise ValueError("Cannot assemble a navigation sample without generated tokens")
        runtime_response_length = len(self.runtime_ids) - len(self.initial_prompt_ids)
        if runtime_response_length != len(self.response_mask) or runtime_response_length != len(self.response_logprobs):
            raise ValueError("Navigation trajectory token/mask/logprob lengths differ")
        last_turn = self.turns[-1]
        end = last_turn["prompt_tokens"] + last_turn["response_tokens"]
        response_ids = self.runtime_ids[len(self.initial_prompt_ids) : end]
        response_length = len(response_ids)
        if not response_ids or self.response_mask[response_length - 1] != 1:
            raise ValueError("Navigation sample must end at an actual generated token")
        return AgentLoopOutput(
            prompt_ids=list(self.initial_prompt_ids),
            response_ids=list(response_ids),
            response_mask=self.response_mask[:response_length],
            response_logprobs=self.response_logprobs[:response_length],
            multi_modal_data={"images": self.multi_modal_data["images"][: last_turn["images"]]}
            if last_turn["images"]
            else {},
            mm_processor_kwargs=dict(self.mm_processor_kwargs),
            routed_experts=self.routed_experts,
            num_turns=last_turn["message_count"] + 1,
            metrics=dict(self.metrics),
            extra_fields={
                **self.extra_fields,
                "turn_scores": [],
                "tool_rewards": [],
                "nav_session_id": session_id,
                "nav_policy_turns": len(self.turns),
                "nav_trajectory_turns": copy.deepcopy(self.turns),
            },
        )


class NavPiAgentLoop(AgentLoopBase):
    def __init__(
        self,
        *args,
        gateway_url: str,
        controller_model_url: str,
        reward_type: str = "SR",
        context_window: int = 131072,
        max_new_tokens: int = 16384,
        max_tool_calls: int = 100,
        episode_timeout: float = 0,
        request_timeout: float = 60,
        chat_template_path: str,
        model_id: str = "",
        hf_model_type: str | None = None,
        archive_contents: str = "native",
        validation_archive_contents: str | None = None,
        **kwargs,
    ):
        super().__init__(*args, hf_model_type=hf_model_type, **kwargs)
        self.gateway_urls = gateway_urls(gateway_url)
        self.controller_model_url = controller_model_url
        self.reward_type = reward_type
        self.context_window = int(context_window)
        self.max_new_tokens = min(int(max_new_tokens), 16384)
        if type(max_tool_calls) is not int or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        self.max_tool_calls = max_tool_calls
        self.episode_timeout = float(episode_timeout)
        self.request_timeout = float(request_timeout)
        self.train_archive_contents = archive.parse_contents(archive_contents)
        self.validation_archive_contents = archive.parse_contents(
            validation_archive_contents if validation_archive_contents is not None else archive_contents
        )
        self._archive_roots()
        self.model_id = model_id or Path(str(self.config.actor_rollout_ref.model.path)).name
        if reward_type not in REWARD_TYPES:
            raise ValueError(f"Navigation reward must be one of {REWARD_TYPES}")
        if self.context_window != 131072:
            raise ValueError("This navigation contract requires the 131072-token context window")
        self._hf_model_type = hf_model_type
        self._chat_template_path = chat_template_path

    def _archive_roots(self) -> dict[str, Path]:
        roots = {}
        for phase, key in (("train", "rollout_data_dir"), ("validation", "validation_data_dir")):
            value = self.config.trainer.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Navigation archives require trainer.{key}")
            roots[phase] = Path(value).resolve()
        return roots

    def _archive_context(self, session_id: str, kwargs: dict) -> dict:
        info = dict(self.trajectory_info)
        step = int(info["step"])
        if step < 0 or type(info["validate"]) is not bool:
            raise ValueError("Navigation archive requires a nonnegative step and boolean validate flag")
        phase = "validation" if info["validate"] else "train"
        self.archive_contents = self.validation_archive_contents if info["validate"] else self.train_archive_contents
        self.receipt_dir = (
            None
            if self.archive_contents == ("native",)
            else self._archive_roots()[phase] / "episodes" / f"step_{step:06d}" / session_id
        )
        return {
            "phase": phase,
            "global_step": step,
            "uid": str(kwargs.get("uid", "")),
            "sample_index": int(info["sample_index"]),
            "rollout_index": int(kwargs.get("session_id", info["rollout_n"])),
            "trajectory_info": {key: int(value) if key != "validate" else value for key, value in info.items()},
        }

    def _verify_environment_archive(self, session_id: str, cleanup: dict) -> dict | None:
        directory = self.receipt_dir
        if directory is None:
            evidence = cleanup.get("archive") or {}
            if (
                cleanup.get("session_id") != session_id
                or cleanup.get("finished") is not True
                or cleanup.get("artifact_dir") is not None
                or evidence.get("contents") != ["native"]
                or evidence.get("retained") is not False
                or evidence.get("runtime_finished") is not True
            ):
                raise ValueError(f"Navigation temporary runtime cleanup is incomplete: {cleanup}")
            return None
        if cleanup.get("finished") is not True or cleanup.get("artifact_dir") != str(directory):
            raise ValueError(f"Navigation cleanup did not finish at the requested archive directory: {cleanup}")
        evidence = cleanup.get("archive") or {}
        if evidence.get("scope") != "environment" or evidence.get("complete") is not True:
            raise ValueError(f"Navigation environment archive is incomplete: {evidence}")
        manifest_path, marker_path = directory / archive.MANIFEST, directory / archive.COMPLETE
        if evidence.get("manifest") != str(manifest_path) or evidence.get("marker") != str(marker_path):
            raise ValueError("Navigation environment archive returned unexpected manifest or marker paths")
        digest = archive.sha256_file(manifest_path)
        if digest != evidence.get("manifest_sha256"):
            raise ValueError("Navigation environment manifest SHA256 differs from cleanup response")
        marker = json.loads(marker_path.read_text())
        if marker.get("session_id") != session_id or any(marker.get(key) != value for key, value in evidence.items()):
            raise ValueError("Navigation environment completion marker differs from cleanup response")
        manifest = json.loads(manifest_path.read_text())
        if archive.parse_contents(manifest.get("contents", "full")) != self.archive_contents:
            raise ValueError("Navigation environment archive retained different contents than requested")
        if (
            manifest.get("scope") != "environment"
            or manifest.get("session_id") != session_id
            or manifest.get("artifact_dir") != str(directory)
            or manifest.get("runtime_finished") is not True
        ):
            raise ValueError("Navigation environment manifest identity or completion state differs")
        seen = set()
        for entry in manifest["files"]:
            relative = Path(entry["path"])
            if relative.is_absolute() or ".." in relative.parts or str(relative) in seen or not relative.parts:
                raise ValueError(f"Invalid environment manifest path: {relative}")
            seen.add(str(relative))
            path = directory / relative
            if path.parent.resolve() != directory.joinpath(*relative.parts[:-1]):
                raise ValueError(f"Environment manifest path traverses a symlink: {relative}")
            mode = path.lstat().st_mode
            kind = entry["kind"]
            if kind == "file":
                if not stat.S_ISREG(mode) or path.stat().st_size != entry["size"]:
                    raise ValueError(f"Environment file type/size differs: {path}")
                if archive.sha256_file(path) != entry["sha256"]:
                    raise ValueError(f"Environment file SHA256 differs: {path}")
            elif kind == "symlink":
                if not stat.S_ISLNK(mode) or os.readlink(path) != entry["target"]:
                    raise ValueError(f"Environment symlink differs: {path}")
            elif kind == "directory":
                if not stat.S_ISDIR(mode):
                    raise ValueError(f"Environment directory differs: {path}")
            elif kind != "special" or stat.S_IFMT(mode) != entry["mode"]:
                raise ValueError(f"Environment artifact type differs: {path}")
        if not {"events.jsonl", "result.json"}.issubset(seen):
            raise ValueError("Environment manifest lacks required event/result artifacts")
        return {**evidence, "marker_sha256": archive.sha256_file(marker_path), "verified_files": len(seen)}

    @staticmethod
    def _failure_result(result: dict, exc: Exception, episode: dict, session_id: str, stage: str) -> dict:
        error = exception_record(exc, episode_id=episode.get("episode_id"), stage=stage)
        error["session_id"] = session_id
        key = (
            {"session_cleanup": "cleanup_error", "episode_archive": "archive_error"}.get(stage, "error")
            if result.get("error")
            else "error"
        )
        return {**result, "status": "engineering_error", key: error}

    def _prepare_episode_state(self):
        tokenizer = copy.deepcopy(self.tokenizer)
        processor = copy.copy(self.processor)
        template_path = Path(self._chat_template_path)
        if not template_path.is_absolute():
            template_path = Path(__file__).resolve().parents[3] / template_path
        template = template_path.read_text(encoding="utf-8")
        tokenizer.chat_template = template
        if processor is not None:
            processor.chat_template = template
            processor.tokenizer = tokenizer
        builder = create_continuous_token_builder(
            tokenizer,
            hf_model_type=self._hf_model_type,
            processor=processor,
            chat_template_kwargs={**dict(self.apply_chat_template_kwargs), "preserve_thinking": True},
            mm_processor_kwargs=dict(self.mm_processor_kwargs),
        )
        return tokenizer, processor, builder

    async def _prepare(self):
        preparation = self.loop.run_in_executor(_preparation_executor(os.getpid()), self._prepare_episode_state)
        try:
            state = await asyncio.shield(preparation)
        except asyncio.CancelledError:
            while not preparation.done():
                try:
                    await asyncio.shield(preparation)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not preparation.cancelled():
                preparation.exception()
            raise
        self.tokenizer, self.processor, self.continuous_token_builder = state

    async def _generate(
        self,
        body: dict,
        sampling_params: dict,
        session_id: str,
        request_id: str,
        trajectory: NavigationTrajectory,
    ) -> PolicyGeneration:
        state = trajectory
        messages = normalize_openai_messages(body["messages"])
        tools = normalize_openai_tools(body.get("tools") or [])
        template_kwargs = {**(body.get("chat_template_kwargs") or {}), "preserve_thinking": True}
        first_request = state.wire_messages is None
        if first_request:
            new_messages = messages
            state.tools = copy.deepcopy(tools)
            state.template_kwargs = copy.deepcopy(template_kwargs)
            self.continuous_token_builder.chat_template_kwargs.update(template_kwargs)
        else:
            previous_count = len(state.wire_messages)
            if tools != state.tools or template_kwargs != state.template_kwargs:
                raise ValueError("Navigation tools or chat template settings changed within an episode")
            if messages[:previous_count] != state.wire_messages:
                raise ValueError("Navigation wire history is not append-only; an earlier message changed")
            if len(messages) <= previous_count or messages[previous_count].get("role") != "assistant":
                raise ValueError("Navigation continuation is missing the preceding assistant message")
            if state.expected_assistant is None or _assistant_signature(
                messages[previous_count]
            ) != _assistant_signature(state.expected_assistant):
                raise ValueError("Navigation assistant replay differs from the acknowledged model response")
            new_messages = messages[previous_count + 1 :]
            if not new_messages or any(
                message.get("role") not in {"user", "tool", "system"} for message in new_messages
            ):
                raise ValueError("Navigation continuation must append environment messages after its assistant")

        new_media = await self.process_multi_modal_info(new_messages)
        self._assert_mm_supported(bool(new_media))
        if new_media.get("videos") or new_media.get("audios"):
            raise ValueError("Navigation trajectories support images, not video or audio tool results")
        new_images = list(new_media.get("images") or [])
        mm_kwargs = self._get_mm_processor_kwargs(None)
        if first_request:
            prompt_ids = await self.loop.run_in_executor(
                None,
                lambda: self.continuous_token_builder.build_initial_tokens(
                    messages,
                    tools=tools,
                    images=new_images or None,
                ),
            )
            generation_budget(
                len(prompt_ids),
                prompt_limit=int(self.rollout_config.prompt_length),
                context_window=self.context_window,
                max_new_tokens=self.max_new_tokens,
            )
            state.initial_prompt_ids = list(prompt_ids)
            state.runtime_ids = list(prompt_ids)
            state.mm_processor_kwargs = mm_kwargs
            if new_images:
                state.multi_modal_data["images"] = new_images
        else:
            context_messages = copy.deepcopy(new_messages)
            image_index = 0
            for message in context_messages:
                content = message.get("content")
                if isinstance(content, list):
                    for block in content:
                        if block.get("type") == "image":
                            if image_index >= len(new_images):
                                raise ValueError("Navigation image blocks do not match decoded images")
                            block["image"] = new_images[image_index]
                            image_index += 1
            if image_index != len(new_images):
                raise ValueError("Navigation decoded images do not match context image blocks")
            ledger_prefix = messages[: previous_count + 1]
            merged, mask, logprobs = await self.ct_merge_context_msg(
                ledger_prefix,
                ledger_prefix + context_messages,
                state.runtime_ids,
                state.response_mask,
                state.response_logprobs,
                tools=tools,
            )
            if merged.token_ids[: len(state.runtime_ids)] != state.runtime_ids:
                raise ValueError("Navigation context merge rewrote previously generated tokens")
            state.runtime_ids = merged.token_ids
            state.response_mask = mask
            state.response_logprobs = logprobs
            if new_images:
                state.multi_modal_data.setdefault("images", []).extend(new_images)
        state.wire_messages = copy.deepcopy(messages)
        requested_limit = body.get("max_completion_tokens", body.get("max_tokens", self.max_new_tokens))
        limit = episode_generation_budget(
            len(state.runtime_ids),
            initial_prompt_tokens=len(state.initial_prompt_ids),
            response_limit=int(self.rollout_config.response_length),
            context_window=self.context_window,
            max_new_tokens=min(self.max_new_tokens, int(requested_limit or self.max_new_tokens)),
        )
        params = dict(sampling_params)
        for name in ("temperature", "top_p", "top_k", "frequency_penalty", "presence_penalty", "stop"):
            if name in body:
                params[name] = body[name]
        params.pop("max_tokens", None)
        params["max_new_tokens"] = limit
        params["logprobs"] = True
        actual_prompt = list(state.runtime_ids)
        started = time.monotonic()
        generated = await self.server_manager.generate(
            request_id=session_id,
            prompt_ids=actual_prompt,
            sampling_params=params,
            image_data=state.multi_modal_data.get("images"),
            video_data=None,
            audio_data=None,
            mm_processor_output=None,
            mm_processor_kwargs=mm_kwargs,
        )
        validate_token_output(generated.token_ids, generated.log_probs, limit)
        if generated.routed_experts is not None:
            state.append_routed_experts(generated.routed_experts, len(actual_prompt) + len(generated.token_ids))
        elif getattr(self.rollout_config, "enable_rollout_routing_replay", False):
            raise RuntimeError("Navigation R3 is enabled but the rollout backend returned no routed experts")
        merged, mask, logprobs = await self.ct_merge_assistant_token(
            state.runtime_ids,
            list(generated.token_ids),
            state.response_mask,
            state.response_logprobs,
            assistant_logprobs=list(generated.log_probs),
        )
        if merged.token_ids != actual_prompt + list(generated.token_ids):
            raise ValueError("Navigation assistant merge changed original generated tokens")
        state.runtime_ids, state.response_mask, state.response_logprobs = merged.token_ids, mask, logprobs
        elapsed = time.monotonic() - started
        state.metrics["generate_sequences"] += elapsed
        for key, value in generated.extra_fields.items():
            if key == "min_global_steps" and key in state.extra_fields:
                value = min(value, state.extra_fields[key])
            elif key == "max_global_steps" and key in state.extra_fields:
                value = max(value, state.extra_fields[key])
            elif key.startswith("spec_num_") and key in state.extra_fields:
                value += state.extra_fields[key]
            state.extra_fields[key] = value
        state.turns.append(
            {
                "request_id": request_id,
                "prompt_tokens": len(actual_prompt),
                "prompt_sha256": _token_digest(actual_prompt),
                "response_start": len(actual_prompt) - len(state.initial_prompt_ids),
                "response_tokens": len(generated.token_ids),
                "images": len(state.multi_modal_data.get("images", [])),
                "message_count": len(messages),
                "min_global_steps": generated.extra_fields.get("min_global_steps"),
                "max_global_steps": generated.extra_fields.get("max_global_steps"),
                "generation_seconds": elapsed,
            }
        )
        return PolicyGeneration(
            prompt_ids=actual_prompt,
            token_ids=list(generated.token_ids),
            log_probs=list(generated.log_probs),
            limit=limit,
            tools=tools,
        )

    def _completion(self, generation: PolicyGeneration, body: dict, request_id: str):
        raw = self.tokenizer.decode(generation.token_ids, skip_special_tokens=False)
        prefix = self.tokenizer.decode(generation.prompt_ids[-32:], skip_special_tokens=False)
        reasoning, content = split_qwen_response(raw, thinking_prefix=prefix.rstrip().endswith("<think>"))
        content, calls = parse_qwen_tool_response(content, generation.tools, request_id)
        eos_ids = {self.tokenizer.eos_token_id}
        convert = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        if convert is not None:
            eos_ids.update(convert(token) for token in ("<|im_end|>", "<|endoftext|>"))
        truncated = len(generation.token_ids) >= generation.limit and generation.token_ids[-1] not in eos_ids
        if truncated:
            raise ModelLengthLimitError(f"Model turn exhausted its {generation.limit}-token output limit without EOS")
        finish_reason = "tool_calls" if calls else "stop"
        return openai_completion(
            request_id=request_id,
            model=body.get("model", self.model_id),
            content=content,
            reasoning=reasoning,
            tool_calls=calls,
            prompt_tokens=len(generation.prompt_ids),
            completion_tokens=len(generation.token_ids),
            finish_reason=finish_reason,
        )

    async def _episode(self, client, session_id, sampling_params, trajectory, episode, instruction, kwargs):
        created = await client.create(
            {
                "session_id": session_id,
                **({"archive_dir": str(self.receipt_dir)} if self.receipt_dir is not None else {}),
                "archive_contents": list(self.archive_contents),
                "episode": episode,
                "instruction": instruction,
                "controller_model_url": self.controller_model_url,
                "max_tool_calls": self.max_tool_calls,
                "model": {
                    "id": self.model_id,
                    "context_window": self.context_window,
                    "max_tokens": self.max_new_tokens,
                },
                "seed": int(kwargs.get("seed", int(session_id[:8], 16) % (2**31))),
            }
        )
        if self.receipt_dir is None:
            if created.get("artifact_dir") is not None or created.get("archive_contents") != ["native"]:
                raise ValueError("Navigation gateway did not accept native output mode; update the service")
        elif created.get("artifact_dir") != str(self.receipt_dir):
            raise ValueError("Navigation gateway did not accept the requested archive directory; update the service")
        completed_requests = {}
        while True:
            event = await client.next(session_id)
            kind = event.get("type")
            if kind == "pending":
                await asyncio.sleep(0.05)
                continue
            if kind == "terminal":
                return event["result"]
            if kind != "model_request":
                raise ValueError(f"Unexpected navigation gateway event: {kind!r}")
            request_id = event["request_id"]
            if request_id in completed_requests:
                await client.respond(session_id, request_id, completed_requests[request_id])
                continue
            stage = "policy_generation"
            try:
                generate = self._generate(event["body"], sampling_params, session_id, request_id, trajectory)
                trainer_mode = self.config.trainer.get("v1", {}).get("trainer_mode", "sync")
                if trainer_mode in ("colocate_async", "separate_async"):
                    generation = await client.generate_with_lease(session_id, request_id, generate)
                else:
                    generation = await generate
                stage = "model_completion"
                response = self._completion(generation, event["body"], request_id)
                trajectory.expected_assistant = normalize_openai_messages([response["choices"][0]["message"]])[0]
                payload = {"response": response}
                completed_requests[request_id] = payload
                stage = "gateway_response"
                await client.respond(session_id, request_id, payload)
            except Exception as exc:
                error_type = (
                    "context_limit"
                    if isinstance(exc, ContextLimitError)
                    else "model_length_limit"
                    if isinstance(exc, ModelLengthLimitError)
                    else "model_error"
                    if stage == "model_completion" and isinstance(exc, ValueError)
                    else "engineering_error"
                )
                logger.exception("Navigation policy request failed: session=%s request=%s", session_id, request_id)
                error = exception_record(exc, episode_id=episode.get("episode_id"), stage=stage, status=error_type)
                error.update(type=error_type, session_id=session_id, request_id=request_id)
                try:
                    await client.respond(session_id, request_id, {"error": error})
                except Exception:
                    logger.exception("Could not report failed navigation request %s", request_id)
                return {"status": error_type, "metrics": {}, "error": error}

    def _receipt(
        self,
        session_id: str,
        episode: dict,
        result: dict,
        scores: dict,
        output: AgentLoopOutput | None,
        trace_metadata: dict,
        environment_archive: dict | None,
    ) -> str:
        if self.receipt_dir is None:
            return ""
        self.receipt_dir.mkdir(parents=True, exist_ok=True)
        (self.receipt_dir / "archive-complete.json").unlink(missing_ok=True)
        path = self.receipt_dir / "episode.json"
        receipt = {
            "schema_version": 1,
            "session_id": session_id,
            "episode_id": episode.get("episode_id"),
            "episode_uid": episode.get("episode_uid"),
            "result": result,
            "scores": scores,
            "trajectory_format": "single_episode_continuous_tokens_v1",
            "turns": output.extra_fields.get("nav_trajectory_turns", []) if output is not None else [],
            "trainable_samples": int(output is not None),
            "context_window": self.context_window,
            "compaction": False,
            "trace_metadata": trace_metadata,
            "environment_archive": environment_archive,
            "archive_complete": environment_archive is not None,
            "archive_contents": list(self.archive_contents),
        }
        if output is not None and archive.keeps(self.archive_contents, "tokens"):
            token_path = self.receipt_dir / "tokens.json.gz"
            token_tmp = token_path.with_name(f".{token_path.name}.{uuid4().hex}.tmp")
            token_record = {
                "schema_version": 1,
                "session_id": session_id,
                "prompt_ids": output.prompt_ids,
                "response_ids": output.response_ids,
                "response_mask": output.response_mask,
                "response_logprobs": output.response_logprobs,
                "turns": receipt["turns"],
                "trace_metadata": trace_metadata,
            }
            try:
                with gzip.open(token_tmp, "wt", encoding="utf-8") as stream:
                    json.dump(token_record, stream, separators=(",", ":"), allow_nan=False)
                token_tmp.replace(token_path)
            finally:
                token_tmp.unlink(missing_ok=True)
            receipt["token_trace"] = {
                "path": str(token_path),
                "sha256": archive.sha256_file(token_path),
                "prompt_tokens": len(output.prompt_ids),
                "response_tokens": len(output.response_ids),
                "assistant_tokens": sum(output.response_mask),
            }
        archive.atomic_json(path, receipt)
        if environment_archive is not None:
            archive.atomic_json(
                self.receipt_dir / "archive-complete.json",
                {
                    "schema_version": 1,
                    "scope": "episode",
                    "complete": True,
                    "session_id": session_id,
                    "artifact_dir": str(self.receipt_dir),
                    "trace_metadata": trace_metadata,
                    "environment": environment_archive,
                    "episode": {"path": str(path), "sha256": archive.sha256_file(path)},
                    "tokens": receipt.get("token_trace"),
                    "status": scores["status"],
                    "reward": scores["reward"],
                },
            )
        return str(path)

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput | list[AgentLoopOutput]:
        session_id = uuid4().hex
        trace_metadata = self._archive_context(session_id, kwargs)
        trajectory = NavigationTrajectory()
        episode = (kwargs.get("extra_info") or {}).get("nav_episode") or {}
        result = {"status": "engineering_error", "metrics": {}}
        environment_archive = None
        try:
            await self._prepare()
            instruction = kwargs["raw_prompt"][-1]["content"]
            gateway_url = self.gateway_urls[int(session_id[:8], 16) % len(self.gateway_urls)]
            async with NavigationClient(gateway_url, request_timeout=self.request_timeout) as client:
                try:
                    episode_task = self._episode(
                        client, session_id, sampling_params, trajectory, episode, instruction, kwargs
                    )
                    result = (
                        await asyncio.wait_for(episode_task, timeout=self.episode_timeout)
                        if self.episode_timeout > 0
                        else await episode_task
                    )
                except Exception as exc:
                    logger.exception("Navigation episode failed: %s", session_id)
                    result = self._failure_result(result, exc, episode, session_id, "episode")
                finally:
                    try:
                        cleanup = await client.delete(session_id, timeout=30)
                        environment_archive = await self.loop.run_in_executor(
                            None, self._verify_environment_archive, session_id, cleanup
                        )
                    except Exception as exc:
                        logger.exception(
                            "Failed to release navigation session %s; gateway lease must expire", session_id
                        )
                        result = self._failure_result(result, exc, episode, session_id, "session_cleanup")
                    if getattr(client, "diagnostics", None):
                        result["gateway_diagnostics"] = copy.deepcopy(client.diagnostics)
        except Exception as exc:
            logger.exception("Navigation episode failed: %s", session_id)
            result = self._failure_result(result, exc, episode, session_id, "episode")
        output = trajectory.output(session_id) if trajectory.turns else None
        scores = score_result(result.get("metrics"), self.reward_type, status=result.get("status", "engineering_error"))
        try:
            receipt_path = await self.loop.run_in_executor(
                None, self._receipt, session_id, episode, result, scores, output, trace_metadata, environment_archive
            )
        except Exception as exc:
            logger.exception("Could not persist navigation receipt for %s", session_id)
            receipt_path = ""
            result = self._failure_result(result, exc, episode, session_id, "episode_archive")
            scores = score_result(None, self.reward_type, status="engineering_error")
            try:
                receipt_path = await self.loop.run_in_executor(
                    None, self._receipt, session_id, episode, result, scores, output, trace_metadata, None
                )
            except Exception:
                logger.exception("Could not persist incomplete navigation receipt for %s", session_id)
        if output is not None:
            output.reward_score = float(scores["reward"])
            output.extra_fields.update(
                {
                    "reward_extra_info": {
                        **scores,
                        "error": json.dumps(scores["error"], ensure_ascii=False) if scores["error"] else "",
                    },
                    "nav_receipt_path": receipt_path,
                    "nav_status": scores["status"],
                }
            )
        else:
            logger.error(
                "Navigation episode %s produced no trainable tokens; zero-score receipt=%s", session_id, receipt_path
            )
        return output if output is not None else []
