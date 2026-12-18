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

import copy
import json
import math
import time
from typing import Any


class ContextLimitError(ValueError):
    pass


class ModelLengthLimitError(ValueError):
    pass


def normalize_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = copy.deepcopy(messages)
    for message in normalized:
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if block.get("type") == "image_url":
                    reference = block.pop("image_url")
                    url = reference.get("url") if isinstance(reference, dict) else reference
                    if not isinstance(url, str) or not url:
                        raise ValueError("OpenAI image_url must contain a nonempty URL")
                    block.update(type="image", image=url)
        for call in message.get("tool_calls") or []:
            function = call.get("function")
            if function is None:
                continue
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("OpenAI tool arguments must decode to a JSON object")
            function["arguments"] = arguments
    return normalized


def normalize_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from sglang.srt.entrypoints.openai.protocol import Tool

    return [Tool.model_validate(tool).model_dump() for tool in tools]


def generation_budget(prompt_tokens: int, *, prompt_limit: int, context_window: int, max_new_tokens: int) -> int:
    if prompt_tokens > prompt_limit:
        raise ContextLimitError(f"Processed prompt has {prompt_tokens} tokens; prompt limit is {prompt_limit}")
    available = min(max_new_tokens, context_window - prompt_tokens - 1)
    if prompt_tokens < 0 or available <= 0:
        raise ContextLimitError(f"No generation space: prompt={prompt_tokens}, context={context_window}")
    return available


def episode_generation_budget(
    runtime_tokens: int,
    *,
    initial_prompt_tokens: int,
    response_limit: int,
    context_window: int,
    max_new_tokens: int,
) -> int:
    if initial_prompt_tokens < 0 or runtime_tokens < initial_prompt_tokens:
        raise ContextLimitError(
            f"Invalid episode token lengths: initial={initial_prompt_tokens}, runtime={runtime_tokens}"
        )
    response_tokens = runtime_tokens - initial_prompt_tokens
    available = min(max_new_tokens, context_window - runtime_tokens - 1, response_limit - response_tokens)
    if available <= 0:
        raise ContextLimitError(
            f"No episode generation space: runtime={runtime_tokens}, context={context_window}, "
            f"response={response_tokens}, response_limit={response_limit}, max_new_tokens={max_new_tokens}"
        )
    return available


def validate_token_output(token_ids: list[int], log_probs: list[float] | None, limit: int) -> None:
    if not token_ids:
        raise ValueError("Rollout backend returned no generated tokens")
    if len(token_ids) > limit:
        raise ValueError(f"Rollout returned {len(token_ids)} tokens for a limit of {limit}")
    if log_probs is None or len(log_probs) != len(token_ids):
        raise ValueError("Every generated token must have its original rollout log probability")
    if not all(math.isfinite(float(value)) for value in log_probs):
        raise ValueError("Rollout returned a non-finite log probability")


def split_qwen_response(text: str, *, thinking_prefix: bool) -> tuple[str | None, str]:
    for ending in ("<|im_end|>", "<|endoftext|>"):
        if ending in text:
            text = text.split(ending, 1)[0]
    if "</think>" in text:
        reasoning, content = text.split("</think>", 1)
        if "<think>" in reasoning:
            reasoning = reasoning.split("<think>", 1)[1]
        return reasoning.strip(), content.lstrip("\n")
    if thinking_prefix or text.startswith("<think>"):
        return text.removeprefix("<think>").strip(), ""
    return None, text


def parse_qwen_tool_response(content: str, tools: list[dict], request_id: str) -> tuple[str, list[dict]]:
    if not tools or ("<tool_call>" not in content and "<function=" not in content):
        return content, []
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    schemas = [Tool.model_validate(tool) for tool in tools]
    normal_text, deltas = FunctionCallParser(schemas, "qwen3_coder").parse_stream_chunk(content)
    by_index: dict[int, dict] = {}
    for delta in deltas:
        call = by_index.setdefault(
            delta.tool_index,
            {
                "id": f"call_{request_id}_{delta.tool_index}",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if delta.name:
            call["function"]["name"] += delta.name
        call["function"]["arguments"] += delta.parameters
    calls = list(by_index.values())
    if not calls:
        raise ValueError("Qwen response contains a tool call but no valid function could be parsed")
    if any(not call["function"]["name"] for call in calls):
        raise ValueError("Qwen response contains a tool call without a function name")
    return normal_text, calls


def openai_completion(
    *,
    request_id: str,
    model: str,
    content: str,
    reasoning: str | None,
    tool_calls: list[dict[str, Any]],
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content or None}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
