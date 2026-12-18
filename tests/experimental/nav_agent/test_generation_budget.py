# Copyright 2026 The verl contributors.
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

import pytest

from verl.experimental.nav_agent.generation import ContextLimitError, episode_generation_budget


def budget(runtime, *, initial=4096, response=122880, context=131072, per_turn=16384):
    return episode_generation_budget(
        runtime,
        initial_prompt_tokens=initial,
        response_limit=response,
        context_window=context,
        max_new_tokens=per_turn,
    )


def test_later_turns_can_exceed_initial_prompt_budget():
    assert budget(65536) == 16384


def test_masked_tool_feedback_consumes_cumulative_response_budget():
    # The first turn used 300 generated tokens and 650 tool/image tokens.
    assert budget(1050, initial=100, response=1000, context=2000, per_turn=200) == 50


def test_sglang_reserved_slot_is_respected_at_full_context():
    assert budget(131070, initial=8192) == 1
    with pytest.raises(ContextLimitError, match="No episode generation space"):
        budget(131071, initial=8192)


def test_cumulative_budget_can_bind_before_context_limit():
    assert budget(126975) == 1
    with pytest.raises(ContextLimitError, match="response=122880"):
        budget(126976)


@pytest.mark.parametrize(
    "runtime, kwargs",
    [(4095, {}), (1, {"initial": -1}), (4096, {"per_turn": 0}), (4096, {"response": 0})],
)
def test_invalid_or_exhausted_budget_fails_without_truncation(runtime, kwargs):
    with pytest.raises(ContextLimitError):
        budget(runtime, **kwargs)
