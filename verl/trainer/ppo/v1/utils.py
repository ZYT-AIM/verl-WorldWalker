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
from collections import Counter, defaultdict
from numbers import Integral, Real
from typing import Any

import numpy as np
import torch

from verl.protocol import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.trainer.ppo.v1.replay_buffer import DAPO_FILTERED_REWARD_COUNTS_KEY


class MetricsAggregator:
    """
    Combine per-iteration training metrics collected within a single ``parameter_sync_step`` cycle.
    Adapted from ``verl.experimental.fully_async_policy.detach_utils.MetricsAggregator`.
    """

    def __init__(self):
        self.metric_values: dict[str, list[float]] = defaultdict(list)
        self.metric_weights: dict[str, list[int]] = defaultdict(list)
        self.dict_metrics: dict[str, Counter] = defaultdict(Counter)
        self.step_count = 0
        self.aggregation_rules = self._init_aggregation_rules()

    def _init_aggregation_rules(self) -> dict[str, list[str]]:
        return {
            "sum": [
                "training/off_policy/evicted_samples",
                "validation/off_policy/evicted_samples",
                "training/filter_groups/evicted_samples",
                "validation/filter_groups/evicted_samples",
                "training/filter_groups/discarded_surplus_samples",
                "validation/filter_groups/discarded_surplus_samples",
                "training/rollout_failure/evicted_samples",
                "validation/rollout_failure/evicted_samples",
            ],
            "last": [
                "training/global_step",
                "training/rollout_probs_diff_valid",
            ],
        }

    def add_step_metrics(self, metrics: dict[str, Any], sample_count: int = 0):
        """Record one iteration's metrics."""
        self.step_count += 1
        for key, value in metrics.items():
            if isinstance(value, bool):
                continue
            if key == DAPO_FILTERED_REWARD_COUNTS_KEY and isinstance(value, dict):
                self.dict_metrics[key].update(value)
                continue
            if isinstance(value, int | float | np.number):
                self.metric_values[key].append(float(value))
                self.metric_weights[key].append(self._get_metric_weight(key, metrics, sample_count))
            elif isinstance(value, torch.Tensor) and value.numel() == 1:
                self.metric_values[key].append(float(value.item()))
                self.metric_weights[key].append(self._get_metric_weight(key, metrics, sample_count))

    def _get_metric_weight(self, metric_name: str, metrics: dict[str, Any], sample_count: int) -> int:
        """Return the sample weight used when reducing per-iteration average metrics."""
        if metric_name.endswith("/off_policy/evicted_samples_staleness/mean"):
            prefix = metric_name.rsplit("_staleness/mean", 1)[0]
            evicted_samples = metrics.get(prefix, sample_count)
            if isinstance(evicted_samples, torch.Tensor):
                return int(evicted_samples.item()) if evicted_samples.numel() == 1 else sample_count
            if isinstance(evicted_samples, int | float | np.number):
                return int(evicted_samples)
        return sample_count

    def _get_aggregation_type(self, metric_name: str) -> str:
        for agg_type, metric_list in self.aggregation_rules.items():
            if metric_name in metric_list:
                return agg_type

        metric_lower = metric_name.lower()
        if metric_lower.endswith("/lr") or metric_lower.endswith("_lr") or metric_lower == "lr":
            return "last"
        if "timing_s/" in metric_lower or "timing_per_token_ms/" in metric_lower:
            return "time_sum"
        if any(keyword in metric_lower for keyword in ["max", "maximum"]):
            return "max"
        if any(keyword in metric_lower for keyword in ["min", "minimum"]):
            return "min"
        if any(keyword in metric_lower for keyword in ["sum", "total"]):
            return "sum"
        if any(keyword in metric_lower for keyword in ["weighted_avg", "mean", "avg", "average"]):
            return "weighted_avg"
        return "weighted_avg"

    def _aggregate_single_metric(self, metric_name: str, values: list[float]) -> float:
        if not values:
            return 0.0

        agg_type = self._get_aggregation_type(metric_name)
        if agg_type == "last":
            return values[-1]
        if agg_type == "weighted_avg":
            weights = self.metric_weights[metric_name]
            if len(values) != len(weights) or sum(weights) == 0:
                return sum(values) / len(values)
            weighted_sum = sum(v * c for v, c in zip(values, weights, strict=False))
            return weighted_sum / sum(weights)
        if agg_type in ("sum", "time_sum"):
            return sum(values)
        if agg_type == "max":
            return max(values)
        if agg_type == "min":
            return min(values)
        return sum(values) / len(values)

    def get_aggregated_metrics(self) -> dict[str, Any]:
        if self.step_count == 0:
            return {}
        aggregated = {name: self._aggregate_single_metric(name, values) for name, values in self.metric_values.items()}
        for name, counter in self.dict_metrics.items():
            if counter:
                aggregated[name] = dict(counter)
        return self._special_metrics_aggregate(aggregated)

    def _special_metrics_aggregate(self, aggregated: dict[str, Any]) -> dict[str, Any]:
        """Recompute derived metrics that cannot be reduced from their per-iteration values."""
        if {"global_seqlen/minmax_diff", "global_seqlen/max", "global_seqlen/min"}.issubset(aggregated):
            aggregated["global_seqlen/minmax_diff"] = aggregated["global_seqlen/max"] - aggregated["global_seqlen/min"]

        return aggregated

    def reset(self):
        self.metric_values.clear()
        self.metric_weights.clear()
        self.dict_metrics.clear()
        self.step_count = 0


def compute_advantage_for_multi_trajectories(
    data: DataProto,
    batch_keys: list[str],
    adv_estimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Any = None,
    expected_num_sessions: list[int | None] | None = None,
    is_padding: list[bool] | None = None,
) -> DataProto:
    """Compute GRPO advantages from each session's final output. For non-GRPO
    estimators, such as GAE, are delegated to the original compute_advantage() unchanged.

    For GRPO, only the final output in each ``{uid}_{session_id}`` group participates
    in advantage computation, and the result is broadcast to the other outputs in
    the same session. Sessions whose AgentLoop returns ``None`` simply do not appear
    in ``batch_keys``. With ``config.grpo_missing_session_reward`` set, their
    score participates in group statistics without adding trainable rows. The
    per-row ``expected_num_sessions`` preserves dynamic ``__rollout_n__``; absent
    values fall back to ``num_repeat``. Explicit ``is_padding`` rows never count
    as sessions under this policy. Non-GRPO estimators, such as GAE, are delegated
    to the original ``compute_advantage()`` unchanged.
    """
    if adv_estimator != core_algos.AdvantageEstimator.GRPO:
        return compute_advantage(
            data,
            adv_estimator=adv_estimator,
            gamma=gamma,
            lam=lam,
            num_repeat=num_repeat,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )

    missing_reward = config.get("grpo_missing_session_reward") if config is not None else None
    include_missing = missing_reward is not None
    expected_by_uid = {}
    if include_missing:
        if isinstance(missing_reward, bool) or not isinstance(missing_reward, Real) or not np.isfinite(missing_reward):
            raise ValueError("grpo_missing_session_reward must be a finite number or null")
        if len(batch_keys) != len(data):
            raise ValueError("batch_keys must match the number of rows")
        expected_num_sessions = expected_num_sessions if expected_num_sessions is not None else [None] * len(data)
        is_padding = is_padding if is_padding is not None else [False] * len(data)
        if len(expected_num_sessions) != len(data) or len(is_padding) != len(data):
            raise ValueError("Session counts and padding flags must match the number of rows")

    # final session of each agent loop: {uid}_{session_id} => (index, row_index)
    final_sessions: dict[str, tuple[int, int]] = {}
    row_session_keys = []
    for i, key in enumerate(batch_keys):
        if include_missing and is_padding[i]:
            row_session_keys.append(None)
            continue
        fields = key.rsplit("_", 2)
        assert len(fields) == 3, f"Unexpected key format: {key}"
        uid, session_id, index = fields[0], fields[1], int(fields[2])
        if include_missing:
            expected = expected_num_sessions[i] if expected_num_sessions[i] is not None else num_repeat
            if isinstance(expected, bool) or not isinstance(expected, Integral) or expected < 1:
                raise ValueError(f"Expected session count must be a positive integer for {uid}: {expected!r}")
            if uid in expected_by_uid and expected_by_uid[uid] != expected:
                raise ValueError(f"Conflicting expected session counts for {uid}")
            if not session_id.isdecimal() or not 0 <= int(session_id) < expected:
                raise ValueError(f"Session {session_id} is outside expected range [0, {expected}) for {uid}")
            if str(data.non_tensor_batch["uid"][i]) != uid:
                raise ValueError(f"Batch key and reward group uid disagree for {key}")
            expected_by_uid[uid] = expected
        session_key = f"{uid}_{session_id}"
        row_session_keys.append(session_key)
        if session_key not in final_sessions or final_sessions[session_key][0] < index:
            final_sessions[session_key] = (index, i)

    # final session indices in batch data
    final_indices = []
    session_key_to_local_index = {}
    for session_key, (_, row_index) in final_sessions.items():
        final_indices.append(row_index)
        session_key_to_local_index[session_key] = len(final_indices) - 1
    real_row_indices = [i for i, session_key in enumerate(row_session_keys) if session_key is not None]
    row_to_local_index = [session_key_to_local_index[row_session_keys[i]] for i in real_row_indices]

    # select final sessions from batch data for group relative advantage computation
    if include_missing:
        final_scores = _grpo_scores_with_missing_sessions(
            data, final_indices, expected_by_uid, float(missing_reward), norm_adv_by_std_in_grpo
        )
    else:
        final_data = compute_advantage(
            data.select_idxs(final_indices),
            adv_estimator=adv_estimator,
            gamma=gamma,
            lam=lam,
            num_repeat=num_repeat,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        first_nnz_indices = final_data.batch["response_mask"].argmax(dim=1)
        final_scores = final_data.batch["advantages"][torch.arange(len(final_data)), first_nnz_indices]

    # scatter final scores to all rows in batch data
    scores = torch.zeros_like(data.batch["response_mask"], dtype=final_scores.dtype)
    scores[real_row_indices] = (
        final_scores[row_to_local_index].unsqueeze(-1) * data.batch["response_mask"][real_row_indices]
    )

    data.batch["advantages"] = scores
    data.batch["returns"] = scores
    return data


def _grpo_scores_with_missing_sessions(data, final_indices, expected_by_uid, missing_reward, normalize):
    """Use a scalar score table for statistics; never create a trajectory/token row."""
    rewards = data.batch["token_level_rewards"][final_indices].sum(dim=-1)
    if not final_indices:
        return rewards
    uids = data.non_tensor_batch["uid"][final_indices]
    observed_counts = Counter(uids)
    missing_uids = [uid for uid, expected in expected_by_uid.items() for _ in range(expected - observed_counts[uid])]
    score_table = torch.cat((rewards, rewards.new_full((len(missing_uids),), missing_reward))).unsqueeze(-1)
    advantages, _ = core_algos.compute_grpo_outcome_advantage(
        token_level_rewards=score_table,
        response_mask=torch.ones_like(score_table),
        index=np.concatenate((uids, np.asarray(missing_uids, dtype=object))),
        norm_adv_by_std_in_grpo=normalize,
    )
    # Preserve existing semantics if rollout correction masks a final response.
    final_has_tokens = data.batch["response_mask"][final_indices].any(dim=-1)
    return advantages[: len(final_indices), 0] * final_has_tokens
