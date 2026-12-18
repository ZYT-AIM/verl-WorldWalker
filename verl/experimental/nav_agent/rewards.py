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


import logging
import math
import traceback
from collections.abc import Mapping
from datetime import datetime, timezone
from numbers import Real

LOGGER = logging.getLogger(__name__)
REWARD_TYPES = ("SR", "SPL", "SR_SPL")


def exception_record(exception: BaseException, *, episode_id=None, stage="unknown", status="engineering_error"):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "episode_id": None if episode_id is None else str(episode_id),
        "stage": str(stage),
        "status": str(status),
        "exception_type": type(exception).__name__,
        "message": str(exception),
        "traceback": "".join(traceback.format_exception(type(exception), exception, exception.__traceback__)),
    }
    LOGGER.error("navigation episode failure: %s", record)
    return record


def score_result(metrics: dict | None, reward_type="SR", status="completed") -> dict:
    if reward_type not in REWARD_TYPES:
        raise ValueError(f"reward_type must be one of {REWARD_TYPES}")
    result = {"SR": 0.0, "SPL": 0.0, "reward": 0.0, "status": status, "error": None}
    if status != "completed":
        result["error"] = {"type": "episode_failure", "message": f"episode terminated with status {status}"}
        LOGGER.warning("navigation zero reward: %s", result)
        return result
    error = None
    if not isinstance(metrics, Mapping):
        error = "completed episode has no official metrics"
    else:
        success, spl = metrics.get("success"), metrics.get("spl")
        if not isinstance(success, Real) or success not in (0, 1) or not math.isfinite(success):
            error = "official success must be a finite binary indicator"
        elif isinstance(spl, bool) or not isinstance(spl, Real) or not 0 <= spl <= 1 or not math.isfinite(spl):
            error = "official spl must be finite and within [0, 1]"
        elif not success and spl != 0:
            error = "official spl must be zero when success is zero"
    if error:
        result.update(status="invalid_metrics", error={"type": "invalid_metrics", "message": error})
        LOGGER.error("navigation zero reward: %s; official metrics=%r", result, metrics)
        return result
    if reward_type == "SR_SPL":
        reward = 0.5 * success + 0.5 * spl
    else:
        reward = success if reward_type == "SR" else spl
    result.update(SR=float(success), SPL=float(spl), reward=float(reward))
    return result
