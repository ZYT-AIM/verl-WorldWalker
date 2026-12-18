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

"""Episode provenance, hidden goals, and evaluator reward semantics."""

import gzip
import json
import math
from copy import deepcopy

import pyarrow.parquet as pq
import pytest

from verl.experimental.nav_agent.data import (
    VALIDATION_SPLITS,
    convert_r2r,
    file_sha256,
    validate_nav_episode,
    verify_validation,
)
from verl.experimental.nav_agent.rewards import exception_record, score_result


def source_episode(episode_id=1):
    return {
        "episode_id": episode_id,
        "trajectory_id": 4,
        "scene_id": "mp3d/scene-a/scene-a.glb",
        "start_position": [-16.2672, 0.15184, 0.72077],
        "start_rotation": [0, math.sin(0.3), 0, math.cos(0.3)],
        "instruction": {"instruction_text": "Go through the doorway and stop. ", "instruction_tokens": [123, 456]},
        "goals": [{"position": [12345.12345, 98765.98765, 13579.13579], "radius": 3}],
        "reference_path": [[98765.98765, 13579.13579, 12345.12345]],
        "info": {"geodesic_distance": 31415.92653},
    }


def write_source(path, episodes):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"episodes": episodes, "instruction_vocab": {"word_list": []}}, stream)
    return path


def test_conversion_keeps_original_pose_and_instruction_without_goal_truth(tmp_path):
    original = source_episode()
    source = write_source(tmp_path / "train.json.gz", [original])
    output = tmp_path / "train.parquet"
    receipt = convert_r2r(source, output)
    row = pq.read_table(output).to_pylist()[0]
    assert row["agent_name"] == "nav_pi_agent"
    assert row["data_source"] == "worldwalker_harness/r2r"
    assert row["prompt"] == [{"role": "user", "content": original["instruction"]["instruction_text"]}]
    assert row["reward_model"] == {"style": "rule", "ground_truth": ""}
    episode = row["extra_info"]["nav_episode"]
    assert episode["start_position"] == original["start_position"]
    assert episode["start_rotation"] == original["start_rotation"]
    assert episode["rotation_format"] == "xyzw"
    assert episode["episode_id"] == "1"
    assert episode["split"] == "train"
    validate_nav_episode(episode, verify_source=True)
    serialized = json.dumps(row)
    for hidden in ("goals", "reference_path", "geodesic_distance", "instruction_tokens", "12345.12345", "31415.92653"):
        assert hidden not in serialized
    assert receipt["source"]["sha256"] == file_sha256(source)
    assert receipt["output"]["sha256"] == file_sha256(output)
    assert receipt["source"]["episodes"] == receipt["output"]["rows"] == 1
    assert json.loads(output.with_suffix(".parquet.receipt.json").read_text()) == receipt


def test_rxr_validation_keeps_every_english_guide(tmp_path, monkeypatch):
    episodes = [source_episode(i) for i in range(4)]
    for episode, language in zip(episodes, ("en-US", "hi-IN", "en-IN", "en"), strict=True):
        episode["instruction"]["language"] = language
    source = write_source(tmp_path / "val_unseen_guide.json.gz", episodes)
    output = tmp_path / "val_unseen.parquet"
    convert_r2r(source, output, dataset="rxr", split="val_unseen")
    rows = pq.read_table(output).to_pylist()
    assert [row["extra_info"]["nav_episode"]["episode_id"] for row in rows] == ["0", "2", "3"]
    with pytest.raises(ValueError, match="expected 3669"):
        verify_validation("rxr", output)
    monkeypatch.setitem(VALIDATION_SPLITS, "rxr", ("val_unseen", 3))
    verify_validation("rxr", output)
    pq.write_table(pq.read_table(output).take([0, 1, 0]), output)
    with pytest.raises(ValueError, match="Duplicate"):
        verify_validation("rxr", output)
    with pytest.raises(ValueError, match="only available for training"):
        convert_r2r(source, output, dataset="rxr", split="val_unseen", training_ids=[0])


def test_hash_identity_detects_changed_pose_or_source_and_is_location_independent(tmp_path):
    source = write_source(tmp_path / "train.json.gz", [source_episode()])
    convert_r2r(source, tmp_path / "one.parquet")
    episode = pq.read_table(tmp_path / "one.parquet").to_pylist()[0]["extra_info"]["nav_episode"]
    modified = deepcopy(episode)
    modified["start_position"][0] += 1
    with pytest.raises(ValueError, match="episode_uid"):
        validate_nav_episode(modified)
    relocated = tmp_path / "copy.json.gz"
    relocated.write_bytes(source.read_bytes())
    convert_r2r(relocated, tmp_path / "two.parquet")
    copy_episode = pq.read_table(tmp_path / "two.parquet").to_pylist()[0]["extra_info"]["nav_episode"]
    assert copy_episode["episode_uid"] == episode["episode_uid"]
    original = source_episode()
    original["instruction"]["instruction_text"] = "Changed route."
    write_source(source, [original])
    with pytest.raises(ValueError, match="source contents"):
        validate_nav_episode(episode, verify_source=True)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("start_position", [0, float("nan"), 0], "finite"),
        ("start_position", [0, 0], "3 numbers"),
        ("start_rotation", [0, 0, 0, 0], "unit quaternion"),
        ("start_rotation", [0, 0, float("inf"), 1], "finite"),
        ("scene_id", "../outside.glb", "scene_id"),
    ],
)
def test_all_source_episodes_are_validated(tmp_path, field, value, message):
    bad = source_episode(2)
    bad[field] = value
    source = write_source(tmp_path / "train.json.gz", [source_episode(), bad])
    with pytest.raises(ValueError, match=message):
        convert_r2r(source, tmp_path / "train.parquet")
    assert not (tmp_path / "train.parquet").exists()


def test_duplicate_ids_and_missing_meshes_fail_before_publishing(tmp_path):
    source = write_source(tmp_path / "train.json.gz", [source_episode(), source_episode()])
    with pytest.raises(ValueError, match="duplicate"):
        convert_r2r(source, tmp_path / "train.parquet")
    write_source(source, [source_episode()])
    with pytest.raises(ValueError, match="missing 1 scene"):
        convert_r2r(source, tmp_path / "train.parquet", scene_root=tmp_path)
    assert not (tmp_path / "train.parquet").exists()


def test_sr_and_spl_use_official_metrics_not_oracle_or_recomputed_distance():
    metrics = {"success": 1.0, "spl": 0.37, "oracle_success": 1.0, "distance_to_goal": 0.1}
    sr = score_result(metrics, "SR")
    spl = score_result(metrics, "SPL")
    assert sr == {"SR": 1.0, "SPL": 0.37, "reward": 1.0, "status": "completed", "error": None}
    assert spl["reward"] == 0.37
    stopped_far_away = score_result({"success": 0, "spl": 0, "oracle_success": 1, "distance_to_goal": 0.1})
    assert stopped_far_away["reward"] == 0
    assert stopped_far_away["status"] == "completed"
    assert stopped_far_away["error"] is None


@pytest.mark.parametrize(
    ("success", "spl", "expected"),
    [(0, 0, 0), (1, 0, 0.5), (1, 1 / 3, 2 / 3), (1, 0.5, 0.75), (1, 1, 1)],
)
def test_mixed_reward_preserves_official_metrics_and_success_floor(success, spl, expected):
    result = score_result({"success": success, "spl": spl}, reward_type="SR_SPL")
    assert result["reward"] == pytest.approx(expected)
    assert result["SR"] == success
    assert result["SPL"] == spl
    assert result["status"] == "completed"
    assert result["error"] is None


@pytest.mark.parametrize("reward_type", ["SR", "SPL", "SR_SPL"])
@pytest.mark.parametrize("status", ["engineering_error", "context_limit", "model_error", "cancelled"])
def test_failures_are_zero_even_with_stale_success_metrics(reward_type, status, caplog):
    result = score_result({"success": 1, "spl": 1}, reward_type=reward_type, status=status)
    assert result["reward"] == result["SR"] == result["SPL"] == 0
    assert result["status"] == status
    assert result["error"]["type"] == "episode_failure"
    assert status in caplog.text


@pytest.mark.parametrize("reward_type", ["SR", "SPL", "SR_SPL"])
@pytest.mark.parametrize(
    "metrics",
    [
        None,
        {},
        {"success": float("nan"), "spl": 0},
        {"success": 0.5, "spl": 0.2},
        {"success": 1, "spl": float("inf")},
        {"success": 1, "spl": 1.1},
        {"success": 1, "spl": -0.1},
        {"success": 0, "spl": 0.2},
        {"success": "1", "spl": 1},
        {"success": 10**1000, "spl": 0},
        {"success": 1, "spl": 10**1000},
    ],
)
def test_invalid_metrics_do_not_abort_other_episodes(reward_type, metrics, caplog):
    invalid = score_result(metrics, reward_type=reward_type)
    assert invalid["status"] == "invalid_metrics"
    assert invalid["reward"] == invalid["SR"] == invalid["SPL"] == 0
    assert invalid["error"]["message"]
    assert "navigation zero reward" in caplog.text
    assert score_result({"success": 1, "spl": 0.8})["reward"] == 1


def test_structured_exception_retains_episode_stage_and_traceback(caplog):
    try:
        raise TimeoutError("renderer request expired")
    except TimeoutError as exc:
        record = exception_record(exc, episode_id="r2r-1", stage="render")
    assert record["episode_id"] == "r2r-1"
    assert record["stage"] == "render"
    assert record["exception_type"] == "TimeoutError"
    assert "renderer request expired" in record["traceback"]
    assert "r2r-1" in caplog.text
    json.dumps(record, allow_nan=False)


def test_invalid_reward_selection_is_a_configuration_error():
    with pytest.raises(ValueError, match="reward_type"):
        score_result({"success": 1, "spl": 1}, reward_type="distance")
