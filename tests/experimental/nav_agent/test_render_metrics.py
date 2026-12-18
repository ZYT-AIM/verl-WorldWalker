# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0
"""Renderer cache accounting survives child resets and incomplete samples."""

import importlib.util
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[3] / "verl/experimental/nav_agent/render_metrics.py"
SPEC = importlib.util.spec_from_file_location("test_render_metrics_module", SOURCE)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def sample(pid=10, loads=5, evictions=2, requests=10, incarnation="one"):
    return dict(
        worker_id="a",
        incarnation=incarnation,
        renderer="mp3d",
        health=dict(
            requests=requests,
            failed=0,
            queue_seconds=2,
            render_seconds=10,
            active=1,
            queued=2,
            cache_capacity=4,
            cached_scenes=["scene1", "scene2"],
            workers=[dict(pid=pid, scene_loads=loads, evictions=evictions)],
        ),
    )


def test_counts_are_deltas_not_repeated_health_snapshots():
    counters = module.RenderCounters()
    first = counters.observe([sample()])
    assert counters.observe([sample()]) == first
    next_sample = counters.observe([sample(loads=7, evictions=3, requests=12)])
    assert next_sample["nav_render/mp3d/scene_loads_total"] == 7
    assert next_sample["nav_render/mp3d/evictions_total"] == 3
    assert next_sample["nav_render/mp3d/requests_total"] == 12
    assert next_sample["nav_render/mp3d/cached_scenes"] == 2


def test_child_restart_does_not_subtract_or_hide_preceding_churn():
    counters = module.RenderCounters()
    counters.observe([sample()])
    after = counters.observe([sample(pid=20, loads=1, evictions=0, requests=12)])
    assert after["nav_render/mp3d/scene_loads_total"] == 6
    assert after["nav_render/mp3d/evictions_total"] == 2
    assert after["nav_render/mp3d/worker_restarts_total"] == 1
    assert after["nav_render/mp3d/requests_total"] == 12


def test_query_failure_does_not_reset_counts_or_pretend_to_be_a_hit():
    counters = module.RenderCounters()
    counters.observe([sample()])
    failure = sample()
    del failure["health"]
    failure["error"] = "timeout"
    missing = counters.observe([failure])
    assert missing["nav_render/mp3d/query_errors"] == 1
    assert missing["nav_render/mp3d/scene_loads_total"] == 5
    assert counters.observe([sample()])["nav_render/mp3d/scene_loads_total"] == 5
    assert not any("hit" in key for key in missing)


def test_new_incarnation_and_counter_reset_accumulate_independently():
    counters = module.RenderCounters()
    counters.observe([sample()])
    after = counters.observe([sample(loads=1, evictions=0, requests=1, incarnation="two")])
    assert after["nav_render/mp3d/requests_total"] == 11
    assert after["nav_render/mp3d/scene_loads_total"] == 6
    after = counters.observe([sample(loads=0, evictions=0, requests=0, incarnation="two")])
    assert after["nav_render/mp3d/scene_loads_total"] == 6


def test_mp3d_worker_pid_is_accounted():
    counters = module.RenderCounters()
    record = sample()
    child = record["health"]["workers"][0]
    child["worker_pid"] = child.pop("pid")
    assert counters.observe([record])["nav_render/mp3d/scene_loads_total"] == 5
