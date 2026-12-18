# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0
"""Reject disconnected episodes before rollout without changing sampling strata."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from verl.experimental.nav_agent import reachability
from verl.experimental.nav_agent.data import _episode_row, file_sha256


def test_unreachable_training_is_replaced_without_reusing_selected_or_non_english(tmp_path, monkeypatch):
    episodes = [
        dict(
            episode_id=i,
            trajectory_id=i,
            scene_id="mp3d/a/a.glb",
            start_position=[-1 if i == 0 else i, 0, 0],
            start_rotation=[0, 0, 0, 1],
            instruction=dict(instruction_text=f"Walk {i}", language="hi-IN" if i == 3 else "en-US"),
            goals=[dict(position=[999, 0, 0])],
        )
        for i in range(4)
    ]
    source = tmp_path / "source.json.gz"
    with gzip.open(source, "wt") as stream:
        json.dump(dict(episodes=episodes), stream)
    digest = file_sha256(source)
    rows = [_episode_row(ep, source, digest, "train", i, "rxr") for i, ep in enumerate(episodes[:2])]

    class Checker:
        navmeshes = {}

        def check(self, navmesh, start, goals):
            return (start[0] >= 0, None if start[0] >= 0 else "source_start_goal_disconnected")

    monkeypatch.setattr(reachability, "ReachabilityChecker", Checker)
    task = ("rxr", True, rows, str(source), digest, "mp3d/a/a.glb", str(tmp_path), 4)
    result = reachability._check_group(task)
    assert [r["extra_info"]["nav_episode"]["episode_id"] for r in result["rows"]] == ["2", "1"]
    assert result["rows"][1] == rows[1]
    assert result["rows"][0]["extra_info"]["index"] == 0
    assert "999" not in json.dumps(result["rows"])
    assert result == reachability._check_group(task)
    validation = reachability._check_group(("rxr", False, *task[2:]))
    assert validation["rows"] == rows
    assert validation["replacements"] == []
    assert validation["rejected"][0]["reason"] == "source_start_goal_disconnected"
    episodes[2]["start_position"][0] = -1
    with gzip.open(source, "wt") as stream:
        json.dump(dict(episodes=episodes), stream)
    with pytest.raises(ValueError, match="Source hash"):
        reachability._check_group(task)


def test_checker_rejects_infinite_distance_and_missing_mesh(tmp_path, monkeypatch):
    import sys

    mesh = tmp_path / "scene.navmesh"
    mesh.write_bytes(b"navmesh")

    class Pathfinder:
        def load_nav_mesh(self, path):
            return True

        def find_path(self, query):
            query.geodesic_distance = float("inf")
            return True

    monkeypatch.setitem(
        sys.modules, "habitat_sim", SimpleNamespace(PathFinder=Pathfinder, MultiGoalShortestPath=SimpleNamespace)
    )
    checker = reachability.ReachabilityChecker()
    assert checker.check(mesh, [0, 0, 0], [[1, 0, 0]]) == (False, "source_start_goal_disconnected")
    assert checker.check(mesh, [0, 0, 0], []) == (False, "invalid_goals")
    assert checker.navmeshes[str(mesh)] == file_sha256(mesh)
    with pytest.raises(FileNotFoundError):
        checker.check(tmp_path / "missing.navmesh", [0, 0, 0], [[1, 0, 0]])


def test_objectnav_uses_official_child_category_viewpoints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "WorldWalker-Harness/src"))
    from worldwalker_harness.simulators.objectnav.official import read_shard

    read_shard.cache_clear()
    source = tmp_path / "objectnav.json.gz"
    with gzip.open(source, "wt") as stream:
        json.dump(
            dict(
                episodes=[
                    dict(
                        episode_id="5",
                        scene_id="room.glb",
                        object_category="chair",
                        children_object_categories=["stool"],
                    )
                ],
                goals_by_category={
                    "room.glb_chair": [dict(view_points=[dict(agent_state=dict(position=[1, 0, 0]))])],
                    "room.glb_stool": [dict(view_points=[dict(agent_state=dict(position=[2, 0, 0]))])],
                },
            ),
            stream,
        )
    row = dict(
        navmesh="scene.navmesh",
        start_position=[0, 0, 0],
        target_label="chair",
        official_episode=dict(path=str(source), sha256=file_sha256(source), index=0, episode_id="5"),
    )
    checker = object.__new__(reachability.ReachabilityChecker)
    captured = []
    checker.check = lambda mesh, start, goals: captured.extend(goals.tolist()) or (True, None)
    assert checker.objectnav(row) == (True, None)
    assert captured == [[1, 0, 0], [2, 0, 0]]
    read_shard.cache_clear()


def test_exhausted_scene_redistributes_to_other_scenes_without_changing_category(monkeypatch):
    from verl.experimental.nav_agent import objectnav_data

    shards = [dict(path=name, categories={"chair": 20}) for name in ("bad", "a", "b")]
    monkeypatch.setattr(
        objectnav_data,
        "load_catalog",
        lambda: ({"datasets": {"hm3d_ovon": {"splits": {"train": {"shards": shards}}}}}, "hash"),
    )
    missing = [dict(category="chair", row={"id": i}) for i in range(4)]
    received = []

    class Pool:
        def map(self, fn, tasks):
            for dataset, shard, requests, occupied, seed in tasks:
                received.append((shard["path"], len(requests)))
                assert all(r["category"] == "chair" for r in requests)
                yield dict(rows=[], missing=[], source=shard["path"])

    reachability._redistribute_missing(Pool(), "hm3d_ovon", [dict(rows=[], source="bad", missing=missing)], 4)
    assert sorted(received) == [("a", 2), ("b", 2)]
