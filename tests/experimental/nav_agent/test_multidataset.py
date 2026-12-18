# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0
"""Mixed dataset schema, official source identity, and full-shard conversion."""

import gzip
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from verl.experimental.nav_agent.data import convert_r2r, file_sha256
from verl.experimental.nav_agent.objectnav_data import convert_objectnav, load_catalog, resolve_episode


@pytest.fixture
def official(tmp_path, monkeypatch):
    nav = Path(__file__).resolve().parents[3] / "WorldWalker-Harness"
    monkeypatch.syspath_prepend(str(nav / "src"))
    from worldwalker_harness.simulators.objectnav.official import read_shard

    read_shard.cache_clear()
    scene = "hm3d_v0.2/train/00001-scene/scene.basis.glb"
    mesh = tmp_path / scene
    mesh.parent.mkdir(parents=True)
    mesh.touch()
    mesh.with_suffix(".stretch2023.navmesh").touch()
    shards = []
    for number in range(2):
        path = tmp_path / f"shard-{number}.json.gz"
        with gzip.open(path, "wt") as stream:
            json.dump(
                {
                    "episodes": [
                        dict(
                            episode_id="0",
                            scene_id=scene,
                            object_category="chair",
                            start_position=[number, 0, 0],
                            start_rotation=[0, 0, 0, 1],
                            children_object_categories=["stool"],
                            goals=[{"position": [999, 999, 999]}],
                        )
                    ],
                    "goals_by_category": {"secret": ["hidden"]},
                },
                stream,
            )
        shards.append(dict(path=str(path), sha256=file_sha256(path), episodes=1))
    catalog = dict(
        format="habitat-objectnav-official-v1",
        scene_root=str(tmp_path),
        datasets={
            "hm3d_v2": dict(
                profile=dict(
                    body="stretch2023",
                    camera={},
                    agent={},
                    forward_step_m=0.25,
                    turn_angle_deg=30,
                    success_distance_m=0.1,
                ),
                splits={"train": dict(episodes=2, shards=shards)},
            )
        },
    )
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    path.with_name("catalog.lock.json").write_text(json.dumps({"catalog_sha256": file_sha256(path)}))
    yield path, catalog
    read_shard.cache_clear()


def test_full_shards_keep_duplicate_source_ids_distinct_and_hide_goals(official, tmp_path):
    path, catalog = official
    output = tmp_path / "train.parquet"
    receipt = convert_objectnav(path, "hm3d_v2", output, batch_size=1)
    rows = pq.read_table(output).to_pylist()
    assert receipt["output"]["rows"] == len(rows) == 2
    assert len({row["extra_info"]["nav_episode"]["episode_uid"] for row in rows}) == 2
    assert pq.read_metadata(output).num_row_groups == 2
    for row in rows:
        for hidden in ("goals", "children_object_categories", "999", "secret"):
            assert hidden not in json.dumps(row)
        meta = row["extra_info"]["nav_episode"]
        authoritative = resolve_episode(meta, row["prompt"][0]["content"], catalog)
        assert authoritative["official_episode"]["episode_id"] == "0"
        with pytest.raises(ValueError, match="authoritative"):
            resolve_episode(meta, "Go to the bed.", catalog)
    with pytest.raises(ValueError, match="new .parquet"):
        convert_objectnav(path, "hm3d_v2", output)


def test_corrupt_shard_never_publishes_partial_parquet(official, tmp_path):
    path, catalog = official
    Path(catalog["datasets"]["hm3d_v2"]["splits"]["train"]["shards"][1]["path"]).write_bytes(b"corrupt")
    output = tmp_path / "bad.parquet"
    with pytest.raises(ValueError, match="hash mismatch"):
        convert_objectnav(path, "hm3d_v2", output, batch_size=1)
    assert not output.exists()
    assert not output.with_suffix(".parquet.receipt.json").exists()


def test_versioned_catalog_follows_render_manifest_without_changing_default(official, tmp_path, monkeypatch):
    old_path, catalog = official
    new_path = tmp_path / "catalog-ovon-geometry-v2.json"
    new_path.write_text(json.dumps(catalog))
    new_path.with_suffix(".lock.json").write_text(json.dumps({"catalog_sha256": file_sha256(new_path)}))
    manifest_dir = tmp_path / "new-render-assets"
    manifest_dir.mkdir()
    manifest = manifest_dir / "render_assets.jsonl"
    manifest.touch()
    (manifest_dir / "lock.json").write_text(
        json.dumps(
            {
                "manifest_sha256": file_sha256(manifest),
                "official_catalog": str(new_path),
                "official_catalog_sha256": file_sha256(new_path),
            }
        )
    )
    monkeypatch.setenv("NAV_OBJECTNAV_RENDER_MANIFEST", str(manifest))
    assert load_catalog()[1] == file_sha256(new_path)
    monkeypatch.delenv("NAV_OBJECTNAV_RENDER_MANIFEST")
    assert load_catalog(old_path)[1] == file_sha256(old_path)


def test_r2r_rxr_and_objectnav_have_identical_arrow_schema(official, tmp_path):
    path, _ = official
    source = tmp_path / "guide.json.gz"
    with gzip.open(source, "wt") as stream:
        json.dump(
            {
                "episodes": [
                    dict(
                        episode_id=1,
                        trajectory_id=2,
                        scene_id="mp3d/scene/scene.glb",
                        start_position=[0, 0, 0],
                        start_rotation=[0, 0, 0, 1],
                        instruction={"instruction_text": "आगे जाओ", "language": "hi-IN"},
                    )
                ]
            },
            stream,
        )
    tables = []
    for dataset in ("r2r", "rxr"):
        output = tmp_path / f"{dataset}.parquet"
        convert_r2r(source, output, dataset=dataset)
        tables.append(pq.read_table(output))
    output = tmp_path / "hm3d.parquet"
    convert_objectnav(path, "hm3d_v2", output)
    tables.append(pq.read_table(output))
    assert all(table.schema == tables[0].schema for table in tables)
    assert pa.concat_tables(tables).num_rows == 4
    assert tables[1].to_pylist()[0]["prompt"][0]["content"] == "आगे जाओ"
    path.write_text("{}")
    with pytest.raises(ValueError, match="catalog hash"):
        load_catalog(path)


def test_balanced_sampling_redistributes_exhausted_groups_and_is_seeded():
    import random

    from verl.experimental.nav_agent.sampling import balanced_quotas, objectnav_quotas, sample_shard_indices

    counts = {"small": 1, "large": 100, "medium": 20}
    assert balanced_quotas(counts, 11, random.Random(1)) == {"small": 1, "large": 5, "medium": 5}
    with pytest.raises(ValueError, match="capacity"):
        balanced_quotas(counts, 122, random.Random(1))
    spec = dict(
        episodes=40,
        categories={"chair": 20, "bed": 20},
        shards=[dict(categories={"chair": 10, "bed": 10}), dict(categories={"chair": 10, "bed": 10})],
    )
    allocations, receipt = objectnav_quotas(spec, 12, 5)
    assert allocations == [{"bed": 3, "chair": 3}] * 2
    assert receipt["categories"] == {"chair": 6, "bed": 6}
    shard = dict(sha256="a" * 64, categories={"chair": 10, "bed": 10})
    document = {"episodes": [{"object_category": label} for label in (["chair"] * 10 + ["bed"] * 10)]}
    first = sample_shard_indices(document, shard, allocations[0], 5)
    assert first == sample_shard_indices(document, shard, allocations[0], 5)
    assert first != sample_shard_indices(document, shard, allocations[0], 6)
    assert len(set(first)) == 6
    document["episodes"].pop()
    with pytest.raises(ValueError, match="histogram"):
        sample_shard_indices(document, shard, allocations[0], 5)


def test_rxr_sampling_is_english_only_and_scene_balanced(tmp_path):
    from verl.experimental.nav_agent.sampling import sample_rxr_ids

    episodes = [
        dict(episode_id=f"{scene}-{i}", scene_id=f"mp3d/{scene}/{scene}.glb", instruction=dict(language=language))
        for scene in ("a", "b")
        for i, language in enumerate(["en-IN", "en-US"] * 10 + ["hi-IN"] * 30)
    ]
    source = tmp_path / "rxr.json.gz"
    with gzip.open(source, "wt") as stream:
        json.dump({"episodes": episodes}, stream)
    ids, receipt = sample_rxr_ids(source, 12, 1)
    assert receipt["eligible"] == 40
    assert receipt["scenes"] == {"a": 6, "b": 6}
    assert set(receipt["languages"]) <= {"en-IN", "en-US"}
    assert all(int(value.split("-")[1]) < 20 for value in ids)
    assert sample_rxr_ids(source, 12, 1)[0] == ids
    assert sample_rxr_ids(source, 12, 2)[0] != ids
