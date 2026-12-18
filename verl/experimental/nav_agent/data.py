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

"""Convert authoritative R2R episodes to verl Parquet without exposing goal truth.

Use ``python -m verl.experimental.nav_agent.data --source train.json.gz
--output DATA_DIR/r2r/train.parquet``. The environment resolves goals from the
hashed source; neither the prompt nor the row contains goal coordinates.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path, PurePosixPath

VALIDATION_SPLITS = {
    "r2r": ("val_unseen", 1839),
    "rxr": ("val_unseen", 3669),
    "hm3d_v2": ("val", 1000),
    "hm3d_ovon": ("val_unseen", 3000),
}


def verify_validation(dataset, path):
    """Verify split membership, cardinality and unique episode identities."""
    import pyarrow.parquet as pq

    split, expected = VALIDATION_SPLITS[dataset]
    rows = pq.read_table(path, columns=["extra_info"]).column("extra_info").to_pylist()
    if len(rows) != expected:
        raise ValueError(f"{path}: expected {expected} validation rows, found {len(rows)}")
    seen = set()
    for row in rows:
        episode = row["nav_episode"]
        validate_nav_episode(episode)
        if (episode["dataset"], episode["split"]) != (dataset, split):
            raise ValueError(f"Wrong validation dataset or split in {path}")
        if episode["episode_uid"] in seen:
            raise ValueError(f"Duplicate validation episode in {path}")
        seen.add(episode["episode_uid"])


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def episode_uid(episode):
    identity = {key: value for key, value in episode.items() if key not in ("episode_uid", "source_path")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _vector(value, length, name):
    if not isinstance(value, list | tuple) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in value):
        raise ValueError(f"{name} must contain finite numbers")
    return [float(v) for v in value]


def validate_nav_episode(episode: Mapping, *, verify_source=False):
    if not isinstance(episode, Mapping):
        raise ValueError("nav_episode must be a mapping")
    if (
        type(episode.get("schema_version")) is not int
        or episode["schema_version"] != 1
        or episode.get("dataset") not in ("r2r", "rxr", "hm3d_v2", "hm3d_ovon")
    ):
        raise ValueError("unsupported navigation episode schema or dataset")
    for key in ("split", "episode_id", "trajectory_id", "scene", "source_path"):
        if not isinstance(episode.get(key), str) or not episode[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    scene = episode.get("scene_id")
    if not isinstance(scene, str):
        raise ValueError("scene_id must be a relative MP3D mesh path")
    scene_path = PurePosixPath(scene)
    objectnav = episode["dataset"] in ("hm3d_v2", "hm3d_ovon")
    scene_roots = {"r2r": "mp3d", "rxr": "mp3d", "hm3d_v2": "hm3d_v0.2", "hm3d_ovon": "hm3d"}
    if (
        scene_path.is_absolute()
        or ".." in scene_path.parts
        or len(scene_path.parts) != (4 if objectnav else 3)
        or scene_path.parts[0] != scene_roots[episode["dataset"]]
        or scene_path.suffix != ".glb"
        or (not objectnav and scene_path.parent.name != episode["scene"])
    ):
        raise ValueError("scene_id must match the dataset mesh layout and scene")
    if episode.get("rotation_format") != "xyzw":
        raise ValueError("start_rotation must use xyzw order")
    _vector(episode.get("start_position"), 3, "start_position")
    rotation = _vector(episode.get("start_rotation"), 4, "start_rotation")
    if abs(math.sqrt(sum(v * v for v in rotation)) - 1.0) > 1e-3:
        raise ValueError("start_rotation must be a unit quaternion")
    if not Path(episode["source_path"]).is_absolute():
        raise ValueError("source_path must be absolute")
    if not isinstance(episode.get("source_sha256"), str) or not re.fullmatch("[0-9a-f]{64}", episode["source_sha256"]):
        raise ValueError("source_sha256 must be a SHA256 hex digest")
    if episode.get("episode_uid") != episode_uid(episode):
        raise ValueError("episode_uid does not match episode identity")
    if verify_source and file_sha256(episode["source_path"]) != episode["source_sha256"]:
        raise ValueError("source contents no longer match source_sha256")


def _episode_row(source_episode, source_path, source_hash, split, index, dataset="r2r"):
    if not isinstance(source_episode, Mapping):
        raise ValueError(f"episode {index} must be an object")
    for key in ("episode_id", "trajectory_id"):
        value = source_episode.get(key)
        if isinstance(value, bool) or not isinstance(value, str | int) or not str(value).strip():
            raise ValueError(f"episode {index}: invalid {key}")
    instruction_data = source_episode.get("instruction")
    instruction = instruction_data.get("instruction_text") if isinstance(instruction_data, Mapping) else None
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(f"episode {index}: missing instruction_text")
    scene_id = source_episode.get("scene_id")
    if not isinstance(scene_id, str):
        raise ValueError(f"episode {index}: missing scene_id")
    episode = dict(
        schema_version=1,
        dataset=dataset,
        split=split,
        episode_id=str(source_episode["episode_id"]),
        trajectory_id=str(source_episode["trajectory_id"]),
        scene_id=scene_id,
        scene=PurePosixPath(scene_id).parent.name,
        start_position=_vector(source_episode.get("start_position"), 3, "start_position"),
        start_rotation=_vector(source_episode.get("start_rotation"), 4, "start_rotation"),
        rotation_format="xyzw",
        source_path=str(source_path),
        source_sha256=source_hash,
    )
    episode["episode_uid"] = episode_uid(episode)
    validate_nav_episode(episode)
    return dict(
        data_source=f"worldwalker_harness/{dataset}",
        agent_name="nav_pi_agent",
        ability="navigation",
        prompt=[{"role": "user", "content": instruction}],
        reward_model={"style": "rule", "ground_truth": ""},
        extra_info={"index": index, "split": split, "nav_episode": episode},
    )


def convert_r2r(source, output, *, split="train", scene_root=None, training_ids=None, overwrite=False, dataset="r2r"):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if dataset not in ("r2r", "rxr"):
        raise ValueError("Expected R2R or RxR guide dataset")
    source_path = Path(source).expanduser().resolve(strict=True)
    output_path = Path(output).expanduser().resolve()
    receipt_path = output_path.with_suffix(output_path.suffix + ".receipt.json")
    if output_path == source_path:
        raise ValueError("output must not replace the source dataset")
    if output_path.suffix != ".parquet":
        raise ValueError("output must have a .parquet suffix")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a nonempty string")
    if training_ids is not None and split != "train":
        raise ValueError("Episode sampling is only available for training")
    if not overwrite and (output_path.exists() or receipt_path.exists()):
        raise FileExistsError(f"output or receipt already exists: {output_path}")
    source_hash = file_sha256(source_path)
    with gzip.open(source_path, "rt", encoding="utf-8") as stream:
        document = json.load(stream)
    source_episodes = document.get("episodes") if isinstance(document, Mapping) else None
    if not isinstance(source_episodes, list) or not source_episodes:
        raise ValueError("source must contain a nonempty episodes list")
    if dataset == "rxr" and split == "val_unseen":
        source_episodes = [
            ep for ep in source_episodes if ep["instruction"].get("language", "en") in ("en", "en-IN", "en-US")
        ]
        if not source_episodes:
            raise ValueError("No English RxR guide episodes")
    rows = [
        _episode_row(episode, source_path, source_hash, split, i, dataset) for i, episode in enumerate(source_episodes)
    ]
    ids = [row["extra_info"]["nav_episode"]["episode_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode_id in source")
    scenes = {row["extra_info"]["nav_episode"]["scene_id"] for row in rows}
    if scene_root is not None:
        scene_root = Path(scene_root).expanduser().resolve(strict=True)
        missing = sorted(scene for scene in scenes if not (scene_root / scene).is_file())
        if missing:
            raise ValueError(f"missing {len(missing)} scene meshes: {missing[:5]}")
    if training_ids is not None:
        selected_ids = [str(value) for value in training_ids]
        if not selected_ids or len(set(selected_ids)) != len(selected_ids):
            raise ValueError("Training IDs must be nonempty and unique")
        unknown = sorted(set(selected_ids) - set(ids))
        if unknown:
            raise ValueError(f"unknown episode IDs: {unknown[:10]}")
        requested = set(selected_ids)
        rows = [row for row in rows if row["extra_info"]["nav_episode"]["episode_id"] in requested]
    if file_sha256(source_path) != source_hash:
        raise ValueError("source dataset changed during conversion")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = []
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent, prefix=f".{output_path.name}.", delete=False
        ) as stream:
            parquet_tmp = Path(stream.name)
        temporary.append(parquet_tmp)
        pq.write_table(pa.Table.from_pylist(rows), parquet_tmp, compression="zstd")
        receipt = dict(
            schema_version=1,
            dataset=dataset,
            created_at=datetime.now(timezone.utc).isoformat(),
            source=dict(path=str(source_path), sha256=source_hash, split=split, episodes=len(ids), scenes=len(scenes)),
            output=dict(
                path=str(output_path),
                sha256=file_sha256(parquet_tmp),
                bytes=parquet_tmp.stat().st_size,
                rows=pq.read_metadata(parquet_tmp).num_rows,
                scenes=len({row["extra_info"]["nav_episode"]["scene_id"] for row in rows}),
            ),
            receipt_path=str(receipt_path),
        )
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, prefix=f".{receipt_path.name}.", delete=False
        ) as stream:
            receipt_tmp = Path(stream.name)
            temporary.append(receipt_tmp)
            json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(parquet_tmp, output_path)
        os.replace(receipt_tmp, receipt_path)
        return receipt
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("r2r", "rxr"), default="r2r")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--scene-root", help="Directory containing mp3d/; verify all source meshes")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    receipt = convert_r2r(
        args.source,
        args.output,
        dataset=args.dataset,
        split=args.split,
        scene_root=args.scene_root,
        overwrite=args.overwrite,
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
