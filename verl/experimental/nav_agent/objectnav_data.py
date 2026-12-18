# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0
"""Convert official ObjectNav shards or balanced samples to the R2R/RxR schema."""

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .data import episode_uid, file_sha256, validate_nav_episode
else:
    from data import episode_uid, file_sha256, validate_nav_episode

DEFAULT_CATALOG = os.environ.get(
    "WORLDWALKER_OBJECTNAV_CATALOG",
    str(
        Path(os.environ.get("WORLDWALKER_DATA_ROOT", "/opt/worldwalker"))
        / "assets/objectnav/official/catalog-ovon-geometry-v2.json"
    ),
)


def load_catalog(path=None):
    if path is None:
        manifest = os.environ.get("NAV_OBJECTNAV_RENDER_MANIFEST")
        lock_path = Path(manifest).with_name("lock.json") if manifest else None
        if lock_path and lock_path.is_file():
            manifest_lock = json.loads(lock_path.read_text())
            if file_sha256(manifest) != manifest_lock["manifest_sha256"]:
                raise ValueError("ObjectNav render manifest hash mismatch")
            path = manifest_lock["official_catalog"]
            if file_sha256(path) != manifest_lock["official_catalog_sha256"]:
                raise ValueError("ObjectNav render catalog hash mismatch")
        else:
            path = DEFAULT_CATALOG
    path = Path(path).resolve(strict=True)
    versioned_lock = path.with_suffix(".lock.json")
    lock_path = versioned_lock if versioned_lock.is_file() else path.with_name("catalog.lock.json")
    lock = json.loads(lock_path.read_text())
    digest = file_sha256(path)
    if digest != lock["catalog_sha256"]:
        raise ValueError("Official ObjectNav catalog hash mismatch")
    catalog = json.loads(path.read_text())
    if catalog.get("format") != "habitat-objectnav-official-v1":
        raise ValueError("Unsupported ObjectNav catalog")
    return catalog, digest


def objectnav_row(row, index):
    ref = row["official_episode"]
    episode = dict(
        schema_version=1,
        dataset=row["category"],
        split=row["split"],
        episode_id=str(ref["index"]),
        trajectory_id=row["logical_id"],
        scene_id=row["source_scene"],
        scene=row["scene"],
        start_position=[float(v) for v in row["start_position"]],
        start_rotation=[float(v) for v in row["start_rotation"]],
        rotation_format="xyzw",
        source_path=ref["path"],
        source_sha256=ref["sha256"],
    )
    episode["episode_uid"] = episode_uid(episode)
    validate_nav_episode(episode)
    return dict(
        data_source=f"worldwalker_harness/{row['category']}",
        agent_name="nav_pi_agent",
        ability="navigation",
        prompt=[{"role": "user", "content": row["instruction"]}],
        reward_model={"style": "rule", "ground_truth": ""},
        extra_info={"index": index, "split": row["split"], "nav_episode": episode},
    )


def resolve_episode(meta, instruction, catalog):
    from worldwalker_harness.simulators.objectnav.official import episode_row

    validate_nav_episode(meta)
    shards = catalog["datasets"][meta["dataset"]]["splits"][meta["split"]]["shards"]
    shard = next((s for s in shards if str(Path(s["path"]).resolve()) == meta["source_path"]), None)
    if shard is None or shard["sha256"] != meta["source_sha256"]:
        raise ValueError("Source is not in the locked official ObjectNav catalog")
    index = int(meta["episode_id"])
    if index < 0 or index >= shard["episodes"]:
        raise ValueError("ObjectNav shard index out of bounds")
    row = episode_row(catalog, meta["dataset"], meta["split"], shard, index)
    expected = objectnav_row(row, 0)
    if expected["extra_info"]["nav_episode"] != dict(meta) or row["instruction"] != instruction:
        raise ValueError("ObjectNav row differs from authoritative episode")
    return row


def convert_objectnav(
    catalog_path, dataset, output, *, split="train", batch_size=4096, sample_size=None, seed=20261014
):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from worldwalker_harness.simulators.objectnav.official import episode_row, read_shard

    if dataset not in ("hm3d_v2", "hm3d_ovon") or batch_size < 1:
        raise ValueError("Invalid dataset or batch size")
    catalog, catalog_hash = load_catalog(catalog_path)
    spec = catalog["datasets"][dataset]["splits"][split]
    output = Path(output).resolve()
    receipt_path = output.with_suffix(".parquet.receipt.json")
    assets_path = output.with_suffix(".assets.jsonl")
    if output.suffix != ".parquet" or any(p.exists() for p in (output, receipt_path, assets_path)):
        raise ValueError("Expected a new .parquet output and companion files")
    sampling = None
    allocations = None
    if sample_size is not None:
        if split != "train":
            raise ValueError("Balanced sampling is only available for training")
        if __package__:
            from .sampling import objectnav_quotas, sample_shard_indices
        else:
            from sampling import objectnav_quotas, sample_shard_indices
        allocations, sampling = objectnav_quotas(spec, sample_size, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.")
    os.close(fd)
    temporary = Path(name)
    writer = None
    count = 0
    assets = {}
    sources = []
    try:
        for shard_number, shard in enumerate(spec["shards"]):
            indices = range(shard["episodes"])
            document = read_shard(shard["path"], shard["sha256"])
            if len(document["episodes"]) != shard["episodes"]:
                raise ValueError("Official shard count mismatch")
            if allocations is not None:
                indices = sample_shard_indices(document, shard, allocations[shard_number], seed)
            batch = []
            for index in indices:
                original = episode_row(catalog, dataset, split, shard, index)
                asset = original["render_asset_id"]
                if asset not in assets:
                    for key in ("asset_path", "navmesh"):
                        if not Path(original[key]).is_file():
                            raise ValueError(f"Missing {key}: {original[key]}")
                    assets[asset] = original
                batch.append(objectnav_row(original, count))
                count += 1
                if len(batch) >= batch_size:
                    table = pa.Table.from_pylist(batch)
                    if writer is None:
                        writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                    writer.write_table(table)
                    batch.clear()
            if batch:
                table = pa.Table.from_pylist(batch)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
            if file_sha256(shard["path"]) != shard["sha256"]:
                raise ValueError("Official shard changed during conversion")
            sources.append({k: shard[k] for k in ("path", "sha256", "episodes")})
            print(json.dumps(dict(dataset=dataset, split=split, rows=count, shards=len(sources))), flush=True)
            read_shard.cache_clear()
        expected = sample_size if sample_size is not None else spec["episodes"]
        if count != expected or writer is None:
            raise ValueError("Conversion did not cover the complete requested dataset")
        writer.close()
        writer = None
        if pq.read_metadata(temporary).num_rows != expected or file_sha256(catalog_path) != catalog_hash:
            raise ValueError("Output count or catalog identity changed")
        receipt = dict(
            schema_version=1,
            dataset=dataset,
            split=split,
            created_at=datetime.now(timezone.utc).isoformat(),
            catalog=dict(path=str(Path(catalog_path).resolve()), sha256=catalog_hash),
            sources=sources,
            sampling=sampling,
            output=dict(
                path=str(output),
                sha256=file_sha256(temporary),
                bytes=temporary.stat().st_size,
                rows=count,
                scenes=len(assets),
            ),
        )
        assets_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in assets.values()))
        receipt["render_assets"] = dict(path=str(assets_path), sha256=file_sha256(assets_path))
        os.replace(temporary, output)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--dataset", choices=("hm3d_v2", "hm3d_ovon"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--seed", type=int, default=20261014)
    args = parser.parse_args()
    print(
        json.dumps(
            convert_objectnav(
                args.catalog,
                args.dataset,
                args.output,
                split=args.split,
                sample_size=args.sample_size,
                seed=args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
