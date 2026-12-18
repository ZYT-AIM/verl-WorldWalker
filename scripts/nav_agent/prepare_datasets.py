#!/usr/bin/env python3
# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0
"""Build balanced training Parquets and complete navigation validation splits."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

_location = Path(__file__).resolve().parents[2]
REPO = (
    _location
    if (_location / "verl/experimental/nav_agent").is_dir()
    else Path(os.environ["WORLDWALKER_VERL_ROOT"]).resolve(strict=True)
)
sys.path[:0] = [str(REPO), str(REPO / "WorldWalker-Harness/src")]

from verl.experimental.nav_agent.data import VALIDATION_SPLITS, convert_r2r, file_sha256, verify_validation  # noqa: E402
from verl.experimental.nav_agent.objectnav_data import DEFAULT_CATALOG, convert_objectnav  # noqa: E402
from verl.experimental.nav_agent.sampling import sample_rxr_ids  # noqa: E402


def verified_output(output):
    import pyarrow.parquet as pq

    receipt_path = output.with_suffix(".parquet.receipt.json")
    if not output.exists() and not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_text())
    expected = receipt["output"]
    if file_sha256(output) != expected["sha256"] or pq.read_metadata(output).num_rows != expected["rows"]:
        raise ValueError(f"Existing output differs from its receipt: {output}")
    for source in receipt.get("sources", [receipt.get("source")]):
        if source and file_sha256(source["path"]) != source["sha256"]:
            raise ValueError(f"Source changed: {source['path']}")
    for key in ("catalog", "render_assets", "reachability"):
        reference = receipt.get(key)
        if reference and "path" in reference and file_sha256(reference["path"]) != reference["sha256"]:
            raise ValueError(f"Changed {key} for {output}")
    return receipt


def prepare(root, *, sample_size=10819, seed=20261014, reachability_workers=4):
    from worldwalker_harness.paths import VLN_DATA

    root = Path(root).resolve()
    data = VLN_DATA
    receipts = []
    for dataset, (validation_split, _) in VALIDATION_SPLITS.items():
        for training in (True, False):
            split = "train" if training else validation_split
            output = root / dataset / f"{split}.parquet"
            vln = dataset in ("r2r", "rxr")
            source = (
                data / "datasets" / dataset / split / (split + ("_guide" if dataset == "rxr" else "") + ".json.gz")
                if vln
                else Path(DEFAULT_CATALOG)
            ).resolve(strict=True)
            receipt = verified_output(output)
            if receipt is None:
                if vln:
                    ids = None
                    sampling = None
                    if training and dataset == "rxr":
                        ids, sampling = sample_rxr_ids(source, sample_size, seed)
                    receipt = convert_r2r(
                        source,
                        output,
                        dataset=dataset,
                        split=split,
                        scene_root=data / "scene_datasets",
                        training_ids=ids,
                    )
                    if sampling is not None:
                        receipt["sampling"] = sampling
                        output.with_suffix(".parquet.receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
                else:
                    receipt = convert_objectnav(
                        DEFAULT_CATALOG,
                        dataset,
                        output,
                        split=split,
                        sample_size=sample_size if training else None,
                        seed=seed,
                    )
            reference = receipt["source" if vln else "catalog"]
            if (
                receipt["dataset"] != dataset
                or Path(reference["path"]) != source
                or (reference["split"] if vln else receipt["split"]) != split
            ):
                raise ValueError(f"Existing output has a different dataset source or split: {output}")
            if training:
                if receipt["output"]["rows"] != sample_size:
                    raise ValueError(f"Training must contain exactly {sample_size} rows: {output}")
                if dataset != "r2r" and receipt.get("sampling", {}).get("seed") != seed:
                    raise ValueError(f"Training sampling seed mismatch: {output}")
            else:
                verify_validation(dataset, output)
            receipts.append(receipt)
            print(json.dumps(receipt["output"]), flush=True)
    assets = {}
    for receipt in receipts:
        if "render_assets" in receipt:
            for line in Path(receipt["render_assets"]["path"]).read_text().splitlines():
                row = json.loads(line)
                assets[row["render_asset_id"]] = row
    directory = root / "nav4"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "render_assets.jsonl"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in assets.values()))
    os.replace(temporary, manifest)
    lock = dict(
        version="official-objectnav-render-assets-v1",
        episodes=len(assets),
        categories=dict(Counter(row["category"] for row in assets.values())),
        official_catalog=DEFAULT_CATALOG,
        official_catalog_sha256=file_sha256(DEFAULT_CATALOG),
        manifest_sha256=file_sha256(manifest),
    )
    temporary = directory / ".lock.json.tmp"
    temporary.write_text(json.dumps(lock, indent=2) + "\n")
    os.replace(temporary, directory / "lock.json")
    summary = dict(
        datasets=[r["output"] for r in receipts],
        render_assets=dict(path=str(manifest), sha256=file_sha256(manifest), assets=len(assets)),
    )
    (directory / "datasets.receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    from verl.experimental.nav_agent.reachability import clean_sampled_datasets

    return clean_sampled_datasets(root, data / "scene_datasets", seed=seed, workers=reachability_workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        required=True,
        help="Prepared dataset directory (WORLDWALKER_DATA_DIR in the SR launchers)",
    )
    parser.add_argument("--reachability-workers", type=int, default=4)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.output_root,
                reachability_workers=args.reachability_workers,
            ),
            indent=2,
        )
    )
