# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
import math
import multiprocessing
import os
import random
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .data import VALIDATION_SPLITS, file_sha256

VERSION = "source-navmesh-reachable-v1"


class ReachabilityChecker:
    def __init__(self):
        import habitat_sim

        self.hs = habitat_sim
        self.pathfinders = {}
        self.navmeshes = {}

    def check(self, navmesh, start, goals):
        import numpy as np

        navmesh = str(Path(navmesh).resolve(strict=True))
        if navmesh not in self.pathfinders:
            pf = self.hs.PathFinder()
            if not pf.load_nav_mesh(navmesh):
                raise ValueError(f"Cannot load source NavMesh: {navmesh}")
            self.pathfinders[navmesh] = pf
            self.navmeshes[navmesh] = file_sha256(navmesh)
        points = np.asarray(goals, dtype=np.float32)
        position = np.asarray(start, dtype=np.float32)
        if position.shape != (3,) or not np.isfinite(position).all():
            return False, "invalid_start"
        if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
            return False, "invalid_goals"
        query = self.hs.MultiGoalShortestPath()
        query.requested_start = position
        query.requested_ends = points
        found = self.pathfinders[navmesh].find_path(query)
        if not found or not math.isfinite(float(query.geodesic_distance)):
            return False, "source_start_goal_disconnected"
        return True, None

    def vln_navmesh(self, scene_path, dataset, cache_root):
        from habitat.config.default_structured_configs import AgentConfig
        from worldwalker_harness.simulators.vln_geometry import RXR_BODY

        defaults = AgentConfig()
        height, radius = RXR_BODY if dataset == "rxr" else (defaults.height, defaults.radius)
        scene_path = Path(scene_path).resolve(strict=True)
        source_mesh = scene_path.with_suffix(".navmesh")
        settings = self.hs.NavMeshSettings()
        settings.agent_height, settings.agent_radius = height, radius
        pf = self.hs.PathFinder()
        if not pf.load_nav_mesh(str(source_mesh)):
            raise ValueError(f"Cannot load source VLN NavMesh: {source_mesh}")
        if pf.nav_mesh_settings == settings:
            return source_mesh
        provenance = dict(
            scene=str(scene_path),
            scene_sha256=file_sha256(scene_path),
            source_navmesh_sha256=file_sha256(source_mesh),
            height=height,
            radius=radius,
            habitat_sim_version=self.hs.__version__,
        )
        key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        target = Path(cache_root) / f"{dataset}-{key}.navmesh"
        receipt = target.with_suffix(".json")
        if target.exists() and receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["source"] == provenance and saved["sha256"] == file_sha256(target):
                return target
            raise ValueError(f"Derived NavMesh cache changed: {target}")
        cfg = self.hs.SimulatorConfiguration()
        cfg.scene_id = str(scene_path)
        cfg.create_renderer = False
        cfg.enable_physics = False
        agent = self.hs.agent.AgentConfiguration()
        agent.height, agent.radius = height, radius
        agent.sensor_specifications = []
        sim = self.hs.Simulator(self.hs.Configuration(cfg, [agent]))
        try:
            if not sim.pathfinder.is_loaded or sim.pathfinder.nav_mesh_settings != settings:
                raise ValueError("VLN preflight NavMesh differs from the runtime collision body")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            sim.pathfinder.save_nav_mesh(str(temporary))
            os.replace(temporary, target)
            receipt.write_text(json.dumps(dict(source=provenance, sha256=file_sha256(target)), indent=2) + "\n")
        finally:
            sim.close()
        return target

    def objectnav(self, row):
        from worldwalker_harness.simulators.objectnav.official import goal_viewpoints

        return self.check(row["navmesh"], row["start_position"], goal_viewpoints(row))


def _check_group(task):
    from .objectnav_data import load_catalog, objectnav_row

    dataset, training, rows, source, source_hash, scene, scene_root, seed, *options = task
    checker = ReachabilityChecker()
    objectnav = dataset in ("hm3d_v2", "hm3d_ovon")
    if objectnav:
        from worldwalker_harness.simulators.objectnav.official import episode_row, read_shard

        catalog, _ = load_catalog()
        split = rows[0]["extra_info"]["nav_episode"]["split"]
        shard = next(s for s in catalog["datasets"][dataset]["splits"][split]["shards"] if s["path"] == source)
        document = read_shard(source, source_hash)
        episodes = document["episodes"]

        def original(index):
            return episode_row(catalog, dataset, split, shard, index)

        def check(index):
            return checker.objectnav(original(index))

        def stratum(index):
            return episodes[index]["object_category"]

        indices = [int(row["extra_info"]["nav_episode"]["episode_id"]) for row in rows]
        candidates = range(len(episodes))
    else:
        from .data import _episode_row

        if file_sha256(source) != source_hash:
            raise ValueError(f"Source hash mismatch: {source}")
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            episodes = json.load(stream)["episodes"]
        lookup = {str(ep["episode_id"]): i for i, ep in enumerate(episodes)}
        indices = [lookup[row["extra_info"]["nav_episode"]["episode_id"]] for row in rows]
        candidates = [
            i
            for i, ep in enumerate(episodes)
            if ep["scene_id"].removeprefix("data/scene_datasets/") == scene
            and (dataset != "rxr" or ep["instruction"].get("language") in ("en", "en-US", "en-IN"))
        ]
        navmesh = (
            checker.vln_navmesh(Path(scene_root) / scene, dataset, options[0])
            if options
            else (Path(scene_root) / scene).with_suffix(".navmesh")
        )

        def check(index):
            ep = episodes[index]
            return checker.check(navmesh, ep["start_position"], [goal["position"] for goal in ep["goals"]])

        def stratum(index):
            return "english" if dataset == "rxr" else "all"

    selected = set(indices)
    pools = defaultdict(list)
    for index in candidates:
        if index not in selected:
            pools[stratum(index)].append(index)
    rng = random.Random(f"{VERSION}:{seed}:{source_hash}:{scene}")
    for key in sorted(pools):
        rng.shuffle(pools[key])
    rejected, replacements, updated, missing = [], [], [], []
    for row, index in zip(rows, indices, strict=True):
        ok, reason = check(index)
        if not ok:
            rejected.append(
                dict(index=index, episode_uid=row["extra_info"]["nav_episode"]["episode_uid"], reason=reason)
            )
            if not training:
                # Keep all official validation episodes and report connectivity separately.
                updated.append(row)
                continue
            pool = pools[stratum(index)]
            replacement = None
            while pool:
                candidate = pool.pop()
                accepted, failure = check(candidate)
                if accepted:
                    replacement = candidate
                    break
                rejected.append(dict(index=candidate, reason=failure))
            if replacement is None:
                if objectnav:
                    missing.append(dict(row=row, category=stratum(index)))
                    continue
                raise ValueError(f"Insufficient reachable rows in scene/category stratum: {source} {stratum(index)}")
            old_uid = row["extra_info"]["nav_episode"]["episode_uid"]
            position = row["extra_info"]["index"]
            if objectnav:
                row = objectnav_row(original(replacement), position)
            else:
                row = _episode_row(
                    episodes[replacement], Path(source), source_hash, row["extra_info"]["split"], position, dataset
                )
            replacements.append(
                dict(
                    old_uid=old_uid,
                    new_uid=row["extra_info"]["nav_episode"]["episode_uid"],
                    old_index=index,
                    new_index=replacement,
                )
            )
        updated.append(row)
    if file_sha256(source) != source_hash:
        raise ValueError(f"Source changed during reachability check: {source}")
    return dict(
        rows=updated,
        source=source,
        scene=scene,
        rejected=rejected,
        replacements=replacements,
        navmeshes=checker.navmeshes,
        missing=missing,
    )


def _refill_group(task):
    from worldwalker_harness.simulators.objectnav.official import episode_row, read_shard

    from .objectnav_data import load_catalog, objectnav_row

    dataset, shard, requests, occupied, seed = task
    catalog, _ = load_catalog()
    document = read_shard(shard["path"], shard["sha256"])
    checker = ReachabilityChecker()
    pools = defaultdict(list)
    wanted = {r["category"] for r in requests}
    for index, ep in enumerate(document["episodes"]):
        if ep["object_category"] in wanted and index not in occupied:
            pools[ep["object_category"]].append(index)
    rng = random.Random(f"{VERSION}:refill:{seed}:{shard['sha256']}")
    for category in sorted(pools):
        rng.shuffle(pools[category])
    rows, rejected, replacements, missing = [], [], [], []
    for request in requests:
        pool = pools[request["category"]]
        while pool:
            index = pool.pop()
            original = episode_row(catalog, dataset, "train", shard, index)
            ok, reason = checker.objectnav(original)
            if not ok:
                rejected.append(dict(index=index, reason=reason))
                continue
            old = request["row"]
            row = objectnav_row(original, old["extra_info"]["index"])
            rows.append(row)
            replacements.append(
                dict(
                    old_uid=old["extra_info"]["nav_episode"]["episode_uid"],
                    new_uid=row["extra_info"]["nav_episode"]["episode_uid"],
                    old_source=old["extra_info"]["nav_episode"]["source_path"],
                    new_source=shard["path"],
                    new_index=index,
                    reason="same_scene_reachable_capacity_exhausted",
                )
            )
            break
        else:
            missing.append(request)
    if file_sha256(shard["path"]) != shard["sha256"]:
        raise ValueError("Source changed during refill")
    return dict(
        rows=rows,
        source=shard["path"],
        rejected=rejected,
        replacements=replacements,
        missing=missing,
        navmeshes=checker.navmeshes,
    )


def _redistribute_missing(pool, dataset, original_results, seed):
    from .objectnav_data import load_catalog

    catalog, _ = load_catalog()
    shards = catalog["datasets"][dataset]["splits"]["train"]["shards"]
    missing = [m for result in original_results for m in result["missing"]]
    exhausted = {(result["source"], m["category"]) for result in original_results for m in result["missing"]}
    all_results = list(original_results)
    added = []
    rng = random.Random(seed)
    order = list(shards)
    rng.shuffle(order)
    while missing:
        counts = Counter()
        occupied = defaultdict(set)
        for result in all_results:
            for row in result["rows"]:
                ep = row["extra_info"]["nav_episode"]
                category = row["prompt"][0]["content"][len("Go to the ") : -1]
                counts[(ep["source_path"], category)] += 1
                occupied[ep["source_path"]].add(int(ep["episode_id"]))
        assignments = defaultdict(list)
        for request in missing:
            category = request["category"]
            available = [
                s
                for s in order
                if (s["path"], category) not in exhausted
                and s["categories"].get(category, 0) > counts[(s["path"], category)]
            ]
            if not available:
                raise ValueError(f"Insufficient reachable category capacity: {dataset}/{category}")
            target = min(available, key=lambda s: counts[(s["path"], category)])
            assignments[target["path"]].append(request)
            counts[(target["path"], category)] += 1
        tasks = [
            (dataset, s, assignments[s["path"]], occupied[s["path"]], seed) for s in shards if s["path"] in assignments
        ]
        results = list(pool.map(_refill_group, tasks))
        missing = [m for result in results for m in result["missing"]]
        exhausted.update((result["source"], m["category"]) for result in results for m in result["missing"])
        all_results.extend(results)
        added.extend(results)
    return added


def clean_sampled_datasets(root, scene_root, *, seed=20261014, workers=4):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root).resolve(strict=True)
    paths = [root / dataset / "train.parquet" for dataset in VALIDATION_SPLITS]
    paths.extend(root / dataset / f"{split}.parquet" for dataset, (split, _) in VALIDATION_SPLITS.items())
    staged = []
    reports = []
    with tempfile.TemporaryDirectory(prefix=".reachability-", dir=root) as temporary:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for path in paths:
                table = pq.read_table(path)
                rows = table.to_pylist()
                groups = defaultdict(list)
                for row in rows:
                    ep = row["extra_info"]["nav_episode"]
                    groups[(ep["source_path"], ep["source_sha256"], ep["scene_id"])].append(row)
                tasks = [
                    (
                        path.parent.name,
                        path.stem == "train",
                        group,
                        source,
                        digest,
                        scene,
                        str(scene_root),
                        seed,
                        str(root / "nav4/navmesh-cache"),
                    )
                    for (source, digest, scene), group in sorted(groups.items())
                ]
                results = list(pool.map(_check_group, tasks))
                if any(result["missing"] for result in results):
                    results.extend(_redistribute_missing(pool, path.parent.name, results, seed))
                updated = sorted(
                    (r for result in results for r in result["rows"]), key=lambda r: r["extra_info"]["index"]
                )
                if len(updated) != len(rows) or len(
                    {r["extra_info"]["nav_episode"]["episode_uid"] for r in updated}
                ) != len(rows):
                    raise ValueError(f"Missing or duplicate episodes after reachability checks: {path}")
                if path.stem != "train" and updated != rows:
                    raise ValueError(f"Reachability check changed validation episodes: {path}")
                scene_delta = dict(Counter(r["extra_info"]["nav_episode"]["scene_id"] for r in updated))
                if path.parent.name.startswith("hm3d"):
                    assert Counter(r["prompt"][0]["content"] for r in rows) == Counter(
                        r["prompt"][0]["content"] for r in updated
                    )
                report = dict(
                    version=VERSION,
                    dataset=path.parent.name,
                    split=path.stem,
                    seed=seed,
                    scenes=scene_delta,
                    checked=len(rows),
                    source_parquet_sha256=file_sha256(path),
                    replaced=sum(len(r["replacements"]) for r in results),
                    groups=[{k: v for k, v in r.items() if k not in ("rows", "missing")} for r in results],
                )
                target = Path(temporary) / path.parent.name / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(updated, schema=table.schema), target, compression="zstd")
                receipt = json.loads(path.with_suffix(".parquet.receipt.json").read_text())
                receipt["output"].update(sha256=file_sha256(target), bytes=target.stat().st_size)
                report_path = path.with_suffix(".reachability.json")
                report_bytes = (json.dumps(report, indent=2) + "\n").encode()
                receipt["reachability"] = dict(
                    version=VERSION,
                    checked=len(rows),
                    replaced=report["replaced"],
                    path=str(report_path),
                    sha256=hashlib.sha256(report_bytes).hexdigest(),
                )
                target.with_suffix(".reachability.json").write_bytes(report_bytes)
                target.with_suffix(".parquet.receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
                staged.append((path, target, report["source_parquet_sha256"]))
                reports.append(receipt)
                print(
                    json.dumps(
                        dict(dataset=path.parent.name, split=path.stem, checked=len(rows), replaced=report["replaced"])
                    ),
                    flush=True,
                )
        for path, _, old_hash in staged:
            if file_sha256(path) != old_hash:
                raise ValueError(f"Dataset changed during reachability validation: {path}")
        meshes = {}
        for _, target, _ in staged:
            for group in json.loads(target.with_suffix(".reachability.json").read_text())["groups"]:
                meshes.update(group["navmeshes"])
        for path, digest in meshes.items():
            if file_sha256(path) != digest:
                raise ValueError(f"NavMesh changed during reachability validation: {path}")
        for path, target, _ in staged:
            for suffix in (".reachability.json", ".parquet.receipt.json"):
                os.replace(target.with_suffix(suffix), path.with_suffix(suffix))
            os.replace(target, path)
    summary_path = root / "nav4/datasets.receipt.json"
    summary = json.loads(summary_path.read_text())
    summary["datasets"] = [r["output"] for r in reports]
    summary["reachability"] = dict(
        version=VERSION,
        checked=sum(r["output"]["rows"] for r in reports),
        replaced=sum(r["reachability"]["replaced"] for r in reports),
    )
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, summary_path)
    return summary
