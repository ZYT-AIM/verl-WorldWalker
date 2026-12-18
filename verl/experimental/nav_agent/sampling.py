# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import PurePosixPath


def balanced_quotas(capacities, size, rng):
    if size < 1 or any(n < 0 for n in capacities.values()) or sum(capacities.values()) < size:
        raise ValueError("Sample size exceeds eligible capacity or is not positive")
    active = sorted(key for key, count in capacities.items() if count)
    rng.shuffle(active)
    quotas = dict.fromkeys(capacities, 0)
    remaining = size
    while remaining:
        next_active = []
        for key in active:
            if remaining:
                quotas[key] += 1
                remaining -= 1
            if quotas[key] < capacities[key]:
                next_active.append(key)
        active = next_active
    return quotas


def sample_rxr_ids(source, size=10819, seed=20261014):
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        episodes = json.load(stream)["episodes"]
    scenes = defaultdict(list)
    for episode in episodes:
        if episode["instruction"].get("language") in ("en", "en-IN", "en-US"):
            scenes[PurePosixPath(episode["scene_id"]).parent.name].append(episode)
    rng = random.Random(seed)
    quotas = balanced_quotas({key: len(value) for key, value in scenes.items()}, size, rng)
    selected = [episode for scene in sorted(scenes) for episode in rng.sample(scenes[scene], quotas[scene])]
    ids = [str(episode["episode_id"]) for episode in selected]
    if len(set(ids)) != size:
        raise ValueError("RxR source has duplicate episode IDs")
    return ids, dict(
        method="english-guide-scene-balanced-without-replacement",
        seed=seed,
        size=size,
        eligible=sum(map(len, scenes.values())),
        source_episodes=len(episodes),
        scenes=quotas,
        languages=dict(Counter(episode["instruction"]["language"] for episode in selected)),
    )


def objectnav_quotas(spec, size=10819, seed=20261014):
    rng = random.Random(seed)
    categories = balanced_quotas(spec["categories"], size, rng)
    allocations = [dict() for _ in spec["shards"]]
    for category in sorted(categories):
        capacities = {i: shard["categories"].get(category, 0) for i, shard in enumerate(spec["shards"])}
        if sum(capacities.values()) != spec["categories"][category]:
            raise ValueError("Catalog category totals differ from shard capacities")
        if not categories[category]:
            continue
        quotas = balanced_quotas(capacities, categories[category], rng)
        for index, count in quotas.items():
            if count:
                allocations[index][category] = count
    return allocations, dict(
        method="category-then-scene-balanced-without-replacement",
        seed=seed,
        size=size,
        eligible=spec["episodes"],
        categories=categories,
        scenes={str(i): sum(q.values()) for i, q in enumerate(allocations)},
    )


def sample_shard_indices(document, shard, quotas, seed):
    pools = defaultdict(list)
    for index, episode in enumerate(document["episodes"]):
        pools[episode["object_category"]].append(index)
    if {key: len(value) for key, value in pools.items()} != shard["categories"]:
        raise ValueError("Official shard category histogram differs from catalog")
    rng = random.Random(f"{seed}:{shard['sha256']}")
    return sorted(index for category in sorted(quotas) for index in rng.sample(pools[category], quotas[category]))
