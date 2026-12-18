# Copyright 2026 The verl contributors.
# SPDX-License-Identifier: Apache-2.0
"""Observe renderer cache churn without changing episode execution.

TensorBoard's step axis is elapsed pool seconds, not optimizer steps; compare
with training using wall time. JSONL preserves raw health and collection errors.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import threading
import time
from collections import defaultdict
from pathlib import Path

LOG = logging.getLogger(__name__)


class RenderCounters:
    def __init__(self):
        self.previous = {}
        self.pids = {}
        self.totals = defaultdict(float)

    def delta(self, key, value):
        old = self.previous.get(key, 0)
        self.previous[key] = value
        return value - old if value >= old else value

    def observe(self, records):
        values = defaultdict(float)
        for record in records:
            kind = record["renderer"]
            prefix = f"nav_render/{kind}"
            values[f"{prefix}/queried_workers"] += 1
            health = record.get("health")
            if health is None:
                values[f"{prefix}/query_errors"] += 1
                continue
            values[f"{prefix}/responding_workers"] += 1
            identity = (record["worker_id"], record["incarnation"], kind)
            children = health.get("workers", [])
            for index, child in enumerate(children):
                slot = (*identity, index)
                pid = child.get("pid", child.get("worker_pid"))
                if pid is None:
                    continue
                if slot in self.pids and self.pids[slot] != pid:
                    self.totals[f"{prefix}/worker_restarts_total"] += 1
                self.pids[slot] = pid
                for field in ("scene_loads", "evictions"):
                    value = child.get(field)
                    if isinstance(value, int | float) and value >= 0:
                        self.totals[f"{prefix}/{field}_total"] += self.delta((*slot, pid, field), value)
            for field in ("requests", "failed", "queue_seconds", "render_seconds"):
                value = health.get(field)
                if isinstance(value, int | float) and value >= 0:
                    self.totals[f"{prefix}/{field}_total"] += self.delta((*identity, field), value)
            for field in ("active", "queued", "cache_capacity"):
                value = health.get(field)
                if isinstance(value, int | float):
                    values[f"{prefix}/{field}"] += value
            cached = health.get("cached_scenes")
            if isinstance(cached, list):
                values[f"{prefix}/cached_scenes"] += len(cached)
            elif isinstance(cached, int | float):
                values[f"{prefix}/cached_scenes" if kind == "mp3d" else f"{prefix}/cached_scene_slots"] += cached
            values[f"{prefix}/pending"] += sum(child.get("pending", 0) for child in children)
        return {**self.totals, **values}


class RenderMetricsMonitor:
    def __init__(self, registry_dir, tensorboard_dir, log_dir, *, interval=30):
        self.registry_dir = Path(registry_dir)
        self.tensorboard_dir = Path(tensorboard_dir) / "render_resources"
        self.log_dir = Path(log_dir)
        self.interval = interval
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.run, name="nav-render-metrics", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=10)

    def run(self):
        try:
            self._run()
        except Exception:
            LOG.exception("Renderer metrics monitor stopped; inspect its JSONL and dependency availability")

    def records(self, workers):
        records = []
        for worker in workers:
            health = worker.get("render_health", {"mp3d": {"error": "Registry has no renderer telemetry"}})
            records.extend(
                dict(worker_id=worker["worker_id"], incarnation=worker["incarnation"], renderer=kind, **value)
                for kind, value in health.items()
            )
        return records

    def _run(self):
        from torch.utils.tensorboard import SummaryWriter

        spec = importlib.util.spec_from_file_location(
            "nav_metrics_registry", Path(__file__).with_name("service_registry.py")
        )
        registry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(registry)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        counters = RenderCounters()
        with SummaryWriter(str(self.tensorboard_dir)) as writer:
            with (self.log_dir / f"render-metrics-{time.time_ns()}.jsonl").open("a", buffering=1) as stream:
                while not self.stopping.is_set():
                    tick = time.monotonic()
                    try:
                        workers = registry.read_workers(self.registry_dir, max_age=10, include_unready=True)
                        records = self.records(workers)
                        metrics = counters.observe(records)
                        metrics["nav_render/discovered_workers"] = len(workers)
                        elapsed = int(time.monotonic() - started)
                        wall = time.time()
                        stream.write(
                            json.dumps(
                                dict(time=wall, elapsed_seconds=elapsed, records=records, metrics=metrics),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        for name, value in metrics.items():
                            writer.add_scalar(name, value, global_step=elapsed, walltime=wall)
                        writer.flush()
                    except Exception:
                        LOG.exception("Renderer metrics collection failed; retrying")
                    self.stopping.wait(max(0, self.interval - (time.monotonic() - tick)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-dir", required=True)
    parser.add_argument("--tensorboard-dir", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    monitor = RenderMetricsMonitor(**vars(args)).start()
    try:
        while monitor.thread.is_alive():
            monitor.thread.join(timeout=1)
    except KeyboardInterrupt:
        monitor.close()


if __name__ == "__main__":
    main()
