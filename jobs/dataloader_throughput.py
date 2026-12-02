"""Measure LeRobot 0.7.0 data-loading throughput and memory on CPU for ACT and Diffusion Policy
on our Square dataset, to size vCPUs, RAM and --num_workers for the RunPod pods (#29).

Runs inside the accepted LeRobot image (jobs/dataloader_throughput.sh), offline, on the local copy
of the dataset that was pushed to the Hub. The dataset and DataLoader are built the way
lerobot-train builds them (lerobot/datasets/factory.py make_dataset, scripts/lerobot_train.py):
delta timestamps from the policy config via resolve_delta_timestamps, return_uint8=True, no image
transforms, shuffle, prefetch_factor 4. No GPU and no training: the loader's output is discarded.

Per policy:
  1. per-sample cost: dataset[i] in the main process for random indices (ms/sample);
  2. DataLoader throughput for each --workers value: samples/s after warm-up batches, plus the
     peak memory of the main process and its workers (RSS sum, and PSS sum which does not count
     shared pages twice).
"""
import argparse
import json
import platform
import random
import statistics
import threading
import time

import psutil
import torch

import lerobot
from lerobot.datasets import LeRobotDatasetMetadata, resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

POLICIES = {  # #14 execution settings; batch sizes as in the Colab pilot
    "ACT": (lambda: ACTConfig(chunk_size=40, n_action_steps=8), 8),
    "DP": (lambda: DiffusionConfig(n_obs_steps=2, horizon=16, n_action_steps=8), 64),
}


class MemPeak:
    """Sample RSS and PSS of this process and its children every 0.2 s; keep the maxima."""

    def __init__(self):
        self.rss = self.pss = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        me = psutil.Process()
        while not self._stop.is_set():
            rss = pss = 0
            for p in [me, *me.children(recursive=True)]:
                try:
                    m = p.memory_full_info()
                    rss, pss = rss + m.rss, pss + m.pss
                except psutil.Error:
                    pass
            self.rss, self.pss = max(self.rss, rss), max(self.pss, pss)
            self._stop.wait(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def per_sample(ds, n):
    idx = random.Random(0).sample(range(len(ds)), n)
    ds[idx[0]]  # first access opens files
    times = []
    for i in idx[1:]:
        t = time.perf_counter()
        ds[i]
        times.append(time.perf_counter() - t)
    return {"n": len(times), "median_ms": round(1e3 * statistics.median(times), 3),
            "p90_ms": round(1e3 * statistics.quantiles(times, n=10)[-1], 3)}


def loader_run(ds, batch, workers, warmup, timed):
    dl = torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=False, drop_last=False,
        generator=torch.Generator().manual_seed(1000), prefetch_factor=4 if workers > 0 else None)
    with MemPeak() as mem:
        t0 = time.perf_counter()
        it = iter(dl)
        next(it)
        first = time.perf_counter() - t0
        for _ in range(warmup):
            next(it)
        t = time.perf_counter()
        for _ in range(timed):
            next(it)
        dt = time.perf_counter() - t
        del it
    return {"workers": workers, "first_batch_s": round(first, 2), "timed_batches": timed,
            "batch_s": round(dt / timed, 4), "samples_per_s": round(timed * batch / dt, 1),
            "peak_rss_gb": round(mem.rss / 1e9, 2), "peak_pss_gb": round(mem.pss / 1e9, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", default="results/lerobot_dataset_manifest.json")
    ap.add_argument("--workers", default="0,1,2,4,8")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--timed", type=int, default=40)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    train = json.load(open(args.manifest))["splits"]["train"]
    meta = LeRobotDatasetMetadata("local/square-ph-image84", root=args.root)
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    report = {"versions": {"lerobot": getattr(lerobot, "__version__", "?"), "torch": torch.__version__},
              "host": {"cpu_model": cpu, "cpus_allowed": len(psutil.Process().cpu_affinity()),
                       "torch_threads": torch.get_num_threads(), "python": platform.python_version()},
              "dataset": {"fps": meta.fps, "train_episodes": len(train)}, "policies": {}}
    for name, (make_cfg, batch) in POLICIES.items():
        dts = resolve_delta_timestamps(make_cfg(), meta)
        ds = LeRobotDataset("local/square-ph-image84", root=args.root, episodes=train,
                            delta_timestamps=dts, return_uint8=True)
        res = {"batch_size": batch, "frames": len(ds),
               "delta_timestamps": {k: len(v) for k, v in dts.items()},
               "per_sample": per_sample(ds, args.samples), "loader": []}
        print(name, "per sample", res["per_sample"], flush=True)
        for w in [int(x) for x in args.workers.split(",")]:
            r = loader_run(ds, batch, w, args.warmup, args.timed)
            res["loader"].append(r)
            print(name, r, flush=True)
        report["policies"][name] = res
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
