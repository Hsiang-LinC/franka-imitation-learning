"""Collect the delay experiment (#39).

results/square_latency_episodes.csv  one row per episode.
results/square_chunk_noise.npz       jobs/chunk_noise.py: at every chunk switch, the target predicted for
                                     that moment by the old chunk (index 8) and the new one (index 0).

    python3 jobs/collect_latency.py      (reads $HPCWORK/franka-il/runs)
"""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["HPCWORK"]) / "franka-il/runs/square_eval_phase3/seed0"
OUT = Path(__file__).resolve().parent.parent / "results/square_latency_episodes.csv"
SETTINGS = [("async", 0)] + [(m, d) for m in ("sync", "async", "rtc") for d in (2, 4, 8)]

rows = []
for method, delay in SETTINGS:
    episodes = []
    for path in ROOT.glob(f"pi0abs-006000-{method}-d{delay}/*/eval.json"):
        report = json.loads(path.read_text())
        assert report["paired_with_phase1"] and report["settings"]["horizon"] == 800, path
        episodes += report["episodes"]
    episodes.sort(key=lambda e: e["episode"])
    assert [e["episode"] for e in episodes] == list(range(50)), (method, delay)
    rows += [{"method": "none" if delay == 0 else method, "delay": delay, "episode": e["episode"],
              "success": int(e["success"]), "steps": e["steps"], "stage": e["stage"],
              "init_sha1": e["init_state_sha1"]} for e in episodes]

with OUT.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(OUT.name, len(rows), "rows")

noise = defaultdict(list)
for path in sorted((ROOT.parents[1] / "chunk_noise").glob("ep*.npz")):
    z = np.load(path)
    old, new = z["positions"][:-1, :, 8], z["positions"][1:, :, 0]  # (switch, noise sample, xyz)
    noise["old8_mm"].append(1000 * old)
    noise["new0_mm"].append(1000 * new)
    noise["executed_mm"].append(1000 * z["executed"][z["times"][1:]])
    noise["episode"].append(np.full(len(old), int(path.stem[2:])))
np.savez_compressed(OUT.with_name("square_chunk_noise.npz"), **{k: np.concatenate(v) for k, v in noise.items()})
print("square_chunk_noise.npz", len(noise["episode"]), "episodes")
