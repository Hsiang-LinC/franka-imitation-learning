"""Collect the rollouts with interpolated targets and limited torque rates (#44).

results/square_limits_episodes.csv  one row per episode; the runs without limits are in
                                    results/square_latency_episodes.csv (#39).

    python3 jobs/collect_limits.py      (reads $HPCWORK/franka-il/runs)
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["HPCWORK"]) / "franka-il/runs/square_eval_phase3/seed0"
OUT = Path(__file__).resolve().parent.parent / "results/square_limits_episodes.csv"
SUBSTEPS, DT, LIMIT = 25, 0.002, 1000  # torque updates per control step, their period (s), Nm/s

rows = []
for method, delay in (("async", 0), ("async", 8), ("rtc", 8)):
    episodes = []
    for path in ROOT.glob(f"pi0abs-006000-{method}-d{delay}-limited/*/eval.json"):
        report = json.loads(path.read_text())
        assert report["paired_with_phase1"] and report["settings"]["limited"], path
        for e in report["episodes"]:
            torques = np.load(path.parent / f"states/ep{e['episode']:03d}.npz")["torques"]
            requested, sent = torques[:, 0], torques[:, 1]
            assert np.abs(np.diff(sent, axis=0)).max() / DT < LIMIT + 0.1, path
            acts = (np.abs(requested - sent) > 1e-3).any(1).reshape(-1, SUBSTEPS)  # control step, update
            t = np.arange(len(acts))
            switch = (t >= 8 + delay) & ((t - delay) % 8 == 0)  # first action of a new chunk
            episodes.append({
                "method": "none" if delay == 0 else method, "delay": delay, "episode": e["episode"],
                "success": int(e["success"]), "steps": e["steps"], "stage": e["stage"],
                "init_sha1": e["init_state_sha1"],
                "limited_updates": int(acts.sum()),       # torque updates in which the limit acts
                "switches": int(switch.sum()),
                "limited_switches": int(acts[switch].any(1).sum()),
                "other_steps": int((~switch[1:]).sum()),  # without the first step of the episode
                "limited_other_steps": int(acts[1:][~switch[1:]].any(1).sum()),
                "max_gap_nm": round(float(np.abs(requested - sent).max()), 1)})
    episodes.sort(key=lambda e: e["episode"])
    assert [e["episode"] for e in episodes] == list(range(50)), (method, delay)
    rows += episodes

with OUT.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(OUT.name, len(rows), "rows")
