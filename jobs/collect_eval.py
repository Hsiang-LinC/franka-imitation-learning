"""Collect per-episode rows from eval jobs' eval.json into one committed CSV.

Usage (from the repo root, any venv with Python 3):
    python jobs/collect_eval.py can results/can_eval_episodes.csv 0:5949705 1:5950799
Each SEED:JOB names one eval job under $HPCWORK/franka-il/runs/<task>_eval/<JOB>/eval.json,
or a job array (sbatch --array=... jobs/eval_cpu.sh), whose tasks wrote <JOB>_<i>/eval.json.
Failure-filming re-runs duplicate existing rows; leave them out.
Pairing: within a seed, episode i must start from the same initial state for every
checkpoint, also across jobs (each job only checks its own checkpoints).
"""
import csv
import json
import os
import sys
from pathlib import Path

task, out, *pairs = sys.argv[1:]
root = Path(os.environ["HPCWORK"]) / "franka-il/runs" / f"{task}_eval"
rows, reports = [], []
for pair in pairs:
    seed, job = map(int, pair.split(":"))
    single = root / str(job) / "eval.json"
    files = [single] if single.exists() else sorted(root.glob(f"{job}_*/eval.json"))
    assert files, f"no eval.json for job {job} under {root}"
    for f in files:
        report = json.loads(f.read_text())
        assert report["settings"]["seed"] == seed and report["paired"], (f, report["settings"])
        reports.append((seed, job, report))
for seed, job, report in reports:
    for r in report["results"]:
        for e in r["episodes"]:
            x, y, _ = e["object_init_pos"]
            rows.append({"seed": seed, "epoch": r["epoch"], "episode": e["episode"],
                         "success": int(e["success"]), "steps": e["steps"],
                         "obj_x": x, "obj_y": y, "init_sha1": e["init_state_sha1"],
                         "eval_job": job})
rows.sort(key=lambda d: (d["seed"], d["epoch"], d["episode"]))
keys = [(d["seed"], d["epoch"], d["episode"]) for d in rows]
assert len(keys) == len(set(keys)), "the same checkpoint and episode appears twice"
starts = {}
for d in rows:
    starts.setdefault((d["seed"], d["episode"]), set()).add(d["init_sha1"])
unpaired = sorted(k for k, v in starts.items() if len(v) > 1)
assert not unpaired, f"(seed, episode) with different initial states across checkpoints: {unpaired}"
Path(out).parent.mkdir(exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {out}")
