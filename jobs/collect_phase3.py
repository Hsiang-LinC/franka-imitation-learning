"""Collect the phase-3 pi0 + LoRA Square evaluations and training losses into small result files.

Inputs
  EVAL_ROOT/seed{S}/pi0abs-<step>[-eulerN]/<block>/eval.json   written by jobs/eval_square_policy.py
      (group pi0abs; -eulerN runs use N Euler steps instead of the default 10, FLOW=N, D16); stage and cause tags come from the frozen classifier inside the evaluator
      (configs/square/failure_thresholds.json, the #33 version also used for the phase-2 v3 labels).
  configs/square/phase3_pi0_eval_checkpoints.json      Hub commit and adapter sha256 per checkpoint.
  results/square_phase2_episodes.csv                   initial-state hashes of the other arms.
  --trackio-db   Trackio SQLite of the training run (optional; writes the loss curve).

Outputs
  results/square_phase3_episodes.csv  one row per (seed, checkpoint, sampler, episode), phase-2 columns.
  results/pi0_lora_losses.csv         step, train_loss, eval_loss (held-out demos, every 500 steps).

Checks: 50 episodes per checkpoint and sampler, commit and adapter hash match the config, horizon 400 and 8
executed steps, and episode i of a seed starts from the same initial state as every phase-2 arm.

Rebuild (CLAIX, repo root, any Python 3; reads $HPCWORK):
    python jobs/collect_phase3.py --trackio-db <run>/trackio/franka-square-pi0.db
"""
import argparse
import csv
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HPC = Path(os.environ.get("HPCWORK", "."))
EVAL_ROOT = HPC / "franka-il/runs/square_eval_phase3"
CONFIG = REPO / "configs/square/phase3_pi0_eval_checkpoints.json"
PHASE2 = REPO / "results/square_phase2_episodes.csv"
TAGS = ["no_release", "high_release", "misaligned_release", "slip", "off_handle_grasp"]
N_EPISODES = 50
COLUMNS = ["seed", "arm", "method", "inputs", "action_mode", "chunk_size", "step", "sampler",
           "checkpoint", "hub_commit", "episode", "success", "steps", "seconds", "init_sha1",
           "stage", *TAGS]


def episode_rows(root):
    pinned = {c["name"]: c for c in json.loads(CONFIG.read_text())["checkpoints"]}
    rows = []
    for f in sorted(root.glob("seed*/pi0abs-*/*/eval.json")):
        rep = json.loads(f.read_text())
        s, ck = rep["settings"], rep["checkpoint"]
        pin = pinned[ck["name"]]
        assert ck["commit"] == pin["commit"] and ck["adapter_sha256"] == pin["adapter_sha256"], f
        assert s["horizon"] == 400 and s["n_action_steps"] == 8 and s["action_mode"] == "absolute", f
        assert rep["paired_with_phase1"], f
        for e in rep["episodes"]:
            rows.append({"seed": s["seed"], "arm": "pi0-abs", "method": "pi0+LoRA",
                         "inputs": "rgb+proprio", "action_mode": "absolute", "chunk_size": 50,
                         "step": int(ck["name"].split("-")[1]), "sampler": s["sampler"] or "Euler 10",
                         "checkpoint": ck["name"], "hub_commit": ck["commit"][:8],
                         "episode": e["episode"], "success": int(e["success"]),
                         "steps": e["steps"], "seconds": e["seconds"],
                         "init_sha1": e["init_state_sha1"][:12], "stage": e["stage"],
                         **{t: int(bool(e[t])) for t in TAGS}})
    return rows


def check(rows):
    per_ck = Counter((r["seed"], r["checkpoint"], r["sampler"]) for r in rows)
    assert set(per_ck.values()) == {N_EPISODES}, per_ck
    for key in per_ck:
        eps = sorted(r["episode"] for r in rows if (r["seed"], r["checkpoint"], r["sampler"]) == key)
        assert eps == list(range(N_EPISODES)), key
    with PHASE2.open() as fh:
        ref = {(int(r["seed"]), int(r["episode"])): r["init_sha1"] for r in csv.DictReader(fh)}
    bad = [(r["seed"], r["checkpoint"], r["episode"]) for r in rows
           if ref[(r["seed"], r["episode"])] != r["init_sha1"]]
    assert not bad, f"initial states differ from phase 2: {bad[:5]}"
    assert all((r["stage"] == "success") == bool(r["success"]) for r in rows)
    return per_ck


def loss_rows(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    runs = con.execute("select distinct run_name from metrics").fetchall()
    assert len(runs) == 1, runs
    out = {}
    for step, blob in con.execute("select step, metrics from metrics order by step"):
        m = json.loads(blob)
        row = out.setdefault(step, {"step": step, "train_loss": "", "eval_loss": ""})
        if "train/loss" in m:
            row["train_loss"] = round(m["train/loss"], 5)
        if "eval/eval_loss" in m:
            row["eval_loss"] = round(m["eval/eval_loss"], 5)
    return runs[0][0], list(out.values())


def write(path, rows, columns):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path.relative_to(REPO)}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    p.add_argument("--trackio-db", type=Path)
    p.add_argument("--out", type=Path, default=REPO / "results/square_phase3_episodes.csv")
    p.add_argument("--losses", type=Path, default=REPO / "results/pi0_lora_losses.csv")
    a = p.parse_args()

    rows = sorted(episode_rows(a.eval_root), key=lambda r: (r["seed"], r["step"], -int(r["sampler"].split()[1]), r["episode"]))
    per_ck = check(rows)
    write(a.out, rows, COLUMNS)
    for key, n in per_ck.items():
        k = sum(r["success"] for r in rows if (r["seed"], r["checkpoint"], r["sampler"]) == key)
        print(f"  seed {key[0]}  {key[1]}  {key[2]:8s}  {k:2d}/{n}")
    if a.trackio_db:
        run, losses = loss_rows(a.trackio_db)
        print("trackio run", run)
        write(a.losses, losses, ["step", "train_loss", "eval_loss"])


if __name__ == "__main__":
    main()
