"""Collect the phase-2 Square evaluations (ACT, DP delta, DP abs, DDIM) into one episode CSV.

Inputs
  EVAL_ROOT/seed{S}/<checkpoint>/<block>/eval.json   written by jobs/eval_square_policy.py;
      <checkpoint> is e.g. act-c08-100000, dp-160000, dp-160000-ddim10, dpabs-160000. Folders
      without eval.json (ddim_latency, dpabs-provenance) and *_partial folders are skipped.
  --labels CSV ...   failure labels from jobs/classify_failures.py (columns seed, checkpoint,
      episode, stage, success, cause tags). Every episode needs exactly one stage; a checkpoint
      labelled in two files must carry the same labels in both.
  --bcrnn CSV, --bcrnn-labels CSV   phase-1 BC-RNN episodes (results/square_eval_episodes.csv)
      and their labels (results/square_failure_auto_epoch1100.csv); the selected epoch 1100 is
      added as arm "bc-rnn" (state-only, D7) so that episodes can be paired by initial state.
  configs/square/phase2_eval_checkpoints{,_abs}.json   Hub commits; each eval.json commit must
      match its config entry.

Output
  results/square_phase2_episodes.csv, one row per (seed, checkpoint, episode).

Checks: 50 episodes per checkpoint, one stage label per episode, label success equals eval
success, and episode i of a seed starts from the same initial state (12-char SHA-1 of the full
simulator state) in every arm, BC-RNN included.

Rebuild (CLAIX, repo root, any Python 3 venv; reads $HPCWORK):
    python jobs/collect_phase2.py
Seed-1 ACT is included automatically once its eval.json files and
analysis/seed1/seed1_act_labels_v3.csv exist.
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HPC = Path(os.environ.get("HPCWORK", "."))
EVAL_ROOT = HPC / "franka-il/runs/square_eval_phase2"
DEFAULT_LABELS = ["analysis/seed0_labels_v3.csv", "analysis/dpabs/dpabs_labels_v3.csv",
                  "analysis/ddim/ddim_labels_v3.csv", "analysis/seed1/seed1_labels_v3.csv",
                  "analysis/seed1/seed1_act_labels_v3.csv"]
CONFIGS = [REPO / "configs/square/phase2_eval_checkpoints.json",
           REPO / "configs/square/phase2_eval_checkpoints_abs.json"]
TAGS = ["no_release", "high_release", "misaligned_release", "slip", "off_handle_grasp"]
STAGES = {"success", "grasp", "transport", "place", "insert"}
N_EPISODES = 50
BCRNN_EPOCH = 1100
NAME = re.compile(r"^(act-c(?P<chunk>\d+)|dp|dpabs)-(?P<step>\d{6})(-ddim(?P<ddim>\d+))?$")
COLUMNS = ["seed", "arm", "method", "inputs", "action_mode", "chunk_size", "step", "sampler",
           "checkpoint", "hub_commit", "episode", "success", "steps", "seconds", "init_sha1",
           "stage", *TAGS]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    p.add_argument("--labels", nargs="*", type=Path, default=None,
                   help="label CSVs (default: the known files under EVAL_ROOT that exist)")
    p.add_argument("--bcrnn", type=Path, default=REPO / "results/square_eval_episodes.csv")
    p.add_argument("--bcrnn-labels", type=Path,
                   default=REPO / "results/square_failure_auto_epoch1100.csv")
    p.add_argument("--out", type=Path, default=REPO / "results/square_phase2_episodes.csv")
    return p.parse_args()


def flag(v):
    return int(v == "True")


def read_labels(paths):
    """(seed, checkpoint, episode) -> label dict; duplicates across files must agree."""
    labels, source = {}, {}
    for path in paths:
        with path.open() as fh:
            for r in csv.DictReader(fh):
                key = (int(r["seed"]), r["checkpoint"], int(r["episode"]))
                lab = {"stage": r["stage"], "success": r["success"] == "True",
                       **{t: flag(r.get(t, "")) for t in TAGS}}
                assert lab["stage"] in STAGES, (path, key, lab["stage"])
                if key in labels:
                    assert labels[key] == lab, f"{key}: {source[key]} and {path.name} disagree"
                labels[key], source[key] = lab, path.name
    return labels


def tags_of(lab):
    """Stage and cause tags of a label (its success flag is only used for the cross-check)."""
    return {k: v for k, v in lab.items() if k != "success"}


def hub_commits():
    out = {}
    for cfg in CONFIGS:
        for c in json.loads(cfg.read_text())["checkpoints"]:
            out[c["name"]] = c["commit"]
    return out


def phase2_rows(root, labels, commits):
    rows = []
    for seed_dir in sorted(root.glob("seed*")):
        seed = int(seed_dir.name[4:])
        for ck_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
            m = NAME.match(ck_dir.name)
            files = sorted(ck_dir.glob("*/eval.json"))
            if m is None or not files:      # ddim_latency, dpabs-provenance, *_partial, pending
                print(f"skip {seed_dir.name}/{ck_dir.name} ({len(files)} eval.json)")
                continue
            name = ck_dir.name
            if (seed, name, 0) not in labels:
                print(f"skip {seed_dir.name}/{name}: no labels yet")
                continue
            group = m.group(1)
            base = name.split("-ddim")[0]
            episodes = []
            for f in files:
                rep = json.loads(f.read_text())
                s, ck = rep["settings"], rep["checkpoint"]
                assert s["seed"] == seed and s["horizon"] == 400 and s["n_action_steps"] == 8, f
                assert ck["commit"] == commits[base], (f, ck["commit"])
                assert rep.get("paired_with_phase1"), f
                sampler = s["sampler"] or ""
                if m.group("ddim"):
                    assert sampler == f"DDIM {m.group('ddim')}", (f, sampler)
                episodes += [(e, sampler) for e in rep["episodes"]]
            eps = sorted(e["episode"] for e, _ in episodes)
            assert eps == list(range(N_EPISODES)), f"{seed_dir.name}/{name}: episodes {eps}"
            for e, sampler in episodes:
                lab = labels[(seed, name, e["episode"])]
                assert lab["success"] == e["success"], (seed, name, e["episode"])
                rows.append({
                    "seed": seed,
                    "arm": {"dp": "dp-delta", "dpabs": "dp-abs"}.get(group, group),
                    "method": "ACT" if group.startswith("act") else "DP",
                    "inputs": "rgb+proprio",
                    "action_mode": "absolute" if group == "dpabs" else "delta",
                    "chunk_size": m.group("chunk").lstrip("0") if m.group("chunk") else "",
                    "step": int(m.group("step")),
                    "sampler": sampler,
                    "checkpoint": name,
                    "hub_commit": commits[base][:8],
                    "episode": e["episode"],
                    "success": int(e["success"]),
                    "steps": e["steps"],
                    "seconds": e["seconds"],
                    "init_sha1": e["init_state_sha1"][:12],
                    **tags_of(lab)})
    return rows


def bcrnn_rows(path, label_path):
    labels = read_labels([label_path])
    rows = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            if int(r["epoch"]) != BCRNN_EPOCH:
                continue
            seed, ep = int(r["seed"]), int(r["episode"])
            lab = labels[(seed, f"model_epoch_{BCRNN_EPOCH}", ep)]
            assert lab["success"] == bool(int(r["success"])), (seed, ep)
            rows.append({"seed": seed, "arm": "bc-rnn", "method": "BC-RNN", "inputs": "state-only",
                         "action_mode": "delta", "chunk_size": "", "step": BCRNN_EPOCH,
                         "sampler": "", "checkpoint": f"bc-rnn-epoch{BCRNN_EPOCH}",
                         "hub_commit": "", "episode": ep, "success": int(r["success"]),
                         "steps": int(r["steps"]), "seconds": "", "init_sha1": r["init_sha1"][:12],
                         **tags_of(lab)})
    return rows


def main():
    a = parse_args()
    label_paths = a.labels if a.labels is not None else [
        a.eval_root / p for p in DEFAULT_LABELS if (a.eval_root / p).exists()]
    print("labels:", [str(p.relative_to(a.eval_root)) if p.is_relative_to(a.eval_root) else str(p)
                      for p in label_paths])
    rows = phase2_rows(a.eval_root, read_labels(label_paths), hub_commits())
    rows += bcrnn_rows(a.bcrnn, a.bcrnn_labels)

    per_ck = Counter((r["seed"], r["checkpoint"]) for r in rows)
    assert set(per_ck.values()) == {N_EPISODES}, per_ck
    starts = defaultdict(set)
    for r in rows:
        starts[(r["seed"], r["episode"])].add(r["init_sha1"])
    bad = {k: v for k, v in starts.items() if len(v) != 1}
    assert not bad, f"initial states differ across arms: {bad}"

    rows.sort(key=lambda r: (r["seed"], r["arm"], r["checkpoint"], r["episode"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out.relative_to(REPO) if a.out.is_relative_to(REPO) else a.out}")
    for (seed, ck), n in sorted(per_ck.items()):
        k = sum(r["success"] for r in rows if r["seed"] == seed and r["checkpoint"] == ck)
        print(f"  seed {seed}  {ck:20s} {k:2d}/{n}")


if __name__ == "__main__":
    main()
