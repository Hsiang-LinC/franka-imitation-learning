"""Re-classify saved Square episodes offline: stage, cause tags and facts (D14, #14).

Input:  one or more SEED:DIR pairs; DIR holds epNNN.npz files from
        jobs/eval_checkpoints.py --states_dir (BC-RNN) or jobs/eval_square_policy.py (phase 2).
Output: a CSV with one row per episode (facts, release offsets, stage, cause tags); a summary
        of stage and cause-tag counts over the failures; with --human, a cross-table of the
        human submodes of results/square_failure_modes.csv against the automatic stage.

Run in the accepted container:
    apptainer exec --cleanenv --env PYTHONPATH=$PWD/src --bind $HPCWORK $SIF python3 \
        jobs/classify_failures.py --dataset <low_dim_v15.hdf5> --out <rows.csv> \
        0:<run>/states/model_epoch_1100 1:<run>/states/model_epoch_1100 \
        [--human results/square_failure_modes.csv]
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from franka_il.failure_modes import CAUSES, STAGES, classify_states, load_thresholds
from franka_il.rollout import build_square_env, load_episode

RELEASE = ("step", "xy", "height", "above_peg_top", "yaw_err_deg", "tilt_deg")


def flatten(facts):
    row = {}
    for key, value in facts.items():
        if key.endswith("release_near_peg"):
            for sub in RELEASE:
                row[f"{key}.{sub}"] = (value or {}).get(sub)
        else:
            row[key] = value
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="SEED:DIR")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--human", type=Path)
    args = parser.parse_args()

    thresholds = load_thresholds()
    env = build_square_env(args.dataset, seed=0, rgb=False)
    rows = []
    for pair in args.runs:
        seed, directory = pair.split(":", 1)
        for path in sorted(Path(directory).glob("ep*.npz")):
            episode = load_episode(path)
            facts = classify_states(env, episode["states"], thresholds, actions=episode["actions"])
            assert facts["success"] == episode["success"], path
            rows.append({"seed": int(seed), "episode": int(path.stem[2:]), **flatten(facts)})
    first = ["seed", "episode", "stage", *CAUSES, "misaligned_by"]
    keys = first + sorted({k for r in rows for k in r} - set(first))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    failures = [r for r in rows if r["stage"] != "success"]
    print(f"{len(rows)} episodes -> {args.out}")
    print("stages:", {s: sum(r["stage"] == s for r in rows) for s in STAGES})
    print("cause tags over failures (True / applicable):",
          {c: f"{sum(r[c] is True for r in failures)}/{sum(r[c] is not None for r in failures)}"
           for c in CAUSES})
    print("tag combinations:", dict(Counter(
        "+".join(c for c in CAUSES if r[c]) or "none" for r in failures)))
    print("misaligned by:", dict(Counter(r["misaligned_by"] for r in failures if r["misaligned_by"])))

    human = {}
    if args.human:
        with args.human.open(newline="") as f:
            human = {(int(h["seed"]), int(h["episode"])): h["submode"] for h in csv.DictReader(f)}
    print("\nseed ep stage      tags                                human              "
          "release: xy     height  yaw    tilt")
    for r in failures:
        tags = ",".join(c + (f"({r['misaligned_by']})" if c == "misaligned_release" else "")
                        for c in CAUSES if r[c]) or "-"
        rel = [r[f"last_release_near_peg.{k}"] for k in ("xy", "height", "yaw_err_deg", "tilt_deg")]
        rel = " ".join(f"{v:>7}" for v in rel) if rel[0] is not None else "   (no release near the peg)"
        print(f"{r['seed']:>4} {r['episode']:>2} {r['stage']:<10} {tags:<35} "
              f"{human.get((r['seed'], r['episode']), ''):<18} {rel}")
    if human:
        print("\nhuman submode       " + " ".join(f"{s:>9}" for s in STAGES[1:]))
        for sub in sorted(set(human.values())):
            counts = Counter(r["stage"] for r in failures if human.get((r["seed"], r["episode"])) == sub)
            print(f"{sub:<19} " + " ".join(f"{counts[s]:>9}" for s in STAGES[1:]))


if __name__ == "__main__":
    main()
