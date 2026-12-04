"""Re-classify saved Square episodes offline: stage, cause tags and facts (D14, #14).

Input:  one or more SEED:DIR pairs. DIR is searched recursively for epNNN.npz files, so it can
        be one BC-RNN states folder (jobs/eval_checkpoints.py --states_dir) or a phase-2 tree
        ($HPCWORK/franka-il/runs/square_eval_phase2/seed0, written by jobs/eval_square_policy.py:
        <checkpoint>/<block>/states/epNNN.npz; the first sub-folder names the checkpoint).
Output: a CSV with one row per episode (facts, threading and release facts, stage, cause tags
        at the last and the first release near the peg); stage and tag counts per checkpoint;
        with --human, a cross-table against results/square_failure_modes.csv; with --gallery, a
        Markdown review page that embeds the existing agentview GIFs (s<seed>_epNN.gif) of the
        gallery folder (BC-RNN only).

Run in the accepted container:
    apptainer exec --cleanenv --env PYTHONPATH=$PWD/src --bind $HPCWORK $SIF python3 \
        jobs/classify_failures.py --dataset <low_dim_v15.hdf5> --out <rows.csv> SEED:DIR ... \
        [--human results/square_failure_modes.csv] [--gallery <clips dir>/gallery_two_level.md]
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from franka_il.failure_modes import (
    CAUSES, STAGES, THRESHOLDS_PATH, classify_states, load_thresholds,
)
from franka_il.rollout import build_square_env, load_episode

RELEASE = ("step", "xy", "height", "above_peg_top", "yaw_err_deg", "tilt_deg")
FIRST_TAGS = ("first_high_release", "first_misaligned_release", "first_misaligned_by")
SHORT = {"no_release": "no_release", "high_release": "high", "misaligned_release": "misaligned",
         "slip": "slip", "off_handle_grasp": "off_handle"}
STAGE_NOTE = {
    "grasp": "nut never held nor carried",
    "transport": "held or carried, lost away from the peg",
    "place": "released near the peg, peg never through the hole (sustained)",
    "insert": "peg through the hole for ≥ 11 steps at some time, not success",
}


def flatten(facts):
    row = {}
    for key, value in facts.items():
        if key.endswith("release_near_peg"):
            for sub in RELEASE:
                row[f"{key}.{sub}"] = (value or {}).get(sub)
        else:
            row[key] = value
    return row


def episode_files(directory):
    """(checkpoint, block, path) for every saved episode under directory.

    Phase-2 layout <checkpoint>/<block>/states/epNNN.npz; BC-RNN layout <checkpoint>/epNNN.npz.
    """
    for path in sorted(Path(directory).rglob("ep*.npz")):
        if path.parent.name == "states":
            yield path.parent.parent.parent.name, path.parent.parent.name, path
        else:
            yield path.parent.name, "", path


def tags_text(row, prefix=""):
    names = [c for c in CAUSES if row.get(prefix + c) is True]
    return ", ".join(SHORT[c] + (f"({row[prefix + 'misaligned_by']})" if c == "misaligned_release" else "")
                     for c in names) or "–"


def summary(rows):
    failures = [r for r in rows if r["stage"] != "success"]
    for checkpoint in sorted({r["checkpoint"] for r in rows}):
        group = [r for r in rows if r["checkpoint"] == checkpoint]
        fails = [r for r in failures if r["checkpoint"] == checkpoint]
        print(f"\n[{checkpoint or 'all'}] {len(group)} episodes; stages:",
              {s: sum(r["stage"] == s for r in group) for s in STAGES})
        print("  tags at last release (True/applicable):",
              {c: f"{sum(r[c] is True for r in fails)}/{sum(r[c] is not None for r in fails)}" for c in CAUSES})
        print("  tags at first release:",
              {c: f"{sum(r['first_' + c] is True for r in fails)}/{sum(r['first_' + c] is not None for r in fails)}"
               for c in ("high_release", "misaligned_release")})
        print("  combinations (last):", dict(Counter(
            " + ".join(SHORT[c] for c in CAUSES if r[c]) or "no tag" for r in fails)))


def cm(value):
    return f"{100 * float(value):.1f} cm"


def gallery(rows, human, path):
    """Markdown review page in the layout of the earlier gallery_two_level.md."""
    thresholds = {k: v["value"] for k, v in json.loads(THRESHOLDS_PATH.read_text())["thresholds"].items()}
    folder = path.parent

    def mark(value, limit):
        return " **⚠**" if abs(float(value)) > limit else ""

    def caption(r):
        key = (r["seed"], r["episode"])
        lines = [f"<b>seed {r['seed']} · ep {r['episode']}</b>", f"tags (last release): {tags_text(r)}"]
        if r["n_releases_near_peg"] > 1:
            lines.append(f"tags (first release): {tags_text(r, 'first_')}")
        if r["last_release_near_peg.step"] is not None:
            for which in ("first", "last") if r["n_releases_near_peg"] > 1 else ("last",):
                p = f"{which}_release_near_peg."
                lines.append(f"{which} release step {r[p + 'step']} (≈ {r[p + 'step'] / 40:.1f} s in GIF): "
                             f"h {cm(r[p + 'height'])}{mark(r[p + 'height'], thresholds['release_height_max'])}"
                             f" · xy {100 * r[p + 'xy']:.2f} cm{mark(r[p + 'xy'], thresholds['release_xy_max'])}"
                             f" · yaw {r[p + 'yaw_err_deg']}°{mark(r[p + 'yaw_err_deg'], thresholds['release_abs_yaw_max'])}"
                             f" · tilt {r[p + 'tilt_deg']}°{mark(r[p + 'tilt_deg'], thresholds['release_tilt_max'])}")
        if r["stage"] in ("grasp", "transport") and r["last_loss_step"] is not None:
            lines.append(f"nut lost at step {r['last_loss_step']} (≈ {r['last_loss_step'] / 40:.1f} s in GIF); "
                         f"gripper closed: {r['gripper_closed_at_loss']}")
        if r["ever_threaded"]:
            lines.append(f"threaded steps {r['first_threaded_step']}–{r['last_threaded_step']} "
                         f"(≈ {r['first_threaded_step'] / 40:.1f}–{r['last_threaded_step'] / 40:.1f} s), "
                         f"longest run {r['longest_threaded_run']}, lowest {cm(r['min_nut_z_while_threaded'])}"
                         f"{', seated' if r['ever_seated'] else ''}"
                         f"{', later pulled off' if r['unthreaded_after_threading'] else ', threaded at the end'}")
        elif r["longest_threaded_run"]:
            lines.append(f"threaded only {r['longest_threaded_run']} steps (< 11)")
        lines.append(f"max nut height {cm(r['max_nut_z'])}")
        old = human.get(key)
        if old:
            lines.append(f'<span style="color:grey">old: {old}</span>')
        gif = f"s{r['seed']}_ep{r['episode']:02d}.gif"
        img = f'<img src="{gif}" width="300">' if (folder / gif).exists() else "(no clip)"
        return (f'<td align="center" valign="top" width="320">{img}<br><sub>'
                + "<br>".join(lines) + "</sub></td>")

    out = [
        "# Square BC-RNN epoch 1100 failures — two-level scheme (D14 draft)\n",
        "Local review only (not in Git). Same agentview GIFs as before (2x speed: GIF time ≈ step / 40 s), "
        "grouped by the automatic labels in `results/square_failure_auto_epoch1100.csv` "
        "(`jobs/classify_failures.py`). Old by-eye label shown in grey.\n",
        "**Stage** = furthest stage reached (exclusive). **Tags** = cause at the last release near the peg "
        "(may co-occur); when there were several releases the tags at the first release are shown too. "
        "⚠ = beyond the demo 95th percentile.\n",
        "| Release threshold (demo p95) | Value |", "|---|---|",
        f"| height of nut centre above table | {cm(thresholds['release_height_max'])} (peg top 13 cm) |",
        f"| xy offset to peg axis | {100 * thresholds['release_xy_max']:.2f} cm |",
        f"| yaw error mod 90° | {thresholds['release_abs_yaw_max']:.1f}° |",
        f"| tilt | {thresholds['release_tilt_max']:.1f}° |\n",
        '<img src="success_s0_ep00.gif" width="300"><br><b>reference success · seed 0 · ep 0</b>\n',
    ]
    failures = [r for r in rows if r["stage"] != "success"]
    for stage in STAGES[1:]:
        group = [r for r in failures if r["stage"] == stage]
        out.append(f"## Stage `{stage}` — {len(group)}  ·  {STAGE_NOTE[stage]}\n")
        combos = Counter(" + ".join(SHORT[c] for c in CAUSES if r[c]) or "no tag" for r in group)
        for combo, n in sorted(combos.items(), key=lambda kv: (-kv[1], kv[0])):
            members = [r for r in group if (" + ".join(SHORT[c] for c in CAUSES if r[c]) or "no tag") == combo]
            out.append(f"### {combo} — {n}\n\n<table>")
            for i in range(0, len(members), 3):
                out.append("<tr>" + "".join(caption(r) for r in members[i:i + 3]) + "</tr>")
            out.append("</table>\n")
    path.write_text("\n".join(out))
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="SEED:DIR")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--human", type=Path)
    parser.add_argument("--gallery", type=Path)
    args = parser.parse_args()

    thresholds = load_thresholds()
    env = build_square_env(args.dataset, seed=0, rgb=False)
    rows = []
    for pair in args.runs:
        seed, directory = pair.split(":", 1)
        for checkpoint, block, path in episode_files(directory):
            episode = load_episode(path)
            facts = classify_states(env, episode["states"], thresholds, actions=episode["actions"])
            assert facts["success"] == episode["success"], path
            rows.append({"seed": int(seed), "checkpoint": checkpoint, "block": block,
                         "episode": int(path.stem[2:]), **flatten(facts)})
    first = ["seed", "checkpoint", "block", "episode", "stage", *CAUSES, "misaligned_by", *FIRST_TAGS]
    keys = first + sorted({k for r in rows for k in r} - set(first))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} episodes -> {args.out}")
    summary(rows)

    human = {}
    if args.human:
        with args.human.open(newline="") as f:
            human = {(int(h["seed"]), int(h["episode"])): f"{h['submode']} — {h['note']}" for h in csv.DictReader(f)}
        failures = [r for r in rows if r["stage"] != "success"]
        print("\nseed ep stage      last-release tags               first-release tags   human")
        for r in failures:
            print(f"{r['seed']:>4} {r['episode']:>2} {r['stage']:<10} {tags_text(r):<32} "
                  f"{tags_text(r, 'first_') if r['n_releases_near_peg'] > 1 else '(same)':<20} "
                  f"{human.get((r['seed'], r['episode']), '').split(' — ')[0]}")
        print("\nhuman submode       " + " ".join(f"{s:>9}" for s in STAGES[1:]))
        subs = {k: v.split(" — ")[0] for k, v in human.items()}
        for sub in sorted(set(subs.values())):
            counts = Counter(r["stage"] for r in failures if subs.get((r["seed"], r["episode"])) == sub)
            print(f"{sub:<19} " + " ".join(f"{counts[s]:>9}" for s in STAGES[1:]))
    if args.gallery:
        gallery(rows, human, args.gallery)


if __name__ == "__main__":
    main()
