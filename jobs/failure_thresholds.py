"""Derive the Square failure-mode thresholds from the ph train demos (D14, #14).

Question it answers: which nut heights, hold durations and distances separate "held",
"resting", "on the peg" and "seated" in successful human demonstrations, so that
franka_il.failure_modes can label policy failures with thresholds fixed before evaluation.

Input:  the pinned Square low_dim_v15.hdf5 (demos store MuJoCo states; mask/train = 180 demos).
Output: configs/square/failure_thresholds.json: every threshold with its value, rule and the
        demo statistics it came from, the dataset sha256, and consistency checks on the demos.
        The carried rule (failure_modes.carried_mask; no new threshold) is also checked on the
        20 mask/valid demos, so the off_handle_grasp base rate covers all 200 demos.
Pass:   every check in "checks" holds (the script exits 1 otherwise).

Run in the accepted container (about 1 min on one CPU):
    apptainer exec --cleanenv --env PYTHONPATH=$PWD/src --bind $HPCWORK $SIF \
        python3 jobs/failure_thresholds.py --dataset $HPCWORK/franka-il/data/robomimic_v15/square/ph/low_dim_v15.hdf5
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np

from franka_il.failure_modes import (
    PEG_TOP_Z, TABLE_TOP_Z, THRESHOLDS_PATH, carried_mask, cause_tags, classify, episode_facts,
    held_mask, runs, state_flags, trace_states,
)
from franka_il.rollout import build_square_env

MANIFEST = Path(__file__).resolve().parents[1] / "results/data_manifest.json"
# Geometry from robosuite 1.5.1 square-nut.xml and pegs_arena.xml (peg1).
NUT_SIDE_HALF = 0.0105  # half-thickness of each side bar (x half-size of the +-0.03325 bars)
NUT_SIDE_OFFSET = 0.03325
NUT_OUTER_HALF = NUT_SIDE_OFFSET + NUT_SIDE_HALF  # 0.04375
NUT_HALF_THICKNESS = 0.01  # z half-size of every nut box
PEG_HALF_WIDTH = 0.016
SUCCESS_Z = 0.05  # NutAssembly.on_peg: nut body below table top + 0.05


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pct(values, qs=(0, 1, 5, 50, 95, 99, 100)):
    values = np.asarray(values, float)
    return {f"p{q}": round(float(np.percentile(values, q)), 4) for q in qs}


def demo_traces(env, dataset, split="train"):
    """Trace every demo of a split, including the state after its last action."""
    traces, actions_by_demo = {}, {}
    with h5py.File(dataset, "r") as f:
        names = sorted((k.decode() for k in f[f"mask/{split}"][:]), key=lambda k: int(k.split("_")[1]))
        for name in names:
            group = f[f"data/{name}"]
            states, actions = group["states"][:], group["actions"][:]
            # Demos store the state before each action; replay the last one for the end state.
            env.reset_to({"states": states[-1]})
            env.step(actions[-1])
            final = env.env.sim.get_state().flatten()
            traces[name] = trace_states(env, np.concatenate([states, final[None]]))
            actions_by_demo[name] = actions
    return traces, actions_by_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=THRESHOLDS_PATH)
    args = parser.parse_args()

    digest = sha256(args.dataset)
    expected = json.loads(MANIFEST.read_text())["tasks"]["square"]
    if digest != expected["sha256"]:
        raise SystemExit(f"dataset sha256 {digest} differs from the manifest")
    env = build_square_env(args.dataset, seed=0, rgb=False)
    traces, demo_actions = demo_traces(env, args.dataset)
    tr = list(traces.values())

    # 1. Settling: the nut spawns 5 cm above the table and drops onto it.
    settle = [int(np.argmax(t["nut_low_z"] <= 0.001)) for t in tr]
    settle_steps = max(settle)
    # 2. Resting on the table: from settling until the first finger-pad contact.
    first_contact = [int(np.flatnonzero(t["grasp"])[0]) for t in tr]
    rest_z = np.concatenate([t["nut_z"][settle_steps:c] for t, c in zip(tr, first_contact)])
    rest_low = np.concatenate([t["nut_low_z"][settle_steps:c] for t, c in zip(tr, first_contact)])
    lift_height = float(rest_z.max()) + NUT_HALF_THICKNESS
    support_low_z = float(rest_low.max()) + NUT_HALF_THICKNESS
    # 3. Holding: contact while above lift_height; the longest such run in each demo.
    raw_held = [t["grasp"] & (t["nut_z"] > lift_height) for t in tr]
    longest = [max(b - a for a, b in runs(h)) for h in raw_held]
    min_hold_steps = math.floor(min(longest) / 3)

    thresholds = {
        "settle_steps": {
            "value": settle_steps,
            "rule": "latest step at which the nut's lowest corner first touches the table "
                    "(<= 1 mm) after spawning; holds are not counted before it",
            "stats": {"settle_step": pct(settle)},
        },
        "lift_height": {
            "value": round(lift_height, 4),
            "rule": "max nut-body height above the table while resting (settle_steps until "
                    "first finger contact, all demos) + nut half-thickness 0.01 m",
            "stats": {"rest_nut_z": pct(rest_z), "n_rest_steps": int(rest_z.size)},
        },
        "min_hold_steps": {
            "value": min_hold_steps,
            "rule": "floor(1/3 of the shortest longest-hold run over demos): a carry lasts at "
                    "least that long in every demo; shorter lifts count as a failed grasp",
            "stats": {"longest_hold_run": pct(longest)},
        },
        "support_low_z": {
            "value": round(support_low_z, 4),
            "rule": "max height of the nut's lowest corner while resting on the table + 0.01 m; "
                    "above it the nut is held up by something other than the table",
            "stats": {"rest_nut_low_z": pct(rest_low)},
        },
        "hole_half_width": {
            "value": NUT_SIDE_OFFSET - NUT_SIDE_HALF,
            "rule": "geometry: inner half-width of the nut's square hole (square-nut.xml); "
                    "the peg axis must cross the nut mid-plane inside it to count as threaded",
        },
        "nut_half_thickness": {
            "value": NUT_HALF_THICKNESS,
            "rule": "geometry: the peg top must be above the nut's top face (nut frame) to "
                    "count as threaded; otherwise the nut rests on or hooks over the peg top",
        },
        "peg_xy_near": {
            "value": round(NUT_OUTER_HALF + PEG_HALF_WIDTH, 5),
            "rule": "geometry: nut outer half-width 0.04375 + peg half-width 0.016; beyond it "
                    "the nut cannot be supported by the peg top",
        },
        "seated_z": {
            "value": SUCCESS_Z,
            "rule": "robosuite NutAssembly.on_peg height bound (table top + 0.05 m); a threaded "
                    "nut at or below it is seated",
        },
    }
    values = {name: float(entry["value"]) for name, entry in thresholds.items()}
    # 4. Deliberate open vs slip: lag between the first open command near the last release and
    #    the step the fingers lose the lifted nut (negative = the command came first).
    lags = []
    for name, t in traces.items():
        hold_ends = [stop - 1 for _, stop in runs(held_mask(t, values)) if stop < len(t["nut_z"])]
        loss = hold_ends[-1]
        opens = np.flatnonzero(demo_actions[name][:, -1] <= 0)
        lags.append(int(opens[opens >= loss - 20][0] - loss))
    lead, lag = -min(lags), max(lags)
    for name, value, rule in (
        ("slip_open_before", lead + 4,
         "slip window: longest demo lead of the open command before the contact loss + 4 steps"),
        ("slip_open_after", lag + 1,
         "slip window: longest demo lag of the open command after the contact loss + 1 step"),
    ):
        thresholds[name] = {"value": value, "rule": rule, "stats": {"open_minus_loss_steps": pct(lags)}}
        values[name] = float(value)

    held_z = np.concatenate([t["nut_z"][t["grasp"] & (t["nut_z"] > lift_height)] for t in tr])
    eef_while_held = np.concatenate([t["eef_nut"][t["grasp"] & (t["nut_z"] > lift_height)] for t in tr])
    facts = [episode_facts(t, values, demo_actions[name]) for name, t in traces.items()]
    end_flags = [state_flags(t, len(t["nut_z"]) - 1, values) for t in tr]
    stats = {
        "nut_z_while_held": pct(held_z),
        "max_nut_z_per_demo": pct([t["nut_z"].max() for t in tr]),
        "eef_to_nut_while_held": pct(eef_while_held),
        "end_peg_xy": pct([t["peg_xy"][-1] for t in tr]),
        "end_nut_z": pct([t["nut_z"][-1] for t in tr]),
        "end_nut_low_z": pct([t["nut_low_z"][-1] for t in tr]),
        "end_tilt_deg": pct([t["tilt_deg"][-1] for t in tr]),
        "end_peg_top_w": pct([t["peg_top"][-1][2] for t in tr]),
        "end_axis_uv_max_abs": pct([np.abs(t["axis_uv"][-1]).max() for t in tr]),
    }
    # Nut pose relative to the peg when the gripper lets go near the peg (D14 addition):
    # a rollout's release can be compared with these demo percentiles.
    last = [f["last_release_near_peg"] for f in facts if f["last_release_near_peg"]]
    first = [f["first_release_near_peg"] for f in facts if f["n_releases_near_peg"] > 1]

    def offsets(rows):
        if not rows:
            return {"n": 0}
        out = {"n": len(rows)}
        for key in ("xy", "height", "above_peg_top", "tilt_deg"):
            out[key] = pct([r[key] for r in rows])
        out["abs_yaw_err_deg"] = pct([abs(r["yaw_err_deg"]) for r in rows])
        return out

    stats["release_near_peg"] = {
        "definition": "last held step of a hold that ends with the nut centre within "
                      "peg_xy_near of the peg axis; height = nut centre above the table top "
                      "(the visible peg base); yaw error modulo 90 deg in [-45, 45)",
        "last": offsets(last),
        "first_if_different": offsets(first),
    }
    # Level-2 cause thresholds: demo 95th percentile of the same quantity at the last release
    # near the peg; about 5% of demo releases exceed each one by construction.
    def p95(values):
        return round(float(np.percentile(np.asarray(values, float), 95)), 4)

    cause_thresholds = {
        "release_height_max": (p95([r["height"] for r in last]),
                               "high_release: demo p95 of nut-centre height above the table at "
                               "the last release near the peg"),
        "release_xy_max": (p95([r["xy"] for r in last]),
                           "misaligned_release (xy): demo p95 of the nut-peg xy offset at that release"),
        "release_abs_yaw_max": (p95([abs(r["yaw_err_deg"]) for r in last]),
                                "misaligned_release (yaw): demo p95 of |yaw error mod 90| (deg)"),
        "release_tilt_max": (p95([r["tilt_deg"] for r in last]),
                             "misaligned_release (tilt): demo p95 of nut tilt (deg)"),
        "eef_on_nut": (round(math.atanh(0.4) / 10, 4),
                       "no_release: robosuite _check_success() fails while the end effector is "
                       "within this distance of the nut (1 - tanh(10 d) >= 0.6)"),
    }
    for name, (value, rule) in cause_thresholds.items():
        thresholds[name] = {"value": value, "rule": rule}
        values[name] = float(value)
    demo_tags = [cause_tags(f, values, "place") for f in facts]
    closed = sum(bool(f["gripper_closed_at_loss"]) for f in facts)
    stats["demo_cause_tags_at_last_release"] = {
        "high_release": sum(bool(t["high_release"]) for t in demo_tags),
        "misaligned_release": sum(bool(t["misaligned_release"]) for t in demo_tags),
        "no_release": sum(bool(t["no_release"]) for t in demo_tags),
        "note": "demos tagged as if they had failed at the place stage; expected about 5% "
                "per release threshold; no_release is near 0 (it also fires when a gripper geom "
                "still touches a seated nut with the end effector out of reach)",
    }
    n = len(tr)
    end_success = sum(bool(t["success"][-1]) for t in tr)
    seated = sum(f["seated"] for f in end_flags)
    labelled_success = sum(classify(f, values)["stage"] == "success" for f in facts)
    every_demo_held = sum(f["held"] for f in facts)
    # Carried (any gripper contact while lifted and off the table): validated on all 200 demos.
    valid_traces, valid_actions = demo_traces(env, args.dataset, "valid")
    all_traces = {**traces, **valid_traces}
    all_facts = facts + [episode_facts(t, values, valid_actions[name]) for name, t in valid_traces.items()]
    n_all = len(all_traces)
    off_handle = [name for name, f in zip(all_traces, all_facts) if f["carried"] and not f["held"]]
    carry_without_hold = []  # demos with a carry run that contains no held step
    held_in_carry, held_total = 0, 0
    for name, t in all_traces.items():
        held, carried = held_mask(t, values), carried_mask(t, values)
        held_total += int(held.sum())
        held_in_carry += int((held & carried).sum())
        if any(not held[a:b].any() for a, b in runs(carried)):
            carry_without_hold.append(name)
    stats["carried"] = {
        "definition": "any gripper collision geom touches the nut while nut_z > lift_height, "
                      "nut_low_z > support_low_z and not threaded, for >= min_hold_steps steps after settle_steps "
                      "(no new threshold); all 200 demos (train + valid)",
        "n_demos": n_all,
        "carried_steps_per_demo": pct([f["carried_steps"] for f in all_facts]),
        "held_steps_per_demo": pct([f["held_steps"] for f in all_facts]),
        "held_steps_also_carried": round(held_in_carry / held_total, 4),
        "demos_with_a_carry_run_without_hold": carry_without_hold,
    }
    not_seated = [name for name, f in zip(traces, end_flags) if not f["seated"]]
    checks = {
        "end_state_success": {"value": f"{end_success}/{n}", "pass": end_success == n},
        "every_demo_held": {"value": f"{every_demo_held}/{n}", "pass": every_demo_held == n},
        "end_state_seated": {
            "value": f"{seated}/{n}", "pass": seated >= 0.98 * n,
            "rule": ">= 98% of successful demo end states are seated (threaded at success "
                    "height), i.e. none of them would read as a failure mode",
            "not_seated": not_seated,
        },
        "classified_success": {"value": f"{labelled_success}/{n}", "pass": labelled_success == n},
        "demo_release_is_deliberate_open": {
            "value": f"{n - closed}/{n}", "pass": closed == 0,
            "rule": "at every demo's last release an open command falls inside the slip window, "
                    "so a closed command around a loss (slip) separates slips from deliberate opens",
        },
        "every_demo_releases_near_peg": {"value": f"{len(last)}/{n}", "pass": len(last) == n},
        "every_demo_carried": {
            "value": f"{sum(f['carried'] for f in all_facts)}/{n_all}",
            "pass": all(f["carried"] for f in all_facts),
            "rule": "the carried rule recognises the handle grasp of every demo (train + valid)",
        },
        "no_demo_off_handle_grasp": {
            "value": f"{len(off_handle)}/{n_all}", "pass": not off_handle,
            "rule": "off_handle_grasp (carried, never held) base rate on all demos (train + valid) is 0",
            "demos": off_handle,
        },
        "lift_below_every_demo_max": {
            "value": round(min(t["nut_z"].max() for t in tr), 4),
            "pass": all(t["nut_z"].max() > lift_height for t in tr),
        },
    }
    report = {
        "purpose": "Frozen Square failure-mode thresholds for franka_il.failure_modes (D14, #14)",
        "dataset": {"file": expected["file"], "sha256": digest, "split": "mask/train",
                    "n_demos": n},
        "frame": {"table_top_z": TABLE_TOP_Z, "peg_top_z": PEG_TOP_Z,
                  "heights": "metres above the table top unless stated"},
        "thresholds": thresholds,
        "demo_stats": stats,
        "checks": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for name, entry in thresholds.items():
        print(f"{name:20s} {entry['value']}")
    for name, check in checks.items():
        print(f"check {name:28s} {check['value']}  {'pass' if check['pass'] else 'FAIL'}")
    return 0 if all(c["pass"] for c in checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
