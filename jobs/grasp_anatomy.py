"""Per-episode grasp-approach facts for Square (exploratory, #22): what happens before the first
lift? Tests the user's hypothesis that a failed grasp means the policy has not learned (1) to take
the nut by its handle and (2) to lift it before moving towards the peg.

For every saved episode (and the 200 demos as reference) the saved MuJoCo states are replayed
with the classifier's own trace (franka_il.failure_modes.trace_states) plus the distance from the
end-effector site to the nut's handle site. Facts from settle_steps on, one row per episode:

  min_eef_handle, min_eef_handle_step   closest approach of the end effector to the handle (m)
  first_close_step, n_close_cmds        executed gripper command > 0 ("close")
  eef_handle_at_first_close             distance to the handle when the gripper first closes (m)
  n_close_onsets                        open -> close switches (re-grasp attempts)
  contact_steps, two_pad_steps          any gripper geom / both finger pads touch the nut
  first_two_pad_step                    first step with both pads on the nut
  lifted_steps, max_nut_z               nut body above lift_height (the classifier's lift)
  max_drag_xy                           largest horizontal nut displacement from its start while it is
                                        touched but not lifted (pushing or dragging on the table, m)

No stage or threshold is defined here; sub-types are decided in notebooks/06_pi0_results.ipynb.
Run in the accepted image (CPU only):
    python3 jobs/grasp_anatomy.py --dataset <low_dim_v15.hdf5> --out <rows.csv> \
        --demos SEED:CHECKPOINT:DIR ...
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import h5py
import numpy as np

from franka_il.failure_modes import load_thresholds, trace_states
from franka_il.rollout import build_square_env, load_episode


def handle_distance(env, states):
    rs = env.env
    sim = rs.sim
    handle = sim.model.site_name2id(rs.nuts[rs.nut_id].important_sites["handle"])
    eef = rs.robots[0].eef_site_id["right"]
    out = []
    for state in states:
        sim.set_state_from_flattened(state)
        sim.forward()
        out.append(np.linalg.norm(sim.data.site_xpos[eef] - sim.data.site_xpos[handle]))
    return np.asarray(out)


def nut_xy(env, states):
    rs = env.env
    sim = rs.sim
    body = sim.model.body_name2id(rs.nuts[rs.nut_id].root_body)
    out = []
    for state in states:
        sim.set_state_from_flattened(state)
        sim.forward()
        out.append(np.array(sim.data.body_xpos[body][:2]))
    return np.asarray(out)


def facts(env, states, actions, th):
    s0 = int(th["settle_steps"])
    tr = trace_states(env, states)
    dh = handle_distance(env, states)
    xy = nut_xy(env, states)
    close = np.asarray(actions)[:, 6] > 0                     # executed command at step t
    lifted = tr["nut_z"] > th["lift_height"]
    contact, two_pad = tr["contact"].astype(bool), tr["grasp"].astype(bool)
    t = np.arange(len(states))
    live = t >= s0
    closes = np.flatnonzero(close & (np.arange(len(close)) >= s0))
    first_close = int(closes[0]) if len(closes) else None
    drag = np.linalg.norm(xy - xy[s0], axis=1)[live & contact & ~lifted]
    two = np.flatnonzero(two_pad & live)
    i_min = s0 + int(np.argmin(dh[s0:]))
    return {"min_eef_handle": round(float(dh[i_min]), 4), "min_eef_handle_step": i_min,
            "first_close_step": first_close, "n_close_cmds": int(close[s0:].sum()),
            "eef_handle_at_first_close": None if first_close is None else round(float(dh[first_close]), 4),
            "n_close_onsets": int(np.sum(close[s0 + 1:] & ~close[s0:-1])),
            "contact_steps": int((contact & live).sum()), "two_pad_steps": len(two),
            "first_two_pad_step": int(two[0]) if len(two) else None,
            "lifted_steps": int((lifted & live).sum()), "max_nut_z": round(float(tr["nut_z"].max()), 4),
            "max_drag_xy": round(float(drag.max()), 4) if len(drag) else 0.0,
            "steps": len(actions)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, help="SEED:CHECKPOINT:DIR with */eval.json")
    a = p.parse_args()
    th = load_thresholds()
    env = build_square_env(a.dataset, 0, rgb=False)
    rows = []
    with h5py.File(a.dataset, "r") as f:
        for name in sorted(f["data"], key=lambda k: int(k.split("_")[1])):
            d = f["data"][name]
            rows.append({"seed": "", "checkpoint": "demo", "episode": int(name.split("_")[1]),
                         "stage": "success", **facts(env, d["states"][()], d["actions"][()], th)})
    print("demos", len(rows), flush=True)
    for spec in a.runs:
        seed, ck, directory = spec.split(":", 2)
        n = 0
        for ev in sorted(glob.glob(f"{directory}/*/eval.json")):
            for e in json.load(open(ev))["episodes"]:
                rec = load_episode(Path(ev).parent / "states" / f"ep{e['episode']:03d}.npz")
                rows.append({"seed": int(seed), "checkpoint": ck, "episode": e["episode"],
                             "stage": e["stage"], **facts(env, rec["states"], rec["actions"], th)})
                n += 1
        print(seed, ck, n, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", len(rows), "rows to", a.out)


if __name__ == "__main__":
    main()
