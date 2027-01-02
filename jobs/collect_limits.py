"""Collect the rollouts with interpolated targets and limited torque rates (#44), also with other
controller stiffness (#45).

results/square_limits_episodes.csv  one row per episode; the runs without limits are in
                                    results/square_latency_episodes.csv (#39).

    python3 jobs/collect_limits.py      (in the evaluation container; reads $HPCWORK/franka-il/runs)
"""
import csv
import json
import os
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(os.environ["HPCWORK"]) / "franka-il/runs/square_eval_phase3/seed0"
OUT = Path(__file__).resolve().parent.parent / "results/square_limits_episodes.csv"
SUBSTEPS, DT, LIMIT = 25, 0.002, 1000  # torque updates per control step, their period (s), Nm/s



def arm_positions(model_xml, states):
    """Gripper position at every saved state, from the joint positions."""
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
    positions = []
    for state in states:
        data.qpos[:] = state[1:1 + model.nq]
        mujoco.mj_kinematics(model, data)
        positions.append(data.site_xpos[site].copy())
    return np.array(positions)


rows = []
for method, delay, kp in (("async", 0, 150), ("async", 8, 150), ("rtc", 8, 150), ("async", 0, 75), ("async", 0, 300)):
    episodes = []
    for path in ROOT.glob(f"pi0abs-006000-{method}-d{delay}-limited{'' if kp == 150 else f'-kp{kp}'}/*/eval.json"):
        report = json.loads(path.read_text())
        assert report["paired_with_phase1"] and report["settings"]["limited"], path
        assert (report["settings"].get("kp") or 150) == kp, path
        for e in report["episodes"]:
            saved = np.load(path.parent / f"states/ep{e['episode']:03d}.npz")
            torques, actions = saved["torques"], saved["actions"]
            arm = arm_positions(saved["model"].item(), saved["states"])
            requested, sent = torques[:, 0], torques[:, 1]
            assert np.abs(np.diff(sent, axis=0)).max() / DT < LIMIT + 0.1, path
            acts = (np.abs(requested - sent) > 1e-3).any(1).reshape(-1, SUBSTEPS)  # control step, update
            t = np.arange(len(acts))
            switch = (t >= 8 + delay) & ((t - delay) % 8 == 0)  # first action of a new chunk
            episodes.append({
                "method": "none" if delay == 0 else method, "delay": delay, "kp": kp, "episode": e["episode"],
                "success": int(e["success"]), "steps": e["steps"], "stage": e["stage"],
                "init_sha1": e["init_state_sha1"],
                "limited_updates": int(acts.sum()),       # torque updates in which the limit acts
                "switches": int(switch.sum()),
                "limited_switches": int(acts[switch].any(1).sum()),
                "other_steps": int((~switch[1:]).sum()),  # without the first step of the episode
                "limited_other_steps": int(acts[1:][~switch[1:]].any(1).sum()),
                "target_gap_mm": round(1000 * float(np.median(np.linalg.norm(actions[:, :3] - arm[:-1], axis=1))), 1),
                "arm_speed_cm_s": round(100 * float(np.linalg.norm(np.diff(arm, axis=0), axis=1).mean()) / 0.05, 1),
                "max_gap_nm": round(float(np.abs(requested - sent).max()), 1)})
    episodes.sort(key=lambda e: e["episode"])
    assert [e["episode"] for e in episodes] == list(range(50)), (method, delay, kp)
    rows += episodes

with OUT.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(OUT.name, len(rows), "rows")
