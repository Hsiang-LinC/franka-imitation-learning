"""One row per control step: how the target moves and how far the arm is from it (#39).

Sources: the 200 Square demonstrations and the saved rollouts of the delay experiment.
The arm pose comes from forward kinematics on the saved joint positions.

Also writes target and arm positions of one example episode for the time plot.

    python3 jobs/target_steps.py DATASET RUNS OUT.csv.gz EXAMPLE.csv
"""
import csv
import glob
import gzip
import sys

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

DATASET, RUNS, OUT, EXAMPLE = sys.argv[1:]
EXAMPLE_EPISODE = 20  # all settings succeed, durations close to the medians
SETTINGS = [("async", 0)] + [(m, d) for m in ("sync", "async", "rtc") for d in (2, 4, 8)]
COLUMNS = ["source", "delay", "episode", "success", "t", "phase",  # phase: steps since the chunk switch
           "step_mm", "along_mm", "step_deg",    # change of the target since the previous step
           "gap_mm", "gap_deg",                  # target minus arm pose when the target is set
           "moved_mm",                           # arm motion during this step
           "covered_pos", "covered_rot",         # share of the gap closed during this step
           "net7_mm"]                            # straight distance to the target 7 steps earlier


def arm_poses(model, states):
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
    pos, rot = [], []
    for state in states:
        data.qpos[:] = state[1:1 + model.nq]
        mujoco.mj_kinematics(model, data)
        pos.append(data.site_xpos[site].copy())
        rot.append(data.site_xmat[site].reshape(3, 3).copy())
    return np.array(pos), Rotation.from_matrix(np.array(rot))


def rows(pos, rot, goal_pos, goal_rot, phase):
    n = min(len(goal_pos), len(pos) - 1)
    for t in range(1, n):
        step, moved = goal_pos[t] - goal_pos[t - 1], pos[t + 1] - pos[t]
        before = pos[t] - pos[t - 1]
        gap = goal_pos[t] - pos[t]
        gap_rot = (goal_rot[t] * rot[t].inv()).as_rotvec()
        moved_rot = (rot[t + 1] * rot[t].inv()).as_rotvec()
        yield [t, phase(t), 1e3 * np.linalg.norm(step),
               1e3 * step @ before / max(np.linalg.norm(before), 1e-9),
               np.degrees((goal_rot[t] * goal_rot[t - 1].inv()).magnitude()),
               1e3 * np.linalg.norm(gap), np.degrees(np.linalg.norm(gap_rot)),
               1e3 * np.linalg.norm(moved),
               gap @ moved / max(gap @ gap, 1e-12), gap_rot @ moved_rot / max(gap_rot @ gap_rot, 1e-12),
               1e3 * np.linalg.norm(goal_pos[t] - goal_pos[max(t - 7, 0)])]


def switch_phase(method, delay):
    """0 at the first action of a new chunk, negative while sync waits, -99 in the first chunk."""
    def phase(t):
        if method == "sync":
            k = (t - 8) % (8 + delay) - delay
        else:
            k = (t - 8 - delay) % 8
        return k if t >= 8 + (0 if method == "sync" else delay) else -99
    return phase


example = [["source", "delay", "t", "phase", *(f"target_{c}" for c in "xyz"), *(f"arm_{c}" for c in "xyz")]]
with gzip.open(OUT, "wt", newline="") as fh:
    out = csv.writer(fh)
    out.writerow(COLUMNS)

    def write(head, table):
        for r in table:
            out.writerow(head + r[:2] + [round(float(x), 2) for x in r[2:]])

    for method, delay in SETTINGS:
        for path in sorted(glob.glob(f"{RUNS}/pi0abs-006000-{method}-d{delay}/*/states/ep*.npz")):
            z = np.load(path)
            model = mujoco.MjModel.from_xml_string(z["model"].item())
            pos, rot = arm_poses(model, z["states"])
            a = z["actions"]
            if int(path[-7:-4]) == EXAMPLE_EPISODE:
                phase = switch_phase(method, delay)
                example += [[method, delay, t, phase(t), *a[t, :3].round(4), *pos[t].round(4)] for t in range(len(a))]
            write([method, delay, int(path[-7:-4]), int(z["success"])],
                  rows(pos, rot, a[:, :3], Rotation.from_rotvec(a[:, 3:6]), switch_phase(method, delay)))

    demos = h5py.File(DATASET)["data"]
    for name in demos:  # same robot, so the last rollout's model gives the same arm kinematics
        a = demos[name]["actions"][:]
        pos, rot = arm_poses(model, demos[name]["states"][:])
        assert np.abs(pos - demos[name]["obs/robot0_eef_pos"][:]).max() < 1e-3
        # delta command -> target, as the controller computes it: 1.0 is 50 mm or 0.5 rad
        goal_rot = Rotation.from_rotvec(0.5 * a[:, 3:6]) * rot
        write(["demo", 0, int(name.split("_")[1]), 1],
              rows(pos, rot, pos + 0.05 * a[:, :3], goal_rot, lambda t: -99))
with open(EXAMPLE, "w", newline="") as fh:
    csv.writer(fh).writerows(example)
