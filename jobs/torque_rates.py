"""How fast do the joint torques change when the target jumps, and when it is interpolated?

Replays the targets saved by the delay experiment (#39) without the policy, and reads the torque
command every 2 ms. A Franka stops if any joint torque changes faster than 1000 Nm/s.

    step          each target is applied at once, as in the original rollouts
    interpolated  the target moves evenly from the old to the new pose during the 50 ms step
                  (position: linear, rotation: Slerp)

    python3 jobs/torque_rates.py DATASET RUNS METHOD DELAY FIRST COUNT OUT.csv
"""
import csv
import glob
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from franka_il import rollout

DATASET, RUNS, METHOD, DELAY, FIRST, COUNT, OUT = sys.argv[1:]
DELAY, FIRST, COUNT = int(DELAY), int(FIRST), int(COUNT)
SUBSTEPS, DT = 25, 0.002  # torque updates per control step, and their period in s


def replay(env, episode, interpolate):
    """Return torques (control step, torque update, joint) and the final simulator states."""
    sim_env = env.env
    env.reset()
    env.reset_to(dict(episode["initial_state"], states=episode["states"][0]))
    arm = sim_env.robots[0].part_controllers["right"]
    if interpolate:
        arm.update(force=True)  # after a reset, the controller still holds the pose from before it
    control = type(sim_env)._pre_action.__get__(sim_env)
    compute_torques = arm.run_controller
    old = {"pos": arm.ref_pos.copy(), "rot": Rotation.from_matrix(arm.ref_ori_mat)}
    torques, states, count = [], [], [0]

    def run_controller():
        if interpolate:
            share = (count[0] % SUBSTEPS + 1) / SUBSTEPS
            arm.goal_pos = old["pos"] + share * (new_pos - old["pos"])
            arm.goal_ori = Slerp([0, 1], Rotation.concatenate([old["rot"], new_rot]))(share).as_matrix()
        count[0] += 1
        return compute_torques()

    def pre_action(action, policy_step=False):
        control(action, policy_step)
        torques.append(sim_env.sim.data.ctrl[:7].copy())

    arm.run_controller, sim_env._pre_action = run_controller, pre_action
    for action in episode["actions"]:
        new_pos, new_rot = action[:3], Rotation.from_rotvec(action[3:6])
        env.step(action)
        states.append(sim_env.sim.get_state().flatten())
        old = {"pos": new_pos, "rot": new_rot}
    return np.array(torques).reshape(-1, SUBSTEPS, 7), np.array(states), bool(env.is_success()["task"])


def is_switch(t):
    """True at the first action of a new chunk."""
    period = 8 + DELAY if METHOD == "sync" else 8
    return t >= 8 + DELAY and (t - 8 - DELAY) % period == 0


env = rollout.build_square_env(DATASET, 0, rgb=False, absolute=True)
with open(OUT, "w", newline="") as fh:
    out = csv.writer(fh)
    for number in range(FIRST, FIRST + COUNT):
        path, = glob.glob(f"{RUNS}/pi0abs-006000-{METHOD}-d{DELAY}/*/states/ep{number:03d}.npz")
        episode = rollout.load_episode(path)
        for target in ("step", "interpolated"):
            torques, states, success = replay(env, episode, target == "interpolated")
            saved = episode["states"][-len(states):]
            drift = np.abs(states - saved)[:, 1:8].max()  # rad, largest joint difference to the rollout
            if target == "step":
                assert drift < 1e-6, f"episode {number} is not reproduced: {drift}"
            flat = torques.reshape(-1, 7)
            rates = np.abs(np.diff(flat, axis=0, prepend=flat[:1])).reshape(torques.shape) / DT
            for t in range(1, len(rates)):
                out.writerow([METHOD, DELAY, number, target, t, int(is_switch(t)),
                              round(rates[t, 0].max()),      # when the new target arrives
                              round(rates[t].max()),         # largest within the 50 ms
                              rates[t].max(0).argmax() + 1,  # joint with the largest rate
                              int(episode["success"]), int(success), round(float(drift), 4)])
