"""One typical chunk switch: target, arm, commanded acceleration and torques every 2 ms (#44).

Replays two rollouts of the delay experiment (#39) up to the switch, with the targets applied at once
and interpolated over 50 ms. Both switches are close to the median of their method in target jump and
torque change (results/square_torque_rates.csv.gz).

    python3 jobs/torque_example.py DATASET RUNS OUT.csv
"""
import csv
import glob
import sys

import numpy as np

from franka_il import rollout

DATASET, RUNS, OUT = sys.argv[1:]
SWITCHES = {"async": (30, 96), "rtc": (25, 112)}  # method: (episode, control step of the switch)
SUBSTEPS, DT = 25, 0.002
BEFORE, AFTER = 3, 5  # control steps shown around the switch

env = rollout.build_square_env(DATASET, 0, rgb=False, absolute=True)
sim_env = env.env


def replay(episode, steps, interpolate):
    """Return goal position, arm position, commanded acceleration and torques of every physics step."""
    env.reset()
    env.reset_to(dict(episode["initial_state"], states=episode["states"][0]))
    arm = sim_env.robots[0].part_controllers["right"]
    if interpolate:
        rollout.limit_motion(env, max_rate=np.inf)  # interpolation only
        control = sim_env._pre_action
    else:
        control = type(sim_env)._pre_action.__get__(sim_env)
    log = []

    def pre_action(action, policy_step=False):
        control(action, policy_step)
        acceleration = arm.kp[:3] * (arm.goal_pos - arm.ref_pos) - arm.kd[:3] * arm.ref_pos_vel
        log.append(np.concatenate([arm.goal_pos, arm.ref_pos, acceleration, sim_env.sim.data.ctrl[:7]]))

    sim_env._pre_action = pre_action
    for action in episode["actions"][:steps]:
        env.step(action)
    return np.split(np.array(log), [3, 6, 9], axis=1)


with open(OUT, "w", newline="") as fh:
    out = csv.writer(fh)
    out.writerow(["method", "target", "time_ms", "target_mm", "arm_mm", "acceleration",
                  *(f"torque{j}" for j in range(1, 8)), "torque_rate"])
    for method, (number, switch) in SWITCHES.items():
        path, = glob.glob(f"{RUNS}/pi0abs-006000-{method}-d8/*/states/ep{number:03d}.npz")
        episode = rollout.load_episode(path)
        before, after = episode["actions"][switch - 1, :3], episode["actions"][switch, :3]
        axis = (after - before) / np.linalg.norm(after - before)  # direction of the target jump
        for target in ("step", "interpolated"):
            goal, arm, acceleration, torques = replay(episode, switch + AFTER, target == "interpolated")
            rate = np.abs(np.diff(torques, axis=0, prepend=torques[:1])).max(1) / DT
            for i in range((switch - BEFORE) * SUBSTEPS, (switch + AFTER) * SUBSTEPS):
                out.writerow([method, target, round(1000 * DT * (i - switch * SUBSTEPS)),
                              round(1000 * (goal[i] - before) @ axis, 2), round(1000 * (arm[i] - before) @ axis, 2),
                              round(acceleration[i] @ axis, 3), *torques[i].round(3), round(rate[i], 1)])
