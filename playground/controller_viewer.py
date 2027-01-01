"""Feel the controller that turns a target pose into joint torques, in the MuJoCo viewer.

The target jumps 5 cm to the left and back every 2 s. Change the gains while it runs and watch how
the arm follows. After every jump, the terminal prints how far the arm got and how much it overshot.

Keys (click the window first)
    UP / DOWN      stiffness kp x1.5 / ÷1.5        LEFT / RIGHT   damping ratio -0.25 / +0.25
Mouse
    double-click a link to select it, then Ctrl + right-drag to pull the arm

Run on a computer with a screen (not on the cluster):
    pip install robosuite==1.5.1 mujoco==3.2.7
    python playground/controller_viewer.py             (macOS: mjpython instead of python)
    python playground/controller_viewer.py --table     (no window: one line per setting)
"""
import argparse
import time

import numpy as np
import robosuite
from robosuite.controllers import load_composite_controller_config
from scipy.spatial.transform import Rotation

KP, DAMPING = 150.0, 1.0  # the project's controller
JUMP = np.array([0.0, 0.05, 0.0])  # m


def make_env():
    config = load_composite_controller_config(controller="BASIC", robot="Panda")
    config["body_parts"]["right"].update(input_type="absolute", input_ref_frame="world", kp=KP, damping_ratio=DAMPING)
    return robosuite.make("NutAssemblySquare", robots="Panda", controller_configs=config, control_freq=20,
                          has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                          ignore_done=True, horizon=10**9)


def set_gains(controller, kp, damping):
    controller.kp = np.full(6, kp)
    controller.kd = 2 * np.sqrt(controller.kp) * damping  # damping 1: critically damped, in theory no overshoot


def follow(env, target, rotvec, steps, after_step=lambda: None):
    """Hold one target for ``steps`` control steps of 50 ms; return the arm positions."""
    controller = env.robots[0].part_controllers["right"]
    path = []
    for _ in range(steps):
        env.step(np.concatenate([target, rotvec, [-1.0]]))
        path.append(controller.ref_pos.copy())
        after_step()
    return np.array(path)


def report(path, target, start, kp, damping):
    moved = (path - start) @ (target - start) / np.linalg.norm(target - start) * 1000  # mm towards the target
    goal = 1000 * np.linalg.norm(target - start)
    print(f"kp {kp:6.0f}  damping {damping:4.2f} | after 50 ms {moved[0]:5.1f} mm, 200 ms {moved[3]:5.1f} mm, "
          f"2 s {moved[-1]:5.1f} of {goal:.0f} mm | overshoot {max(0, moved.max() - goal):4.1f} mm", flush=True)


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--table", action="store_true", help="print a fixed set of gains without opening a window")
args = parser.parse_args()

env = make_env()
env.reset()
controller = env.robots[0].part_controllers["right"]
home, rotvec = controller.ref_pos.copy(), Rotation.from_matrix(controller.ref_ori_mat).as_rotvec()

if args.table:
    for kp, damping in ((50, 1), (150, 1), (300, 1), (1000, 1), (150, 0.25), (150, 2)):
        set_gains(controller, kp, damping)
        start = follow(env, home, rotvec, 80)[-1]
        report(follow(env, home + JUMP, rotvec, 40), home + JUMP, start, kp, damping)
else:
    import mujoco.viewer

    gains = {"kp": KP, "damping": DAMPING}

    def on_key(key):  # GLFW codes: right 262, left 263, down 264, up 265
        gains["kp"] *= {265: 1.5, 264: 1 / 1.5}.get(key, 1)
        gains["damping"] = max(0.0, gains["damping"] + {262: 0.25, 263: -0.25}.get(key, 0))

    with mujoco.viewer.launch_passive(env.sim.model._model, env.sim.data._data, key_callback=on_key) as viewer:
        clock = [time.time()]

        def after_step():
            set_gains(controller, **gains)
            viewer.sync()
            time.sleep(max(0, clock[0] + 0.05 - time.time()))  # real time
            clock[0] = time.time()

        left = False
        while viewer.is_running():
            left = not left
            target, start = home + JUMP * left, controller.ref_pos.copy()
            path = follow(env, target, rotvec, 40, after_step)
            report(path, target, start, **gains)
