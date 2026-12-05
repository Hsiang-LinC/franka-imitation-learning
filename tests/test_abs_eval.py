"""Checks of the absolute-action path of the phase-2 evaluator (franka_il.rollout, D15).

Mode detection and the mocked rollout need numpy only (plus torch and robomimic for the 10 -> 7
conversion); the last test builds the real absolute-OSC Square env and needs the dataset. Run in
the accepted LeRobot container:
    apptainer exec --cleanenv --env PYTHONPATH=src,HF_HUB_OFFLINE=1,MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa \
        [--env SQUARE_RESET_DATASET=/data/.../low_dim_v15.hdf5 --bind $HPCWORK/franka-il:/data] \
        $SIF python3 -m pytest -q tests/test_abs_eval.py
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from franka_il.lerobot_convert import CAMERAS, IMAGE_SHAPE, STATE_KEYS
from franka_il.rollout import action_mode, run_episode, simulator_action


@pytest.mark.parametrize("shape, mode", [([7], "delta"), ([10], "absolute")])
def test_action_mode_from_config_dict_and_object(shape, mode):
    assert action_mode({"output_features": {"action": {"type": "ACTION", "shape": shape}}}) == mode
    config = SimpleNamespace(output_features={"action": SimpleNamespace(shape=tuple(shape))})
    assert action_mode(config) == mode


@pytest.mark.parametrize("shape", [[6], [9], [7, 1], [16, 10]])
def test_action_mode_rejects_other_shapes(shape):
    with pytest.raises(ValueError, match="action shape"):
        action_mode({"output_features": {"action": {"shape": shape}}})


def test_delta_action_passes_unchanged():
    action = np.arange(7, dtype=np.float32)[None] / 10
    np.testing.assert_array_equal(simulator_action(action), action[0])
    with pytest.raises(ValueError):
        simulator_action(np.zeros((1, 10), np.float32))  # 10-D on a delta env
    with pytest.raises(ValueError):
        simulator_action(np.full((1, 7), np.nan, np.float32))


def test_absolute_action_converts_to_abs7():
    pytest.importorskip("robomimic")
    from franka_il.abs_actions import abs7_to_rot6d

    abs7 = np.array([[0.1, -0.05, 1.0, 2.0, -1.0, 0.5, 1.0],
                     [-0.2, 0.1, 0.9, 0.0, 0.0, 0.0, -1.0]])
    for row in abs7:
        a10 = abs7_to_rot6d(row[None])
        executed = simulator_action(a10, absolute=True)
        assert executed.shape == (7,) and np.isfinite(executed).all()
        np.testing.assert_allclose(executed[:3], row[:3], atol=1e-6)
        np.testing.assert_allclose(executed[3:6], row[3:6], atol=1e-5)
        assert executed[6] == row[6]  # gripper stays the last entry (failure_modes slip rule)
    with pytest.raises(ValueError):
        simulator_action(abs7[:1].astype(np.float32), absolute=True)  # 7-D on an absolute env


class FakeEnv:
    """Just enough of robomimic's EnvRobosuite for run_episode."""

    def __init__(self, input_type):
        controller = SimpleNamespace(input_type=input_type)
        self.sim = SimpleNamespace(get_state=lambda: SimpleNamespace(flatten=lambda: np.zeros(3)))
        self.env = SimpleNamespace(robots=[SimpleNamespace(part_controllers={"right": controller})], sim=self.sim)
        self.stepped = []

    def observation(self):
        obs = {key: np.zeros(4 if key.endswith("quat") else 3 if key.endswith("pos") else 2, np.float32)
               for key in STATE_KEYS}
        obs.update({key: np.zeros(IMAGE_SHAPE, np.uint8) for key in CAMERAS})
        return obs

    def reset(self):
        return self.observation()

    def get_state(self):
        return {"states": np.zeros(3), "model": ""}

    def reset_to(self, state):
        return self.observation()

    def step(self, action):
        self.stepped.append(np.array(action))
        return self.observation(), 0.0, False, {"is_success": {"task": False}}


class FakePolicy:
    def __init__(self, action):
        self.action = action

    def reset(self):
        pass

    def select_action(self, batch):
        import torch

        return torch.from_numpy(self.action)


class Identity:
    def reset(self):
        pass

    def __call__(self, x):
        return x


def test_run_episode_stores_executed_7d_actions():
    pytest.importorskip("torch")
    pytest.importorskip("robomimic")
    from franka_il.abs_actions import abs7_to_rot6d

    abs7 = np.array([[0.1, -0.05, 1.0, 2.0, -1.0, 0.5, 1.0]])
    env = FakeEnv("absolute")
    episode = run_episode(env, FakePolicy(abs7_to_rot6d(abs7)), Identity(), Identity(), horizon=3, absolute=True)
    assert episode["actions"].shape == (3, 7) and len(env.stepped) == 3
    np.testing.assert_allclose(episode["actions"], np.repeat(abs7, 3, axis=0), atol=1e-5)

    delta = np.full((1, 7), 0.1, np.float32)
    episode = run_episode(FakeEnv("delta"), FakePolicy(delta), Identity(), Identity(), horizon=2)
    np.testing.assert_array_equal(episode["actions"], np.repeat(delta, 2, axis=0))


@pytest.mark.parametrize("env_type, absolute", [("delta", True), ("absolute", False)])
def test_run_episode_rejects_env_policy_mismatch(env_type, absolute):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="input_type"):
        run_episode(FakeEnv(env_type), FakePolicy(np.zeros((1, 7), np.float32)), Identity(), Identity(),
                    horizon=1, absolute=absolute)


def test_absolute_env_holds_its_current_pose():
    """A 10-D goal equal to the controller's current pose keeps the end effector in place."""
    dataset = os.getenv("SQUARE_RESET_DATASET")
    if not dataset:
        pytest.skip("Set SQUARE_RESET_DATASET to the pinned Square low_dim_v15.hdf5")
    import robosuite.utils.transform_utils as T

    from franka_il.abs_actions import abs7_to_rot6d
    from franka_il.rollout import build_square_env, controller_input_type, reset_episode

    delta_env = build_square_env(dataset, seed=0)
    assert controller_input_type(delta_env) == "delta"
    env = build_square_env(dataset, seed=0, absolute=True)
    assert controller_input_type(env) == "absolute"
    observation, _ = reset_episode(env)
    controller = env.env.robots[0].part_controllers["right"]
    controller.update(force=True)  # ref_pos/ref_ori_mat are stale until the first step
    start = observation["robot0_eef_pos"].copy()
    goal = np.concatenate([controller.ref_pos, T.quat2axisangle(T.mat2quat(controller.ref_ori_mat)), [-1.0]])
    for _ in range(10):
        observation, _, _, _ = env.step(simulator_action(abs7_to_rot6d(goal[None]), absolute=True))
    assert np.linalg.norm(observation["robot0_eef_pos"] - start) < 0.005
