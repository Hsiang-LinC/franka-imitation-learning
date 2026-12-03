"""Verify Square reset compatibility and training observation parity.

Run in the existing sim-square environment with the CLAIX Mesa module loaded:
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH=src \
        SQUARE_RESET_DATASET=/path/to/low_dim_v15.hdf5 python -m pytest -q tests/test_square_reset.py
Set FIL_IMAGES_HDF5 to the rendered training source to also check observation parity.
"""

import csv
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from franka_il.rollout import build_square_env, initial_state_hash, policy_observation, reset_episode


REFERENCE = Path(__file__).resolve().parents[1] / "results/square_eval_episodes.csv"


@pytest.fixture
def square_dataset():
    dataset = os.getenv("SQUARE_RESET_DATASET")
    if not dataset:
        pytest.skip("Set SQUARE_RESET_DATASET to the pinned Square low_dim_v15.hdf5")
    return dataset


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rgb", [False, True], ids=["low-dim", "rgb"])
def test_square_resets_match_phase_one(square_dataset, seed, rgb):
    hashes = {}
    with REFERENCE.open(newline="") as reference:
        for row in csv.DictReader(reference):
            if int(row["seed"]) == seed:
                episode = int(row["episode"])
                expected = row["init_sha1"]
                assert hashes.setdefault(episode, expected) == expected

    assert sorted(hashes) == list(range(50))
    env = build_square_env(square_dataset, seed, rgb=rgb)
    for episode, expected in sorted(hashes.items()):
        _, state = reset_episode(env)
        assert initial_state_hash(state) == expected, f"seed {seed}, episode {episode}"
        assert initial_state_hash(env.get_state()) == expected, (
            f"restored state at seed {seed}, episode {episode}"
        )


def test_policy_observation_matches_training_frames(square_dataset):
    images_path = os.getenv("FIL_IMAGES_HDF5")
    if not images_path:
        pytest.skip("Set FIL_IMAGES_HDF5 to the rendered Square image_84.hdf5")

    env = build_square_env(square_dataset, seed=0, rgb=True)
    with h5py.File(images_path, "r") as source:
        demo = source["data/demo_0"]
        stored = demo["obs"]
        first_frame = env.reset_to(
            {"states": demo["states"][0], "model": demo.attrs["model_file"],
             "ep_meta": demo.attrs.get("ep_meta")}
        )
        for frame in (0, len(demo["states"]) // 2, len(demo["states"]) - 1):
            obs = first_frame if frame == 0 else env.reset_to({"states": demo["states"][frame]})
            batch = {key: value.numpy() for key, value in policy_observation(obs).items()}

            expected_state = np.concatenate(
                [stored[key][frame] for key in
                 ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")]
            )
            assert batch["observation.state"].shape == (1, 9)
            assert batch["observation.state"].dtype == np.float32
            np.testing.assert_allclose(batch["observation.state"][0], expected_state, atol=1e-5)
            for key, source_key in (
                ("observation.images.agentview", "agentview_image"),
                ("observation.images.eye_in_hand", "robot0_eye_in_hand_image"),
            ):
                image = batch[key]
                assert image.shape == (1, 3, 84, 84)
                assert image.dtype == np.float32
                expected_image = stored[source_key][frame].transpose(2, 0, 1).astype(np.float32)
                np.testing.assert_array_equal(image[0], expected_image / 255)
