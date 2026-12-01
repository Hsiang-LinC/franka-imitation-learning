"""Acceptance tests for the converted Square LeRobotDataset (roadmap step 7, #16; protocol tests).

T1 alignment: per-frame episode/frame index and timestamp; episode lengths match the source.
T2 action round trip: stored actions equal the source actions cast to float32 (closed-loop
   replay of the converted actions is a separate simulator job).
T3 pairing: images are bit-identical to the rendered source frames (the loader returns
   float [0, 1]; x 255 recovers the PNG bytes exactly), and observation.state equals
   the source proprioception of the same frame (and the recorded low_dim_v15 values within 1e-5).
T4 stats: budget_stats() over a subset equals mean/std/min/max computed directly from its frames.

Run inside the LeRobot container against an existing conversion:
    FIL_LEROBOT_ROOT=... FIL_REPO_ID=... FIL_IMAGES_HDF5=... FIL_LOWDIM_HDF5=... \\
        PYTHONPATH=src python -m pytest -q tests/test_lerobot_dataset.py
FIL_MAX_FRAMES (default 0 = all) limits the frames checked per episode in T1/T3.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from franka_il.lerobot_convert import (
    CAMERAS, FPS, STATE_KEYS, budget_stats, features, mask_episodes, sorted_demos,
)

ENV = ("FIL_LEROBOT_ROOT", "FIL_REPO_ID", "FIL_IMAGES_HDF5", "FIL_LOWDIM_HDF5")
pytestmark = pytest.mark.skipif(
    any(k not in os.environ for k in ENV), reason=f"set {', '.join(ENV)}"
)


@pytest.fixture(scope="module")
def paths():
    return {k: os.environ[k] for k in ENV}


@pytest.fixture(scope="module")
def ds(paths):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(paths["FIL_REPO_ID"], root=Path(paths["FIL_LEROBOT_ROOT"]))


@pytest.fixture(scope="module")
def src(paths):
    f = h5py.File(paths["FIL_IMAGES_HDF5"], "r")
    yield f
    f.close()


@pytest.fixture(scope="module")
def ref(paths):
    f = h5py.File(paths["FIL_LOWDIM_HDF5"], "r")
    yield f
    f.close()


def frame_indices(T: int) -> list[int]:
    k = int(os.environ.get("FIL_MAX_FRAMES", "0"))
    if k <= 0 or k >= T:
        return list(range(T))
    rng = np.random.default_rng(0)
    return sorted({0, T - 1, *rng.choice(T, size=k - 2, replace=False).tolist()})


def episode_bounds(ds, ep: int) -> tuple[int, int]:
    row = ds.meta.episodes[ep]
    return int(row["dataset_from_index"]), int(row["dataset_to_index"])


def test_info_and_lossless_images(ds, src):
    assert ds.meta.fps == FPS
    for name in CAMERAS.values():
        assert ds.meta.features[name]["dtype"] == "image", "images must not be stored as lossy video"
    assert set(features()) <= set(ds.meta.features)
    n = ds.meta.total_episodes
    demos = sorted_demos(src)[:n]
    assert ds.meta.total_frames == sum(src[f"data/{d}/actions"].shape[0] for d in demos)


def test_alignment_pairing_and_actions(ds, src, ref):
    """T1 + T2 (values) + T3 for every episode."""
    worst_ref_state = 0.0
    for ep in range(ds.meta.total_episodes):
        g = src[f"data/demo_{ep}"]
        T = g["actions"].shape[0]
        start, stop = episode_bounds(ds, ep)
        assert stop - start == T, f"episode {ep}: {stop - start} frames vs {T} in source"
        src_state = np.concatenate([g[f"obs/{k}"][()] for k in STATE_KEYS], axis=1)
        ref_state = np.concatenate([ref[f"data/demo_{ep}/obs/{k}"][()] for k in STATE_KEYS], axis=1)
        actions = g["actions"][()]
        np.testing.assert_array_equal(actions, ref[f"data/demo_{ep}/actions"][()])
        for t in frame_indices(T):
            item = ds[start + t]
            assert int(item["episode_index"]) == ep and int(item["frame_index"]) == t
            assert abs(float(item["timestamp"]) - t / FPS) < 1e-6
            for src_key, name in CAMERAS.items():
                img = item[name].numpy() * 255.0             # (C, H, W) float in [0, 1]
                assert np.abs(img - np.rint(img)).max() < 1e-3, "not an 8-bit image"
                np.testing.assert_array_equal(np.rint(img).astype(np.uint8).transpose(1, 2, 0),
                                              g[f"obs/{src_key}"][t], err_msg=f"{name} ep {ep} t {t}")
            state = item["observation.state"].numpy()
            np.testing.assert_array_equal(state, src_state[t].astype(np.float32))
            worst_ref_state = max(worst_ref_state, float(np.abs(state - ref_state[t]).max()))
            np.testing.assert_array_equal(item["action"].numpy(), actions[t].astype(np.float32))
            assert np.abs(item["action"].numpy() - actions[t]).max() <= 6e-8 * max(1.0, np.abs(actions[t]).max())
    assert worst_ref_state < 1e-5, worst_ref_state


def test_budget_stats_match_direct_computation(ds, paths):
    """T4 on a subset of episodes (every other episode)."""
    eps = list(range(0, ds.meta.total_episodes, 2))
    stats = budget_stats(Path(paths["FIL_LEROBOT_ROOT"]), paths["FIL_REPO_ID"], eps)
    for key in ("observation.state", "action"):
        frames = np.concatenate([
            np.stack(ds.hf_dataset[slice(*episode_bounds(ds, ep))][key]) for ep in eps
        ]).astype(np.float64)
        for stat, direct in (("mean", frames.mean(0)), ("std", frames.std(0)),
                             ("min", frames.min(0)), ("max", frames.max(0))):
            np.testing.assert_allclose(np.asarray(stats[key][stat]).reshape(-1), direct,
                                       rtol=1e-5, atol=1e-6, err_msg=f"{key} {stat}")
        assert int(np.asarray(stats[key]["count"]).reshape(-1)[0]) == len(frames)


def test_masks_map_to_disjoint_episode_lists(paths):
    train = mask_episodes(Path(paths["FIL_LOWDIM_HDF5"]), "train")
    valid = mask_episodes(Path(paths["FIL_LOWDIM_HDF5"]), "valid")
    assert len(train) == 180 and len(valid) == 20
    assert not set(train) & set(valid) and set(train) | set(valid) == set(range(200))
