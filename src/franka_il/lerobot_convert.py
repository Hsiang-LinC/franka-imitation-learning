"""Convert rendered robomimic Square demos to a LeRobotDataset v3 (roadmap step 7, #16).

Input: the hdf5 written by ``jobs/render_images.sh`` (upstream ``dataset_states_to_obs.py``),
which holds per demo the recorded ``states`` and ``actions`` plus regenerated observations,
including 84x84 ``agentview_image`` and ``robot0_eye_in_hand_image``.

Output: a LeRobotDataset with RGB + proprioception only (DECISIONS D7). The privileged
``object`` observation (nut pose) is left out; the policy must infer it from the images.

| LeRobot feature                  | Source                                                  |
|----------------------------------|---------------------------------------------------------|
| ``observation.images.agentview`` | ``obs/agentview_image`` (uint8, stored as PNG: lossless) |
| ``observation.images.eye_in_hand``| ``obs/robot0_eye_in_hand_image``                         |
| ``observation.state`` (9)        | ``robot0_eef_pos`` (3) + ``robot0_eef_quat`` (4) + ``robot0_gripper_qpos`` (2) |
| ``action`` (7)                   | ``actions``: OSC_POSE delta (3 pos, 3 axis-angle rot, 1 gripper), in [-1, 1] |
| ``action`` (10), ``--actions-hdf5``| ``actions`` of :mod:`franka_il.abs_actions`: absolute (3 pos, rot6d, 1 gripper), D15 |

Episode ``i`` is ``demo_i`` (Square ph has demo_0 ... demo_199 without gaps); robomimic's
masks (``train``, ``valid``, ``20_percent_train``, ...) therefore map to episode indices
directly (:func:`mask_episodes`). Frames are 20 Hz, so ``timestamp = frame_index / 20``.

Normalization: LeRobot 0.7.0 trains with the dataset-wide ``meta/stats.json`` even on an
episode subset. :func:`budget_stats` aggregates LeRobot's per-episode stats over the training
episodes of one budget, in the same format, so that file can replace ``meta/stats.json`` on a
per-budget Hub branch.

With ``--actions-hdf5`` only the action column changes: images and state still come from the
rendered hdf5, actions (10-D absolute) from the file written by ``franka_il.abs_actions``.

Run inside the LeRobot container (Python >= 3.12), e.g.:
    PYTHONPATH=src python -m franka_il.lerobot_convert --images IMAGE_HDF5 --root OUT_DIR \\
        --repo-id USER/square-ph-image84 [--n 3] [--actions-hdf5 ABS_ACTIONS_HDF5]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import h5py
import numpy as np

FPS = 20
ROBOT_TYPE = "panda"
TASK = "Pick up the square nut and place it onto the square peg."
IMAGE_SHAPE = (84, 84, 3)
CAMERAS = {
    "agentview_image": "observation.images.agentview",
    "robot0_eye_in_hand_image": "observation.images.eye_in_hand",
}
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
STATE_NAMES = [
    "eef_pos_x", "eef_pos_y", "eef_pos_z",
    "eef_quat_x", "eef_quat_y", "eef_quat_z", "eef_quat_w",
    "gripper_qpos_left", "gripper_qpos_right",
]
ACTION_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
ACTION_NAMES_ABS = [  # absolute position, rot6d, gripper (franka_il.abs_actions, D15)
    "x", "y", "z",
    "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5",
    "gripper",
]


def features(action_names: list[str] = ACTION_NAMES) -> dict:
    """LeRobot feature spec. Images use dtype "image" (PNG in parquet), not "video" (lossy)."""
    feats = {
        name: {
            "dtype": "image",
            "shape": (IMAGE_SHAPE[2], IMAGE_SHAPE[0], IMAGE_SHAPE[1]),
            "names": ["channels", "height", "width"],
        }
        for name in CAMERAS.values()
    }
    feats["observation.state"] = {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES}
    feats["action"] = {"dtype": "float32", "shape": (len(action_names),), "names": action_names}
    return feats


def sorted_demos(f: h5py.File) -> list[str]:
    demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
    assert [int(d.split("_")[1]) for d in demos] == list(range(len(demos))), "demo keys have gaps"
    return demos


def episode_arrays(demo: h5py.Group, actions: h5py.Group | None = None) -> dict[str, np.ndarray]:
    """One demo as LeRobot-feature arrays (frame axis first); ``actions`` overrides the action source."""
    obs = demo["obs"]
    out = {lr: obs[src][()] for src, lr in CAMERAS.items()}
    out["observation.state"] = np.concatenate([obs[k][()] for k in STATE_KEYS], axis=1).astype(np.float32)
    out["action"] = (demo if actions is None else actions)["actions"][()].astype(np.float32)
    T = len(out["action"])
    for name, arr in out.items():
        assert len(arr) == T, (name, arr.shape, T)
    for name in CAMERAS.values():
        assert out[name].shape == (T, *IMAGE_SHAPE) and out[name].dtype == np.uint8, (name, out[name].shape)
    return out


def mask_episodes(low_dim_hdf5: Path, mask: str) -> list[int]:
    """Episode indices of a robomimic mask (demo_i is episode i)."""
    with h5py.File(low_dim_hdf5, "r") as f:
        keys = [k.decode() for k in f[f"mask/{mask}"][()]]
    return sorted(int(k.split("_")[1]) for k in keys)


def convert(images_hdf5: Path, root: Path, repo_id: str, n: int | None = None,
            image_writer_threads: int = 4, overwrite: bool = False,
            actions_hdf5: Path | None = None) -> Path:
    from contextlib import nullcontext

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if root.exists():
        if not overwrite:
            raise FileExistsError(f"{root} exists; pass --overwrite to replace it")
        shutil.rmtree(root)
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        features=features(ACTION_NAMES if actions_hdf5 is None else ACTION_NAMES_ABS),
        root=root,
        robot_type=ROBOT_TYPE,
        use_videos=False,
        image_writer_threads=image_writer_threads,
    )
    t0 = time.perf_counter()
    with h5py.File(images_hdf5, "r") as f, \
            (nullcontext() if actions_hdf5 is None else h5py.File(actions_hdf5, "r")) as fa:
        demos = sorted_demos(f)[:n]
        if fa is not None:
            # A trial image file (N demos) is a subset of the full action source.
            missing = sorted(set(demos) - set(sorted_demos(fa)))
            assert not missing, f"action source lacks demos {missing[:5]}"
        for i, demo in enumerate(demos):
            arrs = episode_arrays(f[f"data/{demo}"], None if fa is None else fa[f"data/{demo}"])
            if fa is not None:
                assert arrs["action"].shape[1] == len(ACTION_NAMES_ABS), arrs["action"].shape
            for t in range(len(arrs["action"])):
                frame = {name: arr[t] for name, arr in arrs.items()}
                frame["task"] = TASK
                ds.add_frame(frame)
            ds.save_episode()
            if (i + 1) % 20 == 0 or i + 1 == len(demos):
                print(f"{i + 1}/{len(demos)} episodes, {time.perf_counter() - t0:.0f} s", flush=True)
    ds.finalize()
    return root


def budget_stats(root: Path, repo_id: str, episodes: list[int]) -> dict:
    """Aggregate LeRobot's per-episode stats over ``episodes`` (same format as meta/stats.json).

    The per-episode stats live as ``stats/<feature>/<stat>`` columns in the episodes parquet
    files; ``LeRobotDatasetMetadata.episodes`` does not load them, so they are read directly
    (as ``lerobot.datasets.dataset_tools`` does). Image stats are kept from the dataset-wide
    file: training replaces them with ImageNet statistics anyway (``dataset.use_imagenet_stats``,
    default True).
    """
    import pandas as pd
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id, root=root)
    numeric = [k for k, ft in meta.features.items() if ft["dtype"] not in ("image", "video")]
    df = pd.concat(
        [pd.read_parquet(p) for p in sorted((Path(root) / "meta/episodes").glob("chunk-*/file-*.parquet"))],
        ignore_index=True,
    ).set_index("episode_index")
    missing = sorted(set(episodes) - set(df.index))
    assert not missing, f"episodes not in dataset: {missing[:10]}"
    per_episode = []
    for ep in episodes:
        row = df.loc[ep]
        stats = {}
        for key in numeric:
            cols = [c for c in df.columns if c.startswith(f"stats/{key}/")]
            assert cols, f"no per-episode stats for {key}"
            stats[key] = {c.rsplit("/", 1)[-1]: np.asarray(row[c]) for c in cols}
        per_episode.append(stats)
    agg = aggregate_stats(per_episode)
    full = {k: {s: np.asarray(v) for s, v in d.items()} for k, d in meta.stats.items()}
    full.update({k: agg[k] for k in numeric})
    return full


def write_stats(stats: dict, path: Path) -> None:
    serial = {k: {s: np.asarray(v).tolist() for s, v in d.items()} for k, d in stats.items()}
    path.write_text(json.dumps(serial, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", type=Path, required=True, help="hdf5 from jobs/render_images.sh")
    ap.add_argument("--root", type=Path, required=True, help="output LeRobotDataset folder")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--n", type=int, default=None, help="convert only the first n demos")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--actions-hdf5", type=Path, default=None,
                    help="take 10-D absolute actions from this franka_il.abs_actions file (D15)")
    args = ap.parse_args()
    convert(args.images, args.root, args.repo_id, n=args.n, overwrite=args.overwrite,
            actions_hdf5=args.actions_hdf5)
    print("written:", args.root)


if __name__ == "__main__":
    main()
