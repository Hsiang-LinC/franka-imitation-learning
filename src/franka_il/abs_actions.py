"""Absolute 10-D OSC actions for Square ph (D15, #14).

Delta OSC actions are converted with upstream robomimic's ``RobomimicAbsoluteActionConverter``
(``robomimic/scripts/conversion/robosuite_add_absolute_actions.py``; the class only, because its
script writes ``actions_abs`` into the source file). The converter opens the dataset read-only
and returns per step the controller goal: world-frame position (3), axis-angle orientation (3)
and the unchanged gripper command (1).

The policy action is 10-D, as in the official Diffusion Policy recipe: position (3), rot6d (6)
and gripper (1). rot6d is robomimic's ``axis_angle_to_rot_6d`` (the first two rows of the
rotation matrix, Zhou et al.); ``rot6d_to_abs7`` inverts it for the simulator, whose OSC must be
built with ``input_type="absolute"`` (upstream's ``control_delta=False`` has no effect in
robosuite 1.5.1, D15). Axis-angle is not used as the policy action because 179/200 demos have
2*pi flips.

Output hdf5 (never the source file): ``data/demo_i/actions`` (T, 10) float32 and
``data/demo_i/actions_abs7`` (T, 7) float64 (raw converter output), file attributes with the
source checksum and versions; a ``.sha256`` sidecar. Run in the LeRobot container:
    PYTHONPATH=src python -m franka_il.abs_actions --dataset low_dim_v15.hdf5 --out abs_actions_10d.hdf5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np

from franka_il.lerobot_convert import ACTION_NAMES_ABS

CONVENTION = ("absolute OSC goal: world-frame position (3), rot6d (6) = robomimic "
              "torch_utils.axis_angle_to_rot_6d (first two rows of the rotation matrix), gripper (1) unchanged")


def abs7_to_rot6d(abs7: np.ndarray) -> np.ndarray:
    """(T, 7) position + axis-angle + gripper -> (T, 10) float32, computed in float64."""
    import torch
    import robomimic.utils.torch_utils as TU

    r6 = TU.axis_angle_to_rot_6d(torch.from_numpy(np.asarray(abs7[:, 3:6], dtype=np.float64))).numpy()
    return np.concatenate([abs7[:, :3], r6, abs7[:, 6:]], axis=1).astype(np.float32)


def rot6d_to_abs7(a10: np.ndarray) -> np.ndarray:
    """(T, 10) policy action -> (T, 7) position + axis-angle + gripper for an absolute OSC."""
    import torch
    import robomimic.utils.torch_utils as TU

    aa = TU.rot_6d_to_axis_angle(torch.from_numpy(np.asarray(a10[:, 3:9]))).numpy()
    return np.concatenate([a10[:, :3], aa, a10[:, 9:]], axis=1)


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def max_rotation_error(abs7: np.ndarray, a10: np.ndarray) -> float:
    """Max Frobenius norm between the source rotation and the rot6d round trip (radians-scale)."""
    import torch
    import robomimic.utils.torch_utils as TU

    r1 = TU.axis_angle_to_matrix(torch.from_numpy(np.asarray(abs7[:, 3:6], dtype=np.float64)))
    r2 = TU.axis_angle_to_matrix(torch.from_numpy(rot6d_to_abs7(a10)[:, 3:6].astype(np.float64)))
    return float(torch.linalg.matrix_norm(r1 - r2).max())


def convert_all(dataset: Path, out: Path, overwrite: bool = False) -> dict:
    from importlib.metadata import version

    from robomimic.scripts.conversion.robosuite_add_absolute_actions import RobomimicAbsoluteActionConverter

    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
    t0 = time.perf_counter()
    conv = RobomimicAbsoluteActionConverter(str(dataset))
    keys = sorted(conv.get_demo_keys(), key=lambda k: int(k.split("_")[1]))
    assert [int(k.split("_")[1]) for k in keys] == list(range(len(keys))), "demo keys have gaps"
    tmp = out.with_suffix(out.suffix + ".tmp")
    worst_rot, frames = 0.0, 0
    with h5py.File(tmp, "w") as f:
        f.attrs.update({
            "source_file": dataset.name,
            "source_sha256": sha256(dataset),
            "converter": "robomimic.scripts.conversion.robosuite_add_absolute_actions.RobomimicAbsoluteActionConverter",
            "convention": CONVENTION,
            "action_names": json.dumps(ACTION_NAMES_ABS),
            "versions": json.dumps({p: version(p) for p in ("robomimic", "robosuite", "mujoco", "numpy", "torch")}),
        })
        for i, key in enumerate(keys):
            abs7 = conv.convert_demo(key)
            delta = conv.file[f"data/{key}/actions"][()]
            assert abs7.shape == delta.shape and np.array_equal(abs7[:, 6], delta[:, 6]), key
            a10 = abs7_to_rot6d(abs7)
            worst_rot = max(worst_rot, max_rotation_error(abs7, a10))
            g = f.create_group(f"data/{key}")
            g.create_dataset("actions", data=a10)
            g.create_dataset("actions_abs7", data=abs7)
            frames += len(a10)
            if (i + 1) % 20 == 0 or i + 1 == len(keys):
                print(f"{i + 1}/{len(keys)} demos, {time.perf_counter() - t0:.0f} s", flush=True)
        f.attrs["rot6d_roundtrip_max_matrix_err"] = worst_rot
    tmp.replace(out)
    digest = sha256(out)
    out.with_suffix(out.suffix + ".sha256").write_text(f"{digest}  {out.name}\n")
    return {"demos": len(keys), "frames": frames, "rot6d_roundtrip_max_matrix_err": worst_rot,
            "sha256": digest, "seconds": round(time.perf_counter() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path, required=True, help="robomimic hdf5 with states (low_dim_v15.hdf5)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    print(json.dumps(convert_all(args.dataset, args.out, args.overwrite), indent=1))


if __name__ == "__main__":
    main()
