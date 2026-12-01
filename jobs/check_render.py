"""Check rendered Square observations against the recorded low-dim dataset (roadmap step 7, #16).

The image file comes from upstream ``dataset_states_to_obs.py`` (``jobs/render_images.sh``),
which resets the simulator to each recorded state. If the low-dim observations it regenerated
match ``low_dim_v15.hdf5`` within machine precision, the images were rendered from the same
states as the recorded data (alignment). Per demo it checks:

- states and actions identical to the reference file;
- camera images present, shape (T, 84, 84, 3), dtype uint8, no constant (e.g. black) frames;
- every reference low-dim key present and within ATOL = 1e-5 of the reference. Some observables
  pass through float32 inside robosuite (``object`` differs by ~4e-7 on demo_0 although both files
  store float64), so float32 precision is the bound; 1e-5 (10 µm, 1e-5 rad) is far below what a
  different simulator state would produce (>= 1e-3).

Writes a small JSON summary (per-key worst difference, per-demo maxima, verdict) and exits 1 if
any check fails.

Usage:
    python jobs/check_render.py --images IMAGE_HDF5 --reference LOW_DIM_HDF5 --out CHECK_JSON
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
IMAGE_SHAPE = (84, 84, 3)
ATOL = 1e-5


def check_demo(img: h5py.Group, ref: h5py.Group) -> dict:
    out = {"T": int(ref["actions"].shape[0]), "problems": []}
    if not np.array_equal(img["states"][()], ref["states"][()]):
        out["problems"].append("states differ")
    if not np.array_equal(img["actions"][()], ref["actions"][()]):
        out["problems"].append("actions differ")

    T = out["T"]
    for cam in CAMERAS:
        if cam not in img["obs"]:
            out["problems"].append(f"{cam} missing")
            continue
        im = img["obs"][cam][()]
        if im.shape != (T, *IMAGE_SHAPE) or im.dtype != np.uint8:
            out["problems"].append(f"{cam} shape/dtype {im.shape} {im.dtype}")
            continue
        constant = int((im.reshape(T, -1).std(axis=1) == 0).sum())
        out[f"{cam}_constant_frames"] = constant
        out[f"{cam}_mean"] = float(im.mean())
        if constant:
            out["problems"].append(f"{cam}: {constant} constant frames")

    diffs = {}
    for key in ref["obs"]:
        r = ref["obs"][key][()]
        if key not in img["obs"]:
            out["problems"].append(f"{key} missing")
            continue
        a = img["obs"][key][()]
        if a.shape != r.shape:
            out["problems"].append(f"{key} shape {a.shape} vs {r.shape}")
            continue
        d = float(np.abs(a.astype(np.float64) - r.astype(np.float64)).max())
        diffs[key] = d
        if d > ATOL:
            out["problems"].append(f"{key} max diff {d:.3e}")
    out["max_abs_diff"] = diffs
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with h5py.File(args.images, "r") as fi, h5py.File(args.reference, "r") as fr:
        demos = sorted(fi["data"].keys(), key=lambda k: int(k.split("_")[1]))
        per_demo = {d: check_demo(fi[f"data/{d}"], fr[f"data/{d}"]) for d in demos}
        keys = sorted({k for r in per_demo.values() for k in r["max_abs_diff"]})
        env_args = json.loads(fi["data"].attrs["env_args"])

    worst = {k: max(r["max_abs_diff"].get(k, 0.0) for r in per_demo.values()) for k in keys}
    failed = {d: r["problems"] for d, r in per_demo.items() if r["problems"]}
    summary = {
        "images": args.images.name,
        "reference": args.reference.name,
        "env_version": env_args.get("env_version"),
        "n_demos": len(demos),
        "n_frames": sum(r["T"] for r in per_demo.values()),
        "cameras": list(CAMERAS),
        "image_shape": list(IMAGE_SHAPE),
        "atol": ATOL,
        "worst_abs_diff_per_key": worst,
        "n_failed_demos": len(failed),
        "failed": failed,
        "pass": not failed,
        "per_demo": {
            d: {k: v for k, v in r.items() if k != "problems"} for d, r in per_demo.items()
        },
    }
    args.out.write_text(json.dumps(summary, indent=1))
    print(f"{summary['n_demos']} demos, {summary['n_frames']} frames, "
          f"{len(failed)} failed -> {'PASS' if not failed else 'FAIL'}")
    for k, v in worst.items():
        print(f"  {k:28s} worst |diff| {v:.3e}")
    for d, p in list(failed.items())[:10]:
        print(f"  {d}: {'; '.join(p)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
