"""Re-render sampled Square states and compare them with the stored training frames (#16, #29).

Question it answers: does this environment's renderer produce the same pixels as the one that
rendered the training images (``jobs/render_images.sh``: ``sim-square``, Mesa 24.1.3 OSMesa)?
Run it in ``sim-square`` (control: expect identical pixels) and in the LeRobot container
(Debian Mesa 22.3.6), later also on the GPU host. Small differences are acceptable; the report
quantifies them and keeps the worst frames for a visual check of structured artefacts
(lighting, missing geometry).

The environment is built through robomimic's ``EnvRobosuite`` with the dataset's ``env_args``
and camera observations, as in ``dataset_states_to_obs.py`` (so images are flipped upright the
same way); robomimic's ``file_utils`` is avoided because the container lacks matplotlib.

Per sampled frame and camera: max and mean absolute difference (0-255) and the fraction of
pixels that differ. Writes a JSON report and an .npz with the worst frames.

Usage:
    python jobs/pixel_check.py --images image_84.hdf5 --out report.json [--demos 20 --frames 10]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import h5py
import numpy as np

CAMERAS = ("agentview", "robot0_eye_in_hand")
EGL_PROBE = {"stub": False}
SIZE = 84


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def make_env(env_meta: dict):
    import importlib.util
    import types

    # robomimic's EnvRobosuite imports egl_probe whenever an offscreen renderer is requested, to
    # pick a GPU for EGL. The LeRobot container (2089b656953b) lacks it. On a host without
    # GPUs egl_probe.get_available_devices() returns [] (docs/BASELINE.md), and with OSMesa no
    # device is used, so an empty stand-in reproduces that branch exactly. Recorded in the report.
    if importlib.util.find_spec("egl_probe") is None:
        sys.modules["egl_probe"] = types.SimpleNamespace(get_available_devices=lambda: [])
        EGL_PROBE["stub"] = True
    import robomimic.utils.env_utils as EnvUtils

    return EnvUtils.create_env_for_data_processing(
        env_meta=env_meta, camera_names=list(CAMERAS), camera_height=SIZE, camera_width=SIZE,
        reward_shaping=False, use_depth_obs=False,
    )


def sample(n_demos: int, n_frames: int, lengths: dict[int, int], seed: int) -> dict[int, list[int]]:
    """Fixed sample: n_demos spread over all demos; per demo t = 0, the last frame, and random ones."""
    rng = np.random.default_rng(seed)
    demos = np.linspace(0, len(lengths) - 1, n_demos).round().astype(int)
    out = {}
    for d in demos:
        T = lengths[int(d)]
        ts = {0, T - 1, *rng.choice(np.arange(1, T - 1), size=max(0, n_frames - 2), replace=False).tolist()}
        out[int(d)] = sorted(ts)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--demos", type=int, default=20)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep_worst", type=int, default=4)
    args = ap.parse_args()

    import mujoco
    import robosuite

    t0 = time.time()
    rows, worst = [], []
    with h5py.File(args.images, "r") as f:
        env_meta = json.loads(f["data"].attrs["env_args"])
        env = make_env(env_meta)
        lengths = {int(k.split("_")[1]): f[f"data/{k}/actions"].shape[0] for k in f["data"]}
        plan = sample(args.demos, args.frames, lengths, args.seed)
        for d, ts in plan.items():
            g = f[f"data/demo_{d}"]
            states = g["states"][()]
            # Same call order as extract_trajectory: model + initial state first, then states only.
            obs = env.reset_to({"states": states[0], "model": g.attrs["model_file"],
                                "ep_meta": g.attrs.get("ep_meta", None)})
            for t in ts:
                if t > 0:
                    obs = env.reset_to({"states": states[t]})
                for cam in CAMERAS:
                    new = obs[f"{cam}_image"]
                    old = g[f"obs/{cam}_image"][t]
                    diff = np.abs(new.astype(np.int16) - old.astype(np.int16))
                    row = {"demo": d, "t": t, "camera": cam, "max": int(diff.max()),
                           "mean": float(diff.mean()), "frac_diff": float((diff.max(-1) > 0).mean())}
                    rows.append(row)
                    worst.append((row["mean"], d, t, cam, old, new))
                    worst = sorted(worst, key=lambda w: -w[0])[: args.keep_worst]

    def agg(cam: str | None) -> dict:
        rs = [r for r in rows if cam is None or r["camera"] == cam]
        return {"frames": len(rs), "identical": sum(r["max"] == 0 for r in rs),
                "max_abs": max(r["max"] for r in rs), "mean_abs": float(np.mean([r["mean"] for r in rs])),
                "worst_mean_abs": max(r["mean"] for r in rs),
                "mean_frac_diff": float(np.mean([r["frac_diff"] for r in rs]))}

    report = {
        "images": args.images.name,
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "robosuite": robosuite.__version__, "mujoco": mujoco.__version__,
                "cpu": cpu_model(), "egl_probe_stub": EGL_PROBE["stub"]},
        "sample": {"demos": args.demos, "frames_per_demo": args.frames, "seed": args.seed},
        "summary": {"all": agg(None), **{cam: agg(cam) for cam in CAMERAS}},
        "seconds": round(time.time() - t0, 1),
        "per_frame": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        meta=np.array([f"demo_{d} t={t} {cam}" for _, d, t, cam, _, _ in worst]),
        stored=np.stack([w[4] for w in worst]), rerendered=np.stack([w[5] for w in worst]),
    )
    print(json.dumps(report["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
