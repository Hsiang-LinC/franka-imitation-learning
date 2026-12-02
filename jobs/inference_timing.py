"""Time policy inference and simulator steps on CPU, to decide where Square evaluation runs (#29, #14).

Runs inside the accepted LeRobot image (jobs/inference_timing.sh).
A. Policy: wall time of one action-chunk generation (policy.reset() + select_action) for LeRobot DP
   (DDPM 100 steps, and DDIM 10 steps as a reference) and ACT, with the #14 settings, per CPU thread
   count and batch size. Random weights and inputs: speed does not depend on values.
   Batch > 1 stands for several environments whose observations are stacked into one call.
B. Simulator: wall time of env.step for Square, replaying recorded demo actions, with and without
   84x84 agentview + eye-in-hand rendering (OSMesa), as used for policy observations.

Output JSON: versions, CPU, settings, per-case timings (median and all repeats, seconds).
"""
import argparse
import json
import os
import platform
import statistics
import time
import traceback

import h5py
import numpy as np
import torch

import lerobot
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

CAMERAS = ["observation.images.agentview", "observation.images.eye_in_hand"]
SIM_CAMERAS = ["agentview", "robot0_eye_in_hand"]
IMG, STATE, ACTION, REPEATS = 84, 9, 7, 3

# (policy, threads, batches): DP at 1 thread only with batch 1, to bound the job's run time.
CASES = [
    ("dp_ddpm100", 8, [1, 4, 16]), ("dp_ddpm100", 4, [1, 16]), ("dp_ddpm100", 1, [1]),
    ("dp_ddim10", 8, [1, 16]),
    ("act", 8, [1, 16]), ("act", 1, [1]),
]


def build(name):
    inp = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE,))}
    inp.update({k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMG, IMG)) for k in CAMERAS})
    out = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION,))}
    if name == "act":
        cfg = ACTConfig(chunk_size=40, n_action_steps=8, pretrained_backbone_weights=None,
                        input_features=inp, output_features=out)
        return ACTPolicy(cfg).eval()
    extra = {"noise_scheduler_type": "DDIM", "num_inference_steps": 10} if name == "dp_ddim10" else {}
    cfg = DiffusionConfig(n_obs_steps=2, horizon=16, n_action_steps=8, pretrained_backbone_weights=None,
                          input_features=inp, output_features=out, **extra)
    return DiffusionPolicy(cfg).eval()


def time_policy(policy, batch):
    obs = {"observation.state": torch.randn(batch, STATE),
           **{k: torch.rand(batch, 3, IMG, IMG) for k in CAMERAS}}
    times, shape = [], None
    for i in range(REPEATS + 1):  # first call is warm-up
        policy.reset()  # empty queues, so the next call generates a new chunk
        t = time.perf_counter()
        with torch.inference_mode():
            action = policy.select_action({k: v.clone() for k, v in obs.items()})
        if i:
            times.append(time.perf_counter() - t)
        shape = list(action.shape)
    return {"median_s": round(statistics.median(times), 4), "repeats_s": [round(x, 4) for x in times],
            "action_shape": shape}


def part_a():
    res, policies = [], {}
    for name, threads, batches in CASES:
        torch.set_num_threads(threads)
        policies.setdefault(name, build(name))
        for b in batches:
            try:
                r = {"policy": name, "threads": threads, "batch": b, **time_policy(policies[name], b)}
            except Exception:
                r = {"policy": name, "threads": threads, "batch": b, "error": traceback.format_exc()}
            print(json.dumps(r), flush=True)
            res.append(r)
    return res


def part_b(dataset, n_demos):
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset)
    envs = {
        "no_render": EnvUtils.create_env_from_metadata(env_meta=env_meta, render=False,
                                                       render_offscreen=False, use_image_obs=False),
        "render_84x84_2cams": EnvUtils.create_env_for_data_processing(
            env_meta=env_meta, camera_names=SIM_CAMERAS, camera_height=IMG, camera_width=IMG,
            reward_shaping=False),
    }
    with h5py.File(dataset, "r") as f:
        names = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))[:n_demos]
        actions = [f[f"data/{n}/actions"][()] for n in names]
    res = {"demos": names, "steps": int(sum(len(a) for a in actions))}
    for key, env in envs.items():
        step_t, reset_t, obs_keys = [], [], None
        for acts in actions:
            t = time.perf_counter()
            env.reset()
            reset_t.append(time.perf_counter() - t)
            for a in acts:
                t = time.perf_counter()
                obs, _, _, _ = env.step(a)
                step_t.append(time.perf_counter() - t)
            obs_keys = sorted(obs.keys())
        res[key] = {"step_median_ms": round(1e3 * statistics.median(step_t), 3),
                    "step_mean_ms": round(1e3 * float(np.mean(step_t)), 3),
                    "step_p95_ms": round(1e3 * float(np.percentile(step_t, 95)), 3),
                    "reset_median_s": round(statistics.median(reset_t), 4), "obs_keys": obs_keys}
        print(key, json.dumps({k: v for k, v in res[key].items() if k != "obs_keys"}), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Square low_dim_v15.hdf5 (env metadata + demo actions)")
    ap.add_argument("--demos", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    report = {"versions": {"lerobot": getattr(lerobot, "__version__", "?"), "torch": torch.__version__,
                           "python": platform.python_version()},
              "cpu": cpu, "cpus_allowed": len(os.sched_getaffinity(0)),
              "setting": {"img": IMG, "cameras": CAMERAS, "act": "chunk_size 40, n_action_steps 8",
                          "dp": "horizon 16, n_action_steps 8, n_obs_steps 2", "repeats": REPEATS,
                          "note": "random weights and inputs; one select_action after reset = one chunk"}}
    try:
        report["policy"] = part_a()
    except Exception:
        report["policy_error"] = traceback.format_exc()
    try:
        report["sim"] = part_b(args.dataset, args.demos)
    except Exception:
        report["sim_error"] = traceback.format_exc()
        print(report["sim_error"], flush=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", args.out)
    return 1 if any(k.endswith("_error") for k in report) else 0


if __name__ == "__main__":
    raise SystemExit(main())
