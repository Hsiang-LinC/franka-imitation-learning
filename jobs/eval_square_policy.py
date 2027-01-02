"""Closed-loop Square evaluation of one LeRobot ACT or Diffusion Policy checkpoint (D14, #14).

Question it answers: on the phase-1 starts of one reset seed, how often does the checkpoint
solve Square within the horizon, and how do its failures end (franka_il.failure_modes)?

Each run covers a block of episodes [first, first + count) of one reset seed, so a slow policy
can be split over a Slurm array. Episode i always faces phase-1 start i: the resets before the
block are replayed without a policy (they only consume the placement draws), and the policy's
torch generator is seeded per episode (seed * 1000 + i), so a block's results do not depend on
the layout.

The action mode comes from the checkpoint's output action shape (franka_il.rollout.action_mode):
7-D delta actions run on the dataset's delta OSC; 10-D absolute actions (position, rot6d,
gripper; D15) are converted to 7-D and run on an absolute OSC, without per-step clipping. Saved
actions are the executed 7-D simulator actions in both modes; eval.json records the mode.

Input:  a local ``pretrained_model`` (or ``pretrained_model_ema``) folder and the Square dataset
        (environment metadata only).
Output: <out>/eval.json (versions, checkpoint provenance, settings, per-episode rows with the
        failure facts, stage and cause tags) and <out>/states/epNNN.npz per episode (franka_il.rollout
        save_episode: re-render clips or re-classify offline).
Pass:   every episode's initial-state hash equals the phase-1 hash in
        results/square_eval_episodes.csv (exit 1 otherwise). Success rates are results.

Usage (accepted container, 4 CPU threads):
    python3 jobs/eval_square_policy.py --checkpoint <dir>/pretrained_model --dataset <low_dim_v15.hdf5> \
        --seed 0 --first 0 --count 50 --out <run dir> [--ddim [STEPS] | --flow_steps N] [--provenance '{"repo": ...}']
"""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from franka_il.failure_modes import CAUSES, STAGES, THRESHOLDS_PATH, load_thresholds
from franka_il.lerobot_convert import TASK
from franka_il.rollout import (
    action_mode, build_square_env, controller_input_type, enable_rtc, episode_record, initial_state_hash,
    load_episode, load_policy, reset_episode, run_delayed_episode, run_episode, save_episode,
)

PHASE1 = Path(__file__).resolve().parents[1] / "results/square_eval_episodes.csv"


def phase1_hashes(seed):
    hashes = {}
    with PHASE1.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["seed"]) == seed:
                hashes.setdefault(int(row["episode"]), row["init_sha1"])
    return hashes


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weights_sha256(checkpoint, base):
    """Checksums of the evaluated weights: the model, or a LoRA adapter plus its base snapshot."""
    if (checkpoint / "adapter_model.safetensors").is_file():
        return {"adapter_sha256": sha256(checkpoint / "adapter_model.safetensors"),
                "base_folder": base.name, "base_sha256": sha256(base / "model.safetensors")}
    return {"model_sha256": sha256(checkpoint / "model.safetensors")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="phase-1 reset seed (0 selection, 1 report)")
    parser.add_argument("--first", type=int, default=0, help="first episode index of this block")
    parser.add_argument("--count", type=int, default=50, help="episodes in this block")
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--ddim", type=int, nargs="?", const=10, default=None, metavar="STEPS",
                        help="DP only: DDIM with STEPS inference steps (default 10) on the same weights")
    parser.add_argument("--flow_steps", type=int, default=None, metavar="STEPS",
                        help="pi0 only: Euler steps of the flow (default: the checkpoint's 10; D16 latency)")
    parser.add_argument("--method", choices=("sync", "async", "rtc"), default=None,
                        help="pi0 only: simulate inference delay with this way of joining chunks (#39)")
    parser.add_argument("--delay", type=int, default=0, help="inference delay in 50 ms control steps")
    parser.add_argument("--nut_speed", type=float, default=0.0, metavar="CM_PER_S",
                        help="with --method: slide the nut along y at this speed until it is lifted (#39)")
    parser.add_argument("--limited", action="store_true",
                        help="with --method: interpolate the targets and limit the torque rate (#44)")
    parser.add_argument("--kp", type=float, default=None,
                        help="with --method: controller stiffness instead of the dataset's 150 (#45)")
    parser.add_argument("--n_action_steps", type=int, default=8,
                        help="required executed steps per prediction (checked against the config)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--base", type=Path, default=None,
                        help="pi0 LoRA adapter checkpoints: local snapshot of the base model (lerobot/pi0_base)")
    parser.add_argument("--provenance", default="{}", help="JSON object stored as-is (repo, tag, commit)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    expected = phase1_hashes(args.seed)
    episodes = range(args.first, args.first + args.count)
    if not set(episodes) <= set(expected):
        raise SystemExit(f"episodes {args.first}..{episodes[-1]} are not all in {PHASE1.name}")
    thresholds = load_thresholds()
    config = json.loads((args.checkpoint / "config.json").read_text())
    if config.get("n_action_steps") != args.n_action_steps:
        raise SystemExit(f"checkpoint executes {config.get('n_action_steps')} steps, expected {args.n_action_steps}")
    mode = action_mode(config)
    absolute = mode == "absolute"
    policy, pre, post = load_policy(args.checkpoint, ddim=args.ddim is not None,
                                    ddim_steps=10 if args.ddim is None else args.ddim,
                                    flow_steps=args.flow_steps, base_path=args.base)
    task = TASK if config["type"] == "pi0" else None  # language prompt, as in the dataset (D16)
    if action_mode(policy.config) != mode:
        raise SystemExit("config.json and the loaded policy disagree on the action shape")
    if args.method == "rtc":
        enable_rtc(policy, args.delay)
    env = build_square_env(args.dataset, args.seed, rgb=True, absolute=absolute)
    print(f"action mode {mode}: policy {policy.config.output_features['action'].shape[0]}-D, "
          f"OSC input_type {controller_input_type(env)}", flush=True)
    for _ in range(args.first):  # consume the earlier starts' placement draws
        reset_episode(env)

    states_dir = args.out / "states"
    rows, mismatched = [], []
    for i in episodes:
        torch.manual_seed(args.seed * 1000 + i)
        t0 = time.time()
        if args.method:
            episode = run_delayed_episode(env, policy, pre, post, method=args.method, delay=args.delay,
                                          horizon=args.horizon, task=task, nut_speed=args.nut_speed / 100,
                                          limited=args.limited, kp=args.kp)
        else:
            episode = run_episode(env, policy, pre, post, horizon=args.horizon, absolute=absolute, task=task)
        seconds = round(time.time() - t0, 1)
        sha = initial_state_hash(episode["initial_state"])
        if sha != expected[i]:
            mismatched.append(i)
        save_episode(states_dir / f"ep{i:03d}.npz", episode)
        rows.append({"episode": i, "success": episode["success"], "steps": episode["steps"],
                     "seconds": seconds})
        print(f"episode {i}: {'success' if episode['success'] else 'failure'} after "
              f"{episode['steps']} steps, {seconds} s, start {sha}", flush=True)

    # Classify after all rollouts: replaying states overwrites the env's simulator state.
    for row in rows:
        episode = load_episode(states_dir / f"ep{row['episode']:03d}.npz")
        row.update(episode_record(env, episode, thresholds))
        row["phase1_init_sha1_match"] = row["init_state_sha1"] == expected[row["episode"]]

    import lerobot
    import mujoco
    import robosuite

    report = {
        "versions": {"lerobot": lerobot.__version__, "torch": torch.__version__,
                     "robosuite": robosuite.__version__, "mujoco": mujoco.__version__,
                     "python": platform.python_version()},
        "checkpoint": {**json.loads(args.provenance), "folder": args.checkpoint.name,
                       "type": config["type"], "action_mode": mode,
                       **weights_sha256(args.checkpoint, args.base)},
        "settings": {"action_mode": mode, "osc_input_type": controller_input_type(env),
                     "seed": args.seed, "first": args.first, "count": args.count,
                     "horizon": args.horizon, "n_action_steps": config.get("n_action_steps"),
                     "sampler": (f"DDIM {args.ddim}" if args.ddim is not None else
                                 f"{config.get('noise_scheduler_type')} {config.get('num_inference_steps')}")
                     if config["type"] == "diffusion" else
                     f"Euler {policy.config.num_inference_steps}" if config["type"] == "pi0" else None,
                     "method": args.method, "delay": args.delay, "nut_speed_cm_s": args.nut_speed,
                     "limited": args.limited, "kp": args.kp,
                     "threads": args.threads, "torch_seed": "seed * 1000 + episode"},
        "failure_thresholds": {"file": THRESHOLDS_PATH.name,
                               "sha256": sha256(THRESHOLDS_PATH)},
        "n_success": sum(r["success"] for r in rows),
        "n_episodes": len(rows),
        "stages": {name: sum(r["stage"] == name for r in rows) for name in STAGES},
        "cause_tags": {cause: sum(bool(r[cause]) for r in rows) for cause in CAUSES},
        "paired_with_phase1": not mismatched,
        "episodes": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{mode}: {report['n_success']}/{report['n_episodes']} success, stages {report['stages']}, causes {report['cause_tags']}, "
          f"paired with phase 1: {report['paired_with_phase1']}")
    return 1 if mismatched else 0


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    raise SystemExit(main())
