"""GPU inference latency of the evaluated pi0 + LoRA policy on one GPU (D16 latency card, #22).

Runs on one RunPod RTX 4090 (cloud/entrypoint.sh, mode pi0latency) since 2026-12-09; the CLAIX
H100 wrapper jobs/pi0_latency.sh still works where CLAIX is reachable.

Question it answers: how long does one 50-step action chunk take, where does the time go, and
which output-preserving speed-ups (LoRA merge, torch.compile) keep the actions unchanged?

Levels (Part A of the card), each timed at 10, 5 and 1 Euler steps (Part B latency; Part B
success comes from the CPU evaluator, jobs/eval_square_policy.sh with FLOW=N):
  eager          LoRA unmerged, eager PyTorch (the evaluated policy, reference outputs)
  merged         LoRA folded into the base weights (franka_il.rollout.merge_lora_layers)
  merged+compile merged, then sample_actions wrapped in torch.compile (LeRobot's compile_mode)
The levels run in this order on one loaded policy, so the base model is loaded once.

Protocol: 20 observations (first frame of seed-0 resets 0..19), fixed noise per observation.
Per (level, steps): 10 warm-up calls, then 200 timed predict_action_chunk calls cycling through
the observations, each bracketed by torch.cuda.synchronize(); median / p95 / p99 in ms, peak
memory. Preprocessing (CPU tensors -> tokenized GPU batch) and postprocessing (unnormalize one
action) are timed separately, once per observation.

Agreement rule (agreed with the user): a level is kept only if, for every observation and step
count, its actions differ from the eager actions at the same step count by max |delta| < 0.05
over the 8 executed steps (normalized space, as in jobs/pi0_gpu_smoke.py). Otherwise its
timings are reported but flagged "dropped".

Writes one JSON file (--out). Run in the accepted image (cloud/entrypoint.sh pi0latency, or jobs/pi0_latency.sh).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from franka_il.rollout import (TASK, build_square_env, load_policy, merge_lora_layers, policy_observation,
                               reset_episode)

N_OBS, WARMUP, TIMED = 20, 10, 200
STEPS = (10, 5, 1)
TOLERANCE = 0.05
EXECUTED = 8


def sync_ms(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1e3


def stats(ms):
    ms = np.asarray(ms)
    return {"n": len(ms), "median": round(float(np.median(ms)), 2),
            "p95": round(float(np.percentile(ms, 95)), 2), "p99": round(float(np.percentile(ms, 99)), 2),
            "min": round(float(ms.min()), 2), "max": round(float(ms.max()), 2)}


def chunks(policy, batches, noises):
    with torch.inference_mode():
        # clone(): under max-autotune the compiled function replays CUDA graphs, whose output buffers
        # are overwritten by the next call (pod 72842js226gs1c failed here on 2026-12-09).
        return [policy.predict_action_chunk(b, noise=n).float().clone() for b, n in zip(batches, noises)]


def time_level(policy, batches, noises):
    """Warm-up and timed calls at every step count; returns timings and the actions per count."""
    out = {}
    for steps in STEPS:
        policy.config.num_inference_steps = steps
        t0 = time.perf_counter()
        actions = chunks(policy, batches, noises)  # first calls: include compilation if any
        first_pass_s = time.perf_counter() - t0
        ms = []
        with torch.inference_mode():
            for i in range(WARMUP + TIMED):
                k = i % len(batches)
                _, t = sync_ms(lambda: policy.predict_action_chunk(batches[k], noise=noises[k]))
                if i >= WARMUP:
                    ms.append(t)
        out[steps] = {"first_pass_s": round(first_pass_s, 1), "ms": stats(ms), "actions": actions}
        print(f"  steps {steps:2d}: median {out[steps]['ms']['median']} ms, p99 {out[steps]['ms']['p99']} ms, "
              f"first pass {first_pass_s:.1f} s", flush=True)
    policy.config.num_inference_steps = 10
    return out


def agreement(ref, other):
    worst = max((a[:, :EXECUTED] - b[:, :EXECUTED]).abs().max().item() for a, b in zip(ref, other))
    return round(worst, 4)


def dtype_census(policy):
    """Parameter count per dtype and top-level module (which parts stay float32)."""
    census = {}
    for name, p in policy.named_parameters():
        key = f"{str(p.dtype).replace('torch.', '')}"
        part = next((s for s in ("vision_tower", "multi_modal_projector", "language_model", "gemma_expert")
                     if s in name), "other")
        census.setdefault(key, {}).setdefault(part, 0)
        census[key][part] += p.numel()
    return census


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA not visible inside the container"
    report = {"checkpoint": str(args.checkpoint),
              "protocol": {"observations": N_OBS, "warmup": WARMUP, "timed": TIMED, "steps": list(STEPS),
                           "tolerance": TOLERANCE, "executed": EXECUTED, "batch": 1},
              "cuda": {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                       "torch_cuda": torch.version.cuda}}

    t = time.perf_counter()
    policy, pre, post = load_policy(args.checkpoint, base_path=args.base, device="cuda")
    policy.to("cuda")
    report["load_s"] = round(time.perf_counter() - t, 1)
    report["dtype_census"] = dtype_census(policy)
    print("load", report["load_s"], "s;", json.dumps(report["dtype_census"]), flush=True)

    # Observations and their preprocessing cost (tokenization, normalization, host -> device).
    env = build_square_env(args.dataset, 0, rgb=True, absolute=True)
    raw = []
    for _ in range(N_OBS):
        observation, _ = reset_episode(env)
        raw.append(policy_observation(observation, TASK))
    batches, pre_ms = [], []
    for r in raw:
        b, t = sync_ms(lambda: pre(dict(r)))
        batches.append(b)
        pre_ms.append(t)
    gen = torch.Generator().manual_seed(0)
    cfg = policy.config
    noises = [torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=gen).cuda() for _ in range(N_OBS)]

    levels = {}
    print("level eager", flush=True)
    torch.cuda.reset_peak_memory_stats()
    eager = time_level(policy, batches, noises)
    levels["eager"] = eager

    post_ms = [sync_ms(lambda: post(a[:, 0]))[1] for a in eager[10]["actions"]]
    report["pre_ms"], report["post_ms"] = stats(pre_ms[1:]), stats(post_ms[1:])  # first call warms up

    print("level merged", flush=True)
    report["merged_layers"] = merge_lora_layers(policy)
    levels["merged"] = time_level(policy, batches, noises)

    print(f"level merged+compile ({cfg.compile_mode})", flush=True)
    try:
        policy.model.sample_actions = torch.compile(policy.model.sample_actions, mode=cfg.compile_mode)
        levels["merged+compile"] = time_level(policy, batches, noises)
    except Exception as e:  # record and keep the other levels
        report["compile_error"] = f"{type(e).__name__}: {e}"[:500]
        print("compile failed:", report["compile_error"], flush=True)
    report["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    report["levels"] = {}
    for name, res in levels.items():
        row = {}
        for steps, r in res.items():
            row[str(steps)] = {"ms": r["ms"], "first_pass_s": r["first_pass_s"],
                               "max_abs_vs_eager": agreement(eager[steps]["actions"], r["actions"])}
        row["kept"] = all(v["max_abs_vs_eager"] < TOLERANCE for v in row.values())
        report["levels"][name] = row
    # Euler steps change the function: how far is each count from the 10-step eager actions?
    report["steps_vs_10"] = {str(s): agreement(eager[10]["actions"], eager[s]["actions"]) for s in STEPS}
    # Prefix vs denoising: least-squares line through the eager medians, t(n) = prefix + n * step.
    n = np.array(STEPS, dtype=float)
    med = np.array([eager[s]["ms"]["median"] for s in STEPS])
    step_ms, prefix_ms = np.polyfit(n, med, 1)
    report["split_estimate_ms"] = {"prefix_and_overhead": round(float(prefix_ms), 1),
                                   "per_euler_step": round(float(step_ms), 2),
                                   "max_residual": round(float(np.abs(med - (prefix_ms + step_ms * n)).max()), 2)}
    print(json.dumps({k: report[k] for k in ("levels", "steps_vs_10", "split_estimate_ms", "pre_ms", "post_ms",
                                             "peak_mem_gib")}, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
