"""GPU smoke for pi0 + LoRA on a CLAIX H100 (D16 deployment latency, #22). Not a latency result.

Checks, in order, that the accepted image runs the selected adapter checkpoint on the GPU:
  1. CUDA is visible (device, capability, driver via torch);
  2. the adapter loads on the local pi0_base snapshot with every parameter on the GPU;
  3. one real Square observation (seed 0, first start) goes through the saved preprocessor;
  4. predict_action_chunk with fixed noise gives a finite chunk; a few synchronized timings
     (warm-up and timed calls) and the peak GPU memory are printed as a first look only;
  5. the same input and noise on CPU (the evaluation path) give the same actions within bf16
     tolerance (max |delta| < 0.05 over the 8 executed steps), so GPU latency numbers describe the policy that was evaluated.
Writes one JSON file (--out). Run in the accepted image (jobs/pi0_gpu_smoke.sh).
"""
import argparse
import json
import time
from pathlib import Path

import torch

from franka_il.rollout import TASK, build_square_env, load_policy, policy_observation, reset_episode

WARMUP, TIMED = 3, 10
TOLERANCE = 0.05  # max |GPU - CPU| over the 8 executed steps, normalized space (agreed with the user)


def chunk(policy, batch, noise):
    with torch.inference_mode():
        return policy.predict_action_chunk(batch, noise=noise).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = {"checkpoint": str(args.checkpoint)}

    assert torch.cuda.is_available(), "CUDA not visible inside the container"
    report["cuda"] = {"device": torch.cuda.get_device_name(0),
                      "capability": list(torch.cuda.get_device_capability(0)),
                      "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                      "driver": torch.cuda.driver_version() if hasattr(torch.cuda, "driver_version") else None}
    print(json.dumps(report["cuda"]), flush=True)

    t = time.perf_counter()
    policy, pre, _ = load_policy(args.checkpoint, base_path=args.base, device="cuda")
    policy.to("cuda")
    devices = sorted({str(p.device) for p in policy.parameters()})
    report["load"] = {"seconds": round(time.perf_counter() - t, 1), "param_devices": devices,
                      "param_dtypes": sorted({str(p.dtype) for p in policy.parameters()}),
                      "num_inference_steps": policy.config.num_inference_steps,
                      "dtype": str(policy.config.dtype)}
    print(json.dumps(report["load"]), flush=True)
    assert devices == ["cuda:0"], f"parameters off the GPU: {devices}"

    env = build_square_env(args.dataset, 0, rgb=True, absolute=True)
    observation, _ = reset_episode(env)
    batch = pre(policy_observation(observation, TASK))
    cfg = policy.config
    gen = torch.Generator().manual_seed(0)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=gen)

    times = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(WARMUP + TIMED):
        torch.cuda.synchronize()
        t = time.perf_counter()
        gpu_actions = chunk(policy, batch, noise.cuda())
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(round((time.perf_counter() - t) * 1e3, 1))
    report["gpu_first_look_ms"] = {"warmup": WARMUP, "timed": times,
                                   "median": sorted(times)[len(times) // 2],
                                   "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                   "chunk_shape": list(gpu_actions.shape),
                                   "finite": bool(torch.isfinite(gpu_actions).all())}
    print(json.dumps(report["gpu_first_look_ms"]), flush=True)

    # Same weights, input and noise on CPU: the path every success rate was measured on.
    policy.to("cpu")
    policy.config.device = "cpu"
    cpu_batch = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in batch.items()}
    cpu_actions = chunk(policy, cpu_batch, noise)
    diff = (gpu_actions.cpu() - cpu_actions).abs()
    report["gpu_vs_cpu"] = {"space": "normalized policy output", "max_abs": round(diff.max().item(), 4),
                            "mean_abs": round(diff.mean().item(), 5),
                            "max_abs_first8": round(diff[:, :8].max().item(), 4), "tolerance": TOLERANCE}
    report["gpu_vs_cpu"]["pass"] = report["gpu_vs_cpu"]["max_abs_first8"] < TOLERANCE
    print(json.dumps(report["gpu_vs_cpu"]), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("wrote", args.out)
    if not report["gpu_vs_cpu"]["pass"]:
        raise SystemExit(f"GPU and CPU actions differ by {report['gpu_vs_cpu']['max_abs_first8']} >= {TOLERANCE}")


if __name__ == "__main__":
    main()
