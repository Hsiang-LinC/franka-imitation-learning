"""CPU feasibility of pretrained pi0 / pi05 (LeRobot 0.7.0) for Square closed-loop evaluation on CLAIX.

Runs inside the accepted LeRobot image (jobs/pi0_cpu_feasibility.sh); one process per (policy, dtype),
so peak RSS and load time are clean per case.
  --case POLICY:DTYPE   load lerobot/{pi0,pi05}_base from a local snapshot with our Square features
                        (two 84x84 cameras, state 9, action 7) via the upstream API
                        (PI0Policy.from_pretrained(path, config=...)), then time predict_action_chunk
                        at batch 1 per thread count. Writes one JSON part file.
  --combine PARTS...    merge part files, add the per-episode projection, write the final JSON.

Language tokens: the PaliGemma tokenizer (google/paligemma-3b-pt-224) is gated and not accepted for this
account, so the policy is fed token ids directly (what the upstream TokenizerProcessorStep would produce):
random ids padded to tokenizer_max_length (pi0 48, pi05 200) with an attention mask. The model always
processes the full padded length, so timing does not depend on the ids. Normalization (pre/post processors)
is skipped: it is elementwise on 9/7-dim vectors and negligible. Random images and state: speed does not
depend on values.
"""
import argparse
import contextlib
import io
import json
import os
import platform
import resource
import statistics
import time
import traceback

import torch

CAMERAS = ["observation.images.agentview", "observation.images.eye_in_hand"]
IMG, STATE, ACTION = 84, 9, 7
TASK = "Pick up the square nut and place it onto the square peg."  # dataset meta/tasks.parquet
N_ACTION_STEPS = 8  # executed steps per chunk in our evaluation
WARMUP, REPEATS, CASE_BUDGET_S = 2, 5, 420


def rss_gib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)  # ru_maxrss in KiB


def load(policy_name, dtype, ckpt):
    from lerobot.configs.types import FeatureType, PolicyFeature
    if policy_name == "pi0":
        from lerobot.policies.pi0.configuration_pi0 import PI0Config as Cfg
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy as Pol
    else:
        from lerobot.policies.pi05.configuration_pi05 import PI05Config as Cfg
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as Pol
    cfg = Cfg.from_pretrained(ckpt)
    base_features = {k: list(v.shape) for k, v in cfg.input_features.items()}
    cfg.input_features = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE,)),
                          **{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMG, IMG)) for k in CAMERAS}}
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION,))}
    cfg.device = "cpu"
    cfg.dtype = getattr(torch, dtype)
    cfg.n_action_steps = N_ACTION_STEPS
    log = io.StringIO()
    t = time.perf_counter()
    with contextlib.redirect_stdout(log):
        policy = Pol.from_pretrained(ckpt, config=cfg, strict=True)
    load_s = time.perf_counter() - t
    text = log.getvalue()
    policy.eval()
    params = sum(p.numel() for p in policy.parameters())
    dtypes = sorted({str(p.dtype) for p in policy.parameters()})
    info = {"load_s": round(load_s, 1), "params": params, "param_dtypes": dtypes,
            "all_keys_loaded": "All keys loaded successfully!" in text,
            "load_log_tail": [l for l in text.splitlines() if l.strip()][-4:],
            "base_input_features": base_features,
            "tokenizer_max_length": cfg.tokenizer_max_length, "chunk_size": cfg.chunk_size,
            "num_inference_steps": cfg.num_inference_steps, "image_resolution": list(cfg.image_resolution)}
    return policy, info


def batch_for(policy):
    n_tok = policy.config.tokenizer_max_length
    n_real = min(24, n_tok)  # pi0 prompt is ~15 tokens; only the padded length matters for compute
    tokens = torch.zeros(1, n_tok, dtype=torch.long)
    tokens[0, :n_real] = torch.randint(2, 256000, (n_real,))
    mask = torch.zeros(1, n_tok, dtype=torch.bool)
    mask[0, :n_real] = True
    return {"observation.state": torch.randn(1, STATE),
            **{k: torch.rand(1, 3, IMG, IMG) for k in CAMERAS},
            "observation.language.tokens": tokens, "observation.language.attention_mask": mask,
            "task": [TASK]}


def time_case(policy, threads):
    torch.set_num_threads(threads)
    batch = batch_for(policy)
    times, shape, t_case = [], None, time.perf_counter()
    for i in range(WARMUP + REPEATS):
        t = time.perf_counter()
        with torch.inference_mode():
            actions = policy.predict_action_chunk({k: (v.clone() if torch.is_tensor(v) else v)
                                                   for k, v in batch.items()})
        dt = time.perf_counter() - t
        shape = list(actions.shape)
        if i >= WARMUP:
            times.append(dt)
        print(json.dumps({"threads": threads, "call": i, "s": round(dt, 3)}), flush=True)
        if i >= WARMUP + 2 and time.perf_counter() - t_case > CASE_BUDGET_S:
            break
    return {"threads": threads, "median_s": round(statistics.median(times), 3),
            "min_s": round(min(times), 3), "max_s": round(max(times), 3),
            "repeats_s": [round(x, 3) for x in times], "warmup": WARMUP, "chunk_shape": shape,
            "finite": bool(torch.isfinite(actions.float()).all())}


def run_case(case, ckpt_root, threads, out):
    policy_name, dtype = case.split(":")
    res = {"policy": policy_name, "dtype": dtype, "checkpoint": f"lerobot/{policy_name}_base"}
    try:
        policy, info = load(policy_name, dtype, os.path.join(ckpt_root, f"{policy_name}_base"))
        res.update(info, rss_after_load_gib=rss_gib())
        print(json.dumps(res), flush=True)
        res["timing"] = []
        for th in threads:
            try:
                res["timing"].append(time_case(policy, th))
            except Exception:
                res["timing"].append({"threads": th, "error": traceback.format_exc()})
            print(json.dumps(res["timing"][-1]), flush=True)
    except Exception:
        res["error"] = traceback.format_exc()
        print(res["error"], flush=True)
    res["peak_rss_gib"] = rss_gib()
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return 1 if "error" in res else 0


def combine(parts, timing_json, episodes, steps, out, meta):
    sim = json.load(open(timing_json))["sim"]["render_84x84_2cams"]
    step_s, reset_s = sim["step_median_ms"] / 1e3, sim["reset_median_s"]
    n_inf = -(-steps // N_ACTION_STEPS)  # chunks per episode
    cases = [json.load(open(p)) if os.path.exists(p) else {"part": os.path.basename(p), "error": "no part file (process killed, e.g. OOM)"} for p in parts]
    proj = []
    for c in cases:
        for t in c.get("timing", []):
            if "median_s" not in t:
                continue
            ep_s = n_inf * t["median_s"] + steps * step_s + reset_s
            proj.append({"policy": c["policy"], "dtype": c["dtype"], "threads": t["threads"],
                         "inference_median_s": t["median_s"],
                         "episode_wall_s": round(ep_s, 1),
                         "inference_share": round(n_inf * t["median_s"] / ep_s, 3),
                         "eval_wall_h_one_job": round(episodes * ep_s / 3600, 2),
                         "eval_core_h": round(episodes * ep_s / 3600 * t["threads"], 1)})
    report = {**meta,
              "setting": {"cameras": CAMERAS, "img": IMG, "state": STATE, "action": ACTION, "batch": 1,
                          "task": TASK, "warmup_calls": WARMUP, "max_timed_calls": REPEATS,
                          "note": ("pretrained weights; random images/state; token ids fed directly (gated "
                                   "tokenizer), padded to tokenizer_max_length; normalization processors skipped; "
                                   "one predict_action_chunk = one chunk (10 flow-matching steps)")},
              "cases": cases,
              "projection": {"assumptions": {"episodes": episodes, "steps_per_episode": steps,
                                             "executed_steps_per_chunk": N_ACTION_STEPS,
                                             "inferences_per_episode": n_inf,
                                             "env_step_s": step_s, "env_reset_s": reset_s,
                                             "env_source": "results/inference_timing.json sim.render_84x84_2cams",
                                             "core_h": "wall h x threads (cores billed = threads); "
                                                       "memory-based billing not included; upper bound since "
                                                       "episodes use full steps_per_episode"},
                             "rows": proj}}
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report["projection"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", help="POLICY:DTYPE, e.g. pi0:float32")
    ap.add_argument("--ckpt_root", help="dir holding pi0_base/ and pi05_base/ snapshots")
    ap.add_argument("--threads", default="8,16")
    ap.add_argument("--combine", nargs="*")
    ap.add_argument("--timing_json", default="results/inference_timing.json")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--revisions", default="", help="json: repo -> commit, recorded in the report")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    if args.combine:
        import lerobot
        import transformers
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
        meta = {"versions": {"lerobot": getattr(lerobot, "__version__", "?"), "torch": torch.__version__,
                             "transformers": transformers.__version__, "python": platform.python_version()},
                "cpu": cpu, "cpus_allowed": len(os.sched_getaffinity(0)),
                "hub_revisions": json.loads(args.revisions or "{}")}
        combine(args.combine, args.timing_json, args.episodes, args.steps, args.out, meta)
        return 0
    return run_case(args.case, args.ckpt_root, [int(x) for x in args.threads.split(",")], args.out)


if __name__ == "__main__":
    raise SystemExit(main())
