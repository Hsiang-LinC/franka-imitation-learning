"""Record real tensor shapes and parameter counts of LeRobot ACT and Diffusion Policy for our
Square setting (two 84x84 cameras, 9-D state, 7-D action), to check notebook 04's computed shapes.

Runs inside the accepted LeRobot image (jobs/policy_shapes.sh). Builds both policies with the
#14 execution settings, then runs one training forward (loss) and one inference call
(select_action) on random inputs, with forward hooks on every module up to depth 3
(U-Net levels up to depth 5), keyword arguments included. Random weights and inputs are enough: shapes do not
depend on values. ACT's ImageNet weights are not loaded (no download on compute nodes);
this changes no shape.

Output JSON: versions, LeRobot config defaults, the configs used, parameter counts, and per
phase {module: {"calls", "in", "out"}} with the shapes of the first call.
"""
import argparse
import dataclasses
import json
import time
import traceback

import torch

import lerobot
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

CAMERAS = ["observation.images.agentview", "observation.images.eye_in_hand"]  # dataset keys
IMG, STATE, ACTION, BATCH = 84, 9, 7, 2
MAX_DEPTH = 3  # module names with at most 3 parts ...
DEEP = ("diffusion.unet.down_modules", "diffusion.unet.mid_modules", "diffusion.unet.up_modules")  # ... except U-Net levels (5)


def features():
    inp = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE,))}
    inp.update({k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMG, IMG)) for k in CAMERAS})
    return inp, {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION,))}


def shape(x):
    if torch.is_tensor(x):
        return list(x.shape)
    if isinstance(x, (list, tuple)):
        return [shape(v) for v in x]
    if isinstance(x, dict):
        return {str(k): shape(v) for k, v in x.items()}
    return None if x is None else type(x).__name__


def config_dict(cfg):
    out = {}
    for f in dataclasses.fields(cfg):
        v = getattr(cfg, f.name)
        try:
            json.dumps(v)
            out[f.name] = v
        except TypeError:
            out[f.name] = str(v)
    return out


def params(policy):
    count = lambda m: sum(p.numel() for p in m.parameters())
    out = {"total": count(policy)}
    for name, mod in policy.named_modules():
        if 1 <= name.count(".") + 1 <= 2 and name:
            out[name] = count(mod)
    return out


class Recorder:
    def __init__(self, policy):
        self.log = {}
        for name, mod in policy.named_modules():
            depth = name.count(".") + 1
            if name and (depth <= MAX_DEPTH or (name.startswith(DEEP) and depth <= 5)):
                mod.register_forward_hook(self.hook(name), with_kwargs=True)

    def hook(self, name):
        def fn(mod, args, kwargs, out):
            rec = self.log.setdefault(name, {"calls": 0, "type": type(mod).__name__})
            rec["calls"] += 1
            if rec["calls"] == 1:
                rec["in"], rec["out"] = shape(args), shape(out)
                if kwargs:
                    rec["kwargs"] = shape(kwargs)
        return fn

    def take(self):
        log, self.log = self.log, {}
        return log


def run(name, policy, train_batch, obs):
    res = {"params": params(policy)}
    rec = Recorder(policy)
    try:
        policy.train()
        t = time.time()
        loss, info = policy.forward(train_batch)
        res["train"] = {"loss": float(loss.detach()), "info": {k: (float(v) if torch.is_tensor(v) or isinstance(v, float) else str(v))
                                                       for k, v in (info or {}).items()},
                        "seconds": round(time.time() - t, 2), "modules": rec.take()}
    except Exception:
        res["train_error"] = traceback.format_exc()
        rec.take()
    try:
        policy.eval()
        policy.reset()
        t = time.time()
        with torch.no_grad():
            action = policy.select_action(obs)
        res["infer"] = {"select_action_out": shape(action), "seconds": round(time.time() - t, 2),
                        "modules": rec.take()}
        if hasattr(policy, "_queues"):
            res["infer"]["queues"] = {k: len(q) for k, q in policy._queues.items()}
        if hasattr(policy, "_action_queue"):
            res["infer"]["action_queue"] = len(policy._action_queue)
    except Exception:
        res["infer_error"] = traceback.format_exc()
    print(f"{name}: params {res['params']['total']:,}, errors: "
          f"{[k for k in res if k.endswith('_error')] or 'none'}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    inp, outp = features()
    B = BATCH

    act_cfg = ACTConfig(chunk_size=40, n_action_steps=8, pretrained_backbone_weights=None,
                        input_features=inp, output_features=outp)
    dp_cfg = DiffusionConfig(n_obs_steps=2, horizon=16, n_action_steps=8,
                             input_features=inp, output_features=outp)

    def imgs(*lead):
        return {k: torch.rand(*lead, 3, IMG, IMG) for k in CAMERAS}

    act_train = {"observation.state": torch.randn(B, STATE), **imgs(B),
                 "action": torch.randn(B, 40, ACTION), "action_is_pad": torch.zeros(B, 40, dtype=torch.bool)}
    dp_train = {"observation.state": torch.randn(B, 2, STATE), **imgs(B, 2),
                "action": torch.randn(B, 16, ACTION), "action_is_pad": torch.zeros(B, 16, dtype=torch.bool)}
    obs = {"observation.state": torch.randn(1, STATE), **imgs(1)}

    report = {
        "versions": {"lerobot": getattr(lerobot, "__version__", "?"), "torch": torch.__version__},
        "setting": {"cameras": CAMERAS, "img": IMG, "state": STATE, "action": ACTION, "train_batch": B,
                    "note": "random weights and inputs; ACT backbone without ImageNet weights"},
        "defaults": {"ACTConfig": config_dict(ACTConfig()), "DiffusionConfig": config_dict(DiffusionConfig())},
        "used": {"ACT": config_dict(act_cfg), "DP": config_dict(dp_cfg)},
    }
    for key, build, train_batch, cfg in [("ACT", ACTPolicy, act_train, act_cfg), ("DP", DiffusionPolicy, dp_train, dp_cfg)]:
        try:
            report[key] = run(key, build(cfg), train_batch, {k: v.clone() for k, v in obs.items()})
        except Exception:
            report[key] = {"build_error": traceback.format_exc()}
            print(f"{key}: build failed", flush=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
