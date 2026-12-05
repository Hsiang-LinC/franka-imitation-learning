"""Exercise saved LeRobot policies against Square without training."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import imageio.v2 as imageio
import lerobot
import numpy as np
import torch
from diffusers import DDIMScheduler
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors

from franka_il.lerobot_convert import FPS, features
from franka_il.rollout import (
    build_square_env, initial_state_hash, load_policy, render_episode, run_episode,
)


def save_test_checkpoint(policy, path):
    features_by_key = policy.config.input_features | policy.config.output_features
    stats = {}
    for key, feature in features_by_key.items():
        stat_shape = (feature.shape[0], 1, 1) if feature.type == FeatureType.VISUAL else feature.shape
        stats[key] = {
            "mean": torch.zeros(stat_shape),
            "std": torch.full(stat_shape, 0.1),
            "min": torch.full(stat_shape, -0.1),
            "max": torch.full(stat_shape, 0.1),
        }
    pre, post = make_pre_post_processors(policy.config, dataset_stats=stats)
    policy.save_pretrained(path)
    pre.save_pretrained(path, config_filename="policy_preprocessor.json")
    post.save_pretrained(path, config_filename="policy_postprocessor.json")


def check_rollout(dataset, checkpoint, *, ddim=False):
    env = build_square_env(dataset, seed=0, rgb=True)
    policy, pre, post = load_policy(checkpoint, ddim=ddim)
    prediction_times = []
    predict = policy.predict_action_chunk

    def observe_prediction(*args, **kwargs):
        prediction_times.append(env.env.sim.data.time)
        return predict(*args, **kwargs)

    with patch.object(policy, "predict_action_chunk", side_effect=observe_prediction):
        episode = run_episode(env, policy, pre, post, horizon=9)

    assert episode["steps"] == 9
    assert episode["actions"].shape == (9, 7)
    assert episode["states"].shape[0] == 10
    np.testing.assert_allclose(prediction_times, episode["states"][[0, 8], 0], atol=1e-8)
    assert episode["states"][9, 0] > prediction_times[-1]
    np.testing.assert_allclose(np.diff(episode["states"][:, 0]), 1 / FPS, atol=1e-6)
    summary = {
        "steps": episode["steps"],
        "prediction_before_steps": [1, 9],
        "initial_state_sha1": initial_state_hash(episode["initial_state"]),
    }
    if ddim:
        diffusion = policy.diffusion
        assert isinstance(diffusion.noise_scheduler, DDIMScheduler)
        assert diffusion.num_inference_steps == len(diffusion.noise_scheduler.timesteps) == 10
        summary["sampler"] = {"name": "DDIM", "steps": 10}
    print(summary, flush=True)
    return episode, summary


def check_render(dataset, episode, out):
    initial_state = episode["initial_state"]
    path = out / "act_trajectory.npz"
    np.savez_compressed(path, states=episode["states"], actions=episode["actions"],
                        model=initial_state["model"], ep_meta=initial_state["ep_meta"])
    env = build_square_env(dataset, seed=0, rgb=True)
    with np.load(path, allow_pickle=False) as archive:
        state = {"model": archive["model"].item(), "ep_meta": archive["ep_meta"].item()}
        frames = list(render_episode(env, state, archive["states"]))
    assert len(frames) == len(episode["states"])
    assert all(frame.shape == (84, 84, 3) and frame.dtype == np.uint8 for frame in frames)
    clip = out / "act_replay.mp4"
    imageio.mimwrite(clip, frames, fps=FPS, macro_block_size=2)
    with imageio.get_reader(clip) as reader:
        assert reader.count_frames() == len(frames)
    return {"frames": len(frames), "clip": clip.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    feature_spec = features()
    inputs = {
        key: PolicyFeature(type=FeatureType.VISUAL if key.startswith("observation.images.")
                           else FeatureType.STATE, shape=spec["shape"])
        for key, spec in feature_spec.items() if key != "action"
    }
    outputs = {"action": PolicyFeature(type=FeatureType.ACTION, shape=feature_spec["action"]["shape"])}
    common = dict(input_features=inputs, output_features=outputs, device="cpu",
                  n_action_steps=8, pretrained_backbone_weights=None)
    act_config = ACTConfig(chunk_size=40, **common)
    dp_config = DiffusionConfig(n_obs_steps=2, horizon=16, crop_shape=(76, 76),
                                use_group_norm=True, **common)
    report = {"lerobot": lerobot.__version__, "weights": "randomly initialized and saved locally"}
    with TemporaryDirectory(prefix="square-rollout-") as directory:
        act_path = Path(directory) / "act"
        save_test_checkpoint(ACTPolicy(act_config), act_path)
        act_episode, report["act"] = check_rollout(args.dataset, act_path)
        report["render"] = check_render(args.dataset, act_episode, args.out)
        gc.collect()

        dp_path = Path(directory) / "diffusion"
        save_test_checkpoint(DiffusionPolicy(dp_config), dp_path)
        _, report["diffusion_ddpm"] = check_rollout(args.dataset, dp_path)
        gc.collect()
        _, report["diffusion_ddim"] = check_rollout(args.dataset, dp_path, ddim=True)

    expected_hash = report["act"]["initial_state_sha1"]
    assert report["diffusion_ddpm"]["initial_state_sha1"] == expected_hash
    assert report["diffusion_ddim"]["initial_state_sha1"] == expected_hash
    (args.out / "rollout_check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
