"""Square rollout helpers shared by the phase-2 policies."""

import hashlib
from pathlib import Path

import numpy as np

from franka_il.lerobot_convert import ACTION_NAMES, CAMERAS, IMAGE_SHAPE, STATE_KEYS


def build_square_env(dataset_path, seed, *, rgb=False):
    """Build the pinned Square environment and seed phase-1 object placement."""
    from robomimic.utils import env_utils, file_utils, obs_utils

    metadata = file_utils.get_env_metadata_from_dataset(str(dataset_path))
    if metadata["env_name"] != "NutAssemblySquare":
        raise ValueError(f"Expected Square environment metadata, got {metadata['env_name']}")

    if rgb:
        # Use the same robomimic observation path that rendered the training dataset.
        height, width, _ = IMAGE_SHAPE
        env = env_utils.create_env_for_data_processing(
            env_meta=metadata,
            camera_names=[key.removesuffix("_image") for key in CAMERAS],
            camera_height=height,
            camera_width=width,
            reward_shaping=False,
        )
    else:
        obs_utils.initialize_obs_modality_mapping_from_dict(
            {"low_dim": ["robot0_eef_pos", "object"]}
        )
        env = env_utils.create_env_from_metadata(
            env_meta=metadata, render=False, render_offscreen=False, use_image_obs=False
        )
    # robosuite 1.5.1 uses NumPy's global RNG for Square placement. Phase 1
    # seeds it after environment construction, which itself samples placements.
    np.random.seed(seed)
    return env


def policy_observation(observation):
    """Pack one Square observation as a batched LeRobot tensor dictionary."""
    import torch

    state = np.concatenate([observation[key] for key in STATE_KEYS], dtype=np.float32)
    batch = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
    for source, target in CAMERAS.items():
        # robomimic already returns upright HWC uint8 pixels.
        image = torch.from_numpy(observation[source]).permute(2, 0, 1)
        batch[target] = image.to(dtype=torch.float32).div_(255).unsqueeze(0)
    return batch


def reset_episode(env):
    """Return the first observation and saved initial state as in phase 1."""
    env.reset()
    initial_state = env.get_state()
    # The model restore also consumes a placement draw, so it matters even
    # when only checking the sequence of initial states.
    observation = env.reset_to(initial_state)
    return observation, initial_state


def initial_state_hash(state):
    """Fingerprint phase-1 MuJoCo qpos and qvel, excluding simulation time."""
    values = np.asarray(state["states"])
    return hashlib.sha1(np.round(values[1:], 6).tobytes()).hexdigest()[:12]


def load_policy(checkpoint, *, ddim=False, ddim_steps=10, processors_path=None):
    """Load local LeRobot weights and their saved processors for CPU evaluation.

    ``ddim=True`` samples a Diffusion Policy with DDIM in ``ddim_steps`` steps instead of its
    trained DDPM schedule; weights and ``num_train_timesteps`` stay those of the checkpoint.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=["--device=cpu"])
    if config.type not in ("act", "diffusion"):
        raise ValueError(f"Unsupported Square policy: {config.type}")
    if ddim:
        if config.type != "diffusion":
            raise ValueError("The DDIM override requires a Diffusion Policy checkpoint")
        if not 1 <= ddim_steps <= config.num_train_timesteps:
            raise ValueError(f"ddim_steps must be in 1..{config.num_train_timesteps}, got {ddim_steps}")
        # Set the scheduler before construction. The saved weights are shared.
        config.noise_scheduler_type = "DDIM"
        config.num_inference_steps = ddim_steps

    policy = get_policy_class(config.type).from_pretrained(
        checkpoint, config=config, strict=True, local_files_only=True
    )
    cpu = {"device_processor": {"device": "cpu"}}
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=processors_path if processors_path is not None else checkpoint,
        preprocessor_overrides=cpu,
        postprocessor_overrides=cpu,
    )
    return policy, preprocessor, postprocessor


def run_episode(env, policy, preprocessor, postprocessor, *, horizon=400):
    """Execute up to one Square episode and return its outcome and replay states."""
    import torch

    if horizon < 1:
        raise ValueError("horizon must be positive")

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    observation, initial_state = reset_episode(env)
    states = [initial_state["states"]]
    actions = []
    with torch.inference_mode():
        for _ in range(horizon):
            batch = preprocessor(policy_observation(observation))
            action = postprocessor(policy.select_action(batch)).detach().cpu().numpy()
            if action.shape != (1, len(ACTION_NAMES)) or not np.isfinite(action).all():
                raise ValueError(f"Expected one finite Square action, got shape {action.shape}")
            observation, _, done, info = env.step(action[0])
            actions.append(action[0].copy())
            states.append(env.env.sim.get_state().flatten())
            success = bool(info["is_success"]["task"])
            if success or done:
                break

    return {
        "success": success,
        "steps": len(actions),
        "initial_state": initial_state,
        "actions": np.stack(actions),
        "states": np.stack(states),
    }


def render_episode(env, initial_state, states, *, camera_name="agentview"):
    """Yield RGB frames from a saved trajectory without evaluating a policy."""
    for step, state in enumerate(states):
        state_dict = dict(initial_state, states=state) if step == 0 else {"states": state}
        env.reset_to(state_dict)
        height, width, _ = IMAGE_SHAPE
        yield env.render(mode="rgb_array", height=height, width=width, camera_name=camera_name)


def save_episode(path, episode):
    """Write one episode's replay data (states incl. the final one, actions, model XML)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    initial_state = episode["initial_state"]
    np.savez_compressed(path, states=episode["states"], actions=episode["actions"],
                        success=bool(episode["success"]), model=initial_state.get("model", ""),
                        ep_meta=initial_state.get("ep_meta", ""))


def load_episode(path):
    """Read a file written by ``save_episode`` (or ``jobs/eval_checkpoints.py --states_dir``)."""
    with np.load(path, allow_pickle=False) as archive:
        return {
            "states": archive["states"],
            "actions": archive["actions"],
            "success": bool(archive["success"]),
            "initial_state": {"model": archive["model"].item(), "ep_meta": archive["ep_meta"].item()},
        }


def episode_record(env, episode, thresholds=None):
    """Per-episode evaluation row: outcome, reset fingerprint, failure facts, stage and causes.

    Classification replays the saved states into ``env`` (franka_il.failure_modes), so call
    it after the rollouts, or reset the env before the next episode.
    """
    from franka_il.failure_modes import classify_states

    facts = classify_states(env, episode["states"], thresholds, actions=episode["actions"])
    if facts["success"] != bool(episode["success"]):
        raise ValueError("replayed final state disagrees with the rollout's success flag")
    return {"init_state_sha1": initial_state_hash({"states": episode["states"][0]}), **facts}
