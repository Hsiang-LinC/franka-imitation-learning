"""Square rollout helpers shared by the phase-2 policies."""

import copy
import hashlib
from pathlib import Path

import numpy as np

from franka_il.lerobot_convert import ACTION_NAMES, ACTION_NAMES_ABS, CAMERAS, IMAGE_SHAPE, STATE_KEYS, TASK

ACTION_MODES = {len(ACTION_NAMES): "delta", len(ACTION_NAMES_ABS): "absolute"}


def action_mode(config):
    """``"delta"`` (7-D) or ``"absolute"`` (10-D, D15) from a policy config's output action shape.

    ``config`` is a LeRobot ``PreTrainedConfig`` or the dict of its ``config.json``.
    """
    features = config["output_features"] if isinstance(config, dict) else config.output_features
    action = features["action"]
    shape = tuple(action["shape"] if isinstance(action, dict) else action.shape)
    if len(shape) != 1 or shape[0] not in ACTION_MODES:
        raise ValueError(f"Unsupported Square action shape {shape}; expected (7,) delta or (10,) absolute")
    return ACTION_MODES[shape[0]]


def controller_input_type(env):
    """The right arm OSC's ``input_type`` ("delta" or "absolute") of a built Square env."""
    return env.env.robots[0].part_controllers["right"].input_type


def build_square_env(dataset_path, seed, *, rgb=False, absolute=False):
    """Build the pinned Square environment and seed phase-1 object placement.

    ``absolute=True`` builds the arm OSC with ``input_type="absolute"`` (world-frame goals, D15)
    instead of the dataset's delta controller; everything else is the dataset metadata.
    """
    from robomimic.utils import env_utils, file_utils, obs_utils

    metadata = file_utils.get_env_metadata_from_dataset(str(dataset_path))
    if metadata["env_name"] != "NutAssemblySquare":
        raise ValueError(f"Expected Square environment metadata, got {metadata['env_name']}")
    if absolute:
        metadata = copy.deepcopy(metadata)
        metadata["env_kwargs"]["controller_configs"]["body_parts"]["right"]["input_type"] = "absolute"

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
    expected = "absolute" if absolute else "delta"
    if controller_input_type(env) != expected:
        raise RuntimeError(f"Square OSC input_type is {controller_input_type(env)!r}, expected {expected!r}")
    # robosuite 1.5.1 uses NumPy's global RNG for Square placement. Phase 1
    # seeds it after environment construction, which itself samples placements.
    np.random.seed(seed)
    return env


def policy_observation(observation, task=None):
    """Pack one Square observation as a batched LeRobot tensor dictionary.

    ``task`` adds the language prompt that VLA preprocessors tokenize (pi0, D16); ACT and DP
    ignore it, so it is passed only to policies that read it.
    """
    import torch

    state = np.concatenate([observation[key] for key in STATE_KEYS], dtype=np.float32)
    batch = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
    if task is not None:
        batch["task"] = [task]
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


def merge_lora_layers(policy):
    """Fold every LoRA layer of ``policy`` into its base layer, in place; return the count.

    What PEFT's ``merge_and_unload`` does, on the policy object itself (PEFT injected the layers
    in place): W <- W + scale * B @ A, then the wrapper is replaced by its base Linear. The
    adapter's extra matmuls disappear; the function is unchanged up to rounding in the weight
    dtype (bf16), which callers must check on outputs.
    """
    from peft.tuners.tuners_utils import BaseTunerLayer

    layers = [(name, m) for name, m in policy.named_modules() if isinstance(m, BaseTunerLayer)]
    for name, layer in layers:
        layer.merge(safe_merge=True)  # raises if the merged weights are not finite
        parent, _, child = name.rpartition(".")
        setattr(policy.get_submodule(parent) if parent else policy, child, layer.get_base_layer())
    left = [n for n, m in policy.named_modules() if isinstance(m, BaseTunerLayer)]
    if left:
        raise RuntimeError(f"LoRA layers left after merging: {left[:3]}")
    return len(layers)


def load_policy(checkpoint, *, ddim=False, ddim_steps=10, flow_steps=None, merge_lora=False,
                processors_path=None, base_path=None, device="cpu"):
    """Load local LeRobot weights and their saved processors (CPU evaluation by default).

    ``device`` places the policy and the processors' device step, e.g. "cuda" for GPU latency
    measurements; evaluation stays on CPU.

    ``ddim=True`` samples a Diffusion Policy with DDIM in ``ddim_steps`` steps instead of its
    trained DDPM schedule; weights and ``num_train_timesteps`` stay those of the checkpoint.

    ``flow_steps`` (pi0 only) integrates the flow in that many Euler steps instead of the
    checkpoint's ``num_inference_steps`` (10); the weights are the same (D16 latency, #22).
    ``merge_lora=True`` folds a LoRA adapter into the base weights (``merge_lora_layers``).

    A pi0 checkpoint trained with LoRA holds only the adapter (``adapter_config.json``). Its base
    weights load from ``base_path``, a local snapshot of the adapter's base model (offline CLAIX
    copy of ``lerobot/pi0_base``), with the checkpoint's own config (features, chunk, dtype); the
    adapter is then applied as LeRobot's ``make_policy`` does. PEFT injects the LoRA layers in
    place, so the returned policy is the base policy object with the adapter active.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
    if config.type not in ("act", "diffusion", "pi0"):
        raise ValueError(f"Unsupported Square policy: {config.type}")
    if ddim:
        if config.type != "diffusion":
            raise ValueError("The DDIM override requires a Diffusion Policy checkpoint")
        if not 1 <= ddim_steps <= config.num_train_timesteps:
            raise ValueError(f"ddim_steps must be in 1..{config.num_train_timesteps}, got {ddim_steps}")
        # Set the scheduler before construction. The saved weights are shared.
        config.noise_scheduler_type = "DDIM"
        config.num_inference_steps = ddim_steps
    if flow_steps is not None:
        if config.type != "pi0":
            raise ValueError("flow_steps requires a pi0 checkpoint")
        if flow_steps < 1:
            raise ValueError(f"flow_steps must be >= 1, got {flow_steps}")
        config.num_inference_steps = flow_steps

    adapter = (checkpoint / "adapter_config.json").is_file()
    if adapter:
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(checkpoint)
        if base_path is None:
            raise ValueError(f"{checkpoint} is a LoRA adapter of {peft_config.base_model_name_or_path}; "
                             "pass base_path, a local snapshot of that base model")
        policy = get_policy_class(config.type).from_pretrained(
            base_path, config=config, strict=True, local_files_only=True
        )
        PeftModel.from_pretrained(policy, checkpoint, config=peft_config, is_trainable=False)
        if merge_lora:
            merge_lora_layers(policy)
    else:
        if merge_lora:
            raise ValueError("merge_lora is only for LoRA adapter checkpoints")
        if base_path is not None:
            raise ValueError("base_path is only for LoRA adapter checkpoints")
        policy = get_policy_class(config.type).from_pretrained(
            checkpoint, config=config, strict=True, local_files_only=True
        )
    policy.eval()
    place = {"device_processor": {"device": device}}
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=processors_path if processors_path is not None else checkpoint,
        preprocessor_overrides=place,
        postprocessor_overrides=place,
    )
    return policy, preprocessor, postprocessor


def simulator_action(action, *, absolute=False):
    """One policy action, (1, 7) delta or (1, 10) absolute, -> the finite 7-D simulator action.

    Absolute actions (position, rot6d, gripper) become position, axis-angle, gripper for an
    absolute OSC (franka_il.abs_actions.rot6d_to_abs7). No per-step clipping (D15).
    """
    names = ACTION_NAMES_ABS if absolute else ACTION_NAMES
    if action.shape != (1, len(names)) or not np.isfinite(action).all():
        raise ValueError(f"Expected one finite {len(names)}-D Square action, got shape {action.shape}")
    if absolute:
        from franka_il.abs_actions import rot6d_to_abs7

        action = rot6d_to_abs7(action)
        if action.shape != (1, len(ACTION_NAMES)) or not np.isfinite(action).all():
            raise ValueError(f"rot6d conversion gave a non-finite or misshaped action {action}")
    return action[0]


def run_episode(env, policy, preprocessor, postprocessor, *, horizon=400, absolute=False, task=None):
    """Execute up to one Square episode and return its outcome and replay states.

    ``absolute`` must match the policy's action mode (``action_mode``) and the env's OSC
    (``build_square_env(..., absolute=...)``). ``actions`` holds the executed 7-D simulator
    actions in both modes, so replay and failure classification stay in one action space.
    ``task`` is the language prompt for VLA policies (``TASK`` for pi0); None for ACT and DP.
    """
    import torch

    if horizon < 1:
        raise ValueError("horizon must be positive")
    expected = "absolute" if absolute else "delta"
    if controller_input_type(env) != expected:
        raise ValueError(f"env OSC input_type is {controller_input_type(env)!r}, policy actions are {expected}")

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    observation, initial_state = reset_episode(env)
    states = [initial_state["states"]]
    actions = []
    with torch.inference_mode():
        for _ in range(horizon):
            batch = preprocessor(policy_observation(observation, task))
            action = postprocessor(policy.select_action(batch)).detach().cpu().numpy()
            executed = simulator_action(action, absolute=absolute)
            observation, _, done, info = env.step(executed)
            actions.append(executed.copy())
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


def next_cycle(method, delay, last, old, new, execute=8):
    """Actions executed between two observations when inference takes ``delay`` control steps.

    ``old`` is the unexecuted rest of the previous chunk and ``new`` the chunk predicted from the
    latest observation, whose action 0 belongs to the time of that observation.
    sync:       hold the last action while waiting, then execute the new chunk from action 0.
    async, rtc: follow the old chunk while waiting, then skip the first ``delay`` new actions.
    """
    if method == "sync":
        return [last] * delay + new[:execute]
    return old[:delay] + new[delay:execute]


def slide_nut(env, speed, low=0.11, high=0.225):
    """Move the nut back and forth along y at ``speed`` (m/s) until it is first lifted (#39).

    Call after every reset. ``low`` and ``high`` are the limits of robosuite's initial placement, so
    the nut stays where it was seen in training. It starts towards the farther limit and stands
    still while the gripper touches it, like a part that is held back on a conveyor belt.
    """
    from franka_il.failure_modes import TABLE_TOP_Z, load_thresholds

    lifted_z = TABLE_TOP_Z + load_thresholds()["lift_height"]  # as in the failure classifier
    sim_env = env.env
    nut, gripper = sim_env.nuts[sim_env.nut_id], sim_env.robots[0].gripper["right"]
    y = sim_env.sim.model.get_joint_qpos_addr(nut.joints[0])[0] + 1
    qpos = lambda: sim_env.sim.data.qpos
    move = {"direction": 1 if qpos()[y] < (low + high) / 2 else -1, "lifted": False}
    control = type(sim_env)._pre_action.__get__(sim_env)  # robosuite's own per-physics-step control

    def pre_action(action, policy_step=False):
        control(action, policy_step)
        if sim_env.check_contact(gripper, nut):
            move["lifted"] |= bool(qpos()[y + 1] > lifted_z)  # the nut also starts above the table
            return
        if move["lifted"]:
            return
        if not low < qpos()[y] + move["direction"] * speed * sim_env.model_timestep < high:
            move["direction"] *= -1
        qpos()[y] += move["direction"] * speed * sim_env.model_timestep

    sim_env._pre_action = pre_action


def limit_motion(env, max_rate=1000.0):
    """Send the arm only commands that respect the Franka torque-rate limit (Nm/s) (#44).

    The target moves evenly from the previous to the new pose during each control step (position:
    linear, rotation: Slerp). Then no joint torque may change faster than ``max_rate``. Call after
    every reset. Returns a list that receives the requested and the sent torques of every physics step.
    """
    from scipy.spatial.transform import Rotation, Slerp

    sim_env = env.env
    robot = sim_env.robots[0]
    arm, joints = robot.part_controllers["right"], robot._ref_actuators_indexes_dict["right"]
    control = type(sim_env)._pre_action.__get__(sim_env)  # robosuite's own per-physics-step control
    substeps = round(sim_env.control_timestep / sim_env.model_timestep)
    max_change = max_rate * sim_env.model_timestep
    arm.update(force=True)  # after a reset, the controller still holds the pose from before it
    path = {"new": (arm.ref_pos.copy(), Rotation.from_matrix(arm.ref_ori_mat))}
    log = []

    def pre_action(action, policy_step=False):
        if policy_step:
            path.update(old=path["new"], new=(action[:3], Rotation.from_rotvec(action[3:6])), step=0)
        path["step"] += 1
        share = path["step"] / substeps
        (old_pos, old_rot), (new_pos, new_rot) = path["old"], path["new"]
        arm.goal_pos = old_pos + share * (new_pos - old_pos)
        rotation = Slerp([0, 1], Rotation.concatenate([old_rot, new_rot]))(share)
        arm.goal_ori = rotation.as_matrix()
        # robosuite reads the goal from the action on a policy step, and from the controller otherwise
        control(np.concatenate([arm.goal_pos, rotation.as_rotvec(), action[6:]]), policy_step)

        requested = sim_env.sim.data.ctrl[joints].copy()
        sent = requested if not log else np.clip(requested, log[-1][1] - max_change, log[-1][1] + max_change)
        sim_env.sim.data.ctrl[joints] = sent
        log.append((requested, sent))

    sim_env._pre_action = pre_action
    return log


def set_stiffness(env, kp):
    """Change the stiffness of the arm controller, critically damped as in the dataset (#45).

    Call after every reset. The demonstrations were recorded with kp = 150.
    """
    arm = env.env.robots[0].part_controllers["right"]
    arm.kp = np.full(6, float(kp))
    arm.kd = 2 * np.sqrt(arm.kp)


def run_delayed_episode(env, policy, preprocessor, postprocessor, *, method, delay, horizon=800,
                        task=None, execute=8, nut_speed=0.0, limited=False, kp=None):
    """One pi0 episode (absolute actions) in which the simulation runs during inference (#39).

    The first chunk of an episode has no delay. For ``rtc``, enable RTC on the policy first
    (``enable_rtc``). Returns the same fields as ``run_episode``, and with ``limited`` also the
    torques of every physics step (``limit_motion``): (physics step, requested or sent, joint).
    """
    import torch

    if nut_speed and limited:
        raise ValueError("nut_speed and limited replace the same robosuite hook and cannot be combined")
    policy.reset()
    observation, initial_state = reset_episode(env)
    if nut_speed:
        slide_nut(env, nut_speed)
    if kp:
        set_stiffness(env, kp)
    torques = limit_motion(env) if limited else []
    states, actions, success = [initial_state["states"]], [], False

    def predict(old=None):
        batch = preprocessor(policy_observation(observation, task))
        guide = {"inference_delay": delay, "prev_chunk_left_over": old} if method == "rtc" else {}
        return policy.predict_action_chunk(batch, **guide)

    def commands(chunk):
        return [simulator_action(postprocessor(chunk[:, i]).cpu().numpy(), absolute=True)
                for i in range(chunk.shape[1])]

    with torch.no_grad():  # not inference_mode: RTC needs autograd inside
        chunk = predict()
        cycle = commands(chunk)[:execute]
        while True:
            for action in cycle:
                observation, _, _, info = env.step(action)
                actions.append(action)
                states.append(env.env.sim.get_state().flatten())
                success = bool(info["is_success"]["task"])
                if success or len(actions) == horizon:
                    return {"success": success, "steps": len(actions), "initial_state": initial_state,
                            "actions": np.stack(actions), "states": np.stack(states),
                            **({"torques": np.array(torques, dtype=np.float32)} if limited else {})}
            old = chunk[:, execute:]
            chunk = predict(old)
            cycle = next_cycle(method, delay, actions[-1], commands(old), commands(chunk), execute)


def enable_rtc(policy, delay, fade=6, max_guidance_weight=10.0):
    """Guide new chunks towards the old one: fully for ``delay`` actions, then fading over ``fade``."""
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    policy.config.rtc_config = RTCConfig(execution_horizon=delay + fade,
                                         max_guidance_weight=max_guidance_weight)
    policy.init_rtc_processor()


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
    torques = {"torques": episode["torques"]} if "torques" in episode else {}
    np.savez_compressed(path, states=episode["states"], actions=episode["actions"],
                        success=bool(episode["success"]), model=initial_state.get("model", ""),
                        ep_meta=initial_state.get("ep_meta", ""), **torques)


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
