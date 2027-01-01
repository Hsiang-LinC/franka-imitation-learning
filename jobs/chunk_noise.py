"""Why does the target jump at a chunk switch without delay: new image or new noise? (#39)

At every switch of one saved d = 0 episode, pi0 predicts from the saved state again with
8 noise samples. Each sample is one long noise sequence over the episode, so "same noise"
means that the old and the new chunk use the same noise for the same moment in time.

    python3 jobs/chunk_noise.py CHECKPOINT BASE DATASET STATES.npz OUT.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

from franka_il.lerobot_convert import TASK
from franka_il.rollout import build_square_env, load_episode, load_policy, policy_observation, reset_episode

CHECKPOINT, BASE, DATASET, STATES, OUT = map(Path, sys.argv[1:])
SAMPLES, EXECUTE, CHUNK = 8, 8, 50

torch.set_num_threads(8)
policy, pre, post = load_policy(CHECKPOINT, base_path=BASE)
env = build_square_env(DATASET, 0, rgb=True, absolute=True)
reset_episode(env)
episode = load_episode(STATES)
env.reset_to(dict(episode["initial_state"], states=episode["states"][0]))

torch.manual_seed(0)
noise = torch.randn(SAMPLES, len(episode["actions"]) + CHUNK, policy.config.max_action_dim)
times = np.arange(0, len(episode["actions"]), EXECUTE)
chunks = []
with torch.inference_mode():
    for t in times:
        observation = env.reset_to({"states": episode["states"][t]})
        batch = pre(policy_observation(observation, TASK))
        batch = {k: v.expand(SAMPLES, *v.shape[1:]) if torch.is_tensor(v) else v for k, v in batch.items()}
        chunk = policy.predict_action_chunk(batch, noise=noise[:, t:t + CHUNK])
        chunks.append(torch.stack([post(chunk[:, i]) for i in range(CHUNK)], 1)[..., :3].float().numpy())
np.savez_compressed(OUT, times=times, positions=np.stack(chunks), executed=episode["actions"][:, :3])
print(OUT.name, np.stack(chunks).shape)
