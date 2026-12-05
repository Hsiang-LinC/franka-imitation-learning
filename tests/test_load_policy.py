"""Check the DDIM override of franka_il.rollout.load_policy on a real Diffusion Policy checkpoint.

Run in the accepted LeRobot container with a fetched DP checkpoint folder (jobs/fetch_checkpoints.sh):
    apptainer exec --cleanenv --env PYTHONPATH=src,HF_HUB_OFFLINE=1,FIL_DP_CHECKPOINT=/path/pretrained_model_ema \
        $SIF python3 -m pytest -q tests/test_load_policy.py
"""

import os
from pathlib import Path

import pytest

from franka_il.rollout import load_policy


@pytest.fixture(scope="module")
def dp_checkpoint():
    path = os.getenv("FIL_DP_CHECKPOINT")
    if not path:
        pytest.skip("Set FIL_DP_CHECKPOINT to a LeRobot Diffusion Policy pretrained_model(_ema) folder")
    return Path(path)


@pytest.mark.parametrize("steps", [10, 5])
def test_ddim_keeps_weights_and_training_schedule(dp_checkpoint, steps):
    from diffusers import DDIMScheduler, DDPMScheduler

    ddpm, _, _ = load_policy(dp_checkpoint)
    ddim, _, _ = load_policy(dp_checkpoint, ddim=True, ddim_steps=steps)
    assert isinstance(ddpm.diffusion.noise_scheduler, DDPMScheduler)
    assert ddpm.diffusion.num_inference_steps == ddpm.config.num_train_timesteps
    scheduler = ddim.diffusion.noise_scheduler
    assert isinstance(scheduler, DDIMScheduler)
    assert ddim.diffusion.num_inference_steps == steps
    assert scheduler.config.num_train_timesteps == ddpm.diffusion.noise_scheduler.config.num_train_timesteps
    scheduler.set_timesteps(steps)
    assert len(scheduler.timesteps) == steps
    weights, reference = ddim.state_dict(), ddpm.state_dict()
    assert weights.keys() == reference.keys()
    assert all((weights[k] == reference[k]).all() for k in reference)


def test_ddim_steps_out_of_range(dp_checkpoint):
    with pytest.raises(ValueError, match="ddim_steps"):
        load_policy(dp_checkpoint, ddim=True, ddim_steps=0)
