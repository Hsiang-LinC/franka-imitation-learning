"""Mocked checks of the RunPod Diffusion Policy mode of cloud/entrypoint.sh (D14).

Reuses the fake `hf`, fake `lerobot-train` and Hub/RunPod overrides of test_trackio_sync.py; no
Hub, bucket or RunPod access. The second test parses the exact `lerobot-train` arguments of the
dp mode with LeRobot 0.7.0's own config classes, so run both in the accepted container:
    apptainer exec --cleanenv --env HF_HUB_OFFLINE=1 $SIF python3 -m pytest -q tests/test_dp_mode.py
"""

import json
from pathlib import Path

import pytest

import test_trackio_sync as base

fakes = base.fakes  # pytest fixture
PROJECT = "franka-square-dp"
POD = base.POD
EMA_FILES = ["pretrained_model_ema/model.safetensors", "training_state/ema_state.safetensors"]


def run_dp(fakes, tmp_path, **extra):
    argv = tmp_path / "train_argv.jsonl"
    code, root = base.run_entrypoint(fakes, tmp_path, FIL_MODE="dp", FIL_DP_REPO="fake/dp", FIL_WORKERS_DP="0",
                                     FAKE_ARGV=str(argv), **extra)
    calls = [json.loads(line) for line in argv.read_text().splitlines()] if argv.exists() else []
    return code, root, calls


def test_dp_normal_end(fakes, tmp_path):
    code, root, calls = run_dp(fakes, tmp_path, FAKE_STEPS="40", FAKE_PAUSE="0.1")
    assert code == 0, (tmp_path / "entrypoint.out").read_text()
    assert len(calls) == 1 and "--job_name=dp" in calls[0]
    assert (root / "prepare_args").read_text().split() == ["fake/dp"]
    assert (root / "out/exit_codes.txt").read_text() == "dp 0\n"

    report = tmp_path / "hub" / "runpod" / f"dp-{POD}"
    verified = json.loads((report / "dp_checkpoints.json").read_text())
    assert verified == ["fake/dp", f"{root}/out/runs/dp/checkpoints", "40000", "200000", *EMA_FILES]

    bucket_db = tmp_path / "buckets" / base.BUCKET / "runs" / POD / "trackio" / f"{PROJECT}.db"
    record = json.loads((report / "trackio_sync.json").read_text())
    assert record["final_sync"] == "synced"
    assert record["bucket_path"] == f"hf://buckets/{base.BUCKET}/runs/{POD}/trackio"
    assert [snap["file"] for snap in record["snapshots"]] == [f"{PROJECT}.db"]
    assert record["snapshots"][0]["sha256"] == base.sha256(bucket_db) == base.sha256(report / "trackio" / f"{PROJECT}.db")
    assert base.integrity(bucket_db) == "ok"
    assert base.trackio_read(bucket_db, tmp_path, project=PROJECT) == ["dp-fake"]
    assert len(base.trackio_read(bucket_db, tmp_path, "dp-fake", project=PROJECT)) == 40
    syncs = [line for line in (tmp_path / "buckets/calls.log").read_text().splitlines() if line.startswith("buckets sync")]
    assert len(syncs) >= 2, "the sidecar never synced before the final sync"
    assert (tmp_path / "buckets" / base.BUCKET / "runs" / POD / "preflight.txt").exists()
    assert (root / "deleted").exists()


def test_dp_arguments_parse_in_lerobot(fakes, tmp_path):
    """The dp mode's exact arguments give the official Square image settings in LeRobot 0.7.0."""
    pytest.importorskip("lerobot")
    import draccus
    import lerobot.policies  # noqa: F401  registers the policy configs, as lerobot-train does
    from lerobot.configs.train import TrainPipelineConfig

    code, _, calls = run_dp(fakes, tmp_path, FAKE_STEPS="2", FAKE_PAUSE="0")
    assert code == 0 and len(calls) == 1
    cfg = draccus.parse(TrainPipelineConfig, args=calls[0])
    cfg.validate()  # resolves optimizer and scheduler; offline
    policy = cfg.policy
    assert type(policy).__name__ == "DiffusionConfig"
    assert (policy.n_obs_steps, policy.horizon, policy.n_action_steps) == (2, 16, 8)
    assert policy.pretrained_backbone_weights is None and policy.use_group_norm
    assert policy.use_separate_rgb_encoder_per_camera and policy.spatial_softmax_num_keypoints == 32
    assert policy.crop_shape == (76, 76) and policy.crop_is_random and policy.resize_shape is None
    assert policy.down_dims == (512, 1024, 2048) and (policy.kernel_size, policy.n_groups) == (5, 8)
    assert policy.diffusion_step_embed_dim == 128 and policy.use_film_scale_modulation
    assert (policy.noise_scheduler_type, policy.num_train_timesteps, policy.num_inference_steps) == ("DDPM", 100, 100)
    assert (policy.beta_schedule, policy.beta_start, policy.beta_end) == ("squaredcos_cap_v2", 1e-4, 0.02)
    assert policy.prediction_type == "epsilon" and policy.clip_sample and policy.clip_sample_range == 1.0
    assert (policy.repo_id, policy.private, policy.push_to_hub) == ("fake/dp", True, False)
    assert type(cfg.optimizer).__name__ == "AdamWConfig"
    assert (cfg.optimizer.lr, tuple(cfg.optimizer.betas), cfg.optimizer.eps) == (1e-4, (0.95, 0.999), 1e-8)
    assert (cfg.optimizer.weight_decay, cfg.optimizer.grad_clip_norm) == (1e-6, 0)
    assert (cfg.scheduler.type, cfg.scheduler.name, cfg.scheduler.num_warmup_steps) == ("diffuser", "constant_with_warmup", 500)
    assert type(cfg.ema).__name__ == "WarmupEMAConfig"
    assert (cfg.ema.inv_gamma, cfg.ema.power, cfg.ema.min_decay, cfg.ema.max_decay, cfg.ema.update_after_step) == \
        (1.0, 0.75, 0.0, 0.9999, 0)
    assert (cfg.seed, cfg.batch_size, cfg.steps, cfg.save_freq, cfg.env_eval_freq) == (0, 64, 200_000, 40_000, 0)
    assert cfg.save_checkpoint_to_hub and cfg.trackio.enable and cfg.trackio.project == PROJECT
    assert cfg.dataset.repo_id == "fake/dataset" and cfg.dataset.episodes == [0, 1]
    assert Path(cfg.output_dir).name == "dp"


def entrypoint_dataset(env: dict) -> list[str]:
    """DATASET and DATASET_MANIFEST as cloud/entrypoint.sh resolves them under `env`."""
    import subprocess

    script = f'source <(grep -E "^DATASET(_MANIFEST)?=" {base.ENTRYPOINT}); echo "$DATASET" "$DATASET_MANIFEST"'
    out = subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin", **env},
                         capture_output=True, text=True, check=True).stdout
    return out.split()


def test_dataset_defaults_and_abs_env():
    """Defaults reproduce the delta runs; dp_abs.env.json changes only checkpoint repo and dataset (D15)."""
    load = lambda path: json.loads((base.ROOT / path).read_text())
    delta_manifest_path = "results/lerobot_dataset_manifest.json"
    assert entrypoint_dataset({}) == [load(delta_manifest_path)["repo_id"], delta_manifest_path]

    dp, dp_abs = load("cloud/dp.env.json"), load("cloud/dp_abs.env.json")
    changed = {k for k in dp.keys() | dp_abs.keys() if dp.get(k) != dp_abs.get(k)}
    assert changed == {"FIL_DP_REPO", "FIL_DATASET", "FIL_DATASET_MANIFEST"}
    assert dp_abs["FIL_DP_REPO"] != dp["FIL_DP_REPO"]
    selected = {k: dp_abs[k] for k in ("FIL_DATASET", "FIL_DATASET_MANIFEST")}
    assert entrypoint_dataset(selected) == [dp_abs["FIL_DATASET"], dp_abs["FIL_DATASET_MANIFEST"]]

    delta, absolute = load(delta_manifest_path), load(dp_abs["FIL_DATASET_MANIFEST"])
    assert absolute["repo_id"] == dp_abs["FIL_DATASET"]
    assert absolute["splits"] == delta["splits"]
    assert (absolute["episodes"], absolute["frames"], absolute["fps"]) == (delta["episodes"], delta["frames"], delta["fps"])
    assert {k: v for k, v in absolute["features"].items() if k != "action"} == \
        {k: v for k, v in delta["features"].items() if k != "action"}
