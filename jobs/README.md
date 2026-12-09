# CLAIX jobs

Add Slurm scripts after validating the pinned upstream commands and resource settings.
Validated: `replay.sh` (replay check + MP4, CPU job 5813465; Square uses the `sim-square` venv, D6);
`pin_sweep.sh` (replay check with other robosuite/MuJoCo versions layered over `sim`);
`bc_rnn_cpu.sh TASK` (BC-RNN low-dim on CPU; Lift jobs 5824723/5824724, then named `lift_bc_rnn_cpu.sh`).
`eval_cpu.sh TASK` + `eval_checkpoints.py` (paired closed-loop checkpoint evaluation in the task's pinned sim env;
jobs 5844550–5844612, 5856229; failure videos 5863826/5863827).
`make_run_config.py` writes a run's resolved robomimic config from a committed one.
`render_images.sh [N]` + `check_render.py` (84×84 agentview + wrist images from the Square ph states via
upstream `dataset_states_to_obs.py`, then low-dim agreement with `low_dim_v15.hdf5`; validated on one demo
in notebook 03; full run job 6124658: 200/200 pass, #16).
`convert_lerobot.sh [N]` (container: `src/franka_il/lerobot_convert.py` to LeRobotDataset v3 with PNG images,
`tests/test_lerobot_dataset.py` T1–T4, `train`-budget stats; job 6124874, 4 passed, #16).
`policy_shapes.sh` + `policy_shapes.py` (container: real module shapes, call counts and parameter counts of
LeRobot ACT and DP for the Square features, plus config defaults, to `results/policy_shapes.json`; job 6147130,
checked in notebook 04 §7).
`dataloader_throughput.sh` + `.py` (container, offline: LeRobot data-loading samples/s and RSS/PSS per
`num_workers` for ACT and DP on CPU, to `results/dataloader_throughput.json`; sizes RunPod workers, #29;
job 6153417: ~450 DP and ~860 ACT samples/s per worker; 4090 pods need 2 DP workers).
`inference_timing.sh` + `.py` (container: DP/ACT chunk inference per thread count and batch, Square `env.step`
with and without 84×84 rendering, to `results/inference_timing.json`; evaluation stays on CLAIX, D1; job 6162902).
`pi0_cpu_feasibility.sh` + `.py` (container: load `lerobot/pi0_base` / `pi05_base` with the Square
features, time one 50-step chunk per dtype and thread count on CPU, project evaluation core-h, to
`results/pi0_cpu_feasibility.json`; snapshots downloaded on a copy node first; D16; job 6271866).
`pi0_train_smoke.sh` (container, CPU: a few pi0 + LoRA steps with `configs/square/pi0_lora.args`,
one adapter checkpoint and a resume; runpod-launch item 4; job 6272523: 445M trainable parameters,
5 GB per checkpoint). `pi0_eval_smoke.sh CHECKPOINT` (a few evaluation episodes of a pi0 adapter
checkpoint through `eval_square_policy.py --base`; integration only, not a result).
`compare_replay.py REF CAND` pairs two `replay_check.py` reports per demo (exact McNemar, flip-rate
bound, always-fail check); container acceptance (D9, #28): job 6002369 vs 5929426.
`pull_trackio.sh POD [--check]` (login node: latest Trackio snapshot of a RunPod ACT sweep, or DP run with `FIL_TRACKIO_PROJECT=franka-square-dp`, from the private
bucket, atomic local swap for `trackio show`) + `check_trackio.py` (per-run facts and ERROR/WARN rules; #17;
mocked in `tests/test_trackio_sync.py`); `--watch [--every MIN] [--env FILE]` repeats pull + check until the pod is gone
or `FIL_MAX_SECONDS` + 30 min pass, one line per round (`tests/test_pull_watch.py`).
`eval_cpu.sh` with `SAVE_STATES=1` / `eval_checkpoints.py --states_dir` keeps every episode's MuJoCo states
(BC-RNN epoch 1100 re-runs 6199135 / 6199136 reproduced all 100 eval rows and init hashes).
`failure_thresholds.py` (container: Square failure thresholds, rules, demo statistics incl. release offsets and cause-tag p95s
and demo consistency checks from the 180 ph train demos, to `configs/square/failure_thresholds.json`, D14).
`classify_failures.py SEED:DIR ...` (container: offline stage, cause tags and facts from saved states, recursive so it re-labels a phase-2 tree, optional gallery and cross-table with
`results/square_failure_modes.csv`; BC-RNN epoch 1100 rows in `results/square_failure_auto_epoch1100.csv`).
Stage = furthest stage reached: grasp (never held nor carried), transport, place, insert. Held = both finger pads on the
lifted nut; carried = any gripper geom on the lifted, off-table, unthreaded nut (e.g. hooked on a finger), both for
≥ `min_hold_steps`. Tags: `no_release`, `high_release`, `misaligned_release` (held releases only), `slip`, and
`off_handle_grasp` (carried, never held; 0/200 demos). Definitions in `src/franka_il/failure_modes.py`.
`fetch_checkpoints.sh` (login node, read-only: pinned phase-2 checkpoints from
`configs/square/phase2_eval_checkpoints.json`) + `eval_square_policy.sh GROUP SEED BLOCKS` + `.py` (container
array: LeRobot ACT/DP closed-loop eval in episode blocks, phase-1 hash check, states + failure stage and cause tags per episode;
login-node smoke only, full runs pending).
Jobs invoke upstream training/replay/rollout entry points with an explicit environment,
configuration and external output location.

Use bounded CPU jobs for simulation, low-dim training and evaluation; image and VLA training runs on cloud GPUs (D1, D11). Disable integrated
simulator rollouts in offline training configs. Do not launch a second allocation when
already in an interactive allocation. Record job ID, resolved command, resource usage
and exit status. Keep node/connection details and personal logs outside Git.
