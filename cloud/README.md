# RunPod pods (D11, #29)

Pods run the accepted LeRobot image by digest. The start command downloads
[`entrypoint.sh`](entrypoint.sh) at a pinned commit and runs it. The entrypoint uploads its report to a
private Hub model repo, then deletes its own pod. A watchdog uploads the report and deletes the
pod after `FIL_MAX_SECONDS` even if a step hangs. Pods are controlled from CLAIX with `runpodctl` 3.1.1
(in `~/.local/bin`, SHA-256 checked against the release checksums); there is no wrapper around it.

| File | Use |
|---|---|
| `entrypoint.sh` | `probe` (CPU pod), `smoke` (short ACT/DP runs), `act` (production ACT sweep), `dp` (production Diffusion Policy run), `pi0smoke` (pi0 + LoRA smoke on an A40, D16), `pi0timing` (pi0 step time per setting, D16), `pi0train` (production pi0 + LoRA run, D16) and `pi0latency` (pi0 inference latency, D16 Part A) |
| `watch_pod.sh` | Read-only monitor: pod status until it is gone, and a filtered log stream (`steps` keeps training step lines) |
| `probe.env.json`, `smoke.env.json`, `act.env.json`, `dp.env.json`, `pi0smoke.env.json`, `pi0timing.env.json`, `pi0train.env.json`, `pi0latency.env.json` | Pod environment; `@REF@` is replaced by the pushed commit at launch |
| `colab_pilot.ipynb` | Colab T4 pilot (done; `results/colab_pilot.json`) |

## Cloud setup

Verified on 2026-12-03:

| Resource | Current setup |
|---|---|
| RunPod CLI | The existing CLAIX login can read the account and list secret names. Account credentials are managed outside Git. |
| Hugging Face and Trackio CLI | CLAIX user tools are on `~/.local/bin`: `hf` 1.33.0 and `trackio` 0.45.1, installed in `~/.local/share/franka-hf-tools`. `hf skills add --global` installed the user-level `hf-cli` skill. |
| RunPod secret | The existing, case-sensitive name is `HF_hub`. Every pod config injects it as `HF_TOKEN={{ RUNPOD_SECRET_HF_hub }}`. RunPod lists the name and keeps the value write-only. |
| Hub dataset | `Hsiang-Lin/square-ph-image84` is private. The manifest pins the training revision. |
| Hub smoke report | `Hsiang-Lin/fil-runpod-smoke` is the established smoke-test destination. |
| Hub ACT destinations | `Hsiang-Lin/fil-square-act-v1-c08`, `-c20`, `-c40`, and `Hsiang-Lin/fil-square-act-runs` were created and verified private. |
| Trackio | No hosted dashboard: on the free plan CPU Basic needs PRO and ZeroGPU rejects the Trackio app (no `@spaces.GPU` function). The pod syncs snapshots to the private bucket `Hsiang-Lin/fil-square-act-trackio-bucket`; CLAIX views them with local `trackio show` (below). |

Before a production launch, verify the `HF_hub` token grants read access to the dataset and
write access to all four ACT model repos and the Trackio bucket. The `act` entrypoint writes
a probe file to the bucket before training and exits if that fails. The smoke run established
access to its own model repo.
If the token needs broader repo coverage, update its permissions or replace the value of the
existing `HF_hub` secret. Include the smoke repo in its write permissions if the secret will
still be used for smoke runs. The prepaid balance limit and approval for top-ups are in D11.

## Launch (each launch needs explicit approval)

Work through the `runpod-launch` skill (`.claude/skills/runpod-launch/SKILL.md`) before,
during and after every paid pod.

The entrypoint is fetched from GitHub, so the commit must be pushed first.

```bash
IMAGE=ghcr.io/hsiang-linc/franka-il-lerobot-square@sha256:c15771e77b6332985f20a2f1f421cfa6700fce29d37ea739a8d6d7975316aa81
REF=$(git rev-parse HEAD)   # must exist on GitHub

# Step 0: CPU probe (cents). Checks what the docs leave open: RUNPOD_API_KEY in a custom image,
# self-deletion, the start command's quoting, secrets, Hub access.
runpodctl pod create --name fil-probe --compute-type CPU --cloud-type SECURE --image "$IMAGE" \
  --container-disk-in-gb 30 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/probe.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"

# Step 1: RTX 4090 smoke (about 20-30 min).
runpodctl pod create --name fil-smoke --gpu-id "NVIDIA GeForce RTX 4090" --cloud-type SECURE \
  --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 40 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/smoke.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

## Production ACT sweep (#17, D14)

One RTX 4090 runs the 8-, 20-, and 40-step prediction settings concurrently. Each uses
the manifest's pinned train revision and 180 episodes, seed 0, batch size 8, 8 executed
actions, 100,000 updates, and a full checkpoint every 20,000 updates. Simulator rollouts
are disabled during training. At 591 MiB per checkpoint in the concurrency smoke, the
15 checkpoints total about 8.7 GiB before Hub history and deduplication.

The entrypoint checks Hub visibility and rejects checkpoint repos that already contain
a run. Confirm the existing `HF_hub` token has the permissions listed above. Confirm the
current Secure Cloud price and approve this launch before provisioning. The example watchdog
is eight hours from entrypoint start. At the historical smoke rate of $0.89/h, that is about
$7.12 of runtime plus startup time. The 500-update smoke excluded checkpoint uploads.

```bash
runpodctl pod create --name fil-square-act --gpu-id "NVIDIA GeForce RTX 4090" --gpu-count 1 \
  --cloud-type SECURE --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 40 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/act.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

Use the two monitors below after provisioning. A completed run has step tags `020000`,
`040000`, `060000`, `080000`, and `100000`. The entrypoint verifies the checkpoint and
resume files at these tags, records the tag commits and local weights SHA-256 values in
the report repo, and deletes the pod. For an interrupted run with at least one uploaded
checkpoint, approve a follow-up session and use LeRobot's native resume command inside
the same image, with `MODEL_REPO` set to the affected run and `RESUME_DIR` to a new local
output directory on that pod:

```bash
lerobot-train --config_path="$MODEL_REPO" --resume=true --steps=100000 \
  --save_checkpoint_to_hub=true --output_dir="$RESUME_DIR"
```

Resume loads the highest uploaded checkpoint, including optimizer and RNG state. A run
interrupted before its first upload needs a fresh start. The `act` entrypoint starts a
fresh sweep only. When the watchdog fires, it syncs Trackio and uploads the report (each
step time-limited) before deleting the pod. If that upload fails, use the tags, the Trackio
bucket snapshot and RunPod logs to recover the available evidence.

### Live Trackio

The three runs log to one local Trackio database on the pod, so one dashboard overlays them.
Every `FIL_SYNC_SECONDS` (60) a background loop takes a consistent copy with the SQLite backup
API and syncs it to `hf://buckets/$FIL_TRACKIO_BUCKET/runs/<pod id>/trackio/` (latest only).
A failed sync is logged in `trackio_sync.log` and never stops training. The normal exit and
the watchdog both do a final sync before the report upload; the report keeps that snapshot
under `trackio/` and records the bucket path and its SHA-256 in `trackio_sync.json`.

On CLAIX, pull the latest snapshot and view it (repeat the pull to refresh):

```bash
jobs/pull_trackio.sh <pod-id> [--check]
TRACKIO_DIR=$HPCWORK/franka-il/runs/trackio_live/<pod-id>/trackio trackio show --project franka-square-act
```

The pull swaps a symlink to the new snapshot atomically. `--check` runs
`jobs/check_trackio.py`, which prints one line per ERROR/WARN finding (stalled steps, NaN
loss, throughput drops, divergence) and exits 1 on any ERROR. A run that has reached its
configured `--steps` (from the Trackio run config) counts as finished, not stalled. Use the RunPod monitors for
pod status and lifecycle logs.

To follow a whole run, start one watcher in the background instead of an ad-hoc loop:

```bash
mkdir -p "$HPCWORK/franka-il/runs/trackio_live/<pod-id>"
nohup jobs/pull_trackio.sh <pod-id> --watch --env cloud/act.env.json \
    >> "$HPCWORK/franka-il/runs/trackio_live/<pod-id>/watch.log" 2>&1 &
```

Every `--every` minutes (10) it pulls and checks and writes one `HH:MM` (Europe/Berlin) line: the `--check`
result (findings joined by ` | `) or `PULL-FAILED <reason>`, which does not stop it. It ends with
`END pod gone | <final check>` (exit 0, or 1 on an ERROR) once `runpodctl pod get` reports
`not_found` (read-only), or `END timeout ...` (exit 2) after the env file's `FIL_MAX_SECONDS` + 30 min.
Persistent `runpodctl` errors give one `WARN runpodctl unreachable` line. For DP, pass
`--env cloud/dp.env.json` and set `FIL_TRACKIO_PROJECT=franka-square-dp`. Agents follow the log with
`tail -n0 -f .../watch.log` in a monitor, so re-arming the monitor does not replay old lines.

## Production Diffusion Policy run (#14, D14)

One RTX 4090 trains one LeRobot Diffusion Policy run with the official Square image settings
(`diffusion-policy.cs.columbia.edu/data/experiments/image/square_ph/diffusion_policy_cnn/config.yaml`):
seed 0, the manifest's pinned train revision and 180 episodes, 200,000 updates, a full
checkpoint with EMA every 40,000 updates, no simulator rollouts. The entrypoint sets every
value explicitly; the accepted SIF parses the exact arguments (`tests/test_dp_mode.py`).

| Official value | LeRobot 0.7.0 argument | Status |
|---|---|---|
| horizon 16, n_obs_steps 2, n_action_steps 8 | `policy.horizon`, `n_obs_steps`, `n_action_steps` | match |
| robomimic ResNet18, no pretrained weights | `vision_backbone=resnet18`, `pretrained_backbone_weights=null` | match |
| `obs_encoder_group_norm` (groups = channels/16) | `use_group_norm=true` (channels//16) | match |
| one robomimic encoder per camera | `use_separate_rgb_encoder_per_camera=true` | match |
| SpatialSoftmax 32 keypoints, Linear 64→64 | `spatial_softmax_num_keypoints=32`, Linear 64→64 **+ ReLU** | difference (LeRobot code) |
| random 76×76 crop per sample, center crop at eval | `crop_shape=[76,76]`, `crop_is_random=true`, center crop in eval | difference: one random offset per camera per batch (LeRobot code) |
| U-Net down_dims 512/1024/2048, kernel 5, n_groups 8, step embedding 128, FiLM scale, global obs conditioning | `down_dims`, `kernel_size`, `n_groups`, `diffusion_step_embed_dim`, `use_film_scale_modulation=true` | match |
| DDPM, 100 train and 100 inference steps, `squaredcos_cap_v2`, beta 1e-4 to 0.02, epsilon, clip_sample, `fixed_small` | `noise_scheduler_type=DDPM`, `num_train_timesteps=100`, `num_inference_steps=100`, matching beta and clip fields; diffusers default `fixed_small` | match |
| AdamW lr 1e-4, betas 0.95/0.999, eps 1e-8, weight decay 1e-6 | `use_policy_training_preset=false`, `optimizer.type=adamw` with the same values | match (the preset is Adam) |
| no gradient clipping | `optimizer.grad_clip_norm=0` | match (the preset clips at 10) |
| cosine, 500 warmup, over 8000 epochs (about 3.6M updates) | `scheduler.type=diffuser`, `name=constant_with_warmup`, 500 warmup | approximation: the official LR stays ≥ 0.99 of peak up to 200k (0.97 at 400k); LeRobot's cosine would decay to 0 at `--steps` |
| EMA power 0.75, inv_gamma 1, decay 0 to 0.9999, from step 0 | `ema.type=warmup` with the same values | match |
| batch 64 | `batch_size=64` | match |
| 8 workers | `num_workers=$FIL_WORKERS_DP` (4) | throughput only; smoke `data_s` 0.004 |
| seed 42, 3 seeds, 8000 epochs, rollouts every 50 epochs | seed 0, 200k steps, `save_freq=40000`, `env_eval_freq=0` | D14 |
| absolute 10-D actions (rotation 6D), range normalized | 7-D delta OSC, `MIN_MAX` | accepted difference (D14) |
| eef pos, quat, gripper qpos; pos and qpos range normalized, quat identity | 9-D `observation.state`, `MIN_MAX` on all 9 | difference (quat also min-max) |
| images range normalized to [-1, 1] | `VISUAL` `MEAN_STD` from dataset stats | difference (per-channel affine) |
| 98% of 200 demos, padding 1 before / 7 after | 180 train episodes (D14); `drop_n_last_frames=7` and edge padding give the same windows (read from code, not tested) | split per D14 |

Smoke rate with EMA at batch 64: 0.105 s per update and 6.3 GB GPU memory
(`results/runpod_smoke.json`), so about 5.8 h for 200k updates. That estimate excludes startup and
the five synchronous checkpoint uploads, about 5.6 GB each. These need about 28 GB of local disk,
so use a 60 GB container disk. Evaluate `pretrained_model_ema/` (the EMA weights), not `pretrained_model/`.

Before the launch, create the private model repo `Hsiang-Lin/fil-square-dp-v1` (`FIL_DP_REPO`) and give
the `HF_hub` token write access to it. The entrypoint exits if it is missing, public or already holds a run.
The report goes to the existing `Hsiang-Lin/fil-square-act-runs` under `runpod/dp-<pod id>/`, and Trackio
snapshots go to the existing bucket under `runs/<pod id>/`, so no other new resource or token scope is
needed. The watchdog allows 8 h, about $7.12 at $0.89/h.

```bash
runpodctl pod create --name fil-square-dp --gpu-id "NVIDIA GeForce RTX 4090" --gpu-count 1 \
  --cloud-type SECURE --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 60 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/dp.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

A completed run has tags `040000` to `200000`; the entrypoint also requires the EMA files at each tag.
The constant learning rate keeps the D14 extension to 400k a plain resume: the ACT resume command above with
`MODEL_REPO=$FIL_DP_REPO` and `--steps=400000` (it restores the EMA state too).
Live Trackio works as for ACT: `FIL_TRACKIO_PROJECT=franka-square-dp jobs/pull_trackio.sh <pod-id> [--check]`,
then `trackio show --project franka-square-dp`.

## Monitor

Use [`watch_pod.sh`](watch_pod.sh) instead of new polling scripts. It is read-only and prints
one line per event, so it works in a terminal and as an agent background monitor, where each line
becomes one notification. Run both modes in parallel after `pod create`:

```bash
cloud/watch_pod.sh status <pod-id> [max-min]  # state on change every 30 s; exits when the pod is gone
                                              # (prints account spend/hr) or with TIMEOUT after max-min
cloud/watch_pod.sh logs <pod-id>              # entrypoint output plus container start/stop/errors;
                                              # pull progress and training step lines filtered out
```

Afterwards, `runpodctl me` should show `currentSpendPerHr` 0. If `status` ends with TIMEOUT, or the
pod is still listed after `FIL_MAX_SECONDS`, delete it with `runpodctl pod delete <id>`. If
self-deletion fails, the entrypoint sleeps so the pod can be inspected. For raw logs, run
`runpodctl pod logs <id> [--follow]` (JSON lines; `source` is `container` or `system`).

Measured on the CPU probe (2026-12-02): the 4.7 GB image pulls in about 5.5 min. The pod-scoped
`RUNPOD_API_KEY` is injected into custom images, and self-deletion via REST v2 returns 204.

The report lands in the mode's `FIL_HUB_REPO` under `runpod/<mode>-<pod id>/`. It contains the
entrypoint log, `env.json` (RunPod variable names only, never values), training logs, GPU and CPU
load every 10 s, exit codes, checkpoint file listings and, for `act` and `dp`, the final Trackio snapshot.
ACT CPU metrics cover each trainer's process tree (including data workers). RSS sums can count
shared pages more than once. Analysis happens on CLAIX.

## pi0 + LoRA smoke (D16, #22)

Arguments come from `configs/square/pi0_lora.args` (shared with the CLAIX CPU smoke
`jobs/pi0_train_smoke.sh`). The pod first loads the gated PaliGemma tokenizer with `HF_TOKEN` and
stops if the token cannot read it, then trains 250 steps (batch 32) with one Hub checkpoint and
resumes from it to 300. A checkpoint is about 5 GB (adapter 1.7 GB including the fully trained
vision tower, optimizer state 3.3 GB; CPU smoke job 6272523), so it counts against the Hub quota.

```bash
runpodctl pod create --name fil-pi0-smoke --gpu-id "NVIDIA A40" --gpu-count 1 --cloud-type SECURE \
  --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 80 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/pi0smoke.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

### pi0 step-time comparison (D16, #22)

`pi0timing` runs the same arguments for 20 steps each (batch 32, no checkpoint, no Hub push) in
three settings: base, A (`--accelerator.mixed_precision=bf16`) and AB (A plus
`--policy.empty_cameras=0`). It writes `timing_summary.json` (median update time over steps 6-20,
data wait, peak memory, exit code) after each setting and continues after a failed one. The
watchdog allows 30 min. Follow the step lines with `cloud/watch_pod.sh logs <pod-id> steps`.
`FIL_TIMING_SETTINGS` picks the settings (default `base A AB`); `ABE` is AB with LoRA on the
action expert only (vision tower and PaliGemma frozen). Override it at launch, e.g.
`--env "$(sed "s/@REF@/$REF/g" cloud/pi0timing.env.json | jq -c '.FIL_TIMING_SETTINGS="AB ABE"')"`.

```bash
runpodctl pod create --name fil-pi0-timing --gpu-id "NVIDIA A40" --gpu-count 1 --cloud-type SECURE \
  --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 80 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/pi0timing.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

## pi0 + LoRA production run

`pi0train` trains pi0_base + LoRA (`configs/square/pi0_lora.args`, D16) on the absolute-action
dataset (`square-ph-image84-abs`, train revision from `results/lerobot_dataset_abs_manifest.json`)
for 6k steps at batch 32 on one A40 (about 8.4 s per step, about 14 h). The held-out loss on the
manifest's 20 validation episodes is logged every 500 steps (episodes = train + valid,
`eval_split=0.1`). Each checkpoint's `pretrained_model` (about 1.7 GB) is uploaded to
`FIL_PI0_REPO` under `checkpoints/<step>/` once LeRobot has finished writing it; only the last
step's `training_state` (about 3.4 GB) is uploaded. The mode then checks every adapter's SHA-256
against the Hub. The destination repo must exist and be private before launch. Trackio
snapshots go to `FIL_TRACKIO_BUCKET`. Follow steps with `cloud/watch_pod.sh logs <pod-id> steps`.

```bash
runpodctl pod create --name fil-pi0-train --gpu-id "NVIDIA A40" --gpu-count 1 --cloud-type SECURE \
  --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 80 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/pi0train.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

## pi0 inference latency (D16 latency card, Part A)

`pi0latency` measures the evaluated policy (`pi0abs-006000`) on one RTX 4090: eager with LoRA
unmerged, LoRA merged and merged + `torch.compile`, each at 10, 5 and 1 Euler steps
(`jobs/pi0_latency.py`: 20 observations, 10 warm-up and 200 timed calls, agreement check against
the eager actions). The pod downloads the repository at `FIL_REF`, `lerobot/pi0_base` at its pinned
revision, the adapter at the manifest commit (SHA-256 checked) and the raw Square
`low_dim_v15.hdf5` (environment metadata only, SHA-256 checked). The image has no C compiler, which
Triton needs for `torch.compile`, so the mode installs `gcc` and `libc6-dev` with apt and checks
compile on a tiny function before it runs offline. The first run (pod jftwh8v7gh1e1x) lacked this
step and recorded only eager and merged. It writes
`latency.json`, `inputs.json` and `pi0_latency.log` to the report repo. The watchdog allows 60 min.

```bash
runpodctl pod create --name fil-pi0-latency --gpu-id "NVIDIA GeForce RTX 4090" --gpu-count 1 \
  --cloud-type SECURE --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 60 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/pi0latency.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```
