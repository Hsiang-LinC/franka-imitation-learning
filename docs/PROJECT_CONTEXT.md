# Session handoff

## Current state (2026-12-01)

- Phase 1 done: Lift warm-up (#23), Can and Square BC-RNN state-based baselines (#12, #15),
  PR #26 merged (42714f7). Results: docs/BASELINE.md. Optional open questions (not phase-2
  prerequisites): (a) are some Square insertion failures simulator-consistency effects
  (replay fails 19/200 demos post-contact)? (b) nut yaw: mod-90 effect did not replicate on
  seed 1; full handle direction is an untested hypothesis needing a fresh seed.
- Container image accepted on CLAIX (#28, job 6138711): replay 181/200, same failures as
  `sim-square`; re-rendered pixels identical to the training images (400/400 sampled frames).
- Phase 2, roadmap step 7 (#16) on branch `phase2/square-lerobot-dataset` (PR #31): images
  rendered (200/200 checks pass), LeRobotDataset converted (T1–T4 pass), pushed to the private
  Hub repo (`main` + `train` stats branch, `results/lerobot_dataset_manifest.json`). Converted
  float32 actions replay 179/200 (demo_44, demo_174 flip near the end; accepted).
  Next: step 8 Colab pilot; ACT/DP theory in parallel.
- Compute rule (D1, D11, revised 2026-11-30): GPU-bound work on rented GPUs (Colab free pilot,
  then RunPod Secure Cloud, prepaid cap ≤ €50 own money); CPU-bound work on CLAIX. GCP and
  Azure for Students gave no usable GPU credit or quota.
- Action horizons: LeRobot defaults differ from the papers; the aligned proposal (both execute
  8 steps) is frozen with the benchmark (D9, #14).
- Teaching mode: Claude writes the code; the user decides designs, predicts results before
  seeing them, runs CLAIX jobs and approves every spend and publication.
- Track B (D5) paused until after phase 2. ACT, DP and SmolVLA come from LeRobot 0.7.0 (D9).

## Environment facts

- CLAIX: no Anaconda/Conda; use `venv` + `python -m pip`; uv not required. Upstream
  sources are cloned outside the repo, checked out at the pin, then `pip install -e .`.
- CLAIX student quota: 500 core-h and 3 GPU-h per month (`r_wlm_usage -q`, 2026-11-30).
- Container: `ghcr.io/hsiang-linc/franka-il-lerobot-square@sha256:c15771e7…` (tag `sha-21d051f`,
  with egl_probe and matplotlib), SIF `lerobot-square_c15771e77b63.sif` in
  `$HPCWORK/franka-il/images/`. Accepted on CLAIX by job 6138711 (`jobs/check_converted.sh`).
- Available modules: `Python/3.11.5`, `Python/3.12.3` (default). System Python 3.9.25.
- Rendering: no system libOSMesa. `module load GCCcore/13.3.0 Python/3.11.5 Mesa/24.1.3`
  loads together (login node, 2026-11-15) and Mesa provides `libOSMesa.so.8`.
  OSMesa rendering verified inside a CPU job (5813465).
- Planned locations: upstream checkouts and venvs in `$WORK/franka-il/{src,venvs}`;
  data and runs in `$HPCWORK/franka-il/{data,runs}`.
- Venvs: `$WORK/franka-il/venvs/{sim,sim-square,train}`. The optional Gymnasium venv was
  deleted on 2026-11-21; recreate it from `exercises/gymnasium/README.md` if needed.
  Venvs are location-dependent: recreate rather than move; use explicit interpreter
  paths in Slurm jobs.

## Verified evidence

- Optional CartPole exercise: CPU jobs 5765498/5765504, see
  [exercise guide](../exercises/gymnasium/README.md).
- Lift ph replay: 200/200 open-loop successes + MP4, CPU job 5813465 (docs/BASELINE.md).
- BC-RNN low-dim Lift training on CPU: 200 epochs, ≈5.5 s/epoch (docs/BASELINE.md).
- Closed-loop evaluation: epoch 200 49/50 on a fresh seed, CPU job 5856229 (docs/BASELINE.md).

## Tracking

Issues/milestones follow the three phases with native dependencies
(#15 <- #12; #14/#16 <- #15; #17/#21 <- #14, #16; #8 blocked by #2). GitHub Project
layout/ordering is unsynchronized: the CLI token lacks `read:project`.
Decisions live in docs/DECISIONS.md, also while tentative; issues hold evidence. The cloud
switch of 2026-11-26 was recorded only in #29 and left D11 stale until 2026-11-30.
#10 and #11 are still open although step 2 is done (evidence not yet posted).
