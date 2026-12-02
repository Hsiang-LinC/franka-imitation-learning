# Decisions

Current decisions only. Superseded options (an earlier Isaac Lab/Isaac Sim route,
exercise-first ordering, optional BC-RNN) are kept in Git history.

## D1 · Simulator, task and compute split (revised 2026-12-02)

Current stack: robosuite v1.5.x + MuJoCo 3.x + robomimic v0.5+, with robomimic's
v1.5 Franka datasets. Task ladder: Lift (warm-up) → Can → **Square** (main task);
Transport/ToolHang are optional stretch tasks. Reasons: robomimic provides the BC-RNN
baseline and the datasets, and Square has published Diffusion Policy results to
sanity-check against. This replaces MimicGen `stack_three_d0`, whose robosuite ≤1.4.1
pin blocked modern MuJoCo and robomimic's Diffusion Policy. Phase-2/3 policies train in
LeRobot (D9).

MuJoCo needs no RTX GPU (unlike Isaac Sim): physics runs on CPU and rendering uses
OpenGL via OSMesa (CPU) or EGL. Rule: work that a GPU speeds up substantially runs on
**rented GPUs** (D11); CPU-bound work stays on **CLAIX CPU**. CLAIX CPU runs replay, image
rendering, dataset conversion, low-dim training and analysis. Rented GPUs run image-based and
VLA training. Evaluation of all policies runs on CLAIX CPU in the accepted container, so no
new host needs a D9 replay check. Measured (job 6162902, Xeon 8468, `results/inference_timing.json`):
one Diffusion Policy chunk (DDPM, 100 steps) takes 3.9 s with 4 threads (memory-bandwidth
bound; 16 stacked environments take 19 s, 3.3× the throughput); ACT takes 15 ms; a Square
`env.step` takes 11 ms without and 110 ms with 84×84 two-camera OSMesa rendering. A GPU would
speed up only inference, while rendering stays on the CPU, and phase-2 evaluation is estimated
at under 5% of the CLAIX core-hours. Evaluation runs 4 threads per process and parallel
processes, not more threads: 8 threads were unstable on a shared node and gain little on
bandwidth-bound inference. CLAIX GPUs are used only for short checks. Reasons: BC-RNN low-dim Lift trains at ≈5.5 s/epoch on CPU and does not speed up
beyond ~2 cores (docs/BASELINE.md), so a full 2000-epoch run costs ≈13 core-h; the student
CLAIX GPU quota is 3 GPU-h/month (`r_wlm_usage -q`, 2026-11-30). RWTH computing-time
projects are not pursued for now.

## D2 · Baseline first, upstream code reused

Phase 1 reproduces BC-RNN end to end with upstream robomimic entry points;
phase 2 compares ACT and Diffusion Policy; phase 3 runs controlled sweeps and packages
the portfolio. We own configs, Slurm jobs, notebooks and evidence, not copies of
upstream trainers. Gymnasium and FK/IK are optional lessons.

## D3 · Freeze the benchmark before headline comparisons

Phase 1 uses development rollouts. Before ACT/Diffusion headline numbers, freeze the
evaluator, reset lists (ID/OOD) and success predicate. Any protocol change gets a new
version and the affected methods are rerun.

## D4 · Lift warm-up before the main task (2026-11-15)

Run the full replay → train → reload → rollout → video loop on robomimic Lift
(proficient-human, low-dim) first. Lift is short and reliably learnable, so failures
isolate environment/rendering/Slurm problems rather than task difficulty. Use the same
pipeline (scripts, rendering, Slurm setup) as the main task; simulator versions follow D6.
Lift results are a pipeline check, not portfolio results.

## D5 · Two learning tracks (2026-11-15)

- **Track A, reproduction:** upstream scripts, configs and Slurm jobs produce all
  reported numbers.
- **Track B, understanding:** small from-scratch implementations (diffusion policy,
  action chunking) in notebooks or `src/`, trained on the same low-dim data and compared
  against Track A. They exist to explain mechanisms; they never replace upstream
  results in headline tables unless evaluated under the frozen protocol.

## D6 · Simulator pins per dataset (2026-11-21)

Pin robosuite and MuJoCo separately for each dataset. Pick the combination on which the
most demos succeed under open-loop action replay. On a tie, pick the newer version. Only
combinations that satisfy each package's declared dependencies count. robomimic and the
trainer env stay shared.

## D7 · Phase-2 headline comparison uses RGB + proprioception (2026-11-25)

ACT and Diffusion Policy are compared on Square with camera images plus proprioception,
not privileged object state. Reasons: pretrained VLAs (D8) consume images, so only an
image-based baseline is comparable with them; state-only results do not show
vision-based manipulation. Low-dim runs stay useful for pipeline checks and Track B and
are labelled state-only. Image training runs on cloud GPUs (D1, D11).

## D8 · Pretrained VLA fine-tuning moves into phase 3 (2026-11-25)

Fine-tune an open pretrained VLA with PEFT (LoRA) on the same Square data. Evaluate it under
the frozen protocol (D3) alongside the from-scratch policies at several demonstration
budgets. Question: how does pretraining change data efficiency compared with training from
scratch? This replaces the former stretch goal S2 (#22).

Design (chosen 2026-11-25): Square only. The arms differ only in initialisation and are
trained on the same demonstration subsets:
- Diffusion Policy from scratch;
- SmolVLA from a VLM-only init (no robot pretraining, as in the SmolVLA paper's LIBERO runs);
- `smolvla_base` + LoRA (pretrained on SO-100 data, other embodiment);
- optional: `pi0_base` + LoRA at one budget (Franka in its pretraining; ≈3B, needs >22.5 GB).
Question: does cross-embodiment robot pretraining help on a new robot and task? Robot
pretraining has been measured on the real SO100 only, and π0 on Meta-World did not
benefit, so either outcome is informative. All arms use 84×84 inputs (SmolVLA upsamples;
reported as a limitation). Budgets and seeds are sized after the GPU pilot (D11).
Rejected: LIBERO for phase 3. It would need a second simulator pin (robosuite 1.4.0) and
benchmark, its main suites are near ceiling, and LeRobot ACT/DP are not
language-conditioned. LIBERO is a stretch after the portfolio.

## D9 · LeRobot hosts phase-2/3 policies, run from one container (revised 2026-11-30)

ACT, Diffusion Policy and SmolVLA train in LeRobot (v0.7.0, pinned by commit). One dataset
conversion serves all three, ACT and DP share the ResNet18 encoder at native 84×84
resolution, and LeRobot is the ecosystem pretrained VLAs ship in. robomimic stays for
BC-RNN and the datasets. One robomimic Diffusion Policy run at full budget checks the
LeRobot DP result. Rejected: robomimic DP plus LeRobot ACT (two trainers, unmatched
encoders).

LeRobot needs Python ≥3.12, so it cannot share the 3.11 venvs. One container image
(LeRobot + robosuite 1.5.1 + MuJoCo 3.2.7 + OSMesa) does conversion, cloud training
(Docker) and CLAIX evaluation (Apptainer). This deviates from the venv convention because
the same image must run on both sides. LeRobot forces numpy ≥2, so the image cannot match
`sim-square` exactly (local replay: 182/200 vs 181/200). Acceptance is therefore statistical
consistency, not identity: on CLAIX, Square ph replay in the container is paired per demo with
`sim-square`; it passes if the exact McNemar test is not significant (p ≥ 0.05) and the 12 demos
that fail on every MuJoCo version (D6) also fail in the container. All phase 2–3 methods are
evaluated in this image, so they stay mutually comparable; BC-RNN keeps `sim-square` and is
not compared directly with RGB methods (D7). If the check fails, split simulator and policy
into separate processes instead. GitHub Actions builds the image once and pushes the same digest
to ghcr.io; CLAIX and the GPU host pull it by digest. The existing venvs stay for robomimic work.
Every new evaluation host type repeats this replay check: physics outcomes can depend on the
CPU (demo_188 succeeds on a Mac and fails on CLAIX, #28). Evaluation renders with
`MUJOCO_GL=osmesa` on every host, so evaluation frames come from the same renderer type as the
training images (pixel agreement tested on CLAIX: identical, #16).

Phase 2 starts from each method's paper settings (ACT also gets the small sweep of D13), with action horizons expressed for Square's 20 Hz
control rate (median demo 150 steps = 7.5 s). LeRobot 0.7.0 defaults differ: Diffusion
Policy 2/64/32 (observation/prediction/executed steps, tuned on PushT) and ACT chunk 100,
executed 100 (5 s, two thirds of a demo). A different executed horizon changes closed-loop
reactivity, so it would confound the method comparison. Proposal, frozen with the benchmark
(#14, roadmap step 9): both methods execute 8 steps (0.4 s) before re-planning; prediction
length keeps each paper's duration (Diffusion Policy 16 steps, as in the robomimic template;
ACT 40 steps = the paper's 2 s); observation steps are method-specific (DP 2, ACT 1); ACT
temporal ensembling off. The robomimic Diffusion Policy check uses the same 2/16/8. The
executed horizon is varied in the phase-3 sweep. Tracking uses LeRobot's built-in Trackio
(v0.7.0 removed W&B). Track B is paused until after phase 2.

## D10 · Hugging Face Hub is the artifact hub (2026-11-25)

Every artifact has exactly one home:

| Artifact | Home |
|---|---|
| Upstream raw datasets | `robomimic/robomimic_datasets` on the Hub, pinned revision + SHA256 (unchanged, read-only) |
| Derived datasets (rendered images, LeRobotDataset conversion) | Own private Hub dataset repo |
| Checkpoints behind a reported result, from any trainer (incl. CLAIX BC-RNN) | Own private Hub model repo |
| Intermediate training checkpoints | GPU runs: private Hub model repo per run, full checkpoints incl. resume state, tagged by step (pruned after selection); CLAIX runs: `$HPCWORK` |
| Rollout videos and episode logs | CLAIX `$HPCWORK`; selected clips as release assets (D12) |
| Code, configs, split/budget manifests, checksums | Git |
| Run evidence | The relevant GitHub issue |

This follows the LeRobot convention (`repo_id` + revision). CLAIX and cloud jobs read and
write the same place. Demonstration budgets are episode lists in a manifest, not dataset
copies. Repos go public only after the dataset and model licenses are verified.

## D11 · Rented GPUs: Colab pilot, RunPod Secure Cloud runs, prepaid cap (2026-11-30)

The GCP plan is void: the account has paid Google services before, so it gets no trial
credit, and trial credit no longer covers Vertex AI for sign-ups from 2026-11-16. Azure for
Students (tried 2026-11-26, #29) produced no GPU quota result and is no longer pursued. Free GPUs are not available, so GPU
work is paid.

- **Pilot: Colab free tier (T4, 16 GB).** Short ACT and Diffusion Policy runs measure step
  time, peak GPU memory and resume from a checkpoint. Not for the sweeps: sessions end
  unpredictably. Measured on an RTX 4090 smoke pod: DP steps 4.2× and ACT steps 1.2× faster than
  the T4 (ACT at batch 8 is overhead-bound), #29.
- **Training: RunPod Secure Cloud** (evaluation runs on CLAIX, D1). It holds a SOC 2 Type II
  attestation and runs on dedicated machines in certified data centres. Community Cloud and
  Vast.ai (individual hosts, contractual protection only) are rejected. One GPU type for all
  runs, so hardware is not a confound: A40 48 GB (also fits the optional pi0 arm) or
  RTX 4090 24 GB, chosen by cost per training step from the pilot.
- **Cap: prepaid balance, at most €50 of own money**; topping up needs explicit approval. The
  balance is a hard limit, so no billing kill-switch is needed.
- **Control from CLAIX with `runpodctl`** (API key outside Git); no wrapper around its
  commands. `cloud/` holds what the CLI does not: a committed pod config (image digest, GPU
  type, environment, command) and a container entrypoint that records the GPU and CPU model,
  runs `lerobot-train`, and deletes its own pod on exit or failure (trap plus a
  maximum-runtime watchdog). Checkpoints use LeRobot's built-in `--save_checkpoint_to_hub`:
  every save uploads the full checkpoint, optimizer state included, to the run's Hub model
  repo, tagged by step, and resume downloads it back, so no network volume is needed.
  `--policy.private=true` is mandatory: the upload defaults to a public repo. The Hub private
  storage quota is 100 GB across all private repos (account settings, checked by the user
  2026-12-02). A Diffusion Policy checkpoint with EMA is 5.6 GB (3.3 GB without), so the quota
  holds about 18 of them: each run saves few checkpoints (save frequency fixed in #14).
  Evaluation needs only `pretrained_model*/`; `training_state/` is needed only to resume.
  Deleting files may not free quota while they remain in the repo history (unverified). On-demand pods, not spot.
- **Monitoring:** pod status, cost and logs through `runpodctl` and the console; training
  metrics plus GPU/CPU load (logged every 10 s) through LeRobot's built-in Trackio, synced to
  a private Hugging Face Space.
- Secrets: a fine-grained HF token limited to the project repos, passed as a RunPod secret.

Rejected: GCP Vertex (no credit, see above); Azure for Students (no GPU quota obtained); AWS free plan
(GPU instances excluded); Lambda (no single-GPU self-serve offer confirmed); Colab for the
sweeps (unreliable sessions); W&B/Comet (LeRobot 0.7.0 ships only a Trackio logger, so W&B
would need an image rebuild, a new D9 acceptance and a local logger shim around the upstream
trainer; decided 2026-11-30 to stay with Trackio).
Prices and the A40/4090 choice are checked live before the first paid run. Each provisioning
and spending step needs explicit approval.

## D12 · Results are presented as a project page (2026-11-25)

Analysis notebooks are the single source. Quarto renders them to a GitHub Pages project
page with figures and clips. The README carries a headline clip, the results table and
links. Videos are hosted as release or Hub assets, not in notebook outputs. This follows
the paper-plus-project-page convention of the Diffusion Policy and ACT papers.

## D13 · Portfolio framing: a light comparison, not a benchmark study (2026-12-02)

The project shows a working progression BC-RNN → ACT → Diffusion Policy → VLA on one task and
one evaluator, with honest numbers and failure analysis. It does not set out to prove one method
better. Kept, because they decide credibility at low cost: one frozen evaluator for every policy
(same resets, episode count and success predicate); the same inputs, data split and executed
horizon (8 steps, D9); successes/trials with Wilson intervals; LeRobot DP checked against the
Diffusion Policy paper's Square result as a pipeline check; success and failure clips. Dropped:
matched training-budget units, power analyses and multi-seed significance tests for the
headline table. Diffusion Policy keeps its paper settings, which were tuned on robomimic, including EMA weights. ACT's
paper settings come from ALOHA at 50 Hz, so ACT also gets a small pre-registered sweep over
chunk length, `kl_weight` and learning rate (about 6 settings), chosen on selection resets and
evaluated once on report resets; the sweep and its outcome are part of the write-up.

Diffusion Policy is also evaluated with a DDIM sampler (10 steps) on the same checkpoint and
the same report resets as its DDPM headline (100 steps). Both samplers use the same trained
model, so this is a paired comparison of sampling quality against inference time (3.9 s vs
0.3 s per chunk on CLAIX); whether LeRobot accepts the sampler override at load time is
checked in #14.

## D14 · Phase-2 evaluation protocol and training budget (draft 2026-12-03, #14)

Agreed with the user, item by item; frozen together with the rollout adapter in #14.

- **Question:** what success rate and failure modes LeRobot ACT and Diffusion Policy reach on
  Square, trained on the 180 ph train demos (RGB + proprioception), under one frozen
  evaluator. Each method is implemented and validated; no ranking (D13).
- **Resets:** phase-1 seed 0 (50 episodes) selects checkpoints and ACT settings; phase-1
  seed 1 (50 episodes) is the report set, used once per final setting (DDIM included). Same
  starts as BC-RNN (74% on seed 1, docs/BASELINE.md), so failures can be paired per start.
  The adapter must reproduce the phase-1 initial-state hashes (robosuite 1.5.1 NutAssembly:
  seed `np.random` after building the env). No OOD list in phase 2.
- **Episode:** horizon 400 steps (20 s), stop on success; robosuite `_check_success()`.
  Failures are classified automatically from simulator state (`grasp_miss`, `drop`,
  `on_peg_top`, `wedged`, `other`; thresholds measured on demo trajectories and frozen before
  evaluation), and sampled clips are checked by eye.
- **Diffusion Policy settings** follow the official Square image config
  (`diffusion-policy.cs.columbia.edu/data/experiments/image/square_ph/diffusion_policy_cnn`),
  not LeRobot 0.7.0 defaults: ResNet18 from scratch (`pretrained_backbone_weights=None`),
  GroupNorm (`use_group_norm=True`; the official config notes EMA fails with BatchNorm),
  random 76×76 crop of the 84×84 images, EMA, DDPM 100 steps. Known difference: the official
  run uses absolute actions (`image_abs.hdf5`); our dataset uses delta OSC actions, so the
  paper number (about 0.9) is a reference, not a strict reproduction target.
- **Training budget:** DP 200k steps, checkpoint every 40k. The official logs (3 seeds,
  about 1.43M steps each) reach 0.86 at 22–45k steps and plateau at 0.91–0.92 from about
  135k steps, so 200k (their epoch ≈ 445) is past the plateau onset. Pre-registered
  extension: if the last checkpoint is the best on seed 0 and beats the previous one by ≥ 3
  successes, resume from the Hub to 400k. ACT 100k steps, checkpoint every 20k (the ACT
  paper's 2000 epochs sample one timestep per episode: 2000 × 180 / 8 = 45k steps; its README
  suggests ≥ 5000 epochs for harder data). Checkpoint selection: most successes on seed 0,
  ties to the later checkpoint. Estimated cost about $18 (≈ $23 with the DP extension).
- **Open:** ACT sweep values (chunk length, `kl_weight`, learning rate; about 6 settings),
  training seeds, and the final cost table.
