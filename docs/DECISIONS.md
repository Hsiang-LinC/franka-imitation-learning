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
  metrics plus GPU/CPU load (logged every 10 s) through LeRobot's built-in Trackio, logged
  pod-locally and synced as SQLite snapshots every 60 s to a private HF Bucket, then viewed
  on CLAIX with local `trackio show` (2026-12-03). No hosted Space: CPU Basic returned HTTP
  402 for the current plan, and ZeroGPU rejected startup because the Trackio app has no
  `@spaces.GPU` function. The final snapshot is also in the private Hub report.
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

Hosting (agreed 2026-12-07, replaces the tentative Hugging Face Space preference of 2026-12-03):
Quarto renders the committed, executed notebooks to GitHub Pages, linked from the README. A
Space would end up static because pi0 inference needs a GPU, and every Space upload needs a
separate approval.
Deployment (user, 2026-12-09): `.github/workflows/pages.yml` renders the site on every push to
`main` that touches it and deploys with GitHub Actions (Pages source: Actions). Pull requests
only render. URL: https://hsiang-linc.github.io/franka-imitation-learning/

Narrative (agreed 2026-12-07, #22): the page is organized around the evaluation process and
its rigor, not around methods or the VLA. The method progression (BC-RNN, ACT, DP, pi0) is the
skeleton. Each section leads with how we know whether a claim holds: paired resets, selection vs
report seeds, exact tests, failure taxonomy. Audience: robot-learning hiring teams (30 s README,
5 min page, notebooks and issues for interviews).

Page structure (agreed 2026-12-08, #22): the page text is one hand-written `index.qmd`, drafted
first as a Claude Docs artifact; from 2026-12-08 `index.qmd` is the only copy edited, and the artifact
is kept unchanged as history. Figures are not copied: `{{< embed >}}` pulls labelled outputs
(`#| label:`) from the committed, executed analysis notebooks, so each figure links back to its
source notebook. Quarto does not re-execute the notebooks. The notebooks are also rendered as
Analyses pages with code folded. AI assistance is stated once, in a "How this was built" note at
the end of the page, not per section.

Confidence badges (agreed 2026-12-08, #22): each finding and headline carries one small badge, set
by the type of evidence: **Confirmed** (rule or test recorded before the run, p < 0.05),
**Not significant** (recorded before the run, p ≥ 0.05) and **Exploratory** (found after looking
at the data). A claim with parts of both kinds carries one badge per part. The legend sits once in
the evaluation-protocol section.

Visual style (agreed 2026-12-08, #22): a paper project-page header (title, author, link buttons
Code / Notebooks / Models / Issues, headline clip) over a plain built-in Quarto theme (`cosmo`)
with a small custom stylesheet that also holds the badge colours.

Unverified claims (agreed 2026-12-08, #22): every literature or hardware claim in `index.qmd` not yet
checked against its primary source carries an HTML comment `<!-- CHECK: what to verify -->` right
after it. The comments are invisible on the page; `grep -n "CHECK:" index.qmd` lists them. The
section's draft-note points to them. Remove a comment only after reading the source, and no CHECK
comment may remain when the page is published. The forward-looking sim-to-real section is written
impersonally ("the first measurement is ..."), not "I would".

Writing style (agreed 2026-12-09, #22): short sentences, no semicolons joining sentences, and
lists set as bullets rather than run into a paragraph.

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
0.3 s per chunk on CLAIX). In #14, CLAIX job 6178867 loaded a local DP test checkpoint with
the DDIM override and ran the 10-step scheduler. Evaluation of trained weights is pending.

## D14 · Phase-2 evaluation protocol and training budget (draft 2026-12-03, #14)

The user agreed to all six design items. The rollout adapter smoke passed (CLAIX job 6178867;
see `docs/PROJECT_CONTEXT.md`). Evaluator completion and failure-mode calibration can run
in parallel with training. Freeze failure thresholds and the full evaluator before scoring
trained checkpoints.

- **Question:** what success rate and failure modes LeRobot ACT and Diffusion Policy reach on
  Square, trained on the 180 ph train demos (RGB + proprioception), under one frozen
  evaluator. Each method is implemented and validated; no ranking (D13).
- **Resets:** phase-1 seed 0 (50 episodes) selects checkpoints and ACT settings; phase-1
  seed 1 (50 episodes) is the report set, used once per final setting (DDIM included). Same
  starts as BC-RNN (74% on seed 1, docs/BASELINE.md), so failures can be paired per start.
  The adapter must reproduce the phase-1 initial-state hashes (robosuite 1.5.1 NutAssembly:
  seed `np.random` after building the env). No OOD list in phase 2.
- **Episode:** horizon 400 steps (20 s), stop on success; robosuite `_check_success()`.
  Failures are classified automatically from simulator state in two levels
  (`src/franka_il/failure_modes.py`): the furthest stage reached (`grasp`, `transport`,
  `place`, `insert`; a nut held or carried counts as reaching transport) and cause tags
  (`no_release`, `high_release`, `misaligned_release`, `slip`, `off_handle_grasp`).
  Thresholds are measured on the demos (`configs/square/failure_thresholds.json`) and frozen
  before evaluation; sampled clips are checked by eye.
- **Diffusion Policy settings** follow the official Square image config
  (`diffusion-policy.cs.columbia.edu/data/experiments/image/square_ph/diffusion_policy_cnn`),
  not LeRobot 0.7.0 defaults: ResNet18 from scratch (`pretrained_backbone_weights=None`),
  GroupNorm (`use_group_norm=True`; the official config notes EMA fails with BatchNorm),
  random 76×76 crop of the 84×84 images, EMA, DDPM 100 steps, AdamW without gradient clipping.
  LR schedule (agreed 2026-12-03): keep the official per-step LR, not its shape. The official
  cosine spans about 3.6M updates and stays ≥ 0.99 of peak up to 200k (0.97 at 400k), so we use
  constant 1e-4 after 500 warmup steps; a cosine sized to our 200k would anneal to 0, a regime
  the official logs never cover, and break the 400k extension. A cosine-to-200k run is an
  optional later ablation. LeRobot differs in two model details we do not patch (Track A): one
  random-crop offset per camera per batch, and a ReLU after the SpatialSoftmax projection.
  Results are reported as LeRobot DP with official hyperparameters. Known difference: the official
  run uses absolute actions (`image_abs.hdf5`); our dataset uses delta OSC actions, so the
  paper number (about 0.9) is a reference, not a strict reproduction target.
- **Training budget:** DP 200k steps, checkpoint every 40k. The official logs (3 seeds,
  about 1.43M steps each) reach 0.86 at 22–45k steps and plateau at 0.91–0.92 from about
  135k steps, so 200k (their epoch ≈ 445) is past the plateau onset. Pre-registered
  extension: if the last checkpoint is the best on seed 0 and beats the previous one by ≥ 3
  successes, resume from the Hub to 400k. ACT 100k steps, checkpoint every 20k (the ACT
  paper's 2000 epochs sample one timestep per episode: 2000 × 180 / 8 = 45k steps; its README
  suggests ≥ 5000 epochs for harder data). Checkpoint selection: most successes on seed 0,
  ties to the later checkpoint.
- **ACT sweep (item 5, agreed):** how does the prediction horizon affect
  closed-loop success and failure modes at a fixed replanning rate? Test `chunk_size`
  8, 20, and 40 (0.4, 1.0, and 2.0 s at 20 Hz). The 40-step point preserves the ACT
  paper's prediction duration. Hold `kl_weight=10`, both learning rates at 1e-5,
  batch size 8, executed horizon 8 steps, and temporal ensembling off. Plot seed-0
  success counts by prediction horizon and checkpoint, with failure-mode counts for
  each setting's selected checkpoint. Label the sweep as selection evidence and report
  the chosen setting separately on seed 1. Defer KL and learning-rate sweeps.
  Run all three ACT settings concurrently on one RTX 4090 in a single RunPod session.
  Use the sequential smoke extrapolation below for budgeting until full-run throughput
  and checkpoint overhead are measured.
- **Training seeds and cost (item 6, agreed):** use training seed 0 for each of the
  three ACT settings and the LeRobot DP run. One training seed per setting leaves
  training-seed variability unmeasured. Estimated RTX 4090 training time and charges
  at the smoke rate of $0.89/h: ACT 6.42 GPU-h ($5.71), DP with EMA 5.83 GPU-h
  ($5.19), and the conditional DP extension another 5.83 GPU-h ($5.19). Total:
  12.25 GPU-h ($10.90), or 18.08 GPU-h ($16.10) with the extension, before pod startup
  and checkpoint overhead. CLAIX CPU evaluation is separate. Provisioning approval
  is pending.
- **ACT concurrency (short test, 2026-12-03):** On one RTX 4090, the 40-step control
  completed 500 updates in 85 s. Concurrent 8-, 20-, and 40-step runs completed 1,500
  updates total in 83 s (3.07× end-to-end throughput). Each wrote a 591 MiB checkpoint,
  and 37 GiB was available after all four local saves. The control ran first, so the
  concurrent group could reuse the dataset cache. The test excluded Hub uploads, and
  attributable CPU/RAM and GPU time-series data were not recovered. Full-run throughput
  and upload overhead remain pending. The pod self-deleted and account spend rate
  returned to zero.

- **ACT not extended (2026-12-04, recorded after seeing seed-0 results):** c08 still rises at
  100k (35, 39, 42, 45, 47), but no extension rule was pre-registered for ACT and the budget goes
  to the DP absolute arm (D15) and phase-3 VLA fine-tuning. Reports state that c08 may be
  under-trained. The chunk-size comparison is reported as an observation with cheap follow-up
  analyses (e.g. closed-loop drift from the demo state distribution), not a retraining sweep.

## D15 · DP follow-up interventions (2026-12-04, result 2026-12-05, #14)

Exploratory analysis of the seed-0 runs found DP (39/50) behind ACT c08 (47/50) mainly in grasp:
12 of 27 pooled DP grasp-stage failures close on the wrong side of the nut (as if it were rotated
90° or 180°), in specific scenes where ACT succeeds; DP's successful grasps are as precise as
ACT's. One single-variable DP arm is retrained, identical to the D14 DP run except for the
action representation; a second arm is deferred:
- **Absolute actions:** OSC `input_type="absolute"`, 10-D action (position, rot6d, gripper) as
  in the official recipe; axis-angle is not used because 179/200 demos have 2π flips. The
  upstream converter's `control_delta=False` has no effect in robosuite 1.5.1; the evaluator
  sets `input_type`. Gate: a full 200-demo absolute replay paired with delta (no evidence
  that absolute replays worse) before the dataset is built.
  The absolute dataset lives in its own private Hub dataset repo (`square-ph-image84-abs`),
  same images, train-only stats. No per-step clip at evaluation (official behaviour); the missing 5 cm / 0.5 rad delta clip is
  reported as a known difference.
- **Pretrained vision encoder: deferred.** LeRobot 0.7.0 refuses pretrained weights with
  GroupNorm (`modeling_diffusion.py:526-529`), so the only unpatched option also swaps GroupNorm
  for BatchNorm, whose running statistics LeRobot's EMA does not average. The DP paper's Table 5
  (Square ph) gives 0.94 from scratch vs 0.92 ImageNet-finetuned, so the scratch encoder is not
  expected to be the bottleneck. Revisit only if the absolute arm leaves the grasp failures.
- **Observation (not pursued):** episodes that hover over the nut and never close the gripper
  occur only with RGB policies (ACT 12/750, DP 3/250 on seed 0) and never with state-only
  BC-RNN (0/100); in the DP clips the arm occludes the nut handle in agentview while hovering.
  Not significant at this rate and no targeted fix exists; checked again after the absolute arm.
- **Comparison:** each arm selects its checkpoint on seed 0 by the D14 rule; the selected
  checkpoints are compared with DP 160k once on the seed-1 report resets (paired exact
  McNemar, Wilson intervals). Seed-0 curves and failure stages are exploratory.
- **Result (2026-12-05):** absolute actions selected at 160k (44/50 on seed 0). Seed 1: 47/50
  vs delta 40/50, 10 vs 3 discordant pairs, exact McNemar p = 0.092: same direction as seed 0,
  not confirmed at α = 0.05 (power ≈ 0.29 at n = 50). Grasp and place failures drop. Open: which
  action representation later DP work uses. Details:
  docs/BASELINE.md, notebooks/05, #14.


## D16 · Phase-3 scope follows job-relevant skills (tentative 2026-12-06, #22)

The portfolio targets robot-learning engineering roles (VLA post-training, deployment to
real-time control, evaluation rigor), not a research contribution, so phase 3 adds skills
rather than repeating published sweeps. Tentative scope, revises D8:
- **Pretrained VLA:** `pi0_base` + LoRA (LeRobot 0.7.0 built-in `--peft.*`) on the full
  180-demo Square split, evaluated by the frozen protocol (D14) next to ACT and DP. Replaces
  SmolVLA as the main arm; SmolVLA only as a cheap pipeline check if needed.
- **Deployment:** execution-horizon sweep on existing checkpoints (evaluation only), inference
  latency and, if feasible, quantization of the VLA, all judged by closed-loop success.
- **Demoted:** the multi-budget data-efficiency sweep (D8) becomes optional (at most one extra
  low budget); a harder task is not pursued.
- **OOD out of scope (user, 2026-12-09, #19):** the portfolio reports in-distribution success
  only. An OOD evaluation would call for the next step too (augmented or recovery training to
  raise OOD success), which is a separate project. #19 closes on the in-distribution analysis
  (notebooks 05–07 and the project page). OOD and recovery stay as candidates in ROADMAP.
- **Feasibility (measured 2026-12-06, job 6271866, `results/pi0_cpu_feasibility.json`):**
  `lerobot/pi0_base` and `pi05_base` load into the accepted container unchanged (all keys loaded)
  and run on CLAIX CPU. pi0 per 50-step chunk at batch 1: float32 4.23 s (8 threads) / 2.93 s
  (16); bfloat16 1.78 s / 1.35 s; pi05 is 5–20% slower. Job MaxRSS 37 GiB. Projected 100-episode
  evaluation (upper bound, full 400 steps): pi0 bfloat16 at 8 threads about 30 core-h, so
  evaluation stays on CLAIX. The PaliGemma tokenizer loads without `sentencepiece` (fast
  tokenizer; task prompt 15 of 48 tokens, exact round trip), so no image rebuild is needed.
  `google/paligemma-3b-pt-224` is gated: the Gemma license was accepted on the account
  (2026-12-06); the RunPod token must also be able to read it (unchecked).
- **pi0 LoRA design (revised and agreed 2026-12-06, card in #22):** absolute 10-D actions
  (`square-ph-image84-abs`, D15; compared with DP absolute in the same action space, ACT labelled
  as delta), 20 Hz (robomimic and D14; pi0's own Franka setup also runs at 20 Hz), two cameras and
  no empty slot, chunk 50 predicted / 8 executed (D14). LoRA r = alpha = 32 on attention and MLP of
  both Gemma stacks, vision tower and projections trained in full: pi0's VLM and action expert
  co-adapt in pretraining, and freezing the VLM costs pi0 23-56 points on LIBERO (arXiv
  2611.09964) and drops real-robot task progress 0.76 to 0.15, while LoRA r32 matches full
  fine-tuning (arXiv 2607.10172). Expert-only LoRA was measured (4.8 s per step) and rejected on
  this evidence. Schedule as in 2607.10172 and openpi: AdamW, cosine 1k warmup, 2.5e-5 to 2.5e-6;
  6k steps at batch 32 (about 7 epochs of the 180-demo split; 2611.09964: pi0 saturates in 6-8
  epochs), `scheduler_decay_steps=6000` so LeRobot does not rescale the warmup. bf16 parameters
  and autocast, gradient checkpointing, seed 0, one A40 (8.3 s per step, about $8.5).
  Checkpoints every 1k steps (adapter weights to the Hub, optimizer state for the last only);
  held-out loss on the 20 validation episodes every 500 steps; closed-loop selection on seed 0 for
  3k/4k/5k/6k (D14 rule), report seed 1 once. Failure handling: success near 0 is treated as a
  pipeline bug first (offline action error on validation demos, compared with ACT); held-out loss
  still falling at 6k counts as under-training and may justify a resume from the last training
  state (new spend approval). Arguments: `configs/square/pi0_lora.args`. User's prediction
  (recorded 2026-12-06, before training): seed-1 success >= 90 % (>= 45/50), by analogy with pi0's
  94.2 % on LIBERO in LIBERO-Plus (a full fine-tune, multi-task).
  Deviation (2026-12-06, after seeing held-out loss, so exploratory): checkpoint 2k joins the seed-0
  candidates (tentative), because held-out loss rose from 0.148 at 2k to 0.170 at 2.5k while train
  loss kept falling.
  User's selection prediction (recorded 2026-12-07, before seed-0 results): 2k is best and success
  falls at later checkpoints (held-out loss: minimum 0.148 at 2k, 0.331 at 6k).
  **Outcome (2026-12-07, #22):** seed-0 selection 2k/3k/4k/5k/6k = 22/36/41/44/47 of 50
  (Slurm 6303935): success rose while held-out loss doubled; 2k vs 6k 1 vs 26 discordant, exact
  McNemar p = 4e-7. Selected 6k. Seed-1 report (6310001, used once): **43/50, Wilson 74–93 %**.
  Both predictions not supported (2k was worst; 43 < 45). Exploratory, seed 1: vs ACT c08 and vs
  DP absolute 3 vs 7 each (p = 0.34), vs DP delta 8 vs 5 (p = 0.58). Cost 8.48 USD (pod
  i8o54a6vg6o437, 13.9 h).
- **Latency card (agreed 2026-12-07, #22):** on one CLAIX H100, where do the ~194 ms per
  chunk of pi0abs-006000 go, and which speed-ups keep closed-loop success? Part A (output-preserving,
  `jobs/pi0_latency.sh`): eager with LoRA unmerged (reference), LoRA merged, merged +
  `torch.compile`. A level is kept only if its actions match the reference within max |delta| < 0.05
  over the 8 executed steps on 20 observations. 10 warm-up and 200 synchronized calls, median /
  p95 / p99, prefix vs denoising split from a line through the 10/5/1-step medians. Part B (changes
  outputs): Euler steps 10 / 5 / 1 (2 only if 1 loses and 5 does not). Success on the CPU evaluator
  (`FLOW=N`), seed 0 paired with the existing 10-step 47/50. Rule: the fewest steps with seed-0
  success >= 44/50 (tolerance 3/50, agreed by the user), else 10. The chosen level runs once on
  seed 1, paired with 43/50 (exact McNemar, reported as "no evidence of difference" or a bound).
  Latency is also stated as the inference delay d = floor(latency / 50 ms) in 20 Hz control steps.
  Sources: pi0 paper Table I (73 ms on an RTX 4090, 3 cameras, 10 steps 27 ms of it), SnapFlow
  (arXiv 2604.05656, PyTorch pi0: 278 ms at 10 steps, 83 ms at 1), RTC (arXiv 2506.07339).
  User's prediction (2026-12-07, before measuring): prefix 40 ms and denoising 150 ms. Merge saves
  10 % and compile 30 %. 1 Euler step gives 40/50 on seed 0.
  Change (2026-12-09, before Part A ran, #22): CLAIX is unreachable, so Part A moves to one RunPod
  RTX 4090 (`cloud/entrypoint.sh` mode `pi0latency`, about 1 USD, watchdog 60 min). The levels,
  agreement rule and timing protocol are unchanged; all levels run on the same GPU, so the
  comparisons stay paired. Absolute times are for an RTX 4090, the GPU of the pi0 paper's Table I
  (JAX, 3 cameras; ours LeRobot PyTorch, 2 cameras), not for the CLAIX H100 that measured the
  ~194 ms during evaluation. The user's prediction is judged on the split and the relative savings.
  User's prediction for the RTX 4090 (2026-12-09, pod running, before any timing): the split
  stays about as predicted for the H100, prefix smaller than denoising at 10 steps (prefix about
  20 % of the chunk).
  **Part A outcome (2026-12-09, pod jftwh8v7gh1e1x, commit 96956a8, #22):** RTX 4090, torch
  2.11 + cu128, batch 1, medians of 200 calls (`results/pi0_latency_rtx4090.json`, sha256
  e3b67d79...f4be5d). Eager 10/5/1 steps: 180.8 / 113.1 / 58.7 ms. Line fit: prefix and overhead
  45.2 ms, 13.57 ms per Euler step (max residual 0.09 ms). Merged (252 LoRA layers): 104.9 / 68.0 /
  38.3 ms, kept (max |delta| 0.036 / 0.037 / 0.044 < 0.05). Merged + compile: not measured, the
  image has no C compiler for Triton (`compile_error` in the JSON). Pre- and postprocessing below
  0.2 ms. Peak memory 10.4 GiB. Cost about 0.08 USD (10 min). Prediction: prefix smaller than
  denoising supported (45 vs 136 ms, prefix 25 % of the 10-step chunk vs about 20 % predicted).
  Merge saves 42 % at 10 steps, not the predicted 10 %. Compile untested.
  **Compile rerun (2026-12-09, pod 72842js226gs1c, commit 00d8901, gcc installed at start, #22):**
  all levels on one RTX 4090. Eager 178.9 / 111.3 / 57.4 ms and merged 104.1 / 67.0 / 37.3 ms
  (10/5/1 steps) repeat the first pod within 2 %. Merged + compile (`max-autotune`, first call
  252 / 128 / 66 s): 41.1 / 33.5 / 27.3 ms. The agreement check then failed: compiled outputs live
  in CUDA-graph buffers that the next call overwrote, so the stored actions were invalid and no
  `latency.json` was written (log in the report repo, `runpod/pi0latency-72842js226gs1c/`).
  The timings stand. Whether compile keeps the actions within 0.05 is open. Fixed in
  `jobs/pi0_latency.py` (clone each output). Cost about 0.26 USD (16 min).
  **Agreement rerun (2026-12-09, pod 9uu8cdhkgjhgdx, commit 992a08b, #22):**
  `results/pi0_latency_rtx4090_agreement.json` (sha256 cfe8f71b...a17e33ee). Merged + compile is
  **dropped** under the agreed rule: max |delta| vs eager 0.065 / 0.074 / 0.057 at 10 / 5 / 1 steps
  (limit 0.05). Merged is kept again with the same deviations as the first pod (0.036 / 0.037 /
  0.044). For scale, 5 vs 10 Euler steps differ by 0.13. This host (AMD EPYC 75F3) ran eager and
  merged about 2x slower than the Ryzen 9 7950X hosts of the first two pods, with mean GPU use
  12 % vs 20-25 %, so those timings are host-bound and not used. Its compiled timings (44.2 /
  36.2 / 30.1 ms) are within 8 % of the second pod: CUDA graphs remove most per-kernel CPU work.
  Reported timings: eager and merged from the first two pods, compile from the second pod, marked
  as changing the actions beyond the tolerance. Cost about 0.41 USD (25 min). Part A spend in
  total about 0.75 USD.
- **Smoke result (2026-12-06, #22):** CPU training and evaluation-path smokes passed. A40:
  14.2 s per step at batch 32, compute-bound (GPU 100 %, 39 of 46 GB); the 30k-step plan would cost
  about $70 (118 A40-hours), above the cap, so the training budget or recipe must change before the
  full run (decision pending). Hub push and resume of a pi0 checkpoint are still unverified.
  Balance after the smoke: $10.26.
- **Step-time comparison (2026-12-06, pod `pi0timing`, commit a3f2ea7, #22):** one A40, batch 32,
  median of steps 6-20: pi0_lora.args 14.17 s; + `--accelerator.mixed_precision=bf16` 12.27 s
  (-13 %); + `--policy.empty_cameras=0` 8.27 s (-42 %), 30k steps then about $41 at $0.59/h.
  The masked camera is computation only: its tokens are excluded from attention in both
  directions and take no position ids (`make_att_2d_masks`, `cumsum(pad_masks)`), and losses
  match the baseline to the third decimal. In training the vision tower runs in fp32
  (`_vision_autocast` is off when `self.training`). Expert-only LoRA on top of AB (vision tower
  and PaliGemma frozen, 10.2M learnable, commit 3765175): 4.82 s per step (AB control 8.33 s),
  14.3 GB allocated; 10k steps about $8. Recipe and step-budget decision pending.
