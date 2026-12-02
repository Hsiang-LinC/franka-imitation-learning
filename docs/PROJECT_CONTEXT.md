# Session handoff

## Current state (2026-12-03)

- **Where we are:** phase 2, roadmap step 9, #14 (evaluation protocol + rollout adapter), on
  branch `phase2/act-dp-theory`. Step 8 (#29, GPU setup) is done except a small entrypoint
  fix (`cpu.csv` per process).
- **Framing (D13):** a portfolio showing BC-RNN → ACT → Diffusion Policy → VLA on one
  evaluator; light comparison, no method ranking. DP uses the official paper config; ACT gets
  a small sweep.
- **Compute (D1, D11):** RunPod RTX 4090 Secure Cloud for training only (smoke passed,
  `results/runpod_smoke.json`); all evaluation on CLAIX CPU in the accepted container
  (`results/inference_timing.json`: DP chunk 3.9 s, ACT 15 ms, rendered env step 110 ms).
  Hub private quota 100 GB (about 18 DP+EMA checkpoints).
- **#14 design card (D14, draft):** items 1–4 agreed (question; resets = phase-1 seed 0
  selection / seed 1 report, 50 each, no OOD; horizon 400 + automatic failure classes;
  DP official encoder settings and 200k-step budget with an extension rule, ACT 100k).
- **Next, in order:**
  1. Design card item 5: ACT sweep values (chunk length, `kl_weight`, lr; about 6 settings).
  2. Item 6: training seeds and final cost table; then paste the full card into #14 and
     update the #14 issue body (still says "matched comparison" and lists OOD).
  3. Implement the rollout adapter in `src/franka_il/` with tests: phase-1 initial-state
     hashes reproduced, one bounded rollout per policy, saved states re-render a clip, DDIM
     override accepted at load time.
- **Teaching mode:** the agent writes code; the user decides designs, may predict results
  before seeing them, and approves every spend and publication. Reply format:
  `.claude/skills/_shared/COMMUNICATION.md` ("Reply structure").
- Phase 1 results: docs/BASELINE.md (Square BC-RNN state-only report 37/50). Container
  accepted on CLAIX (#28). Track B (D5) paused until after phase 2.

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
