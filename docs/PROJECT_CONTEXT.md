# Session handoff

## Current state (2026-12-05)

- **Where we are:** phase 2 is reported and its issues are closed (#14, #16, #17, #21). Branch
  `phase2/act-dp-theory` is to be merged into `main` by PR. Phase 3 has not started.
- **Phase-2 results:** seed-1 report ACT c08 47/50, DP delta 40/50, DP absolute 47/50, BC-RNN
  (state-only) 37/50; D15 absolute vs delta p = 0.092 (docs/BASELINE.md,
  `notebooks/05_phase2_results.ipynb`, summary skeleton `notebooks/99_summary.ipynb`). The
  selected checkpoints are on the Hub with model cards (private, license MIT):
  `fil-square-act-v1-c08`, `fil-square-dp-v1`, `fil-square-dp-abs-v1`.
- **Open decisions:** which action representation later DP work uses (D15); which phase-3
  candidates to run (docs/ROADMAP.md), including robomimic Square mh.
- **Framing (D13):** a portfolio showing BC-RNN → ACT → Diffusion Policy → VLA on one
  evaluator; light comparison, no method ranking.
- **Compute (D1, D11):** RunPod RTX 4090 Secure Cloud for training only; all evaluation on
  CLAIX CPU in the accepted container. Hub private quota 100 GB. Launch and monitoring:
  [cloud/README.md](../cloud/README.md).
- **Teaching mode:** the agent writes code; the user decides designs, may predict results
  before seeing them, and approves every spend and publication. Reply format:
  `.claude/skills/_shared/COMMUNICATION.md` ("Reply structure").
- Track B (D5) is paused; resume it with phase 3 if wanted.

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

- Phase 2: #14, #16, #17, #21 and #29 are closed with close-out comments (2026-12-05) that
  record where D11, D13 and D14 replaced the original criteria. Per-budget normalization stats
  (from #16) are now items of #18 and #22; #22 trains on RunPod, not Vertex.
- GitHub Project layout and ordering remain unverified because the CLI token lacks
  `read:project`.
- The roadmap's Lift note predates closed issue #23. #10 and #11 remain open although
  phase-1 step 2 is done, and the closed #8 still lists open #2 as a native blocker.
