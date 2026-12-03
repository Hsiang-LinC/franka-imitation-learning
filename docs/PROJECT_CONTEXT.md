# Session handoff

## Current state (2026-12-03)

- **Where we are:** phase 2, roadmap step 9, #14 (evaluation protocol + rollout adapter), on
  branch `phase2/act-dp-theory` at base commit `69c2da9`. Continue in this checkout.
  The handoff edits and new adapter files are local working-tree changes. Step 8 (#29, GPU
  setup) is done except a small entrypoint fix (`cpu.csv` per process).
- **Framing (D13):** a portfolio showing BC-RNN → ACT → Diffusion Policy → VLA on one
  evaluator; light comparison, no method ranking. DP uses the official paper config; ACT gets
  a small sweep.
- **Compute (D1, D11):** RunPod RTX 4090 Secure Cloud for training only (smoke passed,
  `results/runpod_smoke.json`); all evaluation on CLAIX CPU in the accepted container
  (`results/inference_timing.json`: DP chunk 3.9 s, ACT 15 ms, rendered env step 110 ms).
  Hub private quota 100 GB (about 18 DP+EMA checkpoints).
- **#14 design card (D14):** all six items agreed and recorded in the issue. ACT sweeps
  `chunk_size=8/20/40` concurrently on one RTX 4090, with 8 executed steps, 100k updates
  per run and checkpoints every 20k. The 500-update concurrency test passed. Full-run
  throughput and Hub checkpoint overhead are pending. Formal training has not started.
- **#14 adapter checks:** `tests/test_square_reset.py` reproduced all 100 phase-1
  initial-state hashes in both low-dim and RGB modes on CLAIX `sim-square` (robosuite
  1.5.1, MuJoCo 3.2.7). At three sampled states in one rendered demo, the adapter's RGB
  inputs matched both stored cameras exactly and its proprioception passed the
  `assert_allclose` check (`atol=1e-5`). These checks ran without policy inference.
- **#14 rollout smoke:** CLAIX CPU job 6178867 passed in 65 s with LeRobot 0.7.0. ACT, DP
  DDPM, and DP DDIM loaded local checkpoints initialized with random weights, predicted
  before steps 1 and 9, and executed step 9. DDIM used 10 scheduler steps on the same DP
  weights. The replay MP4 decoded to all 10 frames from the saved ACT simulator states.
  The run used development seed 0. The `rollout_check.json` SHA-256 is
  `830968afb4f4e1e3aa4366548b99bc0c8250457c4e228432391222836fafa2ea`.
  The new local files are `src/franka_il/rollout.py`, `tests/test_square_reset.py`, and
  `jobs/check_square_rollout.{py,sh}`. The JSON report,
  saved ACT states and MP4 are under `$HPCWORK/franka-il/runs/square_rollout_check/6178867/`.
  The resume check confirmed `COMPLETED`, exit `0:0`, the report checksum, and an empty
  CLAIX queue for the project user. Evidence is posted in
  [#14](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/14#issuecomment-7375788466).
- **#17 production launch:** `cloud/entrypoint.sh` and `cloud/act.env.json` prepare the three
  concurrent ACT jobs, with one full private Hub checkpoint every 20k updates. The accepted
  SIF parsed all three configurations with LeRobot 0.7.0. Local launcher checks used mocked
  trainers and Hub operations. Real training, Hub writes,
  bucket writes and full-run throughput are pending. Review the private Hub and Trackio
  bucket destinations, live price and runtime limit before an approved RunPod launch.
  The bootstrap was pushed at `843ddacb2fb3fc828edd7b6b31dbe6302712fdb8` and the raw GitHub
  launcher matched the local file; the Trackio sync changed the launcher since, so push
  and re-check it before launch. See [the launch and resume instructions](../cloud/README.md).
  The launch preflight verified read access to the pinned private dataset and a RunPod
  Secure Cloud RTX 4090 quote of $0.89/h with low stock (2026-12-03). The three checkpoint
  model repos and report model repo were created and verified private. The ACT config
  reuses `HF_hub`, whose name was verified through RunPod's account API. Production
  token permissions are pending. See [the cloud setup](../cloud/README.md#cloud-setup).
  Live Trackio has no hosted Space (CPU Basic needs PRO, ZeroGPU rejects the app). The
  three runs share one pod-local Trackio database; a sidecar syncs SQLite-backup snapshots
  every 60 s to the private bucket `Hsiang-Lin/fil-square-act-trackio-bucket`, and the
  normal exit and the watchdog both do a final sync plus report upload. On CLAIX,
  `jobs/pull_trackio.sh <pod-id> [--check]` pulls a snapshot for local `trackio show`.
  Mocked tests pass (`tests/test_trackio_sync.py`, 6 passed in the SIF, 2026-12-03). The
  real bucket write and the user's alert rules in `jobs/check_trackio.py` (`rules`) are
  pending. The token needs bucket write; the entrypoint's preflight checks it.
- **DP launch prepared (D14):** `cloud/entrypoint.sh` mode `dp` with `cloud/dp.env.json` trains
  one LeRobot Diffusion Policy run (official Square image settings, EMA, seed 0, 200k updates,
  Hub checkpoint every 40k) with the ACT launcher's manifest, Trackio and watchdog handling. The
  official-to-LeRobot mapping and its differences are in [the DP section](../cloud/README.md#production-diffusion-policy-run-14-d14);
  the LR schedule (constant after warmup instead of an unreachable 3.6M-step cosine) awaits the
  user's confirmation. The accepted SIF parses and validates the exact arguments, and mocked tests
  pass (`tests/test_dp_mode.py` plus `tests/test_trackio_sync.py`, 8 passed, 2026-12-03). Pending:
  create the private repo `Hsiang-Lin/fil-square-dp-v1` and its token write access, push, approval,
  real run, full-run throughput, upload time and disk use.
- **#14 in parallel with training:** calibrate failure thresholds on training demos and check
  sampled labels against development clips. Freeze the evaluator before scoring trained
  checkpoints. It must log per-episode success, failure mode, steps and inference latency.
  Seed 0 selects checkpoints. Seed 1 is reserved for final settings.
- **Teaching mode:** the agent writes code; the user decides designs, may predict results
  before seeing them, and approves every spend and publication. Reply format:
  `.claude/skills/_shared/COMMUNICATION.md` ("Reply structure"). The user waived predictions
  for the adapter engineering acceptance checks.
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

- The live native blockers of #17 and #21 are #14, #16 and #29. #14's own blockers
  (#15 and #28) are closed. GitHub Project layout and ordering remain unverified
  because the CLI token lacks `read:project`.
- #16 is open. Its acceptance comment records the revised converted-action replay
  criterion and names PR #31 as the last prerequisite. PR #31 has merged. The issue
  checklist still shows the original criterion.
- #29 is open. Its latest comment leaves only process-level `cpu.csv` measurement.
  The issue body still describes GPU-host evaluation and replay. D11 puts evaluation
  on CLAIX and the latest timing comment removes GPU-host replay from acceptance.
- #17 and #21 still describe Vertex Spot and three training seeds. #21 also lists a full
  robomimic DP run, while D13 records a check against the published Square result.
  Reconcile the tracking text with D11, D13 and D14 before launch.
- The roadmap's Lift note predates closed issue #23. #10 and #11 remain open although
  phase-1 step 2 is done, and the closed #8 still lists open #2 as a native blocker.
