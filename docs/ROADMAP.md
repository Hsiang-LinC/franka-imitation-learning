# Learning roadmap

Baseline first, then method comparison, then controlled improvements
([decisions](DECISIONS.md)). Legacy M0–M9 numbers identify existing GitHub issues; the
phases below define the order. M10 is new and has no issues yet. Live status:
[Issues](https://github.com/Hsiang-LinC/franka-imitation-learning/issues) and
[Project](https://github.com/users/Hsiang-LinC/projects/3/views/1).

| Phase | Legacy issues | Exit gate |
|---|---|---|
| 1 · BC-RNN baseline | M0 compute #2; M3 env/replay #8–9; M4 data #10–11; M5 BC-RNN #12 (state), #13 (vision, optional); report #15 | Own checkpoint reloads into the matching simulator; closed-loop success counts and success/failure videos with recorded settings |
| 2 · ACT vs Diffusion Policy | M6 frozen benchmark #14; M7 data #16, ACT #17, Diffusion #21 | Both methods evaluated on Square with the same RGB + proprioception inputs (D7), data, executed horizon and held-out resets; DP checked against its paper's Square result; ACT sweep reported (D13) |
| 3 · Improvements + portfolio | M8 ablations #18, analysis #19; pretrained VLA PEFT #22 (D16); M9 portfolio #20 | pi0 + LoRA on the frozen evaluator next to ACT and DP, inference latency and flow steps judged by closed-loop success (D16); failure analysis, project page and clips. Ablations #18 not planned (D16) |
| Follow-up · Latency | M10 latency experiments (planned, issues not opened yet) | Success-versus-delay curves on paired initial states for each way of joining chunks; project page updated ([steps](#m10-latency-experiments)) |

Follow-up candidates (not in the portfolio; OOD left out by D16, #18 closed as not planned 2026-12-09): execution-horizon sweep on the existing ACT and DP checkpoints (evaluation only, CPU; pairs with the latency result of #22), one or more lower demonstration budgets with per-budget normalization statistics (needs new training), OOD evaluation (initial poses outside the demo range, visual perturbation, mid-episode pushes for recovery; no new demos needed), RL fine-tuning of Diffusion Policy with robosuite's shaped reward (DPPO-style), robomimic Square mh (300 demos from 6 operators of three quality tiers; quality vs quantity with the built-in filter keys; whether its demos contain recoveries is unverified). Absolute vs delta actions for DP was tested in phase 2 (D15).

Optional: M1 Gymnasium #3–4, M2 FK/IK #5–7. Stretch after the portfolio: LIBERO (D8).

## Phase 1 order

0. **Lift warm-up** (D4), done: replay, BC-RNN low-dim training on CPU, reload,
   rollout with video.
1. Can and Square (ph) datasets downloaded with source and checksum; per-dataset
   simulator pins chosen by replay (D6), done.
2. Can and Square: inspect observations/actions; freeze episode splits
   (`notebooks/01_can_square_data.ipynb`, `results/data_manifest.json`).
   Can BC-RNN (2000 epochs, job 5929929) and its failure analysis are in PR #26.
   Square BC-RNN followed the same jobs (steps 3–5 done; 37/50 at epoch 1100, evidence in
   [BASELINE](BASELINE.md) and PR #26). Phase 1 done: PR #26 merged (42714f7), #12 and #15
   closed with evidence.
   Optional check: do policy failures cluster where replay fails (peg jam)? If so, train
   on the 181 replay-consistent demos vs all 200 and compare on the same reset seeds.
3. Build the BC-RNN low-dim config from robomimic's templates; smoke run; reload check.
4. Full BC-RNN training on CLAIX CPU; evaluate saved checkpoints in `sim-square`.
5. Record successes/trials with Wilson intervals, failure examples, videos and
   settings (#15). Update the README.

## Phases 2–3 order

Rough schedule: steps 2–5 about one week; 6–8 about two; 9 about two; 10 two to three;
11 about one. Re-plan after the step-8 pilot.

6. Container image (D9), built by GitHub Actions; acceptance: Square replay in it statistically consistent with
   `sim-square` (D9). Done: 181/200 with the same failures on CLAIX (#28); rebuilt with egl_probe and
   matplotlib (`c15771e7…`) and re-accepted (job 6138711).
7. Render 84×84 images from Square states (the Hub has no Square image file), convert to
   LeRobotDataset (images, lossless) and push to the Hub (D10). Tests: alignment,
   round-trip and pairing per the protocol (#16). Rendering on CLAIX CPU (`sim-square`),
   with a pixel check against the container's renderer. Normalization: LeRobot 0.7.0 uses the
   dataset-wide `meta/stats.json` even when training on an episode subset (source read, not
   run), so each budget gets a Hub branch whose stats are aggregated from its training
   episodes. The robosuite evaluation adapter for LeRobot policies belongs to #14.
8. GPU setup (D11, #29): Colab pilot and RunPod Secure Cloud RTX 4090 smoke (step time,
   peak memory, checkpoint resume); use CLAIX CPU for evaluation.
9. Train ACT and DP on Square RGB + proprioception on RunPod, one training seed per setting
   (D14). Prepare the CLAIX evaluator (#14) while training. Freeze the evaluation protocol
   and failure labels before scoring trained checkpoints.
   Done: seed-1 report ACT c08 47/50, DP delta 40/50, DP absolute 47/50 (D15)
   (docs/BASELINE.md, `notebooks/05_phase2_results.ipynb`); DP paper check passed (DP absolute 84–98% contains the
   paper's 0.92). Issues #14, #16, #17, #21, #29 closed 2026-12-05; checkpoints on the Hub with
   model cards.
10. pi0 + LoRA on the full 180-demo split (D16). Done: checkpoint selected by rollouts
    (pi0abs-006000, seed-1 report 43/50, `notebooks/06_pi0_results.ipynb`); 1 vs 10 Euler steps
    43 vs 43; latency on an RTX 4090, 181 → 38 ms with merged LoRA and one step
    (`notebooks/07_pi0_latency.ipynb`). Evidence in #22. Open: Part B per-episode rows and the
    pi0 headline clip (CLAIX), adapter model card.
11. Project page (`index.qmd`, Quarto, D12): text agreed and source-checked; GitHub Pages
    publication and public Hub repos need the user's approval (#20).
    Optional: execution-horizon sweep, one extra low demonstration budget (#18).

## M10 latency experiments

Planned, nothing run yet. Question: how does closed-loop success change with inference delay,
and how much of any loss does the way of joining action chunks recover? So far the simulator
waits for the policy, so delay never affects success. This carries out the future work in
`index.qmd`, "Timing". Evaluation only, on existing checkpoints. Agree a design card (policies,
initial states, decision rule, cost) before any run.

1. **Simulate the delay.** While the policy computes, the simulation keeps stepping and the arm
   keeps moving: it follows the rest of the current chunk, or holds its last target if none is
   left. Delays of 0, 100 and 200 ms are d = 0, 2 and 4 control steps at 20 Hz; 200 ms is just
   above pi0's measured 181 ms. Check: d = 0 reproduces the existing evaluator's results.
2. **Compare ways of joining chunks** on the same paired initial states at each delay:
   - Synchronous: execute the whole executed chunk (8 actions), then hold for d steps until the
     next one arrives.
   - Asynchronous: compute the next chunk while the current one executes, and skip its first
     d actions.
   - Asynchronous with real-time chunking, for flow or diffusion policies.
   - Optional, ACT only: temporal ensembling, which averages overlapping chunks. It was off in
     all runs so far and needs a prediction at every control step.

   Asynchronous execution needs at least 8 + d predicted actions. pi0 (50) has them; the
   selected ACT checkpoint (chunk of 8) does not once d > 0.
3. **Plot success rate against delay**, one curve per strategy with Wilson intervals, then update
   the project page (F4 and "Timing").

The execution-horizon sweep stays a separate follow-up candidate.

Track B (D5) is paused until after phase 2. Layout added only as steps need it:
`containers/`, `pyproject.toml` + `src/franka_il/` (conversion, rollout adapter),
`tests/`, `cloud/` (RunPod pod config and container entrypoint).

A short training run proves integration, not task competence. The Lift warm-up has no
dedicated legacy issue yet.
