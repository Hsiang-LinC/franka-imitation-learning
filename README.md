# Franka Imitation Learning

Hands-on imitation learning on simulated Franka Panda manipulation (robosuite + MuJoCo,
robomimic data: Lift → Can → Square). Reproduce a BC-RNN baseline, then ACT and Diffusion
Policy on the same evaluator, then demonstration budget, action execution horizon and a VLA.
Progress is measured by closed-loop task success, not training loss.

## Plan

1. **Baseline:** Lift warm-up, then BC-RNN on Square: replay, train, reload,
   evaluate with metrics and video.
2. **ACT and Diffusion Policy:** same data, observations, executed horizon and frozen
   evaluator; DP with its paper settings, ACT with a small hyperparameter sweep (D13).
3. **Controlled improvements:** one-factor sweeps, failure analysis, reproducible report.

Two tracks run side by side: upstream code (robomimic) produces reported
results; small from-scratch implementations explain how the methods work.

## Results so far

Square (robomimic proficient-human demos, 180 for training), 50 held-out report resets
(seed 1). Every policy runs in the same frozen evaluator: same initial states, 400-step horizon,
robosuite success check, 8 executed steps per prediction. Checkpoints were chosen on a separate
set of 50 selection resets (seed 0).

| Policy (inputs) | Successes | 95% Wilson |
|---|---|---|
| BC-RNN, robomimic, epoch 1100 (state only: object pose + proprioception) | 37/50 (74%) | 60–84% |
| ACT, LeRobot, chunk 8, 100k steps (RGB + proprioception) | 47/50 (94%) | 84–98% |
| Diffusion Policy, LeRobot, delta actions, 160k (RGB + proprioception) | 40/50 (80%) | 67–89% |
| Diffusion Policy, LeRobot, absolute actions, 160k (RGB + proprioception) | 47/50 (94%) | 84–98% |

![ACT, DP delta and DP absolute on the same report reset (seed 1, episode 8); all three succeed](docs/media/square_s1_ep08_act_dp_delta_abs.gif)

*Same report reset for all three RGB policies (seed 1, episode 8), chosen as the reset where all
three succeed with step counts closest to their medians. Label bar: step t and gripper command.*

![Square report resets: success with 95% Wilson intervals](docs/figures/square_phase2_report.png)

Findings, with how far each one holds:

1. **RGB policies match or beat the state-only baseline** (descriptive): ACT and DP with absolute
   actions reach 94% from camera images vs 74% for BC-RNN with the true object pose. Inputs, code and
   training budget differ, so this is not a controlled comparison.
2. **Absolute actions help Diffusion Policy** (consistent, not confirmed): +14 percentage points over
   delta actions, in the same direction on both reset sets and in line with the Diffusion Policy
   paper's position-control result. The pre-registered paired test gave p = 0.092 (power ≈ 0.29
   at n = 50), so it is not significant.
   With delta actions DP's most common failure is never getting hold of the nut; absolute actions
   halve these grasp failures (seeds 0 + 1: 8 of 9 rescued, 4 new elsewhere) and show no insertion
   failures at the selected checkpoint (seeds 0 + 1).

   ![Same reset: DP delta presses down on the nut with an open gripper and never lifts it; ACT and DP absolute succeed](docs/media/square_s1_ep34_act_dp_delta_abs.gif)

   *Seed 1, episode 34, one of the 4 report resets (8 over both seeds) where DP delta fails at the grasp and
   DP absolute succeeds.*
3. **DDIM with 10 steps runs about 4× faster than DDPM with 100 steps** (exploratory, selection resets):
   39 vs 40/50 successes, no visible change. Task time is the same for every policy (about 7.3 s simulated);
   only the compute per step differs.

   ![Task time vs compute cost per control step](docs/figures/square_phase2_compute.png)

Details: [phase-2 analysis notebook](notebooks/05_phase2_results.ipynb) (failure stages, paired
tests, power) and [baseline evidence](docs/BASELINE.md). Clips are re-rendered from the saved evaluation states (`jobs/render_compare_gif.py`); the
`docs/media/square_*.gif` clips without `s1` show the phase-1 BC-RNN policy. A project page (DECISIONS D12) follows after phase 3.

| Doc | Purpose |
|---|---|
| [Roadmap](docs/ROADMAP.md) | Phases, exit gates, issue mapping |
| [Baseline](docs/BASELINE.md) | Version pins, upstream entry points, handoffs |
| [Session context](docs/PROJECT_CONTEXT.md) | Current state and next step |
| [Decisions](docs/DECISIONS.md) | Current design decisions and open questions |
| [Research process](docs/RESEARCH_PROCESS.md) | How results are produced and checked, with example traces |
| [Compute](docs/COMPUTE.md) | CPU simulation, H100 training, storage |
| [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md) | Fair comparisons and run records |

## Layout

```text
notebooks/     Inspection, from-scratch learning implementations, result analysis
configs/       Experiment settings derived from pinned upstream configs
jobs/          Slurm scripts calling upstream entry points
requirements/  Tested dependency pins per environment
exercises/     Optional supporting exercises
docs/          Plan, decisions and evidence
```

Upstream checkouts, datasets, checkpoints and videos live outside this repository.

## Status

**Phase 2 (ACT and Diffusion Policy on Square) reported**; see Results so far. Phase 1
(Lift warm-up, Can and Square BC-RNN baselines) is complete. Next is phase 3: a VLA, demonstration
budgets and the action execution horizon. See the [roadmap](docs/ROADMAP.md) and the
[session context](docs/PROJECT_CONTEXT.md) for the current step.

Track work in [Issues](https://github.com/Hsiang-LinC/franka-imitation-learning/issues)
and the [Project](https://github.com/users/Hsiang-LinC/projects/3/views/1).
