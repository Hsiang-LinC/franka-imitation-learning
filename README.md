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

![Square report resets: success with 95% Wilson intervals](docs/figures/square_phase2_report.png)

Findings, with how far each one holds:

1. **RGB policies match or beat the state-only baseline** (descriptive): ACT and DP with absolute
   actions reach 94% from camera images vs 74% for BC-RNN with the true object pose. Inputs, code and
   training budget differ, so this is not a controlled comparison.
2. **Absolute actions help Diffusion Policy** (consistent, not confirmed): +14 percentage points over
   delta actions, in the same direction on both reset sets and in line with the Diffusion Policy
   paper's position-control result. The pre-registered paired test gave p = 0.092 (power ≈ 0.29
   at n = 50), so it is not significant.
3. **DDIM with 10 steps runs about 4× faster than DDPM with 100 steps** (exploratory, selection resets):
   39 vs 40/50 successes, no visible change.

Details: [phase-2 analysis notebook](notebooks/05_phase2_results.ipynb) (failure stages, paired
tests, power) and [baseline evidence](docs/BASELINE.md). The rollout clips in `docs/media/` show the
phase-1 BC-RNN policy; ACT and DP clips are pending. A project page (DECISIONS D12) follows after phase 3.

| Doc | Purpose |
|---|---|
| [Roadmap](docs/ROADMAP.md) | Phases, exit gates, issue mapping |
| [Baseline](docs/BASELINE.md) | Version pins, upstream entry points, handoffs |
| [Session context](docs/PROJECT_CONTEXT.md) | Current state and next step |
| [Decisions](docs/DECISIONS.md) | Current design decisions and open questions |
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
