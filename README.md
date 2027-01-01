# Franka Imitation Learning

Four robot policies learn a simulated Franka nut-insertion task (robomimic Square) from 180
demonstrations: BC-RNN, ACT, Diffusion Policy and a LoRA-fine-tuned pi0 vision-language-action
model. All of them run through one frozen evaluator, and every comparison is paired on the same
initial states. Progress is measured by closed-loop task success, not training loss.

**[Project page](https://hsiang-linc.github.io/franka-imitation-learning/)** ·
[Models on the Hub](https://huggingface.co/Hsiang-Lin) ·
[Analysis notebooks](notebooks/README.md) ·
[Issues](https://github.com/Hsiang-LinC/franka-imitation-learning/issues)

![pi0 + LoRA, ACT and Diffusion Policy (absolute actions) on the same report initial state. All three succeed. pi0 grasps later and takes 235 steps, ACT 138 and Diffusion Policy 150.](docs/media/square_s1_ep08_pi0_act_dpabs.gif)

*Same initial state, three policies (report set, episode 8). All three succeed. pi0 + LoRA
grasps later and takes 235 steps, ACT 138 and Diffusion Policy 150.*

## Results

Square, 50 held-out report initial states (seed 1), used once. Checkpoints were chosen on a
separate set of 50 selection initial states (seed 0). Same evaluator for every policy:
400-step horizon at 20 Hz, robosuite's success check, 8 executed actions per prediction.

| Policy (inputs) | Report successes | Wilson 95% |
|---|---|---|
| BC-RNN, robomimic, epoch 1100 (state only) | 37/50 | 60–84% |
| ACT, LeRobot, chunk 8, 100k steps (RGB + proprioception) | 47/50 | 84–98% |
| Diffusion Policy, LeRobot, delta actions, 160k | 40/50 | 67–89% |
| Diffusion Policy, LeRobot, absolute actions, 160k | 47/50 | 84–98% |
| pi0 + LoRA (r = 32), absolute actions, 6k steps | 43/50 | 74–93% |

Main findings. The evidence label says how far each one holds:

- **Validation loss picked the worst checkpoint** (confirmed). pi0's held-out loss doubled from
  2k to 6k steps while success rose from 22 to 47 of 50 (paired, p = 4e-7).
- **No evidence of a difference between the three action-chunking policies** (exploratory).
  pi0 + LoRA 43/50, ACT and Diffusion Policy (absolute) 47/50 each, paired tests p ≥ 0.34.
- **One flow step and merged LoRA cut pi0's latency per chunk from 181 to 38 ms** on an RTX 4090,
  with no evidence of lower success (43 vs 43 on the report set, p = 1).
- **Waiting for inference costs time, not detectable success** (exploratory). With a simulated 400 ms
  delay, synchronous execution took 1.85 times as long. Asynchronous execution and real-time
  chunking kept the original duration (45, 44 and 42 of 50 successes).
- **Absolute actions help Diffusion Policy** (consistent, not significant): +14 points over delta
  actions, p = 0.092 at n = 50.

The [project page](https://hsiang-linc.github.io/franka-imitation-learning/) has the figures,
failure analysis, latency breakdown and limitations. One training seed per policy, simulation
only, intervals about ±10 points wide.

## Reproduce

Everything runs from the public container image
`ghcr.io/hsiang-linc/franka-il-lerobot-square@sha256:c15771e77b6332985f20a2f1f421cfa6700fce29d37ea739a8d6d7975316aa81`
(LeRobot 0.7.0, robosuite 1.5.1, MuJoCo 3.2.7). The `jobs/` scripts are Slurm jobs for the
RWTH CLAIX cluster (Apptainer, CPU). The paths in them assume `$HPCWORK/franka-il`.

### Reproduce the datasets

The LeRobot datasets used for training are not published. They are derived from the robomimic
Square ph data, which states no redistribution license (its MIT license covers the code).
Rebuild them from the public robomimic files:

1. Download `v1.5/square/ph/low_dim_v15.hdf5` from the Hugging Face dataset
   `robomimic/robomimic_datasets` at revision `74fa018461f479cd9fd15b924a16103012096203`.
   Check its sha256 against `results/data_manifest.json`.
2. Render the 84 × 84 camera images from the recorded states: `jobs/render_images.sh`
   (upstream `dataset_states_to_obs.py`, about 1 h on one CPU).
3. For absolute actions, convert the delta actions:
   `PYTHONPATH=src python -m franka_il.abs_actions --dataset low_dim_v15.hdf5 --out abs_actions_10d.hdf5`.
4. Convert to a LeRobotDataset and run the acceptance tests: `jobs/convert_lerobot.sh`
   (add `ACTIONS=abs` for the absolute-action version). Normalization statistics come from the
   180 training episodes only.

`results/lerobot_dataset_manifest.json` and `results/lerobot_dataset_abs_manifest.json` list
the episode split, features and checksums to compare against.

### Train and evaluate

- **Train:** ACT, Diffusion Policy and pi0 + LoRA were trained on rented GPUs with the launcher
  in [cloud/](cloud/README.md) (modes `act`, `dp`, `pi0train`). BC-RNN trains on CPU with upstream
  robomimic ([docs/BASELINE.md](docs/BASELINE.md)).
- **Evaluate:** `bash jobs/fetch_checkpoints.sh <manifest>` downloads the pinned checkpoints
  listed in `configs/square/`. Then `jobs/eval_square_policy.sh <group> <seed>` runs the frozen
  evaluator as a job array. Each model card on the Hub gives the exact checkpoint and settings.
- **Analyse:** the collectors in `jobs/collect_*.py` write per-episode CSVs to `results/`, and
  notebooks 02 and 05–07 read them.

## Documentation

| Doc | Purpose |
|---|---|
| [Roadmap](docs/ROADMAP.md) | Phases, exit gates, follow-up candidates |
| [Decisions](docs/DECISIONS.md) | Design decisions with dates and reasons |
| [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md) | Selection and report sets, paired tests, run records |
| [Baseline](docs/BASELINE.md) | Version pins, upstream entry points, evidence |
| [Research process](docs/RESEARCH_PROCESS.md) | How results are produced and checked |
| [Compute](docs/COMPUTE.md) | CLAIX CPU jobs, rented GPUs, storage |

## Layout

```text
index.qmd      Project page (Quarto), with site/ for its styles and figures
notebooks/     Data inspection and result analysis
configs/       Experiment settings and pinned checkpoint manifests
jobs/          Slurm jobs and analysis scripts
cloud/         RunPod launcher for GPU training and latency runs
src/franka_il/ Rollout, data conversion and statistics helpers
results/       Small per-episode result files
docs/          Plan, decisions, evidence, figures and clips
```

Upstream checkouts, datasets, checkpoints and full run artifacts live outside this repository.

## Status

Complete. Phases 1–3 are reported: the BC-RNN baseline, ACT and Diffusion Policy, then pi0 +
LoRA with deployment latency. Out-of-distribution evaluation, the execution-horizon sweep and
demonstration-budget sweeps are follow-up candidates in the [roadmap](docs/ROADMAP.md).

## Acknowledgements

Built on [robomimic](https://robomimic.github.io/) (Mandlekar et al., CoRL 2021),
[robosuite](https://robosuite.ai/), [LeRobot](https://github.com/huggingface/lerobot) and
[pi0](https://arxiv.org/abs/2410.24164) (Black et al., 2024, weights `lerobot/pi0_base`, Gemma
license). The experiment design, decisions and analysis are mine. Claude Code assisted with the
code, figures and writing.
