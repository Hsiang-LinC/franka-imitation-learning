# Notebooks

Jobs do the work, notebooks show and explain it. Training, rollouts, replay and data
validation run as scripts (`jobs/`, via Slurm on CLAIX or `!python jobs/...` on a GPU host);
they write small persisted artifacts (`results/*.csv`, `results/*.json`, run IDs, checkpoint
paths). Notebooks only read those artifacts, so Run All never launches a job and each
notebook reopens without running earlier ones. Each notebook opens with purpose, kernel/venv,
inputs, outputs, runtime and success check.

**Committed outputs.** Result-analysis notebooks (00b, 01, 02, 05, 06, 99) are committed executed, so
figures and tables render on GitHub. Their outputs must contain no private paths, node names,
tokens or long logs, and the notebook stays under about 1 MB; save each figure also to
`docs/figures/`. Lesson and working notebooks (00, 03, 04, exercises) are committed without
outputs.

## Chapters

Numbered in reading order; one purpose per notebook.

| Notebook | Track | Inputs → outputs |
|---|---|---|
| 00_lift_warmup | A | Lift dataset, replay MP4 → inspection notes |
| 00b_lift_eval_analysis | A | `results/lift_eval_episodes.csv` → success and paired-outcome figures |
| 01_can_square_data | A | Can and Square ph datasets → object/action/length inspection, `results/data_manifest.json` |
| 02_bc_rnn_baseline | A | Can and Square paired eval results → checkpoint selection, report-seed success, failure clips |
| 03_square_image_data | A | Square ph `demo_v15`/`low_dim_v15`, one demo rendered live (kernel `franka sim-square (OSMesa)`) → orientation, low-dim agreement, render time, 84×84 insertion visibility |
| 04_policy_architectures | A | LeRobot 0.7.0 ACT/DP config defaults + #14 settings (no data) → vector diagrams of data flow, tensor shapes and execution windows |
| 05_phase2_results | A | `results/square_phase2_episodes.csv` (`jobs/collect_phase2.py`) → ACT/DP seed-0 selection, seed-1 report, D15 paired test and power, failure stages and delta→abs failure moves, DDIM, pairing with BC-RNN |
| 06_pi0_results | A | `results/square_phase3_episodes.csv`, `results/pi0_lora_losses.csv` (`jobs/collect_phase3.py`), `results/square_grasp_anatomy.csv` (`jobs/grasp_anatomy.py`) → pi0 LoRA selection vs held-out loss, seed-1 report next to phase 2, failure stages, 2k→6k transitions, grasp-failure anatomy |
| 07_pi0_latency | A | `results/pi0_latency_rtx4090{,_compile_run,_agreement}.json` (`jobs/pi0_latency.py`, RunPod mode `pi0latency`), Euler-step rows of `results/square_phase3_episodes.csv` (`jobs/collect_phase3.py`) → Table 1, latency vs Euler steps, prefix/step split, agreement rule, host effect, Figure 3 chunk timeline |
| 08_inference_delay | A | `results/square_latency_episodes.csv`, `results/square_chunk_noise.npz` (`jobs/collect_latency.py`, `jobs/chunk_noise.py`), `results/square_latency_steps.csv.gz`, `results/square_latency_example.csv` (`jobs/target_steps.py`) → success and duration vs delay for synchronous, asynchronous and RTC execution, target–arm gap, jump between chunks and its causes |
| 09_controller_limits | A | `results/square_torque_example.csv` (`jobs/torque_example.py`), `results/square_torque_rates.csv.gz` (`jobs/torque_rates.py`), `results/square_limits_episodes.csv` (`jobs/collect_limits.py`), `results/square_latency_episodes.csv` → how target jumps become torque changes, violations of the Franka torque-rate limit with and without interpolation, pi0 success with limited commands |
| Minimal diffusion policy (paused, D9) | B | Low-dim Lift data → own DP, compared with upstream |
| Minimal action chunking (ACT-style, paused) | B | Same data → own chunking policy, compared with upstream |
| Later: method comparison, sweeps | A | Frozen evaluator results → figures |
| 99_summary | – | `results/square_phase2_episodes.csv`, `results/square_eval_episodes.csv` → question, setup, seed-1 headline table, findings with confidence labels, links to chapter analyses; phase-3 sections pending (project-page source, D12) |

## Videos

Full rollout and replay MP4s stay in run storage (`$HPCWORK/franka-il/runs/...`).
`jobs/make_clips.py` cuts representative episodes (a typical success, one per failure mode)
into small GIFs (200 px, 48 colours, 2× speed, about 100–300 KB) in `docs/media/`.
GIF, not WebP: the VS Code notebook renderer on the remote host shows WebP only as a broken
icon. Notebooks embed clips in **markdown** cells
(`![square: jams on peg](../docs/media/square_jam.gif)`), which
GitHub, VS Code and Colab all render without growing the notebook. `IPython.display.Video`
on a run-storage path is for local review only; clear such outputs before committing.

## GPU hosts

GPU training runs as containerised RunPod jobs (DECISIONS D9, D11), never from a
notebook. Colab (free T4) is used only for the GPU pilot, not for reported runs. Jobs read the dataset from the Hub by
revision, and selected checkpoints go to the Hub (D10). Small result files are copied
into `results/`. Analysis chapters stay unchanged whatever host produced the results.

## Shared code

Track B code and helpers used by a second notebook (e.g. Wilson intervals and paired
comparisons from 00b, needed again in 02) move into `src/`. Use the kernel matching the
work: sim env for replay/rollout inspection, trainer env for model code. Never install a
second stack into a running kernel.
