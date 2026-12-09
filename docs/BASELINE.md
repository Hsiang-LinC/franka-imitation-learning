# Baseline: pins, entry points and handoffs

## Stack (route B, D1)

Simulator pins are chosen per dataset by action replay (D6, evidence below). Two sim envs:
`sim` (`requirements/sim.txt`) for Lift and Can, `sim-square` (`requirements/sim-square.txt`)
for Square. They differ only in robosuite and MuJoCo.

| Component | Pin | Why |
|---|---|---|
| Python | CLAIX `Python/3.11.5` (with `GCCcore/13.3.0`) | Wheels exist for all packages below |
| robosuite | `sim`: v1.5.2 tag, `824ac14cefcfb7ec125fe5eb2e0bad7364466154`; `sim-square`: v1.5.1 tag, `51cc01785bab80ffeed20da15e67d7dd4140e76a` | The datasets record v1.5.1; 1.5.1 vs 1.5.2 gave identical replay outcomes. v1.5.2 requires `mujoco>=3.3.0`, so Square needs v1.5.1 |
| MuJoCo | `sim`: `mujoco==3.9.0`; `sim-square`: `mujoco==3.2.7` | Highest replay success per dataset (table below). robosuite master caps `<3.10`: 3.10 changed `mj_fullM` and breaks its controllers; the v1.5.x releases lack the cap |
| robomimic | master `d309eaecc18acf4152a830a895a6984b8ac71b05` (2026-08-09) | v0.5.0 + 15 fixes, incl. the current dataset HF repo; has `DiffusionPolicyUNet` |
| PyTorch | sim env `torch==2.15.0+cpu`; trainer env `torch==2.15.0` (PyPI CUDA 13.2 build, H100 driver unverified) | Checkpoints must load across envs |
| Data | HF `robomimic/robomimic_datasets` `v1.5/{task}/ph/`, revision `74fa018461f479cd9fd15b924a16103012096203`. sha256 `demo_v15.hdf5` / `low_dim_v15.hdf5`: Lift `68f2a8cf…f37` / `2067777c…aeb540`; Can `86961df8…6d73d` / `3f2eb92e…282962`; Square `3d9d6cad…e61e596` / `45d8cabb…14951` | Local files match the Hugging Face LFS hashes (verified 2026-11-21) |
| Rendering | `Mesa/24.1.3` module, `MUJOCO_GL=osmesa` (verified in a CPU job) | No system libOSMesa on CLAIX |

### Replay success per MuJoCo version (ph `low_dim_v15.hdf5`, 200 demos each)

`jobs/replay_check.py` replays each demo's recorded actions open-loop from its recorded
initial state and checks task success. Every demo is recorded as successful.
`jobs/pin_sweep.sh` layers other robosuite/MuJoCo versions over the `sim` venv.

| Task | 3.2.3–3.2.6 | 3.2.7 | 3.3.0 | 3.9.0 | Pin |
|---|---|---|---|---|---|
| Lift | – | 199 | 200 | **200** | 3.9.0 |
| Can | – | 189 | 191 | **194** | 3.9.0 |
| Square | 181 each | **181** | 176 | 162 | 3.2.7 |

- Jobs (robosuite 1.5.1 unless noted). Lift: 5928735, 5928932, 5813465 (1.5.2). Can:
  5928736, 5928933, 5896700 (1.5.2). Square: 5927735, 5927736, 5928123, 5928124, 5920277,
  5920278, 5920414; robosuite 1.5.2 on 3.3.0 and 3.9.0: 5920415, 5897045.
- robosuite 1.5.1 and 1.5.2 give the same outcome on every Square demo. The dataset stores
  the scene MJCF, so robosuite contributes only the controller and the success check.
- Square on MuJoCo 3.2.3–3.2.7 is bit-identical (same failures, same max state error per
  demo). The first change is at 3.3.0.
- Lift and Can improve with newer MuJoCo while Square degrades. The `low_dim_v15.hdf5` files
  record only robosuite `env_version` 1.5.1 (Square `demo_v15.hdf5`, the raw states without
  observations, records 1.5.0; observations regenerated from it on 1.5.1 match `low_dim_v15.hdf5`
  within 4e-7, notebook 03), and robosuite 1.5.1 accepts any `mujoco>=3.2.3`, so the
  datasets were probably converted from the 2021 recordings with different MuJoCo versions.
  This is an inference; the MuJoCo version is not stored.
- Square failures are post-contact. On 3.9.0: 20 jam on the peg, 10 succeed only after
  extra hold steps, 8 slip in transport. On 3.2.7: 7, 8 and 4. Twelve demos fail on every
  version (7, 12, 60, 66, 77, 106, 139, 153, 158, 164, 196, 199). Can failures diverge
  only after release (error < 2 mm at release).
- The version effect on Square is not noise: 3.2.7 vs 3.9.0, 25 vs 6 discordant demos
  (exact McNemar p = 0.0009).
- Observation: environment consistency with the data matters more for contact-rich tasks.
  Replay success measures that consistency, not the ceiling of a learned policy.
- Lesson: the pins were first validated on Lift, the least sensitive task. Validate on the
  most contact-sensitive task.

Square on the `sim-square` venv (`jobs/replay.sh square`, job 5929426, 10 min): 181/200,
per-demo outcomes and max state errors identical to the overlay run 5920277. In the MP4
(`20_percent_valid`, 4 demos) demo_32 now succeeds; on 3.9.0 it jammed on the peg.

### Replay validation (Lift ph, `low_dim_v15.hdf5`)

`jobs/replay.sh lift` (CPU `devel`, job 5813465, 3.5 min, MaxRSS 2.4 GB):
- `jobs/replay_check.py`: **200/200** demos reach task success open-loop; first-success
  step matches the recording for 169, differs by ±1 step for 31. The dataset was recorded on
  robosuite 1.5.1; robomimic's version-mismatch warning is therefore harmless here.
- State drift is dominated by qvel spikes at contact (max qpos error ≈ 0.08, max qvel error
  ≈ 13 on the worst demo); judge replay by task success, not exact state equality.
- Upstream `playback_dataset.py` MP4 of the `20_percent_valid` mask (4 demos): all lifts
  visually confirmed. Use `--filter_key`, not `--n` (unseeded shuffle), and `--video_skip 1`.

### Trainer env and CPU training cost (Lift ph, BC-RNN low-dim)

Trainer venv (`requirements/train.txt`): robomimic editable, installed with `sim.txt` as
pip constraints; no robosuite/MuJoCo. robomimic imports `six` without declaring it.

`jobs/bc_rnn_cpu.sh lift 200 20` (then `lift_bc_rnn_cpu.sh`; CPU `devel`, 200 epochs, in-training rollouts off), config =
`configs/lift/bc_rnn_low_dim.json` + overrides recorded in the job script:

| Job | Cores | Elapsed | Train epoch (median) | Valid epoch | MaxRSS |
|---|---|---|---|---|---|
| 5824723 | 4 | 20:16 | 5.66 s | 0.15 s | 1.0 GB |
| 5824724 | 8 | 19:16 | 5.40 s | 0.14 s | 1.0 GB |

- Both jobs used ≈1.9 cores on average (TotalCPU / elapsed); 8 cores gave no speed-up.
  Use `-c 4`; `-c 2` is untested.
- Full paper run (2000 epochs × 100 steps) ≈ 3.2 h ≈ 13 core-h at 4 cores: fits one
  regular CPU job, or ≈4 `devel` chunks with `--resume` (resume untested).
- Logged losses are identical epoch by epoch in both jobs (training seed 1, CPU).
- Train loss (GMM NLL) 1.35 → −18.9; logged validation loss ≈ 2×10⁶. Cause: robomimic
  computes validation in eval mode, where `low_noise_eval` replaces every GMM std by 1e-4.
  Checked on epoch 200 (one batch of 100 sequences each): in train mode the NLL is −18.5 on train and
  −18.2 on valid (no overfitting); in eval mode it is ≈2×10⁶ on both. The logged validation
  loss is therefore uninformative for this config; select checkpoints by rollouts (0.4).

### Rollout seeding (robosuite 1.5)

`run_trained_agent.py --seed` seeds only `np.random` and `torch` (policy GMM sampling).
robosuite 1.5 draws object placement from the env's own `default_rng(env_kwargs["seed"])`,
which is `None` in the dataset metadata, so initial states are unseeded. Verified
2026-11-17: same `np.random.seed` → different cube positions; `env_kwargs["seed"]=0` →
identical. Paired checkpoint evaluation therefore needs the env seed set (0.4).

### Closed-loop checkpoint evaluation (0.4, state-based)

`jobs/eval_cpu.sh lift` (then `lift_eval_cpu.sh`) → `jobs/eval_checkpoints.py` (upstream `rollout()`, env seed set),
checkpoints of training job 5824723, 50 rollouts, horizon 400, CPU. Each checkpoint takes
1.5–5 min. Low-dim observations include the privileged cube state.

Selection set, seed 0 (jobs 5844550, 5844568, 5844610–5844612; `paired` true across all
jobs). Interval = 95% Wilson; steps = median over successful episodes.

| Epoch | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| Successes / 50 | 1 | 15 | 14 | 14 | 35 | 39 | 44 | 50 | 49 | 50 |
| Interval (%) | 0–10 | 19–44 | 17–42 | 17–42 | 56–81 | 65–87 | 76–94 | 93–100 | 90–100 | 93–100 |
| Steps | 176 | 90 | 76.5 | 69.5 | 49 | 48 | 45.5 | 45 | 42 | 41 |

- Success plateaus from epoch 160; 160/180/200 are indistinguishable. Paired comparison
  (exact McNemar) separates 140 from 160 although the intervals overlap: 6 episodes
  succeed only at 160, none only at 140 (p = 0.031).
- Selected: epoch 200 (last checkpoint, tied best). Validation loss could not rank these.
- **Report, fresh seed 1** (job 5856229, no initial state shared with seed 0): epoch 200
  **49/50 (98%, 95% Wilson 90–100%)**, median 42 steps. The robomimic paper reports
  100% for BC-RNN low-dim Lift ph (best checkpoint of 2000 epochs, mean of 3 training seeds).
- Figures and statistics: `notebooks/00b_lift_eval_analysis.ipynb` from
  `results/lift_eval_episodes.csv` (one row per episode) →
  ![success vs epoch](figures/lift_eval_success.png)
  ![paired outcomes](figures/lift_eval_paired.png)
- Videos: first 3 episodes per checkpoint in the eval run folders; the late failures were
  re-run with `--video_list` (jobs 5863826: epoch 180 seed 0 ep 5; 5863827: epoch 200
  seed 1 ep 35). Both re-runs reproduced all 50 episode records of the original jobs.

Failure modes (agentview only, so height is ambiguous; 2 late failures, so no causal claims):

- **Missed grasp, no recovery.** One finger lands on the cube edge and tilts it; the
  gripper lifts empty. Later the policy returns to a pre-grasp pose (epoch 180 descends again)
  but never closes and hovers until step 400. Seen in epochs 100, 140 and 180.
- **Divergence.** Epoch 200 seed 1 ep 35: fingers misaligned with the cube yaw, the palm
  presses on the cube, then the arm drifts and twists into a posture absent from the
  demos. Epochs 20/40 drift out of view the same way.
- **Early checkpoints** (≤ 80) approach and hover without a grasp.
- Every failure runs to the horizon: BC reproduces the proficient (ph) demos, which contain
  no failed grasps and so no recovery behaviour; once off-distribution the errors compound.
- Cube yaw (90°-symmetric, effective 0–45°) is a candidate factor, not a sufficient one:
  failed episodes have 41.3° (seed 0 ep 5, rank 7 of 50) and 33.5° (seed 1 ep 35, rank 15);
  the most-rotated seed 1 episode (44.5°) succeeds.

### Can BC-RNN baseline (phase 1, state-based)

Training job 5929929: `jobs/bc_rnn_cpu.sh can` on c23ms (4 CPUs), paper config
`configs/can/bc_rnn_low_dim.json`, 2000 epochs, 3 h 35 min (≈6.4 s/epoch), checkpoint every
100 epochs (SHA256 in the job log). Train NLL 2.7 → −24.8, still falling; logged validation
NLL ≈ 6×10⁶ (eval-mode GMM std clamp, as on Lift), lowest near epoch 300.
Evaluation: `jobs/eval_cpu.sh can 5929929` on `sim` (robosuite 1.5.2, MuJoCo 3.9.0),
50 rollouts, horizon 400; seed 0 = selection (job 5949705, paired across all 20 checkpoints,
c23ms), seed 1 = report (job 5950799).

| Epoch | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Successes / 50 | 0 | 9 | 41 | 41 | 47 | 45 | 44 | 42 | 48 | 49 |

| Epoch | 1100 | 1200 | 1300 | 1400 | 1500 | 1600 | 1700 | 1800 | 1900 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Successes / 50 | 48 | 48 | 46 | 47 | 48 | 48 | 48 | 49 | 46 | 50 |

- Plateau from epoch 900 (46–50/50): no checkpoint from 900 on differs from epoch 2000
  (exact McNemar, smallest p = 0.125); 700 and 800 are worse (p = 0.031, 0.008).
- Selected: epoch 2000 (most successes on seed 0, ties to later).
- **Report, fresh seed 1**: epoch 2000 **47/50 (94%, 95% Wilson 84–98%)**; the 50/50 on
  seed 0 was inflated by selecting the maximum of 20. The robomimic paper reports 100% for
  BC-RNN low-dim Can ph (best of 2000 epochs, mean of 3 training seeds); our interval is
  consistent with near-100% but 50 episodes cannot separate 94% from 98%.
- Failure mode (clips of epoch 1300, episodes 4 and 36, re-run job 5950806 reproduced all
  50 episode records of 5949705): the can slips or is released short of the target
  compartment during transport and is never re-grasped; the arm hovers over the target
  until the horizon. Episodes 4, 13 and 36 account for 12 of 25 plateau failures.
- Cross-checks (notebook 02, section 4b): all 200 recorded demos succeed and none contains a
  drop or re-grasp, so the data has no failure and no recovery example. The 6 demos failing
  action replay on 3.9.0 (job 5952983, filmed recorded vs replayed) diverge only at the
  release above the bin (landing physics), not in transport, and none of them is among the
  5 nearest demos of episodes 4, 13 or 36. Hard starts have demos as close
  as easy ones (`results/can_eval_init_states.csv`, rebuilt by `jobs/eval_init_states.py`);
  7 of 9 lie near the y limits of the start region (exploratory, threshold chosen post hoc).
- Analysis: `notebooks/02_bc_rnn_baseline.ipynb` from `results/can_eval_episodes.csv`
  (`jobs/collect_eval.py`); clips in `docs/media/can_*.gif` (`jobs/make_clips.py`) →
  ![success vs epoch](figures/can_eval_success.png)
  ![paired outcomes](figures/can_eval_paired.png)

### Square BC-RNN baseline (phase 1, state-based)

Training job 5957224 (smoke run 5957222): `jobs/bc_rnn_cpu.sh square` on c23ms (4 CPUs), paper
config `configs/square/bc_rnn_low_dim.json`, 2000 epochs, 3 h 52 min, checkpoint every 100
epochs (SHA256 in the job log; epoch 1100 `69f2815c…dcd44a`). Train NLL −17.7 (epoch 500) →
−21.7 (epoch 2000), still falling.
Evaluation: `jobs/eval_cpu.sh square 5957224` on `sim-square` (robosuite 1.5.1, MuJoCo 3.2.7),
50 rollouts, horizon 400; seed 0 = selection (array job 5963956, one checkpoint per task,
paired across all 20), seed 1 = report (job 5968298). robosuite 1.5.1's NutAssembly takes no
`seed` argument, so `jobs/eval_checkpoints.py` seeds `np.random` after building the env;
pairing is checked by the initial-state hash.

| Epoch | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Successes / 50 | 0 | 6 | 13 | 26 | 27 | 28 | 37 | 35 | 40 | 36 |

| Epoch | 1100 | 1200 | 1300 | 1400 | 1500 | 1600 | 1700 | 1800 | 1900 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Successes / 50 | 41 | 34 | 37 | 35 | 35 | 36 | 36 | 28 | 27 | 37 |

- Early, low plateau from epoch 700 (34–41/50) while the training loss keeps falling.
  Against epoch 1100 (exact McNemar), epochs 700–1700 and 2000 do not differ; 400–600 are
  worse, and so are the late epochs 1800 (p = 0.004) and 1900 (p = 0.001). Unlike Can,
  adjacent checkpoints differ on the same 50 starts, so a "last checkpoint" report is luck
  (37/50 at 2000, 27/50 at 1900).
- Selected: epoch 1100 (most successes on seed 0, 41/50).
- **Report, fresh seed 1**: epoch 1100 **37/50 (74%, 95% Wilson 60–84%)**; Can's report
  interval (84–98%) does not overlap. The robomimic paper reports 84.0% for BC-RNN low-dim
  Square ph (Table 1: best online evaluation over 2000 epochs, mean of 3 training seeds), an
  oracle selection comparable to our seed-0 maximum (82%); 84% lies inside our report
  interval.
- Starts differ in difficulty: over the 14 plateau checkpoints, seed-0 episode 32 always
  fails and 11 starts never fail (an equal-difficulty model expects 0.4). Nut x varies by
  0.5 cm and y shows no trend (yaw: see below).
- Failure modes (all 22 failures of epoch 1100 filmed by re-runs 5976301 / 5976302, which
  reproduced their eval rows; `results/square_failure_modes.csv`): 16 at insertion (8 per
  seed), 13 of them with the nut at the peg: released misaligned and resting on the peg top
  (9) or wedged (4); 3 end beside the peg. 6 grasp failures (seed 0: 1, seed 1: 5; Fisher
  exact p = 0.20). Only one failure (seed 0, episode 32) shows a retry; as on Can, the ph
  demos contain no recovery.
- The 9 seed-0 failures fail more often in the other 13 plateau checkpoints than the 41
  solved starts (mean 7.0 vs 3.3; one-sided permutation p = 0.007, Mann-Whitney U
  p = 0.003), but only 4 of them fail in ≥ 7 of 13, and some of the hardest starts succeed:
  start difficulty is probabilistic.
- Nut yaw (recovered per start by `jobs/eval_init_states.py`, full-state hash matches
  100/100; `results/square_eval_init_states.csv`). Pre-registered test: yaw mod 90° vs
  plateau failure count on seed 0, R² = 0.40, permutation p = 3e-05. Not reproduced on
  held-out seed 1 (one-sided Mann-Whitney p = 0.26, simulated power ≈ 0.96 if the seed-0
  curve were true). Yaw is probably related to difficulty, but the mod-90 form does not
  generalize. Exploratory: starts in the hard mod-90 range are easy when the handle points
  into [90°, 180°) (mean 2.2 vs 7–9 failures), so handle direction may matter; untested.
- Open, not checked: whether some insertion failures are simulator-consistency effects
  (replay fails 19/200 demos, all post-contact).
- Analysis: `notebooks/02_bc_rnn_baseline.ipynb` sections 6–6c from
  `results/square_eval_episodes.csv` (`jobs/collect_eval.py`); clips in
  `docs/media/square_*.gif` →
  ![success vs epoch](figures/square_eval_success.png)
  ![paired outcomes](figures/square_eval_paired.png)
  ![failure modes](figures/square_failure_modes.png)
  ![nut yaw](figures/square_yaw.png)

### Square ACT and Diffusion Policy (phase 2, RGB + proprioception)

LeRobot 0.7.0 ACT and DP trained on RunPod (one training seed per setting, D14), evaluated on
CLAIX in the accepted image `c15771e7…` with `jobs/eval_square_policy.sh` (horizon 400, 8
executed steps, DDPM 100 for DP). Same 50 + 50 starts as the BC-RNN baseline (initial-state
hashes match). Evidence, job IDs and Hub revisions: #14.

- Selection (seed 0, D14 rule): ACT c08 100k (47/50; c20 best 42, c40 best 44), DP delta
  160k (39/50), DP absolute actions 160k (44/50, D15). No 400k extension.

| Report, seed 1 | Successes | 95% Wilson |
|---|---|---|
| BC-RNN epoch 1100 (state-only) | 37/50 | 60–84% |
| ACT c08 100k | 47/50 | 84–98% |
| DP delta 160k | 40/50 | 67–89% |
| DP absolute 160k | 47/50 | 84–98% |
| pi0_base + LoRA 6k (absolute, phase 3, D16) | 43/50 | 74–93% |

- D15 (pre-registered, seed 1): absolute vs delta actions, 10 vs 3 discordant pairs, 0 both
  fail; exact McNemar p = 0.092, paired difference +14 pp (Newcombe 95% CI −0.3 to +28 pp).
  Consistent with seed 0 (9 vs 4) but not confirmed at α = 0.05; power ≈ 0.29 at n = 50 for
  an effect of this size (0.80 needs n ≈ 150).
- Absolute actions mainly remove grasp and place failures (seed-0 pooled over 5 checkpoints:
  grasp 30 → 15, place 23 → 16). Exploratory on seed 1: ACT vs DP delta 9 vs 2 (p = 0.065),
  ACT vs DP absolute 3 vs 3; no ranking (D13).
- DP paper check (D13 pipeline check, exit gate): the paper's Table 2 (visual policy, Square ph)
  gives DP-CNN 0.98 max / 0.92 mean of the last 10 checkpoints (3 training seeds, position
  control; its footnote says robomimic evaluations used 22 initial states, not 50). Our DP
  absolute 47/50 (Wilson 84–98%) contains 0.92, so the LeRobot pipeline reproduces the paper
  within our uncertainty. DP delta (67–89%) lies below it, as expected for velocity-style
  actions (paper §4.2, Fig. 4; whether Fig. 4 includes Square is not stated). Differences: one
  training seed, 160k steps, LeRobot model details (D14), selection on seed 0 then one report
  seed instead of a checkpoint mean. BC-RNN for reference: paper state-based LSTM-GMM
  0.95 / 0.73 vs our 74% (state, seed 1).
- DDIM (exploratory, seed 0, DP delta 160k): DDIM 10 40/50, DDIM 5 39/50 vs DDPM 100 39/50
  (p = 1), median 31 / 25 s vs 121 s per episode.
- Analysis: `notebooks/05_phase2_results.ipynb` from `results/square_phase2_episodes.csv`
  (`jobs/collect_phase2.py`) →
  ![seed-0 selection](figures/square_phase2_selection.png)
  ![seed-1 report](figures/square_phase2_report.png)
  ![paired outcomes](figures/square_phase2_paired.png)

### Square pi0_base + LoRA (phase 3, RGB + proprioception, absolute actions)

LeRobot 0.7.0 pi0_base + LoRA, trained 6k steps on RunPod (pod i8o54a6vg6o437, one training
seed), evaluated on CLAIX in the accepted image `c15771e7…` with the phase-2 evaluator (group
`pi0abs`, 10 Euler steps, 8 executed). Design, job IDs and Hub revision: D16 and #22.

- Selection (seed 0, Slurm 6303935): 2k/3k/4k/5k/6k = 22/36/41/44/47 of 50, while held-out
  loss rose from 0.148 to 0.331. 2k vs 6k: 1 vs 26 discordant, p = 4e-7. Selected 6k.
- Report (seed 1, Slurm 6310001): 43/50, Wilson 74–93% (table above). Exploratory paired tests
  against the phase-2 arms show no evidence of a difference (p ≥ 0.34).
- Failure stages (exploratory): grasp dominates and falls most with training (16 → 2 of 50 on
  seed 0). 14 of the 26 resets fixed between 2k and 6k failed at grasp at 2k.
- Grasp anatomy (exploratory, `jobs/grasp_anatomy.py`): from 3k on the end effector closes at
  the handle as in the demos. The largest pi0 sub-type is "both pads on the nut, never lifted"
  (17 of 35), with repeated open/close switching.
- Flow steps and latency (D16, `notebooks/07_pi0_latency.ipynb`): 1 Euler step selected on seed 0
  (46/50, 5 steps 47/50, 10 steps 47/50). Report 43 vs 43 for 1 vs 10 steps (6 vs 6 discordant,
  p = 1). On an RTX 4090 a chunk takes 181 ms eager at 10 steps and 38 ms with merged LoRA at
  1 step. `torch.compile` changes the actions beyond the 0.05 tolerance and is dropped.
- GPU smoke (Slurm 6314366, one H100): GPU and CPU actions agree (max |Δ| 0.028 < 0.05 over the
  8 executed steps). First look, not a latency result: median 194 ms per chunk, eager, LoRA
  unmerged, peak 10.2 GiB.
- Analysis: `notebooks/06_pi0_results.ipynb` from `results/square_phase3_episodes.csv`,
  `results/pi0_lora_losses.csv` (`jobs/collect_phase3.py`) and `results/square_grasp_anatomy.csv` →
  ![selection vs loss](figures/square_phase3_selection.png)
  ![failure stages](figures/square_phase3_stages.png)
  ![grasp anatomy](figures/square_phase3_grasp.png)

### Known install issue: egl_probe (robomimic dependency)

`egl_probe` 1.0.2 declares `cmake_minimum_required(VERSION 2.8.12)`, which CMake ≥4 rejects,
and its `setup.py` calls the `cmake` executable, which is missing in pip's isolated build env.
Verified fix (login node, 2026-11-15): install `setuptools wheel cmake` into the venv, then
`CMAKE_POLICY_VERSION_MINIMUM=3.5 python -m pip install --no-build-isolation egl_probe`
before installing robomimic. On nodes without a GPU, `get_available_devices()` returns `[]`, as expected.

## Entry points (robomimic; verify flags at the pinned revision)

| Step | Tool |
|---|---|
| Download datasets | `robomimic/scripts/download_datasets.py` |
| Inspect dataset | `robomimic/scripts/get_dataset_info.py` |
| Replay actions to MP4 | `robomimic/scripts/playback_dataset.py` |
| Build observations if absent | `robomimic/scripts/dataset_states_to_obs.py` |
| Train BC-RNN / Diffusion Policy | `robomimic/scripts/train.py` with configs from `robomimic/exps/templates/` |
| Evaluate checkpoint | `robomimic/scripts/run_trained_agent.py`; paired (seeded) evaluation: `jobs/eval_checkpoints.py` |

## Handoff

```text
Hub raw data -> CLAIX CPU: replay check, render images, convert -> Hub dataset (private)
  -> training: CLAIX CPU (BC-RNN low-dim) | RunPod Secure Cloud GPU (ACT, DP, SmolVLA;
     every checkpoint -> private Hub repo, metrics -> Trackio snapshots in a private HF Bucket)
  -> same GPU host (container, OSMesa): checkpoint selection, frozen evaluation
  -> selected checkpoint -> Hub model repo; episode logs + videos -> $HPCWORK
  -> analysis notebooks -> project page (D12); run evidence -> issue
```

| Stage | Where | Output and home (D10) | Acceptance |
|---|---|---|---|
| Replay check | CLAIX CPU, `sim-square` venv | Per-demo outcomes; BASELINE | 181/200 (done) |
| Inspect, split | Notebook | Train/val episode lists, nested budget subsets; Git manifest | No demo in two splits |
| Render images | CLAIX CPU, `sim-square`, `dataset_states_to_obs` | 84×84 agentview + wrist hdf5; `$HPCWORK`, SHA256 in Git | Low-dim obs match source; pixels match the container's renderer; spot-checked frames (done: 200/200; pixels 400/400 identical) |
| Convert | CLAIX CPU, container | LeRobotDataset v3; Hub, revision in Git | Alignment tests; converted-action replay not significantly different from the container replay, flips explained (done: 179 vs 181/200) |
| Train | CLAIX CPU (robomimic) or RunPod GPU (container) | Checkpoints; `$HPCWORK`, or private Hub repo (`--save_checkpoint_to_hub`) | Resumes from the latest checkpoint |
| Select | RunPod GPU, container | Chosen checkpoint to Hub with model card (run ID, commit, image digest, dataset revision, seed, GPU and CPU model) | Selection seeds only |
| Evaluate | RunPod GPU, container, `MUJOCO_GL=osmesa` | Episode logs, videos; `$HPCWORK` | Replay check passed on this host type (D9); report seeds once; Wilson CI, McNemar |
| Analyse | Notebook on Mac | Figures, failure taxonomy, clips | Each failure type has a clip |

Run IDs name task, method, budget and seed (e.g. `sq-dp-b50-s0`). Training reads only
committed configs plus CLI overrides.

Each step reads persisted inputs. Data, checkpoints, logs and videos live in shared
storage outside Git; commit sanitized configs and summaries without absolute private paths.

## Acceptance

Own trained weights, successful reload, closed-loop successes/trials, representative
failures, recorded commands/configs/checksums. Loss curves or replay videos alone are
insufficient. A low-dim run uses privileged object state; label it as such.
