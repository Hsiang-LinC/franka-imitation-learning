# Compute plan

Clone once to a CLAIX filesystem shared by the login and compute nodes. Submit workloads from the login node through Slurm; short checks of at most 15 minutes may run on the login node. Store datasets, checkpoints, videos and logs in approved shared storage outside Git. Record quota and retention rules before choosing locations.

| Workload | Preferred compute | Preflight |
|---|---|---|
| Gymnasium, NumPy FK/IK, HDF5 inspection and dataset conversion | Mac or CLAIX CPU | Verify Python, storage and job limits |
| MuJoCo simulation, demonstration playback, policy rollout and MP4 recording | CLAIX CPU | Verify the pinned robosuite environment and OSMesa/EGL rendering with one bounded episode |
| BC-RNN low-dim training | CLAIX CPU | Trainer venv, validated on Lift (docs/BASELINE.md) |
| Image rendering from recorded states | CLAIX CPU, `sim-square`, OSMesa | Low-dim obs match the source; pixels match the container's renderer (#16; 400/400 identical, job 6138711) |
| GPU pilot (ACT, Diffusion Policy) | Colab free tier (T4) | Step time, peak memory and resume measured |
| Image-based ACT, Diffusion Policy and SmolVLA training | RunPod Secure Cloud, one GPU type, container image (DECISIONS D9, D11) | Prepaid cap set; checkpoint resume and Hub upload verified on the pilot |
| Evaluation of LeRobot checkpoints | CLAIX CPU, accepted container image, `MUJOCO_GL=osmesa` | Square replay on CLAIX consistent with `sim-square` (D9); 181/200 on CLAIX Apptainer (#28) |

Keep simulator and trainer dependencies in separate environments. Disable integrated simulator rollouts in offline trainer settings and evaluate saved checkpoints in the simulator environment. Share the versioned dataset, manifest and checkpoint through CLAIX storage. Check hashes across transfers. The core route uses CPU software rendering with `MUJOCO_GL=osmesa`. If the CPU job cannot initialize OSMesa, record the failure and verify the required libraries are available through an approved environment before advancing.

GPU work that a GPU speeds up substantially runs on rented GPUs; CPU-bound work stays on CLAIX (D1). The student CLAIX quota is 500 core-h and 3 GPU-h per month (`r_wlm_usage -q`, 2026-11-30). Rented GPU spend is a prepaid RunPod balance of at most €50 of own money (D11). Each provisioning step still requires explicit approval. Datasets and checkpoints move through Hugging Face Hub (D10). Large CLAIX transfers run on the copy nodes (`copy23-1/2`), not login nodes. Storage (`r_quota`, 2026-12-09): `$HOME` 150 GB, `$WORK` 250 GB, `$HPCWORK` 1 TB soft (no backup on `$WORK`/`$HPCWORK`). Batch nodes reach huggingface.co, github.com and ghcr.io over HTTPS (`devel` probe job 6375974, 2026-12-09). Evaluation jobs still run with the Hub offline from pinned local snapshots. A login node's local scratch is not visible from compute nodes, so job logs go to `$HPCWORK`.

Notebooks document, inspect and analyze; Slurm runs long jobs independently of the
notebook connection. GPU interactive rendering is an optional development route, pending
display/OpenGL validation; it does not replace the CPU replay acceptance check.
