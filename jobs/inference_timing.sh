#!/usr/bin/env bash
# Time LeRobot DP/ACT action-chunk inference (per thread count and batch) and Square env.step
# (with and without 84x84 rendering) on CPU, to decide where evaluation runs (#29, #14).
# Writes results/inference_timing.json (small, committed as evidence).
#
# Args: [SIF]  image file name in $HPCWORK/franka-il/images (default: the accepted image).
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/inference_timing.sh
#SBATCH --job-name=inference-timing
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail

SIF="$HPCWORK/franka-il/images/${1:-lerobot-square_c15771e77b63.sif}"
echo "job ${SLURM_JOB_ID:-local} | $(lscpu | sed -n 's/^Model name: *//p') | repo $(git rev-parse --short HEAD) | image $(basename "$SIF")"
apptainer exec --cleanenv \
    --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}",MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa \
    --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data" "$SIF" \
    python jobs/inference_timing.py --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
    --out results/inference_timing.json
