#!/usr/bin/env bash
# Real tensor shapes and parameter counts of LeRobot ACT and DP for the Square setting, checked
# against the computed shapes in notebooks/04_policy_architectures.ipynb. Also records the
# LeRobot config defaults. Writes results/policy_shapes.json (small, committed as evidence).
#
# Args: [SIF]  image file name in $HPCWORK/franka-il/images (default: the accepted image).
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/policy_shapes.sh
#SBATCH --job-name=policy-shapes
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail

SIF="$HPCWORK/franka-il/images/${1:-lerobot-square_c15771e77b63.sif}"
echo "job ${SLURM_JOB_ID:-local} | $(lscpu | sed -n 's/^Model name: *//p') | repo $(git rev-parse --short HEAD) | image $(basename "$SIF")"
apptainer exec --cleanenv --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
    --pwd /workspace --bind "$PWD:/workspace" "$SIF" \
    python jobs/policy_shapes.py --out results/policy_shapes.json
