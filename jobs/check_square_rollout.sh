#!/usr/bin/env bash
# #14 CPU acceptance with temporary ACT and Diffusion Policy checkpoints.
# Submit from the repo root. Outputs go to the project's shared run storage.
#SBATCH --job-name=square-rollout-check
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
set -euo pipefail

root="$HPCWORK/franka-il"
out="runs/square_rollout_check/${SLURM_JOB_ID:?Submit via sbatch}"
sif="$root/images/lerobot-square_c15771e77b63.sif"
mkdir -p "$root/$out"
echo "Square rollout acceptance | repo $(git rev-parse --short HEAD) | job $SLURM_JOB_ID"
apptainer exec --cleanenv \
    --env "OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK,MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src,HF_HUB_OFFLINE=1" \
    --pwd /workspace --bind "$PWD:/workspace:ro,$root:/data" "$sif" \
    python jobs/check_square_rollout.py \
    --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 --out "/data/$out"
