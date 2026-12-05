#!/usr/bin/env bash
# LeRobot data-loading throughput and memory on CPU for ACT and DP (#29): sizes vCPUs, RAM and
# --num_workers for RunPod. Offline, on the local copy of the Hub dataset; no GPU, no training.
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/dataloader_throughput.sh
#SBATCH --job-name=dataloader-throughput
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail

SIF="$HPCWORK/franka-il/images/lerobot-square_c15771e77b63.sif"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) | repo $(git rev-parse --short HEAD) | image $(basename "$SIF")"

apptainer exec --cleanenv --env "HF_HUB_OFFLINE=1" \
    --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data" "$SIF" \
    python jobs/dataloader_throughput.py --root /data/data/square_image84/lerobot \
        --out results/dataloader_throughput.json
