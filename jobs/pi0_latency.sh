#!/usr/bin/env bash
# GPU inference latency of pi0 + LoRA on one CLAIX H100 (D16 latency card, #22): eager, LoRA
# merged and merged + torch.compile, each at 10, 5 and 1 Euler steps, with an agreement check
# against the eager actions (jobs/pi0_latency.py). Runs after the GPU smoke passed (job 6314366).
# Expected cost: about 0.5-1 GPU-h (5 min load, compilation, 9 x 210 timed calls).
# Args: [NAME=pi0abs-006000]  (checkpoint fetched by jobs/fetch_checkpoints.sh)
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/pi0_latency.sh
#SBATCH --job-name=pi0-latency
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail

NAME="${1:-pi0abs-006000}"
root="$HPCWORK/franka-il"
sif="$root/images/lerobot-square_c15771e77b63.sif"
ckpt="checkpoints/$NAME/checkpoints/${NAME##*-}/pretrained_model"
[[ -f "$root/$ckpt/adapter_config.json" ]] || { echo "missing $root/$ckpt; run jobs/fetch_checkpoints.sh"; exit 1; }
out="runs/pi0_latency/${SLURM_JOB_ID:-local}"
mkdir -p "$root/$out"
echo "pi0 latency | $NAME @ $(cut -c1-8 < "$root/checkpoints/$NAME/COMMIT") | repo $(git rev-parse --short HEAD) | job ${SLURM_JOB_ID:-local} on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
apptainer exec --nv --cleanenv \
    --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8},MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,TORCHINDUCTOR_CACHE_DIR=/data/$out/inductor" \
    --pwd /workspace --bind "$PWD:/workspace:ro,$root:/data" "$sif" \
    python3 jobs/pi0_latency.py \
    --checkpoint "/data/$ckpt" --base /data/hf_models/pi0_base \
    --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
    --out "/data/$out/latency.json"
