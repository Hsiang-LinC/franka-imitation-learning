#!/usr/bin/env bash
# GPU smoke for pi0 + LoRA on one CLAIX H100 (D16 deployment latency, #22): CUDA visible in the
# accepted image, adapter on the GPU, one real observation, finite fixed-noise chunk, a first
# synchronized timing and GPU-vs-CPU action agreement (jobs/pi0_gpu_smoke.py). Not a latency
# result: the latency protocol (>=10 warm-up, >=200 timed calls) runs only after this passes.
# First use of the CLAIX GPU quota (3 GPU-h/month); expected cost about 0.1-0.2 GPU-h.
# Args: [NAME=pi0abs-006000]  (checkpoint fetched by jobs/fetch_checkpoints.sh)
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/pi0_gpu_smoke.sh
#SBATCH --job-name=pi0-gpu-smoke
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
set -euo pipefail

NAME="${1:-pi0abs-006000}"
root="$HPCWORK/franka-il"
sif="$root/images/lerobot-square_c15771e77b63.sif"
ckpt="checkpoints/$NAME/checkpoints/${NAME##*-}/pretrained_model"
[[ -f "$root/$ckpt/adapter_config.json" ]] || { echo "missing $root/$ckpt; run jobs/fetch_checkpoints.sh"; exit 1; }
out="runs/pi0_gpu_smoke/${SLURM_JOB_ID:-local}"
mkdir -p "$root/$out"
echo "pi0 GPU smoke | $NAME @ $(cat "$root/checkpoints/$NAME/COMMIT" | cut -c1-8) | repo $(git rev-parse --short HEAD) | job ${SLURM_JOB_ID:-local} on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
apptainer exec --nv --cleanenv \
    --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8},MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1" \
    --pwd /workspace --bind "$PWD:/workspace:ro,$root:/data" "$sif" \
    python3 jobs/pi0_gpu_smoke.py \
    --checkpoint "/data/$ckpt" --base /data/hf_models/pi0_base \
    --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
    --out "/data/$out/smoke.json"
