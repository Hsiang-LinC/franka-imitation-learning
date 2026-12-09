#!/usr/bin/env bash
# Evaluation-path smoke for pi0 + LoRA on CLAIX CPU (D16, #22): a few Square episodes of an adapter
# checkpoint through jobs/eval_square_policy.py, to check adapter loading on the local base
# snapshot, the offline gated tokenizer, the task prompt, the empty camera slot, bf16 inference and
# per-episode timing before the full run's checkpoints exist. Integration only: the checkpoint
# from jobs/pi0_train_smoke.sh has 2-3 training steps, so its success count is not a result.
# Args: CHECKPOINT (pretrained_model folder under $HPCWORK/franka-il) [COUNT=3] [SEED=0]
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/pi0_eval_smoke.sh \
#       runs/pi0_train_smoke/<job>/train/checkpoints/last/pretrained_model
#SBATCH --job-name=pi0-eval-smoke
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail

CKPT="${1:?usage: jobs/pi0_eval_smoke.sh CHECKPOINT [COUNT] [SEED]}"
COUNT="${2:-3}"
SEED="${3:-0}"
root="$HPCWORK/franka-il"
sif="$root/images/lerobot-square_c15771e77b63.sif"
out="runs/pi0_eval_smoke/${SLURM_JOB_ID:-local}"
mkdir -p "$root/$out"
echo "pi0 eval smoke | $CKPT | seed $SEED episodes 0..$(( COUNT - 1 )) | repo $(git rev-parse --short HEAD) | job ${SLURM_JOB_ID:-local}"
apptainer exec --cleanenv \
    --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8},MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1" \
    --pwd /workspace --bind "$PWD:/workspace:ro,$root:/data" "$sif" \
    python3 jobs/eval_square_policy.py \
    --checkpoint "/data/$CKPT" --base /data/hf_models/pi0_base \
    --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
    --seed "$SEED" --first 0 --count "$COUNT" --horizon 400 --n_action_steps 8 \
    --threads "${SLURM_CPUS_PER_TASK:-8}" --provenance '{"note": "pi0 eval smoke, not a result"}' \
    --out "/data/$out"
