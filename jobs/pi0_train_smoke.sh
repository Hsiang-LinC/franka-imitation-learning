#!/usr/bin/env bash
# CPU integration smoke for pi0_base + LoRA (D16, #22; runpod-launch item 4): a few lerobot-train
# steps with the shared arguments (configs/square/pi0_lora.args) on the local copy of the Square
# LeRobot dataset, one adapter checkpoint, then a resume from that checkpoint. Checks that the
# arguments parse, the LoRA targets match, training runs and the adapter saves and reloads.
# Offline: base weights from the snapshot in $HPCWORK/franka-il/hf_models; the gated tokenizer
# from the user HF cache (hf download google/paligemma-3b-pt-224 --include "tokenizer*" --include
# config.json, without --revision so refs/main exists; main = 35e4f464 on 2026-12-06),
# because the preprocessor saved with pi0_base names it by Hub id
# (jobs/pi0_cpu_feasibility.sh). The local dataset copy has dataset-wide stats, not the train
# revision's: fine for integration, not for training.
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/pi0_train_smoke.sh
#SBATCH --job-name=pi0-train-smoke
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
set -euo pipefail

SIF="$HPCWORK/franka-il/images/lerobot-square_c15771e77b63.sif"
OUT="runs/pi0_train_smoke/${SLURM_JOB_ID:-local}"   # under /data
echo "job ${SLURM_JOB_ID:-local} | repo $(git rev-parse --short HEAD) | image $(basename "$SIF")"
mapfile -t ARGS < <(grep -v -e '^#' -e '^[[:space:]]*$' configs/square/pi0_lora.args)
TRAIN=$(python3 -c "import json; print(json.dumps(json.load(open('results/lerobot_dataset_manifest.json'))['splits']['train']))")

run() {
    apptainer exec --cleanenv \
        --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}",HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 \
        --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data" "$SIF" "$@"
}
COMMON=(--policy.device=cpu --policy.push_to_hub=false
        --policy.pretrained_path=/data/hf_models/pi0_base
        --dataset.repo_id=Hsiang-Lin/square-ph-image84 --dataset.root=/data/data/square_image84/lerobot
        "--dataset.episodes=$TRAIN" --batch_size=2 --num_workers=2 --log_freq=1 --env_eval_freq=0)

run lerobot-train "${ARGS[@]}" "${COMMON[@]}" --steps=2 --save_freq=2 \
    --output_dir="/data/$OUT/train" --job_name=pi0-smoke
run lerobot-train --config_path="/data/$OUT/train/checkpoints/last/pretrained_model/train_config.json" \
    --resume=true --steps=3 --output_dir="/data/$OUT/train"
du -sh "$HPCWORK/franka-il/$OUT/train/checkpoints/"*/pretrained_model "$HPCWORK/franka-il/$OUT/train/checkpoints/"*/training_state
ls -la "$HPCWORK/franka-il/$OUT/train/checkpoints/last/pretrained_model"
