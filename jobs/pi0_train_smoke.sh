#!/usr/bin/env bash
# CPU integration smoke for pi0_base + LoRA (D16, #22; runpod-launch item 4): a few lerobot-train
# steps with the shared arguments (configs/square/pi0_lora.args) on the local copy of the
# absolute-action Square dataset (D15/D16), one adapter checkpoint, then a resume from that
# checkpoint. Checks that the arguments parse, the LoRA targets match, training runs, the adapter
# saves and reloads, and that the held-out eval loss uses exactly the manifest's 20 validation
# episodes (episodes = train + valid, eval_split = 0.1 takes the last 20).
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
MANIFEST=results/lerobot_dataset_abs_manifest.json
EPISODES=$(python3 -c "import json; s = json.load(open('$MANIFEST'))['splits']; print(json.dumps(s['train'] + s['valid']))")
VALID=$(python3 -c "import json; print(json.dumps(json.load(open('$MANIFEST'))['splits']['valid']))")

run() {
    apptainer exec --cleanenv \
        --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}",HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 \
        --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data" "$SIF" "$@"
}
ROOT=/data/data/square_image84/lerobot_abs
# The eval split must be the manifest's validation episodes, in order (make_train_eval_datasets
# holds out the last ceil(n * eval_split) episodes of dataset.episodes).
run python3 - "$EPISODES" "$VALID" "$ROOT" <<'PY'
import json, math, sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
episodes, valid, root = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
ds = LeRobotDataset("Hsiang-Lin/square-ph-image84-abs", root=root, episodes=episodes)
held = list(ds.episodes)[len(ds.episodes) - math.ceil(len(ds.episodes) * 0.1):]
print("eval episodes:", held)
assert held == valid, f"eval split {held} != manifest valid {valid}"
print("eval split check: ok")
PY
COMMON=(--policy.device=cpu --policy.push_to_hub=false
        --policy.pretrained_path=/data/hf_models/pi0_base
        --dataset.repo_id=Hsiang-Lin/square-ph-image84-abs "--dataset.root=$ROOT"
        "--dataset.episodes=$EPISODES" --dataset.eval_split=0.1 --eval_steps=2 --max_eval_samples=4
        --batch_size=2 --num_workers=2 --log_freq=1 --env_eval_freq=0)

run lerobot-train "${ARGS[@]}" "${COMMON[@]}" --steps=2 --save_freq=2 \
    --output_dir="/data/$OUT/train" --job_name=pi0-smoke
run lerobot-train --config_path="/data/$OUT/train/checkpoints/last/pretrained_model/train_config.json" \
    --resume=true --steps=3 --output_dir="/data/$OUT/train"
du -sh "$HPCWORK/franka-il/$OUT/train/checkpoints/"*/pretrained_model "$HPCWORK/franka-il/$OUT/train/checkpoints/"*/training_state
ls -la "$HPCWORK/franka-il/$OUT/train/checkpoints/last/pretrained_model"
