#!/usr/bin/env bash
# Convert the rendered Square images to a LeRobotDataset v3 and run the acceptance tests
# (roadmap step 7, #16) inside the LeRobot container (Apptainer, CPU).
#   1. src/franka_il/lerobot_convert.py: RGB (PNG, lossless) + 9-D proprioception + 7-D action
#   2. tests/test_lerobot_dataset.py: T1 alignment, T2 action values, T3 pairing, T4 stats
#   3. stats for the `train` budget (180 episodes) -> stats_train.json next to the dataset folder
# Nothing is pushed to the Hub here.
#
# Args: [N]  number of demos (default: all); a smaller N writes a separate trial dataset.
# Submit from the repo root after jobs/render_images.sh:
#   sbatch --job-name=square-convert --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/convert_lerobot.sh
#SBATCH --job-name=convert
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
set -euo pipefail

N="${1:-}"
SIF="$HPCWORK/franka-il/images/lerobot-square_c15771e77b63.sif"
REPO_ID="local/square-ph-image84"          # placeholder until the Hub repo exists
IMAGES="/data/data/square_image84/image_84${N:+_n$N}.hdf5"
LOWDIM="/data/data/robomimic_v15/square/ph/low_dim_v15.hdf5"
ROOT="/data/data/square_image84/lerobot${N:+_n$N}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) | repo $(git rev-parse --short HEAD) | image $(basename "$SIF") | demos ${N:-all}"

run() {
    apptainer exec --cleanenv \
        --env "HF_HUB_OFFLINE=1,PYTHONPATH=/workspace/src,FIL_LEROBOT_ROOT=$ROOT,FIL_REPO_ID=$REPO_ID,FIL_IMAGES_HDF5=$IMAGES,FIL_LOWDIM_HDF5=$LOWDIM" \
        --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data" "$SIF" "$@"
}

run python -m franka_il.lerobot_convert --images "$IMAGES" --root "$ROOT" --repo-id "$REPO_ID" \
    ${N:+--n "$N"} --overwrite
run python -m pytest -q -p no:cacheprovider tests/test_lerobot_dataset.py
run python - <<PY
from pathlib import Path
from franka_il.lerobot_convert import budget_stats, mask_episodes, write_stats
eps = [e for e in mask_episodes(Path("$LOWDIM"), "train") if e < ${N:-200}]
write_stats(budget_stats(Path("$ROOT"), "$REPO_ID", eps), Path("$ROOT").parent / "stats_train${N:+_n$N}.json")
print(f"stats_train.json from {len(eps)} training episodes")
PY
du -sh "$HPCWORK/franka-il/data/square_image84/lerobot${N:+_n$N}"
