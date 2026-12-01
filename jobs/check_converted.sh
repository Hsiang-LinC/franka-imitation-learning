#!/usr/bin/env bash
# Acceptance checks for a LeRobot container image and the converted Square dataset (#16, D9).
#   A. D9: Square ph replay with the hdf5 (float64) actions in the container, paired per demo
#      with sim-square (job 5929426) by jobs/compare_replay.py.
#   B. Converted actions: replay the float32 actions stored in the LeRobotDataset, paired with
#      A from the same job and node (same-node control). Accepted criterion (#16): paired test
#      not significant, always-fail demos still fail, every flip explained.
#   C. Pixel check: re-render sampled states and compare with the stored training frames, in
#      sim-square (control: same renderer as the training images) and in the container.
#
# Args: [SIF]  image file name in $HPCWORK/franka-il/images (default: the accepted image).
# Submit from the repo root:
#   sbatch --job-name=square-dataset-check --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" \
#       jobs/check_converted.sh lerobot-square_<digest12>.sif
#SBATCH --job-name=dataset-check
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:50:00
set -euo pipefail

SIF="$HPCWORK/franka-il/images/${1:-lerobot-square_2089b656953b.sif}"
OUT="$HPCWORK/franka-il/runs/square_dataset_check/${SLURM_JOB_ID:-local}"
LOWDIM=/data/data/robomimic_v15/square/ph/low_dim_v15.hdf5
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-local} | $(lscpu | sed -n 's/^Model name: *//p') | repo $(git rev-parse --short HEAD) | image $(basename "$SIF") | out $OUT"

ctr() {
    apptainer exec --cleanenv --env MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa \
        --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data,$OUT:/out" "$SIF" "$@"
}
status=0

# A. D9 replay (exit 1 is expected: some demos fail on every MuJoCo version)
ctr python jobs/replay_check.py --dataset "$LOWDIM" --out /out/replay_hdf5.json || true
echo "== A. D9: container (hdf5 actions) vs sim-square 5929426"
ctr python jobs/compare_replay.py /data/runs/square_replay/5929426/replay_check.json \
    /out/replay_hdf5.json | tee "$OUT/compare_d9.txt" || status=$?

# B. converted float32 actions vs A (same job, same node)
ctr python jobs/replay_check.py --dataset "$LOWDIM" \
    --lerobot_root /data/data/square_image84/lerobot --out /out/replay_converted.json || true
echo "== B. converted float32 actions vs A"
ctr python jobs/compare_replay.py /out/replay_hdf5.json /out/replay_converted.json \
    | tee "$OUT/compare_converted.txt" || status=$?

# C. pixel check: control in sim-square, then the container
module load GCCcore/13.3.0 Python/3.11.5 Mesa/24.1.3
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa "$WORK/franka-il/venvs/sim-square/bin/python" jobs/pixel_check.py \
    --images "$HPCWORK/franka-il/data/square_image84/image_84.hdf5" --out "$OUT/pixel_sim_square.json"
ctr python jobs/pixel_check.py --images /data/data/square_image84/image_84.hdf5 --out /out/pixel_container.json

exit "$status"
