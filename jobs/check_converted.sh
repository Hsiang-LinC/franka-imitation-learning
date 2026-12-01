#!/usr/bin/env bash
# Remaining dataset acceptance checks for the Square LeRobotDataset (#16), CPU only.
#   A. Closed-loop T2: replay the converted float32 actions from the LeRobotDataset in the
#      container, paired per demo with the container's hdf5-action replay (job 6002369).
#      Expect 181/200 with the same failures (jobs/compare_replay.py).
#   B. Pixel check: re-render sampled states and compare with the stored training frames,
#      in sim-square (control: same renderer as the training images) and in the container.
# Submit from the repo root:
#   sbatch --job-name=square-dataset-check --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/check_converted.sh
#SBATCH --job-name=dataset-check
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:40:00
set -euo pipefail

SIF="$HPCWORK/franka-il/images/lerobot-square_2089b656953b.sif"
OUT="$HPCWORK/franka-il/runs/square_dataset_check/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-local} | $(lscpu | sed -n 's/^Model name: *//p') | repo $(git rev-parse --short HEAD) | image $(basename "$SIF") | out $OUT"

ctr() {
    apptainer exec --cleanenv --env MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa \
        --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data,$OUT:/out" "$SIF" "$@"
}
status=0

# A. converted-action replay (exit 1 is expected: some demos fail on every MuJoCo version)
ctr python jobs/replay_check.py --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
    --lerobot_root /data/data/square_image84/lerobot --out /out/replay_converted.json || true
ctr python jobs/compare_replay.py /data/runs/square_replay_container/6002369/replay_check.json \
    /out/replay_converted.json | tee "$OUT/compare_replay.txt" || status=$?

# B. pixel check: control in sim-square, then the container
module load GCCcore/13.3.0 Python/3.11.5 Mesa/24.1.3
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa "$WORK/franka-il/venvs/sim-square/bin/python" jobs/pixel_check.py \
    --images "$HPCWORK/franka-il/data/square_image84/image_84.hdf5" --out "$OUT/pixel_sim_square.json"
ctr python jobs/pixel_check.py --images /data/data/square_image84/image_84.hdf5 --out /out/pixel_container.json

exit "$status"
