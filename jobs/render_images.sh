#!/usr/bin/env bash
# Render 84x84 camera observations from the recorded Square ph states (CPU only, OSMesa).
# Upstream robomimic dataset_states_to_obs.py resets the simulator to every recorded state and
# stores the full observation (low-dim + agentview + robot0_eye_in_hand images); then
# jobs/check_render.py compares the result with low_dim_v15.hdf5 (roadmap step 7, #16).
# Validated on one demo in notebooks/03_square_image_data.ipynb (~110 ms per frame on a login
# node, ~1 h for all 30,154 frames). The upstream script is single-process: extra CPUs do not help.
#
# Args: [N]  number of demos (default: all 200); a smaller N writes a separate trial file.
# Submit from the repo root, with the log kept outside Git:
#   mkdir -p "$HPCWORK/franka-il/runs/logs"
#   sbatch --job-name=square-render --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/render_images.sh
#   sbatch -p devel -t 00:10:00 ... jobs/render_images.sh 3    # quick trial on 3 demos
#SBATCH --job-name=render
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=02:00:00
set -euo pipefail

module load GCCcore/13.3.0 Python/3.11.5 Mesa/24.1.3   # Mesa provides libOSMesa (no GPU here)
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa

N="${1:-}"
# Square pins (DECISIONS D6): robosuite 1.5.1 + MuJoCo 3.2.7.
PY="$WORK/franka-il/venvs/sim-square/bin/python"
ROBOMIMIC="$WORK/franka-il/src/robomimic"
SRC="$HPCWORK/franka-il/data/robomimic_v15/square/ph"
OUT_DIR="$HPCWORK/franka-il/data/square_image84"
NAME="image_84${N:+_n$N}.hdf5"
mkdir -p "$OUT_DIR"
# Upstream writes next to its input file. A symlink keeps the output out of the raw-data folder.
ln -sfn "$SRC/demo_v15.hdf5" "$OUT_DIR/demo_v15.hdf5"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) | $(lscpu | sed -n 's/^Model name: *//p') | repo $(git rev-parse --short HEAD) | robomimic $(git -C "$ROBOMIMIC" rev-parse --short HEAD) | demos ${N:-all} | out $OUT_DIR/$NAME"

start=$(date +%s)
"$PY" "$ROBOMIMIC/robomimic/scripts/dataset_states_to_obs.py" \
    --dataset "$OUT_DIR/demo_v15.hdf5" \
    --output_name "$NAME" \
    --done_mode 2 \
    --camera_names agentview robot0_eye_in_hand \
    --camera_height 84 --camera_width 84 \
    --exclude-next-obs \
    ${N:+--n "$N"}
echo "render wall time: $(( $(date +%s) - start )) s"

(cd "$OUT_DIR" && sha256sum "$NAME" | tee "$NAME.sha256")

"$PY" jobs/check_render.py \
    --images "$OUT_DIR/$NAME" \
    --reference "$SRC/low_dim_v15.hdf5" \
    --out "$OUT_DIR/${NAME%.hdf5}_check.json"
