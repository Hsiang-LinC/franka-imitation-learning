#!/usr/bin/env bash
# Phase-2 Square evaluation of pinned LeRobot checkpoints on CLAIX CPU (D14, #14), as a job array.
# Array task t evaluates checkpoint t / BLOCKS of the GROUP's manifest entries, episodes
# [(t % BLOCKS) * 50 / BLOCKS, ...) of reset SEED (jobs/eval_square_policy.py). Every episode's
# states are kept in <out>/states for offline re-classification and clips.
# DDIM=N (environment, DP only) samples with DDIM in N steps on the same weights; outputs then go
# to <name>-ddimN instead of <name>. The CLAIX sbatch wrapper adds --export=NONE, so pass it with
# sbatch --export=DDIM=N (a plain DDIM=N prefix does not reach the job).
#
# Args: GROUP (act|dp) [SEED=0] [BLOCKS=1] [MANIFEST=configs/square/phase2_eval_checkpoints.json]
# Prerequisite (login node): bash jobs/fetch_checkpoints.sh   (pinned commits, offline afterwards)
# Submit from the repo root (prepared, not yet run):
#   mkdir -p "$HPCWORK/franka-il/runs/logs"
#   sbatch --array=0-29 -t 00:45:00 --job-name=square-eval-act \
#       --output="$HPCWORK/franka-il/runs/logs/%x-%A_%a.out" jobs/eval_square_policy.sh act 0 2
#   sbatch --array=0-49 -t 00:45:00 --job-name=square-eval-dp \
#       --output="$HPCWORK/franka-il/runs/logs/%x-%A_%a.out" jobs/eval_square_policy.sh dp 0 10
#   sbatch --export=DDIM=10 --array=30-39 ... jobs/eval_square_policy.sh dp 0 10   # dp-160000 only
#SBATCH --job-name=square-eval
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
set -euo pipefail

usage='usage: sbatch --array=... jobs/eval_square_policy.sh GROUP [SEED] [BLOCKS] [MANIFEST]'
GROUP="${1:?$usage}"
SEED="${2:-0}"
BLOCKS="${3:-1}"
MANIFEST="${4:-configs/square/phase2_eval_checkpoints.json}"
TASK="${SLURM_ARRAY_TASK_ID:?Submit as a job array}"
(( 50 % BLOCKS == 0 )) || { echo "BLOCKS must divide 50"; exit 1; }
COUNT=$(( 50 / BLOCKS ))
FIRST=$(( (TASK % BLOCKS) * COUNT ))

root="$HPCWORK/franka-il"
sif="$root/images/lerobot-square_c15771e77b63.sif"
mapfile -t entry < <(python3 - "$MANIFEST" "$GROUP" $(( TASK / BLOCKS )) <<'PY'
import json, sys
rows = [c for c in json.load(open(sys.argv[1]))["checkpoints"] if c["group"] == sys.argv[2]]
c = rows[int(sys.argv[3])]  # IndexError = array larger than the group
print(c["name"]); print(c["folder"]); print(c["commit"]); print(json.dumps(c))
PY
)
name="${entry[0]}" folder="${entry[1]}" commit="${entry[2]}" provenance="${entry[3]}"
ckpt="$root/checkpoints/$name"
[[ "$(cat "$ckpt/COMMIT")" == "$commit" ]] || { echo "$ckpt is not at $commit; run jobs/fetch_checkpoints.sh"; exit 1; }
sampler=() run_name="$name"
if [[ -n "${DDIM:-}" ]]; then sampler=(--ddim "$DDIM") run_name="${name}-ddim${DDIM}"; fi
out="runs/square_eval_phase2/seed${SEED}/${run_name}/ep$(printf %03d "$FIRST")-${SLURM_ARRAY_JOB_ID}_${TASK}"
mkdir -p "$root/$out"
echo "phase-2 eval | $run_name @ ${commit:0:8} $folder | seed $SEED episodes $FIRST..$(( FIRST + COUNT - 1 )) | repo $(git rev-parse --short HEAD) | job ${SLURM_ARRAY_JOB_ID}_$TASK on $(hostname)"
apptainer exec --cleanenv \
    --env "OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK,MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src,HF_HUB_OFFLINE=1" \
    --pwd /workspace --bind "$PWD:/workspace:ro,$root:/data" "$sif" \
    python3 jobs/eval_square_policy.py \
    --checkpoint "/data/checkpoints/$name/$folder" \
    --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
    --seed "$SEED" --first "$FIRST" --count "$COUNT" --horizon 400 --n_action_steps 8 \
    --threads "$SLURM_CPUS_PER_TASK" "${sampler[@]}" --provenance "$provenance" --out "/data/$out"
