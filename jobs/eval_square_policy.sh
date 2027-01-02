#!/usr/bin/env bash
# Phase-2 Square evaluation of pinned LeRobot checkpoints on CLAIX CPU (D14, #14), as a job array.
# Array task t evaluates checkpoint t / BLOCKS of the GROUP's manifest entries, episodes
# [(t % BLOCKS) * 50 / BLOCKS, ...) of reset SEED (jobs/eval_square_policy.py). Every episode's
# states are kept in <out>/states for offline re-classification and clips.
# DDIM=N (environment, DP only) samples with DDIM in N steps on the same weights; outputs then go
# to <name>-ddimN instead of <name>. The CLAIX sbatch wrapper adds --export=NONE, so pass it with
# sbatch --export=ALL,DDIM=N (a plain DDIM=N prefix does not reach the job).
# The action mode (7-D delta or 10-D absolute, D15) is read from the checkpoint, never from a flag;
# group dpabs must hold absolute checkpoints and every other group delta ones. Absolute outputs go
# to dpabs-<step>[-ddimN], so they cannot collide with the delta dp-<step> runs.
#
# Group pi0abs (D16, #22) holds pi0 LoRA adapter checkpoints (absolute actions): they load on the
# local pi0_base snapshot ($HPCWORK/franka-il/hf_models/pi0_base), need about 31 GB and run best
# on 8 CPUs, and write to runs/square_eval_phase3 instead of runs/square_eval_phase2.
# FLOW=N (environment, pi0 only) integrates the flow in N Euler steps instead of 10 on the same
# weights (D16 latency card, #22); outputs go to <name>-eulerN. Pass it like DDIM:
#   sbatch --export=ALL,FLOW=5 --array=40-49 ... jobs/eval_square_policy.sh pi0abs 0 10 configs/square/phase3_pi0_eval_checkpoints.json
#
# METHOD=sync|async|rtc and DELAY=d (environment, pi0 only) simulate an inference delay of d control
# steps with an 800-step limit (#39); outputs go to <name>-<method>-d<d>:
#   sbatch --export=ALL,METHOD=async,DELAY=4 --array=40-49 ... jobs/eval_square_policy.sh pi0abs 0 10 configs/square/phase3_pi0_eval_checkpoints.json
# LIMIT=1 adds target interpolation and the Franka torque-rate limit (#44, outputs <name>-<method>-d<d>-limited).
# KP=k changes the controller stiffness from 150 to k (#45, outputs ...-kp<k>).
# NUT=v adds a nut that slides at v cm/s until it is lifted (outputs <name>-<method>-d<d>-nut<v>).
#
# Args: GROUP (act|dp|dpabs|pi0abs) [SEED=0] [BLOCKS=1] [MANIFEST=configs/square/phase2_eval_checkpoints.json]
#       (dpabs entries live in configs/square/phase2_eval_checkpoints_abs.json,
#        pi0abs entries in configs/square/phase3_pi0_eval_checkpoints.json)
# Prerequisite (login node): bash jobs/fetch_checkpoints.sh [MANIFEST]   (pinned commits, offline afterwards)
# Submit from the repo root:
#   mkdir -p "$HPCWORK/franka-il/runs/logs"
#   sbatch --array=0-29 -t 00:45:00 --job-name=square-eval-act \
#       --output="$HPCWORK/franka-il/runs/logs/%x-%A_%a.out" jobs/eval_square_policy.sh act 0 2
#   sbatch --array=0-49 -t 00:45:00 --job-name=square-eval-dp \
#       --output="$HPCWORK/franka-il/runs/logs/%x-%A_%a.out" jobs/eval_square_policy.sh dp 0 10
#   sbatch --export=ALL,DDIM=10 --array=30-39 ... jobs/eval_square_policy.sh dp 0 10   # dp-160000 only
#   sbatch --array=0-19 -t 00:45:00 --job-name=square-eval-dpabs \
#       --output="$HPCWORK/franka-il/runs/logs/%x-%A_%a.out" \
#       jobs/eval_square_policy.sh dpabs 0 10 configs/square/phase2_eval_checkpoints_abs.json
#   sbatch --array=0-49 -t 00:30:00 --cpus-per-task=8 --mem=48G --job-name=square-eval-pi0abs \
#       --output="$HPCWORK/franka-il/runs/logs/%x-%A_%a.out" \
#       jobs/eval_square_policy.sh pi0abs 0 10 configs/square/phase3_pi0_eval_checkpoints.json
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
# Header and group guard only; eval_square_policy.py detects the mode itself and records it.
mode=$(python3 -c 'import json, sys; n = json.load(open(sys.argv[1]))["output_features"]["action"]["shape"]
print({(7,): "delta", (10,): "absolute"}[tuple(n)])' "$ckpt/$folder/config.json")
want=delta; [[ "$GROUP" == dpabs || "$GROUP" == pi0abs ]] && want=absolute
base=() phase=phase2 offline=HF_HUB_OFFLINE=1
if [[ "$GROUP" == pi0abs ]]; then
    base=(--base /data/hf_models/pi0_base) phase=phase3 offline=HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1
fi
[[ "$mode" == "$want" ]] || { echo "$name has $mode actions, group $GROUP expects $want"; exit 1; }
sampler=() run_name="$name"
if [[ -n "${DDIM:-}" && -n "${FLOW:-}" ]]; then echo "DDIM and FLOW are exclusive"; exit 1; fi
if [[ -n "${DDIM:-}" ]]; then sampler=(--ddim "$DDIM") run_name="${name}-ddim${DDIM}"; fi
if [[ -n "${FLOW:-}" ]]; then
    [[ "$GROUP" == pi0abs ]] || { echo "FLOW is for group pi0abs only"; exit 1; }
    sampler=(--flow_steps "$FLOW") run_name="${name}-euler${FLOW}"
fi
horizon=400
if [[ -n "${METHOD:-}" ]]; then
    sampler+=(--method "$METHOD" --delay "$DELAY") run_name="${run_name}-${METHOD}-d${DELAY}" horizon=800
    if [[ -n "${NUT:-}" ]]; then sampler+=(--nut_speed "$NUT") run_name="${run_name}-nut${NUT}"; fi
    if [[ -n "${LIMIT:-}" ]]; then sampler+=(--limited) run_name="${run_name}-limited"; fi
    if [[ -n "${KP:-}" ]]; then sampler+=(--kp "$KP") run_name="${run_name}-kp${KP}"; fi
fi
out="runs/square_eval_${phase}/seed${SEED}/${run_name}/ep$(printf %03d "$FIRST")-${SLURM_ARRAY_JOB_ID}_${TASK}"
mkdir -p "$root/$out"
echo "$phase eval | $run_name @ ${commit:0:8} $folder | $mode actions | seed $SEED episodes $FIRST..$(( FIRST + COUNT - 1 )) | repo $(git rev-parse --short HEAD) | job ${SLURM_ARRAY_JOB_ID}_$TASK on $(hostname)"
apptainer exec --cleanenv \
    --env "OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK,MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src,$offline" \
    --pwd /workspace --bind "$PWD:/workspace:ro,$root:/data" "$sif" \
    python3 jobs/eval_square_policy.py \
    --checkpoint "/data/checkpoints/$name/$folder" "${base[@]}" \
    --dataset /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
    --seed "$SEED" --first "$FIRST" --count "$COUNT" --horizon "$horizon" --n_action_steps 8 \
    --threads "$SLURM_CPUS_PER_TASK" "${sampler[@]}" --provenance "$provenance" --out "/data/$out"
