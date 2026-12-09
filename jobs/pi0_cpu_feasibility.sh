#!/usr/bin/env bash
# CPU feasibility of pretrained pi0 / pi05 (LeRobot 0.7.0): load time, parameter count, peak RSS and
# action-chunk inference time at batch 1 per thread count and dtype, plus the projected cost of a
# 100-episode Square evaluation on CLAIX. Writes results/pi0_cpu_feasibility.json (small, committed as evidence).
#
# Prerequisite (copy node, not login node; docs/COMPUTE.md): snapshots in $HPCWORK/franka-il/hf_models
#   hf download lerobot/pi0_base  --revision 6e245399ad403ccf02b8112b73cfdc2633068f38 --local-dir pi0_base
#   hf download lerobot/pi05_base --revision 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 --local-dir pi05_base
# Args: [CASES]  space-separated POLICY:DTYPE list (default: pi0 and pi05, float32 and bfloat16).
# Submit from the repo root:
#   sbatch --output="$HPCWORK/franka-il/runs/logs/%x-%j.out" jobs/pi0_cpu_feasibility.sh
#SBATCH --job-name=pi0-cpu-feasibility
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail

SIF="$HPCWORK/franka-il/images/lerobot-square_c15771e77b63.sif"
CASES="${1:-pi0:float32 pi0:bfloat16 pi05:float32 pi05:bfloat16}"
PARTS="runs/pi0_feasibility/${SLURM_JOB_ID:-local}"   # under /data
mkdir -p "$HPCWORK/franka-il/$PARTS"
REVS='{"lerobot/pi0_base":"6e245399ad403ccf02b8112b73cfdc2633068f38","lerobot/pi05_base":"22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"}'
echo "job ${SLURM_JOB_ID:-local} | $(lscpu | sed -n 's/^Model name: *//p') | repo $(git rev-parse --short HEAD) | image $(basename "$SIF")"
run() {
    apptainer exec --cleanenv \
        --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}",HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 \
        --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data" "$SIF" \
        python jobs/pi0_cpu_feasibility.py "$@"
}
parts=()
for c in $CASES; do
    out="/data/$PARTS/${c/:/_}.json"
    echo "== $c"
    run --case "$c" --ckpt_root /data/hf_models --threads 8,16 --out "$out" || echo "case $c failed"
    parts+=("$out")
done
run --combine "${parts[@]}" --revisions "$REVS" --out results/pi0_cpu_feasibility.json
