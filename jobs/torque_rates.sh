#!/usr/bin/env bash
# Torque change per target, step vs interpolated (jobs/torque_rates.py). One array task per setting.
#   sbatch --array=0-3 --output="$HPCWORK/franka-il/runs/logs/%x-%A_%a.out" jobs/torque_rates.sh
#SBATCH --job-name=torque-rates
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
settings=("async 0" "sync 8" "async 8" "rtc 8")
read -r method delay <<< "${settings[$SLURM_ARRAY_TASK_ID]}"
root="$HPCWORK/franka-il"
mkdir -p "$root/runs/torque_rates"
pids=()
for first in $(seq 0 5 45); do
    apptainer exec --cleanenv --env "OMP_NUM_THREADS=1,MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,PYTHONPATH=/workspace/src" \
        --pwd /workspace --bind "$PWD:/workspace:ro,$root:/data" "$root/images/lerobot-square_c15771e77b63.sif" \
        python3 jobs/torque_rates.py /data/data/robomimic_v15/square/ph/low_dim_v15.hdf5 \
        /data/runs/square_eval_phase3/seed0 "$method" "$delay" "$first" "${COUNT:-5}" \
        "/data/runs/torque_rates/$method-d$delay-$(printf %02d "$first").csv" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo done
