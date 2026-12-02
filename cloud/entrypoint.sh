#!/usr/bin/env bash
# RunPod pod entrypoint (D11, #29). Downloaded at a pinned commit by the pod's start command
# (cloud/README.md) and run inside the accepted LeRobot image. Every mode ends by uploading its
# report to the Hub and deleting its own pod; a watchdog deletes the pod after FIL_MAX_SECONDS.
#
# Modes (FIL_MODE):
#   probe  CPU pod, no training: records RunPod variables (names only), resources, Hub access,
#          then tests self-deletion. Checks what the docs leave open before any GPU spend.
#   smoke  GPU pod: short ACT and DP runs (step time, data wait, GPU/CPU load), ACT checkpoint
#          upload to the Hub and resume from it, DP and DP+EMA checkpoint file listings.
#
# Environment (set in cloud/*.env.json):
#   FIL_MODE, FIL_REF (repo commit), FIL_HUB_REPO (private model repo for this test),
#   FIL_MAX_SECONDS, HF_TOKEN (RunPod secret); smoke also FIL_WORKERS_ACT, FIL_WORKERS_DP.
# RunPod sets RUNPOD_POD_ID and RUNPOD_API_KEY (pod-scoped) itself.
set -uo pipefail

OUT=/root/fil/out
mkdir -p "$OUT"
exec > >(tee -a "$OUT/entrypoint.log") 2>&1
RAW="https://raw.githubusercontent.com/Hsiang-LinC/franka-imitation-learning/${FIL_REF}"
DATASET=Hsiang-Lin/square-ph-image84
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

delete_pod() {
    # Pod-scoped key from RunPod. REST v2 first (DELETE /v2/pods/{id}, 204 on success; v1 was
    # retired 2026-11-15), GraphQL as fallback; both outcomes are logged.
    python3 - <<'PY'
import json, os, urllib.request
pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
if not (pod and key):
    print("delete_pod: RUNPOD_POD_ID or RUNPOD_API_KEY missing, cannot self-delete", flush=True)
    raise SystemExit(1)
tries = [
    ("rest-v2", urllib.request.Request(f"https://api.runpod.io/v2/pods/{pod}", method="DELETE",
                                    headers={"Authorization": f"Bearer {key}"})),
    ("graphql", urllib.request.Request(
        "https://api.runpod.io/graphql", method="POST",
        data=json.dumps({"query": f'mutation {{ podTerminate(input: {{podId: "{pod}"}}) }}'}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})),
]
for name, req in tries:
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read(300).decode(errors="replace")
            print(f"delete_pod via {name}: HTTP {r.status} {body}", flush=True)
            if r.status < 300 and "error" not in body.lower():
                raise SystemExit(0)
    except urllib.error.HTTPError as e:
        print(f"delete_pod via {name}: HTTP {e.code} {e.read(300).decode(errors='replace')}", flush=True)
    except Exception as e:  # network errors
        print(f"delete_pod via {name}: {type(e).__name__}: {e}", flush=True)
raise SystemExit(1)
PY
}

upload_report() {
    # Everything in $OUT except checkpoints goes to <repo>/runpod/<mode>-<pod id>/.
    python3 - <<'PY' || log "upload_report failed"
import os
from huggingface_hub import HfApi
repo, mode, pod = os.environ["FIL_HUB_REPO"], os.environ["FIL_MODE"], os.environ.get("RUNPOD_POD_ID", "nopod")
api = HfApi()
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path="/root/fil/out", repo_id=repo, repo_type="model",
                  path_in_repo=f"runpod/{mode}-{pod}", ignore_patterns=["runs/**"],
                  commit_message=f"runpod {mode} report {pod}")
print(f"report uploaded to {repo}/runpod/{mode}-{pod}", flush=True)
PY
}

finish() {
    local code=$?
    log "finishing (exit code $code)"
    [[ -n "${MON_PIDS:-}" ]] && kill $MON_PIDS 2>/dev/null
    upload_report
    delete_pod || { log "self-delete failed; sleeping so the pod can be inspected and deleted by hand"; sleep infinity; }
}
trap finish EXIT
# Hard stop: delete the pod after FIL_MAX_SECONDS even if a step hangs.
( sleep "${FIL_MAX_SECONDS:?}"; log "watchdog: ${FIL_MAX_SECONDS}s reached"; upload_report; delete_pod ) &

report_env() {
    log "mode $FIL_MODE | repo ref $FIL_REF | pod ${RUNPOD_POD_ID:-?}"
    python3 - <<'PY' > "$OUT/env.json"
import json, os, platform, shutil, subprocess
import psutil
def run(*c):
    try: return subprocess.run(c, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return f"{type(e).__name__}: {e}"
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
print(json.dumps({
    "runpod_variables_set": sorted(k for k in os.environ if k.startswith("RUNPOD_")),  # names only
    "hf_token_set": bool(os.environ.get("HF_TOKEN")),
    "cpu_model": cpu, "cpus_visible": os.cpu_count(), "cpus_allowed": len(os.sched_getaffinity(0)),
    "cgroup_cpu_max": run("cat", "/sys/fs/cgroup/cpu.max"),
    "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1),
    "cgroup_memory_max": run("cat", "/sys/fs/cgroup/memory.max"),
    "disk_root_free_gb": round(shutil.disk_usage("/").free / 1e9, 1),
    "gpu": run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader") if shutil.which("nvidia-smi") else None,
    "python": platform.python_version(),
}, indent=1))
PY
    cat "$OUT/env.json"
    python3 -c "from huggingface_hub import whoami; print('hub user:', whoami()['name'])" || log "hub login failed"
}

monitor() {
    # GPU and CPU load every 10 s, as CSV.
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 10 > "$OUT/gpu.csv" &
        MON_PIDS="$!"
    fi
    python3 -c "
import psutil, time, sys
print('t,cpu_percent,ram_used_gb', flush=True)
while True:
    c = psutil.cpu_percent(interval=10); print(f'{time.time():.0f},{c},{psutil.virtual_memory().used/1e9:.2f}', flush=True)
" > "$OUT/cpu.csv" &
    MON_PIDS="${MON_PIDS:-} $!"
}

train() {  # train <name> <args...> ; log in $OUT/<name>.log, exit code recorded
    local name=$1; shift
    log "train $name: lerobot-train $*"
    lerobot-train "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    echo "$name $rc" >> "$OUT/exit_codes.txt"
    log "train $name exit $rc"
}

list_checkpoint() {  # list_checkpoint <name> <run dir>
    find "$2/checkpoints" -type f -printf '%s %P\n' 2>/dev/null | sort -k2 > "$OUT/$1_checkpoint_files.txt"
    du -sb "$2"/checkpoints/* 2>/dev/null >> "$OUT/$1_checkpoint_files.txt"
}

case "$FIL_MODE" in
probe)
    report_env
    ;;
smoke)
    report_env
    monitor
    python3 -c "import urllib.request; urllib.request.urlretrieve('$RAW/results/lerobot_dataset_manifest.json', '/root/fil/manifest.json')"
    TRAIN=$(python3 -c "import json; print(json.dumps(json.load(open('/root/fil/manifest.json'))['splits']['train']))")
    R=/root/fil/out/runs
    COMMON=(--policy.device=cuda --policy.push_to_hub=false "--dataset.repo_id=$DATASET" --dataset.revision=train
            "--dataset.episodes=$TRAIN" --log_freq=25 --seed=1000)
    # ACT: Hub checkpoints at 100 and 150, then resume from the Hub to 200.
    train act --policy.type=act --policy.chunk_size=40 --policy.n_action_steps=8 --batch_size=8 \
        --steps=150 --save_freq=100 --num_workers="$FIL_WORKERS_ACT" "${COMMON[@]}" \
        --save_checkpoint_to_hub=true "--policy.repo_id=$FIL_HUB_REPO" --policy.private=true \
        --output_dir=$R/act --job_name=act
    list_checkpoint act $R/act
    train act_resume_hub "--config_path=$FIL_HUB_REPO" --resume=true --steps=200 \
        --save_checkpoint_to_hub=false --output_dir=$R/act_resume_hub
    # DP and DP+EMA: local checkpoints only (3.3 GB and 5.6 GB), to list their files.
    train dp --policy.type=diffusion --policy.horizon=16 --policy.n_action_steps=8 --policy.n_obs_steps=2 \
        --batch_size=64 --steps=150 --save_freq=150 --num_workers="$FIL_WORKERS_DP" "${COMMON[@]}" \
        --output_dir=$R/dp --job_name=dp
    list_checkpoint dp $R/dp
    train dp_ema --policy.type=diffusion --policy.horizon=16 --policy.n_action_steps=8 --policy.n_obs_steps=2 \
        --batch_size=64 --steps=50 --save_freq=50 --num_workers="$FIL_WORKERS_DP" --ema.type=warmup "${COMMON[@]}" \
        --output_dir=$R/dp_ema --job_name=dp_ema
    list_checkpoint dp_ema $R/dp_ema
    df -h / > "$OUT/disk_after.txt"
    ;;
*)
    log "unknown FIL_MODE '$FIL_MODE'"
    exit 2
    ;;
esac
log "done"
