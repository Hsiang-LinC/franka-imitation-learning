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
#   act    GPU pod: three concurrent ACT runs with private Hub checkpoints.
#   dp     GPU pod: one Diffusion Policy run (official Square image settings, EMA) with private
#          Hub checkpoints.
#   pi0smoke  GPU pod (A40): pi0_base + LoRA with configs/square/pi0_lora.args (D16): gated
#          tokenizer access, 250 steps with one Hub checkpoint at 250 (about 5 GB: adapter with the
#          fully trained vision tower plus optimizer state), resume from the Hub to 300; step time
#          and GPU memory for the full-run budget.
#   pi0timing  GPU pod (A40): step time of pi0_base + LoRA (same args, batch 32) for three
#          configurations of 20 steps each, no checkpoints: base, A (+ bf16 autocast via
#          --accelerator.mixed_precision=bf16), AB (A + --policy.empty_cameras=0). Writes
#          timing_summary.json after each configuration; training lines also go to stdout.
#          FIL_TIMING_SETTINGS selects settings (default "base A AB"); ABE = AB with LoRA on the
#          action expert only (vision tower and PaliGemma frozen).
#   pi0train  GPU pod (A40): production pi0_base + LoRA run (D16): configs/square/pi0_lora.args on
#          the absolute dataset, 6k steps, adapter checkpoints every 1k uploaded to FIL_PI0_REPO
#          as they appear, optimizer state for the last step only, held-out loss every 500 steps,
#          live Trackio snapshots to FIL_TRACKIO_BUCKET.
#   pi0latency  GPU pod (RTX 4090): Part A of the D16 latency card. Fetches this repo at FIL_REF,
#          pi0_base at its pinned revision, the evaluated adapter (pi0abs-006000, SHA-256 checked
#          against configs/square/phase3_pi0_eval_checkpoints.json) and the Square low_dim_v15.hdf5
#          (env metadata only, pinned revision), installs gcc for torch.compile (the image has none)
#          and checks compile on a tiny function, then runs jobs/pi0_latency.py offline: eager,
#          LoRA merged, merged + torch.compile, each at 10/5/1 Euler steps. Writes latency.json.
#
# Environment (set in cloud/*.env.json):
#   FIL_MODE, FIL_REF (repo commit), FIL_HUB_REPO (private report repo),
#   FIL_MAX_SECONDS, HF_TOKEN (RunPod secret); smoke also FIL_WORKERS_ACT, FIL_WORKERS_DP.
#   act also FIL_WORKERS_ACT, FIL_ACT_REPO_PREFIX, FIL_TRACKIO_BUCKET (private HF Bucket for
#   live Trackio snapshots) and optionally FIL_SYNC_SECONDS (snapshot interval, default 60).
#   dp also FIL_WORKERS_DP, FIL_DP_REPO (private checkpoint repo), FIL_TRACKIO_BUCKET and
#   optionally FIL_SYNC_SECONDS.
#   Optional for smoke, act and dp: FIL_DATASET (dataset repo, default Hsiang-Lin/square-ph-image84)
#   and FIL_DATASET_MANIFEST (manifest path in this repo at FIL_REF, default
#   results/lerobot_dataset_manifest.json); act and dp require the manifest's repo_id to equal
#   FIL_DATASET. dp_abs.env.json selects the absolute-action dataset (D15).
# RunPod sets RUNPOD_POD_ID and RUNPOD_API_KEY (pod-scoped) itself.
set -uo pipefail

OUT=/root/fil/out
TRACKIO_LIVE=/root/fil/trackio  # live Trackio data of all runs of the pod; consistent snapshots go to $OUT/trackio
SYNC_PIDFILE=/root/fil/trackio_sync.pid
# Latest snapshot only, one prefix per pod (act and dp modes).
TRACKIO_DEST=${FIL_TRACKIO_BUCKET:+hf://buckets/$FIL_TRACKIO_BUCKET/runs/${RUNPOD_POD_ID:-nopod}/trackio}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/entrypoint.log") 2>&1
RAW="https://raw.githubusercontent.com/Hsiang-LinC/franka-imitation-learning/${FIL_REF}"
DATASET=${FIL_DATASET:-Hsiang-Lin/square-ph-image84}
DATASET_MANIFEST=${FIL_DATASET_MANIFEST:-results/lerobot_dataset_manifest.json}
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
    timeout 120 python3 - <<'PY'
import os
from huggingface_hub import HfApi
repo, mode, pod = os.environ["FIL_HUB_REPO"], os.environ["FIL_MODE"], os.environ.get("RUNPOD_POD_ID", "nopod")
api = HfApi()
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
if not api.model_info(repo).private:
    raise SystemExit(f"Report destination must be private: {repo}")
api.upload_folder(folder_path="/root/fil/out", repo_id=repo, repo_type="model",
                  path_in_repo=f"runpod/{mode}-{pod}", ignore_patterns=["runs/**"],
                  commit_message=f"runpod {mode} report {pod}")
print(f"report uploaded to {repo}/runpod/{mode}-{pod}", flush=True)
PY
}

snapshot_trackio() {  # snapshot_trackio <live dir> <snapshot dir>
    # SQLite backup API: a consistent copy of each WAL-mode database while trainers write to it,
    # converted to a single file and replaced atomically, so a sync never sees a partial file.
    timeout 60 python3 - "$1" "$2" <<'PY'
import os, sqlite3, sys
from pathlib import Path

live, snapshots = map(Path, sys.argv[1:])
databases = sorted(live.glob("*.db"))
if not databases:
    raise SystemExit(f"no Trackio database in {live} yet")
snapshots.mkdir(parents=True, exist_ok=True)
for database in databases:
    tmp = snapshots.parent / f".{snapshots.name}-{database.name}.{os.getpid()}.tmp"
    source = sqlite3.connect(database, timeout=30)
    target = sqlite3.connect(tmp)
    try:
        source.backup(target)
        target.execute("PRAGMA journal_mode=DELETE")
        check = target.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        target.close()
        source.close()
    if check != "ok":
        tmp.unlink()
        raise SystemExit(f"snapshot of {database.name} failed quick_check: {check}")
    os.replace(tmp, snapshots / database.name)
PY
}

sync_trackio() {  # snapshot, then sync the snapshot dir to the bucket; output in trackio_sync.log
    {
        log "trackio sync"
        snapshot_trackio "$TRACKIO_LIVE" "$OUT/trackio" &&
            timeout 90 hf buckets sync "$OUT/trackio" "$TRACKIO_DEST"
    } >> "$OUT/trackio_sync.log" 2>&1
}

start_trackio_sync() {
    # Background loop; a failed sync is logged and never stops training. TERM ends the loop
    # after the current sync, so a late sync cannot overwrite the final one.
    (
        trap 'exit 0' TERM
        echo "$BASHPID" > "$SYNC_PIDFILE"
        while true; do
            sleep "${FIL_SYNC_SECONDS:-60}" &
            wait $!
            sync_trackio || log "trackio sync failed, training continues (see trackio_sync.log)"
        done
    ) &
}

stop_trackio_sync() {
    local pid
    pid=$(cat "$SYNC_PIDFILE" 2>/dev/null) || return 0
    kill "$pid" 2>/dev/null || return 0
    for _ in $(seq 150); do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 1
    done
    log "trackio sync loop did not stop"
}

final_trackio_sync() {
    # Last snapshot and sync; records the bucket path and snapshot checksums for the report.
    [[ "$FIL_MODE" =~ ^(act|dp|pi0train)$ && -n "${TRACKIO_DEST:-}" ]] || return 0
    stop_trackio_sync
    local status=synced
    sync_trackio || { status=failed; log "final trackio sync failed (see trackio_sync.log)"; }
    log "final trackio sync: $status"
    python3 - "$OUT/trackio" "$TRACKIO_DEST" "$status" > "$OUT/trackio_sync.json" <<'PY'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

snapshots, destination, status = sys.argv[1:]
files = []
for path in sorted(Path(snapshots).glob("*.db")):
    with path.open("rb") as file:
        files.append(dict(file=path.name, bytes=path.stat().st_size,
                          sha256=hashlib.file_digest(file, "sha256").hexdigest()))
print(json.dumps(dict(bucket_path=destination, final_sync=status, snapshots=files,
                      recorded_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")), indent=2))
PY
}

preflight_trackio_bucket() {  # fail fast if the token cannot write to the bucket
    local probe=/root/fil/trackio_preflight.txt
    date -u +%FT%TZ > "$probe"
    timeout 60 hf buckets cp "$probe" "${TRACKIO_DEST%/trackio}/preflight.txt" >> "$OUT/trackio_sync.log" 2>&1
}

setup_trackio() {  # bucket preflight, then local-only Trackio in $TRACKIO_LIVE for the trainers
    [[ -n "$TRACKIO_DEST" ]] || { log "FIL_TRACKIO_BUCKET is required"; return 1; }
    preflight_trackio_bucket || { log "cannot write to $TRACKIO_DEST (see trackio_sync.log)"; return 1; }
    log "trackio snapshots every ${FIL_SYNC_SECONDS:-60}s to $TRACKIO_DEST"
    unset TRACKIO_SPACE_ID TRACKIO_SERVER_URL
    export TRACKIO_DIR=$TRACKIO_LIVE
    mkdir -p "$TRACKIO_DIR"
}

check_gpu() {  # check_gpu [name substring], default RTX 4090
    python3 - "${1:-RTX 4090}" <<'PY'
import sys
import torch

if torch.cuda.device_count() != 1 or sys.argv[1] not in torch.cuda.get_device_name(0):
    raise SystemExit(f"Expected one visible {sys.argv[1]}")
PY
}

report_env() {
    log "mode $FIL_MODE | repo ref $FIL_REF | pod ${RUNPOD_POD_ID:-?} | dataset $DATASET ($DATASET_MANIFEST)"
    python3 - <<'PY' > "$OUT/env.json"
import json, os, platform, shutil, subprocess
from importlib.metadata import version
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
    "lerobot": version("lerobot"),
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
    if (( $# )); then
        python3 - "$@" > "$OUT/cpu.csv" <<'PY' &
import sys, time
import psutil

roots = dict(zip(sys.argv[1::2], map(int, sys.argv[2::2])))
previous = {}
print("t,run,processes,cpu_percent,rss_sum_gib", flush=True)
while roots:
    now = time.monotonic()
    for name, pid in list(roots.items()):
        try:
            root = psutil.Process(pid)
            processes = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            del roots[name]
            continue
        sample = {}
        rss = 0
        for process in processes:
            try:
                times = process.cpu_times()
                rss += process.memory_info().rss
                sample[(process.pid, process.create_time())] = times.user + times.system
            except psutil.NoSuchProcess:
                continue
        cpu = ""
        if name in previous:
            then, old = previous[name]
            usage = sum(total - old[key] for key, total in sample.items() if key in old)
            cpu = f"{100 * usage / (now - then):.1f}"
        print(f"{time.time():.0f},{name},{len(sample)},{cpu},{rss / 2**30:.3f}", flush=True)
        previous[name] = now, sample
    if roots:
        time.sleep(10)
PY
    else
        python3 -c "
import psutil, time, sys
print('t,cpu_percent,ram_used_gb', flush=True)
while True:
    c = psutil.cpu_percent(interval=10); print(f'{time.time():.0f},{c},{psutil.virtual_memory().used/1e9:.2f}', flush=True)
" > "$OUT/cpu.csv" &
    fi
    MON_PIDS="${MON_PIDS:-} $!"
}

train() {  # train <name> <args...> ; log in $OUT/<name>.log, exit code recorded
    local name=$1; shift
    log "train $name: lerobot-train $*"
    lerobot-train "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    echo "$name $rc" >> "$OUT/exit_codes.txt"
    log "train $name exit $rc"
    return "$rc"
}

train_live() {  # like train, but also prints progress, errors and metric lines to stdout
    # The full log goes to $OUT/<name>.log; stdout gets one line per tqdm/log segment (\r splits),
    # filtered to step metrics, setup milestones and errors, so `watch_pod.sh logs <id> steps`
    # shows them live.
    local name=$1; shift
    log "train $name: lerobot-train $*"
    lerobot-train "$@" 2>&1 | tee "$OUT/$name.log" | python3 -u -c '
import io, re, sys
keep = re.compile(r"step:[0-9.]+[KMBT]? |^ERROR|^\w*(Error|Exception)\b|out of memory|Killed|"
                  r"Creating (dataset|policy)|num_learnable_params|mixed_precision")
noise = re.compile(r"libtorchcodec|libnpp|torchcodec")
for line in io.TextIOWrapper(sys.stdin.buffer, errors="replace", newline=None):
    line = line.strip()
    line = line[line.find("INFO "):] if line.find("INFO ") > 0 else line  # drop a tqdm prefix
    if keep.search(line) and not noise.search(line):
        print(f"[{sys.argv[1]}] {line[:400]}", flush=True)
' "$name"
    local rc=${PIPESTATUS[0]}
    echo "$name $rc" >> "$OUT/exit_codes.txt"
    log "train $name exit $rc"
    return "$rc"
}

summarize_timing() {  # summarize_timing <name>... ; per-run step metrics into $OUT/timing_summary.json
    python3 - "$OUT" "$@" > "$OUT/timing_summary.json" <<'PY'
import json, re, statistics, sys
from datetime import datetime, timezone
from pathlib import Path

out, names = Path(sys.argv[1]), sys.argv[2:]
codes = dict(l.split() for l in (out / "exit_codes.txt").read_text().splitlines() if l.strip()) \
    if (out / "exit_codes.txt").exists() else {}
windows = {}
for l in (out / "timing_windows.txt").read_text().splitlines() if (out / "timing_windows.txt").exists() else []:
    name, start, end = l.split()
    windows[name] = (int(start), int(end))
gpu = []  # (epoch, util %, MiB)
for l in (out / "gpu.csv").read_text().splitlines()[1:] if (out / "gpu.csv").exists() else []:
    try:
        t, util, mem, _ = (x.strip() for x in l.split(","))
        stamp = datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        gpu.append((stamp, float(util.split()[0]), float(mem.split()[0])))
    except ValueError:
        continue
pattern = re.compile(r"step:(\d+) .*?loss:(\S+) .*?data_s:([\d.]+) .*?updt_s:([\d.]+) .*?step_s:([\d.]+)"
                     r"(?: .*?mem_gb:([\d.]+))?")
med = lambda xs: round(statistics.median(xs), 3) if xs else None
summary = {}
for name in names:
    log = out / f"{name}.log"
    text = log.read_text(errors="replace").replace("\r", "\n") if log.exists() else ""
    steps = {}
    for m in pattern.finditer(text):
        steps[int(m[1])] = dict(loss=m[2], data_s=float(m[3]), update_s=float(m[4]), step_s=float(m[5]),
                                mem_gb=float(m[6]) if m[6] else None)
    late = [s for k, s in sorted(steps.items()) if 6 <= k <= 20]
    window = windows.get(name)
    gpu_in = [g for g in gpu if window and window[0] <= g[0] <= window[1]]
    summary[name] = dict(
        exit_code=int(codes[name]) if name in codes else None,
        steps_logged=len(steps), last_step=max(steps, default=None),
        median_update_s_6_20=med([s["update_s"] for s in late]),
        median_step_s_6_20=med([s["step_s"] for s in late]),
        median_data_s_6_20=med([s["data_s"] for s in late]),
        max_data_s_6_20=max((s["data_s"] for s in late), default=None),
        first_step_s=steps.get(1, {}).get("step_s"),
        peak_mem_gb_allocated=max((s["mem_gb"] for s in steps.values() if s["mem_gb"]), default=None),
        peak_gpu_mem_mib_nvidia_smi=max((g[2] for g in gpu_in), default=None),
        median_gpu_util_pct=med([g[1] for g in gpu_in if g[1] > 0]),
        losses=[steps[k]["loss"] for k in sorted(steps)],
        non_finite_loss=any(s["loss"].lower() in ("nan", "inf", "-inf") for s in steps.values()),
        mixed_precision=(re.findall(r"'mixed_precision': '(\w+)'", text) or [None])[0],
        empty_cameras=(re.findall(r"'empty_cameras': (\d+)", text) or [None])[0],
        wall_s=window[1] - window[0] if window else None,
    )
print(json.dumps(summary, indent=2))
PY
}

list_checkpoint() {  # list_checkpoint <name> <run dir>
    find "$2/checkpoints" -type f -printf '%s %P\n' 2>/dev/null | sort -k2 > "$OUT/$1_checkpoint_files.txt"
    du -sb "$2"/checkpoints/* 2>/dev/null >> "$OUT/$1_checkpoint_files.txt"
}

prepare_training() {  # prepare_training <checkpoint repo>...; prints dataset repo, revision, episodes
    timeout 120 python3 - "$RAW" "$OUT" "$DATASET" "$DATASET_MANIFEST" "$@" <<'PY'
import json, os, re, sys
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import HfApi

raw, out, dataset, manifest_path, *model_repos = sys.argv[1:]
api = HfApi()
with urlopen(f"{raw}/{manifest_path}", timeout=30) as response:
    manifest = json.load(response)
repo = manifest["repo_id"]
if repo != dataset:
    raise SystemExit(f"Manifest {manifest_path} is for {repo}, not FIL_DATASET={dataset}")
revision = manifest["revisions"]["train"]["commit"]
episodes = manifest["splits"]["train"]
if not re.fullmatch(r"[0-9a-f]{40}", revision):
    raise SystemExit("Training revision must be pinned by commit")
if len(episodes) != 180 or len(set(episodes)) != 180 or set(episodes) & set(manifest["splits"]["valid"]):
    raise SystemExit("Expected 180 distinct training episodes disjoint from validation")
if not api.dataset_info(repo, revision=revision, timeout=30).private:
    raise SystemExit(f"Training dataset must be private: {repo}")
for model in [os.environ["FIL_HUB_REPO"], *model_repos]:
    if not api.model_info(model, timeout=30).private:
        raise SystemExit(f"Model destination must be private: {model}")
for model in model_repos:
    files = api.list_repo_files(model, repo_type="model")
    tags = api.list_repo_refs(model, repo_type="model").tags
    if any(path.startswith("checkpoints/") for path in files) or any(tag.name.isdecimal() for tag in tags):
        raise SystemExit(f"Checkpoint destination already contains a run: {model}")
Path(out, "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(repo)
print(revision)
print(json.dumps(episodes, separators=(",", ":")))
PY
}

verify_checkpoints() {  # verify_checkpoints <repo> <local checkpoint dir> <save freq> <steps> [extra files]
    # Each step tag must hold the weights and resume files; weights SHA-256 from the local copy.
    timeout 120 python3 - "$@" <<'PY'
import hashlib, json, sys
from pathlib import Path

from huggingface_hub import HfApi

repo, checkpoint_dir, every, last, *extra = sys.argv[1:]
api = HfApi()
tags = {tag.name: tag.target_commit for tag in api.list_repo_refs(repo, repo_type="model").tags}
records = []
required = ("pretrained_model/model.safetensors", "pretrained_model/train_config.json",
            "training_state/training_step.json", "training_state/rng_state.safetensors",
            "training_state/optimizer_state.safetensors", *extra)
weights = [path for path in required if path.endswith("/model.safetensors")]
for step in range(int(every), int(last) + 1, int(every)):
    tag = f"{step:06d}"
    if tag not in tags:
        raise SystemExit(f"Missing checkpoint tag {repo}@{tag}")
    files = set(api.list_repo_files(repo, repo_type="model", revision=tags[tag]))
    missing = {f"checkpoints/{tag}/{path}" for path in required} - files
    if missing:
        raise SystemExit(f"Incomplete checkpoint {repo}@{tag}: {sorted(missing)}")
    sha256 = {}
    for path in weights:
        with Path(checkpoint_dir, tag, path).open("rb") as file:
            sha256[path] = hashlib.file_digest(file, "sha256").hexdigest()
    records.append(dict(step=step, tag=tag, commit=tags[tag], weights_sha256=sha256))
print(json.dumps(dict(repo=repo, checkpoints=records), indent=2))
PY
}

finish() {
    local code=$?
    log "finishing (exit code $code)"
    [[ -n "${MON_PIDS:-}" ]] && kill $MON_PIDS 2>/dev/null
    final_trackio_sync
    upload_report || log "upload_report failed"
    if delete_pod; then
        kill "$WATCHDOG_PID" 2>/dev/null || true
    else
        log "self-delete failed; sleeping so the pod can be inspected and deleted by hand"
        sleep infinity
    fi
}
# Hard stop: after FIL_MAX_SECONDS, flush Trackio and the report (each step time-limited), then
# delete the pod even if a step hangs.
: "${FIL_MAX_SECONDS:?}"
(
    sleep "$FIL_MAX_SECONDS" &
    timer=$!
    trap 'kill "$timer" 2>/dev/null; exit 0' TERM
    wait "$timer" || exit
    log "watchdog: ${FIL_MAX_SECONDS}s reached"
    final_trackio_sync
    upload_report || log "upload_report failed"
    delete_pod
) &
WATCHDOG_PID=$!
trap finish EXIT

case "$FIL_MODE" in
probe)
    report_env
    ;;
smoke)
    report_env
    monitor
    python3 -c "import urllib.request; urllib.request.urlretrieve('$RAW/$DATASET_MANIFEST', '/root/fil/manifest.json')"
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
act)
    report_env
    check_gpu || exit 1
    CHUNKS=(8 20 40)
    REPOS=()
    for chunk in "${CHUNKS[@]}"; do
        REPOS+=("$(printf '%s-c%02d' "${FIL_ACT_REPO_PREFIX:?}" "$chunk")")
    done
    MANIFEST_ARGS=$(prepare_training "${REPOS[@]}") || exit 1
    mapfile -t DATA_ARGS <<< "$MANIFEST_ARGS"
    # One shared local Trackio database overlays the three runs; the sidecar syncs snapshots.
    setup_trackio || exit 1
    COMMON=(--policy.type=act --policy.device=cuda --policy.n_action_steps=8 --policy.kl_weight=10
            --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5
            --policy.push_to_hub=false --policy.private=true --save_checkpoint_to_hub=true
            "--dataset.repo_id=${DATA_ARGS[0]}" "--dataset.revision=${DATA_ARGS[1]}"
            "--dataset.episodes=${DATA_ARGS[2]}" --seed=0 --batch_size=8 --steps=100000
            --save_freq=20000 --env_eval_freq=0 "--num_workers=${FIL_WORKERS_ACT:?}"
            --trackio.enable=true --trackio.project=franka-square-act --trackio.disable_artifact=true)
    JOB_PIDS=()
    CPU_TARGETS=()
    for index in "${!CHUNKS[@]}"; do
        chunk=${CHUNKS[$index]}
        name=$(printf 'act-c%02d' "$chunk")
        train "$name" "${COMMON[@]}" \
            "--policy.chunk_size=$chunk" "--policy.repo_id=${REPOS[$index]}" \
            "--output_dir=$OUT/runs/$name" "--job_name=$name" &
        JOB_PIDS+=("$!")
        CPU_TARGETS+=("$name" "$!")
    done
    monitor "${CPU_TARGETS[@]}"
    start_trackio_sync
    failed=0
    for index in "${!CHUNKS[@]}"; do
        name=$(printf 'act-c%02d' "${CHUNKS[$index]}")
        if wait "${JOB_PIDS[$index]}"; then
            verify_checkpoints "${REPOS[$index]}" "$OUT/runs/$name/checkpoints" 20000 100000 \
                > "$OUT/${name}_checkpoints.json" || { log "$name checkpoint verification failed"; failed=1; }
        else
            failed=1
        fi
        list_checkpoint "$name" "$OUT/runs/$name"
    done
    df -h / > "$OUT/disk_after.txt"
    (( failed == 0 )) || exit 1
    ;;
dp)
    # Official Square image config (diffusion_policy_cnn, square_ph; D14, cloud/README.md table),
    # every value set explicitly so a LeRobot default change cannot alter the run.
    report_env
    check_gpu || exit 1
    MANIFEST_ARGS=$(prepare_training "${FIL_DP_REPO:?}") || exit 1
    mapfile -t DATA_ARGS <<< "$MANIFEST_ARGS"
    setup_trackio || exit 1
    DP_ARGS=(--policy.type=diffusion --policy.device=cuda
             --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8
             --policy.vision_backbone=resnet18 --policy.pretrained_backbone_weights=null
             --policy.use_group_norm=true --policy.use_separate_rgb_encoder_per_camera=true
             --policy.spatial_softmax_num_keypoints=32
             "--policy.crop_shape=[76,76]" --policy.crop_is_random=true
             "--policy.down_dims=[512,1024,2048]" --policy.kernel_size=5 --policy.n_groups=8
             --policy.diffusion_step_embed_dim=128 --policy.use_film_scale_modulation=true
             --policy.noise_scheduler_type=DDPM --policy.num_train_timesteps=100
             --policy.num_inference_steps=100 --policy.beta_schedule=squaredcos_cap_v2
             --policy.beta_start=0.0001 --policy.beta_end=0.02 --policy.prediction_type=epsilon
             --policy.clip_sample=true --policy.clip_sample_range=1.0
             # Not the policy preset: it builds torch Adam (not AdamW) and clips gradients at norm 10.
             --use_policy_training_preset=false --optimizer.type=adamw --optimizer.lr=1e-4
             "--optimizer.betas=[0.95,0.999]" --optimizer.eps=1e-8 --optimizer.weight_decay=1e-6
             --optimizer.grad_clip_norm=0
             # Official cosine spans 8000 epochs (~3.6M updates): >= 0.99 of the peak up to 200k.
             --scheduler.type=diffuser --scheduler.name=constant_with_warmup --scheduler.num_warmup_steps=500
             --ema.type=warmup --ema.inv_gamma=1.0 --ema.power=0.75 --ema.min_decay=0.0
             --ema.max_decay=0.9999 --ema.update_after_step=0
             --policy.push_to_hub=false --policy.private=true --save_checkpoint_to_hub=true
             "--policy.repo_id=$FIL_DP_REPO"
             "--dataset.repo_id=${DATA_ARGS[0]}" "--dataset.revision=${DATA_ARGS[1]}"
             "--dataset.episodes=${DATA_ARGS[2]}" --seed=0 --batch_size=64 --steps=200000
             --save_freq=40000 --env_eval_freq=0 "--num_workers=${FIL_WORKERS_DP:?}"
             --trackio.enable=true --trackio.project=franka-square-dp --trackio.disable_artifact=true
             "--output_dir=$OUT/runs/dp" --job_name=dp)
    train dp "${DP_ARGS[@]}" &
    JOB_PID=$!
    monitor dp "$JOB_PID"
    start_trackio_sync
    failed=0
    if wait "$JOB_PID"; then
        verify_checkpoints "$FIL_DP_REPO" "$OUT/runs/dp/checkpoints" 40000 200000 \
            pretrained_model_ema/model.safetensors training_state/ema_state.safetensors \
            > "$OUT/dp_checkpoints.json" || { log "dp checkpoint verification failed"; failed=1; }
    else
        failed=1
    fi
    list_checkpoint dp "$OUT/runs/dp"
    df -h / > "$OUT/disk_after.txt"
    (( failed == 0 )) || exit 1
    ;;
pi0smoke)
    report_env
    check_gpu "${FIL_GPU_NAME:-A40}" || exit 1
    monitor
    # The PaliGemma tokenizer is gated: fail here, before the 14 GB base download.
    timeout 300 python3 -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('google/paligemma-3b-pt-224'); print('tokenizer ok:', type(t).__name__, len(t))" \
        || { log "gated tokenizer not readable with HF_TOKEN"; exit 1; }
    MANIFEST_ARGS=$(prepare_training) || exit 1
    mapfile -t DATA_ARGS <<< "$MANIFEST_ARGS"
    timeout 60 python3 -c "import urllib.request; urllib.request.urlretrieve('$RAW/configs/square/pi0_lora.args', '/root/fil/pi0_lora.args')" || exit 1
    mapfile -t PI0_ARGS < <(grep -v -e '^#' -e '^[[:space:]]*$' /root/fil/pi0_lora.args)
    cp /root/fil/pi0_lora.args "$OUT/"
    R=$OUT/runs
    # Tag 000250 does not collide with the ACT smoke's 000100/000150 in the same repo and is its
    # latest checkpoint, so the resume picks it up. One checkpoint only: Hub quota (D11).
    train pi0 "${PI0_ARGS[@]}" --policy.device=cuda --policy.pretrained_path=lerobot/pi0_base \
        --policy.pretrained_revision=6e245399ad403ccf02b8112b73cfdc2633068f38 \
        --policy.push_to_hub=false --policy.private=true --save_checkpoint_to_hub=true \
        "--policy.repo_id=$FIL_HUB_REPO" \
        "--dataset.repo_id=${DATA_ARGS[0]}" "--dataset.revision=${DATA_ARGS[1]}" "--dataset.episodes=${DATA_ARGS[2]}" \
        --batch_size=32 --steps=250 --save_freq=250 --log_freq=10 --env_eval_freq=0 \
        "--num_workers=${FIL_WORKERS_PI0:-4}" --output_dir=$R/pi0 --job_name=pi0 || exit 1
    list_checkpoint pi0 $R/pi0
    train pi0_resume_hub "--config_path=$FIL_HUB_REPO" --resume=true --steps=300 \
        --save_checkpoint_to_hub=false --output_dir=$R/pi0_resume_hub
    list_checkpoint pi0_resume_hub $R/pi0_resume_hub
    df -h / > "$OUT/disk_after.txt"
    ;;
pi0train)
    # Production pi0_base + LoRA run (D16 design card, #22): configs/square/pi0_lora.args on the
    # absolute-action dataset, 6k steps, adapter weights every 1k steps uploaded as they appear,
    # optimizer state only for the last step; held-out loss on the manifest's 20 validation
    # episodes (episodes = train + valid, eval_split = 0.1 holds out the last 20, checked on CLAIX
    # by jobs/pi0_train_smoke.sh).
    report_env
    check_gpu "${FIL_GPU_NAME:-A40}" || exit 1
    timeout 300 python3 -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('google/paligemma-3b-pt-224'); print('tokenizer ok:', type(t).__name__, len(t))" \
        || { log "gated tokenizer not readable with HF_TOKEN"; exit 1; }
    MANIFEST_ARGS=$(prepare_training "${FIL_PI0_REPO:?}") || exit 1
    mapfile -t DATA_ARGS <<< "$MANIFEST_ARGS"
    EPISODES=$(python3 -c "import json; s = json.load(open('$OUT/dataset_manifest.json'))['splits']; print(json.dumps(s['train'] + s['valid'], separators=(',', ':')))") || exit 1
    setup_trackio || exit 1
    timeout 60 python3 -c "import urllib.request; urllib.request.urlretrieve('$RAW/configs/square/pi0_lora.args', '/root/fil/pi0_lora.args')" || exit 1
    mapfile -t PI0_ARGS < <(grep -v -e '^#' -e '^[[:space:]]*$' /root/fil/pi0_lora.args)
    cp /root/fil/pi0_lora.args "$OUT/"
    STEPS=${FIL_PI0_STEPS:-6000}; EVERY=${FIL_PI0_SAVE_FREQ:-1000}
    CKPTS="$OUT/runs/pi0/checkpoints"
    RUN_ARGS=("${PI0_ARGS[@]}" --policy.device=cuda --policy.pretrained_path=lerobot/pi0_base
              --policy.pretrained_revision=6e245399ad403ccf02b8112b73cfdc2633068f38
              --policy.push_to_hub=false --policy.private=true --save_checkpoint_to_hub=false
              "--dataset.repo_id=${DATA_ARGS[0]}" "--dataset.revision=${DATA_ARGS[1]}"
              "--dataset.episodes=$EPISODES" --dataset.eval_split=0.1
              --eval_steps=500 --max_eval_samples=640
              --batch_size=32 "--steps=$STEPS" "--save_freq=$EVERY" --log_freq=50 --env_eval_freq=0
              "--num_workers=${FIL_WORKERS_PI0:-4}"
              --trackio.enable=true --trackio.project=franka-square-pi0 --trackio.disable_artifact=true
              "--output_dir=$OUT/runs/pi0" --job_name=pi0)
    train_live pi0 "${RUN_ARGS[@]}" &
    JOB_PID=$!
    monitor pi0 "$JOB_PID"
    start_trackio_sync
    # Upload each finished checkpoint's pretrained_model (adapter + fully trained modules, ~1.7 GB).
    # A step is finished once LeRobot points checkpoints/last at it (update_last_checkpoint runs
    # after save_checkpoint returns).
    upload_ready() {
        local last step
        # -e: the link target must exist (-f succeeds while the first save is still in progress).
        last=$(readlink -e "$CKPTS/last" 2>/dev/null) || return 0
        [[ "$(basename "$last")" =~ ^[0-9]+$ ]] || return 0
        for dir in "$CKPTS"/[0-9]*; do
            [[ -d "$dir" ]] || continue
            step=$(basename "$dir")
            [[ -e "$OUT/uploaded_$step" || 10#$step -gt 10#$(basename "$last") ]] && continue
            if timeout 1800 hf upload "$FIL_PI0_REPO" "$dir/pretrained_model" "checkpoints/$step/pretrained_model" \
                    --repo-type model --commit-message "pi0 checkpoint $step (pod ${RUNPOD_POD_ID:-nopod})" \
                    >> "$OUT/checkpoint_upload.log" 2>&1; then
                touch "$OUT/uploaded_$step"; log "uploaded checkpoint $step"
            else
                log "upload of checkpoint $step failed, retrying later"
            fi
        done
    }
    while kill -0 "$JOB_PID" 2>/dev/null; do sleep 60; upload_ready; done
    failed=0
    wait "$JOB_PID" || failed=1
    upload_ready
    last=$(basename "$(readlink -f "$CKPTS/last" 2>/dev/null)")
    if [[ -n "$last" && -d "$CKPTS/$last/training_state" ]]; then
        timeout 1800 hf upload "$FIL_PI0_REPO" "$CKPTS/$last/training_state" "checkpoints/$last/training_state" \
            --repo-type model --commit-message "pi0 training state $last (pod ${RUNPOD_POD_ID:-nopod})" \
            >> "$OUT/checkpoint_upload.log" 2>&1 && log "uploaded training state $last" \
            || { log "training state upload failed"; failed=1; }
    fi
    # Every local step must be on the Hub with the same adapter bytes.
    timeout 300 python3 - "$FIL_PI0_REPO" "$CKPTS" > "$OUT/pi0_checkpoints.json" <<'PY' || { log "pi0 checkpoint verification failed"; failed=1; }
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi
repo, root = sys.argv[1], Path(sys.argv[2])
api = HfApi()
info = api.model_info(repo, files_metadata=True)
remote = {f.rfilename: (f.lfs.sha256 if f.lfs else None) for f in info.siblings}
records = []
for d in sorted(p for p in root.iterdir() if p.name.isdecimal()):
    rel = f"checkpoints/{d.name}/pretrained_model/adapter_model.safetensors"
    with (d / "pretrained_model/adapter_model.safetensors").open("rb") as f:
        local = hashlib.file_digest(f, "sha256").hexdigest()
    if remote.get(rel) != local:
        raise SystemExit(f"{rel}: Hub {remote.get(rel)} != local {local}")
    records.append(dict(step=int(d.name), adapter_sha256=local))
print(json.dumps(dict(repo=repo, commit=info.sha, checkpoints=records), indent=2))
PY
    du -sh "$CKPTS"/*/pretrained_model "$CKPTS"/*/training_state > "$OUT/checkpoint_sizes.txt" 2>&1
    df -h / > "$OUT/disk_after.txt"
    (( failed == 0 )) || exit 1
    ;;
pi0timing)
    report_env
    check_gpu "${FIL_GPU_NAME:-A40}" || exit 1
    monitor
    timeout 300 python3 -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('google/paligemma-3b-pt-224'); print('tokenizer ok:', type(t).__name__, len(t))" \
        || { log "gated tokenizer not readable with HF_TOKEN"; exit 1; }
    MANIFEST_ARGS=$(prepare_training) || exit 1
    mapfile -t DATA_ARGS <<< "$MANIFEST_ARGS"
    timeout 60 python3 -c "import urllib.request; urllib.request.urlretrieve('$RAW/configs/square/pi0_lora.args', '/root/fil/pi0_lora.args')" || exit 1
    mapfile -t PI0_ARGS < <(grep -v -e '^#' -e '^[[:space:]]*$' /root/fil/pi0_lora.args)
    cp /root/fil/pi0_lora.args "$OUT/"
    # No checkpoint is written or pushed; later flags override the args file (empty_cameras).
    COMMON=("${PI0_ARGS[@]}" --policy.device=cuda --policy.pretrained_path=lerobot/pi0_base
            --policy.pretrained_revision=6e245399ad403ccf02b8112b73cfdc2633068f38
            --policy.push_to_hub=false --save_checkpoint=false
            "--dataset.repo_id=${DATA_ARGS[0]}" "--dataset.revision=${DATA_ARGS[1]}" "--dataset.episodes=${DATA_ARGS[2]}"
            --batch_size=32 --steps=20 --log_freq=1 --env_eval_freq=0 "--num_workers=${FIL_WORKERS_PI0:-4}")
    # ABE: AB with LoRA on the action expert only (vision tower and PaliGemma frozen), so no
    # backward pass runs through the prefix. Later --peft flags override the args file.
    EXPERT_LORA='--peft.target_modules=.*\.gemma_expert\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)'
    EXPERT_FULL='--peft.full_training_modules=[state_proj,action_in_proj,action_out_proj,action_time_mlp_in,action_time_mlp_out]'
    # The args file now sets bf16 autocast and empty_cameras=0, so every variant sets both
    # explicitly: base = no autocast with the empty third camera slot (as in a3f2ea7, which the
    # #22 timing pods used), A adds bf16, AB also drops the slot.
    declare -A EXTRA=([base]="--accelerator.mixed_precision=no --policy.empty_cameras=1"
                      [A]="--accelerator.mixed_precision=bf16 --policy.empty_cameras=1"
                      [AB]="--accelerator.mixed_precision=bf16 --policy.empty_cameras=0"
                      [ABE]="--accelerator.mixed_precision=bf16 --policy.empty_cameras=0 $EXPERT_LORA $EXPERT_FULL")
    NAMES=()
    for name in ${FIL_TIMING_SETTINGS:-base A AB}; do
        read -ra extra <<< "${EXTRA[$name]}"
        start=$(date +%s)
        train_live "$name" "${COMMON[@]}" "${extra[@]}" "--output_dir=$OUT/runs/$name" "--job_name=$name" \
            || log "$name failed; continuing with the next configuration"
        echo "$name $start $(date +%s)" >> "$OUT/timing_windows.txt"
        NAMES+=("$name")
        summarize_timing "${NAMES[@]}" || log "timing summary failed"
    done
    cat "$OUT/timing_summary.json"
    ;;
pi0latency)
    # D16 latency card, Part A (moved from CLAIX H100 to one RunPod RTX 4090 on 2026-12-09).
    report_env
    check_gpu "${FIL_GPU_NAME:-RTX 4090}" || exit 1
    monitor
    timeout 300 python3 -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('google/paligemma-3b-pt-224'); print('tokenizer ok:', type(t).__name__, len(t))" \
        || { log "gated tokenizer not readable with HF_TOKEN"; exit 1; }
    # torch.compile needs a C compiler for Triton's launcher; the image purges gcc after its build
    # (containers/lerobot-square/Dockerfile), so install it for this run and fail fast if compile
    # still cannot build a tiny CUDA function.
    { apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev; } > "$OUT/apt_gcc.log" 2>&1 \
        || { log "gcc install failed (see apt_gcc.log)"; exit 1; }
    gcc --version | head -1 | tee "$OUT/gcc_version.txt"
    timeout 600 python3 -c "import torch; f = torch.compile(lambda x: x * 2 + 1); print('compile smoke ok:', f(torch.ones(4, device='cuda')).tolist())" \
        || { log "torch.compile smoke failed"; exit 1; }
    D=/root/fil/data
    mkdir -p "$D"
    # Repository source at FIL_REF (public repo): jobs/, src/ and configs/ come from one commit.
    timeout 300 python3 - "$FIL_REF" "$D/repo" <<'PY' || { log "repo download failed"; exit 1; }
import io, sys, tarfile, urllib.request
ref, dest = sys.argv[1:]
url = f"https://codeload.github.com/Hsiang-LinC/franka-imitation-learning/tar.gz/{ref}"
with urllib.request.urlopen(url, timeout=120) as r:
    data = r.read()
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    root = t.getnames()[0].split("/")[0]
    try:
        t.extractall("/root/fil/data", filter="data")
    except TypeError:  # Python without extraction filters; the archive is GitHub's own
        t.extractall("/root/fil/data")
import os; os.rename(f"/root/fil/data/{root}", dest)
print("repo", ref, "->", dest)
PY
    # Inputs, each pinned: base model revision, adapter commit + SHA-256, raw dataset revision + SHA-256.
    timeout 2400 python3 - "$D" <<'PY' > "$OUT/inputs.json" || { log "input download or check failed"; exit 1; }
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
d = Path(sys.argv[1])
sha = lambda p: hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()
entry = next(c for c in json.load(open(d / "repo/configs/square/phase3_pi0_eval_checkpoints.json"))["checkpoints"]
             if c["name"] == "pi0abs-006000")
base_rev = "6e245399ad403ccf02b8112b73cfdc2633068f38"
base = snapshot_download("lerobot/pi0_base", revision=base_rev, local_dir=d / "pi0_base")
snapshot_download(entry["repo"], revision=entry["commit"], allow_patterns=[entry["folder"] + "/*"],
                  local_dir=d / "ckpt")
ckpt = d / "ckpt" / entry["folder"]
adapter = sha(ckpt / "adapter_model.safetensors")
if adapter != entry["adapter_sha256"]:
    raise SystemExit(f"adapter SHA-256 {adapter} != manifest {entry['adapter_sha256']}")
data_rev = "74fa018461f479cd9fd15b924a16103012096203"
hdf5 = hf_hub_download("robomimic/robomimic_datasets", "v1.5/square/ph/low_dim_v15.hdf5", repo_type="dataset",
                       revision=data_rev, local_dir=d / "robomimic")
data_sha = sha(hdf5)
if data_sha != "45d8cabb6d57a4c03e839aa5e4b3e58fb60fe8bd20e1951fec563a2abfd14951":  # Hub LFS hash, docs/BASELINE.md
    raise SystemExit(f"low_dim_v15.hdf5 SHA-256 {data_sha} does not match docs/BASELINE.md")
print(json.dumps(dict(base=dict(repo="lerobot/pi0_base", revision=base_rev, path=base),
                      checkpoint=dict(entry, path=str(ckpt)),
                      dataset=dict(repo="robomimic/robomimic_datasets", revision=data_rev, path=hdf5, sha256=data_sha)),
                 indent=1))
PY
    cat "$OUT/inputs.json"
    ( cd "$D/repo" && MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH="$D/repo/src" \
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCHINDUCTOR_CACHE_DIR=/root/fil/inductor \
        python3 jobs/pi0_latency.py --checkpoint "$D/ckpt/checkpoints/006000/pretrained_model" \
        --base "$D/pi0_base" --dataset "$D/robomimic/v1.5/square/ph/low_dim_v15.hdf5" \
        --out "$OUT/latency.json" ) 2>&1 | tee "$OUT/pi0_latency.log"
    (( PIPESTATUS[0] == 0 )) || { log "pi0_latency.py failed"; exit 1; }
    ;;
*)
    log "unknown FIL_MODE '$FIL_MODE'"
    exit 2
    ;;
esac
log "done"
