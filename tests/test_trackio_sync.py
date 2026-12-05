"""Mocked checks of live Trackio monitoring for the RunPod ACT sweep (#17).

No Hub, bucket or RunPod access: a fake `hf` copies to a local "bucket" directory and a fake
`lerobot-train` logs with Trackio like LeRobot does. Run in the accepted container, which has
Trackio 0.45.1 and pytest (about 2 minutes):
    apptainer exec --cleanenv --env HF_HUB_OFFLINE=1 $SIF python3 -m pytest -q tests/test_trackio_sync.py
"""

import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "cloud/entrypoint.sh"
PROJECT = "franka-square-act"
DB = f"{PROJECT}.db"
POD = "testpod"
BUCKET = "fake/trackio-bucket"

FAKE_HF = r"""#!/usr/bin/env bash
# Fake `hf buckets cp|sync SRC DST`: hf://buckets/<id>/<path> maps to $FAKE_BUCKETS/<id>/<path>.
set -eu
echo "$*" >> "$FAKE_BUCKETS/calls.log"
[[ "${FAKE_HF_FAIL:-0}" == 1 ]] && { echo "fake hf: 403 Forbidden" >&2; exit 1; }
[[ "$1" == buckets ]] || exit 2
map() { case "$1" in hf://buckets/*) echo "$FAKE_BUCKETS/${1#hf://buckets/}" ;; *) echo "$1" ;; esac; }
src=$(map "$3"); dst=$(map "$4")
case "$2" in
    cp) mkdir -p "$(dirname "$dst")"; cp "$src" "$dst" ;;
    sync) mkdir -p "$dst"; if [[ -d "$src" ]]; then cp -a "$src/." "$dst/"; fi ;;
    *) exit 2 ;;
esac
"""

FAKE_TRAIN = r"""#!/usr/bin/env python3
# Fake lerobot-train: logs train/loss to Trackio (TRACKIO_DIR) under the run's job name.
import json, os, sys, time
if os.environ.get("FAKE_ARGV"):
    with open(os.environ["FAKE_ARGV"], "a") as f:
        f.write(json.dumps(sys.argv[1:]) + "\n")
args = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
name = args["job_name"]
if os.environ.get("FAKE_CALLS"):
    with open(os.environ["FAKE_CALLS"], "a") as f:
        f.write(name + "\n")
import trackio
trackio.init(project=args.get("trackio.project", "franka-square-act"), name=f"{name}-fake")
for i in range(1, int(os.environ.get("FAKE_STEPS", "30")) + 1):
    trackio.log({"train/loss": 1.0 / i, "train/steps": 200 * i}, step=200 * i)
    time.sleep(float(os.environ.get("FAKE_PAUSE", "0.05")))
trackio.finish()
sys.exit(1 if name == os.environ.get("FAKE_FAIL_JOB") else 0)
"""

OVERRIDES = r"""# Test doubles for Hub, RunPod and GPU steps of cloud/entrypoint.sh.
report_env() { log "fake report_env"; }
check_gpu() { log "fake check_gpu"; }
prepare_training() {
    echo "$*" >> "$FAKE_ROOT/prepare_args"
    printf '%s\n' fake/dataset 0000000000000000000000000000000000000000 '[0,1]'
}
verify_checkpoints() { python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@"; }
upload_report() {
    local dest="$FAKE_HUB/runpod/$FIL_MODE-$RUNPOD_POD_ID"
    mkdir -p "$dest" && cp -a "$OUT/." "$dest/" && rm -rf "$dest/runs"
    log "fake upload_report"
}
delete_pod() { log "fake delete_pod"; touch "$FAKE_ROOT/deleted"; }
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integrity(path: Path) -> str:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        return connection.execute("PRAGMA integrity_check").fetchone()[0]


def trackio_cli() -> str:
    sibling = Path(sys.executable).parent / "trackio"
    return str(sibling) if sibling.exists() else "trackio"


def trackio_read(db: Path, tmp: Path, run: str | None = None, project: str = PROJECT):
    """Runs (or a run's train/loss points) of a copy of `db`, read through the Trackio CLI."""
    view = tmp / f"view-{time.monotonic_ns()}"
    view.mkdir()
    shutil.copy(db, view / f"{project}.db")
    args = ["list", "runs", "--project", project] if run is None else \
        ["get", "metric", "--project", project, "--run", run, "--metric", "train/loss"]
    result = subprocess.run([trackio_cli(), *args, "--json"], env=dict(os.environ, TRACKIO_DIR=str(view)),
                            capture_output=True, text=True, timeout=120, check=True)
    data = json.loads(result.stdout)
    return data["runs"] if run is None else data["values"]


@pytest.fixture
def fakes(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in [("hf", FAKE_HF), ("lerobot-train", FAKE_TRAIN)]:
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    (tmp_path / "buckets").mkdir()
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", FAKE_BUCKETS=str(tmp_path / "buckets"),
               HF_HUB_OFFLINE="1", FAKE_CALLS=str(tmp_path / "train_calls.txt"))
    env.pop("HF_TOKEN", None)
    return env


def start_writers(env, trackio_dir, steps, pause):
    env = dict(env, TRACKIO_DIR=str(trackio_dir), FAKE_STEPS=str(steps), FAKE_PAUSE=str(pause))
    train = shutil.which("lerobot-train", path=env["PATH"])
    return [subprocess.Popen([train, f"--job_name=act-c{chunk:02d}", f"--trackio.project={PROJECT}"], env=env)
            for chunk in (8, 20, 40)]


def snapshot(live: Path, snapshots: Path):
    script = f'source <(sed -n "/^snapshot_trackio() {{/,/^}}/p" {ENTRYPOINT}); snapshot_trackio "$1" "$2"'
    return subprocess.run(["bash", "-c", script, "snapshot", str(live), str(snapshots)],
                          capture_output=True, text=True, timeout=120)


def test_snapshot_during_three_concurrent_writers(fakes, tmp_path):
    live, snapshots = tmp_path / "live", tmp_path / "snapshots"
    writers = start_writers(fakes, live, steps=150, pause=0.02)
    taken = 0
    while any(writer.poll() is None for writer in writers):
        result = snapshot(live, snapshots)
        if "no Trackio database" in result.stderr:
            time.sleep(0.2)
            continue
        assert result.returncode == 0, result.stderr
        copy = tmp_path / f"snapshot-{taken}.db"
        shutil.copy(snapshots / DB, copy)
        assert integrity(copy) == "ok"
        if taken < 3:  # the Trackio CLI takes about 2 s per read
            assert set(trackio_read(copy, tmp_path)) <= {f"act-c{c:02d}-fake" for c in (8, 20, 40)}
        taken += 1
    assert [writer.returncode for writer in writers] == [0, 0, 0]
    assert taken >= 3, "writers finished before enough snapshots were taken"
    assert snapshot(live, snapshots).returncode == 0
    assert not list(snapshots.parent.glob(".*.tmp"))
    final = snapshots / DB
    assert integrity(final) == "ok"
    runs = trackio_read(final, tmp_path)
    assert sorted(runs) == [f"act-c{c:02d}-fake" for c in (8, 20, 40)]
    assert all(len(trackio_read(final, tmp_path, run)) == 150 for run in runs)


def run_entrypoint(fakes, tmp_path, *, max_seconds=600, wait_for_delete=False, **extra):
    root = tmp_path / "pod"
    root.mkdir()
    (tmp_path / "overrides.sh").write_text(OVERRIDES)
    script = ENTRYPOINT.read_text().replace("/root/fil", str(root))
    marker = "# Hard stop:"
    assert script.count(marker) == 1
    script = script.replace(marker, f'source "$FAKE_OVERRIDES"\n{marker}')
    (tmp_path / "entrypoint.sh").write_text(script)
    env = dict(fakes, FIL_MODE="act", FIL_REF="test", FIL_HUB_REPO="fake/runs", FIL_ACT_REPO_PREFIX="fake/act",
               FIL_WORKERS_ACT="0", FIL_TRACKIO_BUCKET=BUCKET, FIL_SYNC_SECONDS="1",
               FIL_MAX_SECONDS=str(max_seconds), RUNPOD_POD_ID=POD, FAKE_ROOT=str(root),
               FAKE_HUB=str(tmp_path / "hub"), FAKE_OVERRIDES=str(tmp_path / "overrides.sh"))
    env.update(extra)  # may override FIL_MODE
    process = subprocess.Popen(["bash", str(tmp_path / "entrypoint.sh")], env=env, start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        if wait_for_delete:
            deadline = time.monotonic() + 240
            while not (root / "deleted").exists():
                assert time.monotonic() < deadline, "watchdog did not delete the pod"
                assert process.poll() is None, "entrypoint exited before the watchdog fired"
                time.sleep(0.5)
            time.sleep(1)  # let the watchdog finish logging
            os.killpg(process.pid, signal.SIGKILL)  # the real pod is gone at this point
            process.wait()
            return None, root
        process.wait(timeout=300)
        return process.returncode, root
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        output = process.stdout.read()
        (tmp_path / "entrypoint.out").write_text(output)


def assert_final_sync(tmp_path, expect_runs):
    bucket_db = tmp_path / "buckets" / BUCKET / "runs" / POD / "trackio" / DB
    report = tmp_path / "hub" / "runpod" / f"act-{POD}"
    record = json.loads((report / "trackio_sync.json").read_text())
    assert record["final_sync"] == "synced"
    assert record["bucket_path"] == f"hf://buckets/{BUCKET}/runs/{POD}/trackio"
    assert [snap["file"] for snap in record["snapshots"]] == [DB]
    assert record["snapshots"][0]["sha256"] == sha256(bucket_db) == sha256(report / "trackio" / DB)
    assert integrity(bucket_db) == "ok"
    assert sorted(trackio_read(bucket_db, tmp_path)) == expect_runs
    assert (tmp_path / "buckets" / BUCKET / "runs" / POD / "preflight.txt").exists()
    return bucket_db


ALL_RUNS = [f"act-c{c:02d}-fake" for c in (8, 20, 40)]


def test_entrypoint_normal_end(fakes, tmp_path):
    code, root = run_entrypoint(fakes, tmp_path, FAKE_STEPS="40", FAKE_PAUSE="0.1")
    assert code == 0, (tmp_path / "entrypoint.out").read_text()
    bucket_db = assert_final_sync(tmp_path, ALL_RUNS)
    assert all(len(trackio_read(bucket_db, tmp_path, run)) == 40 for run in ALL_RUNS)
    syncs = [line for line in (tmp_path / "buckets/calls.log").read_text().splitlines() if line.startswith("buckets sync")]
    assert len(syncs) >= 2, "the sidecar never synced before the final sync"
    assert (root / "deleted").exists()


def test_entrypoint_trainer_failure(fakes, tmp_path):
    code, root = run_entrypoint(fakes, tmp_path, FAKE_STEPS="10", FAKE_FAIL_JOB="act-c20")
    assert code == 1
    assert "act-c20 1" in (root / "out/exit_codes.txt").read_text()
    assert_final_sync(tmp_path, ALL_RUNS)
    assert (root / "deleted").exists()


def test_entrypoint_watchdog_timeout(fakes, tmp_path):
    _, root = run_entrypoint(fakes, tmp_path, max_seconds=25, wait_for_delete=True,
                             FAKE_STEPS="10000", FAKE_PAUSE="0.05")
    log = (root / "out/entrypoint.log").read_text()
    assert "watchdog: 25s reached" in log and "final trackio sync: synced" in log
    assert log.index("final trackio sync") < log.index("fake upload_report") < log.index("fake delete_pod")
    assert_final_sync(tmp_path, ALL_RUNS)
    assert not (root / "out/exit_codes.txt").exists()  # trainers were still running


def test_entrypoint_preflight_failure(fakes, tmp_path):
    code, root = run_entrypoint(fakes, tmp_path, FAKE_HF_FAIL="1")
    assert code == 1
    assert not Path(fakes["FAKE_CALLS"]).exists(), "a trainer started despite the failed preflight"
    assert "cannot write to hf://buckets/" in (root / "out/entrypoint.log").read_text()
    assert (root / "deleted").exists()


def pull(env, pod, *args):
    return subprocess.run([str(ROOT / "jobs/pull_trackio.sh"), pod, *args], env=env,
                          capture_output=True, text=True, timeout=300)


def test_pull_replaces_atomically_and_checker_runs(fakes, tmp_path):
    live, snapshots = tmp_path / "live", tmp_path / "snapshots"
    writers = start_writers(fakes, live, steps=20, pause=0.02)
    assert [writer.wait(timeout=120) for writer in writers] == [0, 0, 0]
    assert snapshot(live, snapshots).returncode == 0
    source = tmp_path / "buckets" / BUCKET / "runs" / POD / "trackio"
    source.mkdir(parents=True)
    shutil.copy(snapshots / DB, source / DB)
    env = dict(fakes, FIL_TRACKIO_BUCKET=BUCKET, TRACKIO_LIVE_ROOT=str(tmp_path / "local"),
               FIL_TOOLS_PYTHON=sys.executable)
    local = tmp_path / "local" / POD

    targets = []
    for _ in range(3):
        result = pull(env, POD)
        assert result.returncode == 0, result.stderr
        assert f"TRACKIO_DIR={local}/trackio trackio show --project {PROJECT}" in result.stdout
        assert (local / "trackio").is_symlink()
        targets.append(os.readlink(local / "trackio"))
        assert sha256(local / "trackio" / DB) == sha256(source / DB)
    assert len(set(targets)) == 3
    assert sorted(path.name for path in local.glob("snap-*")) == sorted(targets[1:])  # current + previous
    assert not list(local.glob(".pull-*")) and not (local / ".trackio.tmp").exists()

    empty = pull(env, "nopod-yet")
    assert empty.returncode != 0 and "no Trackio database" in empty.stderr
    assert not (tmp_path / "local" / "nopod-yet" / "trackio").exists()

    checked = pull(env, POD, "--check")
    assert checked.returncode == 0, checked.stderr
    assert "OK 3 runs, no findings" in checked.stdout
    report = json.loads(pull(env, POD, "--check", "--json").stdout.split("\n", 2)[2])
    assert sorted(report["runs"]) == ALL_RUNS and report["findings"] == []
    assert all(fact["latest_step"] == 4000 and len(fact["recent_losses"]) == 10 for fact in report["runs"].values())
