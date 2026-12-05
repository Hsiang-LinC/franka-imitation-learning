"""Mocked checks of `jobs/pull_trackio.sh <pod> --watch` (#17).

Reuses the fake `hf` and fake Trackio writers of test_trackio_sync.py and adds a fake `runpodctl`
that replays a scripted sequence of pod states; no Hub, bucket or RunPod access. Run in the
accepted container (Trackio CLI for the checker):
    apptainer exec --cleanenv --env HF_HUB_OFFLINE=1 $SIF python3 -m pytest -q tests/test_pull_watch.py
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import test_trackio_sync as base

fakes = base.fakes  # pytest fixture
ROOT = base.ROOT
POD = base.POD

# Each call pops the first state of $FAKE_RUNPOD_STATES; the last state repeats.
FAKE_RUNPODCTL = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE_RUNPOD_STATES.calls"
state=$(head -n 1 "$FAKE_RUNPOD_STATES")
(( $(wc -l < "$FAKE_RUNPOD_STATES") > 1 )) && sed -i 1d "$FAKE_RUNPOD_STATES"
case $state in
    present) echo '{"id": "'"$3"'", "desiredStatus": "RUNNING", "costPerHr": 0.69}' ;;
    gone) echo '{"error": "pod not found", "code": "not_found"}'; exit 1 ;;
    fail) echo 'Error: dial tcp: i/o timeout' >&2; exit 1 ;;
esac
"""
LINE = re.compile(r"^\d\d:\d\d ")


def watch(fakes, tmp_path, states, pod=POD, max_seconds=3600, grace=1800, every="0.01"):
    (tmp_path / "bin" / "runpodctl").write_text(FAKE_RUNPODCTL)
    (tmp_path / "bin" / "runpodctl").chmod(0o755)
    (tmp_path / "states").write_text("\n".join(states) + "\n")
    (tmp_path / "env.json").write_text(json.dumps({"FIL_MODE": "act", "FIL_MAX_SECONDS": str(max_seconds)}))
    env = dict(fakes, FIL_TRACKIO_BUCKET=base.BUCKET, TRACKIO_LIVE_ROOT=str(tmp_path / "local"),
               FIL_TOOLS_PYTHON=sys.executable, FAKE_RUNPOD_STATES=str(tmp_path / "states"),
               FIL_WATCH_GRACE_SECONDS=str(grace))
    result = subprocess.run([str(ROOT / "jobs/pull_trackio.sh"), pod, "--watch", "--every", every,
                             "--env", str(tmp_path / "env.json")],
                            env=env, capture_output=True, text=True, timeout=300)
    lines = result.stdout.splitlines()
    assert all(LINE.match(line) for line in lines), result.stdout
    calls = (tmp_path / "states.calls").read_text().splitlines()
    assert set(calls) == {f"pod get {pod}"}, "runpodctl must only be asked for the pod (read-only)"
    return result.returncode, [line[6:] for line in lines], result.stderr


@pytest.fixture
def bucket(fakes, tmp_path):
    """A finished three-run Trackio database in the fake bucket path of POD."""
    live, snapshots = tmp_path / "live", tmp_path / "snapshots"
    writers = base.start_writers(fakes, live, steps=20, pause=0.02)
    assert [writer.wait(timeout=120) for writer in writers] == [0, 0, 0]
    assert base.snapshot(live, snapshots).returncode == 0
    source = tmp_path / "buckets" / base.BUCKET / "runs" / POD / "trackio"
    source.mkdir(parents=True)
    shutil.copy(snapshots / base.DB, source / base.DB)
    return source


def test_watch_ends_when_pod_gone(fakes, tmp_path, bucket):
    code, lines, stderr = watch(fakes, tmp_path, ["present", "present", "gone"])
    assert code == 0, stderr
    assert len(lines) == 4, lines
    assert all(line.startswith("OK 3 runs, no findings") for line in lines[:3])
    assert lines[3].startswith("END pod gone | OK 3 runs, no findings")
    assert (tmp_path / "local" / POD / "trackio").is_symlink()


def test_watch_survives_transient_runpodctl_errors(fakes, tmp_path, bucket):
    code, lines, stderr = watch(fakes, tmp_path, ["fail", "fail", "fail", "fail", "present", "fail", "gone"])
    assert code == 0, stderr
    assert lines.count("WARN runpodctl unreachable") == 1, lines
    assert lines.index("WARN runpodctl unreachable") == 3  # after the third failed round
    assert sum(line.startswith("OK 3 runs") for line in lines) == 7
    assert lines[-1].startswith("END pod gone | OK 3 runs")


def test_watch_timeout_and_failed_pulls(fakes, tmp_path):
    code, lines, stderr = watch(fakes, tmp_path, ["present"], pod="nopod-yet", max_seconds=1, grace=1, every="0.005")
    assert code == 2, stderr
    assert len(lines) >= 2 and lines[-1] == "END timeout after 0.000555556 h; pod still present"
    assert all(line.startswith("PULL-FAILED no Trackio database") for line in lines[:-1]), lines
