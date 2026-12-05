"""Flag silent failures in a pulled Trackio snapshot of the RunPod ACT sweep (#17).

Reads the snapshot through Trackio's public CLI (`trackio list runs`, `trackio get run|metric --json`)
with TRACKIO_DIR set, gathers per-run facts and passes them to `rules`, which decides what is
wrong. Standard library only; the Trackio CLI next to this interpreter is used if present.

    python jobs/check_trackio.py TRACKIO_DIR [--project franka-square-act] [--json]

Prints one line per finding (`LEVEL run: message`), or one OK line. Exit code 1 if any finding
is an ERROR, else 0.
"""

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

LOSS = "train/loss"
RECENT = 10  # loss points (and throughput intervals) kept per run
# Thresholds (2026-12-03 defaults; revisit after the first real run). A normal gap between logs is
# about 30 s (log_freq 200 at ~0.17 s/step with three runs on one GPU) plus up to 60 s of sync
# lag; a 20k-step checkpoint save and Hub upload adds a pause, so a stall means 15 min silent.
# A run whose latest step has reached its configured `steps` has finished and is never stalled.
STALL_SECONDS = 15 * 60
SLOW_FRACTION = 0.5   # WARN when a run's median steps/s is below half the fastest other run's
DIVERGE_FACTOR = 3.0  # WARN when the last 3 losses' median exceeds 3x the lowest loss seen
MIN_POINTS = 20       # no divergence check before this many loss points


def trackio_cli() -> str:
    sibling = Path(sys.executable).parent / "trackio"
    return str(sibling) if sibling.exists() else (shutil.which("trackio") or "trackio")


def trackio_json(trackio_dir: Path, *args: str) -> dict:
    env = dict(os.environ, TRACKIO_DIR=str(trackio_dir))
    result = subprocess.run([trackio_cli(), *args, "--json"], env=env, capture_output=True,
                            text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"trackio {' '.join(args)} failed: {result.stderr.strip()[-500:]}")
    return json.loads(result.stdout)


def run_facts(values: list[dict], now: datetime, terminal_step: int | None = None) -> dict:
    """Facts of one run from its train/loss points (`step`, `timestamp`, `value`), by step."""
    points = sorted(values, key=lambda point: point["step"])
    times = [datetime.fromisoformat(point["timestamp"]) for point in points]
    recent = points[-(RECENT + 1):]
    recent_times = times[-(RECENT + 1):]
    throughput = [
        (b["step"] - a["step"]) / (tb - ta).total_seconds()
        for a, b, ta, tb in zip(recent, recent[1:], recent_times, recent_times[1:])
        if tb > ta
    ]
    last_time = max(times) if times else None
    return {
        "latest_step": points[-1]["step"] if points else None,
        "terminal_step": terminal_step,
        "num_points": len(points),
        "last_log_utc": last_time.isoformat() if last_time else None,
        "seconds_since_last_log": (now - last_time).total_seconds() if last_time else None,
        "recent_steps": [point["step"] for point in recent[-RECENT:]],
        "recent_losses": [float(point["value"]) for point in recent[-RECENT:]],
        "recent_steps_per_s": throughput,
        "first_losses": [float(point["value"]) for point in points[:RECENT]],
    }


def gather(trackio_dir: Path, project: str, now: datetime) -> dict[str, dict]:
    runs = trackio_json(trackio_dir, "list", "runs", "--project", project)["runs"]
    facts = {}
    for run in runs:
        try:  # LeRobot logs its TrainPipelineConfig as the run config; `steps` is the last update
            config = trackio_json(trackio_dir, "get", "run", "--project", project, "--run", run)
            terminal_step = (config.get("config") or {}).get("steps")
        except RuntimeError:
            terminal_step = None
        try:
            values = trackio_json(trackio_dir, "get", "metric", "--project", project, "--run", run,
                                  "--metric", LOSS)["values"]
        except RuntimeError:  # no loss logged yet
            values = []
        facts[run] = run_facts(values, now, terminal_step if isinstance(terminal_step, int) else None)
    return facts


def rules(runs: dict[str, dict]) -> list[tuple[str, str, str]]:
    """Decide which runs look broken. Returns (level, run, message) tuples, level ERROR or WARN.

    `runs` maps each Trackio run name (e.g. `act-c08-1a2b3c4d`) to its facts:
      latest_step            int | None    highest logged training step (None: nothing logged yet)
      terminal_step          int | None    configured number of training steps (`steps` in the
                                           run config; None if the run logged no config)
      num_points             int           number of train/loss points logged so far
      last_log_utc           str | None    ISO time of the newest log (Trackio's flush time)
      seconds_since_last_log float | None  seconds from that log to when this check ran
      recent_steps           list[int]     steps of the last 10 loss points, oldest first
      recent_losses          list[float]   train/loss at those steps (may contain nan/inf)
      recent_steps_per_s     list[float]   training steps per second between consecutive recent
                                           points, oldest first (LeRobot logs every log_freq steps)
      first_losses           list[float]   the first 10 losses of the run, as a reference level
    Facts can be empty lists or None for a run that has just started.
    """
    findings: list[tuple[str, str, str]] = []
    rates = {run: statistics.median(f["recent_steps_per_s"])
             for run, f in runs.items() if f["recent_steps_per_s"]}
    for run, f in sorted(runs.items()):
        bad = [x for x in f["recent_losses"] if not math.isfinite(x)]
        if bad:
            findings.append(("ERROR", run, f"non-finite loss in last {len(f['recent_losses'])} points"))
        idle = f["seconds_since_last_log"]
        finished = f.get("terminal_step") is not None and f["latest_step"] is not None \
            and f["latest_step"] >= f["terminal_step"]
        if idle is not None and idle > STALL_SECONDS and not finished:
            findings.append(("ERROR", run, f"no new log for {idle / 60:.0f} min (step {f['latest_step']})"))
        others = [rate for other, rate in rates.items() if other != run]
        if run in rates and others and rates[run] < SLOW_FRACTION * max(others):
            findings.append(("WARN", run, f"{rates[run]:.2f} steps/s vs {max(others):.2f} for the fastest other run"))
        finite = [x for x in f["first_losses"] + f["recent_losses"] if math.isfinite(x)]
        recent = [x for x in f["recent_losses"] if math.isfinite(x)]
        if f["num_points"] >= MIN_POINTS and recent and min(finite) > 0 \
                and statistics.median(recent[-3:]) > DIVERGE_FACTOR * min(finite):
            findings.append(("WARN", run, f"loss {recent[-1]:.4g} is > {DIVERGE_FACTOR}x its minimum seen {min(finite):.4g}"))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trackio_dir", type=Path)
    parser.add_argument("--project", default="franka-square-act")
    parser.add_argument("--json", action="store_true", help="print facts and findings as JSON")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    facts = gather(args.trackio_dir, args.project, now)
    findings = rules(facts)
    if args.json:
        print(json.dumps({
            "checked_utc": now.isoformat(timespec="seconds"),
            "trackio_dir": str(args.trackio_dir),
            "project": args.project,
            "runs": facts,
            "findings": [dict(level=level, run=run, message=message) for level, run, message in findings],
        }, indent=2, default=str))
    else:
        for level, run, message in findings:
            print(f"{level} {run}: {message}")
        if not findings:
            steps = ", ".join(f"{run} step {fact['latest_step']}" for run, fact in sorted(facts.items()))
            print(f"OK {len(facts)} runs, no findings ({steps or 'no runs yet'})")
    return int(any(level == "ERROR" for level, _, _ in findings))


if __name__ == "__main__":
    sys.exit(main())
