"""Checks of the stall rule in jobs/check_trackio.py (#33): a finished run is not stalled.

Pure-function tests of `run_facts` and `rules`; no Trackio needed. Run with any Python 3.10+,
e.g. in the accepted container:
    apptainer exec --cleanenv $SIF python3 -m pytest -q tests/test_check_trackio.py
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import check_trackio  # noqa: E402

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


def points(last_step: int, age_min: float, every: int = 200, count: int = 30) -> list[dict]:
    """Loss points ending at `last_step`, the newest logged `age_min` minutes before NOW."""
    last = NOW - timedelta(minutes=age_min)
    return [{"step": last_step - every * i, "value": 0.1,
             "timestamp": (last - timedelta(seconds=30 * i)).isoformat()} for i in range(count)]


def test_finished_run_is_not_stalled():
    facts = {"act-c08": check_trackio.run_facts(points(100_000, 16), NOW, terminal_step=100_000)}
    assert check_trackio.rules(facts) == []


def test_run_short_of_its_terminal_step_is_stalled():
    facts = {"act-c08": check_trackio.run_facts(points(60_000, 16), NOW, terminal_step=100_000)}
    assert check_trackio.rules(facts) == [("ERROR", "act-c08", "no new log for 16 min (step 60000)")]


def test_run_without_config_keeps_the_stall_check():
    facts = {"act-c08": check_trackio.run_facts(points(100_000, 16), NOW)}
    assert [level for level, _, _ in check_trackio.rules(facts)] == ["ERROR"]
