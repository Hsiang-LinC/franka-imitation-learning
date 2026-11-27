"""Pair two replay_check.json reports per demo (DECISIONS D9 container acceptance, issue #28).

Question it answers: does a candidate simulator environment reproduce the recorded demos
as well as the reference environment does?

Input:  two reports from jobs/replay_check.py over the same demos (reference first).
Output: 2x2 table, discordant demo lists, exact McNemar p, 95% upper bound on the
        per-demo flip rate, and the always-fail check. Exit code 1 if D9 fails.
Pass (D9): McNemar p >= 0.05 and every always-fail demo also fails in the candidate.
        p = 1 with no discordant pairs carries no evidence by itself; the flip-rate bound
        says how large a difference the data rule out.

Usage:
    python jobs/compare_replay.py <reference.json> <candidate.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from franka_il.eval_stats import discordant, mcnemar_exact  # noqa: E402

# Square ph demos that fail action replay on every tested MuJoCo version (docs/BASELINE.md, D6).
ALWAYS_FAIL_SQUARE = [7, 12, 60, 66, 77, 106, 139, 153, 158, 164, 196, 199]


def load(path: Path) -> tuple[dict, dict]:
    rep = json.loads(Path(path).read_text())
    return {d["demo"]: d for d in rep["per_demo"]}, rep["versions"]


def flip_rate_upper(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on a rate after k events in n trials."""
    return 1.0 if k == n else float(stats.beta.ppf(conf, k + 1, n - k))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--always_fail", type=int, nargs="*", default=ALWAYS_FAIL_SQUARE,
                   help="demo indices that must also fail in the candidate (default: Square ph)")
    args = p.parse_args()

    ref, ref_v = load(args.reference)
    cand, cand_v = load(args.candidate)
    assert ref.keys() == cand.keys(), "the two reports cover different demos"
    demos = sorted(ref, key=lambda s: int(s.split("_")[1]))
    r = np.array([ref[d]["success"] for d in demos])
    c = np.array([cand[d]["success"] for d in demos])
    n = len(demos)

    only_cand_ok, only_ref_ok = discordant(c, r)   # b: only reference fails; c: only candidate fails
    b_list = [demos[i] for i in only_cand_ok]
    c_list = [demos[i] for i in only_ref_ok]
    p_val = mcnemar_exact(r, c)
    bound = flip_rate_upper(len(b_list) + len(c_list), n)
    missing = [k for k in args.always_fail if cand[f"demo_{k}"]["success"]]

    print(f"reference: {ref_v}\ncandidate: {cand_v}")
    print(f"successes: reference {r.sum()}/{n}, candidate {c.sum()}/{n}")
    print("2x2 (rows reference, columns candidate):")
    print(f"  ref ok  : cand ok {int((r & c).sum()):4d}  cand fail {len(c_list):4d}")
    print(f"  ref fail: cand ok {len(b_list):4d}  cand fail {int((~r & ~c).sum()):4d}")
    print(f"b (only reference fails) = {len(b_list)}: {b_list}")
    print(f"c (only candidate fails) = {len(c_list)}: {c_list}")
    print(f"exact McNemar p (two-sided) = {p_val:.4g}")
    print(f"95% upper bound on per-demo flip rate = {bound:.2%}")
    print(f"always-fail demos that succeed in candidate: {missing or 'none'}")

    div_r = np.array([ref[d]["max_divergence"] for d in demos])
    div_c = np.array([cand[d]["max_divergence"] for d in demos])
    n_fs = sum(ref[d]["first_success_replay"] != cand[d]["first_success_replay"] for d in demos)
    print(f"bit-identical trajectories: {int((div_r == div_c).sum())}/{n}; "
          f"first-success step differs on {n_fs}")

    ok = p_val >= 0.05 and not missing
    print(f"D9 acceptance: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
