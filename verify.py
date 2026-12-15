#!/usr/bin/env python3
"""Reproduce the reference cases and compare the accepted-step load histories.

PASS: identical accepted steps, loads and iteration counts, and max|F - F_ref| / F_peak <= 1e-7.
WARN: identical steps and loads, force difference <= 1e-5 (e.g. a different GPU or driver).
FAIL: otherwise.

Example:
    python verify.py --cases 1          # one case, about 3-10 minutes on an RTX 4070 Ti
    python verify.py --cases 1 2 3 4 5 6
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from run_case import solve

HERE = Path(__file__).resolve().parent
PASS_LIMIT, WARN_LIMIT = 1e-7, 1e-5


def compare(case, summary, payload, outcome):
    ref = {k: np.asarray(v) for k, v in case["history"].items()}
    cur = payload["accepted_curve"]
    same = {}
    for name, dtype in (("step", "<i8"), ("s", "<f8"), ("iterations", "<i8")):
        a, b = ref[name].astype(dtype), np.asarray(cur[name]).astype(dtype)
        same[name] = a.shape == b.shape and a.tobytes() == b.tobytes()
    force = None
    if same["s"]:
        force = float(np.abs(np.asarray(cur["Fy"]) - ref["Fy"]).max() / case["F_peak"])
    ok = outcome == "COMPLETE" and all(same.values()) and summary.get("s_c") == case["s_c"]
    status = ("PASS" if ok and force <= PASS_LIMIT else "WARN" if ok and force <= WARN_LIMIT else "FAIL")
    return dict(case=case["id"], a=case["a"], wppm=case["wppm"], gamma=case["gamma"], status=status,
                outcome=outcome, accepted_steps=summary["accepted_steps"], reference_steps=case["accepted_steps"],
                s_c=summary.get("s_c"), reference_s_c=case["s_c"], identical=same, force_max_rel=force,
                solver_wall_s=summary["wall_s"])


def main():
    parser = argparse.ArgumentParser(description="Verify the solver against the reference load histories")
    parser.add_argument("--cases", type=int, nargs="+", default=[1], choices=range(1, 7))
    args = parser.parse_args()
    reference = json.loads((HERE / "reference" / "reference_cases.json").read_text(encoding="utf-8"))["cases"]
    results = []
    for index in args.cases:
        case = reference[index - 1]
        print(f"Running case {index}: a={case['a']} wppm={case['wppm']} gamma={case['gamma']}", flush=True)
        summary, payload, outcome = solve(case["a"], case["wppm"], case["gamma"], case["N"])
        result = compare(case, summary, payload, outcome)
        results.append(result)
        print(json.dumps(result), flush=True)
    worst = "FAIL" if any(r["status"] == "FAIL" for r in results) else (
        "WARN" if any(r["status"] == "WARN" for r in results) else "PASS")
    print(f"VERIFY {worst} ({len(results)} case(s))")
    return 0 if worst != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
