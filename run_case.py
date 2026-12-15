#!/usr/bin/env python3
"""Run one hydrogen-assisted mixed-mode phase-field fracture case on the GPU.

The notched plate (1 x 1 mm, notch depth a) is loaded on its top edge by the displacement s*(gamma, 1) while the
notch faces carry the lattice hydrogen concentration c0 (wppm). The run stops at the first accepted step at which
the crack has crossed the plate. Settings are identical to those used to generate the dataset of the paper.

Example:
    python run_case.py --a 0.5 --wppm 0.6 --gamma 1.0 --out results/a0.5_c0.6_g1.0.npz
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solver"))

C_SCALE = 5.5e-6
FIELD_CHANNELS = ("ux", "uy", "d", "c_over_5.5e-6")
STEP_COLUMNS = ("s", "Fy", "Fx", "max_d", "a95", "max_c_over_cb", "min_Gc_factor", "iterations", "ds")


def cuda_environment():
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


def solve(a, wppm, gamma, n=384, terminal_observer=None):
    """Run the frozen production solver and return (summary, payload, outcome)."""
    if n not in (384, 512) or not 0.25 <= a <= 0.75 or not 0.0 <= wppm <= 1.5 or not 0.0 <= gamma <= 3.0:
        raise ValueError("Supported range: N in {384, 512}, 0.25 <= a <= 0.75, 0 <= wppm <= 1.5, 0 <= gamma <= 3")
    cuda_environment()
    from d03_run import jax, run_case

    if jax.default_backend() not in ("gpu", "cuda"):
        raise RuntimeError("A CUDA GPU with FP64 support is required")
    payload = {}
    summary = run_case(n, a, 0.0, wppm, None, d05=True, gamma=gamma, summary_only=True,
                       max_stagger=8000, hydrogen_restarts=True, hydrogen_gmres=True,
                       capture_payload=payload, terminal_observer=terminal_observer, initiation_guard=True)
    return summary, payload, classify(summary, payload)


def classify(summary, payload):
    """Accept only runs whose crack starts at the notch tip and crosses the plate to the right edge."""
    terminal_edges = payload.get("terminal_edges")
    edge_flag = (terminal_edges["edge_flag"] if terminal_edges is not None
                 else summary["reason"] == "Reached s=0.0065 without boundary instability")
    late_boundary = (summary["status"] == "COMPLETE" and terminal_edges is not None
                     and "right" in terminal_edges["edge_set"]
                     and bool(terminal_edges["disconnected_horizontal_edges"]))
    exported = (payload.get("export") or {}).get("status") == "PASS"
    if summary["status"] == "BOUNDARY_REGIME":
        return "BOUNDARY_INITIATION"
    if late_boundary:
        return "BOUNDARY_CONTACT"
    if summary["status"] == "COMPLETE" and terminal_edges is not None and not edge_flag and exported:
        return "COMPLETE"
    return "FAILED"


def main():
    parser = argparse.ArgumentParser(description="GPU phase-field solver for hydrogen-assisted mixed-mode fracture")
    parser.add_argument("--a", type=float, required=True, help="notch depth [mm], 0.25-0.75")
    parser.add_argument("--wppm", type=float, required=True, help="hydrogen concentration c0 [wppm], 0-1.5")
    parser.add_argument("--gamma", type=float, required=True, help="shear-to-tension ratio of the top displacement, 0-3")
    parser.add_argument("--n", type=int, default=384, choices=(384, 512), help="elements per side")
    parser.add_argument("--out", type=Path, required=True, help="output .npz file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")

    import numpy as np

    began = time.perf_counter()
    summary, payload, outcome = solve(args.a, args.wppm, args.gamma, args.n)
    curve = payload["accepted_curve"]
    record = dict(outcome=outcome, a=args.a, wppm=args.wppm, gamma=args.gamma, N=args.n,
                  reason=summary["reason"], accepted_steps=summary["accepted_steps"], s_c=summary.get("s_c"),
                  wall_s=time.perf_counter() - began, solver_wall_s=summary["wall_s"])
    arrays = dict(s=curve["s"], Fx=curve["Fx"], Fy=curve["Fy"], iterations=curve["iterations"])
    if outcome == "COMPLETE":
        export = payload["export"]
        peak = int(np.argmax(curve["Fy"]))
        fields = payload["fields"][:, :4].copy()
        fields[:, 3] /= C_SCALE
        steps = payload["steps"].copy()
        steps[:, 5] *= args.wppm
        record.update(s_peak=float(curve["s"][peak]), F_max=float(curve["Fy"][peak]), tau_pre=export["tau_pre"],
                      stiffness=export["K"])
        arrays.update(fields=fields, field_channels=np.asarray(FIELD_CHANNELS),
                      tau=np.r_[np.linspace(0.0, export["tau_pre"], 32), 1.0],
                      steps=steps.astype(np.float32), step_columns=np.asarray(STEP_COLUMNS))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, summary=json.dumps(record), **arrays)
    print(json.dumps(record, indent=2))
    return 0 if outcome == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
