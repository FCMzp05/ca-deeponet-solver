#!/usr/bin/env python3
"""Linear-equivalence check of the mesh hierarchy on the accepted state at s=0.003."""

import argparse
import json
import math
from pathlib import Path
import time

from d01_q4 import environment, jax, jnp, np
from d01c_kernels import CH_ENV
from d01e_counted import build_counted_kernels
from d01e_profile import differences
from d01e_run import STATE_FIELDS
from d01f_kernels import build_grid_kernels


L2_LIMIT = 1e-6
RESIDUAL_LIMIT = 1e-7


def solve_once(function, arguments, options, algorithm, tolerance):
    started = time.perf_counter()
    field, residual, iterations, breakdown = jax.block_until_ready(function(*arguments, **options))
    elapsed = time.perf_counter() - started
    residual, iterations, breakdown = jax.device_get((residual, iterations, breakdown))
    residual = float(residual)
    # The true residual uses the acceptance gate of the frozen driver; the iteration tolerance applies to the Krylov recurrence residual.
    valid = math.isfinite(residual) and 0 <= residual <= RESIDUAL_LIMIT and iterations >= 0 and breakdown == 0
    return field, dict(algorithm=algorithm, linear_tolerance=tolerance,
                       true_relative_residual=residual if math.isfinite(residual) else None,
                       iterations=int(iterations), breakdown=int(breakdown),
                       iteration_limit_reached=int(iterations) == 10000,
                       wall_s_including_possible_jit=elapsed, valid=bool(valid))


def check_linear(n, a, state, s, output, *, kernels=None):
    """Use the same FP64 five-field state as input and warm start for both preconditioners."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    s = float(s)
    if n not in (512, 768) or a != 0.5 or not math.isfinite(s) or abs(s - 0.003) > 1e-12:
        raise ValueError("Expected new H2 grid N=512 or N=768, a=.5 and accepted s=.003 for 1 wppm")
    expected = ((n + 1, n + 1, 2), (n + 1, n + 1), (n + 1, n + 1), (n, n), (n + 1, n + 1))
    if len(state) != len(expected) or any(value.shape != shape or value.dtype != np.float64
                                         for value, shape in zip(state, expected)):
        raise ValueError("Invalid FP64 state shapes or dtypes")
    if jax.devices()[0].platform not in ("gpu", "cuda"):
        raise RuntimeError("H2 linear equivalence requires GPU")
    u, d, c, _, sigma_node = state
    jax.block_until_ready(state)
    started = time.perf_counter()
    if kernels is None:
        kernels = build_grid_kernels(n, a)
    diagonal = build_counted_kernels(n, a, linear_tol=1e-12)

    equations = {}
    for equation, name, args, options, method in (
        ("displacement", "solve_u", (d, s, u), {}, "PCG"),
        ("hydrogen", "solve_c", (sigma_node, CH_ENV, c), {"clip": False}, "BiCGStab"),
    ):
        # Both hydrogen solves share the accepted sigma_node and are compared before output clipping.
        old, old_meta = solve_once(diagonal[name], args, options, f"Jacobi {method}", 1e-12)
        new, new_meta = solve_once(kernels[name], args, options, f"FP32 MG {method}", 1e-9)
        metrics = differences(old, new)
        finite = all(math.isfinite(value) for value in metrics.values())
        passed = old_meta["valid"] and new_meta["valid"] and finite and metrics["relative_L2"] <= L2_LIMIT
        equations[equation] = dict(passed=passed, diagonal=old_meta, multigrid=new_meta,
                                   difference={key: value if math.isfinite(value) else None
                                               for key, value in metrics.items()})
        print(f"H2_LINEAR N={n} s={s:.15g} equation={equation} relative_L2={metrics['relative_L2']:.9e} "
              f"jacobi_k={old_meta['iterations']} mg_k={new_meta['iterations']} "
              f"jacobi_residual={old_meta['true_relative_residual']} mg_residual={new_meta['true_relative_residual']} "
              f"jacobi_wall_s={old_meta['wall_s_including_possible_jit']:.6f} "
              f"mg_wall_s={new_meta['wall_s_including_possible_jit']:.6f} "
              f"status={'PASS' if passed else 'FAIL'}", flush=True)

    passed = all(data["passed"] for data in equations.values())
    report = dict(status="PASS" if passed else "FAIL", passed=passed, N=n, a=a, wppm=1.0, s=s,
                  relative_L2_limit=L2_LIMIT, true_residual_limit=RESIDUAL_LIMIT,
                  input="Accepted state; identical warm starts and frozen damage/projected stress",
                  field_difference="L2(candidate-reference)/L2(reference), including restored boundary values and before concentration clipping",
                  max_d_node=float(jnp.max(d)), wall_s=time.perf_counter() - started, equations=equations)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"H2_LINEAR_RESULT N={n} status={report['status']} wall_s={report['wall_s']:.6f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="D01f H2 linear equivalence on an accepted GPU snapshot")
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    environment()
    with np.load(args.state, allow_pickle=False) as source:
        n, a, s = int(source["N"]), float(source["a"]), float(source["s"])
        if float(source["wppm"]) != 1.0:
            parser.error("The snapshot must use 1 wppm")
        state = tuple(jnp.asarray(source[name]) for name in STATE_FIELDS)
    if not check_linear(n, a, state, s, args.output)["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
