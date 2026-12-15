#!/usr/bin/env python3
"""Q4 GPU solver for the phase-field hydrogen fracture problem."""

import argparse
import csv
import json
import os
from pathlib import Path
import resource
import time

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg

jax.config.update("jax_enable_x64", True)

LAMBDA = 121150.0
MU = 80770.0
GC = 2.7
L0 = 0.015
ETA = 1e-6


def gather(field):
    # Node order: bottom-left, bottom-right, top-right, top-left; the first two axes are y, x.
    return jnp.stack((field[:-1, :-1], field[:-1, 1:],
                      field[1:, 1:], field[1:, :-1]), axis=2)


def scatter(local):
    pad = [(0, 0)] * (local.ndim - 3)
    return (jnp.pad(local[:, :, 0], [(0, 1), (0, 1)] + pad)
            + jnp.pad(local[:, :, 1], [(0, 1), (1, 0)] + pad)
            + jnp.pad(local[:, :, 2], [(1, 0), (1, 0)] + pad)
            + jnp.pad(local[:, :, 3], [(1, 0), (0, 1)] + pad))


def q4_data(n):
    h = 1.0 / n
    corners = jnp.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    q = corners / jnp.sqrt(3.)
    shape = (1 + q[:, 0, None] * corners[None, :, 0]) * (
        1 + q[:, 1, None] * corners[None, :, 1]) / 4
    gx = corners[None, :, 0] * (1 + q[:, 1, None] * corners[None, :, 1]) / (2 * h)
    gy = corners[None, :, 1] * (1 + q[:, 0, None] * corners[None, :, 0]) / (2 * h)
    zero = jnp.zeros_like(gx)
    b = jnp.stack((jnp.stack((gx, zero), -1),
                   jnp.stack((zero, gy), -1),
                   jnp.stack((gy, gx), -1)), axis=1).reshape(4, 3, 8)
    c = jnp.array([[LAMBDA + 2 * MU, LAMBDA, 0.],
                   [LAMBDA, LAMBDA + 2 * MU, 0.], [0., 0., MU]])
    weight = h * h / 4
    kq = weight * jnp.einsum("qia,ij,qjb->qab", b, c, b)
    massq = weight * jnp.einsum("qa,qb->qab", shape, shape)
    gradk = weight * (gx.T @ gx + gy.T @ gy)
    return shape, b, kq, massq, gradk


def make_phase_solver(n):
    shape, b, kq, massq, gradk = q4_data(n)

    @jax.jit
    def history(u, previous):
        strain = jnp.einsum("qia,...a->...qi", b, gather(u).reshape(n, n, 8))
        ex, ey, gamma = strain[..., 0], strain[..., 1], strain[..., 2]
        mid = (ex + ey) / 2
        radius = jnp.sqrt(((ex - ey) / 2)**2 + (gamma / 2)**2)
        psi = (0.5 * LAMBDA * jnp.maximum(ex + ey, 0.)**2
               + MU * (jnp.maximum(mid + radius, 0.)**2
                       + jnp.maximum(mid - radius, 0.)**2))
        return jnp.maximum(previous, psi)

    @jax.jit
    def phase(history_q, initial):
        ke = (GC * L0 * gradk + jnp.einsum(
            "...q,qab->...ab", GC / L0 + 2 * history_q, massq))
        rhs = scatter(jnp.einsum("...q,qa->...a", 2 * history_q, shape) / (4 * n * n))
        diag = scatter(jnp.diagonal(ke, axis1=-2, axis2=-1))

        def op(x):
            return scatter(jnp.einsum("...ab,...b->...a", ke, gather(x)))

        d, _ = cg(op, rhs, x0=initial, tol=1e-10, atol=0.0,
                  maxiter=3000, M=lambda r: r / diag)
        residual = jnp.linalg.norm(op(d) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-30)
        return d, residual

    return history, phase


def make_mechanics(n, phi):
    shape, b, kq, _, _ = q4_data(n)
    free = jnp.ones((n + 1, n + 1, 2)).at[0].set(0.).at[-1].set(0.)
    direction = jnp.array([jnp.sin(phi), jnp.cos(phi)])

    @jax.jit
    def matrix(d):
        dq = jnp.einsum("qa,...a->...q", shape, gather(d))
        return jnp.einsum("...q,qab->...ab", (1 - dq)**2 + ETA, kq)

    def matvec(ke, u):
        local = jnp.einsum("...ab,...b->...a", ke, gather(u).reshape(n, n, 8))
        return scatter(local.reshape(n, n, 4, 2))

    @jax.jit
    def solve(d, s, initial):
        ke = matrix(d)
        boundary = jnp.zeros_like(initial).at[-1].set(s * direction)
        rhs = -free * matvec(ke, boundary)
        diag = free * scatter(jnp.diagonal(ke, axis1=-2, axis2=-1).reshape(n, n, 4, 2)) + 1 - free

        def op(x):
            return free * matvec(ke, free * x) + (1 - free) * x

        correction, _ = cg(op, rhs, x0=free * initial, tol=1e-10,
                           atol=1e-14, maxiter=3000, M=lambda r: r / diag)
        residual = jnp.linalg.norm(op(correction) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-30)
        return boundary + free * correction, residual

    @jax.jit
    def reaction(u, d):
        # As in the Julia reference: two-point Gauss traction integral on the top edge; nodal reactions are also stored for verification.
        xi = jnp.array([-1., 1.]) / jnp.sqrt(3.)
        shape_edge = jnp.stack((jnp.zeros_like(xi), jnp.zeros_like(xi),
                                (1 + xi) / 2, (1 - xi) / 2), axis=1)
        gx = jnp.broadcast_to(jnp.array([0., 0., float(n), -float(n)]), (2, 4))
        gy = n * jnp.stack((-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)), axis=1) / 2
        ue = gather(u)[-1]
        ex = jnp.einsum("qa,eac->eqc", gx, ue)[..., 0]
        ey = jnp.einsum("qa,eac->eqc", gy, ue)[..., 1]
        gamma = (jnp.einsum("qa,eac->eqc", gx, ue)[..., 1]
                 + jnp.einsum("qa,eac->eqc", gy, ue)[..., 0])
        dq = jnp.einsum("qa,ea->eq", shape_edge, gather(d)[-1])
        g = (1 - dq)**2 + ETA
        traction = jnp.stack((MU * gamma, LAMBDA * ex + (LAMBDA + 2 * MU) * ey), axis=-1)
        integrated = jnp.sum(g[..., None] * traction, axis=(0, 1)) / (2 * n)
        nodal = jnp.sum(matvec(matrix(d), u)[-1], axis=0)
        return integrated, nodal

    return solve, reaction, free, matrix, matvec


def initial_fields(n, a, y0):
    axis = jnp.linspace(0., 1., n + 1)
    x, y = jnp.meshgrid(axis, axis, indexing="xy")
    distance = jnp.sqrt(jnp.maximum(x - a, 0.)**2 + (y - y0)**2)
    return jnp.zeros((n + 1, n + 1, 2)), jnp.exp(-distance / L0), jnp.zeros((n, n, 4))


@jax.jit
def percolated(d):
    # Four-neighbour flood fill on the GPU, starting from the pre-cracked region connected to the left edge.
    mask = d > 0.9
    reached = jnp.zeros_like(mask).at[:, 0].set(mask[:, 0])

    def body(state):
        r, _, count = state
        neighbor = (jnp.pad(r[1:], ((0, 1), (0, 0)))
                    | jnp.pad(r[:-1], ((1, 0), (0, 0)))
                    | jnp.pad(r[:, 1:], ((0, 0), (0, 1)))
                    | jnp.pad(r[:, :-1], ((0, 0), (1, 0))))
        new = r | (neighbor & mask)
        return new, jnp.any(new != r), count + 1

    reached, _, _ = jax.lax.while_loop(
        lambda state: state[1] & (state[2] < d.size), body,
        (reached, jnp.array(True), jnp.array(0)))
    return jnp.max(d) >= 0.99, jnp.any(reached[:, -1]) | jnp.any(reached[0]) | jnp.any(reached[-1])


def selfcheck():
    n = 4
    shape, b, kq, massq, gradk = q4_data(n)
    solve, reaction, free, matrix, matvec = make_mechanics(n, 0.)
    history, phase = make_phase_solver(n)
    axis = jnp.linspace(0., 1., n + 1)
    x, y = jnp.meshgrid(axis, axis, indexing="xy")
    u = jnp.stack((0.001 * x + 0.0002 * y, -0.0001 * x + 0.002 * y), axis=-1)
    d = jnp.zeros((n + 1, n + 1))
    strain = jnp.einsum("qia,...a->...qi", b, gather(u).reshape(n, n, 8))
    strain_error = float(jnp.max(jnp.abs(strain - jnp.array([0.001, 0.002, 0.0001]))))
    patch_error = float(jnp.max(jnp.abs(matvec(matrix(d), u)[1:-1, 1:-1])))
    force, nodal = reaction(u, d)
    expected = (1 + ETA) * jnp.array([MU * 0.0001, LAMBDA * 0.001 + (LAMBDA + 2 * MU) * 0.002])
    force_error = float(jnp.max(jnp.abs(force - expected)))
    constant_h = jnp.full((n, n, 4), 3.)
    phase_d, phase_res = phase(constant_h, d)
    phase_error = float(jnp.max(jnp.abs(phase_d - 6. / (GC / L0 + 6.))))
    solved, ures = solve(d, 8e-6, jnp.zeros_like(u))
    bc_error = float(jnp.max(jnp.abs(solved[-1] - jnp.array([0., 8e-6]))))
    checks = dict(strain_error=strain_error, patch_error=patch_error,
                  traction_error=force_error, constant_phase_error=phase_error,
                  phase_residual=float(phase_res), displacement_residual=float(ures),
                  boundary_error=bc_error)
    print("SELF_CHECK " + json.dumps(checks), flush=True)
    if max(checks.values()) > 1e-8:
        raise RuntimeError("Q4 GPU self-check failed")
    print("SELF_CHECK PASS", flush=True)


def run_g1(outdir, info):
    # All physical parameters, mesh and stepping constants are fixed; the CLI exposes no tuning options.
    n = 256
    outdir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    cpu_started = time.process_time()
    solve, reaction, free, _, _ = make_mechanics(n, 0.)
    history, phase = make_phase_solver(n)
    u, d, hist = initial_fields(n, 0.5, 0.5)

    @jax.jit
    def iteration(ui, di, hi_accepted, di_accepted, s):
        unew, ur = solve(di, s, ui)
        hnew = history(unew, hi_accepted)
        draw, dr = phase(hnew, di)
        dnew = jnp.clip(jnp.maximum(draw, di_accepted), 0., 1.)
        eu = jnp.linalg.norm(free * (unew - ui)) / jnp.maximum(jnp.linalg.norm(free * unew), 1e-30)
        ed = jnp.linalg.norm(dnew - di) / jnp.maximum(jnp.linalg.norm(dnew), 1e-30)
        return unew, dnew, hnew, jnp.stack((eu, ed, ur, dr))

    # JIT compilation is timed separately; the executed state does not enter the physical load history.
    compiled_at = time.perf_counter()
    iteration = iteration.lower(u, d, hist, d, 8e-6).compile()
    reaction = reaction.lower(u, d).compile()
    percolation = percolated.lower(d).compile()
    jit_seconds = time.perf_counter() - compiled_at
    print(f"G1_START N={n} elements={n*n} nodes={(n+1)**2} B=1 jit_s={jit_seconds:.6f}", flush=True)
    fields = ("step", "s", "Fx", "Fy", "d_max", "iterations", "relative_change",
              "u_residual", "d_residual", "ds", "elapsed_s", "Fx_nodal", "Fy_nodal")
    s, ds, step, streak, halvings = 0., 8e-6, 0, 0, 0
    attempts = []
    retried = False
    status, reason = "RUNNING", ""
    with (outdir / "curve.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerow((0, 0., 0., 0., float(jnp.max(d)), 0, 0., 0., 0., 0., 0., 0., 0.))
        while s < 8e-3 - 1e-14:
            trial_s = min(s + ds, 8e-3)
            ui, di, hi = u, d, hist
            sequence = []
            for iteration_index in range(1, 21):
                ui, di, hi, diagnostics = iteration(ui, di, hist, d, trial_s)
                eu, ed, ur, dr = np.asarray(jax.device_get(diagnostics)).tolist()
                sequence.append([eu, ed, ur, dr])
                if not np.all(np.isfinite(sequence[-1])) or ur > 1e-7 or dr > 1e-7:
                    break
                if iteration_index >= 2 and max(eu, ed) < 1e-4:
                    break
            converged = (iteration_index >= 2 and np.all(np.isfinite(sequence[-1]))
                         and max(eu, ed) < 1e-4 and max(ur, dr) <= 1e-7)
            if not converged:
                attempts.append(dict(accepted_s=s, trial_s=trial_s, ds=ds,
                                     d_max=float(jnp.max(di)), residual_sequence=sequence))
                print(f"REJECT step={step+1} s={trial_s:.9g} ds={ds:.9g} iterations={iteration_index} "
                      f"change={max(eu, ed):.8e} u_res={ur:.8e} d_res={dr:.8e} d_max={float(jnp.max(di)):.8e}", flush=True)
                if ds <= 1e-6 + 1e-15:
                    status = "STOPPED"
                    reason = "No convergence at minimum ds=1e-6; no rejected state committed"
                    break
                ds *= 0.5
                halvings += 1
                streak = 0
                retried = True
                continue
            u, d, hist = ui, di, hi
            s = trial_s
            step += 1
            streak = 0 if retried else streak + 1
            retried = False
            forces, nodal = jax.device_get(reaction(u, d))
            dmax = float(jnp.max(d))
            writer.writerow((step, s, *forces, dmax, iteration_index, max(eu, ed), ur, dr,
                             ds, time.perf_counter() - started, *nodal))
            stream.flush()
            if step % 10 == 0 or ds < 8e-6:
                print(f"ACCEPT step={step} s={s:.9g} Fy={forces[1]:.9g} d_max={dmax:.6g} "
                      f"iterations={iteration_index} change={max(eu, ed):.3e} elapsed_s={time.perf_counter()-started:.3f}", flush=True)
            # The initial crack already contains d=1, so d_max alone cannot detect through-cracking.
            high, connected = jax.device_get(percolation(d))
            if high and connected:
                status, reason = "COMPLETE", "Crack percolated"
                break
            if streak >= 10 and ds < 8e-6:
                ds = min(2 * ds, 8e-6)
                streak = 0
        else:
            status, reason = "COMPLETE", "Reached s=8e-3"

    np.savez_compressed(outdir / "final_state.npz", u=np.asarray(u), d=np.asarray(d),
                        H=np.asarray(hist), s=s, parameters=np.array([0.5, 0.5, 0.]), N=n)
    wall_seconds = time.perf_counter() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = dict(status=status, reason=reason, N=n, B=1, accepted_steps=step,
                  last_accepted_s=s, d_max=float(jnp.max(d)), ds_halvings=halvings,
                  forced_accepts=0, wall_seconds=wall_seconds, jit_seconds=jit_seconds,
                  wall_excluding_jit_seconds=wall_seconds - jit_seconds,
                  cpu_average_cores=(time.process_time()-cpu_started)/wall_seconds,
                  peak_rss_bytes=usage.ru_maxrss*1024, environment=info,
                  rejected_attempts=attempts, gpu_memory=jax.devices()[0].memory_stats())
    with (outdir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"G1_SOLVER status={status} accepted_steps={step} s={s:.12g} halvings={halvings} forced_accepts=0", flush=True)
    print(f"TIMING wall_s={wall_seconds:.6f} jit_s={jit_seconds:.6f} cpu_average_cores={result['cpu_average_cores']:.6f} peak_rss_bytes={result['peak_rss_bytes']}", flush=True)
    print(f"STOP_REASON {reason}", flush=True)
    return result


def environment():
    devices = jax.devices()
    if any(d.platform != "gpu" for d in devices):
        raise RuntimeError("D01 requires a GPU; CPU fallback is forbidden")
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "XLA_FLAGS", "JAX_PLATFORMS",
             "XLA_PYTHON_CLIENT_PREALLOCATE")
    info = {name: os.environ.get(name) for name in names}
    info["jax_version"] = jax.__version__
    info["devices"] = [str(d) for d in devices]
    info["affinity"] = sorted(os.sched_getaffinity(0))
    group = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    base = Path("/sys/fs/cgroup") / group.lstrip("/")
    info["cgroup"] = str(base)
    for name in ("memory.max", "memory.swap.max", "cpu.max"):
        info[name] = (base / name).read_text().strip()
    print("ENVIRONMENT " + json.dumps(info), flush=True)
    if len(info["affinity"]) > 3 or int(info["memory.max"]) > 12 * 1024**3:
        raise RuntimeError("Resource isolation exceeds D01 limits")
    x = jnp.arange(16, dtype=jnp.float64)
    print(f"GPU_PROBE sum={float(jnp.sum(x)):.1f} dtype={x.dtype}", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description="D01 Q4 JAX GPU verification")
    parser.add_argument("mode", choices=("probe", "check", "g1"))
    parser.add_argument("--outdir", type=Path, default=Path("results/d01_g1"))
    args = parser.parse_args()
    info = environment()
    if args.mode == "check":
        selfcheck()
    elif args.mode == "g1":
        run_g1(args.outdir, info)


if __name__ == "__main__":
    main()
