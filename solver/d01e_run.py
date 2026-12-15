#!/usr/bin/env python3
"""Optional linear tolerances and a device-side staggered loop, keeping the original discrete equations and acceptance rules."""

import argparse
import csv
import json
import math
from pathlib import Path
import resource
import time

from d01_q4 import environment, gather, jax, jnp, np
from d01c_kernels import CH_ENV, L0, hydrogen_factor
from d01e_counted import build_counted_kernels


CURVE_FIELDS = ("step", "s", "Fx", "Fy", "max_d", "max_d_node", "x_tip95", "a95", "max_cH",
                "min_Gc_factor", "Fx_nodal", "Fy_nodal", "iterations", "ds", "relative_change",
                "u_residual", "c_residual", "projection_residual", "d_residual", "elapsed_s")
SOLVER_NAMES = ("u", "c", "projection", "d")
EXTRA_FIELDS = ("step_wall_s", *(f"{name}_linear_iterations_total" for name in SOLVER_NAMES),
                *(f"{name}_linear_iterations_max" for name in SOLVER_NAMES),
                *(f"{name}_residual_max" for name in SOLVER_NAMES))
STATE_FIELDS = ("u", "d", "c", "H", "sigma_node")
DIAGNOSTIC_FIELDS = ("eu", "ed", "ec", "ru", "rc", "rprojection", "rd")


def linear_tolerance(value):
    if value == "original":
        return None
    tolerance = float(value)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise argparse.ArgumentTypeError("linear tolerance must be 'original' or a positive finite float")
    return tolerance


def save_state(path, state, active, s, wppm, step, ds, streak, retried):
    # Exclusive create; keep the actual accepted displacement and do not round archived pre-peak loads to decimal targets.
    with path.open("xb") as stream:
        np.savez_compressed(stream, **{key: np.asarray(value) for key, value in zip(STATE_FIELDS, state)},
                            active=np.asarray(active), s=s, N=384, a=0.5, wppm=wppm,
                            step=step, ds=ds, streak=streak, retried=retried)


def build_step_kernels(kernels, wppm):
    n, a, cb = 384, 0.5, CH_ENV*wppm
    active, free_u = kernels["active"], kernels["free_u"]
    xc = (jnp.arange(n)+0.5)/n
    xc, yc = jnp.meshgrid(xc, xc, indexing="xy")
    xright = xc+0.5/n

    @jax.jit
    def iteration(state, s):
        ui, di, ci, hi, sigma_old = state
        unew, ur, uk, ub = kernels["solve_u"](di, s, ui)
        sigma_cell, hnew = kernels["update_fields"](unew, di, hi)
        sigma_new, pr, pk, pb = kernels["project"](sigma_cell, sigma_old)
        if wppm == 0.:
            cnew, cr = jnp.zeros_like(ci), jnp.array(0.)
            ck, cbad = jnp.array(0, dtype=jnp.int64), jnp.array(0, dtype=jnp.int64)
            factor = jnp.ones_like(hi)
        else:
            cnew, cr, ck, cbad = kernels["solve_c"](sigma_new, cb, ci)
            factor = hydrogen_factor(jnp.mean(gather(cnew), axis=2))
        # The lower bounds of H and d always come from this round's input; on outer rejection the state returns to the last accepted step.
        dnew, dr, dk, db = kernels["solve_d"](hnew, factor, di)
        eu = jnp.linalg.norm(free_u*(unew-ui))/jnp.maximum(jnp.linalg.norm(free_u*unew), 1e-30)
        ed = jnp.linalg.norm(dnew-di)/jnp.maximum(jnp.linalg.norm(dnew), 1e-30)
        ec = jnp.linalg.norm(cnew-ci)/jnp.maximum(jnp.linalg.norm(cnew), 1e-30)
        diagnostic = jnp.stack((eu, ed, ec, ur, cr, pr, dr))
        counts, breakdowns = jnp.stack((uk, ck, pk, dk)), jnp.stack((ub, cbad, pb, db))
        return (unew, dnew, cnew, hnew, sigma_new), diagnostic, counts, breakdowns

    @jax.jit
    def statistics(ui, di, ci):
        dm = jnp.mean(gather(di), axis=2)
        cm = jnp.mean(gather(ci), axis=2)
        fractured = active & (xc >= a-2*L0) & (jnp.abs(yc-0.5) <= 4*L0) & (dm >= 0.95)
        tip = jnp.max(jnp.where(fractured, xright, a))
        factor = jnp.ones_like(dm) if wppm == 0. else hydrogen_factor(cm)
        max_d = jnp.max(jnp.where(active, dm, 0.))
        max_c = jnp.max(jnp.where(active, cm, 0.))
        min_f = jnp.min(jnp.where(active, factor, 1.))
        # The reaction force must use the final d, not the matrix built with the old d of the displacement solve.
        traction, nodal_top, _ = kernels["reaction"](ui, di)
        return jnp.concatenate((traction, jnp.array([max_d, jnp.max(di), tip, tip-a, max_c, min_f]), nodal_top))

    @jax.jit
    def device_step(state, target):
        diagnostic = jnp.full((7,), jnp.inf, dtype=jnp.float64)
        zeros = jnp.zeros((4,), dtype=jnp.int64)
        history = jnp.zeros((1000, 7), dtype=jnp.float64)
        count_history = jnp.zeros((1000, 4), dtype=jnp.int64)
        breakdown_history = jnp.zeros((1000, 4), dtype=jnp.int64)
        initial = (state, jnp.array(0, dtype=jnp.int32), diagnostic, zeros, zeros, zeros, zeros,
                   jnp.zeros((4,), dtype=jnp.float64), history, count_history, breakdown_history, jnp.array(True))

        def condition(carry):
            _, count, diag, _, _, _, _, _, _, _, _, linear_ok = carry
            return (count < 1000) & linear_ok & ((count < 2) | (jnp.max(diag[:3]) >= 1e-4))

        def body(carry):
            state_i, count, _, totals, maxima, _, _, res_max, hist, khist, bhist, _ = carry
            state_new, diag, counts, breakdowns = iteration(state_i, target)
            linear_ok = (jnp.all(jnp.isfinite(diag)) & (jnp.max(diag[3:]) <= 1e-7)
                         & jnp.all(breakdowns == 0) & jnp.all(counts >= 0))
            # On breakdown k is a negative code and the count is unknown; only known nonnegative counts are accumulated and the code is stored.
            known = jnp.maximum(counts, 0)
            return (state_new, count+1, diag, totals+known, jnp.maximum(maxima, known), counts, breakdowns,
                    jnp.maximum(res_max, diag[3:]), hist.at[count].set(diag),
                    khist.at[count].set(counts), bhist.at[count].set(breakdowns), linear_ok)

        final = jax.lax.while_loop(condition, body, initial)
        state_new, count, diag, totals, maxima, last, breakdowns, res_max, hist, khist, bhist, linear_ok = final
        converged = linear_ok & (count >= 2) & (jnp.max(diag[:3]) < 1e-4)
        stats = statistics(*state_new[:3])
        # Each attempt transfers only this one vector; the full history is read only on rejection.
        payload = jnp.concatenate((diag, stats, jnp.array([count, converged, linear_ok], dtype=jnp.float64),
                                   res_max, totals, maxima, last, breakdowns))
        return state_new, payload, (hist, khist, bhist)

    return iteration, statistics, device_step


def parse_payload(payload):
    values = np.asarray(jax.device_get(payload)).tolist()
    return dict(diagnostic=values[:7], statistics=values[7:17], count=int(values[17]),
                converged=bool(values[18]), linear_ok=bool(values[19]), residual_maxima=values[20:24],
                count_totals=[int(value) for value in values[24:28]],
                count_maxima=[int(value) for value in values[28:32]],
                count_last=[int(value) for value in values[32:36]],
                breakdown_last=[int(value) for value in values[36:40]])


def host_step(state, target, iteration, statistics, step, started):
    diagnostic_history, count_history, breakdown_history = [], [], []
    totals, maxima = np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
    residual_maxima = np.zeros(4)
    for count in range(1, 1001):
        state, diag, k, bad = iteration(state, target)
        diag, k, bad = jax.device_get((diag, k, bad))
        diagnostic, counts, breakdowns = np.asarray(diag).tolist(), np.asarray(k).tolist(), np.asarray(bad).tolist()
        diagnostic_history.append(diagnostic)
        count_history.append(counts)
        breakdown_history.append(breakdowns)
        known = np.maximum(counts, 0)
        totals += known
        maxima = np.maximum(maxima, known)
        residual_maxima = np.maximum(residual_maxima, diagnostic[3:])
        linear_ok = (np.all(np.isfinite(diagnostic)) and max(diagnostic[3:]) <= 1e-7
                     and all(value == 0 for value in breakdowns) and all(value >= 0 for value in counts))
        if not linear_ok or (count >= 2 and max(diagnostic[:3]) < 1e-4):
            break
        if count % 100 == 0:
            print(f"ITER step={step} s={target:.9g} count={count} change={max(diagnostic[:3]):.6e} "
                  f"elapsed_s={time.perf_counter()-started:.3f}", flush=True)
    converged = linear_ok and count >= 2 and max(diagnostic[:3]) < 1e-4
    info = dict(diagnostic=diagnostic, statistics=np.asarray(statistics(*state[:3])).tolist(),
                count=count, converged=bool(converged), linear_ok=bool(linear_ok),
                residual_maxima=residual_maxima.tolist(), count_totals=totals.tolist(),
                count_maxima=maxima.tolist(), count_last=counts, breakdown_last=breakdowns)
    return state, info, (diagnostic_history, count_history, breakdown_history)


def run_case(wppm, outdir, linear_tol, device_loop):
    outdir.mkdir(parents=True, exist_ok=False)
    started, cpu_started = time.perf_counter(), time.process_time()
    environment_info = environment()
    n, a, cb = 384, 0.5, CH_ENV*wppm
    kernels = build_counted_kernels(n, a, linear_tol=linear_tol)
    u = jnp.zeros((n+1, n+1, 2))
    d = jnp.zeros((n+1, n+1))
    c = cb*kernels["crack_nodes"].astype(jnp.float64)
    history, sigma_node = jnp.zeros((n, n)), jnp.zeros_like(d)
    state = (u, d, c, history, sigma_node)
    iteration, statistics, device_step = build_step_kernels(kernels, wppm)
    compile_started = time.perf_counter()
    statistics = statistics.lower(*state[:3]).compile()
    if device_loop:
        device_step = device_step.lower(state, 1e-5).compile()
    else:
        iteration = iteration.lower(state, 1e-5).compile()
    jit_s = time.perf_counter()-compile_started
    tolerance_label = "original" if linear_tol is None else f"{linear_tol:.12g}"
    print(f"D01E_START N={n} a={a} wppm={wppm} linear_tol={tolerance_label} device_loop={device_loop} "
          f"ds0=1e-5 ds_min=1e-6 max_stagger=1000 jit_s={jit_s:.6f}", flush=True)
    step, s, ds, streak, retried = 0, 0., 1e-5, 0, False
    halvings, attempts, accepted_iterations, step_walls = 0, [], [], []
    accepted_count_totals, all_count_totals = np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
    accepted_count_maxima = np.zeros(4, dtype=np.int64)
    accepted_residual_maxima, all_residual_maxima = np.zeros(4), np.zeros(4)
    status, reason, prepeak_saved = "RUNNING", "", False
    initial_stats = np.asarray(statistics(*state[:3])).tolist()
    final_stats = initial_stats
    with (outdir / "curve.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((*CURVE_FIELDS, *EXTRA_FIELDS))
        writer.writerow((0, 0., *initial_stats, 0, 0., 0., 0., 0., 0., 0., time.perf_counter()-started,
                         *([0]*len(EXTRA_FIELDS))))
        while s < 0.0065-1e-14:
            target = min(s+ds, 0.0065)
            attempt_started = time.perf_counter()
            if device_loop:
                trial, payload, histories = device_step(state, target)
                info = parse_payload(payload)
            else:
                trial, info, histories = host_step(state, target, iteration, statistics, step+1, started)
            step_wall = time.perf_counter()-attempt_started
            count, stats = info["count"], info["statistics"]
            eu, ed, ec, ur, cr, pr, dr = info["diagnostic"]
            all_count_totals += np.asarray(info["count_totals"], dtype=np.int64)
            all_residual_maxima = np.maximum(all_residual_maxima, info["residual_maxima"])
            if not info["converged"]:
                if device_loop:
                    residuals, counts, breakdowns = [np.asarray(value)[:count].tolist()
                                                    for value in jax.device_get(histories)]
                else:
                    residuals, counts, breakdowns = histories
                attempts.append(dict(accepted_s=s, trial_s=target, ds=ds, iterations=count,
                                     max_d=stats[2], max_d_node=stats[3], step_wall_s=step_wall,
                                     linear_ok=info["linear_ok"], residual_columns=DIAGNOSTIC_FIELDS,
                                     residuals=residuals, linear_count_columns=SOLVER_NAMES,
                                     linear_counts=counts, breakdown_codes=breakdowns,
                                     residual_maxima=info["residual_maxima"],
                                     known_count_totals=info["count_totals"]))
                print(f"REJECT step={step+1} s={target:.9g} ds={ds:.9g} iterations={count} "
                      f"change={max(eu,ed,ec):.6e} ru={ur:.6e} rc={cr:.6e} rp={pr:.6e} rd={dr:.6e} "
                      f"max_d={stats[2]:.9g} breakdown={info['breakdown_last']}", flush=True)
                # state is not assigned: all five fields and the corresponding lower bounds are rolled back.
                if ds <= 1e-6+1e-15:
                    status, reason = "STOPPED", "No convergence at minimum ds=1e-6; trial rolled back"
                    break
                ds = max(ds/2., 1e-6)
                halvings += 1
                streak, retried = 0, True
                continue
            state = trial
            s, step = target, step+1
            accepted_iterations.append(count)
            step_walls.append(step_wall)
            accepted_count_totals += np.asarray(info["count_totals"], dtype=np.int64)
            accepted_count_maxima = np.maximum(accepted_count_maxima, info["count_maxima"])
            accepted_residual_maxima = np.maximum(accepted_residual_maxima, info["residual_maxima"])
            streak = 0 if retried else streak+1
            retried = False
            final_stats = stats
            writer.writerow((step, s, *stats, count, ds, max(eu, ed, ec), ur, cr, pr, dr,
                             time.perf_counter()-started, step_wall, *info["count_totals"],
                             *info["count_maxima"], *info["residual_maxima"]))
            stream.flush()
            if wppm == 1.0 and abs(s-0.003) <= 1e-12 and not prepeak_saved:
                save_state(outdir / "prepeak_state.npz", state, kernels["active"], s, wppm,
                           step, ds, streak, retried)
                prepeak_saved = True
            if step % 10 == 0 or count > 20 or ds < 1e-5:
                print(f"ACCEPT step={step} s={s:.9g} Fy={stats[1]:.9g} max_d={stats[2]:.6g} "
                      f"x_tip95={stats[4]:.9g} max_cH={stats[6]:.6e} min_f={stats[7]:.6g} "
                      f"iterations={count} ds={ds:.3g} step_wall_s={step_wall:.6f} "
                      f"linear_k_total={info['count_totals']} elapsed_s={time.perf_counter()-started:.3f}", flush=True)
            if stats[5] >= 0.45:
                status, reason = "COMPLETE", "Reached a95>=0.45"
                break
            if streak >= 10 and ds < 1e-5:
                ds = min(2*ds, 1e-5)
                streak = 0
        else:
            status, reason = "COMPLETE", "Reached s=0.0065"
    save_state(outdir / "final_state.npz", state, kernels["active"], s, wppm, step, ds, streak, retried)
    wall_s = time.perf_counter()-started
    result = dict(status=status, reason=reason, N=n, a=a, wppm=wppm, accepted_steps=step,
                  last_s=s, max_d=final_stats[2], max_d_node=final_stats[3], x_tip95=final_stats[4],
                  ds_halvings=halvings, forced_accepts=0, rejected_attempts=attempts,
                  iterations_median=float(np.median(accepted_iterations)) if accepted_iterations else None,
                  iterations_max=max(accepted_iterations, default=0), iterations_over20=sum(i>20 for i in accepted_iterations),
                  iterations_total=sum(accepted_iterations), wall_s=wall_s, explicit_jit_s=jit_s,
                  cpu_average_cores=(time.process_time()-cpu_started)/wall_s,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  gpu_memory=jax.devices()[0].memory_stats(), environment=environment_info,
                  linear_tol=tolerance_label, device_loop=device_loop, prepeak_state_saved=prepeak_saved,
                  linear_solver_order=SOLVER_NAMES,
                  linear_iterations_total_accepted=dict(zip(SOLVER_NAMES, accepted_count_totals.tolist())),
                  linear_iterations_max_accepted=dict(zip(SOLVER_NAMES, accepted_count_maxima.tolist())),
                  known_linear_iterations_total_all_attempts=dict(zip(SOLVER_NAMES, all_count_totals.tolist())),
                  linear_residual_maxima_accepted=dict(zip(SOLVER_NAMES, accepted_residual_maxima.tolist())),
                  linear_residual_maxima_all_attempts=dict(zip(SOLVER_NAMES, all_residual_maxima.tolist())),
                  accepted_step_wall_s_total=sum(step_walls),
                  accepted_step_wall_s_median=float(np.median(step_walls)) if step_walls else None,
                  final_step_policy=dict(ds=ds, streak=streak, retried=retried),
                  acceptance="At least 2 and at most 1000 iterations; max(eu,ed,ec)<1e-4; every linear residual<=1e-7; finite diagnostics and no breakdown; no forced acceptance",
                  count_note="Counted kernels preserve JAX arithmetic; negative BiCGStab k is a breakdown code with unknown iteration count")
    with (outdir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"D01E_END status={status} wppm={wppm} steps={step} s={s:.12g} halvings={halvings} "
          f"forced_accepts=0 wall_s={wall_s:.6f}", flush=True)
    print(f"STOP_REASON {reason}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="D01e stage2 single GPU case with optional linear tolerance and device loop")
    parser.add_argument("--wppm", type=float, choices=(0., 1.), required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--linear-tol", type=linear_tolerance, default=None, metavar="original|FLOAT")
    parser.add_argument("--device-loop", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    result = run_case(args.wppm, args.outdir, args.linear_tol, args.device_loop)
    if result["status"] != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
