#!/usr/bin/env python3
"""Staggered driver with mesh, notch and hydrogen concentration parameters."""

import argparse
from contextlib import nullcontext
import csv
import io
import json
from pathlib import Path
import resource
import subprocess
import time

from d01e_run import (
    CH_ENV, CURVE_FIELDS, DIAGNOSTIC_FIELDS, EXTRA_FIELDS, SOLVER_NAMES,
    STATE_FIELDS, environment, jax, jnp, np, parse_payload,
)
from d01_q4 import gather
from d01c_kernels import L0, hydrogen_factor
from d01f_kernels import MG_COARSE_N, build_grid_kernels

POLICY_FIELDS = ("effective_ds", "previous_max_d", "policy_ds", "step_ceiling",
                 "small_step_locked", "cutback_at_s", "protected_prepeak_cut", "reference_load_idx")

def build_step_kernels(kernels, n, a, wppm, *, hydrogen_restarts=False, hydrogen_gmres=False):
    if hydrogen_gmres:
        from d05_gmres import empty_gmres_telemetry

    cb = CH_ENV*wppm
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
            c_restarts = ck
            if hydrogen_gmres:
                gmres = empty_gmres_telemetry()
            factor = jnp.ones_like(hi)
        else:
            hydrogen_solution = kernels["solve_c"](sigma_new, cb, ci)
            if hydrogen_gmres:
                cnew, cr, ck, cbad, c_restarts, gmres = hydrogen_solution
            elif hydrogen_restarts:
                cnew, cr, ck, cbad, c_restarts = hydrogen_solution
            else:
                cnew, cr, ck, cbad = hydrogen_solution
            factor = hydrogen_factor(jnp.mean(gather(cnew), axis=2))
        # The lower bounds of H and d always come from this round's input; on outer rejection the state returns to the last accepted step.
        dnew, dr, dk, db = kernels["solve_d"](hnew, factor, di)
        eu = jnp.linalg.norm(free_u*(unew-ui))/jnp.maximum(jnp.linalg.norm(free_u*unew), 1e-30)
        ed = jnp.linalg.norm(dnew-di)/jnp.maximum(jnp.linalg.norm(dnew), 1e-30)
        ec = jnp.linalg.norm(cnew-ci)/jnp.maximum(jnp.linalg.norm(cnew), 1e-30)
        diagnostic = jnp.stack((eu, ed, ec, ur, cr, pr, dr))
        counts, breakdowns = jnp.stack((uk, ck, pk, dk)), jnp.stack((ub, cbad, pb, db))
        result = ((unew, dnew, cnew, hnew, sigma_new), diagnostic, counts, breakdowns)
        if hydrogen_gmres:
            return (*result, c_restarts, gmres)
        return (*result, c_restarts) if hydrogen_restarts else result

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
            state_new, diag, counts, breakdowns = iteration(state_i, target)[:4]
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

def save_state(path, state, active, s, wppm, step, ds, streak, retried, *, effective_ds,
               reference_load_idx, count, small_step_locked, cutback_at_s, n, a):
    # s is the actual accepted load; the load index only marks reference positions already hit and never rewrites the field load.
    with path.open("xb") as stream:
        np.savez_compressed(stream, **{key: np.asarray(value) for key, value in zip(STATE_FIELDS, state)},
                            active=np.asarray(active), s=s, N=n, a=a, wppm=wppm,
                            step=step, ds=ds, streak=streak, retried=retried, effective_ds=effective_ds,
                            reference_load_idx=reference_load_idx, count=count, stop_tol=1e-4,
                            small_step_locked=small_step_locked,
                            cutback_at_s=-1.0 if cutback_at_s is None else cutback_at_s)


def run_case(n, a, wppm, outdir, *, variable_steps=True, linear_check=False,
             robustness_records=False, export_path=None, production_stop=False, progress_path=None,
             environment_info=None, compact_payload=None):
    started, cpu_started = time.perf_counter(), time.process_time()
    compact = compact_payload is not None
    export_enabled = compact or export_path is not None
    if environment_info is None:
        environment_info = environment()
    cb = CH_ENV*wppm
    kernels = build_grid_kernels(n, a)
    u = jnp.zeros((n+1, n+1, 2))
    d = jnp.zeros((n+1, n+1))
    c = cb*kernels["crack_nodes"].astype(jnp.float64)
    history, sigma_node = jnp.zeros((n, n)), jnp.zeros_like(d)
    state = (u, d, c, history, sigma_node)
    _, statistics, device_step = build_step_kernels(kernels, n, a, wppm)
    compile_started = time.perf_counter()
    statistics = statistics.lower(*state[:3]).compile()
    device_step = device_step.lower(state, 1e-5).compile()
    if export_enabled:
        from d01f_export import downsample, write_export
        downsample_frame = jax.jit(downsample).lower(state).compile()
    jit_s = time.perf_counter()-compile_started
    print(f"D01F_START N={n} a={a} wppm={wppm} coarse={MG_COARSE_N[n]} linear_tol=1e-9 "
          f"variable_steps={variable_steps} max_stagger=1000 jit_s={jit_s:.6f}", flush=True)
    step, s, ds, streak, retried = 0, 0., 1e-5, 0, False
    small_step_locked, ever_rejected, cutback_at_s = False, False, None
    larger_accepted_steps = 0
    equivalence_s = 0.0
    equivalence = None
    last_effective_ds, last_count, last_load_index = 0.0, 0, 0
    halvings, attempts, accepted_iterations, step_walls = 0, [], [], []
    accepted_count_totals, all_count_totals = np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
    accepted_count_maxima = np.zeros(4, dtype=np.int64)
    accepted_count_minima = np.full(4, np.iinfo(np.int64).max, dtype=np.int64)
    instability = dict(status="NOT_REACHED", s=None, step=None, iterations=None)
    accepted_residual_maxima, all_residual_maxima = np.zeros(4), np.zeros(4)
    status, reason, prepeak_saved = "RUNNING", "", False
    initial_stats = np.asarray(statistics(*state[:3])).tolist()
    final_stats = initial_stats

    def record_progress(values):
        if progress_path is not None:
            temporary = progress_path.with_suffix(".step.tmp")
            with temporary.open("x", encoding="utf-8") as progress:
                json.dump(values, progress)
            temporary.replace(progress_path)

    if export_enabled:
        export_rows = [jax.device_get(downsample_frame(state))]
    curve_buffer = io.StringIO(newline="") if compact else None
    curve_stream = nullcontext(curve_buffer) if compact else (outdir / "curve.csv").open("x", newline="", encoding="utf-8")
    with curve_stream as stream:
        writer = csv.writer(stream)
        writer.writerow((*CURVE_FIELDS, *EXTRA_FIELDS, *POLICY_FIELDS))
        writer.writerow((0, 0., *initial_stats, 0, 0., 0., 0., 0., 0., 0., time.perf_counter()-started,
                         *([0]*len(EXTRA_FIELDS)), 0., initial_stats[2], ds, 1e-5, 0, -1., 0, 0))
        while s < 0.0065-1e-14:
            previous_max_d = final_stats[2]
            step_ceiling = 5e-5 if variable_steps and step >= 5 and not small_step_locked else 1e-5
            ds = min(ds, step_ceiling)
            policy_ds = ds
            target = min(s+ds, 0.0065)
            protected_prepeak_cut = False
            # Only the required hydrogen pre-peak positions are protected; reference snapshot positions never enter target generation.
            # Ordinary steps hit within floating-point tolerance keep their actual s; loads are not rewritten for decimal display.
            if wppm == 1.0 and not prepeak_saved and s < 0.003-1e-12 and target > 0.003+1e-12:
                target, protected_prepeak_cut = 0.003, True
            effective_ds = target-s
            attempt_started = time.perf_counter()
            trial, payload, histories = device_step(state, target)
            info = parse_payload(payload)
            step_wall = time.perf_counter()-attempt_started
            count, stats = info["count"], info["statistics"]
            eu, ed, ec, ur, cr, pr, dr = info["diagnostic"]
            all_count_totals += np.asarray(info["count_totals"], dtype=np.int64)
            all_residual_maxima = np.maximum(all_residual_maxima, info["residual_maxima"])
            if not info["converged"]:
                residuals, counts, breakdowns = [np.asarray(value)[:count].tolist()
                                                for value in jax.device_get(histories)]
                attempts.append(dict(accepted_s=s, trial_s=target, ds=effective_ds, iterations=count,
                                     effective_ds=effective_ds, policy_ds=policy_ds, step_ceiling=step_ceiling,
                                     previous_max_d=previous_max_d, protected_prepeak_cut=protected_prepeak_cut,
                                     max_d=stats[2], max_d_node=stats[3], step_wall_s=step_wall,
                                     linear_ok=info["linear_ok"], residual_columns=DIAGNOSTIC_FIELDS,
                                     residuals=residuals, linear_count_columns=SOLVER_NAMES,
                                     linear_counts=counts, breakdown_codes=breakdowns,
                                     residual_maxima=info["residual_maxima"],
                                     known_count_totals=info["count_totals"]))
                record_progress(dict(last_s=s, max_d=stats[2], iterations=count, rejected=attempts[-1]))
                print(f"REJECT step={step+1} s={target:.9g} ds={effective_ds:.9g} iterations={count} "
                      f"change={max(eu,ed,ec):.6e} ru={ur:.6e} rc={cr:.6e} rp={pr:.6e} rd={dr:.6e} "
                      f"max_d={stats[2]:.9g} breakdown={info['breakdown_last']}", flush=True)
                # state is not assigned: all five fields and the corresponding lower bounds are rolled back.
                ever_rejected = True
                if effective_ds <= 1e-6+1e-15:
                    status, reason = "STOPPED", "No convergence at minimum ds=1e-6; trial rolled back"
                    break
                ds = max(effective_ds/2., 1e-6)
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
            if robustness_records:
                linear_counts = np.asarray(jax.device_get(histories[1]))[:count]
                accepted_count_minima = np.minimum(accepted_count_minima, linear_counts.min(axis=0))
            if not small_step_locked and stats[2] >= 0.24:
                small_step_locked, cutback_at_s = True, s
            larger_accepted_steps += int(effective_ds > 1e-5+1e-12)
            load_index = int(round(s/1e-5))
            if abs(s-load_index*1e-5) > 1e-12:
                load_index = -1
            last_effective_ds, last_count, last_load_index = effective_ds, count, load_index
            writer.writerow((step, s, *stats, count, effective_ds, max(eu, ed, ec), ur, cr, pr, dr,
                             time.perf_counter()-started, step_wall, *info["count_totals"],
                             *info["count_maxima"], *info["residual_maxima"], effective_ds,
                             previous_max_d, policy_ds, step_ceiling, int(small_step_locked),
                             -1.0 if cutback_at_s is None else cutback_at_s,
                             int(protected_prepeak_cut), load_index))
            stream.flush()
            record_progress(dict(last_s=s, max_d=stats[2], iterations=count, residuals=info["diagnostic"]))
            if export_enabled:
                export_rows.append(jax.device_get(downsample_frame(state)))
            # The nominal step is limited by the current interval; after a rejection it recovers only through the original 10-step doubling.
            next_ceiling = 5e-5 if variable_steps and step >= 5 and not small_step_locked else 1e-5
            ds = min(ds, next_ceiling)
            if stats[5] < 0.45:
                if variable_steps and step >= 5 and not small_step_locked and not ever_rejected:
                    ds = next_ceiling
                elif streak >= 10 and ds < next_ceiling:
                    ds = min(2*ds, next_ceiling)
                    streak = 0
            snapshot_metadata = dict(effective_ds=effective_ds, reference_load_idx=load_index,
                                     count=count, small_step_locked=small_step_locked, cutback_at_s=cutback_at_s)
            # Through-crack observations are archived separately; termination still follows the frozen a95 criterion and the load cap.
            if robustness_records and instability["s"] is None and stats[4] >= 1.0-1e-12:
                instability = dict(status="REACHED_RIGHT_BOUNDARY", s=s, step=step, iterations=count)
                if not compact:
                    save_state(outdir / "instability_state.npz", state, kernels["active"], s, wppm,
                               step, ds, streak, retried, n=n, a=a, **snapshot_metadata)
            if wppm == 1.0 and abs(s-0.003) <= 1e-12 and not prepeak_saved:
                if not compact:
                    save_state(outdir / "prepeak_state.npz", state, kernels["active"], s, wppm,
                               step, ds, streak, retried, n=n, a=a, **snapshot_metadata)
                prepeak_saved = True
                if linear_check:
                    from d01f_linear import check_linear
                    check_started = time.perf_counter()
                    equivalence = check_linear(n, a, state, s, outdir / "linear_equivalence.json", kernels=kernels)
                    equivalence_s = time.perf_counter()-check_started
                    if equivalence["status"] != "PASS":
                        status, reason = "STOPPED", "H2 linear equivalence failed at accepted s=0.003"
                        break
            if step % 10 == 0 or count > 20 or ds < 1e-5:
                print(f"ACCEPT step={step} s={s:.9g} Fy={stats[1]:.9g} max_d={stats[2]:.6g} "
                      f"x_tip95={stats[4]:.9g} max_cH={stats[6]:.6e} min_f={stats[7]:.6g} "
                      f"iterations={count} ds={effective_ds:.3g} next_ds={ds:.3g} locked={small_step_locked} step_wall_s={step_wall:.6f} "
                      f"linear_k_total={info['count_totals']} elapsed_s={time.perf_counter()-started:.3f}", flush=True)
            if stats[5] >= 0.45 or (production_stop and stats[4] >= 1.0-1.0/n):
                status = "COMPLETE"
                reason = "Reached a95>=0.45" if stats[5] >= 0.45 else "Reached x_tip95>=1-h"
                break
        else:
            status, reason = "COMPLETE", "Reached s=0.0065"
    if linear_check and equivalence is None:
        status, reason = "STOPPED", "H2 linear equivalence state at accepted s=0.003 is missing"
    if not compact:
        save_state(outdir / "final_state.npz", state, kernels["active"], s, wppm, step, ds, streak, retried,
                   effective_ds=last_effective_ds, reference_load_idx=last_load_index, count=last_count,
                   small_step_locked=small_step_locked, cutback_at_s=cutback_at_s, n=n, a=a)
    export_result = None
    if export_enabled and status == "COMPLETE":
        if final_stats[5] < 0.45 and (not production_stop or final_stats[4] < 1.0-1.0/n):
            export_result = dict(status="FAIL", reason="Accepted instability stop never reached")
            print(f"H5_EXPORT a={a:g} wppm={wppm:g} status=FAIL reason=no_instability_step", flush=True)
        else:
            source = outdir / "curve.csv"
            if compact:
                curve_buffer.seek(0)
                source = curve_buffer
            accepted_curve = np.genfromtxt(source, delimiter=",", names=True)
            frames, native_means, reduced_means = zip(*export_rows)
            export_result = write_export(export_path, frames, native_means, reduced_means, accepted_curve,
                                         n=n, a=a, wppm=wppm, production_stop=production_stop, payload=compact_payload)
    wall_s = time.perf_counter()-started
    result = dict(status=status, reason=reason, N=n, a=a, wppm=wppm, accepted_steps=step,
                  last_s=s, max_d=final_stats[2], max_d_node=final_stats[3], x_tip95=final_stats[4],
                  ds_halvings=halvings, forced_accepts=0, rejected_attempts=attempts,
                  iterations_median=float(np.median(accepted_iterations)) if accepted_iterations else None,
                  iterations_max=max(accepted_iterations, default=0), iterations_over20=sum(i>20 for i in accepted_iterations),
                  iterations_total=sum(accepted_iterations), wall_s=wall_s-equivalence_s, explicit_jit_s=jit_s,
                  elapsed_wall_s=wall_s, linear_equivalence_wall_s=equivalence_s,
                  linear_equivalence_status=None if equivalence is None else equivalence["status"],
                  coarse_n=MG_COARSE_N[n],
                  cpu_average_cores=(time.process_time()-cpu_started)/wall_s,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  gpu_memory=jax.devices()[0].memory_stats(), environment=environment_info,
                  linear_tol="1e-09", device_loop=True, prepeak_state_saved=prepeak_saved,
                  mg_u=True, mg_c=True, precondition_precision="fp32",
                  linear_solver_order=SOLVER_NAMES,
                  linear_iterations_total_accepted=dict(zip(SOLVER_NAMES, accepted_count_totals.tolist())),
                  linear_iterations_max_accepted=dict(zip(SOLVER_NAMES, accepted_count_maxima.tolist())),
                  known_linear_iterations_total_all_attempts=dict(zip(SOLVER_NAMES, all_count_totals.tolist())),
                  linear_residual_maxima_accepted=dict(zip(SOLVER_NAMES, accepted_residual_maxima.tolist())),
                  linear_residual_maxima_all_attempts=dict(zip(SOLVER_NAMES, all_residual_maxima.tolist())),
                  accepted_step_wall_s_total=sum(step_walls),
                  accepted_step_wall_s_median=float(np.median(step_walls)) if step_walls else None,
                  final_step_policy=dict(ds=ds, streak=streak, retried=retried,
                                         small_step_locked=small_step_locked, ever_rejected=ever_rejected),
                  step_policy=dict(enabled=variable_steps, base_ds=1e-5, elastic_max_ds=5e-5,
                                   elastic_max_damage=0.24, initial_base_steps=5,
                                   regrowth_consecutive_accepts=10, permanent_cutback=True,
                                   protected_hydrogen_s=0.003,
                                   rejection="Halve the actual attempted step; rollback all five fields; never bypass ten-step regrowth after any rejection",
                                   snapshots="Save only naturally reached accepted loads; never alter targets for optional snapshots"),
                  cutback_at_s=cutback_at_s, larger_accepted_steps=larger_accepted_steps,
                  acceptance="At least 2 and at most 1000 iterations; max(eu,ed,ec)<1e-4; every linear residual<=1e-7; finite diagnostics and no breakdown; no forced acceptance",
                  count_note="Counted kernels preserve JAX arithmetic; negative BiCGStab k is a breakdown code with unknown iteration count")
    if robustness_records:
        result["linear_iterations_min_accepted"] = dict(zip(SOLVER_NAMES, accepted_count_minima.tolist())) if step else None
        result["instability"] = instability
    if export_enabled:
        result["export"] = export_result
    if not compact:
        with (outdir / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(f"D01F_END status={status} N={n} a={a} wppm={wppm} steps={step} s={s:.12g} halvings={halvings} "
          f"forced_accepts=0 wall_s={result['wall_s']:.6f} equivalence_s={equivalence_s:.6f}", flush=True)
    print(f"STOP_REASON {reason}", flush=True)
    return result

def main():
    parser = argparse.ArgumentParser(description="D01f frozen B=1 fracture and hydrogen solver")
    parser.add_argument("--n", type=int, choices=sorted(MG_COARSE_N), required=True)
    parser.add_argument("--a", type=float, default=0.5)
    parser.add_argument("--wppm", type=float, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--fixed-steps", action="store_true")
    parser.add_argument("--linear-check", action="store_true")
    parser.add_argument("--robustness-records", action="store_true")
    parser.add_argument("--production-stop", action="store_true")
    parser.add_argument("--export-npz", type=Path)
    args = parser.parse_args()
    if not 0.0 < args.a < 1.0 or not 0.0 <= args.wppm <= 1.0:
        parser.error("Require 0<a<1 and 0<=wppm<=1")
    if args.linear_check and (args.n == 384 or args.wppm != 1.0 or args.a != 0.5 or args.fixed_steps):
        parser.error("H2 equivalence requires new N, a=0.5, 1 wppm and variable steps")
    if args.export_npz is not None:
        if args.n != 384 or args.fixed_steps:
            parser.error("H5 export requires N=384 and frozen variable steps")
        if args.export_npz.exists():
            raise FileExistsError(f"Export already exists: {args.export_npz}")
    args.outdir.mkdir(parents=True, exist_ok=False)
    with (args.outdir / "gpu_samples.csv").open("x", encoding="utf-8") as stream:
        stream.write("timestamp,index,utilization_gpu_percent,memory_used_MiB,memory_total_MiB\n")
        stream.flush()
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                                    "--format=csv,noheader,nounits", "-l", "5"],
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            result = run_case(args.n, args.a, args.wppm, args.outdir,
                              variable_steps=not args.fixed_steps, linear_check=args.linear_check,
                              robustness_records=args.robustness_records, export_path=args.export_npz,
                              production_stop=args.production_stop)
        finally:
            if sampler.poll() is None:
                sampler.terminate()
                sampler.wait(timeout=10)
    if result["status"] != "COMPLETE" or (args.export_npz is not None and result["export"]["status"] != "PASS"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
