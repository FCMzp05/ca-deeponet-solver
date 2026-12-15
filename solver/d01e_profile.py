#!/usr/bin/env python3
"""Kernel continuation, input capture, fixed-input timing and independent counted replay."""

import argparse
import csv
import json
from pathlib import Path
import resource
import subprocess
import time

from d01_q4 import environment, gather, jax, jnp, np
from d01c_kernels import CH_ENV, L0, build_kernels, hydrogen_factor
from d01e_counted import build_counted_kernels


FIELDS = ("step", "s", "Fx", "Fy", "max_d", "max_d_node", "x_tip95", "a95", "max_cH",
          "min_Gc_factor", "Fx_nodal", "Fy_nodal", "iterations", "ds", "relative_change",
          "u_residual", "c_residual", "projection_residual", "d_residual", "elapsed_s")
STATE_FIELDS = ("u", "d", "c", "H", "sigma_node")
DIAGNOSTIC_FIELDS = ("eu", "ed", "ec", "ru", "rc", "rprojection", "rd")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def save_arrays(path, **arrays):
    # Files are opened in exclusive-create mode so np.savez never overwrites existing results.
    with path.open("xb") as stream:
        np.savez_compressed(stream, **{key: np.asarray(value) for key, value in arrays.items()})


def read_curve(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def load_state(path):
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["N"]) != 384 or float(archive["a"]) != 0.5 or float(archive["wppm"]) != 1.0:
            raise ValueError("Profiling requires N=384, a=0.5, wppm=1")
        state = tuple(jnp.asarray(archive[key]) for key in STATE_FIELDS)
        s = float(archive["s"])
    jax.block_until_ready(state)
    return state, s


def save_input(outdir, name, inputs, step, count, accepted_s):
    path = outdir / (name + ".npz")
    save_arrays(path, **dict(zip(STATE_FIELDS, inputs[:5])), target=inputs[5],
                step=step, iteration=count, accepted_s=accepted_s, N=384, a=0.5, wppm=1.0)
    return dict(name=name, path=str(path), step=step, iteration=count,
                target=float(inputs[5]), accepted_s=accepted_s)


def build_old_iteration(kernels):
    free_u, cb, wppm = kernels["free_u"], CH_ENV, 1.0

    @jax.jit
    def iteration(ui, di, ci, hi, sigma_old, s):
        unew, ur = kernels["solve_u"](di, s, ui)
        sigma_cell, hnew = kernels["update_fields"](unew, di, hi)
        sigma_new, pr = kernels["project"](sigma_cell, sigma_old)
        if wppm == 0.:
            cnew, cr = jnp.zeros_like(ci), jnp.array(0.)
            factor = jnp.ones_like(hi)
        else:
            cnew, cr = kernels["solve_c"](sigma_new, cb, ci)
            factor = hydrogen_factor(jnp.mean(gather(cnew), axis=2))
        dnew, dr = kernels["solve_d"](hnew, factor, di)
        eu = jnp.linalg.norm(free_u * (unew - ui)) / jnp.maximum(jnp.linalg.norm(free_u * unew), 1e-30)
        ed = jnp.linalg.norm(dnew - di) / jnp.maximum(jnp.linalg.norm(dnew), 1e-30)
        ec = jnp.linalg.norm(cnew - ci) / jnp.maximum(jnp.linalg.norm(cnew), 1e-30)
        return unew, dnew, cnew, hnew, sigma_new, jnp.stack((eu, ed, ec, ur, cr, pr, dr))

    return iteration


def build_statistics(kernels):
    n, a, active = 384, 0.5, kernels["active"]
    xc = (jnp.arange(n) + 0.5) / n
    xc, yc = jnp.meshgrid(xc, xc, indexing="xy")
    xright = xc + 0.5 / n

    @jax.jit
    def statistics(ui, di, ci):
        dm = jnp.mean(gather(di), axis=2)
        cm = jnp.mean(gather(ci), axis=2)
        fractured = active & (xc >= a - 2 * L0) & (jnp.abs(yc - 0.5) <= 4 * L0) & (dm >= 0.95)
        tip = jnp.max(jnp.where(fractured, xright, a))
        factor = hydrogen_factor(cm)
        max_d = jnp.max(jnp.where(active, dm, 0.))
        max_c = jnp.max(jnp.where(active, cm, 0.))
        min_f = jnp.min(jnp.where(active, factor, 1.))
        traction, nodal_top, _ = kernels["reaction"](ui, di)
        return jnp.concatenate((traction, jnp.array([max_d, jnp.max(di), tip, tip-a, max_c, min_f]), nodal_top))

    return statistics


@jax.jit
def difference_values(reference, candidate):
    delta = candidate - reference
    return jnp.stack((jnp.max(jnp.abs(delta)),
                      jnp.linalg.norm(delta) / jnp.maximum(jnp.linalg.norm(reference), 1e-30),
                      jnp.max(jnp.abs(delta)) / jnp.maximum(jnp.max(jnp.abs(reference)), 1e-30)))


def differences(reference, candidate):
    values = np.asarray(jax.device_get(difference_values(reference, candidate))).tolist()
    return dict(zip(("max_abs", "relative_L2", "max_abs_over_reference_max"), values))


def measure(function, inputs, repeats=3):
    # Fixed inputs with warm-up outside the timer; each timing waits for all outputs and replays do not reuse previous outputs.
    jax.block_until_ready(inputs)
    warmup_started = time.perf_counter()
    output = function(*inputs)
    jax.block_until_ready(output)
    warmup_s = time.perf_counter() - warmup_started
    launches, waits, totals = [], [], []
    for _ in range(repeats):
        start = time.perf_counter()
        output = function(*inputs)
        launched = time.perf_counter()
        jax.block_until_ready(output)
        ready = time.perf_counter()
        launches.append(launched - start)
        waits.append(ready - launched)
        totals.append(ready - start)
    timing = dict(repeats=repeats, warmup_including_possible_jit_s=warmup_s,
                  total_s=totals, median_s=float(np.median(totals)),
                  launch_return_s=launches, median_launch_return_s=float(np.median(launches)),
                  wait_until_ready_s=waits, median_wait_until_ready_s=float(np.median(waits)))
    return output, timing


def compare_reference(reference_dir, outdir, state, last_s, prefix_step):
    reference_curve = read_curve(reference_dir / "curve.csv")
    continued_curve = read_curve(outdir / "continuation.csv")
    expected = [row for row in reference_curve if row["step"] > prefix_step]
    by_step = {int(row["step"]): row for row in expected}
    common = [(row, by_step[int(row["step"])]) for row in continued_curve if int(row["step"]) in by_step]
    metrics = {}
    for key in FIELDS:
        if key in ("step", "elapsed_s") or not common:
            continue
        actual = np.array([row[key] for row, _ in common])
        reference = np.array([row[key] for _, row in common])
        metrics[key] = dict(max_abs=float(np.max(np.abs(actual-reference))),
                            relative_L2=float(np.linalg.norm(actual-reference) / max(np.linalg.norm(reference), 1e-30)))
    with np.load(reference_dir / "final_state.npz", allow_pickle=False) as archive:
        reference_s = float(archive["s"])
        state_metrics = {key: differences(jnp.asarray(archive[key]), value)
                         for key, value in zip(STATE_FIELDS[:4], state[:4])}
    return dict(reference_dir=str(reference_dir), purpose="Unchanged-kernel continuation diagnostic; not a new-variant AG",
                reference_last_s=reference_s, actual_last_s=last_s, last_s_abs_difference=abs(last_s-reference_s),
                same_suffix_step_sequence=([int(row["step"]) for row in continued_curve] ==
                                           [int(row["step"]) for row in expected]),
                common_rows=len(common), reference_suffix_rows=len(expected), actual_suffix_rows=len(continued_curve),
                curve=metrics, final_state=state_metrics)


def continue_old(gold_dir, outdir, reference_dir, kernels, started):
    summary = json.loads((gold_dir / "summary.json").read_text(encoding="utf-8"))
    prefix = read_curve(gold_dir / "curve.csv")
    if summary["status"] != "COMPLETE" or summary["ds_halvings"] != 0 or summary["rejected_attempts"]:
        raise ValueError("Resume requires complete gold with ds_halvings=0 and no rejected attempts")
    if summary.get("forced_accepts") != 0 or not prefix:
        raise ValueError("Gold prefix must contain accepted rows and zero forced accepts")
    state, s = load_state(gold_dir / "final_state.npz")
    step = int(summary["accepted_steps"])
    if step != int(prefix[-1]["step"]) or abs(s-prefix[-1]["s"]) > 1e-14 or abs(s-0.003) > 1e-14:
        raise ValueError("Gold state, summary and curve must end at the same s=0.003 step")
    if abs(float(summary["last_s"])-s) > 1e-14 or any(abs(row["ds"]-1e-5) > 1e-14 for row in prefix[1:]):
        raise ValueError("Gold prefix does not support base-step policy reconstruction")
    prefix_step, initial_s = step, s
    iteration = build_old_iteration(kernels)
    statistics = build_statistics(kernels)
    compile_started = time.perf_counter()
    iteration = iteration.lower(*state, s+1e-5).compile()
    statistics = statistics.lower(*state[:3]).compile()
    jit_s = time.perf_counter()-compile_started
    elastic_state, elastic_s = load_state(gold_dir / "elastic_state.npz")
    if abs(elastic_s-0.001) > 1e-14:
        raise ValueError("Elastic checkpoint must be the accepted s=0.001 state")
    captures = [save_input(outdir, "elastic_input", (*elastic_state, elastic_s+1e-5), 101, 1, elastic_s)]
    del elastic_state
    ds, streak, retried, halvings = 1e-5, 0, False, 0
    attempts, accepted_iterations = [], []
    status, reason = "RUNNING", ""
    print(f"PROFILE_CONTINUE_START step={step} s={s:.12g} jit_s={jit_s:.6f}", flush=True)
    with (outdir / "continuation.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        while s < 0.0065-1e-14:
            target = min(s+ds, 0.0065)
            ui, di, ci, hi, sigma_i = state
            residuals, candidates = [], []
            for count in range(1, 1001):
                last_input = (ui, di, ci, hi, sigma_i, target)
                if (step+1, count) in ((383, 1), (384, 100), (384, 300)):
                    candidates.append((f"step{step+1}_iteration{count}_input", last_input, count))
                ui, di, ci, hi, sigma_i, diagnostic = iteration(*last_input)
                values = np.asarray(jax.device_get(diagnostic)).tolist()
                residuals.append(values)
                eu, ed, ec, ur, cr, pr, dr = values
                linear_ok = np.all(np.isfinite(values)) and max(ur, cr, pr, dr) <= 1e-7
                if not linear_ok or (count >= 2 and max(eu, ed, ec) < 1e-4):
                    break
                if count % 100 == 0:
                    print(f"ITER step={step+1} s={target:.9g} count={count} change={max(eu,ed,ec):.6e} "
                          f"elapsed_s={time.perf_counter()-started:.3f}", flush=True)
            converged = linear_ok and count >= 2 and max(eu, ed, ec) < 1e-4
            if not converged:
                trial_stats = np.asarray(statistics(ui, di, ci)).tolist()
                attempts.append(dict(accepted_s=s, trial_s=target, ds=ds, iterations=count,
                                     max_d=trial_stats[2], max_d_node=trial_stats[3],
                                     residual_columns=DIAGNOSTIC_FIELDS, residuals=residuals))
                print(f"REJECT step={step+1} s={target:.9g} ds={ds:.9g} iterations={count} "
                      f"change={max(eu,ed,ec):.6e} ru={ur:.6e} rc={cr:.6e} rp={pr:.6e} rd={dr:.6e}", flush=True)
                # All uncommitted step state is discarded; the lower bounds of H and d follow the accepted-state rollback.
                if ds <= 1e-6+1e-15:
                    status, reason = "STOPPED", "No convergence at minimum ds=1e-6; trial rolled back"
                    break
                ds = max(ds/2., 1e-6)
                halvings += 1
                streak, retried = 0, True
                continue
            previous_s = s
            state = (ui, di, ci, hi, sigma_i)
            s, step = target, step+1
            accepted_iterations.append(count)
            streak = 0 if retried else streak+1
            retried = False
            stats = np.asarray(statistics(ui, di, ci)).tolist()
            writer.writerow((step, s, *stats, count, ds, max(eu, ed, ec), ur, cr, pr, dr,
                             time.perf_counter()-started))
            stream.flush()
            for name, inputs, capture_count in candidates:
                captures.append(save_input(outdir, name, inputs, step, capture_count, previous_s))
            if step % 10 == 0 or count > 20 or ds < 1e-5:
                print(f"ACCEPT step={step} s={s:.9g} Fy={stats[1]:.9g} max_d={stats[2]:.6g} "
                      f"x_tip95={stats[4]:.9g} iterations={count} ds={ds:.3g} "
                      f"elapsed_s={time.perf_counter()-started:.3f}", flush=True)
            if stats[5] >= 0.45:
                captures.append(save_input(outdir, "last_accepted_iteration_input", last_input, step, count, previous_s))
                status, reason = "COMPLETE", "Reached a95>=0.45"
                break
            if streak >= 10 and ds < 1e-5:
                ds = min(2*ds, 1e-5)
                streak = 0
        else:
            status, reason = "COMPLETE", "Reached s=0.0065"
            captures.append(save_input(outdir, "last_accepted_iteration_input", last_input, step, count, previous_s))
    final_stats = np.asarray(statistics(*state[:3])).tolist()
    save_arrays(outdir / "final_state.npz", **dict(zip(STATE_FIELDS, state)), active=kernels["active"],
                s=s, N=384, a=0.5, wppm=1.0, ds=ds, streak=streak, retried=retried, step=step)
    result = dict(status=status, reason=reason, gold_dir=str(gold_dir), prefix_steps=prefix_step,
                  prefix_last_s=initial_s, accepted_steps=step, continuation_steps=step-prefix_step,
                  last_s=s, max_d=final_stats[2], max_d_node=final_stats[3], x_tip95=final_stats[4],
                  ds_halvings=halvings, forced_accepts=0, rejected_attempts=attempts,
                  iterations_total=sum(accepted_iterations), iterations_max=max(accepted_iterations, default=0),
                  iterations_median=float(np.median(accepted_iterations)) if accepted_iterations else None,
                  explicit_jit_s=jit_s, wall_s=time.perf_counter()-started, captures=captures,
                  restored_policy=dict(ds=1e-5, streak=0, retried=False,
                                       basis="Asserted zero prefix halvings/rejections; streak irrelevant at base ds until a rejection resets it"))
    result["reference_comparison"] = compare_reference(reference_dir, outdir, state, s, prefix_step)
    write_json(outdir / "continuation_summary.json", result)
    print(f"PROFILE_CONTINUE_END status={status} steps={step} s={s:.12g} halvings={halvings} forced_accepts=0", flush=True)
    return result, iteration


def profile_input(capture, kernels, counted, iteration):
    with np.load(capture["path"], allow_pickle=False) as archive:
        inputs = tuple(jnp.asarray(archive[key]) for key in STATE_FIELDS)+(float(archive["target"]),)
    ui, di, ci, hi, sigma_old, target = inputs
    timings = {}
    fused, timings["fused_iteration"] = measure(iteration, inputs)
    u_out, timings["solve_u"] = measure(kernels["solve_u"], (di, target, ui))
    unew, ur = u_out
    fields, timings["update_fields"] = measure(kernels["update_fields"], (unew, di, hi))
    sigma_cell, hnew = fields
    projected, timings["project"] = measure(kernels["project"], (sigma_cell, sigma_old))
    sigma_new, pr = projected
    concentration, timings["solve_c"] = measure(kernels["solve_c"], (sigma_new, CH_ENV, ci))
    cnew, cr = concentration
    factor_kernel = jax.jit(lambda value: hydrogen_factor(jnp.mean(gather(value), axis=2)))
    factor, timings["factor"] = measure(factor_kernel, (cnew,))
    damage, timings["solve_d"] = measure(kernels["solve_d"], (hnew, factor, di))
    dnew, dr = damage
    split_outputs = (unew, dnew, cnew, hnew, sigma_new)
    fused_split = {key: differences(value, split) for key, value, split in zip(STATE_FIELDS, fused[:5], split_outputs)}
    stage_names = ("solve_u", "update_fields", "project", "solve_c", "factor", "solve_d")
    split_sum = sum(timings[name]["median_s"] for name in stage_names)
    fractions = {name: timings[name]["median_s"]/split_sum for name in stage_names}
    # Only the 7 scalars already available are transferred first; repeated cached transfers are listed separately so waiting is not counted as Python overhead.
    get_started = time.perf_counter()
    diagnostic = np.asarray(jax.device_get(fused[-1])).tolist()
    first_ready_get_s = time.perf_counter()-get_started
    cached_gets = []
    for _ in range(20):
        get_started = time.perf_counter()
        np.asarray(jax.device_get(fused[-1])).tolist()
        cached_gets.append(time.perf_counter()-get_started)
    blocking_gets, launch_gets, total_gets = [], [], []
    for _ in range(3):
        start = time.perf_counter()
        replay = iteration(*inputs)
        launch = time.perf_counter()
        np.asarray(jax.device_get(replay[-1])).tolist()
        got = time.perf_counter()
        jax.block_until_ready(replay)
        launch_gets.append(launch-start)
        blocking_gets.append(got-launch)
        total_gets.append(time.perf_counter()-start)
    host_timing = dict(ready_diagnostic_first_get_s=first_ready_get_s,
                       ready_diagnostic_cached_get_s=cached_gets,
                       ready_diagnostic_cached_get_median_s=float(np.median(cached_gets)),
                       fused_launch_return_s=launch_gets, not_ready_device_get_including_gpu_wait_s=blocking_gets,
                       fused_plus_get_total_s=total_gets,
                       launch_plus_ready_get_fraction=(timings["fused_iteration"]["median_launch_return_s"]+first_ready_get_s)
                                                     / timings["fused_iteration"]["median_s"],
                       note="Not-ready device_get includes GPU solver wait; ready/cached get and launch return are host-side measurements, not pure Python instruction time")
    solve_inputs = {"solve_u": (di, target, ui), "project": (sigma_cell, sigma_old),
                    "solve_c": (sigma_new, CH_ENV, ci), "solve_d": (hnew, factor, di)}
    old_outputs = {"solve_u": u_out, "project": projected, "solve_c": concentration, "solve_d": damage}
    maxiters = {"solve_u": 10000, "project": 1000, "solve_c": 10000, "solve_d": 5000}
    counts, mismatch = {}, []
    # Each replica uses the same inputs as its kernel; replica outputs are not passed to the next sub-problem.
    for name, arguments in solve_inputs.items():
        value, residual, k, breakdown = jax.block_until_ready(counted[name](*arguments))
        residual, k, breakdown = float(residual), int(k), int(breakdown)
        delta = differences(old_outputs[name][0], value)
        old_residual = float(old_outputs[name][1])
        counts[name] = dict(k=k, iterations=k if k >= 0 else None, breakdown=breakdown,
                            explicit_residual=residual, original_explicit_residual=old_residual,
                            residual_abs_difference=abs(residual-old_residual), field_difference=delta,
                            internal_operator_calls=(1+(2 if name == "solve_c" else 1)*k) if k >= 0 else None,
                            explicit_residual_operator_calls=1, iteration_limit=maxiters[name])
        finite = np.isfinite([residual, old_residual, *delta.values()]).all()
        if (not finite or breakdown != 0 or k < 0 or residual > 1e-7 or old_residual > 1e-7
                or delta["relative_L2"] > 1e-8 or delta["max_abs_over_reference_max"] > 1e-8):
            mismatch.append(name)
    result = dict(capture=capture, status="STOPPED" if mismatch else "COMPLETE",
                  mismatch_solvers=mismatch, diagnostic_columns=DIAGNOSTIC_FIELDS, fused_diagnostic=diagnostic,
                  timings=timings, split_sum_s=split_sum, split_stage_fractions=fractions,
                  dominant_split_stage=max(fractions, key=fractions.get), fused_vs_split_fields=fused_split,
                  host_timing=host_timing, counts=counts,
                  mismatch_guard="Nonfinite/breakdown, residual >1e-7, or relative L2/normalized max difference >1e-8; diagnostic guard, not AG",
                  timing_note="Old kernels only; fixed inputs; 3 repeats after warmup; all output leaves ready; split sum has extra launch/barrier/fusion boundaries")
    if mismatch:
        return result
    preparations = {"solve_u": ("prepare_u", "matvec_u"), "project": ("prepare_project", "matvec_scalar"),
                    "solve_c": ("prepare_c", "matvec_c"), "solve_d": ("prepare_d", "matvec_scalar")}
    matvecs = {}
    for name, (prepare_name, matvec_name) in preparations.items():
        matrix, rhs, initial, diagonal = jax.block_until_ready(counted[prepare_name](*solve_inputs[name]))
        output, timing = measure(counted[matvec_name], (matrix, initial), repeats=30)
        logical_bytes = matrix.nbytes+initial.nbytes+output.nbytes
        bandwidth = logical_bytes/timing["median_s"]/1e9
        matvecs[name] = dict(timing=timing, matrix_bytes=matrix.nbytes, x_bytes=initial.nbytes,
                             y_bytes=output.nbytes, logical_minimum_bytes=logical_bytes,
                             effective_GB_per_s=bandwidth, fraction_of_nominal_504_GB_per_s=bandwidth/504.0,
                             note="Dynamic matrix argument; preparation/JIT excluded; matrix+x+y logical estimate, not measured DRAM traffic; caches and intermediate accesses excluded")
        del matrix, rhs, initial, diagonal, output
    result["matvecs"] = matvecs
    return result


def gpu_sample_summary(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    utilization, memory = [], []
    for row in rows:
        util = (row.get("utilization_gpu_percent") or "").strip()
        used = (row.get("memory_used_MiB") or "").strip()
        if util.replace(".", "", 1).isdigit():
            utilization.append(float(util))
        if used.replace(".", "", 1).isdigit():
            memory.append(float(used))
    return dict(path=str(path), samples=len(rows), interval_s=5,
                utilization_gpu_percent_mean=float(np.mean(utilization)) if utilization else None,
                utilization_gpu_percent_max=max(utilization, default=None),
                total_gpu_memory_used_MiB_max=max(memory, default=None),
                note="Whole-device samples include desktop memory and compile/save intervals; no other GPU job may run during this profile")


def run(gold_dir, outdir, reference_dir):
    # Raise on missing input before creating a seemingly successful result directory.
    for path in (gold_dir / "summary.json", gold_dir / "curve.csv", gold_dir / "final_state.npz",
                 gold_dir / "elastic_state.npz", reference_dir / "curve.csv", reference_dir / "final_state.npz"):
        if not path.is_file():
            raise FileNotFoundError(f"Required profile input is missing: {path}")
    outdir.mkdir(parents=True, exist_ok=False)
    started, cpu_started = time.perf_counter(), time.process_time()
    report = dict(status="RUNNING", phase="environment", gold_dir=str(gold_dir), reference_dir=str(reference_dir),
                  scope="D01e stage1 measurement only; unchanged-kernel continuation; no acceleration variant or batch production",
                  profiles=[])
    sampler = None
    sample_path = outdir / "gpu_samples.csv"
    with sample_path.open("x", encoding="utf-8") as sample_stream:
        sample_stream.write("timestamp,index,utilization_gpu_percent,memory_used_MiB,memory_total_MiB\n")
        sample_stream.flush()
        try:
            report["environment"] = environment()
            sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                                        "--format=csv,noheader,nounits", "-l", "5"],
                                       stdout=sample_stream, stderr=subprocess.STDOUT)
            report["sampler_pid"] = sampler.pid
            kernels = build_kernels(384, 0.5)
            report["phase"] = "continuation"
            continuation, iteration = continue_old(gold_dir, outdir, reference_dir, kernels, started)
            report["continuation"] = continuation
            required = {"elastic_input", "step383_iteration1_input", "step384_iteration100_input",
                        "last_accepted_iteration_input"}
            missing = sorted(required-{capture["name"] for capture in continuation["captures"]})
            if continuation["status"] != "COMPLETE" or missing:
                report.update(status="STOPPED", reason="Continuation failed or required representative inputs were not captured",
                              missing_captures=missing)
            else:
                report["phase"] = "fixed_input_profile"
                counted = build_counted_kernels(384, 0.5)
                for capture in continuation["captures"]:
                    profiled = profile_input(capture, kernels, counted, iteration)
                    report["profiles"].append(profiled)
                    write_json(outdir / (capture["name"]+"_profile.json"), profiled)
                    print(f"PROFILE_STATE name={capture['name']} status={profiled['status']} "
                          f"fused_s={profiled['timings']['fused_iteration']['median_s']:.6f} "
                          f"dominant={profiled['dominant_split_stage']} "
                          f"k_u={profiled['counts']['solve_u']['k']} k_c={profiled['counts']['solve_c']['k']} "
                          f"k_p={profiled['counts']['project']['k']} k_d={profiled['counts']['solve_d']['k']}", flush=True)
                    if profiled["status"] != "COMPLETE":
                        report.update(status="STOPPED", reason="Counted replay differs from unchanged kernels; stop before optimization")
                        break
                else:
                    report.update(status="COMPLETE", reason="Unchanged-kernel profiling and counted replay completed")
                report["phase"] = "finished"
        except Exception as error:
            report.update(status="STOPPED", reason=f"{type(error).__name__}: {error}")
            raise
        finally:
            # Terminate only the monitor process created by this script, never other processes by name.
            if sampler is not None:
                if sampler.poll() is None:
                    sampler.terminate()
                    try:
                        sampler.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        sampler.kill()
                        sampler.wait(timeout=10)
                report["sampler_returncode"] = sampler.returncode
            sample_stream.flush()
            wall_s = time.perf_counter()-started
            report["resources"] = dict(wall_s=wall_s,
                                       cpu_average_cores=(time.process_time()-cpu_started)/max(wall_s, 1e-30),
                                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                       gpu_memory=jax.devices()[0].memory_stats() if "environment" in report else None,
                                       gpu_samples=gpu_sample_summary(sample_path))
            write_json(outdir / "profile.json", report)
            print(f"PROFILE_END status={report['status']} wall_s={wall_s:.6f} reason={report.get('reason', '')}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="D01e unchanged-kernel continuation and fixed-input GPU profiling")
    parser.add_argument("--gold-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, default=Path("results/d01c_gpu_hydrogen"))
    args = parser.parse_args()
    result = run(args.gold_dir, args.outdir, args.reference_dir)
    if result["status"] != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
