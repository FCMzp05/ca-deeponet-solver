#!/usr/bin/env python3
"""Device-side staggered driver with an oblique notch, mixed-mode loading and a right-edge through-crack stop."""

import argparse
from contextlib import ExitStack, nullcontext
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import resource
import subprocess
import time

from d01e_run import (
    CH_ENV, CURVE_FIELDS, DIAGNOSTIC_FIELDS, EXTRA_FIELDS, SOLVER_NAMES,
    environment, jax, jnp, np, parse_payload,
)
from d01_q4 import gather
from d01f_run import POLICY_FIELDS, build_step_kernels, save_state
from d03_kernels import MG_COARSE_N, build_grid_kernels


PERTURBATION_EPSILONS = (1e-15, 1e-14, 1e-12)
PERTURBATION_SEED = 20261119
STEP_WALL_LIMIT_S = 1800
GMRES_NORM_FIELDS = ("initial_norm_r", "initial_norm_Mr", "final_norm_r", "final_norm_Mr",
                     "bicg_true_relative_at_fallback", "bicg_code_at_fallback")


@jax.jit
def right_edge_damage(d):
    # Arithmetic mean of the four cell corners, rightmost column only; independent of crack position and direction.
    return jnp.max(jnp.mean(gather(d[:, -2:]), axis=2))


def build_d05_damage_statistics(active, horizontal_damage, locate_max=False):
    n = active.shape[1]
    column_right = jnp.arange(1, n+1, dtype=jnp.float64)/n

    @jax.jit
    def measure(d):
        cell_damage = jnp.mean(gather(d), axis=2)
        damaged = active & (cell_damage >= 0.5)
        front_x = jnp.max(jnp.where(jnp.any(damaged, axis=0), column_right, 0.0))
        result = jnp.stack((right_edge_damage(d), front_x))
        if horizontal_damage is not None:
            result = jnp.concatenate((result, horizontal_damage(d)))
        if locate_max:
            peak = jnp.argmax(jnp.where(active, cell_damage, -jnp.inf))
            result = jnp.append(result, peak)
        return result

    return measure


@jax.jit
def cell_fields(d, sigma):
    return jnp.mean(gather(d), axis=2), jnp.mean(gather(sigma), axis=2)


def save_mirror_states(path, snapshots, terminal_step, sc):
    # Accepted steps are stored in ascending load order; min keeps the earlier step on ties.
    targets = [0.5*sc, 0.8*sc, snapshots[-1][1]]
    selected = [min(snapshots, key=lambda row: abs(row[1]-target)) for target in targets[:2]]
    selected.append(snapshots[-1])
    steps, loads, counts, max_d, diagnostic, damage, concentration, uy, histories = zip(*selected)
    residual_history = np.zeros((3, max(counts), len(DIAGNOSTIC_FIELDS)), dtype=np.float64)
    for index, (count, history) in enumerate(zip(counts, histories)):
        residual_history[index, :count] = history
    with path.open("xb") as stream:
        np.savez_compressed(stream, labels=("half", "eighty_percent", "last_prepeak"), step=steps,
                            s=loads, target_s=targets, count=counts, max_d=max_d, diagnostic=diagnostic,
                            diagnostic_columns=DIAGNOSTIC_FIELDS, residual_history=residual_history,
                            d=damage, c=concentration, uy=uy, terminal_step=terminal_step, s_c=sc)


def run_blocked_attempt(kernels, state, target, started, trace_file, *, trace_on_failure=False):
    from d03_stagger import FRONT_FIELDS, STAGGER_BLOCK, STAGGER_MAX

    initialize, advance, finalize, front = kernels
    carry = initialize(state)
    rows, timed_out = [], False
    count, converged = 0, False
    with ExitStack() as resources:
        trace_writer = None
        while time.perf_counter() - started < STEP_WALL_LIMIT_S:
            carry, control = advance(carry, target)
            count, converged, linear_ok = np.asarray(control).tolist()
            timed_out = time.perf_counter() - started >= STEP_WALL_LIMIT_S
            if trace_on_failure and (timed_out or count == STAGGER_MAX or count % STAGGER_BLOCK == 0):
                rows.append(np.asarray(front(carry)).tolist())
            elif trace_file is not None and not trace_on_failure and count > 0 and count % STAGGER_BLOCK == 0:
                row = np.asarray(front(carry)).tolist()
                if trace_writer is None:
                    rows.append(row)
                    if count >= 1000:
                        trace_stream = resources.enter_context(trace_file.open("x", encoding="utf-8", newline=""))
                        trace_writer = csv.writer(trace_stream)
                        trace_writer.writerow(FRONT_FIELDS)
                        trace_writer.writerows(rows)
                        trace_stream.flush()
                else:
                    trace_writer.writerow(row)
                    trace_stream.flush()
                if count >= 1000:
                    print(f"FRONT iteration={int(count)} target_s={target:.9g} elapsed_s={time.perf_counter()-started:.3f}", flush=True)
            if converged or not linear_ok or count >= STAGGER_MAX or timed_out:
                break
    trial, payload, histories = jax.block_until_ready(finalize(carry))
    timed_out = timed_out or time.perf_counter() - started >= STEP_WALL_LIMIT_S
    if trace_on_failure and (timed_out or (count == STAGGER_MAX and not converged)):
        if not rows or rows[-1][0] != count:
            rows.append(np.asarray(front(carry)).tolist())
        with trace_file.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FRONT_FIELDS)
            writer.writerows(rows)
    return trial, payload, histories, timed_out


def gmres_observation(telemetry):
    _, iterations, norms, estimates, checkpoints = jax.device_get(telemetry)

    def finite(value):
        return float(value) if math.isfinite(value) else None

    return dict(last_call_iterations=int(iterations),
                **dict(zip(GMRES_NORM_FIELDS, map(finite, norms))),
                arnoldi_estimated_relative_residuals=[finite(x) for x in estimates[:int(iterations)]],
                true_residual_history=[dict(iteration=int(k), relative=finite(value))
                                       for k, value in checkpoints if k >= 0.])


def save_grid_prepeak(path, accepted, active, *, n, a, gamma, wppm):
    from d05_peclet import measure_peclet

    state, step, s, count = accepted
    # Measure the FP64 stress gradient at the Gauss points of the hydrogen drift term; only the required channels are compressed on disk.
    peclet = measure_peclet(state[4], active)
    d, c, sigma_node, active_host = jax.device_get((state[1], state[2], state[4], active))
    with path.open("xb") as stream:
        np.savez_compressed(stream, d=np.asarray(d, dtype=np.float32), c=np.asarray(c, dtype=np.float32),
                            sigma_node=np.asarray(sigma_node, dtype=np.float32), active=active_host,
                            N=n, a=a, gamma=gamma, wppm=wppm, step=step, s=s, iterations=count)
    return dict(artifact=path.name, step=step, s=s, iterations=count, **peclet)


def run_case(n, a, psi, wppm, outdir, *, symmetric=False, sample_initiation=False, sample_mirror=False,
             perturbation_epsilon=None, terminal_observer=None, summary_only=False, max_stagger=1000,
             trace_front=False, d05=False, gamma=None, first_step_only=False, save_damage=False,
             hydrogen_restarts=False, half_damage_observer=None, hydrogen_gmres=False,
             peclet_step=None, peclet_trial_s=None, peclet_reference_loads=None, grid_prepeak=False,
             capture_payload=None, capture_frames=True, progress_path=None, initiation_guard=False,
             stop_at_initiation=False):
    capture = capture_payload is not None
    export_enabled = capture and capture_frames
    if (initiation_guard and (not capture or gamma is None)) or (stop_at_initiation and not initiation_guard):
        raise ValueError("Initiation checks require in-memory D05 shear capture")
    if capture and (not d05 or outdir is not None or not summary_only or first_step_only or save_damage or
                    sample_initiation or half_damage_observer is not None or grid_prepeak or
                    peclet_step is not None or peclet_trial_s is not None or peclet_reference_loads is not None):
        raise ValueError("In-memory capture supports only complete D05 runs without separate artifacts")
    if sample_mirror and not symmetric:
        raise ValueError("Mirror snapshots require the symmetric test boundary condition")
    if sample_mirror and summary_only:
        raise ValueError("Summary-only validation cannot save mirror snapshots")
    if perturbation_epsilon is not None and not (
            symmetric and n == 384 and a == .5 and psi == 15. and wppm in (0., 1.)
            and perturbation_epsilon in PERTURBATION_EPSILONS and not sample_initiation and not sample_mirror):
        raise ValueError("Perturbation is restricted to the six D03 V2 sensitivity cases without other snapshots")
    if terminal_observer is not None and perturbation_epsilon is None and not d05:
        raise ValueError("The terminal observer requires an initial-guess perturbation case")
    if d05 and (psi != 0. or max_stagger != 8000 or not summary_only or trace_front or symmetric or
                perturbation_epsilon is not None or sample_mirror):
        raise ValueError("D05 requires a horizontal notch, cap 8000 and summary-only output")
    if not d05 and (gamma is not None or first_step_only or save_damage):
        raise ValueError("Shear, first-step checks and damage-only export require D05 mode")
    if hydrogen_restarts and not d05:
        raise ValueError("Hydrogen restart validation requires D05 mode")
    if hydrogen_gmres and not hydrogen_restarts:
        raise ValueError("Hydrogen GMRES fallback requires the BiCGStab restart path")
    if half_damage_observer is not None and (not d05 or wppm != 0. or first_step_only):
        raise ValueError("Half-load damage observations require a complete D05 air case")
    if grid_prepeak and (not d05 or n not in (384, 512) or a != .5 or first_step_only or
                         (gamma, wppm) not in ((1., 0.), (1., 1.), (1.5, 1.), (2., 0.), (2., 1.)) or
                         peclet_trial_s is not None or peclet_reference_loads is not None or
                         (peclet_step is not None and (n != 384 or wppm != 1.))):
        raise ValueError("Grid prepeak capture is limited to the five D05 mesh pairs and N=384 hydrogen prefix replays")
    replay_loads = None
    if peclet_reference_loads is not None:
        if (not d05 or (n, a, psi, gamma, wppm) != (384, .5, 0., 1.5, 1.) or
                not hydrogen_restarts or hydrogen_gmres or peclet_step is not None or peclet_trial_s is None or
                first_step_only or terminal_observer is not None or half_damage_observer is not None):
            raise ValueError("Peclet replay requires the D05 R1 gamma=1.5 hydrogen case and an exact trial load")
        replay_loads = tuple(float(load) for load in peclet_reference_loads)
        if replay_loads and replay_loads[0] == 0.:
            replay_loads = replay_loads[1:]
        if (not replay_loads or not 0. < replay_loads[0] or
                any(not math.isfinite(load) for load in replay_loads) or
                any(right <= left for left, right in zip(replay_loads, replay_loads[1:])) or
                not replay_loads[-1] < peclet_trial_s <= .0065):
            raise ValueError("Peclet replay requires strictly increasing accepted loads below the queried trial")
    peclet_requested = peclet_step is not None or peclet_trial_s is not None
    if peclet_requested:
        if (not d05 or wppm <= 0. or first_step_only or
                (peclet_step is not None and peclet_step < 1) or
                (peclet_trial_s is not None and not 0. < peclet_trial_s <= .0065)):
            raise ValueError("Peclet observations require a D05 hydrogen load at a valid step or trial")
        from d05_peclet import measure_peclet
    if max_stagger not in (1000, 8000) or (max_stagger == 8000 and (symmetric or perturbation_epsilon is not None)):
        raise ValueError("The 8000-iteration cap is not available for the symmetric or perturbation tests")
    if trace_front and (n, a, psi, wppm, max_stagger) != (384, .5, 20., 0., 8000):
        raise ValueError("Front tracing is only available for the reference front-tracing case")
    started, cpu_started = time.perf_counter(), time.process_time()
    environment_info = environment()
    cb = CH_ENV*wppm
    kernels = build_grid_kernels(n, a, psi, symmetric=symmetric, gamma=gamma,
                                 hydrogen_restarts=hydrogen_restarts, hydrogen_gmres=hydrogen_gmres)
    perturbation_factors, perturbation = None, None
    if perturbation_epsilon is not None:
        # Uses the same FP64 scalar nodal field; constrained components keep their values so the solver can apply the target load boundary values.
        generator = np.random.Generator(np.random.PCG64(PERTURBATION_SEED))
        random_field = generator.uniform(-1.0, 1.0, size=(n+1, n+1))
        perturbation_factors = 1.0 + perturbation_epsilon * jnp.asarray(random_field)[..., None] * kernels["free_u"]
        perturbation = dict(epsilon=perturbation_epsilon, seed=PERTURBATION_SEED, generator="NumPy PCG64",
                            field_sha256=hashlib.sha256(random_field.astype("<f8", copy=False).tobytes()).hexdigest(),
                            convention="One FP64 scalar per node shared by ux and uy; free displacement DOFs only")
        print(f"D03_PERTURBATION {json.dumps(perturbation, sort_keys=True)}", flush=True)
    u = jnp.zeros((n+1, n+1, 2))
    d = jnp.zeros((n+1, n+1))
    c = cb*kernels["crack_nodes"].astype(jnp.float64)
    history, sigma_node = jnp.zeros((n, n)), jnp.zeros_like(d)
    state = (u, d, c, history, sigma_node)
    iteration, statistics, device_step = build_step_kernels(
        kernels, n, a, wppm, hydrogen_restarts=hydrogen_restarts, hydrogen_gmres=hydrogen_gmres)
    compile_started = time.perf_counter()
    blocked = None
    if max_stagger == 8000:
        from d03_stagger import build_staggered_step

        initialize, advance, finalize, front = build_staggered_step(
            iteration, statistics, kernels["active"], hydrogen_restarts=hydrogen_restarts, hydrogen_gmres=hydrogen_gmres)
        initialize = initialize.lower(state).compile()
        carry = initialize(state)
        blocked = (initialize, advance.lower(carry, 1e-5).compile(), finalize.lower(carry).compile(),
                   front.lower(carry).compile() if trace_front or d05 else None)
        del carry
    else:
        device_step = device_step.lower(state, 1e-5).compile()
    statistics = statistics.lower(*state[:3]).compile()
    edge_damage_kernel = (build_d05_damage_statistics(kernels["active"], kernels.get("horizontal_edge_damage"), initiation_guard)
                          if d05 else right_edge_damage)
    edge_damage = edge_damage_kernel.lower(state[1]).compile()
    if export_enabled:
        from d01f_export import downsample, write_export

        downsample_frame = jax.jit(downsample).lower(state).compile()
        export_rows = [jax.device_get(downsample_frame(state))]
    jit_s = time.perf_counter()-compile_started
    print(f"D03_START N={n} a={a} psi={psi} wppm={wppm} symmetric={symmetric} coarse={MG_COARSE_N[n]} "
          f"linear_tol=1e-9 variable_steps=True max_stagger={max_stagger} jit_s={jit_s:.6f}", flush=True)
    step, s, ds, streak, retried = 0, 0., 1e-5, 0, False
    small_step_locked, ever_rejected, cutback_at_s = False, False, None
    larger_accepted_steps = 0
    last_effective_ds, last_count, last_load_index = 0.0, 0, 0
    halvings, attempts, accepted_iterations, step_walls = 0, [], [], []
    accepted_count_totals, all_count_totals = np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
    accepted_count_maxima = np.zeros(4, dtype=np.int64)
    accepted_count_minima = np.full(4, np.iinfo(np.int64).max, dtype=np.int64)
    accepted_restarts, rejected_restarts = 0, 0
    accepted_gmres = np.zeros(2, dtype=np.int64)
    rejected_gmres = np.zeros(2, dtype=np.int64)
    gmres_diagnostics, peclet_observations = [], []
    grid_prepeak_state = None
    right_max = 0.0
    crack_edges, horizontal_maxima, d50_front_x = [], None, None
    first_step_reactions = None
    accepted_residual_maxima, all_residual_maxima = np.zeros(4), np.zeros(4)
    status, reason, prepeak_saved = "RUNNING", "", False
    long_attempt, pilot_result = None, None
    initial_stats = np.asarray(statistics(*state[:3])).tolist()
    final_stats = initial_stats
    onset_s, onset_damage, onset_cells = None, None, None
    initiation = None
    max_d_xy_curve = []

    snapshots = [(0.0, *jax.device_get(cell_fields(state[1], state[4])))] if sample_initiation else []
    half_samples = [(0., jax.device_get(state[1]))] if half_damage_observer is not None else None
    mirror_snapshots = []
    mirror_bytes = 0
    mirror_cap = min(4*1024**3, int(environment_info["memory.max"])//3) if sample_mirror else 0
    mirror_limited = False

    def record_progress(values):
        if progress_path is not None:
            temporary = progress_path.with_suffix(".step.tmp")
            with temporary.open("x", encoding="utf-8") as progress:
                json.dump(values, progress)
            temporary.replace(progress_path)

    curve_buffer = io.StringIO(newline="") if capture else None
    curve_stream = nullcontext(curve_buffer) if capture else (outdir / "curve.csv").open("x", newline="", encoding="utf-8")
    with curve_stream as stream:
        writer = csv.writer(stream)
        # In the legacy driver Fx is an edge integral; in the production (d05) driver Fx is the sum of constrained nodal reactions.
        curve_fields = (*CURVE_FIELDS[:2], "Fx_traction", *CURVE_FIELDS[3:]) if d05 else CURVE_FIELDS
        writer.writerow((*curve_fields, *EXTRA_FIELDS, *POLICY_FIELDS, "right_edge_max_d",
                         *(("Fx", "d50_front_x") if d05 else ()), *(("c_restarts",) if hydrogen_restarts else ()),
                         *(("c_gmres_calls", "c_gmres_iterations") if hydrogen_gmres else ())))
        writer.writerow((0, 0., *initial_stats, 0, 0., 0., 0., 0., 0., 0., time.perf_counter()-started,
                         *([0]*len(EXTRA_FIELDS)), 0., initial_stats[2], ds, 1e-5, 0, -1., 0, 0, right_max,
                         *((0., None) if d05 else ()), *((0,) if hydrogen_restarts else ()),
                         *((0, 0) if hydrogen_gmres else ())))
        while s < 0.0065-1e-14:
            previous_max_d = final_stats[2]
            step_ceiling = 5e-5 if step >= 5 and not small_step_locked else 1e-5
            ds = min(ds, step_ceiling)
            policy_ds = ds
            target = min(s+ds, 0.0065)
            protected_prepeak_cut = False
            # Only the required hydrogen pre-peak positions are protected; reference snapshot positions never enter target generation.
            # Ordinary steps hit within floating-point tolerance keep their actual s; loads are not rewritten for decimal display.
            replay_trial = replay_loads is not None and step == len(replay_loads)
            if replay_loads is not None:
                # Diagnostics replay accepted loads independently; the last trial is not written into the accepted state.
                target = peclet_trial_s if replay_trial else replay_loads[step]
            elif wppm == 1.0 and not prepeak_saved and s < 0.003-1e-12 and target > 0.003+1e-12:
                target, protected_prepeak_cut = 0.003, True
            effective_ds = target-s
            attempt_started = time.perf_counter()
            # Each attempt starts from the last accepted state and changes only the initial displacement guess; rollback still uses the accepted state.
            trial_input = state if perturbation_factors is None else (state[0]*perturbation_factors, *state[1:])
            timed_out = False
            if blocked is None:
                trial, payload, histories = device_step(trial_input, target)
            else:
                trace_file = outdir/"front_trace.csv" if not capture and (d05 or (trace_front and long_attempt is None)) else None
                trial, payload, histories, timed_out = run_blocked_attempt(
                    blocked, trial_input, target, attempt_started, trace_file, trace_on_failure=d05 and not capture)
            if hydrogen_restarts:
                # Scalar summaries follow the original 40 fields; GMRES history is transferred only when GMRES is actually triggered.
                payload = np.asarray(jax.device_get(payload))
                if hydrogen_gmres:
                    c_restarts, gmres_calls, gmres_iterations, gmres_round = map(int, payload[-4:])
                else:
                    c_restarts = int(payload[-1])
            info = parse_payload(payload)
            step_wall = time.perf_counter()-attempt_started
            count, stats = info["count"], info["statistics"]
            eu, ed, ec, ur, cr, pr, dr = info["diagnostic"]
            converged = info["converged"] and not timed_out
            if hydrogen_gmres and gmres_calls:
                gmres_diagnostics.append(dict(step=step+1, trial_s=target, accepted_s=s, converged=converged,
                                              stagger_iteration=gmres_round, calls=gmres_calls,
                                              iterations=gmres_iterations, **gmres_observation(histories[3])))
            is_first_long = trace_front and long_attempt is None and count >= 1000
            if is_first_long:
                long_attempt = dict(step=step+1, accepted_s=s, trial_s=target, iterations=count, wall_s=step_wall,
                                    converged=info["converged"] and not timed_out, max_d=stats[2],
                                    right_edge_max_d=float(edge_damage(trial[1])), trace="front_trace.csv")
            all_count_totals += np.asarray(info["count_totals"], dtype=np.int64)
            all_residual_maxima = np.maximum(all_residual_maxima, info["residual_maxima"])
            if replay_trial:
                peclet_observations.append(dict(kind="replayed_trial", step=step+1, s=target, accepted_s=s,
                                               stagger_iterations=count, converged=converged, timed_out=timed_out,
                                               max_d=stats[2] if math.isfinite(stats[2]) else None,
                                               c_true_relative_residual=cr if math.isfinite(cr) else None,
                                               **measure_peclet(trial[4], kernels["active"])))
                status, reason = "CHECKED", "Peclet replay trial observed and discarded without acceptance"
                break
            if not converged:
                if peclet_trial_s is not None and abs(target-peclet_trial_s) <= 8*math.ulp(peclet_trial_s):
                    # The projected stress of the last trial round is the field passed to the hydrogen solver; it is recorded before rollback.
                    peclet_observations.append(dict(kind="failed_trial", step=step+1, s=target, accepted_s=s,
                                                   stagger_iterations=count, converged=False, timed_out=timed_out,
                                                   **measure_peclet(trial[4], kernels["active"])))
                residuals, counts, breakdowns = [np.asarray(value)[:count].tolist()
                                                for value in jax.device_get(histories[:3])]
                attempts.append(dict(accepted_s=s, trial_s=target, ds=effective_ds, iterations=count,
                                     effective_ds=effective_ds, policy_ds=policy_ds, step_ceiling=step_ceiling,
                                     previous_max_d=previous_max_d, protected_prepeak_cut=protected_prepeak_cut,
                                     max_d=stats[2], max_d_node=stats[3], step_wall_s=step_wall,
                                     linear_ok=info["linear_ok"], residual_columns=DIAGNOSTIC_FIELDS,
                                     residuals=residuals, linear_count_columns=SOLVER_NAMES,
                                     linear_counts=counts, breakdown_codes=breakdowns,
                                     residual_maxima=info["residual_maxima"],
                                     known_count_totals=info["count_totals"]))
                if hydrogen_restarts:
                    rejected_restarts += c_restarts
                    attempts[-1]["c_restarts"] = c_restarts
                if hydrogen_gmres:
                    rejected_gmres += (gmres_calls, gmres_iterations)
                    attempts[-1].update(c_gmres_calls=gmres_calls, c_gmres_iterations=gmres_iterations)
                print(f"REJECT step={step+1} s={target:.9g} ds={effective_ds:.9g} iterations={count} "
                      f"change={max(eu,ed,ec):.6e} ru={ur:.6e} rc={cr:.6e} rp={pr:.6e} rd={dr:.6e} "
                      f"max_d={stats[2]:.9g} breakdown={info['breakdown_last']}", flush=True)
                # state is not assigned: all five fields and the corresponding lower bounds are rolled back.
                ever_rejected = True
                if replay_loads is not None:
                    status, reason = "STOPPED", "Archived accepted load did not converge during Peclet replay"
                    break
                capped = d05 and count == max_stagger
                if timed_out or is_first_long or capped:
                    status = "STOPPED"
                    reason = ("Load attempt reached the 30-minute wall limit; trial rolled back" if timed_out
                              else "Load attempt reached 8000 stagger iterations; trial rolled back" if capped
                              else "First long load attempt did not converge; trial rolled back")
                    if trace_front:
                        pilot_result = "b"
                    break
                if effective_ds <= 1e-6+1e-15:
                    status, reason = "STOPPED", "No convergence at minimum ds=1e-6; trial rolled back"
                    break
                ds = max(effective_ds/2., 1e-6)
                halvings += 1
                streak, retried = 0, True
                continue
            prior_s = s
            prior_accepted = (state, step, s, last_count) if grid_prepeak else None
            state = trial
            s, step = target, step+1
            if hydrogen_restarts:
                accepted_restarts += c_restarts
            if hydrogen_gmres:
                accepted_gmres += (gmres_calls, gmres_iterations)
            if peclet_step == step and not grid_prepeak:
                peclet_observations.append(dict(kind="accepted", step=step, s=s, accepted_s=prior_s,
                                               stagger_iterations=count, converged=True, timed_out=False,
                                               **measure_peclet(state[4], kernels["active"])))
            if half_samples is not None:
                half_samples.append((s, jax.device_get(state[1])))
            accepted_iterations.append(count)
            step_walls.append(step_wall)
            accepted_count_totals += np.asarray(info["count_totals"], dtype=np.int64)
            accepted_count_maxima = np.maximum(accepted_count_maxima, info["count_maxima"])
            accepted_residual_maxima = np.maximum(accepted_residual_maxima, info["residual_maxima"])
            streak = 0 if retried else streak+1
            retried = False
            final_stats = stats
            if not capture and perturbation is None and onset_damage is None and stats[2] >= 0.5:
                onset_s, onset_damage = s, jax.device_get(state[1])
                if d05:
                    from d03_path import first_damaged_cells
                    onset_cells = first_damaged_cells(s, *jax.device_get(cell_fields(state[1], state[4])),
                                                      jax.device_get(kernels["active"]))
            # Reuses the device-side staggered convergence; the geometry-independent stop quantities are queried only on accepted states.
            if d05:
                right_max, front_x, *edge_maxima = np.asarray(edge_damage(state[1])).tolist()
                if initiation_guard:
                    j, i = divmod(int(edge_maxima.pop()), n)
                    max_d_xy_curve.append(((i+.5)/n, (j+.5)/n))
                # With no cell above the threshold the curve entry stays empty; otherwise the right edge of the rightmost cell is recorded.
                d50_front_x = front_x if front_x > 0.0 else None
                horizontal_maxima = edge_maxima or None
                crack_edges = [name for name, value in zip(("right", "top", "bottom"),
                               [right_max, *edge_maxima]) if value >= .95]
            else:
                right_max = float(edge_damage(state[1]))
            linear_counts = np.asarray(jax.device_get(histories[1]))[:count]
            accepted_count_minima = np.minimum(accepted_count_minima, linear_counts.min(axis=0))
            if sample_mirror and right_max < 0.95 and not mirror_limited:
                # Observes only committed pre-peak states; never touches the load policy or the device staggered kernels.
                sample_bytes = np.dtype(np.float64).itemsize*(3*(n+1)**2 + count*len(DIAGNOSTIC_FIELDS))
                if mirror_bytes + sample_bytes > mirror_cap:
                    mirror_limited = True
                    mirror_snapshots.clear()
                    print(f"MIRROR_CAPTURE status=MEMORY_LIMIT step={step} cap_bytes={mirror_cap}", flush=True)
                else:
                    d_host, c_host, uy_host, residuals = jax.device_get((state[1], state[2], state[0][..., 1], histories[0]))
                    mirror_snapshots.append((step, s, count, stats[2], info["diagnostic"], d_host, c_host,
                                             uy_host, residuals[:count].copy()))
                    mirror_bytes += sample_bytes
            if sample_initiation:
                snapshots.append((s, *jax.device_get(cell_fields(state[1], state[4]))))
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
                             int(protected_prepeak_cut), load_index, right_max,
                             *((stats[-2] if gamma is not None else 0., d50_front_x) if d05 else ()),
                             *((c_restarts,) if hydrogen_restarts else ()),
                             *((gmres_calls, gmres_iterations) if hydrogen_gmres else ())))
            stream.flush()
            progress = dict(last_s=s, max_d=stats[2], iterations=count, residuals=info["diagnostic"])
            if initiation_guard:
                progress["max_d_xy"] = max_d_xy_curve[-1]
            record_progress(progress)
            if initiation_guard and initiation is None and stats[2] >= .5:
                from d02b_crack_guard import TIP_RADIUS, first_crack

                edge_rows, edge_masks = jax.device_get(((state[1][:2], state[1][-2:]),
                                                        (kernels["active"][0], kernels["active"][-1])))
                initiation = first_crack(step, s, stats[2], max_d_xy_curve[-1], a, edge_rows, edge_masks)
                if initiation["distance_mm"] > TIP_RADIUS:
                    status, reason = "BOUNDARY_REGIME", "Initiation more than 0.03 mm from the notch tip"
                    break
                if stop_at_initiation:
                    status, reason = "INITIATION_CHECKED", "Initiation passed the 0.03 mm notch-tip guard"
                    break
            if export_enabled:
                export_rows.append(jax.device_get(downsample_frame(state)))
            # The nominal step is limited by the current interval; after a rejection it recovers only through the original 10-step doubling.
            next_ceiling = 5e-5 if step >= 5 and not small_step_locked else 1e-5
            ds = min(ds, next_ceiling)
            if right_max < 0.95:
                if step >= 5 and not small_step_locked and not ever_rejected:
                    ds = next_ceiling
                elif streak >= 10 and ds < next_ceiling:
                    ds = min(2*ds, next_ceiling)
                    streak = 0
            snapshot_metadata = dict(effective_ds=effective_ds, reference_load_idx=load_index,
                                     count=count, small_step_locked=small_step_locked, cutback_at_s=cutback_at_s)
            if wppm == 1.0 and abs(s-0.003) <= 1e-12 and not prepeak_saved:
                if perturbation is None and not summary_only:
                    save_state(outdir / "prepeak_state.npz", state, kernels["active"], s, wppm,
                               step, ds, streak, retried, n=n, a=a, **snapshot_metadata)
                prepeak_saved = True
            if step % 10 == 0 or count > 20 or ds < 1e-5:
                print(f"ACCEPT step={step} s={s:.9g} Fy={stats[1]:.9g} max_d={stats[2]:.6g} "
                      f"x_tip95={stats[4]:.9g} max_cH={stats[6]:.6e} min_f={stats[7]:.6g} "
                      f"iterations={count} ds={effective_ds:.3g} next_ds={ds:.3g} locked={small_step_locked} step_wall_s={step_wall:.6f} "
                      f"linear_k_total={info['count_totals']} elapsed_s={time.perf_counter()-started:.3f}", flush=True)
            if first_step_only:
                traction, nodal_top, nodal_bottom = jax.device_get(kernels["reaction"](*state[:2]))
                first_step_reactions = dict(s=s, step=step, traction_top=traction.tolist(),
                                            nodal_top=nodal_top.tolist(), nodal_bottom=nodal_bottom.tolist())
                status, reason = "CHECKED", "First elastic step accepted"
                break
            crossed = right_max >= 0.95 or bool(crack_edges)
            if peclet_step == step:
                if grid_prepeak and crossed:
                    status, reason = "STOPPED", "Requested grid prepeak step already crossed a boundary"
                elif grid_prepeak:
                    grid_prepeak_state = (state, step, s, count)
                    status, reason = "CHECKED", "Requested accepted prepeak prefix step recorded"
                else:
                    status, reason = "CHECKED", "Accepted step Peclet observation recorded"
                break
            if crossed:
                if replay_loads is not None:
                    status, reason = "STOPPED", "Peclet replay reached breakthrough before the queried trial"
                    break
                if grid_prepeak and peclet_step is not None:
                    status, reason = "STOPPED", "Grid prepeak replay crossed a boundary before the requested step"
                    break
                if prior_accepted is not None and prior_accepted[1] > 0:
                    grid_prepeak_state = prior_accepted
                status, reason = "COMPLETE", "Accepted rightmost cell average d>=0.95"
                if d05:
                    reason = "Accepted boundary cell average d>=0.95: " + ", ".join(crack_edges)
                if trace_front:
                    pilot_result = "a"
                break
            if is_first_long:
                status, reason = "STOPPED", "First long load attempt converged without reaching the right edge"
                pilot_result = "c"
                break
        else:
            status, reason = "STOPPED", ("Reached s=0.0065 without boundary instability" if gamma is not None
                                         else "Reached s=0.0065 without right-edge instability")
    if capture:
        # Passed at native precision to the regression check; production encoding still uses compact 128x128 frames.
        if initiation_guard and status == "COMPLETE":
            from d02b_crack_guard import terminal_edges

            damage, active = jax.device_get((state[1], kernels["active"]))
            capture_payload["terminal_edges"] = terminal_edges(damage, active, initiation)
        if terminal_observer is not None and status == "COMPLETE":
            damage, concentration, active = jax.device_get((state[1], state[2], kernels["active"]))
            terminal_observer(dict(d=damage, c=concentration, active=active, s=s, step=step, count=last_count))
        curve_buffer.seek(0)
        accepted_curve = np.genfromtxt(curve_buffer, delimiter=",", names=True, ndmin=1)
        capture_payload["accepted_curve"] = accepted_curve
        exportable_edge = (not capture_payload.get("terminal_edges", {}).get("edge_flag", True)
                           if initiation_guard else crack_edges == ["right"])
        if export_enabled and status == "COMPLETE" and exportable_edge:
            frames, native_means, reduced_means = zip(*export_rows)
            accepted_stop = accepted_curve["right_edge_max_d"] >= 0.95
            capture_payload["export"] = write_export(
                None, frames, native_means, reduced_means, accepted_curve, n=n, a=a, wppm=wppm,
                payload=capture_payload, accepted_stop=accepted_stop)
    elif perturbation is None and not first_step_only:
        if not summary_only:
            save_state(outdir / "final_state.npz", state, kernels["active"], s, wppm, step, ds, streak, retried,
                       effective_ds=last_effective_ds, reference_load_idx=last_load_index, count=last_count,
                       small_step_locked=small_step_locked, cutback_at_s=cutback_at_s, n=n, a=a)
        from d03_path import contour_midline, initiation, onset_angle, terminal_path
        damage, active = jax.device_get((state[1], kernels["active"]))
        path = terminal_path(damage, active, a)
        path["initial_contour_s"] = onset_s
        path["initial_contour_angle_deg"] = (onset_angle(contour_midline(onset_damage, active, a), a)
                                              if onset_damage is not None else None)
        if d05:
            path.update(first_d_ge_05=onset_cells, crack_edges=crack_edges)
        with (outdir / "crack_path.json").open("x", encoding="utf-8") as stream:
            json.dump(path, stream, indent=2, allow_nan=False)
        if sample_initiation and status == "COMPLETE":
            with (outdir / "initiation.json").open("x", encoding="utf-8") as stream:
                json.dump(initiation(snapshots, active, a, psi), stream, indent=2, allow_nan=False)
        if save_damage and status == "COMPLETE":
            with (outdir / "terminal_d.npz").open("xb") as stream:
                np.savez_compressed(stream, d=np.asarray(damage, dtype=np.float32))
        if d05 and terminal_observer is not None and status == "COMPLETE":
            terminal_observer(dict(d=damage, c=jax.device_get(state[2]), active=active, s=s, step=step, count=last_count))
    elif terminal_observer is not None and status == "COMPLETE":
        # Passed first at native solver precision to the comparison routine, which handles any on-disk conversion.
        damage, uy, active = jax.device_get((state[1], state[0][..., 1], kernels["active"]))
        terminal_observer(dict(d=damage, uy=uy, active=active, s=s, step=step, count=last_count,
                               N=n, a=a, psi=psi, wppm=wppm, epsilon=perturbation_epsilon, seed=PERTURBATION_SEED))
    half_observation = None
    if half_samples is not None and status == "COMPLETE":
        # Find the accepted step from the actual through-crack load; FP64 nodal damage is interpolated in memory only.
        half_s = .5*s
        loads = [load for load, _ in half_samples]
        hi = int(np.searchsorted(loads, half_s))
        lo = hi if loads[hi] == half_s else hi-1
        damage_half = half_samples[lo][1]
        if lo != hi:
            weight = (half_s-loads[lo])/(loads[hi]-loads[lo])
            damage_half = (1.-weight)*damage_half+weight*half_samples[hi][1]
        half_observation = dict(s=half_s, bracket_s=[loads[lo], loads[hi]])
        half_damage_observer(dict(d=damage_half, **half_observation))
    mirror_status = "DISABLED"
    if sample_mirror:
        if mirror_limited:
            mirror_status = "MEMORY_LIMIT"
        elif status == "COMPLETE" and mirror_snapshots and mirror_snapshots[-1][0] == step-1:
            save_mirror_states(outdir / "mirror_states.npz", mirror_snapshots, step, s)
            mirror_status = "COMPLETE"
        else:
            mirror_status = "INCOMPLETE"

    grid_prepeak_observation = None
    if grid_prepeak_state is not None:
        grid_prepeak_observation = save_grid_prepeak(outdir/"prepeak_state.npz", grid_prepeak_state, kernels["active"],
                                                    n=n, a=a, gamma=gamma, wppm=wppm)
    wall_s = time.perf_counter()-started
    result = dict(status=status, reason=reason, N=n, a=a, psi=psi, wppm=wppm, symmetric=symmetric,
                  accepted_steps=step, last_s=s, s_c=s if status == "COMPLETE" else None,
                  right_edge_max_d=right_max, max_d=final_stats[2], max_d_node=final_stats[3],
                  x_tip95=final_stats[4], a95=final_stats[5],
                  ds_halvings=halvings, forced_accepts=0, rejected_attempts=attempts,
                  iterations_median=float(np.median(accepted_iterations)) if accepted_iterations else None,
                  iterations_max=max(accepted_iterations, default=0), iterations_over20=sum(i>20 for i in accepted_iterations),
                  iterations_total=sum(accepted_iterations), wall_s=wall_s, explicit_jit_s=jit_s,
                  coarse_n=MG_COARSE_N[n],
                  cpu_average_cores=(time.process_time()-cpu_started)/wall_s,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  gpu_memory=jax.devices()[0].memory_stats(), environment=environment_info,
                  linear_tol="1e-09", device_loop=True,
                  prepeak_state_saved=(prepeak_saved and perturbation is None and not summary_only) or
                                      grid_prepeak_observation is not None,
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
                  step_policy=dict(enabled=True, base_ds=1e-5, elastic_max_ds=5e-5,
                                   elastic_max_damage=0.24, initial_base_steps=5,
                                   regrowth_consecutive_accepts=10, permanent_cutback=True,
                                   protected_hydrogen_s=0.003,
                                   rejection="Halve the actual attempted step; rollback all five fields; never bypass ten-step regrowth after any rejection",
                                   snapshots="Save only naturally reached accepted loads; never alter targets for optional snapshots"),
                  cutback_at_s=cutback_at_s, larger_accepted_steps=larger_accepted_steps,
                  acceptance=f"At least 2 and at most {max_stagger} iterations; max(eu,ed,ec)<1e-4; every linear residual<=1e-7; finite diagnostics and no breakdown; no forced acceptance",
                  count_note="Counted kernels preserve JAX arithmetic; negative BiCGStab k is a breakdown code with unknown iteration count")
    result.update(max_stagger=max_stagger, step_wall_limit_s=STEP_WALL_LIMIT_S if blocked else None)
    if d05:
        result.update(gamma=gamma, crack_edges=crack_edges, horizontal_edge_max_d=horizontal_maxima,
                      d50_front_x=d50_front_x,
                      first_step_reactions=first_step_reactions,
                      front_trace="front_trace.csv" if not capture and (outdir/"front_trace.csv").is_file() else None)
    if initiation_guard:
        result.update(initiation=initiation, max_d_xy_curve=max_d_xy_curve)
    if hydrogen_restarts:
        result.update(hydrogen_restarts_enabled=True, c_restart_count=accepted_restarts+rejected_restarts,
                      c_restart_count_accepted=accepted_restarts, c_restart_count_rejected=rejected_restarts)
    if hydrogen_gmres:
        calls, iterations = (accepted_gmres+rejected_gmres).tolist()
        result.update(hydrogen_gmres_enabled=True, gmres_fallback_count=calls, gmres_iterations=iterations,
                      gmres_fallback_count_accepted=int(accepted_gmres[0]), gmres_iterations_accepted=int(accepted_gmres[1]),
                      gmres_fallback_count_rejected=int(rejected_gmres[0]), gmres_iterations_rejected=int(rejected_gmres[1]),
                      gmres_attempt_diagnostics=gmres_diagnostics)
    if peclet_requested and not grid_prepeak:
        peclet_record = dict(requested_accepted_step=peclet_step, requested_trial_s=peclet_trial_s,
                             observations=peclet_observations)
        if replay_loads is not None:
            peclet_record.update(reference_accepted_loads=replay_loads, accepted_reference_steps=step)
        with (outdir/"peclet.json").open("x", encoding="utf-8") as stream:
            json.dump(peclet_record, stream, indent=2, allow_nan=False)
        result["peclet_diagnostics"] = "peclet.json"
    if grid_prepeak:
        result["grid_prepeak"] = grid_prepeak_observation
    if half_damage_observer is not None:
        result["half_damage_observation"] = half_observation
    if trace_front:
        result.update(first_long_attempt=long_attempt, pilot_result=pilot_result)
        print(f"FRONT_TRACE outcome={pilot_result} attempt={json.dumps(long_attempt)}", flush=True)
    result["linear_iterations_min_accepted"] = dict(zip(SOLVER_NAMES, accepted_count_minima.tolist())) if step else None
    if perturbation is not None:
        result["initial_guess_perturbation"] = perturbation
    if sample_mirror:
        result["mirror_capture"] = dict(status=mirror_status, peak_array_bytes=mirror_bytes, cap_bytes=mirror_cap)
    if not capture:
        with (outdir / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(f"D03_END status={status} N={n} a={a} psi={psi} wppm={wppm} steps={step} s={s:.12g} halvings={halvings} "
          f"forced_accepts=0 right_edge_max_d={right_max:.12g} wall_s={result['wall_s']:.6f}", flush=True)
    print(f"STOP_REASON {reason}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="D03 tilted-notch fracture solve with frozen D01f numerics")
    parser.add_argument("--n", type=int, choices=(384, 512), default=384)
    parser.add_argument("--a", type=float, required=True)
    parser.add_argument("--psi", type=float, required=True)
    parser.add_argument("--wppm", type=float, choices=(0., 1.), required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--symmetric-test", action="store_true")
    parser.add_argument("--sample-initiation", action="store_true")
    parser.add_argument("--sample-mirror", action="store_true", help="Capture the three required V2 pre-peak states")
    parser.add_argument("--perturbation-epsilon", type=float, choices=PERTURBATION_EPSILONS,
                        help="Perturb the previous accepted displacement before each V2 load attempt")
    parser.add_argument("--perturbation-reference", type=Path,
                        help="Compare with this unperturbed V2 final_state.npz before writing FP32 fields")
    parser.add_argument("--summary-only", action="store_true", help="Keep curve and scalar diagnostics without native fields")
    parser.add_argument("--max-stagger", type=int, choices=(1000, 8000), default=1000)
    parser.add_argument("--trace-front", action="store_true", help="Record the crack front every 50 iterations (reference case only)")
    args = parser.parse_args()
    exploratory = (args.a == .3 and abs(args.psi) == 30. and args.wppm == 1.)
    if not .3 <= args.a <= .7 or not (abs(args.psi) <= 20. or exploratory):
        parser.error("Require .3<=a<=.7 and |psi|<=20 except for a=.3, wppm=1, |psi|=30")
    if args.a*abs(math.tan(math.radians(args.psi))) > .255:
        parser.error("Require a*abs(tan(psi)) <= .255")
    if args.symmetric_test and (args.a != .5 or abs(args.psi) != 15. or args.n != 384):
        parser.error("Symmetric BC is restricted to the D03 V2 verification cases")
    if args.sample_mirror and not args.symmetric_test:
        parser.error("--sample-mirror requires --symmetric-test")
    if args.summary_only and args.sample_mirror:
        parser.error("--summary-only cannot be combined with --sample-mirror")
    if args.perturbation_epsilon is not None and not (
            args.symmetric_test and args.psi == 15. and not args.sample_initiation and not args.sample_mirror):
        parser.error("--perturbation-epsilon requires +15 degrees with --symmetric-test and no snapshot options")
    if args.perturbation_reference is not None and (args.perturbation_epsilon is None or not args.perturbation_reference.is_file()):
        parser.error("--perturbation-reference requires --perturbation-epsilon and an existing reference archive")
    if jax.default_backend() != "gpu" and jax.default_backend() != "cuda":
        parser.error("D03 requires an active CUDA backend")
    args.outdir.mkdir(parents=True, exist_ok=False)
    observer = None
    if args.perturbation_reference is not None:
        from d03_perturb import terminal_observer
        observer = terminal_observer(args.perturbation_reference, args.outdir)
    with (args.outdir / "gpu_samples.csv").open("x", encoding="utf-8") as stream:
        stream.write("timestamp,index,utilization_gpu_percent,memory_used_MiB,memory_total_MiB\n")
        stream.flush()
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                                    "--format=csv,noheader,nounits", "-l", "5"],
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            result = run_case(args.n, args.a, args.psi, args.wppm, args.outdir,
                              symmetric=args.symmetric_test, sample_initiation=args.sample_initiation,
                              sample_mirror=args.sample_mirror, perturbation_epsilon=args.perturbation_epsilon,
                              terminal_observer=observer, summary_only=args.summary_only,
                              max_stagger=args.max_stagger, trace_front=args.trace_front)
        finally:
            if sampler.poll() is None:
                sampler.terminate()
                sampler.wait(timeout=10)
    if result["status"] != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
