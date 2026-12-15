"""Cell-centre downsampling, frame selection and verification of the exported sample."""

import json
from pathlib import Path

import numpy as np


CHANNELS = ("ux", "uy", "d", "c", "H")
STEP_COLUMNS = ("s", "Fy", "Fx", "max_d", "a95", "max_c_over_cb", "min_f", "iterations", "ds")
SOURCE_COLUMNS = ("step", "s", "Fy", "Fx", "max_d", "a95", "max_cH", "min_Gc_factor", "iterations", "ds")
CONSERVATION_THRESHOLD = 1e-6


def downsample(state):
    """JIT-compiled once on the GPU by the driver. Returns the stored frames and per-channel means before and after conversion."""
    import jax.numpy as jnp

    u, d, c, history, _ = state
    n = history.shape[0]
    if n <= 0 or n % 128 or history.shape != (n, n) or u.shape != (n+1, n+1, 2) or d.shape != (n+1, n+1) or c.shape != d.shape:
        raise ValueError("Export requires N divisible by 128 and native nodal/cell field shapes")
    nodes = jnp.stack((u[..., 0], u[..., 1], d, c))
    cell_nodes = (nodes[:, :-1, :-1] + nodes[:, :-1, 1:] + nodes[:, 1:, :-1] + nodes[:, 1:, 1:]) * 0.25
    cells = jnp.concatenate((cell_nodes, history[None]), axis=0)
    block = n//128
    frame = cells.reshape(5, 128, block, 128, block).mean(axis=(2, 4), dtype=jnp.float64).astype(jnp.float32)
    # The verification includes the rounding loss of the final float32 conversion.
    return frame, cells.mean(axis=(1, 2), dtype=jnp.float64), frame.mean(axis=(1, 2), dtype=jnp.float64)


def _linear_frame(s, low_s, high_s, low, high):
    weight = (s - low_s) / (high_s - low_s)
    return (1.0 - weight) * low.astype(np.float64) + weight * high.astype(np.float64)


def _neighbor_check(frames, s, last_pre):
    # Pick the actual step closest to the mid pre-peak load; both direct neighbours lie before instability.
    middle = int(np.argmin(np.abs(s[1:last_pre] - s[last_pre] * 0.5))) + 1
    reproduced = _linear_frame(s[middle], s[middle - 1], s[middle + 1], frames[middle - 1], frames[middle + 1])
    truth = frames[middle, :4].astype(np.float64)
    absolute = np.abs(reproduced[:4] - truth)
    check = dict(step=middle, s=float(s[middle]), neighbors_s=[float(s[middle-1]), float(s[middle+1])], channels={})
    for key, reference, delta in zip(CHANNELS[:4], np.abs(truth), absolute):
        error, amplitude = float(delta.max()), float(reference.max())
        nonzero = reference != 0.0
        pointwise = float(np.max(delta[nonzero] / reference[nonzero])) if np.any(nonzero) else 0.0
        check["channels"][key] = dict(max_absolute=error,
                                      relative_infinity=error / amplitude if amplitude else (0.0 if error == 0.0 else None),
                                      max_pointwise_relative_nonzero=pointwise,
                                      zero_reference_mismatches=int(np.count_nonzero((delta != 0.0) & ~nonzero)))
    return check


def write_export(path, frames, native_means, reduced_means, curve, *, n, a, wppm, production_stop=False,
                 payload=None, accepted_stop=None):
    """Build the sample from the initial state, all accepted steps and the curve; return a JSON-serialisable verification record."""
    path = Path(path) if path is not None else None
    curve = np.asarray(curve)
    frames = np.asarray(frames)
    native_means, reduced_means = np.asarray(native_means), np.asarray(reduced_means)
    if n <= 0 or n % 128 or not 0.0 < a < 1.0 or not np.isfinite(wppm) or wppm < 0.0:
        raise ValueError("Export requires N divisible by 128, 0 < a < 1 and finite wppm >= 0")
    if curve.ndim != 1 or not set(SOURCE_COLUMNS) <= set(curve.dtype.names or ()) or curve.size < 7:
        raise ValueError("Curve must have an origin and at least six accepted steps with the H5 columns")
    rows = len(curve)
    if frames.dtype != np.float32 or frames.shape != (rows, 5, 128, 128):
        raise ValueError("Require one float32(5,128,128) frame per curve row")
    if native_means.shape != (rows, 5) or reduced_means.shape != (rows, 5):
        raise ValueError("Require native and reduced means for every curve row and channel")
    if not all(np.all(np.isfinite(values)) for values in (frames, native_means, reduced_means,
               *(curve[name] for name in SOURCE_COLUMNS))):
        raise ValueError("Nonfinite H5 frame, means or accepted-step values")
    s = curve["s"].astype(np.float64)
    if s[0] != 0.0 or np.any(np.diff(s) <= 0.0) or not np.array_equal(curve["step"], np.arange(rows)):
        raise ValueError("Curve must be strictly increasing from the origin, in accepted-step order")
    if accepted_stop is None:
        stop = curve["a95"] >= 0.45
        if production_stop:
            stop = stop | (curve["x_tip95"] >= 1.0-1.0/n)
    else:
        stop = np.asarray(accepted_stop)
        if stop.shape != (rows,) or stop.dtype != np.dtype(bool):
            raise ValueError("Require one boolean instability marker per accepted curve row")
    unstable = np.flatnonzero(stop)
    if not len(unstable) or unstable[0] != rows - 1:
        raise ValueError("The terminal step must be the first accepted instability stop")
    terminal, last_pre = int(unstable[0]), int(unstable[0] - 1)
    s_c, s_pre = float(s[terminal]), float(s[last_pre])
    tau_pre = s_pre / s_c
    tau = np.r_[np.linspace(0.0, tau_pre, 32), 1.0]
    s_frames = tau * s_c
    s_frames[-2:] = (s_pre, s_c)
    fields = np.empty((33, 5, 128, 128), dtype=np.float32)
    for point, target in enumerate(s_frames):
        high = int(np.searchsorted(s, target, side="left"))
        if s[high] == target:
            fields[point] = frames[high]
        else:
            low = high - 1
            fields[point] = _linear_frame(target, s[low], s[high], frames[low], frames[high])

    fy = curve["Fy"].astype(np.float64)
    stiffness = float(np.dot(s[1:6], fy[1:6]) / np.dot(s[1:6], s[1:6]))
    force_tau = np.linspace(0., tau_pre, 64)
    force = np.interp(force_tau * s_c, s[:last_pre + 1], fy[:last_pre + 1]).astype(np.float32)
    c_over_cb = curve["max_cH"] / (wppm * 5.5e-6) if wppm > 0.0 else np.zeros_like(s)
    steps = np.stack((s, fy, curve["Fx"], curve["max_d"], curve["a95"], c_over_cb,
                      curve["min_Gc_factor"], curve["iterations"], curve["ds"]), axis=1)[1:]
    diff = np.abs(reduced_means - native_means)
    nonzero = native_means != 0.0
    relative = np.divide(diff, np.abs(native_means), out=np.zeros_like(diff), where=nonzero)
    zero_mean_mismatches = np.count_nonzero((diff != 0.0) & ~nonzero, axis=0).tolist()
    conservation = relative.max(axis=0).tolist()
    conservation_pass = not any(zero_mean_mismatches) and max(conservation) <= CONSERVATION_THRESHOLD
    finite = bool(np.all(np.isfinite(fields)))
    report = dict(status="PASS" if finite and conservation_pass else "FAIL", path=str(path) if path is not None else None, s_c=s_c,
                  tau_pre=tau_pre, F_peak=float(fy[last_pre]), K=stiffness, a95=float(curve["a95"][terminal]),
                  accepted_steps=terminal, instability_iterations=int(curve["iterations"][terminal]),
                  array_shape=list(fields.shape), dtype=str(fields.dtype), all_finite=finite,
                  channels=list(CHANNELS), minimum=fields.min(axis=(0, 2, 3)).tolist(),
                  maximum=fields.max(axis=(0, 2, 3)).tolist(), interpolation=_neighbor_check(frames, s, last_pre),
                  max_relative_mean_difference=conservation, zero_mean_mismatches=zero_mean_mismatches,
                  conservation_threshold=CONSERVATION_THRESHOLD, conservation_pass=conservation_pass)
    print(f"H5_EXPORT a={a:g} wppm={wppm:g} status={report['status']} shape={fields.shape} dtype={fields.dtype} "
          f"s_c={s_c:.9g} tau_pre={tau_pre:.9g} finite={finite} conservation={conservation} "
          f"zero_mean_mismatches={zero_mean_mismatches} min={report['minimum']} max={report['maximum']}", flush=True)
    if report["status"] == "PASS" and payload is not None:
        payload.update(fields=fields, force=force, steps=steps)
    if report["status"] == "PASS" and path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez(stream, fields=fields, channels=np.asarray(CHANNELS), N=n, a=a, wppm=wppm, s_c=s_c,
                     tau_pre=tau_pre, F_peak=fy[last_pre], K=stiffness, a95=curve["a95"][terminal],
                     tau=tau, s_frames=s_frames, force=force, force_tau=force_tau, steps=steps,
                     step_columns=np.asarray(STEP_COLUMNS), source_s=s, native_means=native_means,
                     reduced_means=reduced_means, validation=json.dumps(report, allow_nan=False, sort_keys=True))
        report["bytes"] = path.stat().st_size
    return report
