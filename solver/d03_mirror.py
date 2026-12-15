"""Compare accepted states of the symmetric test and estimate the instability-step noise floor from repeated runs."""

import numpy as np


FLOOR = 1e-6
FIELD_NAMES = ("d_max_abs", "c_max_abs", "uy_max_relative")


def material_nodes(active):
    n = active.shape[0]
    nodes = np.zeros((n+1, n+1), dtype=bool)
    for j, i in ((0, 0), (0, 1), (1, 0), (1, 1)):
        nodes[j:j+n, i:i+n] |= active
    return nodes


def field_differences(left, right, s, material, *, mirror):
    d_right, c_right, uy_right = right
    if mirror:
        d_right, c_right, uy_right = d_right[::-1], c_right[::-1], s-uy_right[::-1]
    errors, locations = {}, {}
    n = material.shape[0]-1
    for name, actual, reference in zip(FIELD_NAMES, left, (d_right, c_right, uy_right)):
        delta = np.abs(actual-reference)
        if name == "uy_max_relative":
            delta = np.where(material, delta, 0.)
        j, i = np.unravel_index(np.argmax(delta), delta.shape)
        absolute = float(delta[j, i])
        value = absolute/s if name == "uy_max_relative" else absolute
        errors[name] = value if np.isfinite(value) else None
        locations[name] = (dict(x=float(i/n), y=float(j/n), plus=float(actual[j, i]),
                                comparison=float(reference[j, i]), abs=absolute)
                           if absolute > 0. and np.isfinite(absolute) else None)
    return errors, locations


def terminal_fields(state):
    return state["d"], state["c"], state["u"][..., 1]


def within(errors, limits):
    return all(errors[key] is not None and errors[key] <= limit for key, limit in limits.items())


def prepeak(plus_path, minus_path, nodes):
    rows = []
    limits = dict.fromkeys(FIELD_NAMES, FLOOR)
    files = [path/"mirror_states.npz" for path in (plus_path, minus_path)]
    if not all(path.is_file() for path in files):
        return rows
    with np.load(files[0], allow_pickle=False) as plus, np.load(files[1], allow_pickle=False) as minus:
        labels = ("half", "eighty_percent", "last_prepeak")
        if tuple(plus["labels"]) != labels or tuple(minus["labels"]) != labels:
            raise ValueError("Missing required V2 snapshot labels")
        arrays = ("d", "c", "uy")
        left, right = [tuple(item[key] for key in arrays) for item in (plus, minus)]
        for index, label in enumerate(labels):
            s = [float(item["s"][index]) for item in (plus, minus)]
            steps = [int(item["step"][index]) for item in (plus, minus)]
            matched = s[0] == s[1] and s[0] > 0.
            errors, locations = dict.fromkeys(FIELD_NAMES), {}
            if matched:
                errors, locations = field_differences(tuple(a[index] for a in left), tuple(a[index] for a in right),
                                                       s[0], nodes, mirror=True)
            rows.append(dict(label=label, steps=steps, loads=s, same_load=matched,
                             target_s=[float(item["target_s"][index]) for item in (plus, minus)],
                             max_d=[float(item["max_d"][index]) for item in (plus, minus)],
                             stagger_counts=[int(item["count"][index]) for item in (plus, minus)],
                             diagnostic_columns=plus["diagnostic_columns"].tolist(),
                             diagnostics=[item["diagnostic"][index].tolist() for item in (plus, minus)],
                             metrics=errors, locations=locations, passed=matched and within(errors, limits)))
    return rows


def compare(plus_path, minus_path, repeat_path):
    paths = [path/"final_state.npz" for path in (plus_path, minus_path, repeat_path)]
    with np.load(paths[0], allow_pickle=False) as plus, np.load(paths[1], allow_pickle=False) as minus, \
            np.load(paths[2], allow_pickle=False) as repeat:
        active = plus["active"]
        nodes = material_nodes(active)
        loads = [float(item["s"]) for item in (plus, minus, repeat)]
        steps = [int(item["step"]) for item in (plus, minus, repeat)]
        counts = [int(item["count"]) for item in (plus, minus, repeat)]
        s = loads[0]
        mirror_mask = bool(np.array_equal(active, minus["active"][::-1]))
        repeat_mask = bool(np.array_equal(active, repeat["active"]))
        matching_mirror = mirror_mask and s == loads[1] and s > 0.
        matching_repeat = repeat_mask and s == loads[2] and s > 0.
        metrics, locations, noise, noise_locations = dict.fromkeys(FIELD_NAMES), {}, dict.fromkeys(FIELD_NAMES), {}
        if matching_mirror:
            metrics, locations = field_differences(terminal_fields(plus), terminal_fields(minus), s, nodes, mirror=True)
        if matching_repeat:
            noise, noise_locations = field_differences(terminal_fields(plus), terminal_fields(repeat), s, nodes, mirror=False)
    limits = dict.fromkeys(FIELD_NAMES, FLOOR)
    for key in ("d_max_abs", "uy_max_relative"):
        if noise[key] is not None:
            limits[key] = max(FLOOR, 3*noise[key])
    snapshots = prepeak(plus_path, minus_path, nodes)
    prepeak_passed = mirror_mask and len(snapshots) == 3 and all(row["passed"] for row in snapshots)
    terminal_passed = (matching_mirror and matching_repeat and within(metrics, limits)
                       and all(noise[key] is not None for key in ("d_max_abs", "uy_max_relative")))
    return dict(mirrored_mask=mirror_mask, repeat_mask=repeat_mask, loads=loads, steps=steps, stagger_counts=counts,
                prepeak=snapshots, prepeak_passed=prepeak_passed, terminal_passed=terminal_passed,
                terminal_metrics=metrics, terminal_locations=locations, repeat_noise=noise,
                repeat_noise_locations=noise_locations, terminal_limits=limits)
