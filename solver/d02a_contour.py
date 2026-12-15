"""Native contour extraction and two-branch crack comparison used by the self-checks."""

import numpy as np

COORD_EPS = 64.0 * np.finfo(float).eps
LEVEL = 0.5
H = 1.0 / 384


def contour_branches(d, active, a):
    """Parameterised two-branch definition; geometric coordinates come directly from each native mesh."""
    n = active.shape[0]
    first_col = int(np.count_nonzero((np.arange(n) + 0.5) / n < a))
    wall = first_col / n
    result = {"status": "INVALID", "level": LEVEL, "material_x_window_mm": [wall, 1.0],
              "segment_count": 0, "reason": None}
    if d.shape != (n + 1, n + 1) or active.shape != (n, n) or not np.isfinite(d).all():
        result["reason"] = "Invalid native nodal field or active-mask shape/finiteness"
        return result
    if not np.all(active[:, first_col:]):
        result["reason"] = "Inactive cell found inside the required true-material strip"
        return result
    if np.any(d[:, first_col:] == LEVEL):
        result["reason"] = "Exact-level nodes require explicit degeneracy review"
        return result
    q = d[:, first_col:]
    bl, br, tr, tl = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
    code = ((bl >= LEVEL).astype(np.uint8) + 2 * (br >= LEVEL).astype(np.uint8)
            + 4 * (tr >= LEVEL).astype(np.uint8) + 8 * (tl >= LEVEL).astype(np.uint8))
    if np.any((code == 5) | (code == 10)):
        result["reason"] = "Unresolved four-edge saddle connection"
        result["ambiguous_cell_count"] = int(np.count_nonzero((code == 5) | (code == 10)))
        return result
    segments = []
    for j, local_i in np.argwhere((code > 0) & (code < 15)):
        i = int(local_i) + first_col
        j = int(j)
        corners = ((i / n, j / n - 0.5), ((i + 1) / n, j / n - 0.5),
                   ((i + 1) / n, (j + 1) / n - 0.5), (i / n, (j + 1) / n - 0.5))
        values = (d[j, i], d[j, i + 1], d[j + 1, i + 1], d[j + 1, i])
        points = []
        for start, end in ((0, 1), (1, 2), (2, 3), (3, 0)):
            v0, v1 = values[start], values[end]
            if (v0 < LEVEL <= v1) or (v1 < LEVEL <= v0):
                fraction = (LEVEL - v0) / (v1 - v0)
                p0, p1 = corners[start], corners[end]
                point = (p0[0] + fraction * (p1[0] - p0[0]), p0[1] + fraction * (p1[1] - p0[1]))
                if not any(max(abs(point[k] - prior[k]) for k in (0, 1)) <= COORD_EPS for prior in points):
                    points.append(point)
        if len(points) != 2:
            result["reason"] = "Isolated tangency or nonunique edge intersection"
            result["cell_j_i"] = [j, i]
            return result
        segments.append(points)
    result["segment_count"] = len(segments)
    if not segments:
        result.update(status="NO_CONTOUR", reason="No d=0.5 segment in the full material strip")
        return result
    seg = np.asarray(segments, dtype=float)
    xs = np.sort(np.unique(seg[:, :, 0]))
    knots = [float(xs[0])]
    # Only coordinates on shared edges that differ by rounding are merged; the actual endpoint heights are kept.
    for x in xs[1:]:
        if x - knots[-1] > COORD_EPS:
            knots.append(float(x))
    if len(knots) < 2:
        result["reason"] = "Contour has no x extent and cannot define two y(x) branches"
        return result
    xmin, xmax = np.min(seg[:, :, 0], axis=1), np.max(seg[:, :, 0], axis=1)
    vertical = (xmax - xmin) <= COORD_EPS
    if np.any(vertical & (xmin > knots[0] + COORD_EPS) & (xmin < knots[-1] - COORD_EPS)):
        result["reason"] = "Interior vertical segment makes a branch non-single-valued"
        return result
    lower, upper = [], []
    for index, (left, right) in enumerate(zip(knots[:-1], knots[1:])):
        mid = 0.5 * (left + right)
        choices = np.flatnonzero(~vertical & (xmin < mid) & (xmax > mid))
        intersections = []
        for k in choices:
            p0, p1 = seg[k]
            slope = (p1[1] - p0[1]) / (p1[0] - p0[0])
            intersections.append((float(p0[1] + slope * (mid - p0[0])), int(k), float(slope)))
        intersections.sort()
        unique = []
        for item in intersections:
            if not unique or abs(item[0] - unique[-1][0]) > COORD_EPS:
                unique.append(item)
        if len(unique) != 2:
            result["reason"] = "Multiple bands, missing branch or disconnected contour support"
            result["invalid_x_interval_mm"] = [left, right]
            result["unique_intersections"] = len(unique)
            return result
        for branch, item in ((lower, unique[0]), (upper, unique[1])):
            _, k, slope = item
            p0 = seg[k, 0]
            yleft = float(p0[1] + slope * (left - p0[0]))
            yright = float(p0[1] + slope * (right - p0[0]))
            if index and abs(branch[-1] - yleft) > COORD_EPS:
                result["reason"] = "Branch cannot be joined continuously at a contour x knot"
                return result
            if not index:
                branch.append(yleft)
            branch.append(yright)
    for k in np.flatnonzero(vertical):
        endpoint = 0 if abs(xmin[k] - knots[0]) <= COORD_EPS else -1
        if np.min(seg[k, :, 1]) < lower[endpoint] - COORD_EPS or np.max(seg[k, :, 1]) > upper[endpoint] + COORD_EPS:
            result["reason"] = "Additional unmatched contour at a support endpoint"
            return result
    result.update(status="COMPLETE", reason="Unique continuous lower and upper piecewise-linear branches",
                  support_x_mm=[knots[0], knots[-1]],
                  branches={"lower": {"x_mm": knots, "y_mm": lower}, "upper": {"x_mm": knots, "y_mm": upper}},
                  no_contour_left_material_interval_mm=[wall, knots[0]] if knots[0] > wall + COORD_EPS else None,
                  no_contour_right_material_interval_mm=[knots[-1], 1.0] if knots[-1] < 1.0 - COORD_EPS else None)
    return result


def unmatched_intervals(domain, other):
    intervals = []
    if domain[0] < other[0]:
        intervals.append([domain[0], min(domain[1], other[0])])
    if domain[1] > other[1]:
        intervals.append([max(domain[0], other[1]), domain[1]])
    return [pair for pair in intervals if pair[1] > pair[0]]


def compare_contours(first, second):
    statuses = (first["status"], second["status"])
    result = {"status": None, "y_offset_mm": None, "y_offset_cells": None,
              "common_max_y_offset_mm": None, "tail_max_y_offset_mm": None, "branches": {}}
    if "INVALID" in statuses:
        result.update(status="INVALID", reason="At least one contour has invalid or nonunique branch geometry")
        return result
    if statuses == ("NO_CONTOUR", "NO_CONTOUR"):
        result.update(status="BOTH_NO_CONTOUR", reason="No two-branch level set exists in either field")
        return result
    if "NO_CONTOUR" in statuses:
        result.update(status="ONE_NO_CONTOUR", reason="One field has a contour and the other does not")
        return result
    for branch in ("lower", "upper"):
        a, b = first["branches"][branch], second["branches"][branch]
        ax, ay, bx, by = (np.asarray(values) for values in (a["x_mm"], a["y_mm"], b["x_mm"], b["y_mm"]))
        knots = np.unique(np.concatenate((ax, bx)))
        # The constant end values of np.interp are an intended pairing of geometric endpoints, not field extrapolation.
        delta = np.abs(np.interp(knots, ax, ay) - np.interp(knots, bx, by))
        common_left, common_right = max(ax[0], bx[0]), min(ax[-1], bx[-1])
        common = (knots >= common_left) & (knots <= common_right) if common_right >= common_left else np.zeros(knots.size, dtype=bool)
        first_tails = unmatched_intervals([float(ax[0]), float(ax[-1])], [float(bx[0]), float(bx[-1])])
        second_tails = unmatched_intervals([float(bx[0]), float(bx[-1])], [float(ax[0]), float(ax[-1])])
        tail = np.zeros(knots.size, dtype=bool)
        for left, right in first_tails + second_tails:
            tail |= (knots >= left) & (knots <= right)
        item = {"y_offset_mm": float(np.max(delta)),
                "common_max_y_offset_mm": float(np.max(delta[common])) if np.any(common) else None,
                "tail_max_y_offset_mm": float(np.max(delta[tail])) if np.any(tail) else 0.0,
                "common_x_interval_mm": [float(common_left), float(common_right)] if common_right >= common_left else None,
                "first_unmatched_intervals_mm": first_tails,
                "second_unmatched_intervals_mm": second_tails,
                "first_endpoints_mm": [[float(ax[0]), float(ay[0])], [float(ax[-1]), float(ay[-1])]],
                "second_endpoints_mm": [[float(bx[0]), float(by[0])], [float(bx[-1]), float(by[-1])]],
                "endpoint_delta_x_first_minus_second_mm": [float(ax[0] - bx[0]), float(ax[-1] - bx[-1])],
                "max_abs_endpoint_delta_x_mm": float(max(abs(ax[0] - bx[0]), abs(ax[-1] - bx[-1]))),
                "comparison_x_knots": int(knots.size), "tail_x_knots": int(np.count_nonzero(tail)),
                "max_difference_at_x_mm": float(knots[int(np.argmax(delta))])}
        result["branches"][branch] = item
    common_values = [value["common_max_y_offset_mm"] for value in result["branches"].values() if value["common_max_y_offset_mm"] is not None]
    result.update(status="COMPLETE", y_offset_mm=max(value["y_offset_mm"] for value in result["branches"].values()),
                  common_max_y_offset_mm=max(common_values) if common_values else None,
                  tail_max_y_offset_mm=max(value["tail_max_y_offset_mm"] for value in result["branches"].values()))
    result["y_offset_cells"] = result["y_offset_mm"] / H
    result["max_abs_endpoint_delta_x_mm"] = max(value["max_abs_endpoint_delta_x_mm"] for value in result["branches"].values())
    return result
