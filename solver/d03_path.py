"""Crack path, native damage-contour centre line and initiation location diagnostics."""

import math

import numpy as np

from d02a_contour import COORD_EPS


LEVEL = 0.5
TIP_RADIUS = 0.03


def cell_mean(field):
    return (field[:-1, :-1] + field[:-1, 1:] + field[1:, 1:] + field[1:, :-1])/4.0


def contour_midline(d, active, a):
    """Use the linear edge intersections of d=0.5 and join only the upper and lower branches of real material cells."""
    n = active.shape[0]
    bl, br, tr, tl = d[:-1, :-1], d[:-1, 1:], d[1:, 1:], d[1:, :-1]
    code = ((bl >= LEVEL).astype(np.uint8) + 2*(br >= LEVEL).astype(np.uint8)
            + 4*(tr >= LEVEL).astype(np.uint8) + 8*(tl >= LEVEL).astype(np.uint8))
    crossed = active & (code > 0) & (code < 15) & (((np.arange(n)+1)/n)[None, :] > a)
    if np.any(crossed & ((code == 5) | (code == 10))):
        return dict(status="UNRESOLVED_SADDLE", branches=[])
    segments = []
    for j, i in np.argwhere(crossed):
        corners = np.array(((i, j), (i+1, j), (i+1, j+1), (i, j+1)))/n
        values = d[j, i], d[j, i+1], d[j+1, i+1], d[j+1, i]
        points = []
        for first, second in ((0, 1), (1, 2), (2, 3), (3, 0)):
            v0, v1 = values[first], values[second]
            if (v0 < LEVEL <= v1) or (v1 < LEVEL <= v0):
                point = corners[first] + (LEVEL-v0)/(v1-v0)*(corners[second]-corners[first])
                if not any(np.max(np.abs(point-other)) <= COORD_EPS for other in points):
                    points.append(point)
        if len(points) == 1:
            continue
        if len(points) != 2:
            return dict(status="DEGENERATE_CELL", branches=[], cell_j_i=[int(j), int(i)])
        p0, p1 = sorted(points, key=lambda xy: xy[0])
        if p1[0]-p0[0] <= COORD_EPS or p1[0] <= a:
            continue
        if p0[0] < a:
            p0 = p0 + (a-p0[0])/(p1[0]-p0[0])*(p1-p0)
        segments.append((p0, p1))
    if not segments:
        return dict(status="NO_CONTOUR", branches=[])
    seg = np.asarray(segments, dtype=np.float64)
    knots = []
    for x in np.sort(np.unique(seg[:, :, 0])):
        if not knots or x-knots[-1] > COORD_EPS:
            knots.append(float(x))
    groups, gaps = [], []
    for left, right in zip(knots[:-1], knots[1:]):
        mid = (left+right)*0.5
        choices = seg[(seg[:, 0, 0] < mid) & (seg[:, 1, 0] > mid)]
        slope = (choices[:, 1, 1]-choices[:, 0, 1])/(choices[:, 1, 0]-choices[:, 0, 0])
        center = choices[:, 0, 1] + slope*(mid-choices[:, 0, 0])
        unique = []
        for k in np.argsort(center):
            if not unique or abs(center[k]-center[unique[-1]]) > COORD_EPS:
                unique.append(int(k))
        if len(unique) != 2:
            gaps.append([left, right, len(unique)])
            continue
        y0 = center[unique] + slope[unique]*(left-mid)
        y1 = center[unique] + slope[unique]*(right-mid)
        if (groups and abs(groups[-1]["x"][-1]-left) <= COORD_EPS
                and abs(groups[-1]["lower_y"][-1]-y0[0]) <= COORD_EPS
                and abs(groups[-1]["upper_y"][-1]-y0[1]) <= COORD_EPS):
            group = groups[-1]
        else:
            group = dict(x=[left], lower_y=[float(y0[0])], upper_y=[float(y0[1])], midpoint_y=[float(y0.mean())])
            groups.append(group)
        group["x"].append(right)
        group["lower_y"].append(float(y1[0]))
        group["upper_y"].append(float(y1[1]))
        group["midpoint_y"].append(float(y1.mean()))
    full = len(groups) == 1 and groups[0]["x"][0] <= a+COORD_EPS and groups[0]["x"][-1] >= 1.0-COORD_EPS
    return dict(status="COMPLETE" if full else "PARTIAL_COVERAGE", branches=groups, interior_gaps=gaps)


def onset_angle(contour, a):
    for branch in contour["branches"]:
        xi, yi = np.asarray(branch["x"]), np.asarray(branch["midpoint_y"])
        near_tip = (xi >= a) & (xi <= a+TIP_RADIUS)
        if np.count_nonzero(near_tip) >= 2:
            return math.degrees(math.atan(float(np.polyfit(xi[near_tip], yi[near_tip], 1)[0])))
    return None


def terminal_path(d, active, a):
    n = active.shape[0]
    cells = np.where(active, cell_mean(d), -np.inf)
    j = np.argmax(cells, axis=0)
    i = np.flatnonzero(cells[j, np.arange(n)] >= LEVEL)
    x, y = (i+0.5)/n, (j[i]+0.5)/n
    inside = x >= a
    contour = contour_midline(d, active, a)
    return dict(x=x.tolist(), y=y.tolist(), contour=contour, initial_contour_angle_deg=onset_angle(contour, a),
                maximum_offset_mm=float(np.max(np.abs(y-0.5))) if y.size else None,
                ligament_maximum_offset_mm=float(np.max(np.abs(y[inside]-0.5))) if np.any(inside) else None)


def first_damaged_cells(s, d, sigma, active):
    n = active.shape[0]
    j, i = np.nonzero(active & (d >= LEVEL))
    if not len(i):
        return None
    return dict(s=s, x=((i+0.5)/n).tolist(), y=((j+0.5)/n).tolist(), d=d[j, i].tolist(),
                sigma_h=sigma[j, i].tolist())


def initiation(snapshots, active, a, psi):
    """Interpolate cell fields at a given load a posteriori; the accepted solver loads are unchanged."""
    n = active.shape[0]
    loads = np.asarray([s for s, *_ in snapshots])
    void = np.pad(~active, 1)
    adjacent = void[1:-1, :-2] | void[1:-1, 2:] | void[:-2, 1:-1] | void[2:, 1:-1]
    xc, yc = np.meshgrid((np.arange(n)+0.5)/n, (np.arange(n)+0.5)/n)
    sidewall = active & adjacent & (-(xc-a)*math.cos(math.radians(psi))-(yc-0.5)*math.sin(math.radians(psi)) > 1/n)
    distant_sidewall = sidewall & (np.hypot(xc-a, yc-0.5) > TIP_RADIUS)
    coordinates = []
    for target in (0.5*loads[-1], 0.8*loads[-1], loads[-2]):
        hi = int(np.searchsorted(loads, target))
        lo = hi if target == loads[hi] else hi-1
        weight = 0.0 if lo == hi else float((target-loads[lo])/(loads[hi]-loads[lo]))
        _, d0, sigma0 = snapshots[lo]
        _, d1, sigma1 = snapshots[hi]
        d = (1.0-weight)*d0 + weight*d1
        sigma = (1.0-weight)*sigma0 + weight*sigma1
        ij = np.unravel_index(np.argmax(np.where(active, d, -np.inf)), d.shape)
        side = np.unravel_index(np.argmax(np.where(sidewall, d, -np.inf)), d.shape)
        distant = np.unravel_index(np.argmax(np.where(distant_sidewall, d, -np.inf)), d.shape)
        distance = float(math.hypot(xc[ij]-a, yc[ij]-0.5))
        coordinates.append(dict(s=float(target), bracket_s=loads[[lo, hi]].tolist(), max_d=float(d[ij]),
                                x=float(xc[ij]), y=float(yc[ij]), tip_distance=distance,
                                sigma_h=float(sigma[ij]), pass_tip=distance <= TIP_RADIUS,
                                sidewall_max_d=dict(x=float(xc[side]), y=float(yc[side]), d=float(d[side]),
                                                    sigma_h=float(sigma[side])) if np.any(sidewall) else None,
                                outside_tip_sidewall_max_d=dict(x=float(xc[distant]), y=float(yc[distant]),
                                                                 d=float(d[distant]), sigma_h=float(sigma[distant]))
                                if np.any(distant_sidewall) else None))
    first = None
    for s, d, sigma in snapshots[1:]:
        first = first_damaged_cells(s, d, sigma, active)
        if first is not None:
            break
    return dict(status="PASS" if all(row["pass_tip"] for row in coordinates) else "FAIL",
                locations=coordinates, first_d_ge_05=first)
