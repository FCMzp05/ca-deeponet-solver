"""Classify crack initiation and boundary contact from the native cell damage of the accepted state."""

import math

import numpy as np

from d03_path import LEVEL, TIP_RADIUS, cell_mean


def first_crack(step, load, peak_damage, xy, a, edge_rows, edge_masks):
    n = edge_masks[0].size
    x, y = xy
    evidence = dict(step=step, s=load, max_d=peak_damage, x=x, y=y,
                    distance_mm=math.hypot(x-a, y-.5))
    for name, row, mask in zip(("bottom", "top"), edge_rows, edge_masks, strict=True):
        cells = np.flatnonzero(mask & (cell_mean(row)[0] >= LEVEL))
        evidence[f"{name}_x_range"] = ((np.asarray([cells[0], cells[-1]])+.5)/n).tolist() if cells.size else None
    return evidence


def terminal_edges(damage, active, initiation):
    n = active.shape[0]
    cells = np.where(active, cell_mean(damage), -np.inf)
    contact = cells >= .95
    edge_set = [name for name, reached in (("right", contact[:, -1].any()), ("top", contact[-1].any()),
                                          ("bottom", contact[0].any())) if reached]
    y_end = (int(np.argmax(cells[:, -1]))+.5)/n if "right" in edge_set else None
    xc = (np.arange(n)+.5)/n
    outside_corners = np.hypot(np.minimum(xc, 1.0-xc), .5/n) >= .1
    top = contact[-1] & outside_corners
    bottom = contact[0] & outside_corners
    disconnected = []
    locations = {}
    if top.any() or bottom.any():
        from scipy.ndimage import label

        # Starting from the first cell satisfying the guard, connect the terminal d>=0.5 region through shared edges.
        labels, _ = label(cells >= LEVEL)
        root = 0 if initiation is None else labels[int(initiation["y"]*n), int(initiation["x"]*n)]
        for name, contacts, row_labels, y in (("top", top, labels[-1], xc[-1]),
                                             ("bottom", bottom, labels[0], xc[0])):
            isolated = np.flatnonzero(contacts & ((root == 0) | (row_labels != root)))
            if isolated.size:
                disconnected.append(name)
                locations[name] = [[float(xc[isolated[0]]), float(y)],
                                   [float(xc[isolated[-1]]), float(y)]]
    edge_flag = "right" not in edge_set or bool(disconnected)
    near_edge = not edge_flag and (y_end < .1 or y_end > .9 or len(edge_set) > 1)
    result = dict(edge_set=edge_set, y_end=y_end, near_edge=near_edge, edge_flag=edge_flag,
                  disconnected_horizontal_edges=disconnected)
    if locations:
        result["disconnected_horizontal_contacts"] = locations
    return result
