"""Tiny assignment solver.

The bot only ever matches a handful of tracks to detections, and a hand of
five card slots to their art, so the O(n^3) Hungarian algorithm below is more
than enough. It replaces ``scipy.optimize.linear_sum_assignment``: scipy adds
roughly a hundred megabytes to the packaged exe, which made the one-file
build slow to unpack on launch.
"""
from __future__ import annotations

import numpy as np

INF = float("inf")


def linear_sum_assignment(cost) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost assignment for a small 2-D cost matrix.

    Returns row and column index arrays, matching scipy's interface. When
    there are more rows than columns, every column is used and the extra
    rows are dropped (again like scipy). Infinite costs are never chosen
    while any feasible assignment exists.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost matrix must be 2-D")
    rows_n, cols_n = cost.shape
    if rows_n == 0 or cols_n == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    transposed = rows_n > cols_n
    if transposed:
        cost = cost.T
        rows_n, cols_n = cols_n, rows_n

    # Standard shortest-augmenting-path Hungarian algorithm (e-maxx), using
    # 1-based working arrays. infeasible pairs stay at inf and are never
    # picked unless the whole row is infeasible.
    u = [0.0] * (rows_n + 1)
    v = [0.0] * (cols_n + 1)
    p = [0] * (cols_n + 1)
    way = [0] * (cols_n + 1)
    for i in range(1, rows_n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (cols_n + 1)
        used = [False] * (cols_n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            row = cost[i0 - 1]
            ui = u[i0]
            for j in range(1, cols_n + 1):
                if used[j]:
                    continue
                cur = float(row[j - 1]) - ui - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if delta == INF:
                # Nothing feasible left for this row: leave it unmatched.
                break
            for j in range(cols_n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        if delta == INF:
            continue
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    out_rows: list[int] = []
    out_cols: list[int] = []
    for j in range(1, cols_n + 1):
        if p[j]:
            out_rows.append(p[j] - 1)
            out_cols.append(j - 1)
    if transposed:
        out_rows, out_cols = out_cols, out_rows
    return np.asarray(out_rows, dtype=int), np.asarray(out_cols, dtype=int)
