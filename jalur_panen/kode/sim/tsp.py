"""Solver TSP sederhana (tanpa dependensi berat), cukup cepat untuk ribuan titik.

Alur utama: Nearest Neighbor (NN) -> 2-opt. Pilihan lain (method="nn+2opt+oropt") menambah Or-opt. Titik indeks 0 = depot (titik masuk pemanen
di jalan pinggir blok) dan selalu tetap di posisi pertama tur tertutup.

Kualitas dicek terhadap batas bawah MST (panjang Minimum Spanning Tree selalu
<= panjang tur TSP optimal). OR-Tools dipakai hanya jika terpasang (opsional).
"""
import time

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

EPS = 1e-7


def dist_matrix(P, metric="euclidean"):
    m = "cityblock" if metric == "manhattan" else "euclidean"
    return cdist(P, P, metric=m)


def tour_length(t, D):
    t = np.asarray(t)
    return float(D[t, np.roll(t, -1)].sum())


def nearest_neighbor(D, start=0):
    n = len(D)
    visited = np.zeros(n, bool)
    t = np.empty(n, dtype=int)
    cur = start
    for k in range(n):
        t[k] = cur
        visited[cur] = True
        if k == n - 1:
            break
        row = np.where(visited, np.inf, D[cur])
        cur = int(np.argmin(row))
    if start != 0:                                    # putar agar depot di depan
        z = int(np.nonzero(t == 0)[0][0])
        t = np.roll(t, -z)
    return t


def two_opt(t, D, max_passes=60):
    t = t.copy()
    n = len(t)
    if n < 4:
        return t, False
    any_imp = False
    for _ in range(max_passes):
        improved = False
        for i in range(n - 2):
            a, b = t[i], t[i + 1]
            j = np.arange(i + 2, n if i > 0 else n - 1)
            if len(j) == 0:
                continue
            c, d = t[j], t[(j + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            k = int(np.argmin(delta))
            if delta[k] < -EPS:
                jj = j[k]
                t[i + 1:jj + 1] = t[i + 1:jj + 1][::-1]
                improved = any_imp = True
        if not improved:
            break
    return t, any_imp


def or_opt(t, D, seg_lens=(1, 2, 3)):
    t = t.copy()
    n = len(t)
    any_imp = False
    if n < 5:
        return t, False
    for L in seg_lens:
        i = 1
        while i < n - L + 1 and n - L >= 3:
            seg = t[i:i + L]
            p = t[i - 1]
            q = t[(i + L) % n]
            gain = D[p, seg[0]] + D[seg[-1], q] - D[p, q]
            rest = np.concatenate([t[:i], t[i + L:]])
            u, v = rest, np.roll(rest, -1)
            ins_f = D[u, seg[0]] + D[seg[-1], v] - D[u, v]
            ins_r = D[u, seg[-1]] + D[seg[0], v] - D[u, v]
            kf, kr = int(np.argmin(ins_f)), int(np.argmin(ins_r))
            if ins_f[kf] <= ins_r[kr]:
                k, best, s2 = kf, ins_f[kf], seg
            else:
                k, best, s2 = kr, ins_r[kr], seg[::-1]
            if best - gain < -EPS:
                t = np.concatenate([rest[:k + 1], s2, rest[k + 1:]])
                any_imp = True
            else:
                i += 1
    return t, any_imp


def improve(t, D, max_rounds=6, max_passes=60, use_or=True):
    for _ in range(max_rounds):
        t, a = two_opt(t, D, max_passes)
        b = False
        if use_or:
            t, b = or_opt(t, D)
        if not (a or b):
            break
    return t


def solve(P, metric="euclidean", method="nn+2opt", max_rounds=6, max_passes=60,
          restarts=0, rng=None, D=None):
    """P[0] = depot. Mengembalikan (tur, panjang, waktu_hitung_detik)."""
    t0 = time.perf_counter()
    if D is None:
        D = dist_matrix(P, metric)
    n = len(P)
    if n <= 3:
        t = np.arange(n)
        return t, tour_length(t, D), time.perf_counter() - t0
    t = nearest_neighbor(D, 0)
    if method == "nn":
        return t, tour_length(t, D), time.perf_counter() - t0
    if method == "nn+2opt":
        t, _ = two_opt(t, D, max_passes * max_rounds)
        return t, tour_length(t, D), time.perf_counter() - t0
    best = improve(t, D, max_rounds, max_passes)
    best_len = tour_length(best, D)
    rng = rng or np.random.default_rng(0)
    for _ in range(restarts):
        s = int(rng.integers(0, n))
        t2 = improve(nearest_neighbor(D, s), D, max_rounds, max_passes)
        L2 = tour_length(t2, D)
        if L2 < best_len - EPS:
            best, best_len = t2, L2
    return best, best_len, time.perf_counter() - t0


def mst_lower_bound(P, metric="euclidean", D=None):
    if D is None:
        D = dist_matrix(P, metric)
    return float(minimum_spanning_tree(D).sum())


def solve_ortools(P, metric="euclidean", time_limit_s=30):
    """Opsional: Guided Local Search OR-Tools. Mengembalikan None jika tidak terpasang."""
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except Exception:
        return None
    t0 = time.perf_counter()
    D = dist_matrix(P, metric)
    Di = np.rint(D * 100).astype(np.int64)            # cm, integer
    n = len(P)
    mgr = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(mgr)
    cb = routing.RegisterTransitCallback(lambda i, j: int(Di[mgr.IndexToNode(i), mgr.IndexToNode(j)]))
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    prm = pywrapcp.DefaultRoutingSearchParameters()
    prm.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    prm.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    prm.time_limit.seconds = int(time_limit_s)
    sol = routing.SolveWithParameters(prm)
    if sol is None:
        return None
    idx, t = routing.Start(0), []
    while not routing.IsEnd(idx):
        t.append(mgr.IndexToNode(idx))
        idx = sol.Value(routing.NextVar(idx))
    t = np.array(t)
    return t, tour_length(t, D), time.perf_counter() - t0


def is_valid_tour(t, n):
    t = np.asarray(t)
    return len(t) == n and t[0] == 0 and np.array_equal(np.sort(t), np.arange(n))
