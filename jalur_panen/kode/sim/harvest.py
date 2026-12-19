"""Model panen individu: tiap pemanen punya ancak + motor berkeranjang, setor ke titik kumpul.

S0  : rute melewati SEMUA pohon di ancak (lurus di garis tengah lorong atau zigzag), ancak dibagi rata
      menurut jumlah pohon ("mandor buta").
S1: rute TSP hanya ke pohon target hasil peta (konfirmasi singkat), ancak dibagi rata
      menurut beban kerja dari peta (jumlah pohon target).

Aturan gerak: jarak > ride_threshold -> naik motor (naik + turun), selain itu jalan kaki
(motor didorong/ikut). Keranjang penuh -> ke titik kumpul, bongkar, lalu lanjut ke pohon berikut.
Waktu kerja manusia (jalan, cek, panen, bongkar, naik/turun) dibagi faktor kecepatan pemanen.
"""
import math

import numpy as np

from . import tsp as tsplib

COMP = ["jalan", "motor", "naik_turun", "cek", "panen", "bongkar"]


def speed_factors(cfg, n):
    cv = cfg["harvest"]["speed_cv"]
    rng = np.random.default_rng([cfg["seed"], 99])
    if cv <= 0:
        return np.ones(n)
    s = math.sqrt(math.log(1 + cv ** 2))
    return rng.lognormal(-s * s / 2, s, n)


class Ctx:
    """Data blok yang dipakai simulasi rute (array numpy, cepat diakses)."""

    def __init__(self, block, cfg, check_s, target_mask=None, tp_mask=None, walk_mode="direct", dwell_kind=None):
        h = cfg["harvest"]
        self.P = block.trees[["x", "y"]].to_numpy()
        # posisi berdiri saat cek: "direct" = di pohon (zigzag / TSP);
        # "straight" = proyeksi pohon pada garis tengah lorong (jalan lurus seperti UAV),
        #   pohon matang -> belok ke pohon dan kembali (detour) saat panen
        self.W = self.P
        self.detour = np.zeros(len(self.P))
        if walk_mode == "straight":
            ly = lane_center_y(block)
            self.W = np.column_stack([self.P[:, 0], ly])
            self.detour = 2 * np.abs(self.P[:, 1] - ly)
        self.ripe = block.trees.ripe.to_numpy() if tp_mask is None else tp_mask
        self.dwell = check_s
        self.dwell_kind = dwell_kind or SEG_CHECK
        self.cfg = h
        self.block = block
        self.target_mask = target_mask


def lane_center_y(block):
    """y garis tengah lorong (pasangan baris 2k, 2k+1) untuk tiap pohon."""
    t = block.trees
    rows = np.sort(t.row.unique())
    ry = t.groupby("row").y.first()
    yc = {}
    for k in range(0, len(rows), 2):
        if k + 1 < len(rows):
            y = 0.5 * (ry[rows[k]] + ry[rows[k + 1]])
            yc[rows[k]] = yc[rows[k + 1]] = y
        else:
            yc[rows[k]] = ry[rows[k]] + block.row_spacing / 2
    return t.row.map(yc).to_numpy()


# jenis segmen jejak waktu (dipakai peta rute, Gantt, dan CSV jejak)
SEG_WALK = "jalan kaki"
SEG_RIDE = "naik motor"
SEG_MOUNT = "naik dan turun motor"
SEG_CHECK = "memeriksa pohon"
SEG_CONFIRM = "konfirmasi pohon target"
SEG_HARVEST = "panen"
SEG_SETOR = "setor ke titik kumpul"
SEG_UNLOAD = "bongkar"
SEG_IDLE = "menganggur"
SEG_KINDS = [SEG_WALK, SEG_RIDE, SEG_MOUNT, SEG_CHECK, SEG_CONFIRM, SEG_HARVEST, SEG_SETOR, SEG_UNLOAD,
             SEG_IDLE]


def simulate(ctx, stops, cps, start_cp, f, keep_path=False, keep_timeline=False):
    """Simulasi satu pemanen. stops: indeks pohon berurutan; cps: titik kumpul per stop.
    Mengembalikan dict waktu komponen, waktu selesai tiap stop, total, jarak motor, dll.
    keep_timeline: rekam segmen (t0, t1, jenis, x0, y0, x1, y1, pohon) untuk peta dan Gantt."""
    h = ctx.cfg
    P, ripe, W, DET = ctx.P, ctx.ripe, ctx.W, ctx.detour
    walk = h["walk_mps"] * f
    vl, ve = h["motor_loaded_mps"], h["motor_empty_mps"]
    thr = h["ride_threshold_m"]
    mnt = h["mount_s"] / f
    harv = h["harvest_min_per_tree"] * 60 / f
    unl = h["unload_min"] * 60 / f
    dwell = ctx.dwell / f
    dwell_kind = getattr(ctx, "dwell_kind", SEG_CHECK)
    cap = h["motor_capacity"]
    c = dict.fromkeys(COMP, 0.0)
    ride_m = walk_m = 0.0
    trips = 0
    harvested = 0
    t = 0.0
    px, py = start_cp
    load = 0
    max_load = 0
    done = np.empty(len(stops))
    path = [(px, py, 0)] if keep_path else None
    segs = [] if keep_timeline else None

    def rec(dt, kind, x0, y0, x1, y1, tree=-1):
        if segs is not None and dt > 0:
            segs.append((t - dt, t, kind, x0, y0, x1, y1, tree))

    def move(x, y, loaded, setor=False):
        nonlocal t, px, py, ride_m, walk_m
        d = math.hypot(x - px, y - py)
        x0, y0 = px, py
        if d > thr:
            dt = d / (vl if loaded else ve)
            c["motor"] += dt
            c["naik_turun"] += 2 * mnt
            t += mnt
            rec(mnt, SEG_MOUNT, x0, y0, x0, y0)
            t += dt
            rec(dt, SEG_SETOR if setor else SEG_RIDE, x0, y0, x, y)
            t += mnt
            rec(mnt, SEG_MOUNT, x, y, x, y)
            ride_m += d
            kind = 1
        else:
            dt = d / walk
            c["jalan"] += dt
            t += dt
            rec(dt, SEG_SETOR if setor else SEG_WALK, x0, y0, x, y)
            walk_m += d
            kind = 0
        px, py = x, y
        if keep_path:
            path.append((x, y, kind if not loaded or kind == 0 else 2))

    for i, s in enumerate(stops):
        move(W[s, 0], W[s, 1], load > 0)
        c["cek"] += dwell
        t += dwell
        rec(dwell, dwell_kind, px, py, px, py, int(s))
        if ripe[s]:
            half = DET[s] / 2 / walk if DET[s] > 0 else 0.0
            if half > 0:                         # belok ke pohon matang lalu kembali ke lorong
                c["jalan"] += 2 * half
                walk_m += DET[s]
                t += half
                rec(half, SEG_WALK, W[s, 0], W[s, 1], P[s, 0], P[s, 1], int(s))
            c["panen"] += harv
            t += harv
            rec(harv, SEG_HARVEST, P[s, 0], P[s, 1], P[s, 0], P[s, 1], int(s))
            if half > 0:
                t += half
                rec(half, SEG_WALK, P[s, 0], P[s, 1], W[s, 0], W[s, 1], int(s))
                if keep_path:
                    path.append((P[s, 0], P[s, 1], 0))
                    path.append((W[s, 0], W[s, 1], 0))
            load += 1
            harvested += 1
            max_load = max(max_load, load)
            if load >= cap:
                move(cps[i][0], cps[i][1], True, setor=True)
                c["bongkar"] += unl
                t += unl
                rec(unl, SEG_UNLOAD, px, py, px, py)
                load = 0
                trips += 1
        done[i] = t
    end_stops = t
    last_cp = cps[-1] if len(stops) else start_cp
    if (px, py) != tuple(last_cp) or load > 0:
        move(last_cp[0], last_cp[1], load > 0, setor=load > 0)
        if load > 0:
            c["bongkar"] += unl
            t += unl
            rec(unl, SEG_UNLOAD, px, py, px, py)
            trips += 1
    return dict(total=t, end_stops=end_stops, done=done, comp=c, ride_m=ride_m,
                walk_m=walk_m, trips=trips, harvested=harvested, path=path, max_load=max_load,
                segs=segs)


# ------------------------------------------------------------------ ancak & titik kumpul
def collection_point(block, pts, mode, first_pt=None):
    if mode == "center":
        return (0.5 * (block.x0 + block.x1), 0.5 * (block.y0 + block.y1))
    ref = first_pt if first_pt is not None else pts.mean(axis=0)
    xm = 0.5 * (block.x0 + block.x1)
    x = block.x0 if ref[0] < xm else block.x1
    return (x, float(pts[:, 1].mean()))


def split_chunks(order, n):
    return [c for c in np.array_split(order, n)]


def plan_routes(ctx, method, n, serp, cp_mode, tsp_cache=None):
    """Buat rute awal tiap pemanen. Mengembalikan list (stops, cp) dan statistik TSP."""
    P = ctx.P
    routes = []
    tstat = dict(nn_m=0.0, opt_m=0.0, mst_m=0.0, solve_s=0.0)
    if method == "S0":
        for ch in split_chunks(serp, n):
            cp = collection_point(ctx.block, P[ch], cp_mode, first_pt=P[ch[0]])
            routes.append((np.asarray(ch), cp))
        return routes, None
    tgt_order = serp[ctx.target_mask[serp]]
    for ch in split_chunks(tgt_order, n):
        cp = collection_point(ctx.block, P[ch], cp_mode) if len(ch) else \
            (ctx.block.x0, 0.5 * (ctx.block.y0 + ctx.block.y1))
        key = (tuple(ch.tolist()), cp)
        if tsp_cache is not None and key in tsp_cache:
            stops, st = tsp_cache[key]
        else:
            stops, st = tsp_route(P, ch, cp)
            if tsp_cache is not None:
                tsp_cache[key] = (stops, st)
        for k in tstat:
            tstat[k] += st[k]
        routes.append((stops, cp))
    return routes, tstat


def tsp_route(P, ch, cp):
    if len(ch) == 0:
        return np.array([], int), dict(nn_m=0.0, opt_m=0.0, mst_m=0.0, solve_s=0.0)
    pts = np.vstack([np.asarray(cp)[None, :], P[ch]])
    D = tsplib.dist_matrix(pts)
    t_nn = tsplib.nearest_neighbor(D, 0)
    nn_len = tsplib.tour_length(t_nn, D)
    tour, L, sec = tsplib.solve(pts, D=D)
    assert tsplib.is_valid_tour(tour, len(pts))
    mst = tsplib.mst_lower_bound(pts, D=D)
    return ch[tour[1:] - 1], dict(nn_m=nn_len, opt_m=L, mst_m=mst, solve_s=sec)


# ------------------------------------------------------------------ evaluasi satu n
def evaluate(ctx, method, n, serp, cfg, cp_mode=None, work_sharing=None, tsp_cache=None,
             keep_path=False, keep_timeline=False):
    h = cfg["harvest"]
    cp_mode = cp_mode or h["collection_point"]
    ws = h["work_sharing"] if work_sharing is None else work_sharing
    routes, tstat = plan_routes(ctx, method, n, serp, cp_mode, tsp_cache)
    fac = speed_factors(cfg, n)
    stops = [r[0] for r in routes]
    cps = [[r[1]] * len(r[0]) for r in routes]
    home = [r[1] for r in routes]
    sims = [simulate(ctx, stops[k], cps[k], home[k], fac[k]) for k in range(n)]
    n_share = 0
    transfers = []
    if ws and n > 1:
        n_share = _work_sharing(ctx, stops, cps, home, fac, sims, log=transfers)
    if keep_path or keep_timeline:
        sims = [simulate(ctx, stops[k], cps[k], home[k], fac[k], keep_path=keep_path,
                         keep_timeline=keep_timeline) for k in range(n)]
    if keep_timeline:                                  # menganggur sampai pemanen terakhir selesai
        mk = max(s["total"] for s in sims)
        for k, s in enumerate(sims):
            if mk - s["total"] > 0:
                hx, hy = home[k] if not s["segs"] else (s["segs"][-1][5], s["segs"][-1][6])
                s["segs"].append((s["total"], mk, SEG_IDLE, hx, hy, hx, hy, -1))
    tot = np.array([s["total"] for s in sims])
    comp = {k: float(sum(s["comp"][k] for s in sims)) for k in COMP}
    return dict(n=n, makespan_s=float(tot.max()), person_s=float(tot.sum()), totals=tot,
                comp=comp, ride_m=float(sum(s["ride_m"] for s in sims)),
                walk_m=float(sum(s["walk_m"] for s in sims)),
                trips=int(sum(s["trips"] for s in sims)),
                harvested=int(sum(s["harvested"] for s in sims)),
                visits=int(sum(len(s) for s in stops)),
                n_share=n_share, tsp=tstat, stops=stops, home=home, cps=cps, sims=sims,
                factors=fac, transfers=transfers)


def _work_sharing(ctx, stops, cps, home, fac, sims, min_gain_s=60.0, log=None):
    """Pemanen yang selesai lebih awal mengambil separuh sisa pohon di ujung rute pemanen
    dengan sisa waktu terpanjang. Diterima hanya jika makespan pasangan turun > min_gain_s."""
    n = len(stops)
    closed = np.zeros(n, bool)
    shares = 0
    for _ in range(6 * n):
        ends = np.array([sims[k]["end_stops"] if not closed[k] else np.inf for k in range(n)])
        a = int(np.argmin(ends))
        if not np.isfinite(ends[a]):
            break
        ta = sims[a]["end_stops"]
        tot = np.array([s["total"] for s in sims])
        tot[a] = -1
        b = int(np.argmax(tot))
        if tot[b] - ta <= min_gain_s or len(stops[b]) < 2:
            closed[a] = True
            continue
        done_b = sims[b]["done"]
        start_b = np.concatenate([[0.0], done_b[:-1]])
        unstarted = np.nonzero(start_b >= ta)[0]
        r = len(unstarted)
        take = r // 2
        if take < 1:
            closed[a] = True
            continue
        cut = len(stops[b]) - take
        tail = stops[b][cut:]
        tail_cp = cps[b][cut:]
        last = ctx.P[stops[a][-1]] if len(stops[a]) else np.asarray(home[a])
        d_f = math.dist(last, ctx.P[tail[0]])
        d_r = math.dist(last, ctx.P[tail[-1]])
        if d_r < d_f:
            tail, tail_cp = tail[::-1], tail_cp[::-1]
        new_a = (np.concatenate([stops[a], tail]), list(cps[a]) + list(tail_cp))
        new_b = (stops[b][:cut], cps[b][:cut])
        sa = simulate(ctx, new_a[0], new_a[1], home[a], fac[a])
        sb = simulate(ctx, new_b[0], new_b[1], home[b], fac[b])
        if max(sa["total"], sb["total"]) < max(sims[a]["total"], sims[b]["total"]) - min_gain_s:
            stops[a], cps[a] = new_a
            stops[b], cps[b] = new_b
            sims[a], sims[b] = sa, sb
            shares += 1
            if log is not None:
                log.append(dict(dari=b + 1, ke=a + 1, jam=ta / 3600, jumlah_pohon=int(take)))
        else:
            closed[a] = True
    return shares


# ------------------------------------------------------------------ jumlah pemanen minimum
def min_harvesters(ctx, method, serp, cfg, **kw):
    """Binary search jumlah pemanen minimum agar makespan <= jam kerja."""
    limit = cfg["harvest"]["work_hours"] * 3600
    h = cfg["harvest"]
    n_ripe = int(ctx.ripe.sum()) if method == "S0" else int((ctx.ripe & ctx.target_mask).sum())
    lo = max(1, int(n_ripe * h["harvest_min_per_tree"] * 60 / limit))
    cache = {}

    def ev(n):
        if n not in cache:
            cache[n] = evaluate(ctx, method, n, serp, cfg, **kw)
        return cache[n]

    hi = max(lo + 1, int(lo * 1.6))
    while ev(hi)["makespan_s"] > limit:
        lo = hi
        hi = int(hi * 1.5) + 1
        if hi > h["max_harvesters"]:
            raise RuntimeError("Pemanen melebihi max_harvesters")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ev(mid)["makespan_s"] <= limit:
            hi = mid
        else:
            lo = mid
    if lo >= 1 and ev(lo)["makespan_s"] <= limit:
        hi = lo
    return ev(hi), {k: v["makespan_s"] for k, v in cache.items()}
