"""Patch untuk run_final.py (dipasang saat runtime, modul sim/ tidak diubah).

1. Pohon matang Bernoulli per pohon: p(T) = 0,166 x T / 10, maks 1 tandan per pohon.
   Undian u ~ U(0,1) per pohon dengan rng [seed, 2026] (seed bawaan run_final = 144) (tidak bergantung T), pohon matang = u < p(T).
   Jadi himpunan pohon matang bersarang antar T (common random numbers) dan sama untuk S0 dan S1.
2. Titik kumpul: 8 titik tetap per blok. x = tepi kiri / kanan bbox pohon blok,
   y = ymin + (1/8, 3/8, 5/8, 7/8) x tinggi bbox pohon blok. Dipilih titik terdekat ke
   first_pt (S0) atau ke rata-rata pts (S1).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # skenario/
ROOT = HERE.parent                              # kode/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GRID = {7: (7, 1), 8: (4, 2), 9: (3, 3), 10: (5, 2)}
GRID_JALUR = {7: (7, 1), 8: (8, 1), 9: (9, 1), 10: (10, 1)}   # percobaan --grid jalur (aturan B: T kolom x 1 baris)
P_BASE = 0.166
Y_FRACS = (1 / 8, 3 / 8, 5 / 8, 7 / 8)

FIXED_SETS = {
    "data.ripe_target_frac": None,
    "economics.bunch_kg": 18,
    "harvest.check_s": 3,
    "harvest.confirm_s": 9,
    "harvest.motor_loaded_mps": 1.7,
    "harvest.motor_empty_mps": 1.7,
    "harvest.motor_capacity": 9,
    "harvest.unload_min": 1.0,
    "harvest.mount_s": 15,
    "harvest.ride_threshold_m": 73,
    "harvest.speed_cv": 0.05,
    "harvest.work_sharing": False,
    "harvest.harvest_min_per_tree": 5,
    "economics.no_survey_day_frac": 0,
    "economics.harvester_wage_month": 9000000,
    "economics.pilot_wage_month": 15000000,
    "economics.harvester_motor_km_per_l": 40,
    "economics.maintenance_frac_year": 0,
    "economics.fn_loss_frac": 1.0,
    "economics.manual_miss_frac": 0,
    "s1_drone.battery_capacity_min": 23,
    "s1_drone.charge_min": 45,
}


def p_ripe(T):
    return P_BASE * T / 10.0


def bernoulli_ripe(df, T, seed):
    """Set ulang ripe / ripe_bunches secara Bernoulli per pohon (urutan baris CSV)."""
    df = df.copy()
    u = np.random.default_rng([int(seed), 2026]).random(len(df))
    ripe = u < p_ripe(T)
    df["ripe"] = ripe
    df["ripe_bunches"] = ripe.astype(int)
    return df


def make_bernoulli_loader(orig, T, seed):
    def load_trees_bernoulli(cfg):
        return bernoulli_ripe(orig(cfg), T, seed)
    load_trees_bernoulli.__wrapped__ = orig
    return load_trees_bernoulli


def block_points(block):
    """8 titik kumpul tetap (x, y) untuk satu blok, urutan: kiri y1..y4, kanan y1..y4."""
    t = block.trees
    xmin, xmax = float(t.x.min()), float(t.x.max())
    ymin, ymax = float(t.y.min()), float(t.y.max())
    h = ymax - ymin
    ys = [ymin + f * h for f in Y_FRACS]
    return [(xmin, y) for y in ys] + [(xmax, y) for y in ys]


_CACHE = {}


def collection_point_8(block, pts, mode, first_pt=None):
    """Pengganti sim.harvest.collection_point (argumen mode diabaikan)."""
    key = (block.day, block.x0, block.y0)
    cands = _CACHE.get(key)
    if cands is None:
        cands = _CACHE[key] = block_points(block)
    ref = np.asarray(first_pt if first_pt is not None else np.asarray(pts).mean(axis=0), float)
    best = min(cands, key=lambda c: math.hypot(c[0] - ref[0], c[1] - ref[1]))
    return (float(best[0]), float(best[1]))       # tuple: dipakai sebagai kunci cache TSP


def install(T, seed, run_all_module=None):
    """Pasang semua patch. Harus dipanggil SEBELUM Pool dibuat (start method fork)."""
    import sim.field
    import sim.harvest
    orig = getattr(sim.field.load_trees, "__wrapped__", sim.field.load_trees)
    loader = make_bernoulli_loader(orig, T, seed)
    sim.field.load_trees = loader
    if run_all_module is not None:
        run_all_module.load_trees = loader          # run_all memakai nama hasil from-import
    sim.harvest.collection_point = collection_point_8
    return loader


def write_points_csv(blocks, path):
    import pandas as pd
    rows = []
    for b in blocks:
        for k, (x, y) in enumerate(block_points(b), 1):
            rows.append(dict(hari=b.day, titik=k, sisi="kiri" if k <= 4 else "kanan", x=x, y=y))
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------- varian: pohon matang di S0 diperiksa lebih lama
def install_s0_ripe_extra(extra_s):
    """S0: pohon matang mendapat tambahan extra_s detik (mis. 9 - check_s = 6 s) sebelum dipanen.
    Di simulate() (sim/harvest.py:142-154) setiap stop S0 mendapat dwell = check_s, lalu pohon matang dipanen.
    Tambahan dipasang dengan menaikkan harvest_min_per_tree HANYA pada Ctx S0 (dwell_kind = SEG_CHECK),
    jadi total waktunya sama persis (keduanya dibagi faktor kecepatan), hanya tercatat di komponen 'panen'.
    S1 (dwell_kind = SEG_CONFIRM) tidak berubah."""
    if not extra_s:
        return
    import sim.blocksim
    import sim.harvest
    base = getattr(sim.harvest.Ctx, "_orig_ctx", sim.harvest.Ctx)

    class CtxS0RipeExtra(base):
        _orig_ctx = base

        def __init__(self, block, cfg, check_s, *a, **kw):
            super().__init__(block, cfg, check_s, *a, **kw)
            if self.dwell_kind == sim.harvest.SEG_CHECK:
                self.cfg = dict(self.cfg)
                self.cfg["harvest_min_per_tree"] = self.cfg["harvest_min_per_tree"] + extra_s / 60.0

    sim.harvest.Ctx = CtxS0RipeExtra
    sim.blocksim.Ctx = CtxS0RipeExtra       # blocksim memakai nama hasil from-import


# ---------------------------------------------------------------- varian: jeda koordinasi saat saling bantu
_DELAY = {"fixed_s": 0.0, "uniform_s": None, "per_method_s": None, "seed": 0, "reg": {}, "rng": None, "log": []}


def _dkey(ctx, stops):
    return (id(ctx), np.asarray(stops, dtype=np.int64).tobytes())


def install_coord_delay(delay_min=0.0, uniform_min=None, seed=0, per_method_min=None):
    """Saling bantu dengan jeda koordinasi: setiap pindahan bantu menambah jeda D (menganggur/koordinasi) tepat sebelum
    pemanen A mulai bergerak ke pohon pertama yang diambil dari ancak B.
    - delay_min: D tetap (menit), atau
    - per_method_min={"S0": a, "S1": b}: D tetap berbeda per metode (menit), atau
    - uniform_min=(lo, hi): D ~ Uniform(lo, hi) menit, diundi per percobaan pindahan dengan rng [seed, 3030, hari, n]
      (direset di awal setiap evaluasi, jadi hasil bisa diulang dan sama di proses mana pun).
    sim.harvest._work_sharing (harvest.py:277-324) tidak punya parameter jeda, jadi fungsi itu diganti salinan dengan jeda,
    dan sim.harvest.simulate dibungkus supaya jeda ikut di setiap simulasi ulang (aturan terima pindahan, keep_path, Gantt).
    Aturan terima tetap: jam selesai pasangan harus turun > 60 s, dengan jeda sudah dihitung."""
    import sim.harvest as H
    _DELAY["fixed_s"] = float(delay_min or 0.0) * 60.0
    _DELAY["uniform_s"] = None if uniform_min is None else (float(uniform_min[0]) * 60.0, float(uniform_min[1]) * 60.0)
    _DELAY["seed"] = int(seed)
    _DELAY["per_method_s"] = None if per_method_min is None else {k: float(v) * 60.0 for k, v in per_method_min.items()}
    if getattr(H, "_coord_patched", False):
        return
    orig_sim = H.simulate

    def draw(ctx):
        if _DELAY["per_method_s"] is not None:             # D tetap per metode: S0 = Ctx SEG_CHECK, S1 = SEG_CONFIRM
            return _DELAY["per_method_s"]["S0" if ctx.dwell_kind == H.SEG_CHECK else "S1"]
        if _DELAY["uniform_s"] is None:
            return _DELAY["fixed_s"]
        lo, hi = _DELAY["uniform_s"]
        return float(_DELAY["rng"].uniform(lo, hi))

    def simulate_with_delay(ctx, stops, cps, start_cp, f, keep_path=False, keep_timeline=False):
        r = orig_sim(ctx, stops, cps, start_cp, f, keep_path=keep_path, keep_timeline=keep_timeline)
        pos = _DELAY["reg"].get(_dkey(ctx, stops))
        if not pos or len(stops) == 0:
            return r
        pos = [(p, d) for p, d in pos if d > 0]
        if not pos:
            return r
        done0 = r["done"].copy()
        starts = [float(done0[p - 1]) if p > 0 else 0.0 for p, _ in pos]   # waktu asli sebelum bergerak ke stops[p]
        shift = np.zeros(len(done0))
        for p, d in pos:
            shift[p:] += d
        tot_d = sum(d for _, d in pos)
        r["done"] = done0 + shift
        r["total"] += tot_d
        r["end_stops"] += tot_d
        if r.get("segs") is not None:
            new = []
            for (t0, t1, kind, x0, y0, x1, y1, tree) in r["segs"]:
                sh = sum(d for st, (_, d) in zip(starts, pos) if t0 >= st - 1e-9)
                new.append((t0 + sh, t1 + sh, kind, x0, y0, x1, y1, tree))
            acc = 0.0
            for st, (p, d) in zip(starts, pos):
                prev = int(stops[p - 1]) if p > 0 else -1
                xx, yy = (ctx.P[prev] if prev >= 0 else (np.nan, np.nan))
                new.append((st + acc, st + acc + d, H.SEG_IDLE, xx, yy, xx, yy, -1))
                acc += d
            new.sort(key=lambda s_: s_[0])
            r["segs"] = new
        return r

    def work_sharing_delay(ctx, stops, cps, home, fac, sims, min_gain_s=60.0, log=None):
        n = len(stops)
        _DELAY["rng"] = np.random.default_rng([_DELAY["seed"], 3030, int(ctx.block.day), n])
        pos = [list(_DELAY["reg"].get(_dkey(ctx, stops[k]), [])) for k in range(n)]
        closed = np.zeros(n, bool)
        shares = 0
        for _ in range(6 * n):
            ends = np.array([sims[k]["end_stops"] if not closed[k] else np.inf for k in range(n)])
            a = int(np.argmin(ends))
            if not np.isfinite(ends[a]):
                break
            ta = sims[a]["end_stops"]
            tot = np.array([s_["total"] for s_ in sims])
            tot[a] = -1
            b = int(np.argmax(tot))
            if tot[b] - ta <= min_gain_s or len(stops[b]) < 2:
                closed[a] = True
                continue
            D = draw(ctx)
            done_b = sims[b]["done"]
            start_b = np.concatenate([[0.0], done_b[:-1]])
            unstarted = np.nonzero(start_b >= ta + D)[0]          # A baru bisa mulai setelah jeda
            take = len(unstarted) // 2
            if take < 1:
                closed[a] = True
                continue
            cut = len(stops[b]) - take
            tail = stops[b][cut:]
            tail_cp = cps[b][cut:]
            last = ctx.P[stops[a][-1]] if len(stops[a]) else np.asarray(home[a])
            if math.dist(last, ctx.P[tail[-1]]) < math.dist(last, ctx.P[tail[0]]):
                tail, tail_cp = tail[::-1], tail_cp[::-1]
            new_a = (np.concatenate([stops[a], tail]), list(cps[a]) + list(tail_cp))
            new_b = (stops[b][:cut], cps[b][:cut])
            pos_a = pos[a] + [(len(stops[a]), D)]
            pos_b = [(p, d) for p, d in pos[b] if p < cut]
            ka, kb = _dkey(ctx, new_a[0]), _dkey(ctx, new_b[0])
            old_a, old_b = _DELAY["reg"].get(ka), _DELAY["reg"].get(kb)
            _DELAY["reg"][ka], _DELAY["reg"][kb] = pos_a, pos_b
            sa = H.simulate(ctx, new_a[0], new_a[1], home[a], fac[a])
            sb = H.simulate(ctx, new_b[0], new_b[1], home[b], fac[b])
            if max(sa["total"], sb["total"]) < max(sims[a]["total"], sims[b]["total"]) - min_gain_s:
                stops[a], cps[a] = new_a
                stops[b], cps[b] = new_b
                sims[a], sims[b] = sa, sb
                pos[a], pos[b] = pos_a, pos_b
                shares += 1
                if log is not None:
                    log.append(dict(dari=b + 1, ke=a + 1, jam=ta / 3600, jumlah_pohon=int(take), jeda_menit=D / 60))
            else:
                for k_, old in ((ka, old_a), (kb, old_b)):
                    if old is None:
                        _DELAY["reg"].pop(k_, None)
                    else:
                        _DELAY["reg"][k_] = old
                closed[a] = True
        return shares

    orig_eval = H.evaluate

    def evaluate_fresh(*a, **kw):
        _DELAY["reg"].clear()        # setiap evaluasi mulai tanpa jeda tercatat (hindari sisa dari n lain)
        return orig_eval(*a, **kw)

    H.simulate = simulate_with_delay
    H._work_sharing = work_sharing_delay
    H.evaluate = evaluate_fresh
    H._coord_patched = True
