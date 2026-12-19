"""Survei satu hari sebelum panen dengan drone S1 (baterai, sortie, ganti baterai, pengisian), dan satu lintasan
motor untuk inventaris posisi pohon (sekali).

Lintasan bolak-balik: 1 lorong = rows_per_lane baris (utama 2), drone/motor berada di tengah
lorong (±3,9 m dari tiap baris untuk 2 baris). Lorong sejajar sumbu x, putar balik di luar blok.
"""
import math

import numpy as np


# ------------------------------------------------------------------ lorong
def lanes(block, overshoot, rows_per_lane=2):
    """Daftar lorong: y lorong, x awal, x akhir (tanpa arah). 1 lorong = rows_per_lane baris."""
    ys = np.sort(block.trees.groupby("row").y.first().to_numpy())
    k_ = int(rows_per_lane)
    out = []
    for k in range(0, len(ys), k_):
        g = ys[k:k + k_]
        if len(g) == 1 and k_ > 1:              # baris tunggal terakhir: terbang di sampingnya
            y = g[0] + block.row_spacing / 2
        else:
            y = float(np.mean(g))
        out.append(y)
    xa, xb = block.x0 - overshoot, block.x1 + overshoot
    return np.array(out), xa, xb


def _lane_pts(y, xa, xb, left_to_right):
    return ((xa, y), (xb, y)) if left_to_right else ((xb, y), (xa, y))


# ------------------------------------------------------------------ S1 drone
def plan_sorties(lane_y, xa, xb, cfg_d, home, mode, lane_dir0=True):
    """Bagi lorong (sudah berurutan) menjadi sortie yang muat waktu terbang rencana.
    mode in_place: sortie berikut mulai dari titik pendaratan sebelumnya.
    mode return_home: tiap sortie berangkat dan kembali ke home.
    Mengembalikan list sortie: dict(lanes, flight_s, dist_m, path, takeoff, landing)."""
    v = cfg_d["speed_mps"]
    budget = cfg_d["battery_capacity_min"] * (1 - cfg_d["battery_reserve_frac"]) * 60.0
    turn = cfg_d["turn_s"]
    sorties = []
    k = 0
    pos = home
    n = len(lane_y)
    while k < n:
        best = None
        m = 0
        while k + m < n:
            m += 1
            path = []
            start = home if mode == "return_home" else pos
            cur = start
            dist = 0.0
            t = 0.0
            for j in range(k, k + m):
                if mode == "return_home":
                    ltr = ((j - k) % 2 == 0)
                else:
                    ltr = lane_dir0 if j % 2 == 0 else not lane_dir0
                a, b = _lane_pts(lane_y[j], xa, xb, ltr)
                d0 = math.dist(cur, a)
                if j > k:
                    t += turn
                dist += d0 + math.dist(a, b)
                path += [a, b]
                cur = b
            if mode == "return_home":
                dist += math.dist(cur, home)
                path.append(home)
            t += dist / v
            if t <= budget + 1e-9:
                best = dict(lanes=list(range(k, k + m)), flight_s=t, dist_m=dist,
                            path=[start] + path, takeoff=start,
                            landing=home if mode == "return_home" else cur)
            else:
                break
        if best is None:
            raise ValueError("Satu lorong pun tidak muat dalam satu baterai.")
        sorties.append(best)
        k = best["lanes"][-1] + 1
        pos = best["landing"]
    return sorties, budget


def schedule_drone(sorties, cfg_d):
    """Jadwal satu drone: siklus ganti baterai antar sortie, baterai bergiliran, pengisian baterai."""
    B = cfg_d["batteries_per_drone"]
    cyc = cfg_d["cycle_min"] * 60
    chg = cfg_d["charge_min"] * 60
    t = cfg_d["setup_min"] * 60
    ready = [0.0] * B
    wait_total = 0.0
    pilot_wait = 0.0
    rows = []
    prev_land = None
    for i, s in enumerate(sorties):
        b = i % B
        if i > 0:
            t += cyc
        if ready[b] > t:
            wait_total += ready[b] - t
            t = ready[b]
        # pilot menyusul titik pendaratan berikutnya selama drone terbang
        pilot_travel = 0.0
        if prev_land is not None:
            pilot_travel = math.dist(prev_land, s["landing"]) / cfg_d["pilot_motor_mps"]
        else:
            pilot_travel = math.dist(s["takeoff"], s["landing"]) / cfg_d["pilot_motor_mps"]
        pw = max(0.0, pilot_travel - s["flight_s"])
        start = t
        end = t + s["flight_s"] + pw
        pilot_wait += pw
        ready[b] = end + chg
        rows.append(dict(sortie=i + 1, baterai=b + 1, mulai_s=start, selesai_s=end,
                         terbang_s=s["flight_s"], jarak_m=s["dist_m"], lorong=len(s["lanes"]),
                         pilot_geser_s=pilot_travel))
        t = end
        prev_land = s["landing"]
    return dict(makespan_s=t, charge_wait_s=wait_total, pilot_wait_s=pilot_wait, rows=rows)


def s1_survey(block, cfg, n_units=None):
    d = cfg["s1_drone"]
    lane_y, xa, xb = lanes(block, d["lane_overshoot_m"], d.get("rows_per_lane", 2))
    mode = d["battery_swap_mode"]
    if n_units is None and d.get("fixed_units"):
        n_units = int(d["fixed_units"])
    home = (xa, 0.5 * (block.y0 + block.y1))

    def run(n):
        parts = np.array_split(np.arange(len(lane_y)), n)
        drones = []
        for j, idx in enumerate(parts):
            ly = lane_y[idx]
            h = home if mode == "return_home" else (xa, ly[0])
            srt, budget = plan_sorties(ly, xa, xb, d, h, mode, lane_dir0=True)
            sch = schedule_drone(srt, d)
            drones.append(dict(sorties=srt, sched=sch, budget=budget, home=h))
        mk = max(x["sched"]["makespan_s"] for x in drones)
        return mk, drones

    if n_units is None:
        n_units = None
        for n in range(1, d["max_units"] + 1):
            mk, drones = run(n)
            if mk <= d["survey_hours_limit"] * 3600:
                n_units = n
                break
        if n_units is None:
            n_units = d["max_units"]
            mk, drones = run(n_units)
    else:
        mk, drones = run(n_units)
    mk1, _ = run(1)
    all_s = [s for x in drones for s in x["sorties"]]
    budget = drones[0]["budget"]
    flight = np.array([s["flight_s"] for s in all_s])
    return dict(
        n_units=n_units, n_lanes=len(lane_y), lane_len_m=xb - xa,
        lanes_per_sortie=int(max(len(s["lanes"]) for s in all_s)),
        n_sorties=len(all_s), dist_m=float(sum(s["dist_m"] for s in all_s)),
        flight_h=float(flight.sum() / 3600), makespan_h=mk / 3600,
        makespan_h_avail=mk / 3600 / d["availability"],
        makespan_1unit_h=mk1 / 3600,
        max_sortie_min=float(flight.max() / 60), budget_min=budget / 60,
        batt_util_plan=float(flight.mean() / budget),
        batt_util_capacity=float(flight.mean() / (d["battery_capacity_min"] * 60)),
        charge_wait_min=sum(x["sched"]["charge_wait_s"] for x in drones) / 60,
        pilot_wait_min=sum(x["sched"]["pilot_wait_s"] for x in drones) / 60,
        max_pilot_shift_min=max(r["pilot_geser_s"] for x in drones for r in x["sched"]["rows"]) / 60,
        within_limit=bool(mk <= d["survey_hours_limit"] * 3600),
        drones=drones, mode=mode)


# ------------------------------------------------------------------ inventaris posisi pohon (satu kali)
def inventory_pass(block, cfg):
    """Satu lintasan motor ber-RTK melewati semua lorong blok, untuk inventaris posisi pohon (dilakukan sekali).
    Hanya waktu dan jaraknya yang dipakai, untuk menghitung upah operator inventaris."""
    m = cfg["inventaris"]
    lane_y, xa, xb = lanes(block, cfg["s1_drone"]["lane_overshoot_m"])
    path, dist = [], 0.0
    cur = None
    for j, y in enumerate(lane_y):
        a, b = _lane_pts(y, xa, xb, j % 2 == 0)
        if cur is not None:
            dist += math.dist(cur, a)
        dist += math.dist(a, b)
        path += [a, b]
        cur = b
    t = m["setup_min"] * 60 + dist / m["speed_mps"] + max(0, len(lane_y) - 1) * m["turn_s"]
    return dict(n_lanes=len(lane_y), dist_m=dist, time_h=t / 3600, path=path)


def processing_estimate(dist_m, cfg):
    """Estimasi pengolahan citra semalam di Google Colab Pro."""
    p = cfg["processing"]
    frames = dist_m / p["frame_spacing_m"]
    gb = frames * p["frame_mb"] / 1024
    upload_h = frames * p["frame_mb"] * 8 / p["upload_mbps"] / 3600
    infer_h = frames / p["infer_fps"] / 3600
    total = upload_h + infer_h
    return dict(frames=int(frames), data_gb=gb, upload_h=upload_h, infer_h=infer_h,
                total_h=total, ok=total <= p["overnight_limit_h"])
