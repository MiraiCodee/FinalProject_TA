"""Model biaya S0 dan S1: biaya operasional bulanan, modal awal, kurva kumulatif, waktu balik modal.

Input `d` = dict array per hari (10 blok):
  N0, ph0, ride0, harv0      : S0 (pemanen minimum, jam-orang, km motor pemanen, tandan dipanen)
  N1, ph1, ride1, harv1, fn1 : S1
  s1_units, s1_sorties       : survei drone
  inv_h                      : jam 1 lintasan motor inventaris posisi pohon per blok
Lensa A = upah menurut jumlah orang per hari (N x upah harian).
Lensa B = upah sebanding jam-orang (jam-orang / jam kerja x upah harian).
Upah harian = upah bulanan / hari kerja per bulan (hk_per_month).
Hari tanpa survei (fraksi f): S1 memakai prosedur S0.
  flexible   : hari itu memakai tenaga S0 (tambahan tenaga harian), hari lain tenaga S1.
  fixed_heads: jumlah pemanen tetap setara kebutuhan S0 -> upah pemanen = S0.
Drone S1 (DJI Lito 1, tanpa RTK, diterbangkan pilot):
  modal awal = drone aktif + drone cadangan (cadangan dibeli sekali di awal, tanpa pilot).
  Penggantian baterai (battery_replace_per_year kali per tahun, utama 1 = tiap 12 bulan): baterai tidak dibeli
  terpisah; untuk setiap drone aktif dihitung pembelian 1 drone baru (membawa baterai baru) dan drone lama menjadi
  cadangan. Pembelian terjadi di akhir bulan m dan masuk biaya mulai bulan m + 1, sehingga pembelian tepat di akhir
  horizon (bulan 12 untuk horizon 12 bulan, bulan 60 untuk horizon 60 bulan) tidak dihitung pada horizon itu.
  Pembelian ulang karena umur drone (life_drone_months) dimatikan agar tidak dihitung ganda.
  Model siklus (battery_life_cycles) hanya pembanding: bulan saat baterai mencapai umur siklusnya dilaporkan.
"""
import math

import numpy as np

SCEN = ["S0", "S1"]
NAMES = {"S0": "S0 manual", "S1": "S1 drone + TSP"}

# label pos biaya (dipakai juga di laporan; tanpa singkatan)
LBL_WAGE = "upah pemanen"
LBL_FUEL = "bensin motor pemanen"
LBL_LOSS = "nilai tandan terlewat yang hilang"
LBL_PILOT = "upah pilot"
LBL_BATT = "pembelian drone pengganti (membawa baterai baru)"
LBL_MAINT = "perawatan alat"
LBL_COLAB = "Google Colab Pro"
LBL_CERT = "sertifikasi pilot"
LBL_INV = "inventaris posisi pohon (modul RTK + 1 lintasan)"
LBL_PHONE = "ponsel navigasi pemanen"
LBL_SPARE = "drone cadangan"


def drone_label(cfg):
    return f"drone aktif (termasuk {cfg['s1_drone']['batteries_per_drone']} baterai per unit)"


def replacement_months(cfg, months_long):
    """Bulan pembelian drone pengganti: 12/k, 2*12/k, ... dan lebih kecil dari horizon (k = battery_replace_per_year)."""
    e = cfg["economics"]
    k_year = float(e.get("battery_replace_per_year", 0) or 0)
    if k_year <= 0:
        return []
    step = 12.0 / k_year
    out, k = [], 1
    while round(k * step) < int(months_long):
        out.append(int(round(k * step)))
        k += 1
    return out


def battery_month(cfg, n_drone):
    """Rata-rata biaya pembelian drone pengganti per bulan (untuk baris biaya per bulan)."""
    e = cfg["economics"]
    return float(e.get("battery_replace_per_year", 0) or 0) * n_drone * e["drone_unit_price"] / 12.0


def battery_events(cfg, n_drone, months_long):
    """Biaya pembelian drone pengganti per bulan (indeks 0..months_long) dan daftar bulannya."""
    ev = np.zeros(int(months_long) + 1)
    months = replacement_months(cfg, months_long) if n_drone else []
    for m in months:
        ev[m] += n_drone * cfg["economics"]["drone_unit_price"]
    return ev, months


def battery_cycle_check(cfg, n_drone, sorties_mean, f):
    """Model siklus (pembanding): siklus per baterai per bulan dan bulan saat baterai mencapai battery_life_cycles.
    Sortie dibagi rata ke semua baterai drone aktif."""
    e = cfg["economics"]
    D = e["cycles_per_month"] * cfg["blocks"]["days_per_cycle"]
    n_batt = n_drone * cfg["s1_drone"]["batteries_per_drone"]
    per_batt = D * (1 - f) * sorties_mean / n_batt if n_batt else 0.0
    life = e["battery_life_cycles"]
    month = life / per_batt if per_batt > 0 else math.inf
    k_year = float(e.get("battery_replace_per_year", 0) or 0)
    interval = 12.0 / k_year if k_year > 0 else math.inf
    return dict(siklus_per_baterai_per_bulan=per_batt, umur_siklus=life, bulan_mencapai_umur=month,
                interval_ganti_bulan=interval, peringatan=bool(month < interval))


def costs(cfg, d, lens=None, weather=None):
    e = cfg["economics"]
    lens = lens or e["main_lens"]
    weather = weather or e["main_weather_case"]
    D = e["cycles_per_month"] * cfg["blocks"]["days_per_cycle"]   # hari-blok per bulan
    f = e["no_survey_day_frac"]
    wh = cfg["harvest"]["work_hours"]
    hk = e["hk_per_month"]
    day_h = e["harvester_wage_month"] / hk
    day_p = e["pilot_wage_month"] / hk
    day_o = e["operator_wage_month"] / hk                        # operator motor inventaris
    bunch_rp = e["tbs_price_per_kg"] * e["bunch_kg"]
    fuel_rp_km = e["fuel_price_per_l"] / e["harvester_motor_km_per_l"]

    def lab(N, ph):
        return np.asarray(N) * day_h if lens == "A" else np.asarray(ph) / wh * day_h

    L0 = lab(d["N0"], d["ph0"]).mean()
    L1s = lab(d["N1"], d["ph1"]).mean()
    L1 = (1 - f) * L1s + f * L0 if weather == "flexible" else L0
    F0 = np.mean(d["ride0"]) * fuel_rp_km
    F1 = ((1 - f) * np.mean(d["ride1"]) + f * np.mean(d["ride0"])) * fuel_rp_km
    FN = np.mean(d["fn1"]) * bunch_rp * e["fn_loss_frac"] * (1 - f)
    # pemanen manual juga bisa melewatkan tandan (utama 0 = melihat semua)
    FN0 = np.mean(d["harv0"]) * e.get("manual_miss_frac", 0.0) * bunch_rp * e["fn_loss_frac"]
    FN += f * FN0

    n1 = int(np.max(d["s1_units"]))                                    # drone aktif
    spare = int(cfg["s1_drone"].get("spare_units", 0) or 0)            # drone cadangan (tanpa pilot)
    pilots = math.ceil(n1 * D / hk - 1e-9)
    inv_days = float(np.sum(d["inv_h"])) / wh                            # 1 lintasan seluruh kebun
    rtk_inv = e["rtk_inventory_module"] + inv_days * day_o
    phones = e["nav_phone_per_harvester"] * int(np.max(d["N1"]))
    maint = e["maintenance_frac_year"] / 12
    dl = drone_label(cfg)

    out = {}
    out["S0"] = dict(
        capex={},
        opex={LBL_WAGE: D * L0, LBL_FUEL: D * F0, LBL_LOSS: D * FN0})
    cap1 = {dl: n1 * e["drone_unit_price"], LBL_SPARE: spare * e["drone_unit_price"],
            LBL_CERT: pilots * e["pilot_cert_per_person"],
            LBL_INV: rtk_inv, LBL_PHONE: phones}
    out["S1"] = dict(
        capex=cap1,
        opex={LBL_WAGE: D * L1, LBL_FUEL: D * F1, LBL_LOSS: D * FN,
              LBL_PILOT: D * n1 * day_p,
              LBL_BATT: battery_month(cfg, n1),
              LBL_MAINT: (n1 + spare) * e["drone_unit_price"] * maint,
              LBL_COLAB: e["colab_month"]})
    months = e["months"]
    MM = e.get("months_mid", 36)
    ML = e.get("months_long", 60)
    life = {dl: e.get("life_drone_months", 0), LBL_SPARE: e.get("life_drone_months", 0),
            LBL_PHONE: e.get("life_phone_months", 24)}
    batt_ev, batt_m = battery_events(cfg, n1, ML)
    cyc = battery_cycle_check(cfg, n1, float(np.mean(d["s1_sorties"])), f)
    wm = int(e.get("battery_warranty_months", 0))
    cover = float(e.get("battery_warranty_cover_frac", 0.0))
    for s in SCEN:
        o = out[s]
        o["capex_total"] = float(sum(o["capex"].values()))
        o["opex_month"] = float(sum(o["opex"].values()))          # rata-rata (baterai dirata-ratakan)
        ev = batt_ev if LBL_BATT in o["opex"] else np.zeros(ML + 1)
        credit = ev * cover * (np.arange(ML + 1) <= wm)            # garansi (hasil utama: tanggungan 0)
        base = o["opex_month"] - o["opex"].get(LBL_BATT, 0.0)
        # beli ulang alat saat umur pakainya habis
        rebuy = np.zeros(ML + 1)
        for k, v in o["capex"].items():
            L = life.get(k)
            if L and v:
                for mm in range(L, ML, L):
                    rebuy[mm] += v
        o["battery_events"] = ev
        # pembelian di akhir bulan m masuk biaya mulai bulan m + 1
        paid = np.concatenate([[0.0], np.cumsum(ev - credit)[:-1]])
        o["cum_long"] = (o["capex_total"] + np.arange(ML + 1) * base + paid + np.cumsum(rebuy))
        o["cum"] = o["cum_long"][:months + 1].copy()
        o["total_12"] = float(o["cum"][-1])
        o["total_36"] = float(o["cum_long"][MM])
        o["total_long"] = float(o["cum_long"][-1])
        # biaya per tahun (tahun 1 termasuk modal awal)
        pts = o["cum_long"][12::12]
        o["per_year"] = np.diff(np.concatenate([[0.0], pts]))
    for s in ("S1",):
        sav = out["S0"]["opex_month"] - out[s]["opex_month"]
        out[s]["saving_month"] = sav
        diff = out["S0"]["cum_long"] - out[s]["cum_long"]          # hemat kumulatif dibanding S0
        pbm = math.inf
        hit = np.flatnonzero(diff >= 0)
        hit = hit[hit > 0] if len(hit) and diff[0] < 0 else hit
        if len(hit):
            m = int(hit[0])
            if m == 0:
                pbm = 0.0
            else:
                a, b = diff[m - 1], diff[m]
                pbm = (m - 1) + (0 - a) / (b - a) if b != a else float(m)
        elif sav > 0:
            pbm = out[s]["capex_total"] / sav                      # perkiraan di luar horizon
        out[s]["payback_month"] = pbm
        out[s]["net_12"] = out["S0"]["total_12"] - out[s]["total_12"]
        out[s]["net_36"] = out["S0"]["total_36"] - out[s]["total_36"]
        out[s]["net_long"] = out["S0"]["total_long"] - out[s]["total_long"]
    out["meta"] = dict(lens=lens, weather=weather, block_days_month=D, pilots=pilots,
                       n_drone=n1, n_spare=spare, inventaris_hari=inv_days, battery_months=batt_m,
                       battery_total_long=float(batt_ev.sum()), siklus=cyc)
    return out


def breakeven(xs, ys):
    """Titik x tempat y (penghematan bersih) memotong nol, interpolasi linear."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for i in range(len(xs) - 1):
        if ys[i] == 0:
            return float(xs[i])
        if ys[i] * ys[i + 1] < 0:
            return float(xs[i] + (xs[i + 1] - xs[i]) * (0 - ys[i]) / (ys[i + 1] - ys[i]))
    if len(ys) and ys[-1] == 0:
        return float(xs[-1])
    return None


def breakeven_text(xs, ys):
    """(nilai impas atau None, keterangan)."""
    be = breakeven(xs, ys)
    if be is not None:
        return be, "impas"
    ys = np.asarray(ys, float)
    if len(ys) and np.allclose(ys, ys[0], rtol=1e-9, atol=1.0):
        return None, ("selalu lebih murah dari S0 (parameter tidak berpengaruh)" if ys[0] > 0
                      else "selalu lebih mahal dari S0 (parameter tidak berpengaruh)")
    if np.all(ys > 0):
        return None, "selalu lebih murah dari S0 pada rentang uji"
    return None, "selalu lebih mahal dari S0 pada rentang uji"
