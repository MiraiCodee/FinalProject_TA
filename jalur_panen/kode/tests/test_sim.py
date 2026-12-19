"""Unit test. Jalankan:  python tests/test_sim.py   (atau: python -m pytest -q tests)"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim import economics as eco  # noqa: E402
from sim import tsp  # noqa: E402
from sim.config import load_config, with_override  # noqa: E402
from sim.field import detection, load_trees, make_blocks, serpentine_order  # noqa: E402
from sim.harvest import COMP, Ctx, evaluate, simulate  # noqa: E402
from sim.survey import lanes, s1_survey  # noqa: E402

CFG = load_config()
DF = load_trees(CFG)
BLOCKS = make_blocks(DF, CFG)
B = BLOCKS[0]


def test_trees_per_ha():
    tpha = len(B.trees) / B.area_ha
    assert abs(tpha - 142.6) < 3, tpha            # segitiga 9 m -> 10000 / (9 * 7.794) = 142.6


def test_blocks_area_and_count():
    assert len(BLOCKS) == 10
    for b in BLOCKS:
        assert abs(b.area_ha - 100) <= 0.5
    assert sum(len(b.trees) for b in BLOCKS) == len(DF)
    assert ((B.trees.sector_x == 0) & (B.trees.sector_y == 0)).any()   # S_000_000 di hari 1


def test_lanes():
    ly, xa, xb = lanes(B, CFG["s1_drone"]["lane_overshoot_m"])
    nrows = B.trees.row.nunique()
    assert len(ly) == math.ceil(nrows / 2)
    assert np.allclose(np.diff(ly)[:-1], 2 * B.row_spacing, atol=0.01)


def test_sorties_within_battery():
    for cap in (30, 40, 50):
        c = with_override(CFG, **{"s1_drone.battery_capacity_min": cap})
        r = s1_survey(B, c)
        budget = cap * (1 - c["s1_drone"]["battery_reserve_frac"]) * 60
        for d in r["drones"]:
            for s in d["sorties"]:
                assert s["flight_s"] <= budget + 1e-6
        covered = sorted(j for d in r["drones"] for s in d["sorties"] for j in s["lanes"])
        assert len(covered) == sum(len(np.array_split(np.arange(r["n_lanes"]), r["n_units"])[k])
                                   for k in range(r["n_units"]))


def test_main_survey_expectations():
    r = s1_survey(B, CFG)
    # Lito 1: 25 menit efektif per baterai, 3 baterai per drone, 2 drone aktif
    assert r["lanes_per_sortie"] == 4 and r["n_units"] == 2 and r["makespan_h"] <= 7 and r["n_lanes"] == 102
    assert r["within_limit"]


def _routes(method, n, check):
    d = CFG["detection"]
    tgt, tp, fn, fp = detection(B.trees, d["recall"], d["precision"], CFG["seed"], 1)
    ctx = Ctx(B, CFG, check, target_mask=tgt)
    return ctx, evaluate(ctx, method, n, serpentine_order(B.trees), CFG), tgt


def test_targets_visited_once_and_capacity():
    ctx, r, tgt = _routes("S1", 62, CFG["harvest"]["confirm_s"])
    allst = np.concatenate(r["stops"])
    assert len(allst) == len(set(allst.tolist())) == int(tgt.sum())
    assert set(allst.tolist()) == set(np.nonzero(tgt)[0].tolist())
    assert max(s["max_load"] for s in r["sims"]) <= CFG["harvest"]["motor_capacity"]
    ctx0, r0, _ = _routes("S0", 69, CFG["harvest"]["check_s"])
    all0 = np.concatenate(r0["stops"])
    assert len(all0) == len(set(all0.tolist())) == len(B.trees)
    assert r0["harvested"] == int(B.trees.ripe.sum())


def test_total_time_equals_components():
    ctx, r, _ = _routes("S1", 62, CFG["harvest"]["confirm_s"])
    for s in r["sims"]:
        assert abs(sum(s["comp"][k] for k in COMP) - s["total"]) < 1e-6
    assert abs(sum(r["comp"].values()) - r["person_s"]) < 1e-3


def test_tsp_valid():
    rng = np.random.default_rng(1)
    P = rng.random((80, 2)) * 500
    t, L, _ = tsp.solve(P)
    assert tsp.is_valid_tour(t, 80)
    D = tsp.dist_matrix(P)
    assert L <= tsp.tour_length(tsp.nearest_neighbor(D, 0), D) + 1e-9
    assert L >= tsp.mst_lower_bound(P) - 1e-9


def test_economics_consistency():
    d = dict(_econ_d(), N1=np.array([59.0]), ph1=np.array([400.0]), harv1=np.array([4000]))
    ec = eco.costs(CFG, d)
    assert eco.SCEN == ["S0", "S1"]
    for s in eco.SCEN:
        assert abs(ec[s]["cum"][0] - ec[s]["capex_total"]) < 1e-6
    for s in ("S1",):
        m = ec[s]["payback_month"]
        if math.isfinite(m) and m <= 60:                      # balik modal = titik potong kurva kumulatif
            diff = ec["S0"]["cum_long"] - ec[s]["cum_long"]
            lo, hi = int(math.floor(m)), int(math.ceil(m))
            assert diff[hi] >= -1 and (lo == hi or diff[lo] <= 1)


def _econ_d():
    return dict(N0=np.array([70.0]), ph0=np.array([470.0]), ride0=np.array([300.0]), harv0=np.array([4200]),
                N1=np.array([62.0]), ph1=np.array([420.0]), ride1=np.array([230.0]), harv1=np.array([4200]),
                fn1=np.array([0]), s1_units=np.array([2]), s1_sorties=np.array([26]), inv_h=np.array([7.0]))


def test_rows_per_lane():
    nrows = B.trees.row.nunique()
    ly3, _, _ = lanes(B, 5, 3)
    assert len(ly3) == math.ceil(nrows / 3)
    assert np.allclose(np.diff(ly3)[:-1], 3 * B.row_spacing, atol=0.01)
    c = with_override(CFG, **{"s1_drone.rows_per_lane": 3, "s1_drone.fixed_units": 1})
    assert s1_survey(B, c)["n_lanes"] == len(ly3)


def test_fixed_units():
    assert CFG["s1_drone"]["fixed_units"] == 2
    assert s1_survey(B, CFG)["n_units"] == 2
    r1 = s1_survey(B, with_override(CFG, **{"s1_drone.fixed_units": 1}))
    assert r1["n_units"] == 1 and not r1["within_limit"]          # 1 drone > 7 jam pada parameter utama


def test_main_parameters():
    e, dt = CFG["economics"], CFG["detection"]
    assert dt["recall"] == 1.0 and dt["precision"] == 1.0
    assert e["manual_miss_frac"] == 0 and e["nav_phone_per_harvester"] == 0
    assert e["hk_per_month"] == 30 and e["cycles_per_month"] == 3
    assert e["harvester_wage_month"] == 8_000_000 and e["pilot_wage_month"] == 10_000_000
    assert e["operator_wage_month"] == 5_000_000 and e["bunch_kg"] <= 20
    d1 = CFG["s1_drone"]
    assert d1["batteries_per_drone"] == 3 and e["battery_model"] == "yearly"
    assert d1["fixed_units"] == 2 and d1["spare_units"] == 1 and e["drone_unit_price"] == 6_800_000
    assert d1["battery_capacity_min"] == 25 and d1["battery_reserve_frac"] == 0
    assert e["battery_replace_per_year"] == 1 and e["life_drone_months"] == 0


def test_drone_fleet_and_staff():
    """2 drone aktif (2 pilot) + 1 cadangan tanpa pilot; tidak ada biaya RTK drone; perawatan atas semua unit."""
    d = _econ_d()
    e = CFG["economics"]
    ec = eco.costs(CFG, d)
    price = e["drone_unit_price"]
    assert ec["meta"]["pilots"] == 2 and ec["meta"]["n_drone"] == 2 and ec["meta"]["n_spare"] == 1
    assert ec["S1"]["capex"][eco.drone_label(CFG)] == 2 * price
    assert ec["S1"]["capex"][eco.LBL_SPARE] == price
    assert ec["S1"]["capex"][eco.LBL_PHONE] == 0
    assert not any("RTK" in k for k in ec["S1"]["opex"])
    assert abs(ec["S1"]["opex"][eco.LBL_BATT] - 2 * price / 12) < 1e-6
    assert abs(ec["S1"]["opex"][eco.LBL_MAINT] - 3 * price * e["maintenance_frac_year"] / 12) < 1e-6


def test_drone_replacement_schedule():
    """Tiap 12 bulan dihitung 1 drone baru per drone aktif; pembelian di akhir horizon 60 bulan tidak dihitung."""
    ec = eco.costs(CFG, _econ_d())
    price = CFG["economics"]["drone_unit_price"]
    ev = ec["S1"]["battery_events"]
    assert [int(m) for m in np.flatnonzero(ev)] == [12, 24, 36, 48]
    assert abs(ev.sum() - 4 * 2 * price) < 1 and abs(ev.sum() - 54_400_000) < 1
    assert ec["meta"]["battery_months"] == [12, 24, 36, 48]
    # pembelian bulan 12 masuk biaya bulan 13, sehingga total 12 bulan tidak memuatnya
    c = ec["S1"]["cum_long"]
    step = c[1] - c[0]
    assert abs((c[13] - c[12]) - step - 2 * price) < 1 and abs((c[12] - c[11]) - step) < 1


def test_battery_cycle_warning():
    """Model siklus hanya pembanding: 26 sortie per blok habis 300 siklus sebelum 12 bulan -> peringatan."""
    e = CFG["economics"]
    c = eco.battery_cycle_check(CFG, 2, 26.0, e["no_survey_day_frac"])
    D = e["cycles_per_month"] * CFG["blocks"]["days_per_cycle"]
    per = D * (1 - e["no_survey_day_frac"]) * 26 / (2 * CFG["s1_drone"]["batteries_per_drone"])
    assert abs(c["siklus_per_baterai_per_bulan"] - per) < 1e-9
    assert c["peringatan"] and c["bulan_mencapai_umur"] < c["interval_ganti_bulan"] == 12


def test_per_year_and_horizons():
    ec = eco.costs(CFG, _econ_d())
    for s in eco.SCEN:
        assert len(ec[s]["per_year"]) == 5
        assert abs(ec[s]["per_year"].sum() - ec[s]["total_long"]) < 1
        assert abs(ec[s]["cum_long"][12] - ec[s]["total_12"]) < 1
        assert abs(ec[s]["cum_long"][36] - ec[s]["total_36"]) < 1
    assert abs(ec["S1"]["net_36"] - (ec["S0"]["total_36"] - ec["S1"]["total_36"])) < 1


def test_perfect_detection():
    tgt, tp, fn, fp = detection(B.trees, 1.0, 1.0, CFG["seed"], 1)
    assert fn.sum() == 0 and fp.sum() == 0 and tp.sum() == B.trees.ripe.sum()
    tgt, tp, fn, fp = detection(B.trees, 1.0, 0.9, CFG["seed"], 1)
    assert fp.sum() == round(tp.sum() * 0.1 / 0.9)


def test_ripe_target_frac():
    d2 = load_trees(with_override(CFG, **{"data.ripe_target_frac": 0.10}))
    assert abs(d2.ripe.mean() - 0.10) < 0.001
    assert not (d2.ripe & ~DF.ripe).any()                         # hanya menurunkan


def test_breakeven_text():
    assert abs(eco.breakeven([0, 1], [-1, 1]) - 0.5) < 1e-9
    assert eco.breakeven_text([0, 1], [5, 5])[1].startswith("selalu lebih murah")
    assert eco.breakeven_text([0, 1], [-5, -1])[1].startswith("selalu lebih mahal")


def test_parse_sets():
    import run_all
    s = run_all.parse_sets(["data.ripe_target_frac=0.10", "s1_drone.fixed_units=1", "harvest.s0_walk_mode=zigzag"])
    assert s == {"data.ripe_target_frac": 0.10, "s1_drone.fixed_units": 1, "harvest.s0_walk_mode": "zigzag"}


def test_find_abbreviations():
    from sim.report import find_abbreviations
    assert find_abbreviations("harga TBS Rp 3.000, upah 5 jt per HK, survei H-1, bensin BBM, dll") == \
        sorted(["TBS", "jt", "HK", "H-1", "BBM", "dll"])
    ok = ("hasil_harian.csv luas_ha `luas_ha` (grafik/sensitivitas.png) https://doi.org/10.1051/ocl/2024014 "
          "tandan buah segar, hari kerja, ponsel, sinyal, harapan, mantap")
    assert find_abbreviations(ok) == []


def _timeline(method, n):
    from sim.harvest import SEG_CHECK, SEG_CONFIRM
    d = CFG["detection"]
    tgt, tp, fn, fp = detection(B.trees, d["recall"], d["precision"], CFG["seed"], 1)
    check = CFG["harvest"]["check_s"] if method == "S0" else CFG["harvest"]["confirm_s"]
    ctx = Ctx(B, CFG, check, target_mask=tgt, walk_mode="straight" if method == "S0" else "direct",
              dwell_kind=SEG_CHECK if method == "S0" else SEG_CONFIRM)
    return evaluate(ctx, method, n, serpentine_order(B.trees), CFG, tsp_cache={}, keep_path=True,
                    keep_timeline=True), tgt


def test_timeline_segments_sum():
    """Jumlah durasi segmen (tanpa menganggur) = total waktu pemanen; dengan menganggur = jam selesai blok."""
    from sim.harvest import SEG_IDLE, SEG_KINDS
    for meth, n in (("S0", 69), ("S1", 62)):
        r, _ = _timeline(meth, n)
        mk = r["makespan_s"]
        for s in r["sims"]:
            segs = s["segs"]
            work = sum(b - a for a, b, k, *_ in segs if k != SEG_IDLE)
            assert abs(work - s["total"]) < 1e-6
            assert abs(sum(b - a for a, b, *_ in segs) - mk) < 1e-6
            assert all(abs(x[1] - y[0]) < 1e-6 for x, y in zip(segs[:-1], segs[1:]))
            assert all(k in SEG_KINDS for _, _, k, *_ in segs)
        assert len(r["transfers"]) == r["n_share"]
        for t in r["transfers"]:
            assert 1 <= t["dari"] <= n and 1 <= t["ke"] <= n and t["jumlah_pohon"] >= 1


def test_traces_roundtrip_and_figures(tmp_path=None):
    import tempfile
    from sim import routemaps as rm
    r0, tgt = _timeline("S0", 69)
    r1, _ = _timeline("S1", 62)
    seg, people, shares = rm.traces_from_results(r0, r1, B)
    own0, own1 = rm._owner(seg, "S0"), rm._owner(seg, "S1")
    assert len(own0) == len(B.trees)                                # S0 memeriksa semua pohon
    assert set(own1.index) == set(np.flatnonzero(tgt))              # S1 mengunjungi semua target
    with tempfile.TemporaryDirectory() as td:
        rm.save_traces(seg, people, shares, 1, Path(td) / "tabel" / "rute")
        seg2, people2, shares2 = rm.load_traces(1, Path(td) / "tabel" / "rute")
        assert len(seg2) == len(seg) and len(people2) == len(people) and len(shares2) == len(shares)
        d = CFG["detection"]
        det = detection(B.trees, d["recall"], d["precision"], CFG["seed"], 1)
        info = rm.draw_day(CFG, B, det, seg2, people2, td)
        for name in ("rute", "ancak", "pembagian_ancak", "gantt"):
            assert (Path(td) / "grafik" / "rute" / f"{name}_hari_01.png").exists(), name
        a = info["ancak"]
        assert a["pemanen_S0"] >= 1 and a["pemanen_S1"] >= 1
        sh = info["porsi_waktu"]["S0"]
        assert abs(sum(sh.values()) - 100) < 1e-6


def test_final_report_numbering_and_language():
    """Laporan akhir: gambar dan tabel bernomor, semua rujukan terselesaikan, tanpa singkatan (md dan docx)."""
    import re as _re
    from sim.final_report import docx_text
    from sim.report import find_abbreviations
    for out in (ROOT / "outputs",):
        md = out / "LAPORAN_AKHIR.md"
        dx = out / "LAPORAN_AKHIR.docx"
        if not md.exists():
            continue
        text = md.read_text(encoding="utf-8")
        assert "[[" not in text and "(tidak tersedia)" not in text
        figs = _re.findall(r"\*Gambar 4\.(\d+)\.", text)
        tabs = _re.findall(r"\*\*Tabel 4\.(\d+)\.", text)
        assert figs == [str(i) for i in range(1, len(figs) + 1)] and len(figs) >= 3
        assert tabs == [str(i) for i in range(1, len(tabs) + 1)] and len(tabs) >= 5
        for im in _re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
            assert (out / im).exists(), im
        assert not find_abbreviations(text)
        assert dx.exists() and not find_abbreviations(docx_text(dx))


def test_final_report_kepadatan():
    """Bagian 4.9 memakai kepadatan_gabungan.csv bila diberikan; daftar bernomor docx mulai dari 1 lagi."""
    import json as _json
    import shutil
    import tempfile
    import pandas as pd
    import yaml as _yaml
    from sim.final_report import docx_text, write_final_report
    from sim.report import find_abbreviations
    src = ROOT / "outputs"
    if not (src / "ringkasan.json").exists():
        return
    S = _json.loads((src / "ringkasan.json").read_text(encoding="utf-8"))
    cfg = _yaml.safe_load((src / "config_dipakai.yaml").read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp())
    try:
        for sub in ("grafik", "tabel"):
            shutil.copytree(src / sub, tmp / sub)
        row = dict(folder="a", pohon_matang_persen=30.0, pemanen_S0=68.8, pemanen_S1=61.8, pengurangan_persen=10.2,
                   **{f"hemat_S1_{m}_bulan": 1e8 * m / 12 for m in (12, 36, 60)}, balik_modal_S1_bulan=7.1)
        row2 = dict(row, folder="b", pohon_matang_persen=10.0, pemanen_S0=27.3, pemanen_S1=20.3,
                    pengurangan_persen=25.6, hemat_S1_60_bulan=3e8)
        kp = tmp / "kepadatan_gabungan.csv"
        pd.DataFrame([row, row2]).to_csv(kp, index=False)
        write_final_report(cfg, S, tmp, kepadatan=kp)
        text = (tmp / "LAPORAN_AKHIR.md").read_text(encoding="utf-8")
        sec = text.split("4.9 Pengaruh Kepadatan")[1].split("## 4.10")[0]
        assert "Pengaruh kepadatan pohon matang" in sec and "30,0%" in sec and "10,0%" in sec
        assert "belum diberikan" not in sec and not find_abbreviations(text)
        assert "Selisih terbesar antar-kepadatan" in sec and "hanya " not in sec.split("Selisih terbesar")[1][:30]
        lines = docx_text(tmp / "LAPORAN_AKHIR.docx").splitlines()
        firsts = [ln for ln in lines if ln.startswith("1.\t")]
        assert len(firsts) >= 2, "setiap daftar bernomor harus mulai dari 1"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reports_have_no_abbreviations():
    from sim.report import find_abbreviations
    for name in ("LAPORAN_SIMULASI.md", "RINGKASAN_HASIL.md", "LAPORAN_AKHIR.md"):
        for f in (ROOT / "outputs" / name, ROOT / name):
            if f.exists():
                bad = find_abbreviations(f.read_text(encoding="utf-8"))
                assert not bad, (f, bad)
    for f in (ROOT / "README.md", ROOT / "CHANGELOG.md"):
        if f.exists():
            bad = find_abbreviations(f.read_text(encoding="utf-8"))
            assert not bad, (f, bad)
