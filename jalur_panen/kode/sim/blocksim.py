"""Evaluasi satu hari (satu blok): survei S1 + panen S0 dan S1 + varian sensitivitas + uji 1 drone."""
import time

import numpy as np

from .config import with_override
from .field import detection, serpentine_order
from .harvest import COMP, SEG_CHECK, SEG_CONFIRM, Ctx, min_harvesters
from .survey import inventory_pass, processing_estimate, s1_survey



def _vals(key, lst, base):
    return [(key, v) for v in lst if v != base]


def harvest_variants(cfg):
    """Varian panen untuk sensitivitas (dijalankan per blok), dibaca dari config.
    Nilai yang sama dengan nilai utama dilewati (memakai hasil utama)."""
    sv, h, dt = cfg["sensitivity"], cfg["harvest"], cfg["detection"]
    common = (_vals("harvest.walk_mps", sv["walk_mps"], h["walk_mps"])
              + _vals("harvest.harvest_min_per_tree", sv["harvest_min_per_tree"], h["harvest_min_per_tree"])
              + [("harvest.work_sharing", not h["work_sharing"]),
                 ("harvest.collection_point", "center" if h["collection_point"] == "edge" else "edge")])
    s0 = (_vals("harvest.check_s", sv["check_s"], h["check_s"]) + common
          + [("harvest.s0_walk_mode", "zigzag" if h["s0_walk_mode"] == "straight" else "straight")])
    s1 = (_vals("detection.recall", sv["recall"], dt["recall"])
          + _vals("detection.precision", sv["precision"], dt["precision"]) + common)
    return {"S0": s0, "S1": s1}


def survey_variants(cfg):
    d = cfg["s1_drone"]
    return (_vals("s1_drone.battery_capacity_min", cfg["sensitivity"]["battery_capacity_min"],
                  d["battery_capacity_min"])
            + [("s1_drone.battery_swap_mode", "return_home" if d["battery_swap_mode"] == "in_place" else "in_place")])


def one_drone_tests(cfg, block):
    """Uji kelayakan 1 drone (bukan skenario utama)."""
    rows = []
    for t in cfg["sensitivity"].get("one_drone_tests", []):
        ov = {"s1_drone.fixed_units": 1}
        ov.update({f"s1_drone.{k}": v for k, v in t["set"].items()})
        c = with_override(cfg, **ov)
        r = s1_survey(block, c)
        rows.append(dict(hari=block.day, uji=t["label"], drone=r["n_units"], lorong=r["n_lanes"],
                         sortie=r["n_sorties"], lorong_per_sortie=r["lanes_per_sortie"],
                         survei_jam=r["makespan_h"], survei_jam_ketersediaan=r["makespan_h_avail"],
                         tunggu_pengisian_menit=r["charge_wait_min"]))
    return rows


def harvest_run(cfg, block, method, serp, tsp_cache, keep_path=False):
    d = cfg["detection"]
    tgt, tp, fn, fp = detection(block.trees, d["recall"], d["precision"], cfg["seed"], block.day)
    check = cfg["harvest"]["check_s"] if method == "S0" else cfg["harvest"]["confirm_s"]
    mode = cfg["harvest"]["s0_walk_mode"] if method == "S0" else "direct"
    ctx = Ctx(block, cfg, check, target_mask=tgt, walk_mode=("straight" if mode == "straight" else "direct"),
              dwell_kind=SEG_CHECK if method == "S0" else SEG_CONFIRM)
    t0 = time.perf_counter()
    r, mk = min_harvesters(ctx, method, serp, cfg, tsp_cache=tsp_cache)
    if keep_path:
        from .harvest import evaluate
        r = evaluate(ctx, method, r["n"], serp, cfg, tsp_cache=tsp_cache, keep_path=True, keep_timeline=True)
    ripe = int(block.trees.ripe.sum())
    m = dict(metode=method, pemanen=r["n"], makespan_jam=r["makespan_s"] / 3600,
             jam_orang=r["person_s"] / 3600, tandan_dipanen=r["harvested"],
             tandan_matang=ripe, kunjungan=r["visits"],
             fn=0 if method == "S0" else int(fn.sum()),
             fp=0 if method == "S0" else int(fp.sum()),
             motor_km=r["ride_m"] / 1000, jalan_km=r["walk_m"] / 1000, setor=r["trips"],
             berbagi=r["n_share"], hitung_s=time.perf_counter() - t0)
    for k in COMP:
        m[f"jam_{k}"] = r["comp"][k] / 3600
    if r["tsp"] is not None:
        m.update(tsp_nn_km=r["tsp"]["nn_m"] / 1000, tsp_opt_km=r["tsp"]["opt_m"] / 1000,
                 tsp_mst_km=r["tsp"]["mst_m"] / 1000, tsp_s=r["tsp"]["solve_s"])
    return m, r, (tgt, tp, fn, fp)


def survey_metrics(cfg, block):
    s1 = s1_survey(block, cfg)
    inv = inventory_pass(block, cfg)
    pr = processing_estimate(s1["dist_m"], cfg)
    m = dict(lorong=s1["n_lanes"], panjang_lorong_m=s1["lane_len_m"],
             s1_drone=s1["n_units"], s1_sortie=s1["n_sorties"], s1_lorong_per_sortie=s1["lanes_per_sortie"],
             s1_jarak_km=s1["dist_m"] / 1000, s1_terbang_jam=s1["flight_h"],
             s1_survei_jam=s1["makespan_h"], s1_survei_jam_avail=s1["makespan_h_avail"],
             s1_survei_1unit_jam=s1["makespan_1unit_h"], s1_sortie_maks_mnt=s1["max_sortie_min"],
             s1_budget_mnt=s1["budget_min"], s1_util_baterai=s1["batt_util_plan"],
             s1_util_kapasitas=s1["batt_util_capacity"], s1_tunggu_charge_mnt=s1["charge_wait_min"],
             s1_pilot_geser_maks_mnt=s1["max_pilot_shift_min"],
             inventaris_jam=inv["time_h"], inventaris_jarak_km=inv["dist_m"] / 1000,
             proses_frame=pr["frames"], proses_gb=pr["data_gb"], proses_unggah_jam=pr["upload_h"],
             proses_infer_jam=pr["infer_h"], proses_total_jam=pr["total_h"], proses_ok=pr["ok"])
    return m, s1


def _day_in(lst, day):
    if lst is None or lst == "semua":
        return True
    return day in [int(x) for x in lst]


def run_day(cfg, block, sensitivity=True, pdf_dir=None, out_dir=None, figures=True):
    """Mengembalikan dict: meta, survei, panen utama, varian, uji 1 drone, info gambar."""
    t0 = time.perf_counter()
    serp = serpentine_order(block.trees)
    cache = {}
    meta = dict(hari=block.day, luas_ha=block.area_ha, lebar_m=block.width, tinggi_m=block.height,
                pohon=len(block.trees), pohon_matang=int(block.trees.ripe.sum()),
                baris=int(block.trees.row.nunique()))
    sv, s1 = survey_metrics(cfg, block)
    pc = cfg.get("plots", {})
    want_route = figures and out_dir is not None and _day_in(pc.get("route_days"), block.day)
    want_detail = figures and out_dir is not None and _day_in(pc.get("detail_days"), block.day)
    keep = pdf_dir is not None or out_dir is not None
    m0, r0, _ = harvest_run(cfg, block, "S0", serp, cache, keep_path=keep)
    m1, r1, det = harvest_run(cfg, block, "S1", serp, cache, keep_path=keep)
    rows = [dict(hari=block.day, varian="utama", param="", nilai="", **m0),
            dict(hari=block.day, varian="utama", param="", nilai="", **m1)]
    surveys = [dict(hari=block.day, param="", nilai="", **sv)]
    if sensitivity:
        for meth, lst in harvest_variants(cfg).items():
            for key, val in lst:
                c = with_override(cfg, **{key: val})
                m, _, _ = harvest_run(c, block, meth, serp, cache)
                rows.append(dict(hari=block.day, varian="sens", param=key, nilai=val, **m))
        for key, val in survey_variants(cfg):
            c = with_override(cfg, **{key: val})
            m, _ = survey_metrics(c, block)
            surveys.append(dict(hari=block.day, param=key, nilai=val, **m))
    fig_info, fig_s = {}, 0.0
    if out_dir is not None:
        from . import routemaps as rm
        seg, people, shares = rm.traces_from_results(r0, r1, block)
        rm.save_traces(seg, people, shares, block.day, __import__("pathlib").Path(out_dir) / "tabel" / "rute")
        if want_route or want_detail:
            tf = time.perf_counter()
            fig_info = rm.draw_day(cfg, block, det, seg, people, out_dir, routes=want_route, details=want_detail)
            fig_s = time.perf_counter() - tf
    if pdf_dir is not None:
        from .pdfmaps import day_pdf
        day_pdf(cfg, block, meta, sv, s1, m0, r0, m1, r1, det, pdf_dir)
    meta["hitung_s"] = time.perf_counter() - t0
    meta["gambar_s"] = fig_s
    return dict(meta=meta, rows=rows, surveys=surveys, one_drone=one_drone_tests(cfg, block), figures=fig_info)
