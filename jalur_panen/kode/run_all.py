"""Satu perintah untuk menjalankan semuanya:  python run_all.py

Opsi:
  --cepat            tanpa sensitivitas (uji cepat)
  --pdf              buat juga PDF peta per hari (bawaan: tidak dibuat)
  --config PATH      memakai file konfigurasi lain
  --out DIR          folder keluaran lain (agar tidak menimpa hasil utama)
  --set KUNCI=NILAI  mengganti satu parameter, contoh --set data.ripe_target_frac=0.10 (boleh berulang)
  --dari-tabel       lewati simulasi, pakai tabel simulasi sebelumnya (untuk mengganti parameter biaya saja)
  --kepadatan PATH   kepadatan_gabungan.csv (hasil gabung_kepadatan.py) untuk bagian 4.9 laporan akhir
  --tanpa-laporan-akhir  tidak membuat LAPORAN_AKHIR.md dan LAPORAN_AKHIR.docx

Tahap: data -> blok -> survei -> panen (S0 dan S1) -> sensitivitas -> biaya -> grafik -> peta rute per hari
       -> laporan -> laporan akhir.
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sim import economics as eco
from sim import plots
from sim.config import load_config, with_override
from sim.field import load_trees, make_blocks, min_gap_to_cut, validate_with_sectors
from sim.report import PARAM_LABEL, impas_value, param_label

_G = {}


def parse_sets(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = yaml.safe_load(v)
    return out


def make_cfg(cfg_path, out_dir=None, sets=None):
    cfg = load_config(cfg_path)
    if sets:
        cfg = with_override(cfg, **sets)
        d = Path(cfg["data"]["dir"])
        if not d.is_absolute():
            cfg["data"]["dir"] = str(Path.cwd() / d)
    if out_dir:
        cfg["output_dir"] = str(Path(out_dir).resolve())
    return cfg


def _init(cfg_path, out_dir, sets):
    cfg = make_cfg(cfg_path, out_dir, sets)
    df = load_trees(cfg)
    _G["cfg"] = cfg
    _G["blocks"] = make_blocks(df, cfg)


def _work(args):
    day, sens, pdf = args
    from sim.blocksim import run_day
    cfg = _G["cfg"]
    b = _G["blocks"][day - 1]
    pdf_dir = Path(cfg["output_dir"]) / "pdf" if pdf else None
    return run_day(cfg, b, sensitivity=sens, pdf_dir=pdf_dir, out_dir=cfg["output_dir"])


def redraw_from_traces(cfg, blocks, out):
    """Mode --dari-tabel: buat ulang peta rute dan visual dari tabel jejak (tanpa simulasi ulang)."""
    from sim import routemaps as rm
    from sim.blocksim import _day_in
    from sim.field import detection
    pc = cfg.get("plots", {})
    info, t_fig = {}, 0.0
    for b in blocks:
        want_r = _day_in(pc.get("route_days"), b.day)
        want_d = _day_in(pc.get("detail_days"), b.day)
        if not (want_r or want_d):
            continue
        tr = rm.load_traces(b.day, Path(out) / "tabel" / "rute")
        if tr is None:
            print(f"    hari {b.day:02d}: jejak rute tidak tersimpan, peta dan visual dilewati "
                  "(jalankan simulasi tanpa --dari-tabel untuk membuatnya)")
            continue
        seg, people, _ = tr
        dt = cfg["detection"]
        det = detection(b.trees, dt["recall"], dt["precision"], cfg["seed"], b.day)
        t0 = time.perf_counter()
        info[b.day] = rm.draw_day(cfg, b, det, seg, people, out, routes=want_r, details=want_d)
        t_fig += time.perf_counter() - t0
    return info, t_fig


# ------------------------------------------------------------------ dataset untuk ekonomi
def build_d(rows, surv, s0=None, s1=None, sv=None):
    """Susun array per hari. s0/s1/sv = (param, nilai_str) varian, None = utama."""
    def pick(meth, var):
        r = rows[rows.metode == meth]
        r = r[r.varian == "utama"] if var is None else r[(r.param == var[0]) & (r.nilai == var[1])]
        return r.sort_values("hari")

    a, b = pick("S0", s0), pick("S1", s1)
    s = surv[surv.param == ""] if sv is None else surv[(surv.param == sv[0]) & (surv.nilai == sv[1])]
    s = s.sort_values("hari")
    assert len(a) == len(b) == len(s), (s0, s1, sv, len(a), len(b), len(s))
    return dict(N0=a.pemanen.to_numpy(), ph0=a.jam_orang.to_numpy(), ride0=a.motor_km.to_numpy(),
                harv0=a.tandan_dipanen.to_numpy(), N1=b.pemanen.to_numpy(), ph1=b.jam_orang.to_numpy(),
                ride1=b.motor_km.to_numpy(), harv1=b.tandan_dipanen.to_numpy(), fn1=b.fn.to_numpy(),
                s1_units=s.s1_drone.to_numpy(), s1_sorties=s.s1_sortie.to_numpy(),
                inv_h=s.inventaris_jam.to_numpy())


def _num(df, keep):
    for c in df.columns:
        if c not in keep:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


NICE = PARAM_LABEL


def main():
    ap = argparse.ArgumentParser(description="Simulasi panen kelapa sawit S0 dan S1")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="folder keluaran lain")
    ap.add_argument("--set", action="append", default=[], help="KUNCI=NILAI, contoh data.ripe_target_frac=0.10")
    ap.add_argument("--cepat", action="store_true", help="tanpa sensitivitas")
    ap.add_argument("--pdf", action="store_true", help="buat PDF peta per hari")
    ap.add_argument("--tanpa-pdf", action="store_true", help="(lama, tidak diperlukan lagi: PDF bawaan tidak dibuat)")
    ap.add_argument("--dari-tabel", action="store_true",
                    help="lewati simulasi, pakai tabel hasil sebelumnya (untuk mengubah parameter biaya saja)")
    ap.add_argument("--kepadatan", default=None, help="kepadatan_gabungan.csv untuk bagian 4.9 laporan akhir")
    ap.add_argument("--tanpa-laporan-akhir", action="store_true", help="tidak membuat laporan akhir")
    args = ap.parse_args()
    T0 = time.perf_counter()
    sets = parse_sets(args.set)
    cfg = make_cfg(args.config, args.out, sets)
    out = Path(cfg["output_dir"])
    make_pdf = args.pdf and not args.dari_tabel
    for sub in ("tabel", "grafik") + (("pdf",) if make_pdf else ()):
        (out / sub).mkdir(parents=True, exist_ok=True)
    with open(out / "config_dipakai.yaml", "w") as fh:
        yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)

    print("[1] Data dan blok")
    df = load_trees(cfg)
    val = validate_with_sectors(cfg, df)
    blocks = make_blocks(df, cfg)
    gx, gy = min_gap_to_cut(df, blocks)
    print(f"    {val['pohon']} pohon, {val['pohon_matang_maks1']} pohon matang "
          f"({val['pohon_matang_maks1'] / val['pohon'] * 100:.1f}%), selisih sektor {val['mismatch']}")
    for b in blocks:
        assert abs(b.area_ha - cfg["blocks"]["target_ha"]) <= cfg["blocks"]["tol_ha"]
    pd.DataFrame([dict(hari=b.day, x0=b.x0, x1=b.x1, y0=b.y0, y1=b.y1, luas_ha=b.area_ha,
                       pohon=len(b.trees), pohon_matang=int(b.trees.ripe.sum()),
                       berisi_S_000_000=bool(((b.trees.sector_x == 0) & (b.trees.sector_y == 0)).any()))
                  for b in blocks]).to_csv(out / "tabel" / "blok_harian.csv", index=False)

    sens = not args.cepat
    T = out / "tabel"
    if args.dari_tabel:
        print("[2] Memakai tabel simulasi sebelumnya")
        rows = _num(pd.read_csv(T / "panen_semua_varian.csv", dtype={"nilai": str}, keep_default_na=False),
                    ("varian", "param", "nilai", "metode"))
        surv = _num(pd.read_csv(T / "survei_semua_varian.csv", dtype={"nilai": str}, keep_default_na=False),
                    ("param", "nilai", "proses_ok"))
        one = pd.read_csv(T / "uji_1_drone_harian.csv")
        meta = pd.read_csv(T / "meta_harian.csv")
        sens = (rows.varian == "sens").any()
        fig_info, t_fig = {}, 0.0
    else:
        print("[2] Simulasi 10 hari (survei + panen + varian) ...")
        jobs = [(b.day, sens, make_pdf) for b in blocks]
        with Pool(cfg["n_workers"], initializer=_init, initargs=(args.config, args.out, sets)) as pool:
            res = []
            for r in pool.imap_unordered(_work, jobs):
                print(f"    hari {r['meta']['hari']:02d} selesai ({r['meta']['hitung_s']:.0f} detik)", flush=True)
                res.append(r)
        res.sort(key=lambda r: r["meta"]["hari"])
        meta = pd.DataFrame([r["meta"] for r in res])
        rows = pd.DataFrame([x for r in res for x in r["rows"]])
        rows["nilai"] = rows["nilai"].astype(str)
        surv = pd.DataFrame([x for r in res for x in r["surveys"]])
        surv["nilai"] = surv["nilai"].astype(str)
        one = pd.DataFrame([x for r in res for x in r["one_drone"]])
        fig_info = {int(r["meta"]["hari"]): r.get("figures", {}) for r in res if r.get("figures")}
        t_fig = float(sum(r["meta"].get("gambar_s", 0.0) for r in res))
        rows.to_csv(T / "panen_semua_varian.csv", index=False)
        surv.to_csv(T / "survei_semua_varian.csv", index=False)
        one.to_csv(T / "uji_1_drone_harian.csv", index=False)
        meta.to_csv(T / "meta_harian.csv", index=False)

    # ---------------------------------------------------------- tabel harian utama
    print("[3] Tabel harian dan total")
    e = cfg["economics"]
    day_h = e["harvester_wage_month"] / e["hk_per_month"]
    kg = e["bunch_kg"]
    d = build_d(rows, surv)
    sv = surv[surv.param == ""].sort_values("hari").reset_index(drop=True)
    u0 = rows[(rows.varian == "utama") & (rows.metode == "S0")].sort_values("hari").reset_index(drop=True)
    u1 = rows[(rows.varian == "utama") & (rows.metode == "S1")].sort_values("hari").reset_index(drop=True)
    daily = pd.DataFrame(dict(
        hari=meta.hari, luas_ha=meta.luas_ha, pohon=meta.pohon, pohon_matang=meta.pohon_matang,
        lorong=sv.lorong, s1_drone=sv.s1_drone, s1_sortie=sv.s1_sortie, s1_survei_jam=sv.s1_survei_jam,
        s1_survei_jam_avail80=sv.s1_survei_jam_avail, s1_jarak_km=sv.s1_jarak_km,
        inventaris_jam=sv.inventaris_jam, proses_colab_jam=sv.proses_total_jam,
        N0=u0.pemanen, N1=u1.pemanen,
        makespan0=u0.makespan_jam, makespan1=u1.makespan_jam,
        ph0=u0.jam_orang, ph1=u1.jam_orang,
        jalan_km0=u0.jalan_km, jalan_km1=u1.jalan_km, motor_km0=u0.motor_km, motor_km1=u1.motor_km,
        tandan0=u0.tandan_dipanen, tandan1=u1.tandan_dipanen, fn1=u1.fn, fp1=u1.fp,
        kunjungan0=u0.kunjungan, kunjungan1=u1.kunjungan,
        prestasi0_t=u0.tandan_dipanen * kg / 1000 / u0.pemanen,
        prestasi1_t=u1.tandan_dipanen * kg / 1000 / u1.pemanen,
        upahA0_rp=u0.pemanen * day_h, upahA1_rp=u1.pemanen * day_h,
        hemat_pemanen_pct=(1 - u1.pemanen / u0.pemanen) * 100,
        hemat_jam_orang_pct=(1 - u1.jam_orang / u0.jam_orang) * 100,
        porsi_cari_S0_pct=(u0.jam_cek + u0.jam_jalan) / u0.jam_orang * 100,
        tsp_nn_km=u1.tsp_nn_km, tsp_opt_km=u1.tsp_opt_km, tsp_mst_km=u1.tsp_mst_km,
        tsp_perbaikan_pct=(1 - u1.tsp_opt_km / u1.tsp_nn_km) * 100,
        tsp_vs_mst=u1.tsp_opt_km / u1.tsp_mst_km))
    num = daily.drop(columns=["hari"])
    summ = pd.concat([daily, pd.DataFrame([dict(hari="rata-rata", **num.mean()), dict(hari="simpangan baku", **num.std()),
                                           dict(hari="TOTAL", **num.sum())])], ignore_index=True)
    for c in ["s1_drone", "luas_ha", "prestasi0_t", "prestasi1_t", "hemat_pemanen_pct",
              "hemat_jam_orang_pct", "porsi_cari_S0_pct", "tsp_perbaikan_pct", "tsp_vs_mst",
              "s1_survei_jam_avail80", "makespan0", "makespan1"]:
        summ.loc[summ.hari == "TOTAL", c] = np.nan
    summ.to_csv(T / "hasil_harian.csv", index=False)

    # ---------------------------------------------------------- uji 1 drone
    lim = cfg["s1_drone"]["survey_hours_limit"]
    g = one.groupby("uji", sort=False)
    one_sum = pd.DataFrame(dict(
        drone=g.drone.first(), sortie_per_blok=g.sortie.mean(), lorong_per_blok=g.lorong.mean(),
        survei_jam_rata=g.survei_jam.mean(), survei_jam_maks=g.survei_jam.max(),
        survei_jam_ketersediaan_maks=g.survei_jam_ketersediaan.max(),
        tunggu_pengisian_menit_maks=g.tunggu_pengisian_menit.max())).reset_index()
    main_row = pd.DataFrame([dict(uji=f"{int(sv.s1_drone.max())} drone (utama)", drone=int(sv.s1_drone.max()),
                                  sortie_per_blok=sv.s1_sortie.mean(), lorong_per_blok=sv.lorong.mean(),
                                  survei_jam_rata=sv.s1_survei_jam.mean(), survei_jam_maks=sv.s1_survei_jam.max(),
                                  survei_jam_ketersediaan_maks=sv.s1_survei_jam_avail.max(),
                                  tunggu_pengisian_menit_maks=sv.s1_tunggu_charge_mnt.max())])
    one_sum = pd.concat([main_row, one_sum], ignore_index=True)
    one_sum["memenuhi_batas_jam"] = one_sum.survei_jam_maks <= lim
    one_sum["memenuhi_batas_dengan_ketersediaan"] = one_sum.survei_jam_ketersediaan_maks <= lim
    one_sum.to_csv(T / "uji_1_drone.csv", index=False)
    if sv.s1_survei_jam.max() > lim:
        print(f"    PERINGATAN: survei satu blok paling lama {sv.s1_survei_jam.max():.2f} jam, melebihi batas {lim:.0f} jam "
              f"dengan {int(sv.s1_drone.max())} drone aktif (jumlah drone tidak ditambah otomatis)")

    # ---------------------------------------------------------- ekonomi utama
    print("[4] Biaya dan waktu balik modal")
    econ_all = {}
    rows_e = []
    for lens in ("A", "B"):
        for w in ("flexible", "fixed_heads"):
            ec = eco.costs(cfg, d, lens, w)
            econ_all[(lens, w)] = ec
            for s in eco.SCEN:
                rows_e.append(dict(lensa=lens, hari_tanpa_survei=w, skenario=s,
                                   modal_awal=ec[s]["capex_total"], biaya_bulan=ec[s]["opex_month"],
                                   total_12_bulan=ec[s]["total_12"], total_36_bulan=ec[s]["total_36"],
                                   total_60_bulan=ec[s]["total_long"],
                                   hemat_biaya_bulan=ec[s].get("saving_month", 0.0),
                                   balik_modal_bulan=ec[s].get("payback_month", np.nan),
                                   hemat_bersih_12_bulan=ec[s].get("net_12", 0.0),
                                   hemat_bersih_36_bulan=ec[s].get("net_36", 0.0),
                                   hemat_bersih_60_bulan=ec[s].get("net_long", 0.0)))
    pd.DataFrame(rows_e).to_csv(T / "ringkasan_biaya.csv", index=False)
    main_ec = econ_all[(e["main_lens"], e["main_weather_case"])]
    det = []
    for s in eco.SCEN:
        for k, v in main_ec[s]["capex"].items():
            det.append(dict(skenario=s, jenis="modal awal", pos=k, rupiah=v))
        for k, v in main_ec[s]["opex"].items():
            det.append(dict(skenario=s, jenis="biaya per bulan", pos=k, rupiah=v))
    pd.DataFrame(det).to_csv(T / "rincian_biaya_utama.csv", index=False)
    pd.DataFrame({f"{s}_rp": main_ec[s]["cum_long"] for s in eco.SCEN}).rename_axis("bulan").to_csv(
        T / "biaya_kumulatif.csv")
    py = pd.DataFrame({f"{s}_rp": main_ec[s]["per_year"] for s in eco.SCEN},
                      index=pd.Index(range(1, len(main_ec["S0"]["per_year"]) + 1), name="tahun"))
    for s in ("S1",):
        py[f"hemat_{s}_vs_S0_rp"] = py["S0_rp"] - py[f"{s}_rp"]
        py[f"hemat_{s}_kumulatif_rp"] = py[f"hemat_{s}_vs_S0_rp"].cumsum()
    py.to_csv(T / "biaya_per_tahun.csv")

    # ---------------------------------------------------------- sensitivitas
    sens_rows, panels, torn1, impas, rows_rl = [], [], [], [], []
    decomp = None
    sweep = None
    sv_cfg = cfg["sensitivity"]
    h, dt, d1 = cfg["harvest"], cfg["detection"], cfg["s1_drone"]
    r_fn = sv_cfg.get("fn_loss_at_recall", 0.95)
    if sens:
        print("[5] Sensitivitas dan titik impas")

        def add(param, val, c, dd):
            ec = eco.costs(c, dd)
            sens_rows.append(dict(parameter=param, nilai=val,
                                  N0=float(np.mean(dd["N0"])), N1=float(np.mean(dd["N1"])),
                                  ph0=float(np.mean(dd["ph0"])), ph1=float(np.mean(dd["ph1"])),
                                  fn1=float(np.mean(dd["fn1"])), s1_drone=int(np.max(dd["s1_units"])),
                                  s1_sortie=float(np.mean(dd["s1_sorties"])),
                                  total12_S0=ec["S0"]["total_12"], total12_S1=ec["S1"]["total_12"],
                                  total60_S0=ec["S0"]["total_long"], total60_S1=ec["S1"]["total_long"],
                                  hemat_bersih12_S1=ec["S1"]["net_12"], hemat_bersih36_S1=ec["S1"]["net_36"],
                                  hemat_bersih60_S1=ec["S1"]["net_long"],
                                  balik_modal_S1=ec["S1"]["payback_month"]))
            return ec

        base_ec = add("utama", "-", cfg, d)
        sim_params = {  # param -> (nilai list, nilai utama, berlaku untuk)
            "detection.recall": (sv_cfg["recall"], dt["recall"], "S1"),
            "detection.precision": (sv_cfg["precision"], dt["precision"], "S1"),
            "harvest.check_s": (sv_cfg["check_s"], h["check_s"], "S0"),
            "harvest.walk_mps": (sv_cfg["walk_mps"], h["walk_mps"], "both"),
            "harvest.harvest_min_per_tree": (sv_cfg["harvest_min_per_tree"], h["harvest_min_per_tree"], "both"),
            "harvest.work_sharing": ([True, False], h["work_sharing"], "both"),
            "harvest.collection_point": (["edge", "center"], h["collection_point"], "both"),
            "harvest.s0_walk_mode": (["straight", "zigzag"], h["s0_walk_mode"], "S0"),
            "s1_drone.battery_capacity_min": (sv_cfg["battery_capacity_min"], d1["battery_capacity_min"], "survey"),
            "s1_drone.battery_swap_mode": (["in_place", "return_home"], d1["battery_swap_mode"], "survey"),
        }
        ds = {}
        for p, (vals, basev, who) in sim_params.items():
            for v in vals:
                hv = (p, str(v))
                if v == basev:
                    dd = d
                elif who == "S0":
                    dd = build_d(rows, surv, s0=hv)
                elif who == "S1":
                    dd = build_d(rows, surv, s1=hv)
                elif who == "both":
                    dd = build_d(rows, surv, s0=hv, s1=hv)
                else:
                    dd = build_d(rows, surv, sv=hv)
                ds[(p, v)] = dd
                c = with_override(cfg, **{p: v}) if p.startswith("s1_drone") else cfg
                add(p, v, c, dd)
        eco_params = ["economics.no_survey_day_frac", "economics.tbs_price_per_kg",
                      "economics.manual_miss_frac", "economics.harvester_wage_month", "economics.hk_per_month"]
        for p in eco_params:
            for v in sv_cfg[p.split(".")[1]]:
                add(p, v, with_override(cfg, **{p: v}), d)
        # nilai tandan terlewat: pada recall utama 1,0 tidak berpengaruh -> dihitung pada recall lebih rendah
        d_fn = ds.get(("detection.recall", r_fn), d)
        for v in sv_cfg["fn_loss_frac"]:
            add("economics.fn_loss_frac", v, with_override(cfg, **{"economics.fn_loss_frac": v}), d_fn)
        sdf = pd.DataFrame(sens_rows)
        sdf.to_csv(T / "sensitivitas.csv", index=False)

        def nice(p):
            return param_label(p, r_fn)

        # titik impas (12 dan 60 bulan)
        for p in ["detection.recall", "detection.precision", "economics.manual_miss_frac", "economics.fn_loss_frac",
                  "harvest.check_s", "economics.harvester_wage_month", "economics.hk_per_month",
                  "economics.tbs_price_per_kg", "economics.no_survey_day_frac"]:
            sb = sdf[sdf.parameter == p].copy()
            if sb.empty:
                continue
            sb["x"] = sb["nilai"].astype(float)
            sb = sb.sort_values("x")
            for s in ("S1",):
                for hz, col in ((12, f"hemat_bersih12_{s}"), (60, f"hemat_bersih60_{s}")):
                    be, ket = eco.breakeven_text(sb.x, sb[col])
                    impas.append(dict(parameter=p, label=nice(p), skenario=s, horizon_bulan=hz,
                                      rentang_min=float(sb.x.min()), rentang_maks=float(sb.x.max()),
                                      nilai_impas=be, keterangan=ket))
        pd.DataFrame(impas).to_csv(T / "titik_impas.csv", index=False)

        # recall impas S1 terhadap nilai tandan terlewat yang hilang (horizon 60 dan 12 bulan)
        rows_rl = []
        rec_vals = sorted(set(sv_cfg["recall"]) | {dt["recall"]})
        for v in sv_cfg.get("recall_impas_fn_loss", []):
            c_v = with_override(cfg, **{"economics.fn_loss_frac": v})
            nets = {60: [], 12: []}
            for r_ in rec_vals:
                ec_v = eco.costs(c_v, ds[("detection.recall", r_)] if ("detection.recall", r_) in ds else d)
                nets[60].append(ec_v["S1"]["net_long"])
                nets[12].append(ec_v["S1"]["net_12"])
            for hz in (60, 12):
                be, ket = eco.breakeven_text(rec_vals, nets[hz])
                rows_rl.append(dict(fn_loss_frac=v, horizon_bulan=hz, recall_impas=be, keterangan=ket,
                                    rentang_recall_min=min(rec_vals), rentang_recall_maks=max(rec_vals)))
        rl = pd.DataFrame(rows_rl)
        rl.to_csv(T / "recall_impas_vs_kerugian.csv", index=False)
        if len(rl):
            plots.recall_impas_vs_loss(rl, out / "grafik" / "recall_impas_vs_kerugian.png")

        # sensitivitas tandan terlewat oleh pemanen manual (hemat bersih S1, 60 dan 12 bulan)
        mm = sdf[sdf.parameter == "economics.manual_miss_frac"].copy()
        if len(mm):
            mm["x"] = mm.nilai.astype(float)
            mm = mm.sort_values("x")
            plots.manual_miss(mm.x.to_numpy(), mm.hemat_bersih60_S1.to_numpy(), mm.hemat_bersih12_S1.to_numpy(),
                              out / "grafik" / "sensitivitas_tandan_terlewat_manual.png")

        # tornado: nilai terendah dan tertinggi tiap parameter (60 bulan = horizon utama)
        tparams = ["detection.recall", "detection.precision", "harvest.check_s", "harvest.walk_mps",
                   "harvest.harvest_min_per_tree", "s1_drone.battery_capacity_min",
                   "economics.no_survey_day_frac", "economics.tbs_price_per_kg",
                   "economics.manual_miss_frac", "economics.fn_loss_frac", "economics.harvester_wage_month",
                   "economics.hk_per_month"]
        for p in tparams:
            sub = sdf[sdf.parameter == p]
            if sub.empty:
                continue
            lo, hi = sub.iloc[0], sub.iloc[-1]
            v0 = impas_value(p, float(lo.nilai))
            v1 = impas_value(p, float(hi.nilai))
            lab = f"{nice(p)}: {v0} sampai {v1}"
            for s, lst in (("S1", torn1),):
                a_, b_ = lo[f"hemat_bersih60_{s}"] / 1e6, hi[f"hemat_bersih60_{s}"] / 1e6
                if abs(b_ - a_) < 0.05:
                    continue           # parameter tidak berpengaruh pada kondisi utama
                lst.append((lab, a_, b_, base_ec[s]["net_long"] / 1e6))
        plots.tornado(torn1, out / "grafik" / "tornado_S1.png",
                      "Tornado S1 drone: penghematan bersih 60 bulan dibanding S0", horizon=60)

        # grafik utama: variasi waktu memeriksa pohon + titik impas
        sub = sdf[sdf.parameter == "harvest.check_s"].copy()
        sub["nilai"] = sub["nilai"].astype(float)
        sub = sub.sort_values("nilai")
        be1 = eco.breakeven(sub.nilai, sub.hemat_bersih60_S1)
        be12 = eco.breakeven(sub.nilai, sub.hemat_bersih12_S1)
        plots.check_sweep(sub.nilai.to_numpy(), sub.N0.to_numpy(), float(np.mean(d["N1"])),
                          sub.total60_S0.to_numpy(), sub.total60_S1.to_numpy(),
                          be1, h["check_s"], out / "grafik" / "grafik_utama_waktu_cek.png", horizon=60)
        sweep = dict(nilai=sub.nilai.tolist(), N0=sub.N0.tolist(), N1=float(np.mean(d["N1"])),
                     impas_S1_detik=be1, impas_S1_detik_12_bulan=be12)

        # panel sensitivitas (pemanen)
        lab_cat = {"True": "ya", "False": "tidak", "edge": "tepi", "center": "pusat",
                   "straight": "lurus", "zigzag": "zigzag"}

        def pan(p, ttl, scen=("S0", "S1")):
            sub = sdf[sdf.parameter == p]
            cat = isinstance(sub.nilai.iloc[0], (str, bool, np.bool_))
            xs = [lab_cat.get(str(x), str(x)) for x in sub.nilai] if cat else [float(x) for x in sub.nilai]
            ys = {}
            if "S0" in scen:
                ys["S0"] = sub.N0.to_numpy()
            if "S1" in scen:
                ys["S1"] = sub.N1.to_numpy()
            basev = sim_params[p][1] if p in sim_params else None
            return (ttl, xs, ys, None if isinstance(basev, (str, bool)) else basev)
        panels = [pan("harvest.check_s", "waktu memeriksa pohon secara manual (detik)"),
                  pan("detection.recall", "recall deteksi S1"),
                  pan("detection.precision", "precision deteksi S1"),
                  pan("harvest.walk_mps", "kecepatan jalan kaki (m/s)"),
                  pan("harvest.harvest_min_per_tree", "waktu panen per pohon (menit)"),
                  pan("harvest.work_sharing", "berbagi beban"),
                  pan("harvest.collection_point", "titik kumpul (tepi atau pusat)"),
                  pan("harvest.s0_walk_mode", "pola jalan S0 (lurus atau zigzag)", ("S0",))]
        plots.sensitivity_panels(panels, out / "grafik" / "sensitivitas.png")

        # dekomposisi penghematan (a) pemeriksaan dilewati, (b) ancak seimbang
        dF = ds[("harvest.work_sharing", False)]
        dT = ds[("harvest.work_sharing", True)]
        dN_T = float(np.mean(dT["N0"]) - np.mean(dT["N1"]))
        dN_F = float(np.mean(dF["N0"]) - np.mean(dF["N1"]))
        dP_T = float(np.mean(dT["ph0"]) - np.mean(dT["ph1"]))
        dP_F = float(np.mean(dF["ph0"]) - np.mean(dF["ph1"]))
        decomp = dict(pemanen_S0_ws=float(np.mean(dT["N0"])), pemanen_S1_ws=float(np.mean(dT["N1"])),
                      pemanen_S0_tanpa_ws=float(np.mean(dF["N0"])), pemanen_S1_tanpa_ws=float(np.mean(dF["N1"])),
                      hemat_pemanen_total_tanpa_ws=dN_F, hemat_a_cek_dilewati=dN_T,
                      hemat_b_ancak_seimbang=dN_F - dN_T,
                      hemat_jamorang_total_tanpa_ws=dP_F, hemat_jamorang_a=dP_T, hemat_jamorang_b=dP_F - dP_T)
        pd.DataFrame([decomp]).T.rename(columns={0: "nilai"}).to_csv(T / "dekomposisi_penghematan.csv")

        # ilustrasi kondisi lebih realistis: recall lebih rendah, 5 tahun
        if ("detection.recall", r_fn) in ds and r_fn != dt["recall"]:
            ec_r = eco.costs(cfg, ds[("detection.recall", r_fn)])
            plots.cumulative(ec_r, out / "grafik" / "biaya_5_tahun_recall_rendah.png",
                             f"Ilustrasi recall {r_fn:.2f}: biaya kumulatif 5 tahun".replace(".", ","), key="cum_long")

    # ---------------------------------------------------------- grafik utama lain
    print("[6] Grafik")
    plots.daily_comparison(daily, out / "grafik" / "perbandingan_harian.png", dt["recall"], dt["precision"])
    comp = {"S0": {k: u0[f"jam_{k}"].sum() for k in ["jalan", "motor", "naik_turun", "cek", "panen", "bongkar"]}}
    comp["S1"] = {k: u1[f"jam_{k}"].sum() for k in comp["S0"]}
    survey_h = {"S0": 0.0, "S1": float((sv.s1_survei_jam * sv.s1_drone).sum())}
    plots.time_decomposition(comp, survey_h, out / "grafik" / "dekomposisi_waktu.png")
    lab_w = "tenaga fleksibel" if e["main_weather_case"] == "flexible" else "jumlah pemanen tetap"
    plots.cumulative(main_ec, out / "grafik" / "biaya_kumulatif.png",
                     f"Biaya kumulatif 12 bulan (lensa {e['main_lens']}, hari tanpa survei: {lab_w})")
    plots.cumulative(main_ec, out / "grafik" / "biaya_kumulatif_5_tahun.png",
                     "Biaya kumulatif 5 tahun (termasuk pembelian ulang alat)", key="cum_long")
    plots.per_year(main_ec, out / "grafik" / "biaya_per_tahun.png")

    # ---------------------------------------------------------- peta rute dan visual per hari
    print("[7] Peta rute dan visual per hari")
    if args.dari_tabel:
        fig_info, t_fig = redraw_from_traces(cfg, blocks, out)
    n_png = len(list((out / "grafik" / "rute").glob("*.png"))) if (out / "grafik" / "rute").exists() else 0
    print(f"    {n_png} gambar di {out / 'grafik' / 'rute'} (waktu menggambar {t_fig:.0f} detik, "
          f"dibagi ke {cfg['n_workers']} proses)" if not args.dari_tabel else
          f"    {n_png} gambar di {out / 'grafik' / 'rute'} (waktu menggambar {t_fig:.0f} detik)")
    fig_info = {int(k): v for k, v in fig_info.items()}
    with open(T / "info_gambar_per_hari.json", "w") as fh:
        json.dump(fig_info, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # ---------------------------------------------------------- PDF (opsional)
    if make_pdf:
        print("[7b] PDF gabungan")
        from pypdf import PdfWriter
        w = PdfWriter()
        for b in blocks:
            w.append(str(out / "pdf" / f"hari_{b.day:02d}.pdf"))
        with open(out / "pdf" / "semua_hari.pdf", "wb") as fh:
            w.write(fh)

    # ---------------------------------------------------------- ringkasan
    runtime = time.perf_counter() - T0
    summary = dict(validasi=val, jarak_potong_min_m=[gx, gy], runtime_detik=runtime, cepat=not sens,
                   hari=daily.to_dict(orient="list"),
                   ekonomi={f"{k[0]}_{k[1]}": {s: dict(modal=v[s]["capex_total"], biaya_bulan=v[s]["opex_month"],
                                                       total12=v[s]["total_12"], total36=v[s]["total_36"],
                                                       total60=v[s]["total_long"],
                                                       payback=v[s].get("payback_month"),
                                                       hemat_bulan=v[s].get("saving_month"),
                                                       net12=v[s].get("net_12"), net36=v[s].get("net_36"),
                                                       net60=v[s].get("net_long"),
                                                       per_year=[float(x) for x in v[s]["per_year"]],
                                                       baterai_60_bulan=float(v[s]["battery_events"].sum()),
                                                       capex=v[s]["capex"], opex=v[s]["opex"])
                                               for s in eco.SCEN} | {"meta": v["meta"]}
                            for k, v in econ_all.items()},
                   dekomposisi=decomp, sweep_cek=sweep, titik_impas=impas, recall_impas_kerugian=rows_rl,
                   uji_1_drone=one_sum.to_dict(orient="records"), gambar=fig_info, gambar_detik=t_fig)
    with open(out / "ringkasan.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("[8] Laporan dan ringkasan")
    from sim.report import write_report, write_summary
    write_report(cfg, summary, out)
    write_summary(cfg, summary, out)
    t_rep = 0.0
    if not args.tanpa_laporan_akhir:
        print("[9] Laporan akhir")
        t0 = time.perf_counter()
        from sim.final_report import write_final_report
        kp = args.kepadatan
        if kp is None and Path("kepadatan_gabungan.csv").exists():
            kp = "kepadatan_gabungan.csv"
        write_final_report(cfg, summary, out, kepadatan=kp)
        t_rep = time.perf_counter() - t0
        print(f"    {out / 'LAPORAN_AKHIR.md'} dan {out / 'LAPORAN_AKHIR.docx'} ({t_rep:.0f} detik)")
    total = time.perf_counter() - T0
    print(f"Selesai dalam {total / 60:.1f} menit (menggambar peta {t_fig:.0f} detik, laporan akhir {t_rep:.0f} detik). "
          f"Hasil di {out}")


if __name__ == "__main__":
    main()
