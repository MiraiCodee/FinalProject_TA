"""PDF per hari: ringkasan, jalur survei S1, rute pemanen S0 dan S1, zoom satu sektor."""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

A4P = (8.27, 11.69)
GREY = "#c9c9c9"


def _cmap(n, name="tab20"):
    cm = plt.get_cmap(name)
    return [cm(i % cm.N) for i in range(n)]


def _frame(ax, block, title):
    ax.set_xlim(block.x0 - 25, block.x1 + 25)
    ax.set_ylim(block.y0 - 25, block.y1 + 25)
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((block.x0, block.y0), block.width, block.height,
                               fill=False, lw=1.0, ec="k"))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x (m)", fontsize=8)
    ax.set_ylabel("y (m)", fontsize=8)
    ax.tick_params(labelsize=7)


def _trees(ax, block, det=None, s=0.4):
    P = block.trees[["x", "y"]].to_numpy()
    ax.scatter(P[:, 0], P[:, 1], s=s, c=GREY, lw=0, rasterized=True, zorder=1)
    if det is not None:
        tgt, tp, fn, fp = det
        ax.scatter(P[tp, 0], P[tp, 1], s=s * 3, c="#1a9850", lw=0, rasterized=True, zorder=3)
        ax.scatter(P[fp, 0], P[fp, 1], s=s * 5, c="#f46d43", lw=0, rasterized=True, zorder=3)
        ax.scatter(P[fn, 0], P[fn, 1], s=s * 6, c="#d73027", marker="x", lw=0.4,
                   rasterized=True, zorder=3)


def _route_segments(sims, colors):
    walk, wc, ride, rc = [], [], [], []
    for k, s in enumerate(sims):
        p = s["path"]
        for (x0, y0, _), (x1, y1, kind) in zip(p[:-1], p[1:]):
            if kind == 0:
                walk.append(((x0, y0), (x1, y1)))
                wc.append(colors[k])
            else:
                ride.append(((x0, y0), (x1, y1)))
                rc.append(colors[k])
    return walk, wc, ride, rc


def _routes(ax, r, lw=0.35, ride_alpha=0.25):
    n = len(r["sims"])
    colors = _cmap(n)
    walk, wc, ride, rc = _route_segments(r["sims"], colors)
    if ride:
        ax.add_collection(LineCollection(ride, colors=rc, lw=lw * 0.8, linestyles="--",
                                         alpha=ride_alpha, rasterized=True, zorder=2))
    if walk:
        ax.add_collection(LineCollection(walk, colors=wc, lw=lw, rasterized=True, zorder=2))
    cp = np.array(sorted(set(tuple(h) for h in r["home"])))
    ax.scatter(cp[:, 0], cp[:, 1], marker="s", s=14, c="k", zorder=5)


def _legend_routes(ax, extra=()):
    h = [Line2D([], [], color="C0", lw=1, label="jalan kaki (warna = pemanen)"),
         Line2D([], [], color="C0", lw=1, ls="--", alpha=0.5, label="naik motor / setor"),
         Line2D([], [], marker="s", color="k", lw=0, label="titik kumpul")] + list(extra)
    ax.legend(handles=h, fontsize=6, loc="upper right", framealpha=0.9)


def _det_handles():
    return [Line2D([], [], marker="o", color="#1a9850", lw=0, ms=3, label="target benar"),
            Line2D([], [], marker="o", color="#f46d43", lw=0, ms=3, label="salah deteksi"),
            Line2D([], [], marker="x", color="#d73027", lw=0, ms=4, label="tandan terlewat")]


def _summary_page(pdf, block, meta, sv, m0, m1, cfg):
    fig = plt.figure(figsize=A4P)
    fig.text(0.07, 0.95, f"Hari {block.day:02d} - Blok {block.day} (±{block.area_ha:.2f} hektar)",
             fontsize=15, weight="bold")
    fig.text(0.07, 0.925, "Simulasi dua dimensi panen kelapa sawit: S0 manual dan S1 drone + TSP", fontsize=9)
    wage = cfg["economics"]["harvester_wage_month"] / cfg["economics"]["hk_per_month"]
    kg = cfg["economics"]["bunch_kg"]

    def pct(a, b):
        return f"{(1 - a / b) * 100:+.1f}%".replace("+", "-") if a < b else f"+{(a / b - 1) * 100:.1f}%"

    lines = [
        ("Blok", f"{block.width:.1f} m x {block.height:.1f} m, {meta['pohon']:,} pohon, "
                 f"{meta['baris']} baris, {meta['pohon_matang']:,} pohon matang (maksimal 1 tandan per pohon)"),
        ("Lorong survei", f"{sv['lorong']} lorong x {sv['panjang_lorong_m']:.0f} m (1 lorong = 2 baris)"),
        ("S1 drone", f"{sv['s1_drone']} drone, {sv['s1_sortie']} sortie, {sv['s1_lorong_per_sortie']} lorong/sortie, "
                     f"sortie terpanjang {sv['s1_sortie_maks_mnt']:.1f} menit (rencana {sv['s1_budget_mnt']:.0f} menit)"),
        ("", f"survei {sv['s1_survei_jam']:.2f} jam (ketersediaan 80%: {sv['s1_survei_jam_avail']:.2f} jam; "
             f"1 drone: {sv['s1_survei_1unit_jam']:.2f} jam), tunggu pengisian baterai {sv['s1_tunggu_charge_mnt']:.0f} menit"),
        ("Olah citra", f"{sv['proses_frame']:,} frame, {sv['proses_gb']:.1f} GB, unggah {sv['proses_unggah_jam']:.1f} jam + "
                       f"inferensi {sv['proses_infer_jam']:.1f} jam = {sv['proses_total_jam']:.1f} jam "
                       f"({'masuk' if sv['proses_ok'] else 'MELEBIHI'} batas semalam)"),
    ]
    y = 0.88
    for a, b in lines:
        fig.text(0.07, y, a, fontsize=8.5, weight="bold")
        fig.text(0.22, y, b, fontsize=8.5)
        y -= 0.025
    hdr = ["", "S0 manual", "S1 drone"]
    rows = [
        ["Pemanen minimum (<=7 jam)", m0["pemanen"], m1["pemanen"]],
        ["Makespan (jam)", f"{m0['makespan_jam']:.2f}", f"{m1['makespan_jam']:.2f}"],
        ["Jam-orang", f"{m0['jam_orang']:.1f}", f"{m1['jam_orang']:.1f}"],
        ["Pohon dikunjungi", f"{m0['kunjungan']:,}", f"{m1['kunjungan']:,}"],
        ["Tandan dipanen", f"{m0['tandan_dipanen']:,}", f"{m1['tandan_dipanen']:,}"],
        ["Tandan terlewat", "0", f"{m1['fn']}"],
        ["Kunjungan sia-sia (salah deteksi)", "0", f"{m1['fp']}"],
        ["Prestasi (ton/orang/hari)", f"{m0['tandan_dipanen'] * kg / 1000 / m0['pemanen']:.2f}",
         f"{m1['tandan_dipanen'] * kg / 1000 / m1['pemanen']:.2f}"],
        ["Upah pemanen hari ini (lensa A)", f"Rp {m0['pemanen'] * wage / 1e6:.1f} juta",
         f"Rp {m1['pemanen'] * wage / 1e6:.1f} juta"],
        ["Selisih pemanen vs S0", "-", pct(m1["pemanen"], m0["pemanen"])],
        ["Selisih jam-orang vs S0", "-", pct(m1["jam_orang"], m0["jam_orang"])],
    ]
    ax = fig.add_axes([0.07, 0.40, 0.86, 0.32])
    ax.axis("off")
    tb = ax.table(cellText=[[str(c) for c in r] for r in rows], colLabels=hdr, loc="upper center",
                  cellLoc="center", colWidths=[0.46, 0.27, 0.27])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.45)
    dt, ee = cfg["detection"], cfg["economics"]
    notes = (f"Catatan: S1 memakai recall {dt['recall']:.2f} dan precision {dt['precision']:.2f}.\n"
             f"Upah lensa A = jumlah pemanen x upah harian (Rp {ee['harvester_wage_month'] / 1e6:.1f} juta / "
             f"{ee['hk_per_month']} hari kerja). Survei dilakukan satu hari sebelum panen; "
             "peta dianggap tidak basi. Angka lapangan adalah asumsi (lihat config.yaml).").replace(".00", ",00")
    fig.text(0.07, 0.43, notes, fontsize=7.5, wrap=True, va="top")
    comp = ["jalan", "motor", "naik_turun", "cek", "panen", "bongkar"]
    ax2 = fig.add_axes([0.14, 0.13, 0.78, 0.2])
    left = np.zeros(2)
    cols = plt.get_cmap("Set2").colors
    for i, c in enumerate(comp):
        v = np.array([m0[f"jam_{c}"], m1[f"jam_{c}"]])
        ax2.barh(["S0 manual", "S1 peta"], v, left=left, color=cols[i], label=c.replace("_", "/"))
        left += v
    ax2.set_xlabel("jam-orang", fontsize=8)
    ax2.set_title("Dekomposisi jam-orang", fontsize=9)
    ax2.legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax2.tick_params(labelsize=8)
    pdf.savefig(fig)
    plt.close(fig)


def _survey_page(pdf, block, s1, det, cfg):
    fig, ax = plt.subplots(figsize=A4P)
    _frame(ax, block, f"Hari {block.day:02d} - Jalur survei S1 drone (warna = sortie)")
    _trees(ax, block, det, s=0.35)
    k = 0
    tot = sum(len(d["sorties"]) for d in s1["drones"])
    cols = _cmap(tot, "tab20")
    for j, d in enumerate(s1["drones"]):
        for s in d["sorties"]:
            p = np.array(s["path"])
            ax.plot(p[:, 0], p[:, 1], lw=0.5, color=cols[k], zorder=4)
            ax.plot(*s["landing"], marker="v", ms=4, color="k", zorder=6)
            k += 1
        ax.plot(*d["home"], marker="*", ms=9, color="gold", mec="k", zorder=7)
    h = [Line2D([], [], color="C0", lw=1, label="lintasan sortie"),
         Line2D([], [], marker="v", color="k", lw=0, label="mendarat + ganti baterai"),
         Line2D([], [], marker="*", color="gold", mec="k", lw=0, ms=8, label="lepas landas awal tiap drone")]
    ax.legend(handles=h + _det_handles(), fontsize=6, loc="upper right", framealpha=0.9)
    ax.text(0.01, 0.005, f"{s1['n_units']} drone, {s1['n_sorties']} sortie, {s1['lanes_per_sortie']} lorong per sortie, "
            f"survei {s1['makespan_h']:.2f} jam", transform=ax.transAxes, fontsize=7)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def _route_page(pdf, block, r, m, det, title):
    fig, ax = plt.subplots(figsize=A4P)
    _frame(ax, block, title)
    _trees(ax, block, det, s=0.3)
    _routes(ax, r)
    _legend_routes(ax, _det_handles() if det is not None else ())
    ax.text(0.01, 0.005, f"{m['pemanen']} pemanen, makespan {m['makespan_jam']:.2f} jam, "
            f"{m['jam_orang']:.0f} jam-orang, {m['setor']} kali setor, berbagi beban {m['berbagi']}x",
            transform=ax.transAxes, fontsize=7)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def _zoom_page(pdf, block, r0, r1, det, s1, cfg):
    ss = cfg["data"]["sector_size_m"]
    sx = max(0, math.ceil(block.x0 / ss))
    sy = max(0, math.ceil(block.y0 / ss))
    x0, y0 = sx * ss, sy * ss
    fig, axs = plt.subplots(1, 2, figsize=(11.69, 6.3))
    for ax, r, ttl, d in [(axs[0], r0, "S0 manual: jalan lurus di tengah lorong, memeriksa semua pohon", None),
                          (axs[1], r1, "S1: rute TSP ke pohon target", det)]:
        ax.set_xlim(x0 - 5, x0 + ss + 5)
        ax.set_ylim(y0 - 5, y0 + ss + 5)
        ax.set_aspect("equal")
        ax.add_patch(plt.Rectangle((x0, y0), ss, ss, fill=False, ls=":", ec="k"))
        _trees(ax, block, det if d is not None else None, s=18)
        if d is None:
            P = block.trees[["x", "y"]].to_numpy()
            rp = block.trees.ripe.to_numpy()
            ax.scatter(P[rp, 0], P[rp, 1], s=40, c="#1a9850", zorder=3)
        n = len(r["sims"])
        cols = _cmap(n)
        walk, wc, ride, rc = _route_segments(r["sims"], cols)
        ax.add_collection(LineCollection(walk, colors=wc, lw=1.2, zorder=2))
        ax.add_collection(LineCollection(ride, colors=rc, lw=0.8, ls="--", alpha=0.6, zorder=2))
        for dd in s1["drones"]:
            for s in dd["sorties"]:
                p = np.array(s["path"])
                ax.plot(p[:, 0], p[:, 1], lw=0.6, color="0.4", ls="-.", zorder=1)
        ax.set_title(ttl, fontsize=9)
        ax.tick_params(labelsize=7)
    h = [Line2D([], [], color="0.4", ls="-.", label="lorong survei"),
         Line2D([], [], color="C0", lw=1.2, label="rute jalan pemanen"),
         Line2D([], [], color="C0", ls="--", label="naik motor / setor")] + _det_handles()
    axs[1].legend(handles=h, fontsize=6.5, loc="upper right", framealpha=0.9)
    fig.suptitle(f"Hari {block.day:02d} - Zoom sektor S_{sx:03d}_{sy:03d} (50 x 50 m)", fontsize=11)
    pdf.savefig(fig)
    plt.close(fig)


def day_pdf(cfg, block, meta, sv, s1, m0, r0, m1, r1, det, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"hari_{block.day:02d}.pdf"
    with PdfPages(f) as pdf:
        _summary_page(pdf, block, meta, sv, m0, m1, cfg)
        _survey_page(pdf, block, s1, det, cfg)
        _route_page(pdf, block, r0, m0, None,
                    f"Hari {block.day:02d} - S0 manual: rute jalan lurus tiap pemanen ({m0['pemanen']} orang)")
        _route_page(pdf, block, r1, m1, det,
                    f"Hari {block.day:02d} - S1: rute TSP tiap pemanen ({m1['pemanen']} orang)")
        _zoom_page(pdf, block, r0, r1, det, s1, cfg)
    # tabel per pemanen
    rows = []
    for meth, r in (("S0", r0), ("S1", r1)):
        for k, s in enumerate(r["sims"]):
            rows.append(dict(hari=block.day, metode=meth, pemanen=k + 1, faktor_kecepatan=r["factors"][k],
                             pohon_dikunjungi=len(r["stops"][k]), tandan=s["harvested"],
                             jam_total=s["total"] / 3600, setor=s["trips"],
                             titik_kumpul_x=r["home"][k][0], titik_kumpul_y=r["home"][k][1]))
    pd.DataFrame(rows).to_csv(out_dir.parent / "tabel" / f"pemanen_hari_{block.day:02d}.csv", index=False)
    return f
