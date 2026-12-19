"""Jejak rute pemanen per hari: simpan ke CSV dan gambar PNG.

Gambar per hari (folder grafik/rute/):
  rute_hari_XX.png             peta rute semua pemanen, S0 dan S1 berdampingan
  ancak_hari_XX.png            (A) rute lengkap satu pemanen S0 dan satu pemanen S1
  pembagian_ancak_hari_XX.png  (B) pembagian ancak dan keseimbangan beban
  gantt_hari_XX.png            (D) garis waktu kegiatan tiap pemanen

Semua gambar dibuat dari tabel jejak (tabel/rute/), sehingga bisa dibuat ulang tanpa simulasi ulang.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .harvest import (SEG_CHECK, SEG_CONFIRM, SEG_HARVEST, SEG_IDLE, SEG_MOUNT, SEG_RIDE, SEG_SETOR,
                      SEG_UNLOAD, SEG_WALK)
from .plots import COL, INK, MUTED

GREY = "#cfcfcc"
# warna bergantian untuk membedakan ancak yang bersebelahan (bukan identitas pemanen)
ANCAK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#008300", "#4a3aa7"]
# warna jenis kegiatan: slot kategori tetap berurutan, menganggur abu-abu netral
KIND_COLOR = {SEG_WALK: "#2a78d6", SEG_RIDE: "#eb6834", SEG_MOUNT: "#1baf7a",
              SEG_CHECK: "#eda100", SEG_CONFIRM: "#eda100", SEG_HARVEST: "#e87ba4",
              SEG_SETOR: "#008300", SEG_UNLOAD: "#4a3aa7", SEG_IDLE: "#dcdcd8"}
KIND_ORDER = [SEG_WALK, SEG_RIDE, SEG_MOUNT, SEG_CHECK, SEG_CONFIRM, SEG_HARVEST, SEG_SETOR, SEG_UNLOAD, SEG_IDLE]
TITLE = {"S0": "S0 manual", "S1": "S1 dengan peta"}
TP_C, FP_C, FN_C = "#1baf7a", "#eb6834", "#c0392b"


def jam(x):
    return f"{x:.2f}".replace(".", ",")


def num(x, nd=1):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


# ------------------------------------------------------------------ simpan dan baca jejak
def traces_from_results(r0, r1, block):
    """Ubah hasil evaluate(..., keep_timeline=True) menjadi tiga tabel: segmen, pemanen, berbagi beban."""
    segs, people, shares = [], [], []
    tid = block.trees.tree_id.to_numpy()
    for meth, r in (("S0", r0), ("S1", r1)):
        for k, s in enumerate(r["sims"]):
            for i, (t0, t1, kind, x0, y0, x1, y1, tree) in enumerate(s["segs"]):
                segs.append((meth, k + 1, i, kind, t0, t1, x0, y0, x1, y1, tree,
                             int(tid[tree]) if tree >= 0 else -1))
            people.append(dict(metode=meth, pemanen=k + 1, faktor_kecepatan=float(r["factors"][k]),
                               titik_kumpul_x=float(r["home"][k][0]), titik_kumpul_y=float(r["home"][k][1]),
                               jam_selesai=s["total"] / 3600, pohon_dikunjungi=len(r["stops"][k]),
                               tandan=s["harvested"], jalan_km=s["walk_m"] / 1000, motor_km=s["ride_m"] / 1000,
                               setor=s["trips"]))
        for t in r.get("transfers", []):
            shares.append(dict(metode=meth, **t))
    seg = pd.DataFrame(segs, columns=["metode", "pemanen", "urutan", "jenis", "t0_detik", "t1_detik",
                                      "x0", "y0", "x1", "y1", "pohon", "tree_id"])
    return seg, pd.DataFrame(people), pd.DataFrame(shares, columns=["metode", "dari", "ke", "jam", "jumlah_pohon"])


def save_traces(seg, people, shares, day, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    s = seg.copy()
    for c in ("t0_detik", "t1_detik"):
        s[c] = s[c].round(1)
    for c in ("x0", "y0", "x1", "y1"):
        s[c] = s[c].round(2)
    s.to_csv(folder / f"segmen_hari_{day:02d}.csv.gz", index=False, compression="gzip")
    people.round(4).to_csv(folder / f"pemanen_hari_{day:02d}.csv", index=False)
    shares.round(4).to_csv(folder / f"berbagi_beban_hari_{day:02d}.csv", index=False)


def load_traces(day, folder):
    folder = Path(folder)
    p = folder / f"segmen_hari_{day:02d}.csv.gz"
    if not p.exists():
        return None
    seg = pd.read_csv(p)
    people = pd.read_csv(folder / f"pemanen_hari_{day:02d}.csv")
    sh = folder / f"berbagi_beban_hari_{day:02d}.csv"
    shares = pd.read_csv(sh) if sh.exists() else pd.DataFrame(columns=["metode", "dari", "ke", "jam", "jumlah_pohon"])
    return seg, people, shares


# ------------------------------------------------------------------ bantuan gambar
def _save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _scalebar(ax, x, y, length=100):
    ax.plot([x, x + length], [y, y], color=INK, lw=2, solid_capstyle="butt", zorder=8)
    ax.text(x + length / 2, y + 6, f"{length} m", ha="center", va="bottom", fontsize=7, color=INK, zorder=8)


def _block_frame(ax, block, pad=20):
    ax.set_xlim(block.x0 - pad, block.x1 + pad)
    ax.set_ylim(block.y0 - pad, block.y1 + pad)
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((block.x0, block.y0), block.width, block.height, fill=False, lw=0.8, ec=MUTED))
    ax.tick_params(labelsize=7)
    ax.grid(False)


def _owner(seg, meth):
    s = seg[(seg.metode == meth) & seg.jenis.isin([SEG_CHECK, SEG_CONFIRM]) & (seg.pohon >= 0)]
    return s.groupby("pohon").pemanen.first()


def _lines(seg, meth, colors=None, keys=None):
    """Kumpulan garis (jalan kaki) dan (motor/setor) per pemanen."""
    s = seg[(seg.metode == meth) & seg.jenis.isin([SEG_WALK, SEG_RIDE, SEG_SETOR])]
    s = s[(s.x0 != s.x1) | (s.y0 != s.y1)]
    walk = s[s.jenis == SEG_WALK]
    ride = s[s.jenis != SEG_WALK]

    def coll(df):
        segs = np.stack([df[["x0", "y0"]].to_numpy(), df[["x1", "y1"]].to_numpy()], axis=1)
        cols = [colors[(p - 1) % len(colors)] for p in df.pemanen] if colors else None
        return segs, cols
    return coll(walk), coll(ride)


def _trees(ax, block, det, meth, s=0.6):
    P = block.trees[["x", "y"]].to_numpy()
    ax.scatter(P[:, 0], P[:, 1], s=s, c=GREY, lw=0, rasterized=True, zorder=1)
    if meth == "S0":
        rp = block.trees.ripe.to_numpy()
        ax.scatter(P[rp, 0], P[rp, 1], s=s * 3, c=TP_C, lw=0, rasterized=True, zorder=3)
    else:
        tgt, tp, fn, fp = det
        ax.scatter(P[tp, 0], P[tp, 1], s=s * 3, c=TP_C, lw=0, rasterized=True, zorder=3)
        if fp.any():
            ax.scatter(P[fp, 0], P[fp, 1], s=s * 4, c=FP_C, lw=0, rasterized=True, zorder=3)
        if fn.any():
            ax.scatter(P[fn, 0], P[fn, 1], s=s * 6, c=FN_C, marker="x", lw=0.5, rasterized=True, zorder=3)


def _tree_handles(det):
    h = [Line2D([], [], marker="o", color=GREY, lw=0, ms=4, label="pohon"),
         Line2D([], [], marker="o", color=TP_C, lw=0, ms=4, label="pohon matang atau target benar")]
    if det is not None:
        tgt, tp, fn, fp = det
        if fp.any():
            h.append(Line2D([], [], marker="o", color=FP_C, lw=0, ms=4, label="salah deteksi"))
        if fn.any():
            h.append(Line2D([], [], marker="x", color=FN_C, lw=0, ms=5, label="tandan terlewat"))
    return h


# ------------------------------------------------------------------ peta rute per hari
def route_map(block, det, seg, people, day, path, dpi=150):
    fig, axs = plt.subplots(1, 2, figsize=(13, 16.5))
    for ax, meth in zip(axs, ("S0", "S1")):
        _block_frame(ax, block)
        _trees(ax, block, det, meth, s=0.5)
        (w, wc), (r, rc) = _lines(seg, meth, ANCAK_COLORS)
        if len(r):
            ax.add_collection(LineCollection(r, colors=rc, lw=0.5, linestyles=(0, (3, 2)), alpha=0.55,
                                             rasterized=True, zorder=2))
        if len(w):
            ax.add_collection(LineCollection(w, colors=wc, lw=0.6, rasterized=True, zorder=2))
        pp = people[people.metode == meth]
        cp = pp[["titik_kumpul_x", "titik_kumpul_y"]].drop_duplicates().to_numpy()
        ax.scatter(cp[:, 0], cp[:, 1], marker="s", s=22, c=INK, zorder=6)
        _scalebar(ax, block.x0 + 10, block.y0 - 16)
        walk_km, ride_km = pp.jalan_km.sum(), pp.motor_km.sum()
        ax.set_title(f"{TITLE[meth]}: {len(pp)} pemanen, selesai {jam(pp.jam_selesai.max())} jam\n"
                     f"jalan kaki {num(walk_km)} km, motor {num(ride_km)} km", fontsize=10, loc="left")
        ax.set_xlabel("x (m)", fontsize=8)
        ax.set_ylabel("y (m)", fontsize=8)
    h = _tree_handles(det) + [
        Line2D([], [], color=INK, lw=1, label="jalan kaki"),
        Line2D([], [], color=INK, lw=1, ls=(0, (3, 2)), label="naik motor atau setor"),
        Line2D([], [], marker="s", color=INK, lw=0, ms=5, label="titik kumpul")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=8, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"Hari {day:02d}: rute pemanen (warna bergantian hanya membedakan ancak yang bersebelahan)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    _save(fig, path, dpi)


# ------------------------------------------------------------------ (A) satu ancak
def pick_ancak(block, seg):
    """Ancak S0 yang berisi sektor S_000_000 (bila ada di blok), lainnya ancak pertama;
    lalu pemanen S1 yang pohon targetnya paling banyak berada di wilayah ancak S0 itu."""
    own0 = _owner(seg, "S0")
    t = block.trees
    sec0 = np.flatnonzero(((t.sector_x == 0) & (t.sector_y == 0)).to_numpy())
    k0 = 1
    if len(sec0):
        hit = own0.reindex(sec0).dropna()
        if len(hit):
            k0 = int(hit.value_counts().idxmax())
    trees0 = own0[own0 == k0].index.to_numpy()
    own1 = _owner(seg, "S1")
    inter = own1.reindex(trees0).dropna()
    if len(inter):
        k1, why = int(inter.value_counts().idxmax()), "irisan"
    else:
        P = t[["x", "y"]].to_numpy()
        c0 = P[trees0].mean(axis=0)
        cent = {k: P[own1[own1 == k].index.to_numpy()].mean(axis=0) for k in own1.unique()}
        k1, why = min(cent, key=lambda k: np.hypot(*(cent[k] - c0))), "terdekat"
    shared = int(len(set(own1[own1 == k1].index) & set(trees0)))
    return k0, k1, why, shared


def _main_cluster(ys, gap=30.0):
    """Rentang y kelompok pohon terbesar (pohon bantuan dari ancak lain dipisahkan oleh celah besar)."""
    ys = np.sort(np.asarray(ys, float))
    if len(ys) == 0:
        return None
    cut = np.flatnonzero(np.diff(ys) > gap)
    groups = np.split(ys, cut + 1)
    g = max(groups, key=len)
    return g.min(), g.max(), len(ys) - len(g)


def ancak_view(block, det, seg, people, day, path, dpi=150):
    k0, k1, why, shared = pick_ancak(block, seg)
    P = block.trees[["x", "y"]].to_numpy()
    own0, own1 = _owner(seg, "S0"), _owner(seg, "S1")
    s0 = seg[(seg.metode == "S0") & (seg.pemanen == k0)]
    s1 = seg[(seg.metode == "S1") & (seg.pemanen == k1)]
    c0 = _main_cluster(P[own0[own0 == k0].index.to_numpy(), 1])
    c1 = _main_cluster(P[own1[own1 == k1].index.to_numpy(), 1])
    outside = {"S0": c0[2], "S1": c1[2]}
    y_lo, y_hi = min(c0[0], c1[0]) - 10, max(c0[1], c1[1]) + 10
    x_lo, x_hi = block.x0 - 15, block.x1 + 15
    width = 15.0
    exag = max(1.0, (3.4 / width) * (x_hi - x_lo) / (y_hi - y_lo))      # perbesar sumbu y agar terbaca
    fig, axs = plt.subplots(2, 1, figsize=(width, 2 * 3.4 + 2.4), sharex=True)
    t0_trees = own0[own0 == k0].index.to_numpy()
    for ax, meth, k, s in ((axs[0], "S0", k0, s0), (axs[1], "S1", k1, s1)):
        vis = (P[:, 1] >= y_lo) & (P[:, 1] <= y_hi)
        ax.scatter(P[vis, 0], P[vis, 1], s=6, c=GREY, lw=0, zorder=1)
        ax.scatter(P[t0_trees, 0], P[t0_trees, 1], s=14, facecolors="none", edgecolors=COL["S0"], lw=0.5,
                   alpha=0.6, zorder=2)
        mine = (own0 if meth == "S0" else own1)
        mine = mine[mine == k].index.to_numpy()
        tgt_tr = s[s.jenis == SEG_HARVEST].pohon.to_numpy()
        ax.scatter(P[tgt_tr, 0], P[tgt_tr, 1], s=26, c=TP_C, lw=0, zorder=4)
        if meth == "S1":
            tgt, tp, fn, fp = det
            fpk = np.intersect1d(mine, np.flatnonzero(fp))
            ax.scatter(P[fpk, 0], P[fpk, 1], s=26, c=FP_C, lw=0, zorder=4)
            fnv = np.flatnonzero(fn & vis)
            if len(fnv):
                ax.scatter(P[fnv, 0], P[fnv, 1], s=30, c=FN_C, marker="x", lw=0.8, zorder=4)
        mv = s[s.jenis.isin([SEG_WALK, SEG_RIDE, SEG_SETOR]) & ((s.x0 != s.x1) | (s.y0 != s.y1))]
        for jenis, ls, lw, col in ((SEG_WALK, "-", 1.1, COL[meth]), (SEG_RIDE, (0, (4, 2)), 0.9, MUTED),
                                   (SEG_SETOR, (0, (1, 1.5)), 1.0, INK)):
            q = mv[mv.jenis == jenis]
            if len(q):
                ax.add_collection(LineCollection(np.stack([q[["x0", "y0"]].to_numpy(), q[["x1", "y1"]].to_numpy()],
                                                          axis=1), colors=col, lw=lw, linestyles=ls, zorder=3))
        order = s[s.jenis == SEG_HARVEST].pohon.to_numpy()
        for i, tr in enumerate(order, 1):
            ax.annotate(str(i), P[tr], xytext=(0, 3.5), textcoords="offset points", ha="center",
                        fontsize=5.5, color=INK, zorder=5)
        pr = people[(people.metode == meth) & (people.pemanen == k)].iloc[0]
        ax.plot(pr.titik_kumpul_x, pr.titik_kumpul_y, marker="s", ms=8, color=INK, zorder=6)
        ax.annotate("titik kumpul", (pr.titik_kumpul_x, pr.titik_kumpul_y), xytext=(6, -10),
                    textcoords="offset points", fontsize=7, color=INK)
        kind = "diperiksa" if meth == "S0" else "dikunjungi"
        box = (f"pohon {kind}: {int(pr.pohon_dikunjungi)}\ntandan: {int(pr.tandan)}\n"
               f"jalan kaki: {num(pr.jalan_km, 2)} km\nmotor: {num(pr.motor_km, 2)} km\n"
               f"setor: {int(pr.setor)} kali\nselesai: {jam(pr.jam_selesai)} jam")
        if outside[meth]:
            box += f"\n\n+{outside[meth]} pohon di luar\ngambar (membantu\npemanen lain)"
        ax.text(1.005, 0.98, box, transform=ax.transAxes, va="top", fontsize=7.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=MUTED, lw=0.6))
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_aspect(exag)
        ax.grid(False)
        ax.set_ylabel("y (m)", fontsize=8)
        ax.set_title(f"{TITLE[meth]}: pemanen {k}", loc="left", fontsize=10)
        ax.tick_params(labelsize=7)
    axs[1].set_xlabel("x (m)", fontsize=8)
    h = [Line2D([], [], color=COL["S0"], lw=1.1, label="jalan kaki S0"),
         Line2D([], [], color=COL["S1"], lw=1.1, label="jalan kaki S1"),
         Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 2)), label="naik motor"),
         Line2D([], [], color=INK, lw=1.0, ls=(0, (1, 1.5)), label="setor ke titik kumpul"),
         Line2D([], [], marker="o", color=TP_C, lw=0, ms=5, label="pohon dipanen (angka = urutan)"),
         Line2D([], [], marker="o", mfc="none", mec=COL["S0"], lw=0, ms=5, label="wilayah ancak S0")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    note = ("Panel bawah: pemanen S1 yang paling banyak berbagi pohon dengan ancak S0 di atas "
            f"({shared} pohon bersama)." if why == "irisan" else
            "Panel bawah: pemanen S1 terdekat dari ancak S0 di atas (tidak ada pohon bersama).")
    import textwrap
    body = (f"{note} Batas ancak S1 tidak sama dengan S0 karena dibagi menurut jumlah target. "
            f"Sumbu y diperbesar {num(exag, 1)} kali agar rute terbaca. Garis motor yang keluar gambar adalah "
            "perjalanan membantu pemanen lain (berbagi beban).")
    fig.suptitle(f"Hari {day:02d}: rute lengkap satu pemanen dari berangkat sampai pulang\n"
                 + "\n".join(textwrap.wrap(body, 170)), fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 0.93, 0.95))
    _save(fig, path, dpi)
    return dict(pemanen_S0=k0, pemanen_S1=k1, cara_pilih=why, pohon_bersama=shared, pembesaran_y=exag,
                pohon_bantuan_S0=int(outside["S0"]), pohon_bantuan_S1=int(outside["S1"]))


# ------------------------------------------------------------------ (B) pembagian ancak
def ancak_split(block, det, seg, people, day, path, dpi=150):
    P = block.trees[["x", "y"]].to_numpy()
    fig = plt.figure(figsize=(13, 20))
    gs = fig.add_gridspec(3, 2, height_ratios=[13.5, 2.3, 2.3], hspace=0.22, wspace=0.18,
                          left=0.06, right=0.97, top=0.965, bottom=0.03)
    for j, meth in enumerate(("S0", "S1")):
        ax = fig.add_subplot(gs[0, j])
        _block_frame(ax, block)
        own = _owner(seg, meth)
        ax.scatter(P[:, 0], P[:, 1], s=0.5, c=GREY, lw=0, rasterized=True, zorder=1)
        idx = own.index.to_numpy()
        cols = [ANCAK_COLORS[(p - 1) % len(ANCAK_COLORS)] for p in own.to_numpy()]
        ax.scatter(P[idx, 0], P[idx, 1], s=1.6 if meth == "S0" else 3.0, c=cols, lw=0, rasterized=True, zorder=2)
        pp = people[people.metode == meth]
        cp = pp[["titik_kumpul_x", "titik_kumpul_y"]].drop_duplicates().to_numpy()
        ax.scatter(cp[:, 0], cp[:, 1], marker="s", s=18, c=INK, zorder=5)
        _scalebar(ax, block.x0 + 10, block.y0 - 16)
        rule = "jumlah pohon sama per pemanen" if meth == "S0" else "jumlah pohon target sama per pemanen"
        ax.set_title(f"{TITLE[meth]}: {len(pp)} ancak, dibagi menurut {rule}", fontsize=10, loc="left")
        for row, col, lab, ref in ((1, "tandan", "tandan per pemanen", None),
                                   (2, "jam_selesai", "jam selesai per pemanen", 7.0)):
            axb = fig.add_subplot(gs[row, j])
            v = pp.sort_values("pemanen")
            axb.bar(v.pemanen, v[col], width=0.8, color=COL[meth], edgecolor="white", linewidth=0.5)
            if ref is not None:
                axb.axhline(ref, color=INK, lw=1, ls="--")
                axb.text(v.pemanen.max() + 0.5, ref, " batas 7 jam", va="center", fontsize=7, color=INK)
            m, sdv = v[col].mean(), v[col].std()
            axb.set_title(f"{TITLE[meth]}: {lab} (rata-rata {num(m, 1)}, simpangan baku {num(sdv, 2)})",
                          fontsize=8.5, loc="left")
            axb.set_xlabel("pemanen (urutan ancak)", fontsize=7.5)
            axb.tick_params(labelsize=7)
            axb.margins(x=0.01)
    fig.suptitle(f"Hari {day:02d}: pembagian ancak dan keseimbangan beban (warna bergantian hanya membedakan "
                 "ancak yang bersebelahan; abu-abu = pohon yang tidak didatangi)", fontsize=10, x=0.01, ha="left",
                 y=0.995)
    _save(fig, path, dpi)


# ------------------------------------------------------------------ (D) Gantt
def _merge_rows(s):
    """Gabungkan segmen berurutan yang jenisnya sama (agar gambar ringan)."""
    out = []
    for k, g in s.groupby("pemanen", sort=False):
        g = g.sort_values("t0_detik")
        kinds = g.jenis.to_numpy()
        t0 = g.t0_detik.to_numpy()
        t1 = g.t1_detik.to_numpy()
        start = 0
        for i in range(1, len(g) + 1):
            if i == len(g) or kinds[i] != kinds[start]:
                out.append((k, kinds[start], t0[start], t1[i - 1]))
                start = i
    return pd.DataFrame(out, columns=["pemanen", "jenis", "t0", "t1"])


def gantt(seg, people, day, path, limit_h=7.0, dpi=150):
    fig = plt.figure(figsize=(13, 15))
    gs = fig.add_gridspec(3, 1, height_ratios=[5, 5, 1.4], hspace=0.28, left=0.07, right=0.97,
                          top=0.95, bottom=0.08)
    shares = {}
    kinds_present = set()
    xmax = max(limit_h + 0.2, seg.t1_detik.max() / 3600 + 0.1)
    for j, meth in enumerate(("S0", "S1")):
        ax = fig.add_subplot(gs[j])
        s = seg[seg.metode == meth]
        pp = people[people.metode == meth].sort_values("jam_selesai")
        row_of = {p: i for i, p in enumerate(pp.pemanen)}
        m = _merge_rows(s)
        for kind in KIND_ORDER:
            q = m[m.jenis == kind]
            if q.empty:
                continue
            kinds_present.add(kind)
            for p, g in q.groupby("pemanen"):
                ax.broken_barh(list(zip(g.t0 / 3600, (g.t1 - g.t0) / 3600)), (row_of[p] - 0.4, 0.8),
                               facecolors=KIND_COLOR[kind], linewidth=0)
        ax.axvline(limit_h, color=INK, lw=1.2, ls="--")
        ax.text(limit_h, len(pp) + 0.5, " batas 7 jam", fontsize=8, color=INK, va="bottom")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-1, len(pp) + 2.5)
        ax.set_yticks([])
        ax.set_ylabel("pemanen, diurutkan menurut jam selesai", fontsize=8)
        ax.grid(axis="y", visible=False)
        idle = s[s.jenis == SEG_IDLE].pipe(lambda d: (d.t1_detik - d.t0_detik).sum()) / 3600
        ax.set_title(f"{TITLE[meth]}: {len(pp)} pemanen, selesai paling cepat {jam(pp.jam_selesai.min())} jam "
                     f"dan paling lama {jam(pp.jam_selesai.max())} jam; total menganggur {num(idle, 1)} jam-orang",
                     fontsize=10, loc="left")
        tot = (s.t1_detik - s.t0_detik).groupby(s.jenis).sum()
        shares[meth] = tot / tot.sum() * 100
    fig.axes[1].set_xlabel("jam sejak mulai bekerja", fontsize=8)
    ax = fig.add_subplot(gs[2])
    left = np.zeros(2)
    labels = [TITLE["S0"], TITLE["S1"]]
    for kind in KIND_ORDER:
        v = np.array([shares[m_].get(kind, 0.0) for m_ in ("S0", "S1")])
        if v.sum() == 0:
            continue
        ax.barh(labels, v, left=left, color=KIND_COLOR[kind], edgecolor="white", linewidth=1)
        for i in range(2):
            if v[i] >= 4:
                ax.text(left[i] + v[i] / 2, i, f"{num(v[i], 0)}%", ha="center", va="center", fontsize=7,
                        color="white" if kind not in (SEG_IDLE, SEG_CHECK, SEG_CONFIRM) else INK)
        left += v
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("persentase dari jam tersedia (jumlah pemanen x jam selesai blok)", fontsize=8)
    ax.tick_params(labelsize=8)
    order = [k for k in KIND_ORDER if k in kinds_present]
    if SEG_CHECK in order and SEG_CONFIRM in order:
        order.remove(SEG_CONFIRM)
    h = [Patch(color=KIND_COLOR[k], label=("memeriksa atau konfirmasi pohon" if k in (SEG_CHECK, SEG_CONFIRM)
                                           else k)) for k in order]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Hari {day:02d}: garis waktu kegiatan tiap pemanen", fontsize=11, x=0.01, ha="left", y=0.985)
    _save(fig, path, dpi)
    return {m_: {k: float(v) for k, v in shares[m_].items()} for m_ in shares}


# ------------------------------------------------------------------ semua gambar satu hari
def draw_day(cfg, block, det, seg, people, out_dir, routes=True, details=True):
    pc = cfg.get("plots", {})
    dpi = pc.get("dpi", 150)
    folder = Path(out_dir) / "grafik" / "rute"
    folder.mkdir(parents=True, exist_ok=True)
    d = block.day
    info = {}
    if routes:
        route_map(block, det, seg, people, d, folder / f"rute_hari_{d:02d}.png", dpi)
    if details:
        info["ancak"] = ancak_view(block, det, seg, people, d, folder / f"ancak_hari_{d:02d}.png", dpi)
        ancak_split(block, det, seg, people, d, folder / f"pembagian_ancak_hari_{d:02d}.png", dpi)
        info["porsi_waktu"] = gantt(seg, people, d, folder / f"gantt_hari_{d:02d}.png",
                                    cfg["harvest"]["work_hours"], dpi)
    return info
