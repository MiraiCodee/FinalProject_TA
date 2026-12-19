"""Grafik PNG untuk laporan (statis, siap tempel ke Bab 4)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"S0": "#2a78d6", "S1": "#eb6834"}
LBL = {"S0": "S0 manual", "S1": "S1 drone"}
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e3",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
                     "legend.frameon": False})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def daily_comparison(days, path, recall=1.0, precision=1.0):
    """days: DataFrame per hari dengan kolom N0,N1,ph0,ph1."""
    fig, axs = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    x = days["hari"].to_numpy()
    w = 0.38
    for ax, k0, k1, ttl in [(axs[0], "N0", "N1", "Pemanen minimum agar selesai <= 7 jam (orang)"),
                            (axs[1], "ph0", "ph1", "Jam-orang panen per blok")]:
        for j, (s, key) in enumerate((("S0", k0), ("S1", k1))):
            ax.bar(x + (j - 0.5) * w, days[key], w * 0.92, color=COL[s], label=LBL[s])
        ax.set_title(ttl, loc="left", fontsize=10)
        lo = min(days[k1].min(), days[k0].min())
        ax.set_ylim(lo * 0.75, max(days[k0].max(), days[k1].max()) * 1.08)
    axs[0].legend(ncol=2, loc="upper left", bbox_to_anchor=(0, 1.0))
    axs[1].set_xlabel("Hari (blok)")
    axs[1].set_xticks(x)
    fig.text(0.99, 0.005, f"S1 memakai recall {recall:.2f} dan precision {precision:.2f}; "
             "sumbu y tidak mulai dari 0".replace("0.", "0,").replace("1.", "1,"),
             ha="right", fontsize=7, color=MUTED)
    _save(fig, path)


def time_decomposition(comp, survey_h, path):
    """comp: {scen: {komponen: jam-orang total 10 hari}}; survey_h: {scen: jam-orang survei}."""
    keys = ["jalan", "motor", "naik_turun", "cek", "panen", "bongkar"]
    nice = {"jalan": "jalan kaki", "motor": "naik motor", "naik_turun": "naik dan turun motor",
            "cek": "memeriksa pohon", "panen": "panen", "bongkar": "bongkar di titik kumpul", "survei": "survei"}
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    scen = ["S0", "S1"]
    left = np.zeros(len(scen))
    for i, k in enumerate(keys + ["survei"]):
        v = np.array([survey_h[s] if k == "survei" else comp[s][k] for s in scen])
        ax.barh([LBL[s] for s in scen], v, left=left, color=cols[i], label=nice[k],
                edgecolor="white", linewidth=1)
        left += v
    for i, s in enumerate(scen):
        ax.text(left[i] * 1.005, i, f"{left[i]:,.0f}", va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("jam-orang total 10 hari (1 siklus)")
    ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)
    ax.set_title("Dekomposisi waktu kerja (pemanen + petugas survei)", loc="left", fontsize=10)
    _save(fig, path)


def cumulative(econ, path, title, key="cum"):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    m = np.arange(len(econ["S0"][key]))
    ends = []
    for s in ("S0", "S1"):
        ax.plot(m, econ[s][key] / 1e9, color=COL[s], lw=2, label=LBL[s])
        ends.append([econ[s][key][-1] / 1e9, s])
    ends.sort()
    gap = 0.045 * max(e[0] for e in ends)
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < gap:
            ends[i].append(ends[i - 1][-1] if len(ends[i - 1]) == 3 else ends[i - 1][0])
    ys = []
    for v, s, *_ in ends:
        y = v if not ys or v - ys[-1] >= gap else ys[-1] + gap
        ys.append(y)
        ax.text(m[-1] * 1.012 + 0.15, y, f"{LBL[s]}: Rp {v:.2f} miliar".replace(".", ","), va="center",
                fontsize=8, color=INK)
    for s in ("S1",):
        pb = econ[s]["payback_month"]
        if key == "cum" and np.isfinite(pb) and pb <= m[-1]:
            y = (econ[s]["capex_total"] + pb * econ[s]["opex_month"]) / 1e9
            ax.plot(pb, y, "o", ms=7, color=COL[s], mec="white", mew=1.5)
            ax.annotate(f"balik modal {LBL[s]}: {pb:.1f} bulan".replace(".", ","), (pb, y), xytext=(8, 8),
                        textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(0, m[-1] * 1.37)
    if key == "cum_long":
        for s in ("S1",):
            diff = econ[s][key] - econ["S0"][key]
            idx = np.nonzero(diff <= 0)[0]
            if len(idx):
                k = int(idx[0])
                ax.plot(k, econ[s][key][k] / 1e9, "o", ms=7, color=COL[s], mec="white", mew=1.5)
                ax.annotate(f"mulai lebih murah dari S0: bulan {k}", (k, econ[s][key][k] / 1e9),
                            xytext=(10, -16), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Biaya kumulatif (Rp miliar)\ntermasuk nilai tandan hilang")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(loc="upper left")
    _save(fig, path)


def per_year(econ, path):
    """Penghematan bersih per tahun vs S0 (Rp juta); negatif = lebih mahal dari S0.
    Tahun 1 memuat modal awal; pembelian ulang alat tampak di tahun terkait."""
    n = len(econ["S0"]["per_year"])
    yrs = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.5
    for k, s in enumerate(("S1",)):
        v = (econ["S0"]["per_year"] - econ[s]["per_year"]) / 1e6
        b = ax.bar(yrs, v, w, color=COL[s], label=LBL[s])
        for x, y in zip(yrs, v):
            ax.text(x, y + (12 if y >= 0 else -12), f"{y:,.0f}".replace(",", "."), ha="center",
                    va="bottom" if y >= 0 else "top", fontsize=7, color=INK)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(yrs)
    ax.set_xticklabels([f"Tahun {y}" for y in yrs])
    ax.set_ylabel("Hemat bersih dibanding S0 per tahun (Rp juta)\nnegatif = lebih mahal dari S0")
    ax.set_title("Hasil per tahun (tahun 1 memuat modal awal; pembelian ulang tampak pada tahun terkait)", loc="left", fontsize=10)
    ax.margins(y=0.15)
    ax.legend(loc="best", fontsize=8)
    _save(fig, path)


def tornado(rows, path, title, horizon=60):
    """rows: list (label, low_val, high_val, base) dalam Rp juta (penghematan bersih pada horizon)."""
    rows = sorted(rows, key=lambda r: abs(r[2] - r[1]))
    base = rows[0][3] if rows else 0
    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(rows) + 1.6))
    for i, (lab, lo, hi, b) in enumerate(rows):
        ax.barh(i, lo - b, left=b, color="#2a78d6", height=0.6)
        ax.barh(i, hi - b, left=b, color="#eb6834", height=0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.axvline(base, color=INK, lw=1)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel(f"Penghematan bersih {horizon} bulan dibanding S0 (Rp juta); biru = nilai parameter terendah, "
                  "oranye = tertinggi")
    ax.set_title(title, loc="left", fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2a78d6", label="nilai parameter rendah"),
                       Patch(color="#eb6834", label="nilai parameter tinggi")], loc="lower right", fontsize=8)
    _save(fig, path)


def check_sweep(xs, n0, n1, c0, c1, be1, base_x, path, horizon=60):
    """Grafik utama: waktu cek manual vs pemanen dan biaya total pada horizon (dua panel, tanpa sumbu ganda)."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    ax.plot(xs, n0, "-o", color=COL["S0"], lw=2, ms=5, label=LBL["S0"])
    ax.plot(xs, [n1] * len(xs), color=COL["S1"], lw=2, label="S1 (tidak bergantung waktu cek)")
    ax.axvline(base_x, color=MUTED, ls=":", lw=1)
    ax.text(base_x, (min(n0) + n1) / 2, " default", fontsize=8, color=MUTED, va="center")
    ax.set_xlabel("Waktu cek manual per pohon (detik)")
    ax.set_title("Pemanen minimum per blok (rata-rata 10 hari)", loc="left", fontsize=10)
    ax.legend(loc="center right", fontsize=8)
    ax = axs[1]
    ax.plot(xs, np.array(c0) / 1e9, "-o", color=COL["S0"], lw=2, ms=5, label=LBL["S0"])
    ax.plot(xs, np.array(c1) / 1e9, color=COL["S1"], lw=2, label=LBL["S1"])
    msg = []
    for be, s in ((be1, "S1"),):
        if be is not None:
            ax.axvline(be, color=COL[s], lw=1, ls=":")
            ax.text(be, ax.get_ylim()[0], f" impas {LBL[s]}\n {be:.1f} detik", fontsize=8, color=INK, va="bottom")
        else:
            msg.append(LBL[s])
    if msg:
        ax.text(0.98, 0.04, "tidak ada titik impas pada rentang ini untuk " + " & ".join(msg),
                transform=ax.transAxes, ha="right", fontsize=8, color=INK)
    ax.set_xlabel("Waktu cek manual per pohon (detik)")
    ax.set_title(f"Biaya total {horizon} bulan, termasuk nilai tandan yang hilang (Rp miliar)", loc="left", fontsize=10)
    ax.legend(loc="center right", fontsize=8)
    _save(fig, path)


def sensitivity_panels(panels, path):
    """panels: list (judul, xs, {scen: ys}, base_x)."""
    n = len(panels)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(11, 3.1 * rows))
    axs = np.atleast_1d(axs).ravel()
    for ax, (ttl, xs, ys, base) in zip(axs, panels):
        cat = isinstance(xs[0], str)
        xp = np.arange(len(xs)) if cat else np.asarray(xs, float)
        for s, y in ys.items():
            ax.plot(xp, y, "-o", color=COL[s], lw=2, ms=4, label=LBL.get(s, s))
        if cat:
            ax.set_xticks(xp)
            ax.set_xticklabels(xs, fontsize=8)
        elif base is not None:
            ax.axvline(base, color=MUTED, ls=":", lw=1)
        ax.set_title(ttl, loc="left", fontsize=9)
    for ax in axs[n:]:
        ax.axis("off")
    axs[0].legend(fontsize=8)
    fig.suptitle("Sensitivitas satu faktor: pemanen minimum rata-rata per blok", x=0.01, ha="left", fontsize=10)
    _save(fig, path)


def recall_impas_vs_loss(df, path):
    """Recall impas S1 terhadap nilai tandan terlewat yang hilang; satu garis per horizon (60 dan 12 bulan).
    df: kolom fn_loss_frac, horizon_bulan, recall_impas (kosong bila tidak ada titik impas), rentang_recall_min."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style = {60: dict(color=COL["S1"], ls="-", marker="o"), 12: dict(color=MUTED, ls="--", marker="s")}
    lo = float(df.rentang_recall_min.min())
    notes = []
    for hz in (60, 12):
        sub = df[df.horizon_bulan == hz].sort_values("fn_loss_frac")
        ok = sub[sub.recall_impas.notna()]
        ax.plot(ok.fn_loss_frac * 100, ok.recall_impas, lw=2, ms=5, label=f"{hz} bulan", **style[hz])
        for x, y in zip(ok.fn_loss_frac * 100, ok.recall_impas):
            ax.annotate(f"{y:.3f}".replace(".", ","), (x, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
        miss = sub[sub.recall_impas.isna()]
        if len(miss):
            notes.append(f"{hz} bulan: tidak ada titik impas pada recall {lo:.2f} sampai 1 untuk kerugian "
                         + ", ".join(f"{v * 100:.0f}%" for v in miss.fn_loss_frac))
    ax.set_xlabel("Nilai tandan terlewat yang hilang (% dari nilai tandan)")
    ax.set_ylabel("Recall impas S1 (di atas garis = S1 lebih murah)")
    ax.set_title("Recall impas S1 terhadap besar kerugian per tandan terlewat", loc="left", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    if notes:
        fig.text(0.01, 0.005, "; ".join(notes).replace(".", ","), fontsize=7, color=MUTED)
    _save(fig, path)


def manual_miss(xs, net60, net12, path):
    """Hemat bersih S1 terhadap fraksi tandan terlewat oleh pemanen manual (60 bulan utama, 12 bulan pembanding)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.asarray(xs, float) * 100
    ax.plot(x, np.asarray(net60) / 1e6, "-o", color=COL["S1"], lw=2, ms=5, label="60 bulan")
    ax.plot(x, np.asarray(net12) / 1e6, "--s", color=MUTED, lw=2, ms=5, label="12 bulan")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Tandan matang yang terlewat oleh pemanen manual (% tandan)")
    ax.set_ylabel("Hemat bersih S1 dibanding S0 (Rp juta)")
    ax.set_title("Sensitivitas tandan terlewat oleh pemanen manual", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)
