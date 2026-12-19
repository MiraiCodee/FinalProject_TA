"""Koreksi posisi GPS untuk pemetaan pohon sawit.

Isi:
  1. data       : rekaman terbang acuan (data/data_acuan/log_live.jsonl) + peta pohon + pipeline pemetaan
  2. error GPS  : pembangkit error GPS Gauss-Markov orde 2 per sumbu (mulai tunak), diskretisasi Van Loan
  3. grid       : grid correction per range time (Gaussian score)
  4. Kalman     : Kalman filter per sumbu, state [shift, laju]; jika puncak grid melompat >= BATAS_LONCATAN
                  dari prediksi, puncak dicari ulang di area lokal sekitar prediksi
  5. koreksi    : 5 metode (No correction, Grid RT, Grid + Kalman RT, Grid offline, Grid + Kalman offline)
  6. evaluasi   : residual error (RMS 2D), recall, precision dari pipeline pemetaan
"""
import os, sys, io, math, contextlib, argparse
import numpy as np
from scipy.linalg import expm

KODE = os.path.dirname(os.path.abspath(__file__))
PEMETAAN = os.path.dirname(KODE)
DATA = os.path.join(PEMETAAN, "data")
DATA_ACUAN = os.path.join(DATA, "data_acuan")
HASIL = os.path.join(PEMETAAN, "hasil")
sys.path.insert(0, KODE)
os.environ.setdefault("AREA_SECTORS", "2")

import config as PRM

# ------------------------------------------------------------------ 1. data
with contextlib.redirect_stdout(io.StringIO()):
    import olah_live as O, pipeline_sawit as P
    recs = O.muat(DATA_ACUAN, 1)
    db = P.TreeDB.from_csv("")
    par = O.parameter(argparse.Namespace(assoc_h=2.0, tanpa_z=False, min_hits=2, min_ripe=1, ripe_margin=0.1))
    det = O.LogDetector(recs)                                       # deteksi YOLO yang tersimpan di log
t = np.array([r["t"] for r in recs])                                # waktu frame (s simulasi)

# ------------------------------------------------------------------ 2. error GPS GM2
BETA, SIGMA = PRM.BETA, PRM.SIGMA
Ac = np.array([[0, 1], [-BETA**2, -2 * BETA]]); Gc = np.array([[0], [1]]); QC = 4 * BETA**3 * SIGMA**2
P_INF = np.diag([SIGMA**2, BETA**2 * SIGMA**2])                    # kovarians tunak: [posisi, laju]


def diskret(dt):
    """Model kontinu x' = v, v' = -b^2 x - 2b v + w  ->  s_k = F s_(k-1) + w_k, cov(w) = Q (Van Loan 1978)."""
    M = np.zeros((4, 4)); M[:2, :2] = -Ac; M[:2, 2:] = Gc @ Gc.T * QC; M[2:, 2:] = Ac.T
    E = expm(M * dt); F = E[2:, 2:].T; Q = F @ E[:2, 2:]
    return F, (Q + Q.T) / 2


def galat(seed):
    """Error GPS (x, y) per frame untuk satu seed, dan baris pose yang sudah diberi error."""
    rng = np.random.default_rng(seed)
    e = np.zeros((len(t), 2)); L = np.linalg.cholesky(P_INF)
    s = [L @ rng.normal(size=2) for _ in range(2)]
    for i in range(len(t)):
        if i:
            F, Q = diskret(max(t[i] - t[i - 1], 1e-6)); Lq = np.linalg.cholesky(Q + 1e-15 * np.eye(2))
            s = [F @ si + Lq @ rng.normal(size=2) for si in s]
        e[i] = s[0][0], s[1][0]
    return e, [P.perturb_row(r["row"], [e[i, 0], e[i, 1], 0, 0]) for i, r in enumerate(recs)]


# ------------------------------------------------------------------ 3. grid correction
def setelan(T=None):
    T = PRM.RANGE_TIME if T is None else T
    return dict(T=T, hop=T, sigma=PRM.KERNEL, langkah=PRM.LANGKAH, rentang=PRM.RENTANG,
                min_det=PRM.MIN_DET, jarak_maks=PRM.JARAK_MAKS)


def sinar(rows):
    """Ray tiap deteksi YOLO: (waktu, arah ux, uy, jarak tegak lurus ray ke tiap batang di depan kamera)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return O.kumpulkan_sinar(rows, recs, db, par, PRM.JARAK_MAKS)


def grid_per_range_time(sn, k):
    """Per range time [a, a+T): skor Gaussian exp(-d^2 / (2 kernel^2)) di setiap titik grid ±rentang,
    d = jarak ray ke batang terdekat setelah posisi drone digeser. Range time dengan ray < min_det dilewati.
    Hasil: h = [t_tengah, dx, dy] puncak grid per range time, gx, gy (titik grid), dan skor per range time."""
    ts = np.array([x[0] for x in sn])
    g = np.arange(-k["rentang"], k["rentang"] + 1e-9, k["langkah"]); gx, gy = [a.ravel() for a in np.meshgrid(g, g)]
    h, skor_list = [], []
    for a in np.arange(ts.min(), ts.max() - 0.5 * k["T"] + 1e-9, k["hop"]):
        idx = np.where((ts >= a) & (ts < a + k["T"]))[0]
        if len(idx) < k["min_det"]:
            continue
        M = max(len(sn[i][3]) for i in idx); cross = np.full((len(idx), M), 1e3)
        for r, i in enumerate(idx):
            cross[r, :len(sn[i][3])] = sn[i][3]
        ux = np.array([sn[i][1] for i in idx]); uy = np.array([sn[i][2] for i in idx]); skor = np.zeros(len(gx))
        for s0 in range(0, len(idx), 200):                         # per blok 200 ray agar hemat memori
            sl = slice(s0, s0 + 200)
            geser = gx[None, :] * uy[sl, None] - gy[None, :] * ux[sl, None]
            dist = np.abs(cross[sl, None, :] - geser[:, :, None]).min(axis=2)
            skor += np.exp(-dist ** 2 / (2 * k["sigma"] ** 2)).sum(0)
        b = int(np.argmax(skor))
        h.append((a + k["T"] / 2, gx[b], gy[b])); skor_list.append(skor)
    return np.array(h), gx, gy, skor_list


# ------------------------------------------------------------------ 4. Kalman filter
def kalman(h, gx, gy, skor_list, R):
    """Kalman filter per sumbu, state [shift, laju], model GM2. Measurement = puncak grid per range time.
    Jika puncak grid berjarak >= BATAS_LONCATAN dari prediksi (salah satu sumbu), puncak dicari ulang hanya
    di titik grid yang berjarak < BATAS_LONCATAN dari prediksi. Hasil: state per range time (n, sumbu, [shift, laju])
    dan jumlah pencarian ulang."""
    n = len(h); B = PRM.BATAS_LONCATAN; H = np.array([[1.0, 0.0]])
    x = [np.zeros(2), np.zeros(2)]; Pm = [P_INF.copy(), P_INF.copy()]
    xf = np.zeros((n, 2, 2)); n_ulang = 0
    for i in range(n):
        if i:
            F, Q = diskret(h[i, 0] - h[i - 1, 0])
            for ax in (0, 1):
                x[ax] = F @ x[ax]; Pm[ax] = F @ Pm[ax] @ F.T + Q   # prediksi
        pred = np.array([x[0][0], x[1][0]]); z = h[i, 1:3].copy()
        if np.any(np.abs(z - pred) >= B):                          # loncatan: cari ulang puncak lokal
            m = (np.abs(gx - pred[0]) < B) & (np.abs(gy - pred[1]) < B)
            if m.any():
                j = np.where(m)[0][np.argmax(skor_list[i][m])]; z = np.array([gx[j], gy[j]]); n_ulang += 1
        for ax in (0, 1):                                          # update
            S = (H @ Pm[ax] @ H.T)[0, 0] + R; r = z[ax] - x[ax][0]
            K = (Pm[ax] @ H.T)[:, 0] / S; x[ax] = x[ax] + K * r; Pm[ax] = Pm[ax] - np.outer(K, H @ Pm[ax])
            xf[i, ax] = x[ax]
    return xf, n_ulang


# ------------------------------------------------------------------ 5. koreksi (5 metode)
def koreksi(e, rows, R, k=None):
    """Koreksi posisi per frame untuk 5 metode. Semua metode memakai hasil grid yang sama."""
    k = k or setelan(); T = k["T"]
    h, gx, gy, skor_list = grid_per_range_time(sinar(rows), k)
    tc = h[:, 0]
    C = {"no_correction": np.zeros_like(e)}
    n = np.searchsorted(tc + T / 2, t, side="right")               # jumlah range time yang sudah selesai
    c = np.zeros_like(e); c[n > 0] = h[n[n > 0] - 1, 1:3]
    C["grid_rt"] = c                                               # Grid RT: hasil range time terakhir yang selesai
    C["grid_offline"] = np.c_[np.interp(t, tc, h[:, 1]), np.interp(t, tc, h[:, 2])]   # interpolasi linear
    xf, n_ulang = kalman(h, gx, gy, skor_list, R)
    c = np.zeros_like(e)
    for j in np.where(n > 0)[0]:                                   # Kalman RT: state terakhir diprediksi ke waktu frame
        F, _ = diskret(t[j] - tc[n[j] - 1]); c[j] = [(F @ xf[n[j] - 1, ax])[0] for ax in (0, 1)]
    C["grid_kalman_rt"] = c
    C["grid_kalman_offline"] = np.c_[np.interp(t, tc, xf[:, 0, 0]), np.interp(t, tc, xf[:, 1, 0])]
    return h, C, n_ulang


# ------------------------------------------------------------------ 6. evaluasi
def evaluasi(e, rows, c):
    """Jalankan pipeline pemetaan dengan pose terkoreksi. Residual = RMS 2D (error + koreksi) sepanjang terbang."""
    out = [dict(row, iris_x=float(row["iris_x"]) + dx, iris_y=float(row["iris_y"]) + dy) for row, (dx, dy) in zip(rows, c)]
    pipe = P.Pipeline(db, det, par)
    with contextlib.redirect_stdout(io.StringIO()):
        for row, r_ in zip(out, recs):
            pipe.process(None, row, r_["t"], r_["name"])
    tp, fp, fn, pr, rc, _ = O.metrik(pipe)
    return dict(rms=math.sqrt(((e + c) ** 2).sum(1).mean()), tp=tp, fp=fp, fn=fn, P=pr, R=rc)


def baca_R(folder=HASIL):
    return float(open(os.path.join(folder, PRM.FILE_R)).read())
