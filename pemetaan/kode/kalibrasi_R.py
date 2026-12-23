"""Kalibrasi measurement noise R untuk Kalman filter (calibration seeds di config.SEED_KALIBRASI).
Per seed: residual tiap range time r = rata-rata error GPS sebenarnya di range time itu + hasil grid
(hasil grid = -error jika sempurna); mad2 = (1,4826 * MAD(r))^2 dari sumbu x dan y. R = median mad2 atas seed.
Pakai: python kalibrasi_R.py [--T 10]   -> ../hasil/R_final.txt"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as PRM, koreksi as I


def satu(args):
    seed, T = args
    k = I.setelan(T); e, rows = I.galat(seed); h = I.grid_per_range_time(I.sinar(rows), k)[0]; r = []
    for tc, dx, dy in h:
        m = (I.t >= tc - T / 2) & (I.t < tc + T / 2); r += list(e[m].mean(0) + (dx, dy))
    r = np.array(r)
    return dict(seed=seed, T=T, n_range_time=len(h), mad2=float((1.4826 * np.median(np.abs(r - np.median(r)))) ** 2))


def kalibrasi(T, folder, label=""):
    with Pool(min(10, len(PRM.SEED_KALIBRASI))) as p:
        d = p.map(satu, [(s, T) for s in PRM.SEED_KALIBRASI])
    R = float(np.median([x["mad2"] for x in d]))
    with open(os.path.join(folder, "kalibrasi_R%s.jsonl" % label), "w") as f:
        for x in d:
            f.write(json.dumps(x) + "\n")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--T", type=float, default=PRM.RANGE_TIME); a = ap.parse_args()
    os.makedirs(I.HASIL, exist_ok=True)
    R = kalibrasi(a.T, I.HASIL)
    open(os.path.join(I.HASIL, PRM.FILE_R), "w").write("%.4f\n" % R)
    print("R = %.4f m^2 per sumbu (range time %g s, %d calibration seeds)" % (R, a.T, len(PRM.SEED_KALIBRASI)))
