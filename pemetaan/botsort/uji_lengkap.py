#!/usr/bin/env python3
"""Kalibrasi R, sweep T, dan uji akhir 30 seed.
Pakai: python uji_lengkap.py [FOLDER] [--proses 4]"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, json, time
from multiprocessing import Pool
import numpy as np
import bandingkan as B
import kalibrasi_R as KR
I, PRM = B.I, B.PRM
PELACAK = {"bot": "BoT-SORT", "buku": "Pelacak buku"}


def satu(a):
    s, T, R, pel = a
    e, rows = I.galat(s); h, C, ulang = I.koreksi(e, rows, R, I.setelan(T)); out = []
    for v in pel:
        B.pasang(v)
        out += [dict(pelacak=v, metode=m, seed=s, T=T, R_kalman=R, n_range_time=len(h), n_cari_ulang=ulang, **I.evaluasi(e, rows, c)) for m, c in C.items()]
    return out


def jalankan(p, seeds, T, R, path, pel):
    """Jalankan seed, lewati yang sudah ada."""
    L = [json.loads(l) for l in open(path) if l.endswith("\n")] if os.path.exists(path) else []
    if any(r["R_kalman"] != R for r in L):
        raise SystemExit("GAGAL: %s dihitung dengan R lain. Pindahkan dulu berkas itu." % path)
    n = len(pel) * len(PRM.METODE); ada = {s for s in seeds if sum(r["seed"] == s for r in L) == n}
    L = [r for r in L if r["seed"] in ada]; t0 = time.time()
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in L); f.flush()
        for x in p.imap_unordered(satu, [(s, T, R, pel) for s in seeds if s not in ada]):
            f.writelines(json.dumps(r) + "\n" for r in x); f.flush(); L += x
    print("%s selesai, %.0f s" % (os.path.basename(path), time.time() - t0), flush=True)
    return sorted(L, key=lambda r: r["seed"])


def nilai(L, v, m, k):
    return np.array([r[k] for r in L if r["pelacak"] == v and r["metode"] == m])


def pilih(D):
    """Pilih T: Kalman terkecil, T terpendek dalam 1 SE."""
    x = {T: (nilai(L, "bot", "grid_kalman_rt", "rms") + nilai(L, "bot", "grid_kalman_offline", "rms")) / 2 for T, L in D.items()}
    k = {T: (v.mean(), v.std(ddof=1) / np.sqrt(len(v))) for T, v in x.items()}
    b = min(k, key=lambda T: k[T][0])
    return min(T for T in k if k[T][0] <= sum(k[b])), k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=B.I.DATA_ACUAN); ap.add_argument("--proses", type=int, default=4); a = ap.parse_args()
    folder = os.path.abspath(os.path.expanduser(a.folder)); out = os.path.join(folder, "uji_lengkap"); os.makedirs(out, exist_ok=True)
    with Pool(a.proses, initializer=B.siapkan, initargs=(folder,)) as p:
        R, D = {}, {}
        for T in PRM.SWEEP_T:
            R[T] = round(float(np.median([x["mad2"] for x in p.map(KR.satu, [(s, T) for s in PRM.SEED_KALIBRASI])])), 4)
            print("T %g s, R %.4f" % (T, R[T]), flush=True)
            D[T] = jalankan(p, PRM.SEED_KALIBRASI, T, R[T], os.path.join(out, "sweep_T%g.jsonl" % T), ["bot"])
        Tb, k = pilih(D)
        A = jalankan(p, PRM.SEED_UJI, Tb, R[Tb], os.path.join(out, "uji_akhir_T%g.jsonl" % Tb), list(PELACAK))
    o = ["# Uji lengkap pada rekaman %s\n" % os.path.basename(folder), "T terpilih = %g s, R = %.4f m^2\n" % (Tb, R[Tb]),
         "## Sweep T, 10 calibration seeds\n", "| | " + " | ".join("%g s" % T for T in D) + " |", "|" + " --- |" * (len(D) + 1),
         "| R (m^2) | " + " | ".join("%.4f" % R[T] for T in D) + " |"]
    o += ["| Residual %s | " % n + " | ".join("%.3f" % nilai(D[T], "bot", m, "rms").mean() for T in D) + " |" for m, n in PRM.METODE.items()]
    o += ["| Rata-rata Kalman ± 1 SE | " + " | ".join("%.3f ± %.3f" % k[T] for T in D) + " |"]
    for kk, nm in (("R", "Recall"), ("P", "Precision")):
        o += ["| %s BoT-SORT, %s | " % (nm, n) + " | ".join("%.3f" % nilai(D[T], "bot", m, kk).mean() for T in D) + " |" for m, n in PRM.METODE.items()]
    o += ["\n## Uji akhir, %d test seeds (rata-rata ± SD)\n" % len(PRM.SEED_UJI),
          "| Metode | Residual (m) | " + " | ".join("%s %s" % (x, n) for n in PELACAK.values() for x in ("Recall", "Precision")) + " |", "|" + " --- |" * (2 + 2 * len(PELACAK))]
    for m, n in PRM.METODE.items():
        x = [nilai(A, "bot", m, "rms")] + [nilai(A, v, m, q) for v in PELACAK for q in ("R", "P")]
        o.append("| %s | " % n + " | ".join("%.3f ± %.3f" % (q.mean(), q.std(ddof=1)) for q in x) + " |")
    teks = "\n".join(o) + "\n"
    with open(os.path.join(out, "RINGKASAN.md"), "w", encoding="utf-8") as f:
        f.write(teks)
    print(teks)


if __name__ == "__main__":
    main()
