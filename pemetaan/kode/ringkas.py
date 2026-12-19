"""Ringkasan uji akhir dari ../hasil/semua.jsonl: rata-rata ± SD per metode dan jumlah seed menang.
Pakai: python ringkas.py   -> ../hasil/RINGKASAN_UJI.txt"""
import os, sys, json
import numpy as np
KODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, KODE)
import config as C
HASIL = os.path.join(os.path.dirname(KODE), "hasil")


def main():
    d = [json.loads(l) for l in open(os.path.join(HASIL, "semua.jsonl")) if l.strip()]
    by = {v: {r["seed"]: r for r in d if r["metode"] == v} for v in C.METODE}
    S = sorted(set.intersection(*[set(x) for x in by.values()]))
    ms = lambda v, k: "%.3f ± %.3f" % (np.mean([by[v][s][k] for s in S]), np.std([by[v][s][k] for s in S], ddof=1))
    L = ["UJI AKHIR: %d test seeds (%d-%d), range time %g s, R %s m^2." % (len(S), S[0], S[-1], C.RANGE_TIME, open(os.path.join(HASIL, C.FILE_R)).read().strip()),
         "Angka: rata-rata ± SD.", ""]
    for judul, vs in (("REAL-TIME", ["no_correction", "grid_rt", "grid_kalman_rt"]), ("OFFLINE", ["no_correction", "grid_offline", "grid_kalman_offline"])):
        L += ["== %s ==" % judul, "%-46s %18s %18s %18s" % ("metode", "residual error (m)", "recall", "precision")]
        L += ["%-46s %18s %18s %18s" % (C.METODE[v], ms(v, "rms"), ms(v, "R"), ms(v, "P")) for v in vs]
        L.append("")
    for p, q in (("grid_rt", "grid_kalman_rt"), ("grid_offline", "grid_kalman_offline"), ("no_correction", "grid_kalman_rt"), ("no_correction", "grid_kalman_offline")):
        x = np.array([by[p][s]["rms"] for s in S]); y = np.array([by[q][s]["rms"] for s in S])
        L.append("%s vs %s: selisih residual %+.3f m, %s lebih kecil di %d/%d seed"
                 % (C.METODE[q], C.METODE[p], (y - x).mean(), C.METODE[q], int((y < x).sum()), len(S)))
    open(os.path.join(HASIL, "RINGKASAN_UJI.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
