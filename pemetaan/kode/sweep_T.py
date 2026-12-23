"""Sweep range time T di calibration seeds; R dikalibrasi ulang untuk tiap T; 5 metode.
Aturan pilih T: rata-rata (per seed) residual Grid + Kalman real-time dan offline terkecil;
jika beberapa T berada dalam 1 SE dari yang terkecil, dipilih T terpendek.
Pakai: python sweep_T.py   -> ../hasil/sweep_T/ (R_T*.txt, sweep_T*.jsonl, RINGKASAN_SWEEP_T.txt)"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as PRM, koreksi as I, kalibrasi_R as KR, uji_final as UF


def ringkas(folder):
    Ts, D = [], {}
    for T in PRM.SWEEP_T:
        f = os.path.join(folder, "sweep_T%g.jsonl" % T)
        if os.path.exists(f):
            Ts.append(T); D[T] = [json.loads(l) for l in open(f)]
    m = lambda T, v, k: np.mean([r[k] for r in D[T] if r["metode"] == v])

    def krit(T):
        by = {}
        for r in D[T]:
            if r["metode"] in ("grid_kalman_rt", "grid_kalman_offline"):
                by.setdefault(r["seed"], []).append(r["rms"])
        x = np.array([np.mean(v) for v in by.values()]); return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    L = ["SWEEP RANGE TIME T: %d calibration seeds." % len(PRM.SEED_KALIBRASI), "",
         "%-46s" % "T (s)" + "".join("%9g" % T for T in Ts)]
    for k, nm in (("rms", "RESIDUAL ERROR (m)"), ("R", "RECALL"), ("P", "PRECISION")):
        L += ["", nm] + ["%-46s" % n + "".join("%9.3f" % m(T, v, k) for T in Ts) for v, n in PRM.METODE.items()]
    L += ["", "%-46s" % "rata-rata Kalman RT dan offline (m)" + "".join("%9.3f" % krit(T)[0] for T in Ts),
          "%-46s" % "1 SE (m)" + "".join("%9.3f" % krit(T)[1] for T in Ts)]
    Tb = min(Ts, key=lambda T: krit(T)[0]); seri = [T for T in Ts if krit(T)[0] <= krit(Tb)[0] + krit(Tb)[1]]
    L.append("terkecil T = %g s; dalam 1 SE: %s; T terpilih = %g s" % (Tb, ", ".join("%g" % T for T in seri), min(seri)))
    open(os.path.join(folder, "RINGKASAN_SWEEP_T.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    out = os.path.join(I.HASIL, "sweep_T"); os.makedirs(out, exist_ok=True)
    for T in PRM.SWEEP_T:
        R = KR.kalibrasi(T, out, "_T%g" % T); open(os.path.join(out, "R_T%g.txt" % T), "w").write("%.4f\n" % R)
        UF.jalankan(PRM.SEED_KALIBRASI, R, T, os.path.join(out, "sweep_T%g.jsonl" % T)); print("T %g s selesai, R %.4f" % (T, R), flush=True)
    ringkas(out)
