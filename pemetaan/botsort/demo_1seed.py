"""Demo 1 seed, 5 metode, pelacak BoT-SORT.
Pakai: python demo_1seed.py [--seed 1000]"""
import os, json, argparse, time
import bandingkan as B
I, PRM = B.I, B.PRM
ACUAN = os.path.join(I.PEMETAAN, "acuan")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1000); a = ap.parse_args()
    t0 = time.time()
    B.siapkan(I.DATA_ACUAN)
    R = I.baca_R(ACUAN)
    print("seed %d | T %g s | R %.4f m2 | BoT-SORT" % (a.seed, PRM.RANGE_TIME, R), flush=True)

    # koreksi + evaluasi
    e, rows = I.galat(a.seed); h, C, _ = I.koreksi(e, rows, R, I.setelan())
    B.pasang("bot")
    hasil = {m: I.evaluasi(e, rows, c) for m, c in C.items()}

    # acuan uji akhir
    acuan = {r["metode"]: r for r in map(json.loads, open(os.path.join(ACUAN, "semua_T10.jsonl")))
             if r["seed"] == a.seed and r["pelacak"] == "bot"}
    print("\n%-45s %8s %6s %6s %8s" % ("metode", "RMS (m)", "P", "R", "acuan"))
    for m, r in hasil.items():
        c = acuan.get(m)
        print("%-45s %8.3f %6.3f %6.3f %8s" % (PRM.METODE[m], r["rms"], r["P"], r["R"], "%.3f" % c["rms"] if c else "-"))
    print("\n%.0f s" % (time.time() - t0))
