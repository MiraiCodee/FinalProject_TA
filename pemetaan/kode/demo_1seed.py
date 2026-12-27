"""Demo cepat tanpa Gazebo: 1 seed, 5 metode.
Pakai: python demo_1seed.py [--seed 1000]"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as PRM, koreksi as I, uji_final as UF

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1000); a = ap.parse_args()
t0 = time.time()
ACUAN = os.path.join(I.PEMETAAN, "acuan")
R = I.baca_R() if os.path.exists(os.path.join(I.HASIL, PRM.FILE_R)) else I.baca_R(ACUAN)
print("seed %d | T %g s | R %.4f m2" % (a.seed, PRM.RANGE_TIME, R), flush=True)
hasil = UF.satu_seed((a.seed, R, PRM.RANGE_TIME))

os.makedirs(I.HASIL, exist_ok=True)
fout = os.path.join(I.HASIL, "demo_seed%d.jsonl" % a.seed)
with open(fout, "w") as f:
    for r in hasil:
        f.write(json.dumps(r) + "\n")

# bandingkan dengan hasil uji akhir T = 10 s
facuan = os.path.join(ACUAN, "semua_T10.jsonl")
acuan = {}
if os.path.exists(facuan):
    acuan = {r["metode"]: r for r in map(json.loads, open(facuan)) if r["seed"] == a.seed}

print("\n%-45s %8s %6s %6s %8s" % ("metode", "RMS (m)", "P", "R", "acuan"))
for r in hasil:
    c = acuan.get(r["metode"])
    print("%-45s %8.3f %6.3f %6.3f %8s" % (PRM.METODE[r["metode"]], r["rms"], r["P"], r["R"], "%.3f" % c["rms"] if c else "-"))
print("\n%.0f s, %s" % (time.time() - t0, fout))
