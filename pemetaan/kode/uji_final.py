"""Uji akhir: 5 metode x test seeds (config.SEED_UJI) dengan range time dan R final.
Pakai: python uji_final.py [--proses 10]   (butuh ../hasil/R_final.txt dari kalibrasi_R.py)  -> ../hasil/semua.jsonl"""
import os, sys, json, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as PRM, koreksi as I


def satu_seed(args):
    seed, R, T = args
    e, rows = I.galat(seed); h, C, n_ulang = I.koreksi(e, rows, R, I.setelan(T))
    return [dict(metode=v, seed=seed, T=T, n_range_time=len(h), n_cari_ulang=n_ulang, **I.evaluasi(e, rows, c)) for v, c in C.items()]


def jalankan(seeds, R, T, file_out, proses=10):
    with Pool(proses) as p:
        hasil = p.map(satu_seed, [(s, R, T) for s in seeds])
    with open(file_out, "w") as f:
        for baris in hasil:
            for r in baris:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--proses", type=int, default=10); a = ap.parse_args()
    R = I.baca_R()
    jalankan(PRM.SEED_UJI, R, PRM.RANGE_TIME, os.path.join(I.HASIL, "semua.jsonl"), a.proses)
    print("selesai: hasil/semua.jsonl (%d seed x %d metode), R = %.4f, range time %g s" % (len(PRM.SEED_UJI), len(PRM.METODE), R, PRM.RANGE_TIME))
