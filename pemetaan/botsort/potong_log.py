#!/usr/bin/env python3
"""Buang frame sebelum lepas landas - 4,5 s.
Pakai: python potong_log.py FOLDER_REKAMAN"""
import json, os, sys

src = os.path.abspath(sys.argv[1]); dst = sys.argv[2] if len(sys.argv) > 2 else src + "_potong"
nama = [n for n in ("log_lengkap.jsonl", "log_live.jsonl") if os.path.isfile(os.path.join(src, n))]
if not nama:
    sys.exit("GAGAL: tidak ada log di " + src)
os.makedirs(dst)                       # stop jika folder sudah ada
for n in nama:
    baris = open(os.path.join(src, n)).read().splitlines(True)
    if baris and not baris[-1].endswith("\n"):
        baris.pop()                    # baris terakhir terpotong
    recs = [json.loads(b) for b in baris]
    z0 = recs[0]["row"]["iris_z"]
    t0 = next((r["t"] for r in recs if r["row"]["iris_z"] > z0 + 0.5), None)
    if t0 is None:
        sys.exit("GAGAL: drone tidak pernah lepas landas di " + n)
    sisa = [b for b, r in zip(baris, recs) if r["t"] >= t0 - 4.5 - 1e-6]
    open(os.path.join(dst, n), "w").writelines(sisa)
    print("%s: lepas landas t %.1f s, sisa %d dari %d frame" % (n, t0, len(sisa), len(baris)))
