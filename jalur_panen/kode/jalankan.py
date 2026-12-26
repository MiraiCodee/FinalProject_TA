"""Satu run panen S0 vs S1 untuk rotasi T hari dan satu seed.
Pakai: python jalankan.py --T 9 --seed 144"""
import argparse
import sys
from pathlib import Path

KODE = Path(__file__).resolve().parent
sys.path.insert(0, str(KODE / "skenario"))
sys.path.insert(0, str(KODE))

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", default=None)
a, rest = ap.parse_known_args()

import titik_kumpul  # noqa: F401,E402
import run_final  # noqa: E402

out = a.out or str(KODE.parent / "hasil" / f"T{a.T}_seed{a.seed}")
sys.argv = ["run_final.py", "--T", str(a.T), "--seed", str(a.seed), "--grid", "jalur",
            "--config", str(KODE / "config.yaml"), "--out", out, "--cepat", "--tanpa-laporan-akhir",
            "harvest.check_s=6", "s1_drone.fixed_units=null"] + rest
run_final.main()
