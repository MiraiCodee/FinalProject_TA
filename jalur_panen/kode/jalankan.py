"""Satu run simulasi panen S0 (manual) vs S1 (peta drone + rute NN + 2-opt) untuk rotasi T hari dan satu seed.

  python jalankan.py --T 9 --seed 144            -> ../hasil/T9_seed144/

Setelan yang dipakai:
  - config.yaml (harvest.check_s = 6 s untuk S0, recall = precision = 1, rute S1 = NN + 2-opt);
  - kebun dibagi T lajur (T kolom x 1 baris), satu lajur dipanen per hari;
  - pohon matang Bernoulli p(T) = 0,166 x T / 10 (skenario/_patch.py);
  - bongkar ke titik kumpul terdekat dari 8 titik per blok (skenario/titik_kumpul.py);
  - jumlah drone dihitung dari kebutuhan survei (s1_drone.fixed_units = null).
Seed yang dipakai di buku: 144, 2023, 2026, 2027, 5022; T = 7, 8, 9, 10."""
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

import titik_kumpul  # noqa: F401,E402  (memasang titik kumpul terdekat)
import run_final  # noqa: E402

out = a.out or str(KODE.parent / "hasil" / f"T{a.T}_seed{a.seed}")
sys.argv = ["run_final.py", "--T", str(a.T), "--seed", str(a.seed), "--grid", "jalur",
            "--config", str(KODE / "config.yaml"), "--out", out, "--cepat", "--tanpa-laporan-akhir",
            "harvest.check_s=6", "s1_drone.fixed_units=null"] + rest
run_final.main()
