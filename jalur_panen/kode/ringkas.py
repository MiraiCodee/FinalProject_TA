"""Ringkasan hasil jalankan.py: jumlah pemanen, km motor, biaya per bulan, dan hemat bersih tahun 1 (S0 - S1).
Biaya tahun 1: S0 = 12 x (upah pemanen + bensin motor);
               S1 = 12 x (upah pemanen + bensin + upah pilot + Google Colab Pro + drone pengganti per bulan) + drone aktif + drone cadangan.
Pakai: python ringkas.py [FOLDER_HASIL]   (bawaan ../hasil, berisi T{T}_seed{s}/)  -> ringkasan_per_run.csv, ringkasan_per_T.csv"""
import sys
from pathlib import Path
import pandas as pd
import yaml

BASE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "hasil"
BULANAN = ["upah pemanen", "bensin motor pemanen", "upah pilot", "Google Colab Pro", "pembelian drone pengganti"]
SEKALI = ["drone aktif", "drone cadangan"]


def tahun1(rc, sk):
    r = rc[rc.skenario == sk]
    return sum(12 * r[r.pos.str.startswith(k)].rupiah.sum() for k in BULANAN) + sum(r[r.pos.str.startswith(k)].rupiah.sum() for k in SEKALI)


def baris(run):
    cfg = yaml.safe_load(open(run / "config_dipakai.yaml")); e = cfg["economics"]
    h = pd.read_csv(run / "tabel/hasil_harian.csv"); h = h[pd.to_numeric(h.hari, errors="coerce").notna()].apply(pd.to_numeric, errors="coerce")
    rb = pd.read_csv(run / "tabel/ringkasan_biaya.csv")
    rb = rb[(rb.lensa == e["main_lens"]) & (rb.hari_tanpa_survei == e["main_weather_case"])].set_index("skenario")
    rc = pd.read_csv(run / "tabel/rincian_biaya_utama.csv")
    T, seed = run.name.split("_seed"); r = dict(T=int(T[1:]), seed=int(seed), drone=int(h.s1_drone.max()))
    for sk, i in (("S0", 0), ("S1", 1)):
        r.update({f"N_{sk}": h[f"N{i}"].mean(), f"km_motor_{sk}": h[f"motor_km{i}"].mean(),
                  f"biaya_bulan_juta_{sk}": rb.loc[sk, "biaya_bulan"] / 1e6, f"biaya_tahun1_juta_{sk}": tahun1(rc, sk) / 1e6})
    r["hemat_bulan_juta"] = r["biaya_bulan_juta_S0"] - r["biaya_bulan_juta_S1"]
    r["hemat_tahun1_juta"] = r["biaya_tahun1_juta_S0"] - r["biaya_tahun1_juta_S1"]
    return r


runs = sorted(p for p in BASE.glob("T*_seed*") if (p / "tabel/hasil_harian.csv").exists())
df = pd.DataFrame([baris(p) for p in runs]).sort_values(["T", "seed"])
df.to_csv(BASE / "ringkasan_per_run.csv", index=False)
num = [c for c in df.columns if c not in ("T", "seed")]
g = df.groupby("T")[num]; A = g.mean().add_suffix("_rata").join(g.std(ddof=1).add_suffix("_sd")).reset_index()
A.to_csv(BASE / "ringkasan_per_T.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(2).to_string(index=False))
print("\nS1 lebih murah dari S0 di %d/%d run." % (int((df.hemat_bulan_juta > 0).sum()), len(df)))
