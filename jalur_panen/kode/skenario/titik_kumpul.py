"""Titik kumpul terdekat. Fungsi sim.harvest.simulate dibungkus saat runtime.

Latar belakang:
  - sim/harvest.py:207 (S0) dan :212 (S1) memanggil collection_point(...) SATU kali per pemanen; fungsi itu
    diganti _patch.collection_point_8 (skenario/_patch.py) yang memilih 1 dari 8 titik blok
    terdekat ke pohon pertama ancak (S0) atau ke rata-rata pohon target (S1).
  - sim/harvest.py:249 mengisi cps = [titik_itu] * jumlah_stop, sehingga setiap bongkar di
    sim/harvest.py:164-165 (keranjang penuh) dan :173-175 (setor terakhir) selalu ke titik yang sama,
    walaupun posisi pemanen saat itu lebih dekat ke titik lain.

Perbaikan: sim.harvest.simulate dibungkus. Sebelum simulasi asli berjalan, cps[i] diganti dengan titik
terdekat (dari 8 titik blok, _patch.block_points) ke posisi pemanen saat bongkar di stop i. Posisi itu adalah
titik lorong W[stops[i]]: di simulate() pemanen bergerak ke W[s] (move, :142), belok ke pohon matang lalu kembali
ke lorong tanpa mengubah (px, py) (:146-161), lalu bongkar dari (px, py) = W[s] (:164-165). Setor terakhir
memakai cps[-1] (:173), yaitu titik terdekat dari W[stop terakhir] = posisi terakhir pemanen.
Jarak, keputusan naik motor (ride_threshold_m = 73 m), naik/turun dan kecepatan motor tetap dihitung oleh
simulate() asli ke titik baru itu. Berlaku untuk S0 dan S1, dan ikut di _work_sharing (memanggil nama modul).
Titik awal hari (start_cp) dan depot TSP S1 tidak diubah (tetap dari _patch.collection_point_8).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent   # skenario/
ROOT = HERE.parent                       # kode/
for p in (HERE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _patch  # noqa: E402
import sim.harvest  # noqa: E402

_orig_simulate = getattr(sim.harvest.simulate, "__wrapped__", sim.harvest.simulate)
_CP = {}


def titik_blok(block):
    key = (block.day, block.x0, block.y0)
    if key not in _CP:
        _CP[key] = np.asarray(_patch.block_points(block), float)
    return _CP[key]


def titik_terdekat(block, xy):
    """Indeks dan koordinat titik terdekat (dari 8) untuk tiap baris xy (n x 2)."""
    C = titik_blok(block)
    xy = np.asarray(xy, float).reshape(-1, 2)
    k = np.argmin(np.hypot(xy[:, 0, None] - C[None, :, 0], xy[:, 1, None] - C[None, :, 1]), axis=1)
    return k, C[k]


def simulate_titik_terdekat(ctx, stops, cps, start_cp, f, keep_path=False, keep_timeline=False):
    if len(stops):
        _, C = titik_terdekat(ctx.block, ctx.W[np.asarray(stops, int)])
        cps = [(float(x), float(y)) for x, y in C]
    return _orig_simulate(ctx, stops, cps, start_cp, f, keep_path=keep_path, keep_timeline=keep_timeline)


simulate_titik_terdekat.__wrapped__ = _orig_simulate


def install():
    sim.harvest.simulate = simulate_titik_terdekat   # evaluate() dan _work_sharing() memanggil nama modul ini


install()
