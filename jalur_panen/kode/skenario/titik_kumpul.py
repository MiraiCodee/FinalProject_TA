"""Bongkar ke titik kumpul terdekat."""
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
    """Titik kumpul terdekat tiap xy."""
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
    sim.harvest.simulate = simulate_titik_terdekat   # dipanggil evaluate() dan _work_sharing()


install()
