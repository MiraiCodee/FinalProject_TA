"""Rute UAV untuk area N x N sektor (default 2 x 2 = 100 x 100 m).

Memakai konstanta dasar dari route_sector0.py (SPAWN, ALT, ROW, OUT, DATA, ...).
Dipakai skrip misi lewat variabel lingkungan:  ROUTE_MODULE=route_area AREA_SECTORS=2
Pakai: python route_area.py info | validate | plot
"""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_sector0 import *  # noqa: F401,F403  (SPAWN, ALT, ROW, OUT, DATA, unit, perpendicular, ...)
import route_sector0 as _base

N_SECT = int(os.environ.get("AREA_SECTORS", "2"))
SIZE = N_SECT * _base.SECTOR_SIZE                      # sisi area (m)
SECTOR_SIZE = SIZE                                     # dibaca skrip lain sebagai "sisi area"
N_ROWS = int(math.floor(SIZE / _base.ROW)) + 1         # baris pohon 0 .. N_ROWS-1
N_LANES = (N_ROWS + 1) // 2                            # tiap lorong menutup 2 baris
X_OUT_EAST, X_OUT_WEST = SIZE + 5.0, -5.0              # putar balik di luar tanah
X_LAND_EAST, X_LAND_WEST = SIZE - 9.5, 4.5             # ujung lorong terakhir (di dalam tanah)
LIMIT_MIN, LIMIT_MAX = -8.0, SIZE + 8.0                # batas aman UAV
TOL_AREA_DEG = 3.0                                     # toleransi tegak lurus tandan vs rute


def build_route():
    """Mengembalikan (pts, seg). seg[i] = 'lane' atau 'transit' untuk segmen pts[i] -> pts[i+1]."""
    row = _base.ROW
    pts, seg = [(_base.SPAWN[0], row * 0.5)], []
    east = True
    for k in range(N_LANES):
        last = (k == N_LANES - 1)
        y_lane = row * (2 * k + 0.5)
        if last:
            x_end = X_LAND_EAST if east else X_LAND_WEST
        else:
            x_end = X_OUT_EAST if east else X_OUT_WEST
        pts.append((x_end, y_lane))
        seg.append("lane")
        if last:
            if y_lane > SIZE - 1.0:
                pts.append((x_end, SIZE - 1.0))          # titik mendarat di atas tanah
                seg.append("transit")
            break
        pts.append((x_end, row * (2 * k + 2.5)))           # putar balik di luar tanah
        seg.append("transit")
        east = not east
    return pts, seg


def route_dir(pts, i):
    v = np.array([pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]], dtype=float)
    return v / np.linalg.norm(v)


def load_area():
    """Pohon dan buah di dalam area N x N sektor."""
    trees = {}
    with open(f"{_base.DATA}/tree_ground_truth.csv") as f:
        for r in csv.DictReader(f):
            if int(float(r["sector_x"])) < N_SECT and int(float(r["sector_y"])) < N_SECT:
                trees[r["tree_id"]] = (float(r["x"]), float(r["y"]), int(float(r["ripe_fruits"])))
    fruits = {tid: [] for tid in trees}
    with open(f"{_base.DATA}/ground_truth.csv") as f:
        for r in csv.DictReader(f):
            lst = fruits.get(r["tree_id"])
            if lst is not None:
                lst.append((float(r["x"]), float(r["y"]), r["class"]))
    return trees, fruits


def _axis(fruit_list):
    p = np.array([(x, y) for x, y, _ in fruit_list])
    p = p - p.mean(axis=0)
    w, v = np.linalg.eigh(np.cov(p.T))
    return v[:, np.argmax(w)]


def _angle(d, a):
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(d, a))))))


def validate_geometry(verbose=True):
    """Sumbu lebar tandan (dari posisi buah) harus tegak lurus arah semua lorong."""
    pts, seg = build_route()
    lanes = [route_dir(pts, i) for i, s in enumerate(seg) if s == "lane"]
    trees, fruits = load_area()
    axes = [_axis(f) for f in fruits.values() if len(f) >= 3]
    if not axes:
        print("Tidak ada data tandan di area ini. Jalankan generator dulu.")
        return False
    angles = [_angle(d, a) for d in lanes for a in axes]
    a_min, a_max = min(angles), max(angles)
    ok = a_min >= 90.0 - TOL_AREA_DEG
    if verbose:
        line = "=" * 40
        print(line)
        print(f"GEOMETRY VALIDATION (area {N_SECT}x{N_SECT} sektor = {SIZE:.0f} x {SIZE:.0f} m)")
        print(line)
        print(f"Tandan diuji        : {len(axes)}, lorong: {len(lanes)}")
        print(f"Angle min / max     : {a_min:.2f}° / {a_max:.2f}°  (toleransi {TOL_AREA_DEG}°)")
        print(f"Status              : {'PASS' if ok else 'FAIL'}")
        print(line)
    return ok


def info(speed=2.0):
    pts, seg = build_route()
    length = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                 for i in range(len(pts) - 1))
    print(f"Area {SIZE:.0f} x {SIZE:.0f} m, baris pohon {N_ROWS}, lorong {N_LANES}")
    for i, p in enumerate(pts):
        print(f"  {i:2d} ({p[0]:6.1f}, {p[1]:6.1f}) {'takeoff' if i == 0 else seg[i - 1]}")
    print(f"Item misi ArduPilot : {len(pts) + 1}  (home, takeoff, {len(pts) - 2} waypoint, land)")
    print(f"Panjang rute        : {length:.0f} m")
    print(f"Durasi pada {speed:.1f} m/s : {length / speed / 60:.1f} menit waktu simulasi")
    try:
        trees, fruits = load_area()
        ripe_trees = sum(1 for t in trees.values() if t[2] > 0)
        n_fr = sum(len(v) for v in fruits.values())
        print(f"Pohon di area       : {len(trees)}, pohon bermatang: {ripe_trees}, buah: {n_fr}")
    except Exception as e:
        print("Data pohon belum bisa dibaca:", e)


def plot_sector(path=None, actual=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts, seg = build_route()
    trees, fruits = load_area()
    os.makedirs(_base.OUT, exist_ok=True)
    path = path or f"{_base.OUT}/area_{N_SECT}x{N_SECT}_geometry.png"

    fig, ax = plt.subplots(figsize=(11, 11))
    ax.add_patch(plt.Rectangle((0, 0), SIZE, SIZE, fill=False, lw=2, ec="black"))
    for k in range(1, N_SECT):
        ax.axvline(k * _base.SECTOR_SIZE, color="gray", lw=0.6, ls=":")
        ax.axhline(k * _base.SECTOR_SIZE, color="gray", lw=0.6, ls=":")
    for tid, (x, y, nr) in trees.items():
        ax.plot(x, y, "o", color="saddlebrown", ms=4)
        for fx, fy, c in fruits[tid]:
            if c == "Siap Panen":
                ax.plot(fx, fy, ".", color="red", ms=6)
    for i, s in enumerate(seg):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="green" if s == "lane" else "orange",
                                    lw=1.6, linestyle="-" if s == "lane" else "--",
                                    mutation_scale=14))
    for i, (x, y) in enumerate(pts):
        ax.plot(x, y, "s", color="black", ms=4)
        ax.text(x + 0.8, y + 0.8, f"WP{i}", fontsize=8, weight="bold")
    if actual is not None:
        ax.plot(actual[0], actual[1], color="magenta", lw=1.2)
        ax.plot([], [], color="magenta", label="trajectory aktual")
    ax.plot([], [], "o", color="saddlebrown", label="pohon")
    ax.plot([], [], ".", color="red", label="buah matang")
    ax.plot([], [], color="green", lw=2, label="rute UAV (lorong)")
    ax.plot([], [], color="orange", lw=2, ls="--", label="rute UAV (pindah lorong)")
    ax.set_xlim(-10, SIZE + 12)
    ax.set_ylim(-6, SIZE + 6)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x / timur (m)")
    ax.set_ylabel("y / utara (m)")
    ax.set_title(f"Area {N_SECT}x{N_SECT} sektor: rute UAV dan pohon bermatang")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Plot disimpan:", path)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "info"
    if cmd == "info":
        info()
        sys.exit(0)
    ok = validate_geometry()
    if cmd == "plot":
        plot_sector()
    sys.exit(0 if ok else 1)
