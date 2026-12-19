"""Sumber tunggal: rute UAV (waypoint), arah tandan, validasi geometri, plot sektor 0.
Urutan: waypoint -> arah rute -> putar 90 derajat -> arah tandan.
Pakai: python route_sector0.py validate | plot
"""
import csv
import math
import os
import sys

import numpy as np

_PEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # folder pemetaan/
DATA = os.path.join(_PEM, "data")
OUT = os.path.join(_PEM, "hasil")

TREE_SPACING = 9.0
ROW = TREE_SPACING * math.sqrt(3.0) / 2.0     # 7.794 m, sama dengan generator
SECTOR_SIZE = 50.0
SPAWN = (-7.0, ROW / 2.0)                      # posisi awal Iris di world
N_LANES = 4   # tiap lorong menutup 2 baris; 4 lorong = 7 baris sektor 0 (maksimum 4)
LIMIT_MIN, LIMIT_MAX = -8.0, 58.0   # batas aman UAV (termasuk area putar balik di luar tanah)
X_EAST, X_WEST = 45.0, 9.0                     # ujung lorong = celah baris ganjil
X_GAP_EVEN_EAST, X_GAP_EVEN_WEST = 40.5, 4.5   # celah baris genap
X_OUT_EAST, X_OUT_WEST = 55.0, -5.0      # putar balik di luar sektor
X_LAND_EAST, X_LAND_WEST = 40.5, 4.5    # ujung lorong terakhir (di dalam tanah)
ALT = 5.0
TOL_DEG = 1.0               # spesifikasi: 89 sampai 91 derajat (dipakai untuk yaw SDF)
TOL_TREE_DEG = 3.0          # toleransi estimasi per tandan dari posisi buah (jitter ±0,025 m)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def perpendicular(d):
    return np.array([-d[1], d[0]])


def build_route():
    """Tiap lorong menutup 2 baris pohon (kamera lurus melihat kiri dan kanan).
    Putar balik dilakukan di luar sektor (x = -5 dan x = 55), jadi di dalam kebun hanya ada
    garis lurus lorong. Lorong terakhir berhenti di dalam tanah lalu mendarat
    (kalau lorong terakhir di luar tanah, y > 49, turun dulu ke y = 49)."""
    pts, seg = [(SPAWN[0], ROW * 0.5)], []
    east = True
    for k in range(N_LANES):
        last = (k == N_LANES - 1)
        y_lane = ROW * (2 * k + 0.5)
        if last:
            x_end = X_LAND_EAST if east else X_LAND_WEST
        else:
            x_end = X_OUT_EAST if east else X_OUT_WEST
        pts.append((x_end, y_lane))
        seg.append("lane")
        if last:
            if y_lane > SECTOR_SIZE - 1.0:
                pts.append((x_end, SECTOR_SIZE - 1.0))   # titik mendarat di atas tanah
                seg.append("transit")
            break
        pts.append((x_end, ROW * (2 * k + 2.5)))          # putar balik di luar sektor
        seg.append("transit")
        east = not east
    return pts, seg


def route_dir(pts, i):
    return unit((pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))


def bunch_yaw_rad():
    """Yaw tandan: sumbu lebar tandan = arah rute lorong pertama diputar +90 derajat."""
    pts, seg = build_route()
    d = route_dir(pts, seg.index("lane"))
    b = perpendicular(d)
    return math.atan2(b[1], b[0])


def load_sector0():
    trees = {}
    with open(f"{DATA}/tree_ground_truth.csv") as f:
        for r in csv.DictReader(f):
            if r["sector_x"] == "0" and r["sector_y"] == "0":
                trees[r["tree_id"]] = (float(r["x"]), float(r["y"]))
    fruits = {tid: [] for tid in trees}
    with open(f"{DATA}/ground_truth.csv") as f:
        for r in csv.DictReader(f):
            if r["tree_id"] in fruits:
                fruits[r["tree_id"]].append((float(r["x"]), float(r["y"]), r["class"]))
    return trees, fruits


def bunch_axis(fruit_list):
    """Sumbu lebar tandan dari POSISI BUAH (sumbu utama sebaran xy), bukan dari angka yaw."""
    p = np.array([(x, y) for x, y, _ in fruit_list])
    p = p - p.mean(axis=0)
    w, v = np.linalg.eigh(np.cov(p.T))
    return v[:, np.argmax(w)]


def validate_geometry(verbose=True):
    import re
    pts, seg = build_route()
    lanes = [(i, route_dir(pts, i)) for i, s in enumerate(seg) if s == "lane"]
    d0 = lanes[0][1]

    def ang(d, a):
        return math.degrees(math.acos(min(1.0, abs(float(np.dot(d, a))))))

    # (1) Geometri sebenarnya di SDF: yaw yang dipakai tiap buah di Gazebo
    sdf_path = os.path.join(_PEM, "simulasi", "gazebo", "sectors", "S_000_000.sdf")   # dibuat oleh generate_farm_v2.py
    if not os.path.exists(sdf_path):
        print("S_000_000.sdf tidak ada. Jalankan generator dulu.")
        return False
    txt = open(sdf_path).read()
    pat = r"<uri>model://palm_fruit(?:_unripe)?</uri>\s*<name>[^<]*</name>\s*<pose>\S+ \S+ \S+ 0 0 (\S+)</pose>"
    yaws = [float(v) for v in re.findall(pat, txt)]
    if not yaws:
        print("Tidak ada buah di S_000_000.sdf. Jalankan generator dulu.")
        return False
    sdf_axes = [np.array([math.cos(y), math.sin(y)]) for y in yaws]
    sdf_angles = [ang(d, a) for _, d in lanes for a in sdf_axes]
    s_min, s_max = min(sdf_angles), max(sdf_angles)
    mean_axis = unit(np.mean([a if np.dot(a, sdf_axes[0]) >= 0 else -a for a in sdf_axes], axis=0))
    if np.dot(mean_axis, perpendicular(d0)) < 0:
        mean_axis = -mean_axis
    angle_ref = ang(d0, mean_axis)
    ok_sdf = abs(angle_ref - 90.0) <= TOL_DEG and s_min >= 90.0 - TOL_DEG

    # (2) Pemeriksaan silang dari posisi buah di CSV (sumbu utama sebaran xy per pohon)
    trees, fruits = load_sector0()
    axes = [bunch_axis(f) for f in fruits.values() if len(f) >= 3]
    p_angles = [ang(d, a) for _, d in lanes for a in axes]
    p_min = min(p_angles) if p_angles else 0.0
    ok_pos = bool(p_angles) and p_min >= 90.0 - TOL_TREE_DEG

    ok = ok_sdf and ok_pos
    if verbose:
        line = "=" * 40
        print(line)
        print("GEOMETRY VALIDATION")
        print(line)
        print(f"Buah diuji (SDF)    : {len(yaws)} buah, {len(lanes)} lorong")
        print(f"UAV route direction : [{d0[0]:6.3f}, {d0[1]:6.3f}]")
        print(f"Bunch direction     : [{mean_axis[0]:6.3f}, {mean_axis[1]:6.3f}]")
        print(f"Angle               : {angle_ref:.2f}°")
        print(f"Angle min / max SDF : {s_min:.2f}° / {s_max:.2f}°  (toleransi 89° sampai 91°)")
        print(f"Cek posisi buah     : {len(axes)} tandan, sudut min {p_min:.2f}°  (toleransi {TOL_TREE_DEG:.0f}° karena jitter ±0,025 m)")
        print(f"Status              : {'PASS' if ok else 'FAIL'}")
        print(line)
    return ok


def plot_sector(path=None, actual=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts, seg = build_route()
    trees, fruits = load_sector0()
    os.makedirs(OUT, exist_ok=True)
    path = path or f"{OUT}/sector0_geometry.png"

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.add_patch(plt.Rectangle((0, 0), SECTOR_SIZE, SECTOR_SIZE, fill=False, lw=2, ec="black"))
    for tid, (x, y) in trees.items():
        ax.plot(x, y, "o", color="saddlebrown", ms=7)
        fl = fruits[tid]
        for fx, fy, c in fl:
            ax.plot(fx, fy, ".", color="red" if c == "Siap Panen" else "gray", ms=5)
        if len(fl) >= 3:
            a = bunch_axis(fl)
            cx = float(np.mean([f[0] for f in fl]))
            cy = float(np.mean([f[1] for f in fl]))
            ax.annotate("", xy=(cx + 1.7 * a[0], cy + 1.7 * a[1]),
                        xytext=(cx - 1.7 * a[0], cy - 1.7 * a[1]),
                        arrowprops=dict(arrowstyle="<->", color="blue", lw=1.2))
    for i, s in enumerate(seg):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="green" if s == "lane" else "orange",
                                    lw=2, linestyle="-" if s == "lane" else "--",
                                    mutation_scale=18))
    for i, (x, y) in enumerate(pts):
        ax.plot(x, y, "s", color="black", ms=6)
        ax.text(x + 0.6, y + 0.8, f"WP{i}", fontsize=11, weight="bold")
    if actual is not None:
        ax.plot(actual[0], actual[1], color="magenta", lw=1.5)
        ax.plot([], [], color="magenta", label="trajectory aktual")
    ax.plot([], [], "o", color="saddlebrown", label="pohon")
    ax.plot([], [], ".", color="red", label="buah matang")
    ax.plot([], [], ".", color="gray", label="buah belum matang")
    ax.plot([], [], color="blue", label="arah tandan (sumbu lebar)")
    ax.plot([], [], color="green", lw=2, label="rute UAV (lorong)")
    ax.plot([], [], color="orange", lw=2, ls="--", label="rute UAV (pindah lorong)")
    ax.set_xlim(-9, SECTOR_SIZE + 9)
    ax.set_ylim(-5, SECTOR_SIZE + 9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x / timur (m)")
    ax.set_ylabel("y / utara (m)")
    ax.set_title("Sektor 0: rute UAV vs arah tandan")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Plot disimpan:", path)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    ok = validate_geometry()
    if cmd == "plot":
        plot_sector()
    sys.exit(0 if ok else 1)
