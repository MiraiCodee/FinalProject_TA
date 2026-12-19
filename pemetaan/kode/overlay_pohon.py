#!/usr/bin/python3
import csv, glob, math, os, sys
import numpy as np
import cv2

_PEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # folder pemetaan/
_DATA = os.path.join(_PEM, "data")

FX = FY = 320.0 / math.tan(1.0)      # HFOV 2.0 rad, 640x480
CX, CY = 320.0, 240.0
BOUND = (-8.0, 50.0 * int(__import__("os").environ.get("AREA_SECTORS", "1")) + 8.0)


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def quat_to_R(x, y, z, w):
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def rpy_to_R(r, p, y):
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


R_SENSOR = rpy_to_R(-1.57, -1.57, 0.0)


def cam_pose(row, extra_pitch_deg=0.0):
    f = lambda k: float(row[k])
    Ri = quat_to_R(f("iris_qx"), f("iris_qy"), f("iris_qz"), f("iris_qw"))
    pi = np.array([f("iris_x"), f("iris_y"), f("iris_z")])
    Rg = quat_to_R(f("gimbal_qx"), f("gimbal_qy"), f("gimbal_qz"), f("gimbal_qw"))
    pg = np.array([f("gimbal_x"), f("gimbal_y"), f("gimbal_z")])
    R = Ri @ Rg @ R_SENSOR
    C = pi + Ri @ pg
    if extra_pitch_deg:
        a = math.radians(extra_pitch_deg)
        Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        R = R @ Ry
    return R, C


def project(P, R, C):
    Pc = (np.asarray(P, float) - C) @ R
    x = Pc[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = CX - FX * Pc[:, 1] / x
        v = CY - FY * Pc[:, 2] / x
    return u, v, x


def find_csv(name):
    for pat in (os.path.join(_DATA, "%s"), os.path.join(_DATA, "**", "%s")):
        hits = sorted(glob.glob(os.path.expanduser(pat % name), recursive=True))
        hits = [h for h in hits if "/sesi_" not in h and "backup" not in h and "/data_" not in h]
        if hits:
            return hits[0]
    sys.exit("Tidak menemukan " + name)


def load_sector(path):
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            x, y = float(r["x"]), float(r["y"])
            if BOUND[0] <= x <= BOUND[1] and BOUND[0] <= y <= BOUND[1]:
                out.append(r)
    return out


def main():
    base = os.path.join(_PEM, "hasil")
    sesi = arg("--sesi", "")
    if not sesi:
        sesi = sorted(glob.glob(base + "/sesi_*"))[-1]
    step = arg("--setiap", 150)
    extra_pitch = arg("--pitch", 0.0)
    dz = arg("--dz", 0.0)
    rows = list(csv.DictReader(open(os.path.join(sesi, "frames.csv"))))

    tpath, fpath = find_csv("tree_ground_truth.csv"), find_csv("ground_truth.csv")
    print("pohon :", tpath)
    print("buah  :", fpath)
    trees = [t for t in csv.DictReader(open(tpath))
             if int(float(t["sector_x"])) < int(__import__("os").environ.get("AREA_SECTORS", "1")) and int(float(t["sector_y"])) < int(__import__("os").environ.get("AREA_SECTORS", "1"))]
    ids = {int(float(t["tree_id"])) for t in trees}
    fruits = [r for r in csv.DictReader(open(fpath)) if int(float(r["tree_id"])) in ids]
    print("sektor 0: %d pohon, %d buah" % (len(trees), len(fruits)))

    TP = np.array([[float(t["x"]), float(t["y"]), 0.0] for t in trees])
    TLAB = ["T%06d" % int(t["tree_id"]) for t in trees]
    FP = np.array([[float(r["x"]), float(r["y"]), float(r["z"]) + dz] for r in fruits])
    def is_ripe(v):
        s = str(v).strip().lower()
        return 1 if (s in ("1", "ripe") or ("siap" in s and "tidak" not in s)) else 0
    FC = [is_ripe(r["class"]) for r in fruits]

    out = os.path.join(sesi, "overlay")
    os.makedirs(out, exist_ok=True)
    n = 0
    for i in range(0, len(rows), step):
        r = rows[i]
        R, C = cam_pose(r, extra_pitch)
        img = cv2.imread(os.path.join(sesi, "frames", r["file"]))
        if img is None:
            continue
        u, v, d = project(FP, R, C)
        vis_f = 0
        for k in range(len(FP)):
            if d[k] > 0.3 and 0 <= u[k] < 640 and 0 <= v[k] < 480:
                col = (0, 255, 0) if FC[k] == 1 else (0, 255, 255)
                cv2.circle(img, (int(u[k]), int(v[k])), max(2, int(round(0.15 * FX / d[k]))), col, 1)
                vis_f += 1
        u, v, d = project(TP, R, C)
        for k in range(len(TP)):
            if d[k] > 0.3 and 0 <= u[k] < 640 and 0 <= v[k] < 480:
                cv2.drawMarker(img, (int(u[k]), int(v[k])), (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
                if d[k] < 12:
                    cv2.putText(img, TLAB[k], (int(u[k]) + 4, int(v[k]) - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        cv2.putText(img, "frame %s  buah terlihat %d" % (r["frame_idx"], vis_f), (6, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(out, "ov_" + r["file"][2:]), img)
        n += 1
    print("Selesai: %d gambar overlay di %s" % (n, out))


if __name__ == "__main__":
    main()
