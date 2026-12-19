#!/usr/bin/python3
import csv, glob, math, os, shutil, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kode"))
from overlay_pohon import cam_pose, project, find_csv, FX, FY, CX, CY, arg

W_IMG, H_IMG = 640, 480
HALF_W, HALF_H = 0.20, 0.28
TRUNK_R, TRUNK_Z0, TRUNK_Z1 = 0.25, 0.0, 5.0
MIN_PX = 8
MIN_VIS = 0.6
MIN_FACE = 0.35
MIN_CLIP = 0.6
BLOCK = 100
VAL_EVERY = 5
MASKS = [(0, 0, 200, 100), (200, 0, 440, 15), (425, 0, 640, 100)]


def is_ripe(v):
    s = str(v).strip().lower()
    return 1 if (s in ("1", "ripe") or ("siap" in s and "tidak" not in s)) else 0


def trunk_occluded(C, P, trunks):
    d = P - C
    occ = np.zeros(len(P), bool)
    a = (d[:, :2] ** 2).sum(1)
    for (cx, cy) in trunks:
        oc = np.array([C[0] - cx, C[1] - cy])
        b = 2 * (d[:, :2] @ oc)
        c = oc @ oc - TRUNK_R ** 2
        disc = b * b - 4 * a * c
        ok = disc > 0
        t = np.where(ok, (-b - np.sqrt(np.where(ok, disc, 0))) / (2 * a + 1e-12), -1)
        z = C[2] + t * d[:, 2]
        occ |= ok & (t > 0) & (t < 1) & (z >= TRUNK_Z0) & (z <= TRUNK_Z1)
    return occ


def main():
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hasil")
    sesi = arg("--sesi", "") or sorted(glob.glob(base + "/sesi_*"))[-1]
    step = arg("--setiap", 3)
    n_vis = arg("--vis", 24)
    rows = list(csv.DictReader(open(os.path.join(sesi, "frames.csv"))))

    trees = [t for t in csv.DictReader(open(find_csv("tree_ground_truth.csv")))
             if int(float(t["sector_x"])) < int(__import__("os").environ.get("AREA_SECTORS", "1")) and int(float(t["sector_y"])) < int(__import__("os").environ.get("AREA_SECTORS", "1"))]
    ids = {int(float(t["tree_id"])) for t in trees}
    trunks = [(float(t["x"]), float(t["y"])) for t in trees]
    fr = [r for r in csv.DictReader(open(find_csv("ground_truth.csv")))
          if int(float(r["tree_id"])) in ids]
    print("sesi :", sesi)
    print("sektor 0: %d pohon, %d buah" % (len(trees), len(fr)))

    yaw = np.array([float(r["yaw"]) for r in fr])
    if np.abs(yaw).max() > 6.5:
        yaw = np.radians(yaw)
        print("kolom yaw dibaca sebagai derajat")
    FXYZ = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in fr])
    FCLS = np.array([is_ripe(r["class"]) for r in fr])
    FTREE = [int(float(r["tree_id"])) for r in fr]
    FID = [r["fruit_id"] for r in fr]
    ex = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], 1)
    ez = np.array([0.0, 0.0, 1.0])
    normal = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], 1)
    offs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    corners = np.stack([FXYZ + sx * HALF_W * ex + sz * HALF_H * ez for sx, sz in offs], 1)

    out = os.path.join(base, arg("--keluar", "dataset_yolo"))
    if os.path.exists(out):
        shutil.rmtree(out)
    for sp in ("train", "val"):
        os.makedirs(out + "/images/" + sp)
        os.makedirs(out + "/labels/" + sp)
    os.makedirs(out + "/vis")

    stats = {"frame": 0, "label": 0, "c0": 0, "c1": 0}
    drop = dict.fromkeys(["belakang_kamera", "sudut_samping", "terlalu_kecil",
                          "terpotong_tepi", "area_baling", "tertutup_batang"], 0)
    meta = []
    vis_count = 0
    N = len(fr)
    for i in range(0, len(rows), step):
        r = rows[i]
        R, C = cam_pose(r)
        img_path = os.path.join(sesi, "frames", r["file"])
        split = "val" if (i // BLOCK) % VAL_EVERY == VAL_EVERY - 1 else "train"

        cu = np.zeros((N, 4)); cv_ = np.zeros((N, 4)); cd = np.zeros((N, 4))
        for k in range(4):
            cu[:, k], cv_[:, k], cd[:, k] = project(corners[:, k, :], R, C)

        samp = np.concatenate([FXYZ[:, None, :], corners], 1).reshape(-1, 3)
        vis = 1.0 - trunk_occluded(C, samp, trunks).reshape(N, 5).mean(1)
        vdir = FXYZ - C
        face = np.abs((vdir * normal).sum(1)) / (np.linalg.norm(vdir, axis=1) + 1e-9)

        lines, boxes = [], []
        for n in range(N):
            if cd[n].min() < 0.3:
                drop["belakang_kamera"] += 1; continue
            x0, x1 = cu[n].min(), cu[n].max()
            y0, y1 = cv_[n].min(), cv_[n].max()
            if x1 < 0 or y1 < 0 or x0 > W_IMG or y0 > H_IMG:
                continue
            if face[n] < MIN_FACE:
                drop["sudut_samping"] += 1; continue
            full = (x1 - x0) * (y1 - y0)
            cx0, cx1 = max(x0, 0), min(x1, W_IMG)
            cy0, cy1 = max(y0, 0), min(y1, H_IMG)
            if (cx1 - cx0) * (cy1 - cy0) < MIN_CLIP * full:
                drop["terpotong_tepi"] += 1; continue
            if (cx1 - cx0) < MIN_PX or (cy1 - cy0) < MIN_PX:
                drop["terlalu_kecil"] += 1; continue
            mx, my = (cx0 + cx1) / 2, (cy0 + cy1) / 2
            if any(a <= mx <= c and b <= my <= d for a, b, c, d in MASKS):
                drop["area_baling"] += 1; continue
            if vis[n] < MIN_VIS:
                drop["tertutup_batang"] += 1; continue
            cls = int(FCLS[n])
            lines.append("%d %.6f %.6f %.6f %.6f" % (cls, mx / W_IMG, my / H_IMG,
                                                    (cx1 - cx0) / W_IMG, (cy1 - cy0) / H_IMG))
            boxes.append((cx0, cy0, cx1, cy1, cls))
            stats["c%d" % cls] += 1
            stats["label"] += 1
            meta.append([r["frame_idx"], r["file"], split, FID[n], FTREE[n], cls,
                         "%.1f" % cx0, "%.1f" % cy0, "%.1f" % cx1, "%.1f" % cy1, "%.2f" % vis[n]])

        name = r["file"]
        shutil.copy(img_path, "%s/images/%s/%s" % (out, split, name))
        open("%s/labels/%s/%s.txt" % (out, split, name[:-4]), "w").write("\n".join(lines) + ("\n" if lines else ""))
        stats["frame"] += 1

        if vis_count < n_vis and boxes and (stats["frame"] % max(1, 800 // max(1, n_vis * step)) == 0 or vis_count < 3):
            img = cv2.imread(img_path)
            for (a, b, c, d, cls) in boxes:
                col = (0, 255, 0) if cls == 1 else (0, 255, 255)
                cv2.rectangle(img, (int(a), int(b)), (int(c), int(d)), col, 1)
            cv2.putText(img, "frame %s  label %d" % (r["frame_idx"], len(boxes)), (6, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imwrite("%s/vis/%s" % (out, name), img)
            vis_count += 1

    with open(out + "/meta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "file", "split", "fruit_id", "tree_id", "class",
                    "x0", "y0", "x1", "y1", "visibility"])
        w.writerows(meta)
    open(out + "/data.yaml", "w").write(
        "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: tidak_siap_panen\n  1: siap_panen\n" % out)

    ntr = len(os.listdir(out + "/images/train")); nva = len(os.listdir(out + "/images/val"))
    print("\nGambar: %d (train %d, val %d)" % (stats["frame"], ntr, nva))
    print("Label : %d  (kelas 0 tidak siap: %d, kelas 1 siap: %d)" % (stats["label"], stats["c0"], stats["c1"]))
    print("Dibuang (jumlah buah-frame):")
    for k, v in drop.items():
        print("   %-16s %d" % (k, v))
    print("Folder: %s" % out)


if __name__ == "__main__":
    main()
