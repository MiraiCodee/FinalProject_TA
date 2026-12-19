#!/usr/bin/env python3
"""Olah rekaman terbang setelah terbang (tanpa Gazebo, tanpa menjalankan YOLO ulang).

Membaca log_live.jsonl yang ditulis `pipeline_sawit.py live` (pose drone + deteksi YOLO per frame).

  python olah_live.py FOLDER_LIVE [--setiap 1]     hitung ulang pemetaan tanpa error: metrik pohon, peta, CSV

Perlu: export AREA_SECTORS=2
Penilaian: pohon yang ditandai siap dibandingkan dengan database pohon (ripe_fruits > 0).
"""
import argparse, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_sawit as P


class LogDetector:
    """Mengembalikan deteksi YOLO yang tersimpan di log (YOLO tidak dijalankan ulang)."""
    def __init__(self, recs):
        self.d = {r["name"]: r["dets"] for r in recs}

    def __call__(self, bgr, name=None):
        return [{"box": list(b), "cls": c, "conf": cf} for b, c, cf in self.d.get(name, [])]


def muat(folder, setiap):
    path = os.path.join(os.path.expanduser(folder), "log_live.jsonl")
    if not os.path.exists(path):
        sys.exit("tidak ada %s (jalankan pipeline_sawit.py live dulu)" % path)
    recs = []
    for line in open(path):
        try:
            recs.append(json.loads(line))
        except Exception:
            pass                       # baris terakhir bisa terpotong kalau proses dihentikan paksa
    if not recs:
        sys.exit("log kosong")
    return recs[::setiap]


def parameter(a):
    return argparse.Namespace(
        assoc_h=a.assoc_h, z_lo=(-1e9 if a.tanpa_z else 0.3), z_hi=(1e9 if a.tanpa_z else 30.0), pilih="h", assoc_mode="multi",
        min_hits=a.min_hits, min_ripe_hits=3, min_ripe=a.min_ripe, ripe_margin=a.ripe_margin,
        max_lost=1.0, iou_min=0.05, dist_gate=0.6, dt_nominal=0.1, conf=0.4, imgsz=640)


def kumpulkan_sinar(rows, recs, db, par, jarak_maks):
    """Untuk tiap deteksi: waktu, arah mendatar ray (ux, uy), dan jarak tegak lurus ray ke
    tiap batang pohon di depan kamera. Hanya memakai pose drone dan peta pohon."""
    out = []
    for row, r in zip(rows, recs):
        if not r["dets"]:
            continue
        R, C = P.cam_pose(row)
        rel = db.xy - C[:2]
        for box, _, _ in r["dets"]:
            u, v = P.center(box)
            d = R @ np.array([1.0, (P.CX - u) / P.FX, (P.CY - v) / P.FY])
            n = math.hypot(d[0], d[1])
            if n < 1e-6:
                continue
            ux, uy = d[0] / n, d[1] / n
            s = rel[:, 0] * ux + rel[:, 1] * uy
            z = C[2] + s * d[2] / n
            silang = rel[:, 0] * uy - rel[:, 1] * ux
            ok = (s > 0) & (s < jarak_maks) & (z > par.z_lo) & (z < par.z_hi)
            if ok.any():
                out.append((r["t"], ux, uy, silang[ok]))
    return out


def metrik(pipe):
    po = P.tree_level(pipe, None)["vs_pohon_gt"]
    tp, fp, fn = po["benar"], po["salah_tandai"], po["tidak_terdeteksi"]
    return tp, fp, fn, round(tp / max(tp + fp, 1), 3), round(tp / max(tp + fn, 1), 3), po["pohon_siap_sebenarnya"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder hasil live (berisi log_live.jsonl)")
    ap.add_argument("--setiap", type=int, default=1)
    ap.add_argument("--trees", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    recs = muat(a.folder, a.setiap)
    db = P.TreeDB.from_csv(a.trees)
    if db.ripe_gt is None:
        sys.exit("database pohon tidak punya kolom ripe_fruits")
    par = parameter(argparse.Namespace(assoc_h=2.0, tanpa_z=False, min_hits=2, min_ripe=1, ripe_margin=0.1))
    pipe = P.Pipeline(db, LogDetector(recs), par)
    for r in recs:
        pipe.process(None, r["row"], r["t"], r["name"])
    tp, fp, fn, pr, rc, n_true = metrik(pipe)
    out = os.path.expanduser(a.out) if a.out else os.path.join(os.path.expanduser(a.folder), "hasil_olah_base")
    P.save_outputs(pipe, out, {"olah_live": {"frame": len(recs), "setiap": a.setiap}})
    st = pipe.tmap.status()
    print("frame %d | pohon matang di database %d | ditandai siap %d" % (len(recs), n_true, int((st == 2).sum())))
    print("benar %d | salah tandai %d | tidak terdeteksi %d" % (tp, fp, fn))
    print("precision %.3f | recall %.3f" % (pr, rc))
    print("hasil di", out)


if __name__ == "__main__":
    main()
