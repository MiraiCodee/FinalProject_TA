#!/usr/bin/env python3
"""Terbang live dengan BoT-SORT.
Pakai: python terbang_botsort.py cek|live best.pt [--video] [--tanpa-gambar]"""
import json, os, shutil, sys, time
import numpy as np
import cv2
from pelacak_botsort import P, PEMETAAN, SKOR_MIN, SKOR_VOTING, TrackerBoTSORT

SISA_DISK_MIN = 2.0      # GB, batas simpan gambar
SIMPAN_GAMBAR = True
DetektorAsli, PipelineAsli = P.YoloDetector, P.Pipeline


class DetektorSkorRendah(DetektorAsli):
    """YOLO dengan skor minimum lebih rendah."""
    def __init__(self, weights, imgsz=640, conf=0.4):
        super().__init__(weights, imgsz, SKOR_MIN)


class PipelineBoTSORT(PipelineAsli):
    def __init__(self, db, detector, par):
        super().__init__(db, detector, par)
        par.out = par.out or os.path.join(PEMETAAN, "hasil", "live_botsort_" + time.strftime("%Y%m%d_%H%M%S"))
        self.gambar = os.path.join(par.out, "gambar") if SIMPAN_GAMBAR else None
        os.makedirs(self.gambar or par.out, exist_ok=True)
        self.log = open(os.path.join(par.out, "log_lengkap.jsonl"), "w")

    def process(self, bgr, row, t, name=None):
        self.tracker.img = bgr
        dets, touched = super().process(bgr, row, t, name)
        self.log.write(json.dumps({"t": t, "name": name, "row": row, "warp": self.tracker.warp.tolist(),
                                   "dets": [[[float(v) for v in d["box"]], int(d["cls"]), float(d["conf"])] for d in dets]}) + "\n")
        self.log.flush()
        if self.gambar:
            if self.n["frames"] % 100 == 1 and shutil.disk_usage(self.gambar).free < SISA_DISK_MIN * 1e9:
                print("PERINGATAN: sisa disk di bawah %.0f GB, gambar mentah berhenti disimpan (log tetap jalan)" % SISA_DISK_MIN)
                self.gambar = None
            else:
                cv2.imwrite(os.path.join(self.gambar, name + ".jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return [d for d in dets if d["conf"] >= SKOR_VOTING], touched


def cek(bobot):
    """Cek BoT-SORT dan YOLO tanpa Gazebo."""
    import argparse
    import ultralytics
    print("ultralytics %s | opencv %s | numpy %s" % (ultralytics.__version__, cv2.__version__, np.__version__))
    try:
        from ultralytics.trackers.bot_sort import BOTSORT  # noqa: F401
    except ImportError as e:             # versi lama butuh lap
        sys.exit("GAGAL: %s. Kalau yang kurang modul lap, jalankan: pip install --no-deps lap" % e)
    P.TreeDB.from_csv("")
    rng = np.random.default_rng(0)
    besar = cv2.resize(rng.integers(0, 255, (70, 100, 3), np.uint8), (1000, 700), interpolation=cv2.INTER_CUBIC)
    tr = TrackerBoTSORT(argparse.Namespace(min_hits=2, min_ripe_hits=3, min_ripe=1, ripe_margin=0.1, max_lost=1.0, assoc_mode="multi"))
    ids = []
    for i in range(10):
        s = 6 * i
        tr.img = besar[50:530, 50 + s:690 + s].copy()
        d = [{"box": [x - s, 200.0, x - s + 40, 260.0], "cls": 1, "conf": 0.8, "tree": None, "h": None, "cands": []} for x in (200.0, 400.0)]
        ids.append([a.id for a, _ in tr.step(d, i * 0.1)])
    if ids[1:] != [ids[1]] * 9 or len(ids[1]) != 2:
        sys.exit("GAGAL: ID tidak tetap: %s" % ids)
    if abs(tr.warp[0, 2] + 6) > 0.5:
        sys.exit("GAGAL: gerak kamera terbaca %.1f piksel, seharusnya -6" % tr.warp[0, 2])
    print("[OK] BoT-SORT jalan, ID tetap, gerak kamera terbaca %.1f piksel" % tr.warp[0, 2])
    det = DetektorSkorRendah(os.path.expanduser(bobot)); det(tr.img); ms = []
    for _ in range(5):
        t0 = time.time(); det(tr.img); ms.append(1000 * (time.time() - t0))
    print("[OK] YOLO jalan, %.0f ms per gambar, kelas %s" % (np.median(ms), det.m.names))
    print("SIAP. Sisa disk %.1f GB" % (shutil.disk_usage(PEMETAAN).free / 1e9))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("cek", "live"):
        sys.exit(__doc__)
    if sys.argv[1] == "cek":
        cek(sys.argv[2])
    else:
        if "--tanpa-gambar" in sys.argv:
            sys.argv.remove("--tanpa-gambar"); SIMPAN_GAMBAR = False
        P.Tracker, P.YoloDetector, P.Pipeline = TrackerBoTSORT, DetektorSkorRendah, PipelineBoTSORT
        P.main()
