"""Pelacak BoT-SORT untuk pipeline_sawit.py."""
import os, sys
import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # jangan pasang paket otomatis
SINI = os.path.dirname(os.path.abspath(__file__))
PEMETAAN = os.path.dirname(SINI)
sys.path.insert(0, os.path.join(PEMETAAN, "kode"))
os.environ.setdefault("AREA_SECTORS", "2")
import pipeline_sawit as P

SKOR_MIN = 0.1       # skor minimum BoT-SORT
SKOR_VOTING = 0.4    # skor minimum voting
DIAM = np.eye(2, 3)
GAMBAR_KOSONG = np.zeros((1, 1, 3), np.uint8)


class TrackerBuku(P.Tracker):
    """Pelacak lama (Kalman + Hungarian)."""
    def step(self, dets, t):
        return super().step([d for d in dets if d["conf"] >= SKOR_VOTING], t)


class TrackerBoTSORT(P.Tracker):
    """BoT-SORT untuk ID, voting tetap P.Track."""
    def __init__(self, par):
        super().__init__(par)
        import yaml
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import IterableSimpleNamespace
        with open(os.path.join(SINI, "botsort_sawit.yaml")) as f:
            setelan = IterableSimpleNamespace(**yaml.safe_load(f))
        try:
            self.bt = BOTSORT(setelan)
        except TypeError:                               # Ultralytics versi lama
            self.bt = BOTSORT(setelan, frame_rate=30)
        self.img, self.warp_siap, self.warp = None, None, DIAM
        hitung = self.bt.gmc.apply

        def gerak(img, *a, **k):
            self.warp = np.asarray(hitung(img, *a, **k) if self.warp_siap is None else self.warp_siap, float)
            return self.warp.copy()
        self.bt.gmc.apply = gerak

    def step(self, dets, t):
        from ultralytics.engine.results import Boxes
        if self.img is None and self.warp_siap is None:
            raise ValueError("BoT-SORT butuh gambar mentah atau gerak kamera dari log")
        self.warp = DIAM
        data = np.array([list(d["box"]) + [d["conf"], d["cls"]] for d in dets], np.float32).reshape(-1, 6)
        keluar = self.bt.update(Boxes(data, (P.H_IMG, P.W_IMG)), self.img if self.warp_siap is None else GAMBAR_KOSONG)
        cocok = []
        for b in keluar:
            tid, d = int(b[4]), dets[int(b[7])]
            if d["conf"] < SKOR_VOTING:
                continue
            tr = self.all.get(tid)
            if tr is None:
                tr = self.all[tid] = P.Track(tid, d, t, self.P)
            else:
                tr.hits += 1; tr.t_last = t; tr.vote(d)
            d["_track"] = tr
            cocok.append((tr, d))
        self.t_prev = t
        self.active = [tr for tr in self.all.values() if t - tr.t_last <= self.P.max_lost]
        return cocok
