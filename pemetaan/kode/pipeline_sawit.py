#!/usr/bin/env python3
"""Pipeline sawit: YOLO -> Kalman tracking -> Tree ID association -> peta 2D pohon.

Mode:
  selftest                       uji tanpa Gazebo dan tanpa YOLO (data sintetis)
  kalibrasi SESI --meta META     sapu assoc_h memakai kotak ground truth (tanpa YOLO)
  replay SESI [BEST.pt]          putar ulang sesi rekaman, metrik terhadap ground truth
  live BEST.pt                   langsung dari kamera Gazebo (gz transport)
  diag [BEST.pt]                 cek Gazebo/topik/pose/YOLO sebelum live (simpan diag_frame.png)
  sweep SESI [BEST.pt] --meta M  bandingkan aturan pohon siap (min_ripe x ripe_margin)
  ketahanan                      uji sintetis: frame hilang + noise pose UAV
  noise SESI [BEST.pt] --meta M  sapuan galat GPS/yaw: white dan offset (331 percobaan)
  (area besar: export AREA_SECTORS=2 sebelum menjalankan)

Alur per frame:
  frame + pose kamera -> YOLO -> (sinar piksel -> pohon terdekat) -> Kalman track
  -> voting kelas dan Tree ID per track -> status pohon -> peta 2D
"""
import argparse, csv, json, math, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overlay_pohon import cam_pose, project, find_csv, FX, FY, CX, CY, R_SENSOR

VERSI = 9
try:
    from scipy.optimize import linear_sum_assignment
except Exception:                        # cadangan tanpa scipy (greedy, sedikit kurang akurat)
    linear_sum_assignment = None
    print("PERINGATAN: scipy tidak ada, tracking memakai pencocokan greedy. Pasang: pip install scipy")

W_IMG, H_IMG = 640, 480
CLS_NAME = {0: "tidak_siap", 1: "siap"}
COL = {0: (0, 220, 220), 1: (0, 200, 0)}          # BGR: kuning = belum, hijau = siap
N_SECT = int(os.environ.get("AREA_SECTORS", "1"))   # 1 = sektor 0 saja (50 m), 2 = area 100x100 m
BOUNDS = (-8.0, 50.0 * N_SECT + 8.0)             # batas peta
STATUS_NAME = {0: "belum_terlihat", 1: "tidak_siap", 2: "siap"}


# ------------------------------------------------------------------ pohon
class TreeDB:
    def __init__(self, ids, xy, lat=None, lon=None, ripe_gt=None):
        self.ids = np.asarray(ids, int)
        self.xy = np.asarray(xy, float).reshape(-1, 2)
        self.lat, self.lon, self.ripe_gt = lat, lon, ripe_gt

    @classmethod
    def from_csv(cls, path=None):
        if not path:
            try:
                path = find_csv("tree_ground_truth_gps.csv")
            except SystemExit:
                path = find_csv("tree_ground_truth.csv")
        rows = [r for r in csv.DictReader(open(path))
                if int(float(r["sector_x"])) < N_SECT and int(float(r["sector_y"])) < N_SECT]
        ids = [int(float(r["tree_id"])) for r in rows]
        xy = [[float(r["x"]), float(r["y"])] for r in rows]
        has_gps = bool(rows) and rows[0].get("latitude", "") != ""
        lat = [float(r["latitude"]) for r in rows] if has_gps else None
        lon = [float(r["longitude"]) for r in rows] if has_gps else None
        ripe = [float(r["ripe_fruits"]) for r in rows] if rows and "ripe_fruits" in rows[0] else None
        print("pohon %dx%d sektor: %d (dari %s)%s" % (N_SECT, N_SECT, len(ids), path, "" if has_gps else " [tanpa GPS]"))
        return cls(ids, xy, lat, lon, ripe)

    def label(self, i):
        return "T%06d" % self.ids[i]


def candidates(db, u, v, R, C, P):
    """Semua pohon yang batangnya dilewati sinar piksel (u,v) dalam jarak assoc_h.
    Return (indeks, h, jarak_sepanjang_sinar) untuk kandidat yang lolos."""
    d = R @ np.array([1.0, (CX - u) / FX, (CY - v) / FY])
    d = d / np.linalg.norm(d)
    n = math.hypot(d[0], d[1])
    if n < 1e-6:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    rel = db.xy - C[:2]
    s = (rel[:, 0] * d[0] + rel[:, 1] * d[1]) / (n * n)
    h = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / n
    z = C[2] + s * d[2]
    ok = np.where((s > 0) & (h < P.assoc_h) & (z > P.z_lo) & (z < P.z_hi))[0]
    return ok, h[ok], s[ok] * n


def associate(db, u, v, R, C, P):
    """Sinar dari kamera melalui piksel (u,v) -> pohon (sumbu batang vertikal) terdekat.

    Syarat: titik terdekat sinar ke sumbu batang ada di depan kamera, jarak horizontal
    < assoc_h, dan tingginya di rentang tajuk. Dari kandidat dipilih yang paling dekat
    ke kamera (pilih=depan) atau yang batangnya paling dekat ke sinar (pilih=h).
    Return (indeks_pohon, jarak_horizontal) atau None.
    """
    d = R @ np.array([1.0, (CX - u) / FX, (CY - v) / FY])
    d = d / np.linalg.norm(d)
    n = math.hypot(d[0], d[1])
    if n < 1e-6:
        return None
    rel = db.xy - C[:2]
    s = (rel[:, 0] * d[0] + rel[:, 1] * d[1]) / (n * n)          # parameter sinar
    h = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / n          # jarak horizontal ke sumbu batang
    z = C[2] + s * d[2]
    ok = (s > 0) & (h < P.assoc_h) & (z > P.z_lo) & (z < P.z_hi)
    if not ok.any():
        return None
    if getattr(P, "pilih", "h") == "h":
        i = int(np.argmin(np.where(ok, h, np.inf)))           # batang paling dekat ke sinar
    else:
        i = int(np.argmin(np.where(ok, s * n, np.inf)))       # pohon paling depan di sepanjang sinar
    return i, float(h[i])


# ------------------------------------------------------------------ tracking
def center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


class KF:
    """Kalman Filter kecepatan konstan. State [cx, cy, w, h, vx, vy] (piksel, piksel/detik)."""
    Q = np.diag([2.0, 2.0, 1.0, 1.0, 3000.0, 3000.0])
    RM = np.diag([4.0, 4.0, 9.0, 9.0])
    H = np.hstack([np.eye(4), np.zeros((4, 2))])

    def __init__(self, z):
        self.x = np.array([z[0], z[1], z[2], z[3], 0.0, 0.0])
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 2500.0, 2500.0])

    def predict(self, dt):
        if dt <= 0:
            return
        F = np.eye(6); F[0, 4] = F[1, 5] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q * dt
        self.x[2:4] = np.maximum(self.x[2:4], 2.0)

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.RM
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P

    @property
    def box(self):
        cx, cy, w, h = self.x[:4]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


class Track:
    def __init__(self, tid, det, t, P):
        cx, cy = center(det["box"])
        self.id, self.t_last, self.hits, self.P = tid, t, 1, P
        self.kf = KF([cx, cy, det["box"][2] - det["box"][0], det["box"][3] - det["box"][1]])
        self.cls_w, self.ripe_n, self.tree_w = [0.0, 0.0], 0, {}
        self.cand_n, self.cand_h, self.frames = {}, {}, 0
        self.vote(det)

    def vote(self, det):
        self.cls_w[det["cls"]] += det["conf"]
        self.ripe_n += int(det["cls"] == 1)
        if det.get("tree") is not None:
            self.tree_w[det["tree"]] = self.tree_w.get(det["tree"], 0.0) + det["conf"]
        self.frames += 1
        for ti, h in det.get("cands", ()):
            self.cand_n[ti] = self.cand_n.get(ti, 0) + 1
            self.cand_h[ti] = self.cand_h.get(ti, 0.0) + h

    @property
    def cls(self):
        # siap hanya kalau mayoritas berbobot siap DAN deteksi siapnya cukup banyak
        return 1 if (self.cls_w[1] > self.cls_w[0] and self.ripe_n >= self.P.min_ripe_hits) else 0

    @property
    def tree(self):
        if self.P.assoc_mode == "multi":
            # pohon yang paling sering jadi kandidat di semua frame track ini;
            # kalau seri, yang rata-rata jaraknya ke sinar paling kecil
            if not self.cand_n:
                return None
            return max(self.cand_n, key=lambda t: (self.cand_n[t], -self.cand_h[t] / self.cand_n[t]))
        return max(self.tree_w, key=self.tree_w.get) if self.tree_w else None

    @property
    def confirmed(self):
        return self.hits >= self.P.min_hits

    def tree_margin(self):
        """Keyakinan Tree ID: (suara pohon teratas - kedua) / teratas. 1 = tidak ada saingan, 0 = seri."""
        src = self.cand_n if self.P.assoc_mode == "multi" else self.tree_w
        if not src:
            return 0.0
        v = sorted(src.values(), reverse=True)
        sec = v[1] if len(v) > 1 else 0.0
        return (v[0] - sec) / v[0] if v[0] > 0 else 0.0


class Tracker:
    def __init__(self, P):
        self.P, self.active, self.next_id, self.t_prev = P, [], 1, None
        self.all = {}

    @staticmethod
    def _assign(cost):
        if linear_sum_assignment is not None:
            r, c = linear_sum_assignment(cost)
            return [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e3]
        pairs = sorted((cost[i, j], i, j) for i in range(cost.shape[0]) for j in range(cost.shape[1]))
        ui, uj, out = set(), set(), []
        for c, i, j in pairs:
            if c >= 1e3:
                break
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j); out.append((i, j))
        return out

    def step(self, dets, t):
        P = self.P
        dt = 0.0 if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        for tr in self.active:
            tr.kf.predict(dt)
        matched, used_d = [], set()
        if self.active and dets:
            pb = np.array([tr.kf.box for tr in self.active]); db = np.array([d["box"] for d in dets], float)
            iou = iou_matrix(pb, db)
            pc = np.array([center(b) for b in pb]); dc = np.array([center(b) for b in db])
            sp = np.array([(b[2] - b[0] + b[3] - b[1]) / 2 for b in pb])
            sd = np.array([(b[2] - b[0] + b[3] - b[1]) / 2 for b in db])
            dist = np.linalg.norm(pc[:, None] - dc[None], axis=2) / np.maximum(sp[:, None], sd[None])
            gate = P.dist_gate * max(1.0, dt / P.dt_nominal)     # selang frame panjang -> gerbang lebar
            cost = 0.7 * (1 - iou) + 0.3 * np.minimum(dist / gate, 1.0)
            cost[~((iou >= P.iou_min) | (dist < gate))] = 1e3
            for i, j in self._assign(cost):
                tr, d = self.active[i], dets[j]
                x0, y0, x1, y1 = d["box"]
                tr.kf.update([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
                tr.hits += 1; tr.t_last = t; tr.vote(d)
                d["_track"] = tr
                matched.append((tr, d)); used_d.add(j)
        for j, d in enumerate(dets):
            if j not in used_d:
                tr = Track(self.next_id, d, t, P)
                self.all[tr.id] = tr
                d["_track"] = tr
                self.next_id += 1
                self.active.append(tr)
                matched.append((tr, d))
        self.active = [tr for tr in self.active if t - tr.t_last <= P.max_lost]
        return matched


class TreeMap:
    """Status pohon dari track terkonfirmasi (hits >= min_hits)."""
    def __init__(self, db, min_ripe, ripe_margin=0.0):
        self.db, self.min_ripe, self.ripe_margin = db, min_ripe, ripe_margin
        n = len(db.ids)
        self.ripe, self.unripe, self.contrib = np.zeros(n, int), np.zeros(n, int), {}

    def update(self, tracks):
        for tr in tracks:
            new = (tr.tree, tr.cls) if (tr.confirmed and tr.tree is not None) else None
            if new and new[1] == 1 and tr.tree_margin() < self.ripe_margin:
                new = None                    # pohonnya ragu: track ini tidak boleh menandai pohon siap
            old = self.contrib.get(tr.id)
            if new == old:
                continue
            if old:
                (self.ripe if old[1] == 1 else self.unripe)[old[0]] -= 1
            if new:
                (self.ripe if new[1] == 1 else self.unripe)[new[0]] += 1
                self.contrib[tr.id] = new
            else:
                self.contrib.pop(tr.id, None)

    def status(self):
        s = np.zeros(len(self.ripe), int)
        s[(self.unripe > 0) | (self.ripe > 0)] = 1
        s[self.ripe >= self.min_ripe] = 2
        return s


# ------------------------------------------------------------------ detektor
class YoloDetector:
    def __init__(self, weights, imgsz=640, conf=0.4):
        from ultralytics import YOLO
        self.m, self.imgsz, self.conf = YOLO(weights), imgsz, conf

    def __call__(self, bgr, name=None):
        r = self.m.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        return [{"box": [float(v) for v in b.xyxy[0]], "cls": int(b.cls), "conf": float(b.conf)}
                for b in r.boxes]


class GTDetector:
    """Kotak ground truth (meta.csv) sebagai 'deteksi': menguji geometri tanpa kesalahan YOLO."""
    def __init__(self, gt):
        self.gt = gt

    def __call__(self, bgr, name=None):
        return [{"box": list(b), "cls": c, "conf": 1.0} for b, _, c in self.gt.get(name, [])]


class CacheDetector:
    """Simpan hasil deteksi per nama frame: YOLO cukup sekali walau replay diulang (sweep)."""
    def __init__(self, det):
        self.det, self.c = det, {}

    def __call__(self, bgr, name=None):
        if name is None:
            return self.det(bgr, name)
        if name not in self.c:
            self.c[name] = [{"box": list(d["box"]), "cls": d["cls"], "conf": d["conf"]} for d in self.det(bgr, name)]
        return [dict(d, box=list(d["box"])) for d in self.c[name]]


def qmul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def perturb_row(row, err):
    """Geser pose UAV: err = [dx, dy, dz (m), dyaw (derajat)]. Meniru galat GPS/kompas."""
    r = dict(row)
    for k, e in zip(("iris_x", "iris_y", "iris_z"), err[:3]):
        r[k] = float(r[k]) + float(e)
    if err[3]:
        a = math.radians(float(err[3]))
        q = qmul((0.0, 0.0, math.sin(a / 2), math.cos(a / 2)),
                 tuple(float(r[k]) for k in ("iris_qx", "iris_qy", "iris_qz", "iris_qw")))
        r["iris_qx"], r["iris_qy"], r["iris_qz"], r["iris_qw"] = q
    return r


def make_noise(mode, pos_sd, yaw_sd, tau, wobble, rng):
    """Pembuat galat pose UAV. Hasil: fungsi f(t) -> [dx, dy, dz, dyaw_derajat].
    white  : tiap frame acak baru N(0, sd^2), tidak berkaitan antar frame (x, y, yaw; z tidak diganggu)
    offset : satu geseran tetap per run b ~ N(0, sd^2) + goyangan kecil (wobble m / wobble derajat)
    gm     : galat berkorelasi waktu (Gauss-Markov, konstanta waktu tau) pada x, y, z, yaw (cara v8)
    """
    sd = np.array([pos_sd, pos_sd, 0.0, yaw_sd])
    if mode == "white":
        return lambda t: sd * rng.normal(size=4)
    if mode == "offset":
        b = sd * rng.normal(size=4)
        w = np.array([wobble, wobble, 0.0, wobble])
        return lambda t: b + w * rng.normal(size=4)
    st = {"err": np.zeros(4), "t": None}
    sd4 = np.array([pos_sd, pos_sd, pos_sd, yaw_sd])
    def f(t):
        a = 0.0 if st["t"] is None else math.exp(-max(t - st["t"], 0.0) / tau)
        st["err"] = a * st["err"] + math.sqrt(1 - a * a) * sd4 * rng.normal(size=4)
        st["t"] = t
        return st["err"]
    return f


class Pipeline:
    def __init__(self, db, detector, P):
        self.db, self.det, self.P = db, detector, P
        self.tracker, self.tmap = Tracker(P), TreeMap(db, P.min_ripe, P.ripe_margin)
        self.trail, self.cam_dir = [], (1.0, 0.0)
        self.n = {"frames": 0, "dets": 0, "assoc": 0}
        self.ms = []
        self.prev_status = np.zeros(len(db.ids), int)
        self.events = []        # (sim_time, frame, indeks_pohon, status_lama, status_baru)

    def process(self, bgr, row, t, name=None):
        t0 = time.time()
        dets = self.det(bgr, name)
        R, C = cam_pose(row)
        for d in dets:
            u, v = center(d["box"])
            a = associate(self.db, u, v, R, C, self.P)
            d["tree"], d["h"] = (None, None) if a is None else a
            idx, hh, _ = candidates(self.db, u, v, R, C, self.P)
            d["cands"] = list(zip(idx.tolist(), hh.tolist()))
        touched = self.tracker.step(dets, t)
        self.tmap.update([tr for tr, _ in touched])
        st = self.tmap.status()
        for i in np.nonzero(st != self.prev_status)[0]:
            self.events.append((t, name or "", int(i), int(self.prev_status[i]), int(st[i])))
        self.prev_status = st
        self.trail.append((C[0], C[1]))
        self.cam_dir = (R[0, 0], R[1, 0])
        self.n["frames"] += 1; self.n["dets"] += len(dets); self.n["assoc"] += sum(d["tree"] is not None for d in dets)
        self.ms.append((time.time() - t0) * 1000)
        return dets, touched


# ------------------------------------------------------------------ tampilan
def draw_map(db, tm, trail, cam_dir, size=480):
    b0, b1 = BOUNDS
    sc = size / (b1 - b0)
    pt = lambda x, y: (int((x - b0) * sc), int(size - (y - b0) * sc))
    img = np.full((size, size, 3), 30, np.uint8)
    st = tm.status()
    colors = {0: (110, 110, 110), 1: COL[0], 2: COL[1]}
    for i in range(len(db.ids)):
        p = pt(*db.xy[i])
        cv2.circle(img, p, 5 if st[i] else 3, colors[st[i]], -1)
        if st[i] == 2:
            cv2.circle(img, p, 7, (255, 255, 255), 1)
            cv2.putText(img, str(db.ids[i]), (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    if len(trail) > 1:
        cv2.polylines(img, [np.array([pt(x, y) for x, y in trail[-1500:]], np.int32)], False, (255, 160, 60), 1)
    if trail:
        p = pt(*trail[-1])
        cv2.circle(img, p, 5, (0, 0, 255), -1)
        n = math.hypot(*cam_dir) + 1e-9
        cv2.arrowedLine(img, p, (int(p[0] + 18 * cam_dir[0] / n), int(p[1] - 18 * cam_dir[1] / n)), (0, 0, 255), 2)
    cv2.putText(img, "siap %d | tidak siap %d | belum %d" % ((st == 2).sum(), (st == 1).sum(), (st == 0).sum()),
                (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return img


def draw_frame(bgr, touched, db, t, pipe):
    img = bgr.copy()
    for tr, d in touched:
        x0, y0, x1, y1 = [int(v) for v in d["box"]]
        col = COL[tr.cls]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 2 if tr.confirmed else 1)
        lab = "#%d %s" % (tr.id, CLS_NAME[tr.cls]) + (" " + db.label(tr.tree)[-4:] if tr.tree is not None else " ?")
        cv2.putText(img, lab, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
    cv2.putText(img, "t=%.1fs  track aktif %d  %.0f ms/frame" % (
        t, len(pipe.tracker.active), np.mean(pipe.ms[-30:]) if pipe.ms else 0), (6, 470),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


class VideoOut:
    """Tulis MP4 dengan waktu mengikuti sim_time: frame diulang kalau ada frame yang dilewati."""
    def __init__(self, path, fps=10.0):
        self.path, self.fps, self.vw, self.t0, self.n = path, fps, None, None, 0

    def write(self, img, t):
        if self.vw is None:
            self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (img.shape[1], img.shape[0]))
            self.t0 = t
        target = int(round((t - self.t0) * self.fps)) + 1
        while self.n < target:
            self.vw.write(img)
            self.n += 1

    def close(self):
        if self.vw is not None:
            self.vw.release()
            print("video: %s (%d frame, %.1f s)" % (self.path, self.n, self.n / self.fps))


def compose(frame, mp):
    h = frame.shape[0]
    return np.hstack([frame, cv2.resize(mp, (h, h))])


# ------------------------------------------------------------------ keluaran
def save_outputs(pipe, outdir, extra=None, quiet=False):
    os.makedirs(outdir, exist_ok=True)
    db, tm = pipe.db, pipe.tmap
    st = tm.status()
    cv2.imwrite(os.path.join(outdir, "peta_akhir.png"), draw_map(db, tm, pipe.trail, pipe.cam_dir, 900))
    order = sorted(range(len(db.ids)), key=lambda i: (-st[i], db.ids[i]))
    with open(os.path.join(outdir, "target_pohon.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tree_label", "tree_id", "status", "track_siap", "track_tidak_siap", "x", "y", "latitude", "longitude"])
        for i in order:
            if st[i] == 0:
                continue
            w.writerow([db.label(i), db.ids[i], STATUS_NAME[st[i]], tm.ripe[i], tm.unripe[i],
                        "%.2f" % db.xy[i, 0], "%.2f" % db.xy[i, 1],
                        "%.7f" % db.lat[i] if db.lat else "", "%.7f" % db.lon[i] if db.lon else ""])
    with open(os.path.join(outdir, "riwayat_update.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sim_time", "frame", "tree_label", "tree_id", "status_lama", "status_baru", "x", "y", "latitude", "longitude"])
        for t, fr, i, a, b in pipe.events:
            w.writerow(["%.2f" % t, fr, db.label(i), db.ids[i], STATUS_NAME[a], STATUS_NAME[b],
                        "%.2f" % db.xy[i, 0], "%.2f" % db.xy[i, 1],
                        "%.7f" % db.lat[i] if db.lat else "", "%.7f" % db.lon[i] if db.lon else ""])
    summ = {"versi": VERSI, "jumlah_update_status": len(pipe.events), "frames": pipe.n["frames"], "deteksi": pipe.n["dets"], "terasosiasi": pipe.n["assoc"],
            "ms_per_frame": round(float(np.mean(pipe.ms)), 1) if pipe.ms else None,
            "pohon_siap": int((st == 2).sum()), "pohon_tidak_siap": int((st == 1).sum()),
            "pohon_belum_terlihat": int((st == 0).sum()),
            "parameter": {k: getattr(pipe.P, k) for k in ("assoc_h", "z_lo", "z_hi", "pilih", "assoc_mode", "min_hits", "min_ripe", "min_ripe_hits", "ripe_margin", "conf", "max_lost")}}
    summ.update(extra or {})
    json.dump(summ, open(os.path.join(outdir, "ringkasan.json"), "w"), indent=2)
    if not quiet:
        print("hasil disimpan di", outdir)
    return summ


# ------------------------------------------------------------------ evaluasi
def iou1(a, b):
    return float(iou_matrix(np.array([a], float), np.array([b], float))[0, 0])


def load_meta(path):
    gt = {}
    for r in csv.DictReader(open(path)):
        gt.setdefault(r["file"], []).append(
            ([float(r[k]) for k in ("x0", "y0", "x1", "y1")], int(float(r["tree_id"])), int(float(r["class"]))))
    return gt


def eval_frame(dets, gt_rows, db, acc):
    for box, tid, cls in gt_rows:
        acc["gt"] += 1
        if any(iou1(d["box"], box) >= 0.5 for d in dets):
            acc["gt_det"] += 1
    for d in dets:
        best, bi = None, 0.0
        for box, tid, cls in gt_rows:
            v = iou1(d["box"], box)
            if v > bi:
                best, bi = (tid, cls), v
        if best is None or bi < 0.5:
            acc["dets_tak_cocok"] += 1
            continue
        acc["cocok"] += 1
        acc["kelas_benar"] += int(d["cls"] == best[1])
        if d.get("_track") is not None:
            acc.setdefault("_pairs", []).append((d["_track"], best[0], best[1]))
        if d["tree"] is None:
            acc["assoc_kosong"] += 1
        elif db.ids[d["tree"]] == best[0]:
            acc["assoc_benar"] += 1
        else:
            acc["assoc_salah"] += 1


def tree_level(pipe, gt):
    db, st = pipe.db, pipe.tmap.status()
    pred = {int(db.ids[i]) for i in range(len(st)) if st[i] == 2}
    seen = {int(db.ids[i]) for i in range(len(st)) if st[i] >= 1}
    out = {}
    if gt:
        obs_ripe = {tid for rows in gt.values() for _, tid, c in rows if c == 1}
        obs_all = {tid for rows in gt.values() for _, tid, c in rows}
        tp, fp, fn = len(pred & obs_ripe), len(pred - obs_ripe), len(obs_ripe - pred)
        out["vs_meta"] = {"pohon_siap_terlihat_gt": len(obs_ripe), "diprediksi_siap": len(pred), "TP": tp, "FP": fp, "FN": fn,
                          "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
                          "pohon_terlihat_gt": len(obs_all), "pohon_terlihat_sistem": len(seen)}
        out["FP_id"], out["FN_id"] = sorted(pred - obs_ripe), sorted(obs_ripe - pred)
    if db.ripe_gt is not None:
        true_ripe = {int(db.ids[i]) for i in range(len(db.ids)) if db.ripe_gt[i] > 0}
        out["vs_pohon_gt"] = {"pohon_siap_sebenarnya": len(true_ripe), "benar": len(pred & true_ripe),
                              "salah_tandai": len(pred - true_ripe), "tidak_terdeteksi": len(true_ripe - pred)}
    return out


def pct(a, b):
    return "%.1f%%" % (100.0 * a / b) if b else "-"


# ------------------------------------------------------------------ replay
def run_replay(args, detector=None):
    sesi = os.path.expanduser(args.sesi)
    rows = list(csv.DictReader(open(os.path.join(sesi, "frames.csv"))))
    db = TreeDB.from_csv(args.trees)
    gt = load_meta(os.path.expanduser(args.meta)) if args.meta else None
    if detector is not None:
        det = detector
    elif args.pakai_gt:
        if gt is None:
            sys.exit("--pakai-gt butuh --meta")
        det = GTDetector(gt)
    else:
        if not args.weights:
            sys.exit("replay butuh BEST.pt (atau --pakai-gt)")
        det = YoloDetector(os.path.expanduser(args.weights), args.imgsz, args.conf)
    pipe = Pipeline(db, det, args)
    acc = dict.fromkeys(["gt", "gt_det", "cocok", "kelas_benar", "assoc_benar", "assoc_salah", "assoc_kosong", "dets_tak_cocok"], 0)
    outdir = args.out or os.path.join(sesi, "hasil_pipeline_" + time.strftime("%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    vw = VideoOut(os.path.join(outdir, "pipeline.mp4")) if args.video else None
    t_wall = time.time()
    rng = np.random.default_rng(getattr(args, "seed", 0))
    drop, pos_sd, yaw_sd = getattr(args, "buang_frame", 0.0), getattr(args, "noise_pos", 0.0), getattr(args, "noise_yaw", 0.0)
    tau, n_drop = getattr(args, "noise_tau", 5.0), 0
    nmode = getattr(args, "noise_mode", "gm")
    noise = make_noise(nmode, pos_sd, yaw_sd, tau, getattr(args, "noise_wobble", 0.3), rng)
    for i in range(0, len(rows), args.setiap):
        r = rows[i]
        if drop > 0 and rng.random() < drop:
            n_drop += 1
            continue
        t = float(r["sim_time"])
        if pos_sd > 0 or yaw_sd > 0:
            r = perturb_row(r, noise(t))
        bgr = cv2.imread(os.path.join(sesi, "frames", r["file"]))
        if bgr is None:
            continue
        dets, touched = pipe.process(bgr, r, t, r["file"])
        if gt is not None and r["file"] in gt:
            eval_frame(dets, gt[r["file"]], db, acc)
        if args.video or args.show:
            view = compose(draw_frame(bgr, touched, db, t, pipe), draw_map(db, pipe.tmap, pipe.trail, pipe.cam_dir))
            if vw is not None:
                vw.write(view, t)
            if args.show:
                cv2.imshow("pipeline", view)
                if cv2.waitKey(1) == ord("q"):
                    break
        if pipe.n["frames"] % 200 == 0:
            print("  frame %d/%d  track aktif %d  pohon siap %d" % (
                i, len(rows), len(pipe.tracker.active), int((pipe.tmap.status() == 2).sum())))
    if vw is not None:
        vw.close()
    pairs = acc.pop("_pairs", [])
    acc["track_benar"] = sum(1 for tr, tid, _ in pairs if tr.tree is not None and db.ids[tr.tree] == tid)
    acc["track_salah"] = sum(1 for tr, tid, _ in pairs if tr.tree is not None and db.ids[tr.tree] != tid)
    acc["track_kosong"] = sum(1 for tr, tid, _ in pairs if tr.tree is None)
    res = {"deteksi": acc, "pohon": tree_level(pipe, gt), "waktu_nyata_s": round(time.time() - t_wall, 1),
           "gangguan": {"buang_frame": drop, "frame_dibuang": n_drop, "noise_pos_m": pos_sd, "noise_yaw_deg": yaw_sd, "noise_tau_s": tau, "noise_mode": nmode}}
    summ = save_outputs(pipe, outdir, {"evaluasi": res})
    print("\n=== RINGKASAN (versi %d) ===" % VERSI)
    print("frame diproses %d | deteksi %d | terasosiasi ke pohon %s | %.0f ms/frame" % (
        summ["frames"], summ["deteksi"], pct(summ["terasosiasi"], summ["deteksi"]), summ["ms_per_frame"] or 0))
    if gt is not None:
        print("deteksi cocok GT (IoU>=0.5): %d | kelas benar %s | GT terdeteksi %s" % (
            acc["cocok"], pct(acc["kelas_benar"], acc["cocok"]), pct(acc["gt_det"], acc["gt"])))
        print("association per frame : benar %s | salah %s | kosong %s  (dari deteksi yang cocok GT)" % (
            pct(acc["assoc_benar"], acc["cocok"]), pct(acc["assoc_salah"], acc["cocok"]), pct(acc["assoc_kosong"], acc["cocok"])))
        print("association per track : benar %s | salah %s | kosong %s  (keputusan akhir track, mode %s)" % (
            pct(acc["track_benar"], acc["cocok"]), pct(acc["track_salah"], acc["cocok"]), pct(acc["track_kosong"], acc["cocok"]), args.assoc_mode))
    for k, v in res["pohon"].items():
        print(k, v)
    if gt is not None and getattr(args, "rincian", False):
        rincian(pipe, pairs, res["pohon"])
    return res


def rincian(pipe, pairs, pohon):
    """Track mana yang membuat pohon salah tandai (FP) atau terlewat (FN)."""
    import collections
    db, P = pipe.db, pipe.P
    gt_of = collections.defaultdict(collections.Counter)      # track -> Counter((tree_id_gt, kelas_gt))
    for tr, tid, c in pairs:
        gt_of[tr.id][(tid, c)] += 1

    def desc(tr):
        src = tr.cand_n if P.assoc_mode == "multi" else tr.tree_w
        top = sorted(src.items(), key=lambda kv: -kv[1])[:3]
        g = gt_of[tr.id].most_common(1)
        return ("  track #%d: hits %d, deteksi siap %d, kelas %s, pohon %s, margin %.2f, kandidat %s, GT %s" % (
            tr.id, tr.hits, tr.ripe_n, CLS_NAME[tr.cls], db.ids[tr.tree] if tr.tree is not None else "-",
            tr.tree_margin(), ", ".join("%d:%g" % (db.ids[k], v) for k, v in top),
            "pohon %d %s" % (g[0][0][0], CLS_NAME[g[0][0][1]]) if g else "-"))

    for tid in pohon.get("FP_id", []):
        i = int(np.where(db.ids == tid)[0][0])
        print("\nFP pohon %d ditandai siap oleh track:" % tid)
        for k, (ti, c) in pipe.tmap.contrib.items():
            if ti == i and c == 1:
                print(desc(pipe.tracker.all[k]))
    for tid in pohon.get("FN_id", []):
        print("\nFN pohon %d (punya buah siap terlihat) - track buah siapnya:" % tid)
        for k, tr in pipe.tracker.all.items():
            if gt_of[k] and gt_of[k].most_common(1)[0][0] == (tid, 1):
                print(desc(tr) + ("" if tr.confirmed else " [belum terkonfirmasi]"))


def run_kalibrasi(args):
    """Sapu assoc_h memakai kotak ground truth sebagai deteksi (tanpa YOLO)."""
    import contextlib, io, tempfile
    print("mode %s (kotak GT sebagai deteksi)" % args.assoc_mode)
    print("%8s | %11s %8s | %11s %8s %8s | %7s %9s" % ("assoc_h", "frame benar", "salah", "track benar", "salah", "kosong", "recall", "precision"))
    best = None
    for h in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0):
        a = argparse.Namespace(**vars(args))
        a.assoc_h, a.pakai_gt, a.video, a.show, a.out, a.weights = h, True, False, False, tempfile.mkdtemp(prefix="kal_"), ""
        with contextlib.redirect_stdout(io.StringIO()):
            res = run_replay(a)
        d, v = res["deteksi"], res["pohon"]["vs_meta"]
        n = max(d["cocok"], 1)
        print("%8.1f | %10.1f%% %7.1f%% | %10.1f%% %7.1f%% %7.1f%% | %7.2f %9.2f" % (
            h, 100 * d["assoc_benar"] / n, 100 * d["assoc_salah"] / n,
            100 * d["track_benar"] / n, 100 * d["track_salah"] / n, 100 * d["track_kosong"] / n, v["recall"], v["precision"]))
        score = d["track_benar"] - 2 * d["track_salah"]
        if best is None or score > best[0]:
            best = (score, h)
    print("assoc_h terbaik (track benar dikurangi 2x salah): %.1f" % best[1])


# ------------------------------------------------------------------ live
WORLD = "iris_runway"
IMG_TOPIC = "/world/%s/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image" % WORLD
POSE_TOPIC = "/world/%s/dynamic_pose/info" % WORLD
POSE_NAMES = {"iris_with_gimbal": "iris", "gimbal": "gimbal"}


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9


def decode_image(msg):
    """Pesan gz Image -> BGR (sama persis dengan rekam_kamera_v2.py: data RGB dibalik ke BGR)."""
    a = np.frombuffer(msg.data, np.uint8)
    ch = a.size // (msg.width * msg.height)
    step = getattr(msg, "step", 0) or msg.width * ch
    if step != msg.width * ch and a.size == step * msg.height:     # baris ber-padding
        ch = step // msg.width
        a = a.reshape(msg.height, step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch)
    return np.ascontiguousarray(a[:, :, ::-1]) if ch == 3 else np.ascontiguousarray(a)


def pose_row(snap):
    row = {}
    for k, v in snap.items():
        for kk, x in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), v):
            row["%s_%s" % (k, kk)] = x
    return row


class LiveStats:
    """FPS, latensi, frame terlewat, selisih waktu pose-gambar (untuk ringkasan.json)."""
    def __init__(self):
        self.datang, self.t0, self.proc_ms, self.umur_ms, self.lag = 0, None, [], [], []
        self.sim0 = self.sim1 = None

    def done(self, t_arrive, proc_ms, lag, sim_t):
        now = time.time()
        self.t0 = self.t0 or now
        self.proc_ms.append(proc_ms); self.umur_ms.append((now - t_arrive) * 1000); self.lag.append(lag)
        self.sim0 = sim_t if self.sim0 is None else self.sim0; self.sim1 = sim_t

    def fps(self, n=30):
        return 1000.0 / np.mean(self.proc_ms[-n:]) if self.proc_ms else 0.0

    def summary(self, n_proc):
        q = lambda v, p: round(float(np.percentile(v, p)), 1) if v else None
        wall = (time.time() - self.t0) if self.t0 else 0.0
        return {"frame_datang": self.datang, "frame_diproses": n_proc,
                "rasio_frame_terlewat": round(1 - n_proc / self.datang, 3) if self.datang else None,
                "fps_proses_nyata": round(n_proc / wall, 2) if wall > 0 else None,
                "fps_kamera_nyata": round(self.datang / wall, 2) if wall > 0 else None,
                "ms_proses_median": q(self.proc_ms, 50), "ms_proses_p95": q(self.proc_ms, 95),
                "latensi_ms_median": q(self.umur_ms, 50), "latensi_ms_p95": q(self.umur_ms, 95),
                "selisih_pose_gambar_s_median": q([abs(x) for x in self.lag], 50) if self.lag else None,
                "selisih_pose_gambar_s_maks": round(float(max(abs(x) for x in self.lag)), 3) if self.lag else None,
                "durasi_sim_s": round(self.sim1 - self.sim0, 1) if self.sim0 is not None else None,
                "durasi_nyata_s": round(wall, 1)}


def run_live(args):
    import threading
    from gz.transport13 import Node
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.pose_v_pb2 import Pose_V

    lock, poses, pose_t, latest, st = threading.Lock(), {}, [None], {"item": None}, LiveStats()

    def on_pose(msg):
        with lock:
            for p in msg.pose:
                if p.name in POSE_NAMES:
                    poses[POSE_NAMES[p.name]] = (p.position.x, p.position.y, p.position.z,
                                                 p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
            pose_t[0] = stamp_s(msg)

    def on_image(msg):
        t_arrive, sim_t = time.time(), stamp_s(msg)
        bgr = decode_image(msg)
        with lock:
            st.datang += 1
            if len(poses) == 2:          # sama dengan perekam: pose terbaru saat gambar datang
                latest["item"] = (sim_t, bgr, dict(poses), pose_t[0], t_arrive)

    db = TreeDB.from_csv(args.trees)
    pipe = Pipeline(db, YoloDetector(os.path.expanduser(args.weights), args.imgsz, args.conf), args)
    node = Node()
    if not node.subscribe(Pose_V, POSE_TOPIC, on_pose) or not node.subscribe(Image, IMG_TOPIC, on_image):
        sys.exit("gagal subscribe topik Gazebo (Gazebo sudah jalan?)")
    outdir = args.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hasil", "live_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    vw = VideoOut(os.path.join(outdir, "pipeline.mp4")) if args.video else None
    logf = open(os.path.join(outdir, "log_live.jsonl"), "w")     # pose + deteksi per frame (tanpa gambar) untuk olah_live.py
    last_save, last_print, t_wait = time.time(), time.time(), time.time()
    print("hasil ditulis ke %s (target_pohon.csv diperbarui tiap %g s)" % (outdir, args.simpan_tiap))
    print("menunggu frame dan pose... (q di jendela atau Ctrl+C = berhenti dan simpan)")
    try:
        while True:
            with lock:
                item, latest["item"] = latest["item"], None
            if item is None:
                if args.show and cv2.waitKey(5) == ord("q"):
                    break
                if not pipe.n["frames"] and time.time() - t_wait > 10:
                    print("  belum ada frame+pose setelah 10 s (gambar datang %d). Cek: python pipeline_sawit.py diag" % st.datang)
                    t_wait = time.time()
                time.sleep(0.003)
                continue
            t, bgr, snap, pt, t_arrive = item
            t_proc = time.time()
            row = pose_row(snap)
            dets, touched = pipe.process(bgr, row, t, "live_%06d" % (pipe.n["frames"] + 1))
            logf.write(json.dumps({"t": t, "name": "live_%06d" % pipe.n["frames"], "row": row,
                                   "dets": [[[float(v) for v in d["box"]], int(d["cls"]), float(d["conf"])] for d in dets]}) + "\n")
            logf.flush()
            st.done(t_arrive, (time.time() - t_proc) * 1000, (t - pt) if pt is not None else 0.0, t)
            if args.show or vw is not None:
                fr = draw_frame(bgr, touched, db, t, pipe)
                cv2.putText(fr, "%.1f FPS | terlewat %d/%d" % (st.fps(), st.datang - pipe.n["frames"], st.datang),
                            (6, 452), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                view = compose(fr, draw_map(db, pipe.tmap, pipe.trail, pipe.cam_dir))
                if vw is not None:
                    vw.write(view, t)
                if args.show:
                    cv2.imshow("pipeline live", view)
                    if cv2.waitKey(1) == ord("q"):
                        break
            if time.time() - last_save >= args.simpan_tiap:
                save_outputs(pipe, outdir, {"live": st.summary(pipe.n["frames"])}, quiet=True)
                last_save = time.time()
            if time.time() - last_print >= 10:
                print("  t_sim %.0f s | %.1f FPS | diproses %d/%d | pohon siap %d" % (
                    t, st.fps(), pipe.n["frames"], st.datang, int((pipe.tmap.status() == 2).sum())))
                last_print = time.time()
    except KeyboardInterrupt:
        pass
    logf.close()
    if vw is not None:
        vw.close()
    summ = save_outputs(pipe, outdir, {"live": st.summary(pipe.n["frames"])})
    L = summ["live"]
    print("frame diproses %d dari %d yang datang (terlewat %s) | %s FPS proses | latensi median %s ms, p95 %s ms" % (
        L["frame_diproses"], L["frame_datang"], L["rasio_frame_terlewat"], L["fps_proses_nyata"],
        L["latensi_ms_median"], L["latensi_ms_p95"]))


def run_diag(args):
    """Cek semua prasyarat live dalam satu output + simpan diag_frame.png (proyeksi pohon + deteksi)."""
    import importlib, threading
    hasil = []

    def cek(nama, ok, info=""):
        hasil.append((nama, ok))
        print("[%s] %s%s" % ("OK " if ok else "GAGAL", nama, (" - " + info) if info else ""))

    for mod, saran in (("scipy", "pip install scipy"), ("ultralytics", "pip install ultralytics"),
                       ("google.protobuf", 'pip install "protobuf>=3.20,<5"'),
                       ("gz.transport13", "pakai venv dengan --system-site-packages / apt python3-gz-transport13"),
                       ("gz.msgs10.image_pb2", 'butuh protobuf: pip install "protobuf>=3.20,<5"'),
                       ("gz.msgs10.pose_v_pb2", 'butuh protobuf: pip install "protobuf>=3.20,<5"')):
        try:
            m = importlib.import_module(mod)
            cek("modul " + mod, True, getattr(m, "__version__", "") or os.path.dirname(getattr(m, "__file__", "") or ""))
        except Exception as e:
            cek("modul " + mod, False, "%s: %s (%s)" % (e.__class__.__name__, e, saran))
    try:
        db = TreeDB.from_csv(args.trees); cek("CSV pohon sektor 0", len(db.ids) > 0, "%d pohon, GPS %s" % (len(db.ids), "ada" if db.lat else "TIDAK ada"))
    except SystemExit as e:
        db = None; cek("CSV pohon sektor 0", False, str(e))
    w = os.path.expanduser(args.weights) if args.weights else ""
    if w:
        cek("file bobot YOLO", os.path.isfile(w), w)
    outdir = args.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hasil", "diag_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    try:
        from gz.transport13 import Node
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.pose_v_pb2 import Pose_V
    except Exception as e:
        print("\nRINGKASAN: GAGAL - pesan gz tidak bisa diimpor (%s: %s). Cek topik dilewati." % (e.__class__.__name__, e)); return 1
    lock = threading.Lock()
    S = {"img": 0, "pose": 0, "img_wall": [], "img_sim": [], "names": set(), "poses": {}, "pose_t": None, "last": None, "lag": []}

    def on_pose(msg):
        with lock:
            S["pose"] += 1
            for p in msg.pose:
                S["names"].add(p.name)
                if p.name in POSE_NAMES:
                    S["poses"][POSE_NAMES[p.name]] = (p.position.x, p.position.y, p.position.z,
                                                      p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
            S["pose_t"] = stamp_s(msg)

    def on_image(msg):
        with lock:
            S["img"] += 1; S["img_wall"].append(time.time()); S["img_sim"].append(stamp_s(msg))
            if len(S["poses"]) == 2:
                S["lag"].append(stamp_s(msg) - (S["pose_t"] or 0.0))
                S["last"] = (msg, dict(S["poses"]), stamp_s(msg))

    node = Node()
    cek("subscribe topik pose", bool(node.subscribe(Pose_V, POSE_TOPIC, on_pose)), POSE_TOPIC)
    cek("subscribe topik kamera", bool(node.subscribe(Image, IMG_TOPIC, on_image)), IMG_TOPIC)
    print("mendengarkan %.0f detik..." % args.detik)
    time.sleep(args.detik)
    with lock:
        n_img, n_pose, last, names = S["img"], S["pose"], S["last"], set(S["names"])
        wall, sim, lag = list(S["img_wall"]), list(S["img_sim"]), list(S["lag"])
    cek("pesan pose masuk", n_pose > 0, "%d pesan" % n_pose)
    for nm in POSE_NAMES:
        cek("entitas pose '%s'" % nm, nm in names, "" if nm in names else "nama yang ada: %s" % sorted(names)[:12])
    cek("gambar kamera masuk", n_img > 1, "%d gambar" % n_img)
    if n_img > 1:
        hz_w = (n_img - 1) / max(wall[-1] - wall[0], 1e-6)
        hz_s = (n_img - 1) / max(sim[-1] - sim[0], 1e-6)
        print("      laju kamera: %.1f Hz waktu nyata | %.1f Hz waktu simulasi | RTF ~ %.2f" % (hz_w, hz_s, hz_w / hz_s))
    if lag:
        cek("selisih waktu pose vs gambar", max(abs(x) for x in lag) < 0.2,
            "median %.3f s, maks %.3f s" % (float(np.median(np.abs(lag))), max(abs(x) for x in lag)))
    if last is None:
        print("\nRINGKASAN: tidak ada gambar+pose lengkap. Gazebo jalan (T1) dan world iris_runway?")
        return 1
    msg, snap, t = last
    fmt = getattr(msg, "pixel_format_type", None)
    bgr = decode_image(msg)
    cek("ukuran gambar 640x480", (msg.width, msg.height) == (W_IMG, H_IMG), "%dx%d, %d kanal, pixel_format_type=%s" % (
        msg.width, msg.height, bgr.shape[2] if bgr.ndim == 3 else 1, fmt))
    row = pose_row(snap)
    R, C = cam_pose(row)
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    print("      kamera di x=%.2f y=%.2f z=%.2f, menghadap %.0f derajat (0 = sumbu +x dunia)" % (C[0], C[1], C[2], yaw))
    img = bgr.copy()
    if db is not None:
        n_vis = 0
        for i in range(len(db.ids)):
            pts = np.array([[db.xy[i, 0], db.xy[i, 1], z] for z in (0.0, 3.0, 6.0)])
            u, v, dep = project(pts, R, C)
            if dep.min() <= 0.3:
                continue
            p0, p2 = (int(u[0]), int(v[0])), (int(u[2]), int(v[2]))
            if not (-50 < u[1] < W_IMG + 50):
                continue
            n_vis += 1
            cv2.line(img, p0, p2, (255, 0, 255), 2)
            cv2.putText(img, str(db.ids[i]), (p2[0] + 3, max(10, p2[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        print("      %d batang pohon diproyeksikan (garis ungu = sumbu batang z 0..6 m). Garis harus menempel ke batang di gambar." % n_vis)
    if w and os.path.isfile(w):
        try:
            det = YoloDetector(w, args.imgsz, args.conf)
            det(bgr)                                   # pemanasan
            ms = []
            for _ in range(5):
                t0 = time.time(); dets = det(bgr); ms.append((time.time() - t0) * 1000)
            cek("YOLO jalan", True, "%d deteksi, %.0f ms/frame (median 5x) -> maks ~%.1f FPS" % (len(dets), np.median(ms), 1000 / np.median(ms)))
            for d in dets:
                u, v = center(d["box"])
                a = associate(db, u, v, R, C, args) if db is not None else None
                x0, y0, x1, y1 = [int(x) for x in d["box"]]
                cv2.rectangle(img, (x0, y0), (x1, y1), COL[d["cls"]], 2)
                cv2.putText(img, "%s %.2f %s" % (CLS_NAME[d["cls"]], d["conf"], db.label(a[0])[-4:] if a else "?"),
                            (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL[d["cls"]], 1)
        except Exception as e:
            cek("YOLO jalan", False, "%s: %s" % (e.__class__.__name__, e))
    path = os.path.join(outdir, "diag_frame.png")
    cv2.imwrite(path, img)
    gagal = [n for n, ok in hasil if not ok]
    print("\nRINGKASAN: %s" % ("SEMUA OK - siap menjalankan mode live" if not gagal else "GAGAL: " + "; ".join(gagal)))
    print("gambar cek: %s" % path)
    return 0 if not gagal else 1


# ------------------------------------------------------------------ selftest (data sintetis)
def rot_to_quat(M):
    w = math.sqrt(max(0.0, 1 + M[0, 0] + M[1, 1] + M[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + M[0, 0] - M[1, 1] - M[2, 2])) / 2, M[2, 1] - M[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - M[0, 0] + M[1, 1] - M[2, 2])) / 2, M[0, 2] - M[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - M[0, 0] - M[1, 1] + M[2, 2])) / 2, M[1, 0] - M[0, 1])
    return x, y, z, w


class SynthDetector:
    def __init__(self):
        self.by_file = {}

    def __call__(self, bgr, name=None):
        return [dict(d) for d in self.by_file.get(name, [])]


def make_synth_session(d, look, seed=0, speed=2.0, hz=10.0, stride=3, fruit_z=(3.0, 4.8), fruit_r=(0.30, 0.45), segitiga=False):
    """Kebun sintetis 6x7 pohon, UAV terbang 2 lajur; detektor berisik (miss 12%, salah kelas 8%, FP acak)."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    nx, ny = 6, 7
    tr_rows, fruits = [], []
    for j in range(ny):
        for k in range(nx):
            tid = j * nx + k + 1
            tx, ty = 5.0 + 9.0 * k + (4.5 if segitiga and j % 2 else 0.0), 7.794 * j
            mixed = rng.random() < 0.3
            for f in range(int(rng.integers(3, 9))):
                ang, rad = rng.uniform(0, 2 * math.pi), rng.uniform(*fruit_r)
                ripe = int(mixed and (rng.random() < 0.5 or f == 0))
                fruits.append((tid, tx + rad * math.cos(ang), ty + rad * math.sin(ang), rng.uniform(*fruit_z), ripe))
            tr_rows.append((tid, tx, ty, int(any(fr[4] for fr in fruits if fr[0] == tid))))
    with open(os.path.join(d, "tree_ground_truth_gps.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["tree_id", "x", "y", "z", "sector_x", "sector_y", "ripe_fruits", "latitude", "longitude"])
        for tid, x, y, rp in tr_rows:
            w.writerow([tid, x, y, 0, 0, 0, rp, -7.0 + y / 111320, 112.0 + x / 111320])
    with open(os.path.join(d, "ground_truth.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["fruit_id", "tree_id", "class", "x", "y", "z", "yaw"])
        w.writerows([[n, fr[0], fr[4], fr[1], fr[2], fr[3], 0] for n, fr in enumerate(fruits)])
    FP = np.array([[f[1], f[2], f[3]] for f in fruits]); trunks = [(x, y) for _, x, y, _ in tr_rows]

    def occluded(C, p):
        dd = p - C
        a = dd[0] ** 2 + dd[1] ** 2
        for cx, cy in trunks:
            oc = np.array([C[0] - cx, C[1] - cy]); b = 2 * (dd[:2] @ oc); c = oc @ oc - 0.25 ** 2
            disc = b * b - 4 * a * c
            if disc > 0:
                t = (-b - math.sqrt(disc)) / (2 * a)
                if 0 < t < 1 and 0 <= C[2] + t * dd[2] <= 7.0:
                    return True
        return False

    Rc = {"depan": np.eye(3), "samping": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])}[look]
    qg = rot_to_quat(Rc @ R_SENSOR.T)
    path = []
    for (y0, x_a, x_b, yaw) in ((3.9, -4.0, 56.0, 0.0), (19.5, 56.0, -4.0, math.pi)):
        n = int(abs(x_b - x_a) / speed * hz)
        path += [(x_a + (x_b - x_a) * i / n, y0, yaw) for i in range(n)]
    det, meta_rows, frames_rows = SynthDetector(), [], []
    hdr = ["frame_idx", "file", "epoch", "sim_time"] + ["%s_%s" % (p, k) for p in ("iris", "gimbal") for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    blank = np.zeros((H_IMG, W_IMG, 3), np.uint8)
    for i, (x, y, yaw) in enumerate(path):
        name = "f_%06d.jpg" % (i + 1)
        cv2.imwrite(os.path.join(d, "frames", name), blank)
        qi = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        frames_rows.append([i + 1, name, 1e9 + i / hz, i / hz, x, y, 5.0, *qi, 0.1, 0.0, -0.1, *qg])
        R, C = cam_pose(dict(zip(hdr, frames_rows[-1])))
        u, v, dep = project(FP, R, C)
        dets = []
        for n, f in enumerate(fruits):
            if not (0.8 < dep[n] < 14) or occluded(C, FP[n]):
                continue
            w, h = FX * 0.4 / dep[n], FY * 0.56 / dep[n]
            x0, y0b, x1, y1 = u[n] - w / 2, v[n] - h / 2, u[n] + w / 2, v[n] + h / 2
            cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, W_IMG), max(y0b, 0), min(y1, H_IMG)
            if (cx1 - cx0) * (cy1 - cy0) < 0.6 * w * h or cx1 - cx0 < 8 or cy1 - cy0 < 8:
                continue
            if i % stride == 0:
                meta_rows.append([i + 1, name, "val", n, f[0], f[4], cx0, cy0, cx1, cy1, 1.0])
            if rng.random() < 0.12:
                continue
            cls = f[4] if rng.random() > 0.08 else 1 - f[4]
            jt = rng.normal(0, 1.5, 4)
            dets.append({"box": [cx0 + jt[0], cy0 + jt[1], cx1 + jt[2], cy1 + jt[3]], "cls": int(cls), "conf": float(rng.uniform(0.6, 0.95))})
        if rng.random() < 0.1:
            fx0, fy0 = rng.uniform(0, 600), rng.uniform(0, 440); s = rng.uniform(15, 40)
            dets.append({"box": [fx0, fy0, fx0 + s, fy0 + s], "cls": int(rng.integers(0, 2)), "conf": float(rng.uniform(0.4, 0.6))})
        det.by_file[name] = dets
    with open(os.path.join(d, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(frames_rows)
    with open(os.path.join(d, "meta.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame_idx", "file", "split", "fruit_id", "tree_id", "class", "x0", "y0", "x1", "y1", "visibility"])
        w.writerows(meta_rows)
    return det


def run_selftest(args):
    """3 seed x 2 orientasi kamera x 2 pola kebun; dinilai dari hasil gabungan tingkat track dan pohon."""
    import contextlib, io, tempfile
    print("versi %d | tracking: %s | association: %s" % (
        VERSI, "scipy (Hungarian)" if linear_sum_assignment else "greedy (scipy TIDAK ada)", args.assoc_mode))
    tot = dict.fromkeys(["cocok", "assoc_benar", "track_benar", "TP", "FP", "FN"], 0)
    kebun = (("persegi, buah rendah", {}),
             ("segitiga, buah tinggi", dict(fruit_z=(5.0, 6.65), fruit_r=(0.30, 0.87), segitiga=True)))
    for nama, kw in kebun:
        for look in ("depan", "samping"):
            for seed in (0, 1, 2):
                d = tempfile.mkdtemp(prefix="synth_")
                det = make_synth_session(d, look, seed=seed, **kw)
                a = argparse.Namespace(**vars(args))
                a.sesi, a.trees, a.meta = d, os.path.join(d, "tree_ground_truth_gps.csv"), os.path.join(d, "meta.csv")
                a.setiap, a.video, a.show, a.out, a.pakai_gt, a.weights = 1, False, False, os.path.join(d, "hasil"), False, ""
                with contextlib.redirect_stdout(io.StringIO()):
                    res = run_replay(a, det)
                ac, v = res["deteksi"], res["pohon"]["vs_meta"]
                for k in ("cocok", "assoc_benar", "track_benar"):
                    tot[k] += ac[k]
                for k in ("TP", "FP", "FN"):
                    tot[k] += v[k]
                print("  %-21s %-7s seed %d: per frame %5.1f%% | per track %5.1f%% | pohon siap TP %2d FP %d FN %d" % (
                    nama, look, seed, 100.0 * ac["assoc_benar"] / max(ac["cocok"], 1),
                    100.0 * ac["track_benar"] / max(ac["cocok"], 1), v["TP"], v["FP"], v["FN"]))
    trk = tot["track_benar"] / max(tot["cocok"], 1)
    prec = tot["TP"] / max(tot["TP"] + tot["FP"], 1)
    rec = tot["TP"] / max(tot["TP"] + tot["FN"], 1)
    good = trk >= 0.95 and prec >= 0.95 and rec >= 0.95
    print("\nGABUNGAN: association per track %.1f%% (per frame %.1f%%) | pohon siap precision %.3f recall %.3f (TP %d FP %d FN %d)" % (
        100 * trk, 100.0 * tot["assoc_benar"] / max(tot["cocok"], 1), prec, rec, tot["TP"], tot["FP"], tot["FN"]))
    print("SELFTEST", "LULUS" if good else "GAGAL", "(syarat: per track, precision, recall >= 0.95)")
    return 0 if good else 1


def run_sweep(args):
    """Bandingkan aturan status pohon siap. Deteksi (YOLO atau kotak GT) dihitung sekali lalu dipakai ulang."""
    import contextlib, io, tempfile
    gt = load_meta(os.path.expanduser(args.meta))
    if args.pakai_gt:
        base = GTDetector(gt)
    elif args.weights:
        base = YoloDetector(os.path.expanduser(args.weights), args.imgsz, args.conf)
    else:
        sys.exit("sweep butuh BEST.pt atau --pakai-gt")
    det = CacheDetector(base)
    print("deteksi: %s | setiap %d frame | assoc_h %.1f" % ("kotak GT" if args.pakai_gt else "YOLO " + args.weights, args.setiap, args.assoc_h))
    print("%8s %11s | %4s %3s %3s | %9s %6s | %-16s %-16s" % ("min_ripe", "ripe_margin", "TP", "FP", "FN", "precision", "recall", "FP pohon", "FN pohon"))
    res = []
    for mr in (1, 2, 3):
        for rm in (0.0, 0.2, 0.4, 0.6):
            a = argparse.Namespace(**vars(args))
            a.min_ripe, a.ripe_margin, a.video, a.show, a.rincian = mr, rm, False, False, False
            a.out = tempfile.mkdtemp(prefix="sweep_")
            with contextlib.redirect_stdout(io.StringIO()):
                r = run_replay(a, det)
            v, po = r["pohon"]["vs_meta"], r["pohon"]
            res.append((mr, rm, v))
            print("%8d %11.1f | %4d %3d %3d | %9.3f %6.3f | %-16s %-16s" % (
                mr, rm, v["TP"], v["FP"], v["FN"], v["precision"], v["recall"],
                ",".join(map(str, po["FP_id"]))[:16] or "-", ",".join(map(str, po["FN_id"]))[:16] or "-"))
    f1 = lambda v: 2 * v["precision"] * v["recall"] / max(v["precision"] + v["recall"], 1e-9)
    ok = [x for x in res if x[2]["recall"] >= 0.9]
    best = max(ok or res, key=lambda x: (f1(x[2]), x[2]["precision"], -x[0], -x[1]))
    print("\nusulan (recall >= 0.90 lalu F1 terbesar%s): --min-ripe %d --ripe-margin %.1f  (precision %.3f, recall %.3f)" % (
        "" if ok else "; TIDAK ada yang recall >= 0.90", best[0], best[1], best[2]["precision"], best[2]["recall"]))
    print("CATATAN: pilih aturan di sesi ini, lalu UJI di sesi lain (mis. 2 m/s) supaya tidak overfit.")


def run_ketahanan(args):
    """Kebun sintetis (segitiga, buah tinggi): ukur turunnya kinerja saat frame hilang dan pose UAV berisik."""
    import contextlib, io, tempfile
    kondisi = [("normal", 0.0, 0.0, 0.0), ("frame hilang 30%", 0.3, 0.0, 0.0), ("frame hilang 50%", 0.5, 0.0, 0.0),
               ("posisi +-0.15 m", 0.0, 0.15, 0.0), ("posisi +-0.30 m", 0.0, 0.30, 0.0), ("posisi +-0.50 m", 0.0, 0.50, 0.0),
               ("yaw +-2 derajat", 0.0, 0.0, 2.0), ("gabungan 30%/0.3m/1deg", 0.3, 0.30, 1.0)]
    sesi = []
    for look in ("depan", "samping"):
        for seed in (0, 1, 2):
            d = tempfile.mkdtemp(prefix="tahan_")
            sesi.append((d, make_synth_session(d, look, seed=seed, fruit_z=(5.0, 6.65), fruit_r=(0.30, 0.87), segitiga=True)))
    print("versi %d | %d sesi sintetis | noise posisi/yaw berkorelasi waktu (tau %.0f s), simpangan baku per sumbu" % (VERSI, len(sesi), args.noise_tau))
    print("%-24s | %11s | %9s %6s | %3s %3s %3s" % ("kondisi", "track benar", "precision", "recall", "TP", "FP", "FN"))
    for nama, drop, ps, ys in kondisi:
        tot = dict.fromkeys(["cocok", "track_benar", "TP", "FP", "FN"], 0)
        for k, (d, det) in enumerate(sesi):
            a = argparse.Namespace(**vars(args))
            a.sesi, a.trees, a.meta = d, os.path.join(d, "tree_ground_truth_gps.csv"), os.path.join(d, "meta.csv")
            a.setiap, a.video, a.show, a.out, a.pakai_gt, a.weights = 1, False, False, tempfile.mkdtemp(), False, ""
            a.buang_frame, a.noise_pos, a.noise_yaw, a.seed = drop, ps, ys, 100 + k
            with contextlib.redirect_stdout(io.StringIO()):
                r = run_replay(a, det)
            tot["cocok"] += r["deteksi"]["cocok"]; tot["track_benar"] += r["deteksi"]["track_benar"]
            for x in ("TP", "FP", "FN"):
                tot[x] += r["pohon"]["vs_meta"][x]
        print("%-24s | %10.1f%% | %9.3f %6.3f | %3d %3d %3d" % (
            nama, 100.0 * tot["track_benar"] / max(tot["cocok"], 1), tot["TP"] / max(tot["TP"] + tot["FP"], 1),
            tot["TP"] / max(tot["TP"] + tot["FN"], 1), tot["TP"], tot["FP"], tot["FN"]))


def run_noise(args):
    """Sapuan galat GPS/yaw: satu rekaman, YOLO sekali, lalu semua kombinasi galat (331 percobaan)."""
    import contextlib, io, shutil, tempfile
    gt = load_meta(os.path.expanduser(args.meta))
    if args.pakai_gt:
        base = GTDetector(gt)
    elif args.weights:
        base = YoloDetector(os.path.expanduser(args.weights), args.imgsz, args.conf)
    else:
        sys.exit("noise butuh BEST.pt atau --pakai-gt")
    det = CacheDetector(base)
    # (mode, galat posisi m, galat yaw derajat, jumlah seed)
    plan = [("white", 0.0, 0.0, 1)]
    plan += [("white", p, 0.0, 10) for p in (0.3, 0.75, 1.5, 2.0, 3.0)]
    plan += [("white", 0.0, y, 10) for y in (2, 3, 5, 10)]
    plan += [("white", 1.5, 3, 10), ("white", 3.0, 5, 10)]
    plan += [("offset", p, 0.0, 20) for p in (0.3, 0.75, 1.5, 2.0, 3.0)]
    plan += [("offset", 0.0, y, 20) for y in (2, 3, 5, 10)]
    plan += [("offset", 1.5, 3, 20), ("offset", 3.0, 5, 20)]
    total = sum(n for *_, n in plan)
    outdir = os.path.expanduser(args.out) if args.out else os.path.join(os.path.expanduser(args.sesi), "hasil_noise")
    os.makedirs(outdir, exist_ok=True)
    fcsv = os.path.join(outdir, "noise_hasil.csv")
    cols = ["mode", "pos_sd", "yaw_sd", "seed", "TP", "FP", "FN", "precision", "recall", "track_benar_pct", "siap_diprediksi"]
    done = set()
    if os.path.exists(fcsv):
        for r in csv.DictReader(open(fcsv)):
            done.add((r["mode"], float(r["pos_sd"]), float(r["yaw_sd"]), int(r["seed"])))
        print("melanjutkan: %d percobaan sudah ada" % len(done))
    else:
        csv.writer(open(fcsv, "w", newline="")).writerow(cols)
    tmp = tempfile.mkdtemp(prefix="noise_")
    n, t0 = 0, time.time()
    print("versi %d | %d percobaan | setiap %d frame | hasil: %s" % (VERSI, total, args.setiap, fcsv))
    for mode, ps, ys, ns in plan:
        for seed in range(ns):
            n += 1
            if (mode, float(ps), float(ys), seed) in done:
                continue
            a = argparse.Namespace(**vars(args))
            a.video, a.show, a.rincian, a.out = False, False, False, tmp
            a.noise_mode, a.noise_pos, a.noise_yaw, a.seed, a.buang_frame = mode, ps, ys, 1000 + seed, 0.0
            with contextlib.redirect_stdout(io.StringIO()):
                r = run_replay(a, det)
            v, d = r["pohon"]["vs_meta"], r["deteksi"]
            with open(fcsv, "a", newline="") as f:
                csv.writer(f).writerow([mode, ps, ys, seed, v["TP"], v["FP"], v["FN"], v["precision"], v["recall"],
                                        round(100.0 * d["track_benar"] / max(d["cocok"], 1), 1), v["diprediksi_siap"]])
            if n % 10 == 0 or n == total:
                el = time.time() - t0
                print("  %d/%d  (%.0f s lewat)  terakhir: %s pos %.2f yaw %.0f seed %d -> P %.3f R %.3f" % (
                    n, total, el, mode, ps, ys, seed, v["precision"], v["recall"]))
    shutil.rmtree(tmp, ignore_errors=True)
    ringkas_noise(fcsv, outdir)


def ringkas_noise(fcsv, outdir):
    rows = list(csv.DictReader(open(fcsv)))
    grp = {}
    for r in rows:
        grp.setdefault((r["mode"], float(r["pos_sd"]), float(r["yaw_sd"])), []).append(r)
    fs = lambda k: [float(x[k]) for x in grp_rows]
    out = []
    print("\n%-7s %6s %6s %3s | %-17s | %-17s | %6s" % ("mode", "pos m", "yaw d", "n", "recall rata (sd)", "presisi rata (sd)", "R min"))
    for key in sorted(grp, key=lambda k: (k[0] != "white", k[1] > 0 and k[2] > 0, k[1], k[2])):
        grp_rows = grp[key]
        R, Pn = np.array(fs("recall")), np.array(fs("precision"))
        out.append([key[0], key[1], key[2], len(R), R.mean(), R.std(), Pn.mean(), Pn.std(), R.min(), Pn.min()])
        print("%-7s %6.2f %6.1f %3d | %.3f (%.3f)     | %.3f (%.3f)     | %.3f" % (key[0], key[1], key[2], len(R), R.mean(), R.std(), Pn.mean(), Pn.std(), R.min()))
    with open(os.path.join(outdir, "noise_ringkas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "pos_sd", "yaw_sd", "n", "recall_mean", "recall_sd", "presisi_mean", "presisi_sd", "recall_min", "presisi_min"])
        w.writerows([[x[0], x[1], x[2], x[3]] + ["%.4f" % v for v in x[4:]] for x in out])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11, 7))
        for j, (nama, idx, cond, lab) in enumerate([("posisi", 1, lambda x: x[2] == 0, "galat posisi (m, simpangan baku)"),
                                                      ("yaw", 2, lambda x: x[1] == 0, "galat yaw (derajat, simpangan baku)")]):
            for i, (metrik, mi, si) in enumerate([("recall", 4, 5), ("presisi", 6, 7)]):
                for mode, c in (("white", "tab:blue"), ("offset", "tab:red")):
                    pts = sorted([x for x in out if x[0] == mode and cond(x)], key=lambda x: x[idx])
                    if not pts:
                        continue
                    ax[i][j].errorbar([p[idx] for p in pts], [p[mi] for p in pts], yerr=[p[si] for p in pts],
                                      marker="o", capsize=3, color=c, label={"white": "white noise", "offset": "offset tetap"}[mode])
                ax[i][j].set_xlabel(lab); ax[i][j].set_ylabel(metrik); ax[i][j].set_ylim(0, 1.05); ax[i][j].grid(alpha=.3)
                ax[i][j].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "noise_grafik.png"), dpi=130)
        print("grafik: %s" % os.path.join(outdir, "noise_grafik.png"))
    except Exception as e:
        print("grafik dilewati:", e)
    print("tabel : %s" % os.path.join(outdir, "noise_ringkas.csv"))


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p):
        p.add_argument("--trees", default="", help="tree_ground_truth(_gps).csv (otomatis dicari kalau kosong)")
        p.add_argument("--conf", type=float, default=0.4, help="ambang confidence YOLO")
        p.add_argument("--imgsz", type=int, default=640)
        p.add_argument("--assoc-h", dest="assoc_h", type=float, default=1.0, help="jarak horizontal maks sinar ke batang (m)")
        p.add_argument("--z-lo", dest="z_lo", type=float, default=0.3, help="tinggi minimum titik buah pada batang (m)")
        p.add_argument("--z-hi", dest="z_hi", type=float, default=30.0, help="tinggi maksimum (m); default praktis tanpa batas")
        p.add_argument("--pilih", choices=("depan", "h"), default="h", help="aturan memilih pohon per frame")
        p.add_argument("--assoc-mode", dest="assoc_mode", choices=("multi", "frame"), default="multi",
                       help="multi = pohon yang konsisten jadi kandidat di semua frame track (tanpa perlu tinggi buah)")
        p.add_argument("--min-hits", dest="min_hits", type=int, default=3, help="deteksi minimal agar track terkonfirmasi")
        p.add_argument("--min-ripe-hits", dest="min_ripe_hits", type=int, default=3, help="deteksi siap minimal agar track dianggap siap")
        p.add_argument("--min-ripe", dest="min_ripe", type=int, default=1, help="track siap minimal agar pohon berstatus siap")
        p.add_argument("--ripe-margin", dest="ripe_margin", type=float, default=0.0,
                       help="keyakinan Tree ID minimal (0-1) agar track siap boleh menandai pohon")
        p.add_argument("--max-lost", dest="max_lost", type=float, default=1.0, help="detik simulasi sebelum track dibuang")
        p.add_argument("--iou-min", dest="iou_min", type=float, default=0.05)
        p.add_argument("--dist-gate", dest="dist_gate", type=float, default=0.6)
        p.add_argument("--dt-nominal", dest="dt_nominal", type=float, default=0.1, help="selang frame normal (detik simulasi)")
        p.add_argument("--out", default="")

    def gangguan(p):
        p.add_argument("--buang-frame", dest="buang_frame", type=float, default=0.0, help="peluang frame dibuang (uji ketahanan)")
        p.add_argument("--noise-pos", dest="noise_pos", type=float, default=0.0, help="simpangan baku galat posisi UAV (m)")
        p.add_argument("--noise-yaw", dest="noise_yaw", type=float, default=0.0, help="simpangan baku galat yaw UAV (derajat)")
        p.add_argument("--noise-tau", dest="noise_tau", type=float, default=5.0, help="konstanta waktu galat (s simulasi), mode gm")
        p.add_argument("--noise-mode", dest="noise_mode", choices=("gm", "white", "offset"), default="gm",
                       help="white = acak tiap frame | offset = geseran tetap + goyangan kecil | gm = berkorelasi waktu (v8)")
        p.add_argument("--noise-wobble", dest="noise_wobble", type=float, default=0.3, help="goyangan kecil mode offset (m dan derajat)")
        p.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("selftest", help="uji sintetis tanpa Gazebo/YOLO"); common(s)
    k = sub.add_parser("kalibrasi", help="sapu assoc_h dengan kotak ground truth"); common(k)
    k.add_argument("sesi"); k.add_argument("--meta", required=True)
    k.add_argument("--setiap", type=int, default=3, help="samakan dengan --setiap buat_label_yolo.py (default 3)")
    r = sub.add_parser("replay", help="putar ulang sesi rekaman"); common(r)
    r.add_argument("sesi"); r.add_argument("weights", nargs="?", default="")
    r.add_argument("--meta", default="", help="meta.csv dari buat_label_yolo.py (untuk evaluasi)")
    r.add_argument("--setiap", type=int, default=1)
    r.add_argument("--pakai-gt", dest="pakai_gt", action="store_true", help="kotak GT sebagai deteksi (tanpa YOLO)")
    r.add_argument("--video", action="store_true"); r.add_argument("--show", action="store_true")
    r.add_argument("--rincian", action="store_true", help="tampilkan track penyebab pohon FP/FN"); gangguan(r)
    w = sub.add_parser("sweep", help="bandingkan aturan pohon siap (min_ripe x ripe_margin)"); common(w); gangguan(w)
    w.add_argument("sesi"); w.add_argument("weights", nargs="?", default="")
    w.add_argument("--meta", required=True); w.add_argument("--setiap", type=int, default=3)
    w.add_argument("--pakai-gt", dest="pakai_gt", action="store_true")
    nz = sub.add_parser("noise", help="sapuan galat GPS/yaw (white dan offset) dari satu rekaman"); common(nz); gangguan(nz)
    nz.add_argument("sesi"); nz.add_argument("weights", nargs="?", default="")
    nz.add_argument("--meta", required=True); nz.add_argument("--setiap", type=int, default=3)
    nz.add_argument("--pakai-gt", dest="pakai_gt", action="store_true")
    kt = sub.add_parser("ketahanan", help="uji sintetis frame hilang + noise pose"); common(kt)
    kt.add_argument("--noise-tau", dest="noise_tau", type=float, default=5.0)
    dg = sub.add_parser("diag", help="cek Gazebo, topik, pose, YOLO sebelum live"); common(dg)
    dg.add_argument("weights", nargs="?", default=""); dg.add_argument("--detik", type=float, default=5.0)
    l = sub.add_parser("live", help="langsung dari kamera Gazebo"); common(l)
    l.add_argument("weights"); l.add_argument("--no-show", dest="show", action="store_false")
    l.add_argument("--video", action="store_true", help="simpan pipeline.mp4 (kamera + peta)")
    l.add_argument("--simpan-tiap", dest="simpan_tiap", type=float, default=2.0, help="tulis ulang target_pohon.csv tiap N detik")
    a = ap.parse_args()
    if a.mode == "selftest":
        sys.exit(run_selftest(a))
    elif a.mode == "kalibrasi":
        run_kalibrasi(a)
    elif a.mode == "replay":
        run_replay(a)
    elif a.mode == "sweep":
        run_sweep(a)
    elif a.mode == "noise":
        run_noise(a)
    elif a.mode == "ketahanan":
        run_ketahanan(a)
    elif a.mode == "diag":
        sys.exit(run_diag(a))
    else:
        run_live(a)


if __name__ == "__main__":
    main()
