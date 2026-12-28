#!/usr/bin/env python3
"""Bandingkan pelacak buku dan BoT-SORT pada satu rekaman.
Pakai: python bandingkan.py [FOLDER] [--seed 30]"""
import argparse, collections, json, os, time
from multiprocessing import Pool
import numpy as np
from pelacak_botsort import P, PEMETAAN, DIAM, SKOR_VOTING, TrackerBoTSORT, TrackerBuku
import koreksi as I, config as PRM

VERSI = {"buku": "Pelacak buku", "bot": "BoT-SORT", "bot_tanpa_gmc": "BoT-SORT tanpa koreksi gerak kamera"}
R_BUKU = 0.1629              # R, T = 10 s
FRUIT_W, FRUIT_H = 0.40, 0.56   # ukuran tandan (m)
WARP, PipelineAsli = {}, P.Pipeline
AKTIF = ["buku"]


class PipelineLog(PipelineAsli):
    def process(self, bgr, row, t, name=None):
        if AKTIF[0] != "buku":
            self.tracker.warp_siap = WARP[name] if AKTIF[0] == "bot" else DIAM
        return super().process(bgr, row, t, name)


P.Pipeline = PipelineLog


def pasang(v):
    AKTIF[0] = v
    P.Tracker = TrackerBuku if v == "buku" else TrackerBoTSORT


def siapkan(folder):
    """Muat rekaman BoT-SORT ke koreksi.py."""
    with open(os.path.join(folder, "log_lengkap.jsonl")) as f:
        baris = f.read().splitlines()
    recs = []
    for i, b in enumerate(baris):
        try:
            recs.append(json.loads(b))
        except ValueError:
            if i < len(baris) - 1:           # baris terakhir bisa terpotong
                raise
    WARP.update({r["name"]: np.array(r["warp"], float) for r in recs})
    I.det = I.O.LogDetector(recs)                       # skor >= 0,1
    I.recs = [dict(r, dets=[d for d in r["dets"] if d[2] >= SKOR_VOTING]) for r in recs]   # skor >= 0,4 untuk grid
    I.t = np.array([r["t"] for r in recs])


def satu_seed(s):
    e, rows = I.galat(s); _, C, _ = I.koreksi(e, rows, R_BUKU); out = []
    for v in VERSI:
        pasang(v)
        out += [dict(pelacak=v, seed=s, metode=m, **I.evaluasi(e, rows, c)) for m, c in C.items()]
    return out


def kunci_buah(sdf):
    """Tandan asli untuk tiap deteksi."""
    import xml.etree.ElementTree as ET
    from scipy.optimize import linear_sum_assignment
    from overlay_pohon import project
    buah, batang = [], []
    for inc in ET.parse(sdf).getroot().find("world").findall("include"):
        q = [float(x) for x in inc.findtext("pose").split()]
        if "palm_fruit" in inc.findtext("uri"):
            buah.append(q)
        elif "palm_tree" in inc.findtext("uri"):
            batang.append(q[:2])
    buah, batang = np.array(buah), np.array(batang); F, yaw = buah[:, :3], buah[:, 5]
    ex, ez = np.c_[np.cos(yaw), np.sin(yaw), 0 * yaw], np.array([0, 0, 1.0])
    sudut = np.stack([F + a * FRUIT_W / 2 * ex + b * FRUIT_H / 2 * ez for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1)

    def tertutup(C, T):
        d = T - C; a = (d[:, :2] ** 2).sum(1)[:, None]; oc = C[:2] - batang
        q = 2 * d[:, :2] @ oc.T; c = (oc ** 2).sum(1) - 0.25 ** 2; disc = q * q - 4 * a * c
        s = np.where(disc > 0, (-q - np.sqrt(np.maximum(disc, 0))) / (2 * a), -1); z = C[2] + s * d[:, 2:3]
        return ((disc > 0) & (s > 0) & (s < 0.999) & (z > 0) & (z < 5)).any(1)

    kunci, n, cocok = {}, 0, 0
    for r in I.recs:
        D = np.array([d[0] for d in r["dets"]], float); g = [-1] * len(D); kunci[r["name"]] = g; n += len(D)
        R, C = P.cam_pose(r["row"]); k = np.where(np.linalg.norm(F - C, axis=1) < 60)[0]
        u, v, x = (q.reshape(-1, 4) for q in project(sudut[k].reshape(-1, 3), R, C))
        o = x.min(1) > 0.3; k, u, v = k[o], u[o], v[o]
        B = np.c_[u.min(1).clip(0, P.W_IMG), v.min(1).clip(0, P.H_IMG), u.max(1).clip(0, P.W_IMG), v.max(1).clip(0, P.H_IMG)]
        o = (B[:, 2] - B[:, 0] > 2) & (B[:, 3] - B[:, 1] > 2); k, B = k[o], B[o]
        if len(k):
            o = ~tertutup(C, F[k]); k, B = k[o], B[o]
        if len(k) and len(D):
            M = P.iou_matrix(D, B)
            for i, j in zip(*linear_sum_assignment(-M)):
                if M[i, j] >= 0.5:
                    g[i] = int(k[j]); cocok += 1
    return kunci, 100 * cocok / max(n, 1)


def tanpa_error(v, kunci, jeda=3.0):
    """Hasil tanpa error GPS dan kualitas ID buah."""
    from scipy.optimize import linear_sum_assignment
    pasang(v); pipe = P.Pipeline(I.db, I.det, I.par); per, semua, berid, ms = collections.defaultdict(list), 0, 0, []
    for r in I.recs:
        t0 = time.perf_counter(); dets, _ = pipe.process(None, r["row"], r["t"], r["name"]); ms.append(time.perf_counter() - t0)
        dets = [d for d in dets if d["conf"] >= SKOR_VOTING]; semua += len(dets)
        for d, g in zip(dets, kunci[r["name"]]):
            tid = d["_track"].id if d.get("_track") is not None else None; berid += tid is not None
            if g >= 0:
                per[g].append((r["t"], tid))
    kunjungan = []
    for q in per.values():
        kunjungan.append([q[0]])
        for a, b in zip(q, q[1:]):
            if b[0] - a[0] > jeda:
                kunjungan.append([])
            kunjungan[-1].append(b)
    putus = utuh = 0; pas = collections.Counter()
    for n, seg in enumerate(kunjungan):
        s = [i for _, i in seg if i is not None]; utuh += len(set(s)) == 1
        putus += sum(a != b for a, b in zip(s, s[1:])); pas.update((n, i) for i in s)
    kolom = {i: j for j, i in enumerate(sorted({i for _, i in pas}))}; M = np.zeros((len(kunjungan), max(len(kolom), 1)))
    for (n, i), c in pas.items():
        M[n, kolom[i]] = c
    a, b = linear_sum_assignment(-M); jml = sum(map(len, kunjungan))
    tp, fp, fn, pr, rc, _ = I.O.metrik(pipe); st = pipe.tmap.status(); benar = np.array(I.db.ripe_gt) > 0
    return {"Pohon matang ketemu": "%d dari %d" % (tp, tp + fn), "Salah tandai": fp, "Precision / recall": "%.3f / %.3f" % (pr, rc),
            "Pohon terlewat": ", ".join(I.db.label(i) for i in np.where(benar & (st != 2))[0]) or "-",
            "IDF1": "%.3f" % (2 * M[a, b].sum() / max(sum(pas.values()) + jml, 1)), "ID putus": putus,
            "Kunjungan dengan 1 ID": "%.1f%%" % (100 * utuh / max(len(kunjungan), 1)),
            "Deteksi tanpa ID": "%.1f%%" % (100 * (semua - berid) / max(semua, 1)),
            "Jumlah ID dibuat": len(pipe.tracker.all), "Waktu asosiasi + pelacak per frame": "%.1f ms" % (1000 * np.mean(ms))}


def tabel(judul, baris):
    s = "\n## %s\n\n| | %s |\n|%s\n" % (judul, " | ".join(VERSI.values()), " --- |" * (len(VERSI) + 1))
    return s + "".join("| %s | %s |\n" % (k, " | ".join(map(str, v))) for k, v in baris)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=I.DATA_ACUAN); ap.add_argument("--seed", type=int, default=0, help="jumlah seed error GPS, maksimal 30")
    ap.add_argument("--proses", type=int, default=4)
    a = ap.parse_args(); folder = os.path.abspath(os.path.expanduser(a.folder))
    siapkan(folder); dt = np.diff(I.t)
    kunci, persen = kunci_buah(os.path.join(PEMETAAN, "simulasi", "gazebo", "sawit_2x2.sdf"))
    o = ["# Perbandingan pelacak buah\n\nRekaman %s: %d frame, selang antar frame median %.2f s, terlama %.2f s.\n" % (
        os.path.basename(folder), len(I.recs), np.median(dt), dt.max()),
        "Deteksi yang cocok dengan tandan asli di world: %.1f%%.\n" % persen]
    if persen < 90:
        o.append("PERINGATAN: kecocokan di bawah 90%, world yang diterbangkan mungkin berbeda. Baris ID jangan dipakai.\n")
    T = {v: tanpa_error(v, kunci) for v in VERSI}
    o.append(tabel("Tanpa error GPS", [(k, [T[v][k] for v in VERSI]) for k in T["buku"]]))
    if a.seed:
        seeds = PRM.SEED_UJI[:a.seed]; t0 = time.time(); L = []
        with Pool(a.proses, initializer=siapkan, initargs=(folder,)) as p, open(os.path.join(folder, "semua_seed.jsonl"), "w") as f:
            for n, x in enumerate(p.imap(satu_seed, seeds), 1):
                L += x; f.writelines(json.dumps(r) + "\n" for r in x); f.flush()
                print("seed %d dari %d selesai, %.0f s" % (n, len(seeds), time.time() - t0), flush=True)
        for judul, k in (("Recall", "R"), ("Precision", "P")):
            sel = lambda v, m: [r[k] for r in L if r["pelacak"] == v and r["metode"] == m]
            o.append(tabel("%s, %d seed error GPS (rata-rata ± SD)" % (judul, len(seeds)), [
                (nama, ["%.3f ± %.3f" % (np.mean(sel(v, m)), np.std(sel(v, m), ddof=1) if len(seeds) > 1 else 0) for v in VERSI])
                for m, nama in PRM.METODE.items()]))
    teks = "".join(o)
    with open(os.path.join(folder, "HASIL_PERBANDINGAN.md"), "w", encoding="utf-8") as f:
        f.write(teks)
    print(teks); print("disimpan di", os.path.join(folder, "HASIL_PERBANDINGAN.md"))


if __name__ == "__main__":
    main()
