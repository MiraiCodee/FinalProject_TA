"""Data pohon (ground truth asli), validasi, dan pembagian 10 blok harian @ ±100 ha.

Format asli tree_ground_truth.csv:
  tree_id,x,y,z,row,sector_x,sector_y,tree_class,ripe_fruits,total_fruits,cluster_yaw
Baris pohon sejajar sumbu x (y konstan per baris), jarak baris 7,794 m, jarak pohon 9 m.
1 "fruit" di data = 1 tandan.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQ_COLS = ["tree_id", "x", "y", "row", "sector_x", "sector_y", "tree_class",
            "ripe_fruits", "total_fruits"]


def load_trees(cfg):
    p = Path(cfg["data"]["dir"]) / cfg["data"]["trees_csv"]
    if not p.exists():
        raise FileNotFoundError(
            f"{p} tidak ditemukan. Salin tree_ground_truth.csv ke folder data/ "
            "atau ubah data.dir di config.yaml (contoh ../aset/data).")
    df = pd.read_csv(p)
    miss = [c for c in REQ_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"Kolom hilang di {p.name}: {miss}")
    mx = int(cfg["data"]["max_ripe_per_tree"])
    df["ripe_bunches"] = np.minimum(df["ripe_fruits"].to_numpy(), mx).astype(int)
    df["ripe"] = df["ripe_bunches"] > 0
    tgt = cfg["data"].get("ripe_target_frac")
    if tgt is not None:                      # kurangi pohon matang secara acak (seed tetap)
        n_keep = int(round(float(tgt) * len(df)))
        idx = np.flatnonzero(df["ripe"].to_numpy())
        if n_keep < len(idx):
            rng = np.random.default_rng([cfg["seed"], 11])
            drop = rng.choice(idx, size=len(idx) - n_keep, replace=False)
            df.loc[df.index[drop], "ripe_bunches"] = 0
            df["ripe"] = df["ripe_bunches"] > 0
    return df


def validate_with_sectors(cfg, df):
    """Cocokkan jumlah pohon/tandan per sektor dengan sector_index.csv."""
    p = Path(cfg["data"]["dir"]) / cfg["data"]["sector_csv"]
    sec = pd.read_csv(p)
    g = df.groupby(["sector_x", "sector_y"]).agg(
        tree_count=("tree_id", "size"),
        mixed_trees=("tree_class", lambda s: int((s == "mixed").sum())),
        ripe_fruits=("ripe_fruits", "sum"),
        total_fruits=("total_fruits", "sum")).reset_index()
    m = sec.merge(g, on=["sector_x", "sector_y"], how="outer", suffixes=("_idx", "_gt")).fillna(0)
    cols = ["tree_count", "mixed_trees", "ripe_fruits", "total_fruits"]
    mism = int(sum((m[f"{c}_idx"] != m[f"{c}_gt"]).sum() for c in cols))
    return {"sektor_index": len(sec), "sektor_data": len(g), "mismatch": mism,
            "pohon": len(df), "pohon_campuran": int((df.tree_class == "mixed").sum()),
            "tandan_matang_asli": int(df.ripe_fruits.sum()),
            "pohon_matang_maks1": int(df.ripe.sum())}


def row_spacing(df):
    ys = np.sort(df.groupby("row").y.first().to_numpy())
    return float(np.median(np.diff(ys)))


def estate_bounds(df, cfg):
    sp = cfg["data"]["tree_spacing_m"]
    rs = row_spacing(df)
    return (df.x.min() - sp / 2, df.x.max() + sp / 2,
            df.y.min() - rs / 2, df.y.max() + rs / 2)


@dataclass
class Block:
    day: int
    col: int
    rowb: int
    x0: float
    x1: float
    y0: float
    y1: float
    trees: pd.DataFrame          # pohon di blok (index ulang 0..n-1)
    row_spacing: float

    @property
    def area_ha(self):
        return (self.x1 - self.x0) * (self.y1 - self.y0) / 1e4

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


def make_blocks(df, cfg):
    """Grid 5x2 dalam meter (potongan jatuh di antara baris/pohon).
    Hari 1 = blok kiri-bawah (berisi S_000_000); urutan baris bawah kiri->kanan, lalu atas."""
    nc, nr = cfg["blocks"]["n_cols"], cfg["blocks"]["n_rows"]
    X0, X1, Y0, Y1 = estate_bounds(df, cfg)
    xs = np.linspace(X0, X1, nc + 1)
    ys = np.linspace(Y0, Y1, nr + 1)
    rs = row_spacing(df)
    ci = np.clip(np.searchsorted(xs, df.x.to_numpy(), side="right") - 1, 0, nc - 1)
    ri = np.clip(np.searchsorted(ys, df.y.to_numpy(), side="right") - 1, 0, nr - 1)
    blocks = []
    day = 0
    for r in range(nr):
        for c in range(nc):
            day += 1
            sel = (ci == c) & (ri == r)
            t = df[sel].reset_index(drop=True)
            blocks.append(Block(day, c, r, xs[c], xs[c + 1], ys[r], ys[r + 1], t, rs))
    return blocks


def min_gap_to_cut(df, blocks):
    """Jarak terdekat pohon ke garis potong (harus > 0: potongan di antara pohon)."""
    gx = min(min(abs(df.x - b.x1).min(), abs(df.x - b.x0).min()) for b in blocks)
    gy = min(min(abs(df.y - b.y1).min(), abs(df.y - b.y0).min()) for b in blocks)
    return float(gx), float(gy)


def serpentine_order(trees):
    """Urutan zigzag S0: per pasangan baris (lorong), pohon diurutkan menurut x,
    sehingga pemanen bergantian kiri-kanan; arah berbalik tiap lorong.
    Mengembalikan indeks pohon (posisi baris di DataFrame blok)."""
    rows = np.sort(trees.row.unique())
    lane_of_row = {r: k // 2 for k, r in enumerate(rows)}
    lane = trees.row.map(lane_of_row).to_numpy()
    x = trees.x.to_numpy()
    key_x = np.where(lane % 2 == 0, x, -x)
    order = np.lexsort((key_x, lane))
    return order


def detection(trees, recall, precision, seed, day):
    """Deteksi dengan common random numbers: u_fn & urutan FP tetap per blok,
    sehingga recall berbeda memakai undian yang sama.
    Mengembalikan (target_mask, tp_mask, fn_mask, fp_mask)."""
    rng = np.random.default_rng([seed, 7, day])
    n = len(trees)
    u = rng.random(n)
    fp_rank = rng.permutation(n)
    ripe = trees.ripe.to_numpy()
    tp = ripe & (u < recall)
    fn = ripe & ~tp
    n_fp = int(round(tp.sum() * (1 - precision) / precision)) if precision < 1 else 0
    cand = fp_rank[~ripe[fp_rank]]
    fp = np.zeros(n, bool)
    fp[cand[:n_fp]] = True
    return tp | fp, tp, fn, fp
