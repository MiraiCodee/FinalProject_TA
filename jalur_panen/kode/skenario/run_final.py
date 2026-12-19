"""Pembungkus run_all.py untuk skenario akhir (modul sim/ tidak diubah).

Contoh:
  python3 skenario/run_final.py --T 10 --out T10 [--seed 144] [--cepat] [harvest.walk_mps=1.0 ...]

- --out relatif ditaruh di skenario/<out>; diteruskan ke run_all sebagai --out absolut.
- Argumen sisa berbentuk KUNCI=NILAI diteruskan sebagai --set; argumen sisa yang diawali "--"
  (mis. --cepat, --tanpa-laporan-akhir) diteruskan apa adanya ke run_all.
- T blok: n_cols x n_rows (7->7x1, 8->4x2, 9->3x3, 10->5x2), days_per_cycle=T, cycles_per_month=30/T.
- blocks.target_ha = luas bbox kebun / T (luas tepat tiap blok, karena blok = grid linspace pada
  estate_bounds: (xmax-xmin+jarak_pohon) x (ymax-ymin+jarak_baris) / 1e4 / T), agar assert run_all lolos.
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _patch  # noqa: E402  (juga menambahkan folder kode/ ke sys.path)


def estate_area_ha(cfg_path=None):
    """Luas bbox kebun (ha) persis seperti estate_bounds dipakai make_blocks."""
    from sim.config import load_config
    from sim.field import estate_bounds, load_trees
    cfg = load_config(cfg_path)
    df = load_trees(cfg)               # ripe tidak berpengaruh pada luas
    X0, X1, Y0, Y1 = estate_bounds(df, cfg)
    return (X1 - X0) * (Y1 - Y0) / 1e4


def build_sets(T, seed, extra, cfg_path=None, grid="utama"):
    nc, nr = (_patch.GRID_JALUR if grid == "jalur" else _patch.GRID)[T]
    area = estate_area_ha(cfg_path)
    sets = {"seed": int(seed)}
    sets.update(_patch.FIXED_SETS)
    sets.update({"blocks.n_cols": nc, "blocks.n_rows": nr, "blocks.days_per_cycle": T,
                 "blocks.target_ha": float(area) / T, "economics.cycles_per_month": 30.0 / T})
    for it in extra:                   # KUNCI=NILAI dari pengguna menang terakhir
        k, _, v = it.partition("=")
        sets[k.strip()] = yaml.safe_load(v)
    return sets, area


def main():
    ap = argparse.ArgumentParser(description="Rerun akhir S0/S1 dengan T blok, Bernoulli, 8 titik kumpul")
    ap.add_argument("--T", type=int, required=True, choices=sorted(_patch.GRID))
    ap.add_argument("--out", required=True, help="folder keluaran (relatif -> skenario/<out>)")
    ap.add_argument("--seed", type=int, default=144)
    ap.add_argument("--config", default=None)
    ap.add_argument("--grid", choices=["utama", "jalur"], default="utama",
                    help="bentuk blok: utama = _patch.GRID (bawaan); jalur = percobaan T kolom x 1 baris (_patch.GRID_JALUR)")
    ap.add_argument("--s0-matang-s", type=float, default=None,
                    help="varian: waktu periksa pohon matang di S0 (detik), mis. 9; pohon tidak matang tetap check_s")
    ap.add_argument("--jeda-bantu-menit", type=float, default=None,
                    help="varian: jeda koordinasi (menit) per pindahan saling bantu (butuh harvest.work_sharing=true)")
    ap.add_argument("--jeda-acak-menit", type=float, nargs=2, default=None, metavar=("MIN", "MAKS"),
                    help="varian: jeda koordinasi ~ Uniform(MIN, MAKS) menit per pindahan, rng [seed, 3030, hari, n]")
    ap.add_argument("--jeda-per-metode", type=float, nargs=2, default=None, metavar=("S0", "S1"),
                    help="varian: jeda koordinasi tetap per metode (menit) per pindahan")
    args, rest = ap.parse_known_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = _patch.HERE / out
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    flags = [a for a in rest if a.startswith("--")]
    kv = [a for a in rest if not a.startswith("--")]
    bad = [a for a in kv if "=" not in a]
    if bad:
        ap.error(f"argumen tidak dikenal (harus KUNCI=NILAI atau --opsi run_all): {bad}")
    sets, area = build_sets(args.T, args.seed, kv, args.config, args.grid)

    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method("fork")
    if mp.get_start_method() != "fork":
        raise SystemExit("Butuh start method 'fork' agar patch ikut ke proses pekerja Pool.")

    import run_all
    _patch.install(args.T, args.seed, run_all_module=run_all)
    extra = (args.s0_matang_s - sets["harvest.check_s"]) if args.s0_matang_s is not None else 0.0
    _patch.install_s0_ripe_extra(extra)
    pm = None if args.jeda_per_metode is None else {"S0": args.jeda_per_metode[0], "S1": args.jeda_per_metode[1]}
    if args.jeda_bantu_menit is not None or args.jeda_acak_menit is not None or pm is not None:
        _patch.install_coord_delay(args.jeda_bantu_menit or 0.0, args.jeda_acak_menit, args.seed, pm)

    # titik kumpul & metadata (memakai cfg + loader yang sudah dipatch, tanpa simulasi)
    from sim.field import make_blocks
    cfg = run_all.make_cfg(args.config, str(out), sets)
    blocks = make_blocks(run_all.load_trees(cfg), cfg)
    _patch.write_points_csv(blocks, out / "titik_kumpul.csv")
    import pandas as pd
    pd.concat([b.trees.assign(blok=b.day)[["tree_id", "x", "y", "row", "blok", "ripe"]] for b in blocks]) \
        .assign(ripe=lambda t: t.ripe.astype(int)).to_csv(out / "pohon_matang.csv", index=False)
    meta = dict(T=args.T, seed=args.seed, p_ripe=_patch.p_ripe(args.T), grid=[sets["blocks.n_cols"], sets["blocks.n_rows"]], grid_aturan=args.grid,
                luas_kebun_ha=area, luas_blok_ha=[b.area_ha for b in blocks],
                pohon_matang_blok=[int(b.trees.ripe.sum()) for b in blocks],
                sets={k: v for k, v in sets.items()}, flags_run_all=flags, s0_matang_extra_s=extra,
                jeda_bantu_menit=args.jeda_bantu_menit, jeda_acak_menit=args.jeda_acak_menit,
                jeda_per_metode=pm)
    with open(out / "run_final_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    argv = ["run_all.py", "--out", str(out)]
    if args.config:
        argv += ["--config", args.config]
    for k, v in sets.items():
        v = v.item() if hasattr(v, "item") else v          # numpy -> python
        argv += ["--set", f"{k}={json.dumps(v)}"]           # JSON = YAML yang valid (null, false, 1.5, [1,5])
    argv += flags
    sys.argv = argv
    run_all.main()


if __name__ == "__main__":
    main()
