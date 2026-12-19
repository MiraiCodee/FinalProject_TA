"""Konversi koordinat lokal (x, y dalam meter) <-> lat/lon, dan penambahan kolom GPS pada data pohon.
Pakai:  python geo_tools.py build
Asal koordinat lokal (x=0, y=0) diturunkan dari trajectory hasil misi ArduPilot, jadi GPS pohon
berada dalam kerangka yang sama dengan GPS simulasi UAV."""
import csv, json, math, os, statistics, sys

_PEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # folder pemetaan/
DATA = os.path.join(_PEM, "data")
TRAJ = os.path.join(_PEM, "hasil", "sector_0_uav_trajectory.csv")
ORIGIN_JSON = os.path.join(_PEM, "data", "geo_origin.json")
K = 111320.0   # meter per derajat lintang, sama dengan misi_waypoint.py


def derive_origin():
    rows = list(csv.DictReader(open(TRAJ)))
    if len(rows) < 50:
        sys.exit("Trajectory terlalu pendek. Jalankan misi sampai selesai dulu.")
    coslat = math.cos(math.radians(float(rows[0]["latitude"])))
    la = [float(r["latitude"]) - float(r["y"]) / K for r in rows]
    lo = [float(r["longitude"]) - float(r["x"]) / (K * coslat) for r in rows]
    spread = max((max(la) - min(la)) * K, (max(lo) - min(lo)) * K * coslat)
    if spread > 0.05:
        sys.exit(f"Kolom x,y dan lat/lon di trajectory tidak konsisten (selisih {spread:.3f} m).")
    return {"lat": statistics.median(la), "lon": statistics.median(lo), "coslat": coslat,
            "spread_m": spread}


def load_origin():
    return json.load(open(ORIGIN_JSON))


def xy_to_latlon(x, y, o):
    return o["lat"] + y / K, o["lon"] + x / (K * o["coslat"])


def latlon_to_xy(lat, lon, o):
    return (lon - o["lon"]) * K * o["coslat"], (lat - o["lat"]) * K


def build():
    o = derive_origin()
    json.dump(o, open(ORIGIN_JSON, "w"), indent=2)
    print(f"Asal lokal (0,0) = lat {o['lat']:.8f}, lon {o['lon']:.8f}  (konsistensi {o['spread_m']*1000:.2f} mm)")
    src, dst = f"{DATA}/tree_ground_truth.csv", f"{DATA}/tree_ground_truth_gps.csv"
    n = 0
    with open(src) as fi, open(dst, "w", newline="") as fo:
        rd = csv.DictReader(fi)
        wr = csv.DictWriter(fo, fieldnames=["tree_label"] + rd.fieldnames + ["latitude", "longitude"])
        wr.writeheader()
        for r in rd:
            lat, lon = xy_to_latlon(float(r["x"]), float(r["y"]), o)
            r["tree_label"] = f"T{int(r['tree_id']):06d}"
            r["latitude"], r["longitude"] = f"{lat:.8f}", f"{lon:.8f}"
            wr.writerow(r)
            n += 1
    print(f"{n:,} pohon ditulis ke {dst}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build()
    else:
        print(__doc__)
