import math
import os
import sys
import csv
import random
from pathlib import Path

# ============ KONFIGURASI ============
FARM_AREA_HA = 1000.0
FARM_SIDE_M = math.sqrt(FARM_AREA_HA * 10000.0)
TREE_SPACING = 9.0
ROW_SPACING = TREE_SPACING * math.sqrt(3.0) / 2.0
MIXED_TREE_RATIO = 0.20        # 20% pohon punya buah matang
MIN_FRUITS, MAX_FRUITS = 6, 8
SECTOR_SIZE = 50.0
RANDOM_SEED = 42

TREE_HEIGHT = 5.0
TREE_Z = TREE_HEIGHT / 2.0     # sesuaikan dengan hasil cek model.sdf
CLUSTER_BASE_Z = 6.65          # sesuaikan dengan hasil cek model.sdf
FRUIT_LAYER_HEIGHT = 0.55
FRUIT_HORIZONTAL_SPACING = 0.70
FRONT_OFFSET = 0.45
POSITION_JITTER = 0.025

# ARAH TANDAN
CLUSTER_ORIENTATION = "fixed"   # "fixed" = semua searah, "random" = acak penuh
CAMERA_VIEW_DEG = -90.0         # arah pandang kamera di world: 0=+X, 90=+Y, -90=-Y
YAW_JITTER_DEG = 0.0            # variasi kecil di sekitar arah tetap (derajat)

PEMETAAN = Path(__file__).resolve().parent.parent      # folder pemetaan/
SECTOR_DIR = PEMETAAN / "simulasi" / "gazebo" / "sectors"
DATA_DIR = PEMETAAN / "data"
SECTOR_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

TREE_MODEL = "model://palm_tree"
RIPE_MODEL = "model://palm_fruit"
UNRIPE_MODEL = "model://palm_fruit_unripe"

random.seed(RANDOM_SEED)

# Arah tandan diturunkan dari rute UAV (waypoint), diputar 90 derajat
sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_sector0 import bunch_yaw_rad
BUNCH_YAW = bunch_yaw_rad()

# ============ POSISI POHON (pola segitiga) ============
trees = []
tree_id = 0
y = 0.0
row_index = 0
while y <= FARM_SIDE_M:
    x = 0.0 if row_index % 2 == 0 else TREE_SPACING / 2.0
    while x <= FARM_SIDE_M:
        trees.append({"tree_id": tree_id, "x": x, "y": y, "z": TREE_Z,
                      "row": row_index, "mixed": False, "fruits": [],
                      "ripe_count": 0, "total": 0, "yaw": 0.0})
        tree_id += 1
        x += TREE_SPACING
    y += ROW_SPACING
    row_index += 1


def get_sector(x, y):
    return int(math.floor(x / SECTOR_SIZE)), int(math.floor(y / SECTOR_SIZE))


by_sector = {}
for t in trees:
    t["sector"] = get_sector(t["x"], t["y"])
    by_sector.setdefault(t["sector"], []).append(t)

# ============ KUOTA POHON CAMPURAN (tepat 30% total) ============
target_total = int(math.floor(MIXED_TREE_RATIO * len(trees) + 0.5))
quota = {}
fracs = []
for key, lst in by_sector.items():
    exact = MIXED_TREE_RATIO * len(lst)
    quota[key] = int(math.floor(exact))
    fracs.append((exact - quota[key], random.random(), key))
remaining = target_total - sum(quota.values())
fracs.sort(reverse=True)
for _, _, key in fracs[:remaining]:
    quota[key] += 1
for key, lst in by_sector.items():
    for t in random.sample(lst, min(quota[key], len(lst))):
        t["mixed"] = True

# ============ TEMPLATE TANDAN ============
CLUSTER_TEMPLATES = {
    6: [(0.00, 0.00), (-0.50, -1.00), (0.50, -1.00),
        (-1.00, -2.00), (0.00, -2.00), (1.00, -2.00)],
    7: [(0.00, 0.00), (-0.50, -1.00), (0.50, -1.00),
        (-1.00, -2.00), (0.00, -2.00), (1.00, -2.00), (0.00, -3.00)],
    8: [(-0.50, 0.00), (0.50, 0.00), (-1.00, -1.00), (0.00, -1.00),
        (1.00, -1.00), (-1.00, -2.00), (0.00, -2.00), (1.00, -2.00)],
}

# ============ GENERATE BUAH ============
fruit_id = 0
total_ripe = 0
total_unripe = 0

for tree in trees:
    n_fruits = random.randint(MIN_FRUITS, MAX_FRUITS)
    if tree["mixed"]:
        ripe_count = 1   # pohon campuran: tepat 1 buah matang
    else:
        ripe_count = 0                                 # unripe saja
    unripe_count = n_fruits - ripe_count

    classes = ["ripe"] * ripe_count + ["unripe"] * unripe_count
    random.shuffle(classes)
    template = CLUSTER_TEMPLATES[n_fruits]

    # ARAH TANDAN ACAK PENUH mengelilingi batang
    if CLUSTER_ORIENTATION == "random":
        cluster_yaw = random.uniform(-math.pi, math.pi)
    else:
        # normal tandan (sumbu +Y lokal) diarahkan berlawanan dengan arah pandang kamera
        cluster_yaw = math.radians(CAMERA_VIEW_DEG + 90.0) + math.radians(
            random.uniform(-YAW_JITTER_DEG, YAW_JITTER_DEG))
    cluster_yaw = BUNCH_YAW   # tegak lurus rute UAV (menimpa pilihan arah sebelumnya)
    cos_yaw = math.cos(cluster_yaw)
    sin_yaw = math.sin(cluster_yaw)

    for i in range(n_fruits):
        h_ratio, v_ratio = template[i]
        local_x = h_ratio * FRUIT_HORIZONTAL_SPACING + random.uniform(-POSITION_JITTER, POSITION_JITTER)
        local_y = FRONT_OFFSET + random.uniform(-POSITION_JITTER, POSITION_JITTER)
        local_z = CLUSTER_BASE_Z - abs(v_ratio) * FRUIT_LAYER_HEIGHT

        rotated_x = local_x * cos_yaw - local_y * sin_yaw
        rotated_y = local_x * sin_yaw + local_y * cos_yaw

        if classes[i] == "ripe":
            model, class_name = RIPE_MODEL, "Siap Panen"
            total_ripe += 1
        else:
            model, class_name = UNRIPE_MODEL, "Tidak Siap Panen"
            total_unripe += 1

        tree["fruits"].append({
            "fruit_id": fruit_id, "tree_id": tree["tree_id"],
            "class": class_name, "model": model,
            "x": tree["x"] + rotated_x, "y": tree["y"] + rotated_y,
            "z": local_z, "yaw": cluster_yaw})
        fruit_id += 1

    tree["ripe_count"] = ripe_count
    tree["total"] = n_fruits
    tree["yaw"] = cluster_yaw

# Pengecekan aturan
assert all(t["ripe_count"] == 0 for t in trees if not t["mixed"])
assert all(1 <= t["ripe_count"] < t["total"] for t in trees if t["mixed"])


# ============ TULIS SDF PER SEKTOR ============
def write_include(uri, name, x, y, z, yaw=0.0):
    return f"""    <include>
      <uri>{uri}</uri>
      <name>{name}</name>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.5f}</pose>
    </include>
"""


def write_ground(sx, sy):
    cx = (sx + 0.5) * SECTOR_SIZE
    cy = (sy + 0.5) * SECTOR_SIZE
    return f"""    <model name="ground">
      <pose>{cx:.3f} {cy:.3f} 0 0 0 0</pose>
      <static>true</static>
      <link name="ground_link">
        <collision name="ground_collision">
          <geometry><plane><normal>0 0 1</normal><size>{SECTOR_SIZE} {SECTOR_SIZE}</size></plane></geometry>
        </collision>
        <visual name="ground_visual">
          <geometry><plane><normal>0 0 1</normal><size>{SECTOR_SIZE} {SECTOR_SIZE}</size></plane></geometry>
          <material>
            <ambient>0.20 0.45 0.12 1</ambient>
            <diffuse>0.20 0.45 0.12 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

"""


for (sx, sy), sector_trees in by_sector.items():
    if os.environ.get("ONLY_SECTOR0") and (sx, sy) != (0, 0):
        continue
    name = f"S_{sx:03d}_{sy:03d}"
    with open(SECTOR_DIR / f"{name}.sdf", "w") as f:
        f.write('<?xml version="1.0"?>\n\n<sdf version="1.9">\n')
        f.write(f'  <world name="{name}">\n\n')
        f.write('    <gravity>0 0 -9.81</gravity>\n\n')
        f.write('    <scene>\n      <ambient>0.8 0.8 0.8 1</ambient>\n'
                '      <background>0.7 0.7 0.7 1</background>\n    </scene>\n\n')
        f.write('    <light name="sun" type="directional">\n'
                '      <cast_shadows>true</cast_shadows>\n'
                '      <pose>0 0 30 0 0 0</pose>\n'
                '      <diffuse>1 1 1 1</diffuse>\n'
                '      <specular>0.5 0.5 0.5 1</specular>\n'
                '      <direction>-0.3 -0.3 -1</direction>\n    </light>\n\n')
        f.write(write_ground(sx, sy))
        for tree in sector_trees:
            f.write(write_include(TREE_MODEL, f"tree_{tree['tree_id']}",
                                  tree["x"], tree["y"], tree["z"]))
            for fr in tree["fruits"]:
                f.write(write_include(fr["model"], f"fruit_{fr['fruit_id']}",
                                      fr["x"], fr["y"], fr["z"], fr["yaw"]))
        f.write('\n  </world>\n</sdf>\n')

# ============ CSV ============
with open(DATA_DIR / "ground_truth.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fruit_id", "tree_id", "class", "x", "y", "z", "yaw"])
    for t in trees:
        for fr in t["fruits"]:
            w.writerow([fr["fruit_id"], fr["tree_id"], fr["class"],
                        f"{fr['x']:.3f}", f"{fr['y']:.3f}", f"{fr['z']:.3f}", f"{fr['yaw']:.4f}"])

with open(DATA_DIR / "tree_ground_truth.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tree_id", "x", "y", "z", "row", "sector_x", "sector_y",
                "tree_class", "ripe_fruits", "total_fruits", "cluster_yaw"])
    for t in trees:
        w.writerow([t["tree_id"], f"{t['x']:.3f}", f"{t['y']:.3f}", f"{t['z']:.3f}", t["row"],
                    t["sector"][0], t["sector"][1],
                    "mixed" if t["mixed"] else "unripe_only",
                    t["ripe_count"], t["total"], f"{t['yaw']:.4f}"])

with open(DATA_DIR / "sector_index.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sector_x", "sector_y", "tree_count", "mixed_trees",
                "unripe_only_trees", "ripe_fruits", "total_fruits"])
    for (sx, sy), lst in sorted(by_sector.items()):
        m = sum(t["mixed"] for t in lst)
        w.writerow([sx, sy, len(lst), m, len(lst) - m,
                    sum(t["ripe_count"] for t in lst), sum(t["total"] for t in lst)])

mixed_n = sum(t["mixed"] for t in trees)
print("=" * 50)
print(f"Pohon          : {len(trees):,}")
print(f"Campuran       : {mixed_n:,} ({mixed_n / len(trees):.2%})")
print(f"Unripe saja    : {len(trees) - mixed_n:,} ({1 - mixed_n / len(trees):.2%})")
print(f"Buah matang    : {total_ripe:,}")
print(f"Buah belum     : {total_unripe:,}")
print(f"Sektor         : {len(by_sector):,}")
print("=" * 50)
