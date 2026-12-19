"""yolo val untuk best.pt (tanpa melatih, tanpa mengubah bobot).
Letak bawaan (bisa diganti lewat variabel lingkungan YOLO_ROOT): YOLO_ROOT/best.pt, YOLO_ROOT/dataset_yolo/data.yaml,
YOLO_ROOT/dataset_test_2p0 (data uji independen). Dataset dan best.pt tidak disertakan di repositori ini."""
import json
import os
import sys

from ultralytics import YOLO

ROOT = os.environ.get("YOLO_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
W = f"{ROOT}/best.pt"
TMP = os.path.dirname(os.path.abspath(__file__))

yaml_test = f"{TMP}/data_test_2p0_semua.yaml"
with open(yaml_test, "w") as f:
    f.write(f"path: {ROOT}/dataset_test_2p0\ntrain: images/train\nval:\n  - images/train\n  - images/val\n"
            "names:\n  0: tidak_siap_panen\n  1: siap_panen\n")

jobs = [("val_metrik", f"{ROOT}/dataset_yolo/data.yaml", "dataset_yolo split val"),
        ("val_metrik_test2p0", yaml_test, "dataset_test_2p0 (train + val, data uji independen)")]
semua = {}
for name, data, ket in jobs:
    if os.path.exists(f"{ROOT}/runs/detect/{name}"):
        sys.exit(f"runs/detect/{name} sudah ada, berhenti agar tidak menimpa")
    print(f"\n################ {name}: {ket}", flush=True)
    m = YOLO(W).val(data=data, split="val", imgsz=640, batch=16, project=f"{ROOT}/runs/detect", name=name,
                    exist_ok=False, plots=True, verbose=True)
    nt_c = getattr(m, "nt_per_class", None)
    nt_i = getattr(m, "nt_per_image", None)
    rows = []
    for i, cname in m.names.items():
        p, r, m50, m5095 = m.box.class_result(list(m.box.ap_class_index).index(i))
        rows.append(dict(kelas=cname, gambar=int(nt_i[i]) if nt_i is not None else None,
                         instans=int(nt_c[i]) if nt_c is not None else None,
                         presisi=round(float(p), 4), recall=round(float(r), 4),
                         map50=round(float(m50), 4), map50_95=round(float(m5095), 4)))
    p, r, m50, m5095 = m.box.mean_results()
    rows.append(dict(kelas="semua", gambar=None, instans=int(sum(nt_c)) if nt_c is not None else None,
                     presisi=round(float(p), 4), recall=round(float(r), 4), map50=round(float(m50), 4),
                     map50_95=round(float(m5095), 4)))
    semua[name] = dict(keterangan=ket, data=data, save_dir=str(m.save_dir), kelas=rows, speed_ms=m.speed)
    with open(f"{m.save_dir}/metrik_per_kelas.json", "w") as f:
        json.dump(semua[name], f, indent=2, ensure_ascii=False)
print("\n" + json.dumps(semua, indent=2, ensure_ascii=False))
