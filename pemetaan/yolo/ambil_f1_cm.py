"""Puncak kurva F1 dan confusion matrix dari yolo val best.pt (tanpa melatih). Letak data sama dengan val_metrik.py."""
import json, os
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import smooth
R = os.environ.get("YOLO_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
W = f"{R}/best.pt"
O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hasil", "yolo_val")
out = {}
for name, data in [("val_dataset_yolo", f"{R}/dataset_yolo/data.yaml"),
                   ("uji_dataset_test_2p0", f"{R}/dataset_test_2p0/data.yaml")]:
    m = YOLO(W).val(data=data, split="val", imgsz=640, batch=16, project=O, name=name + "_plots", exist_ok=False, plots=True, verbose=False)
    px, f1 = m.box.px, m.box.f1_curve          # f1: (nc, 1000)
    y = smooth(f1.mean(0), 0.1)                # sama dengan plot BoxF1_curve "all classes"
    i = int(y.argmax())
    per = {m.names[int(c)]: dict(f1_maks=round(float(f1[j].max()), 4), conf=round(float(px[f1[j].argmax()]), 3))
           for j, c in enumerate(m.box.ap_class_index)}
    cm = m.confusion_matrix.matrix.astype(int).tolist()  # baris = prediksi, kolom = sebenarnya; indeks terakhir = background
    out[name] = dict(f1_semua_kelas=round(float(y[i]), 4), conf_puncak=round(float(px[i]), 3), per_kelas=per,
                     confusion_matrix_baris_prediksi_kolom_sebenarnya=cm, urutan=list(m.names.values()) + ["background"])
json.dump(out, open(f"{O}/f1_dan_confusion.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
