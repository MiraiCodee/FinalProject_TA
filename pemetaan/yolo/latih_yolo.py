"""Pelatihan YOLOv8n untuk deteksi tandan sawit (2 kelas: tidak_siap_panen, siap_panen).
Setelan lengkap yang dipakai ada di train_args.yaml (dijalankan di Google Colab, GPU).
Pakai: python latih_yolo.py [--data dataset_yolo/data.yaml]   -> yolo_runs/sawit_v1_640/weights/best.pt
Dataset tidak disertakan di repositori ini."""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="dataset_yolo/data.yaml"); a = ap.parse_args()
YOLO("yolov8n.pt").train(data=a.data, epochs=150, patience=20, batch=64, imgsz=640, cache="ram", workers=8,
                         project="yolo_runs", name="sawit_v1_640", pretrained=True, seed=0, deterministic=True)
