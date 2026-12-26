"""Latih YOLOv8n (2 kelas).
Pakai: python latih_yolo.py [--data data.yaml]"""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="dataset_yolo/data.yaml"); a = ap.parse_args()
YOLO("yolov8n.pt").train(data=a.data, epochs=150, patience=20, batch=64, imgsz=640, cache="ram", workers=8,
                         project="yolo_runs", name="sawit_v1_640", pretrained=True, seed=0, deterministic=True)
