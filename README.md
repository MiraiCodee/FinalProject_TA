# Pemetaan Pohon Sawit Siap Panen dengan Quadcopter dan Perencanaan Jalur Panen

Kode tugas akhir: simulasi quadcopter di Gazebo + ArduPilot SITL untuk memetakan pohon sawit yang siap panen
(deteksi YOLOv8, tracking Kalman, asosiasi Tree ID, koreksi error GPS), lalu simulasi jalur panen yang
membandingkan panen manual (S0) dengan panen berbasis peta drone (S1).

## Isi repositori

```
pemetaan/
  simulasi/          generator kebun Gazebo, world 2x2 sektor, model pohon dan tandan, rute dan misi waypoint ArduPilot
  kode/              pipeline deteksi -> tracking -> asosiasi Tree ID -> voting -> peta pohon, dan koreksi posisi GPS
  yolo/              setelan dan skrip pelatihan YOLOv8n, pembuatan label otomatis, validasi model
  model_error_gps/   pemilihan model error GPS (white noise, GM1, GM2, GM3) dengan AIC dan BIC (MATLAB)
jalur_panen/
  kode/              simulasi panen S0 vs S1 (rute NN + 2-opt), biaya, dan ringkasan
```

## Pemetaan

### 1. Simulasi kebun dan misi terbang (Ubuntu, Gazebo Harmonic, ArduPilot SITL)

| File | Fungsi |
|---|---|
| `simulasi/generate_farm_v2.py` | membuat kebun pola segitiga (jarak 9 m), pohon dan tandan matang/belum matang, world per sektor 50 m, dan `tree_ground_truth.csv` |
| `simulasi/gazebo/sawit_2x2.sdf` | world 2x2 sektor (100 x 100 m) yang dipakai untuk pengujian |
| `simulasi/gazebo/models/` | model `palm_tree`, `palm_fruit`, `palm_fruit_unripe` |
| `simulasi/route_sector0.py`, `route_area.py` | waypoint lorong (tinggi 5 m) dan arah tandan |
| `simulasi/misi_waypoint.py` | mengirim misi ke ArduPilot SITL lewat MAVLink |
| `kode/geo_tools.py` | konversi koordinat lokal ke lintang/bujur |

Tekstur tandan (`materials/textures/*.png`) tidak disertakan karena berasal dari sumber gambar pihak ketiga.
Letakkan gambar tekstur sendiri dengan nama `fruit_ripe.png` dan `fruit_unripe.png` di folder `materials/textures/` tiap model.

### 2. Deteksi dan pemetaan

| File | Fungsi |
|---|---|
| `kode/pipeline_sawit.py` | `live`: kamera Gazebo -> YOLO -> Kalman tracking -> asosiasi Tree ID -> voting kelas -> peta 2D; menyimpan `log_live.jsonl` |
| `kode/olah_live.py` | mengolah ulang `log_live.jsonl` setelah terbang (tanpa Gazebo dan tanpa menjalankan YOLO ulang) |
| `kode/overlay_pohon.py` | model kamera pinhole dan proyeksi pohon ke citra |
| `yolo/buat_label_yolo.py` | label YOLO otomatis dari posisi tandan di world |
| `yolo/latih_yolo.py`, `yolo/train_args.yaml` | pelatihan YOLOv8n (150 epoch, imgsz 640) |
| `yolo/val_metrik.py`, `yolo/ambil_f1_cm.py` | precision, recall, mAP, kurva F1, confusion matrix |

### 3. Koreksi posisi GPS

| File | Fungsi |
|---|---|
| `kode/config.py` | semua parameter (β 0,0425 /s, σ 1,5 m, range time 10 s, search range ±4,25 m, step 0,25 m, kernel 0,5 m, seed) |
| `kode/koreksi.py` | error GPS Gauss-Markov orde 2, grid correction per range time, Kalman filter, 5 metode, evaluasi |
| `kode/kalibrasi_R.py` | kalibrasi measurement noise R dari calibration seeds 2026–2035 |
| `kode/sweep_T.py` | pemilihan range time T (5–30 s): rata-rata residual error Kalman terkecil, aturan 1 SE |
| `kode/uji_final.py` | uji 5 metode pada test seeds 1000–1029 |
| `kode/ringkas.py` | rata-rata ± SD dan jumlah seed menang |
| `model_error_gps/pilih_model_error.m` | pemilihan model error GPS dari log PX4 drone diam |

Lima metode: No correction, Grid correction (real-time dan offline), Grid correction + Kalman filter (real-time dan offline).

```bash
cd pemetaan/kode
export AREA_SECTORS=2
python kalibrasi_R.py        # -> ../hasil/R_final.txt
python uji_final.py          # -> ../hasil/semua.jsonl (T = 10 s, R = 0,1647 m²)
python ringkas.py            # -> ../hasil/RINGKASAN_UJI.txt
python sweep_T.py            # -> ../hasil/sweep_T/RINGKASAN_SWEEP_T.txt
```

Data yang dibutuhkan (tidak disertakan) di `pemetaan/data/`: `data_acuan/log_live.jsonl` (rekaman terbang acuan),
`tree_ground_truth_gps.csv` (peta pohon dari generator), dan `geo_origin.json`.

## Jalur panen

| File | Fungsi |
|---|---|
| `kode/config.yaml` | parameter kebun, pemanen, drone, dan biaya |
| `kode/sim/` | blok, survei drone, simulasi panen S0 dan S1, TSP, biaya, grafik |
| `kode/skenario/` | pohon matang Bernoulli per T, 8 titik kumpul per blok, titik kumpul terdekat |
| `kode/jalankan.py` | satu run untuk rotasi T dan satu seed |
| `kode/ringkas.py` | ringkasan per run dan per T, hemat bersih tahun 1 |
| `kode/tests/` | uji unit (pytest) |

```bash
cd jalur_panen/kode
python jalankan.py --T 9 --seed 144      # -> ../hasil/T9_seed144/
python ringkas.py
```

Data yang dibutuhkan (tidak disertakan) di `jalur_panen/data/`: `tree_ground_truth.csv`, `ground_truth.csv`,
`sector_index.csv`, `geo_origin.json` (keluaran `generate_farm_v2.py`).

## Yang tidak disertakan

Dataset citra, bobot model (`best.pt`), video, log `.ulg` mentah, dan hasil run.
