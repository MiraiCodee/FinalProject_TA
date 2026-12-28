# Pelacak BoT-SORT

Pelacak buah yang dipakai di buku. YOLO, Tree ID, voting, dan koreksi GPS tetap dari `pemetaan/kode`.

| File | Fungsi |
|---|---|
| `pelacak_botsort.py` | BoT-SORT (Ultralytics 8.4.172) untuk pipeline |
| `botsort_sawit.yaml` | setelan BoT-SORT, tanpa ReID |
| `terbang_botsort.py`, `tab3_botsort.sh` | terbang live dengan BoT-SORT |
| `potong_log.py` | buang frame sebelum lepas landas |
| `bandingkan.py` | BoT-SORT vs pelacak lama pada rekaman yang sama |
| `uji_lengkap.py` | kalibrasi R, sweep T, uji akhir 30 seed |
| `demo_1seed.py` | demo 1 seed, 5 metode |

```bash
cd pemetaan/botsort
python demo_1seed.py --seed 1000     # 1 seed, dibandingkan dengan ../acuan/semua_T10.jsonl
python bandingkan.py                 # tanpa error GPS
python uji_lengkap.py --proses 4     # R, sweep T, 30 seed -> ../data/data_acuan/uji_lengkap/
```

Rekaman bawaan: `../data/data_acuan/` (terbang 27 Des 2026, 4.512 frame, sudah dipotong).
