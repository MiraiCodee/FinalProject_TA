# Perbandingan pelacak buah

Rekaman live_botsort_20261227_222804_potong: 4512 frame, selang antar frame median 0.10 s, terlama 0.10 s.
Deteksi yang cocok dengan tandan asli di world: 98.8%.

## Tanpa error GPS

| | Pelacak buku | BoT-SORT | BoT-SORT tanpa koreksi gerak kamera |
| --- | --- | --- | --- |
| Pohon matang ketemu | 30 dari 30 | 30 dari 30 | 29 dari 30 |
| Salah tandai | 0 | 0 | 0 |
| Precision / recall | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.967 |
| Pohon terlewat | - | - | T002812 |
| IDF1 | 0.975 | 0.947 | 0.826 |
| ID putus | 695 | 298 | 352 |
| Kunjungan dengan 1 ID | 86.8% | 82.9% | 47.3% |
| Deteksi tanpa ID | 0.0% | 6.1% | 27.9% |
| Jumlah ID dibuat | 2562 | 2123 | 1258 |
| Waktu asosiasi + pelacak per frame | 0.8 ms | 1.4 ms | 1.4 ms |
