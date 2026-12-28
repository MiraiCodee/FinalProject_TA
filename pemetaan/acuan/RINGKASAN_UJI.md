# Uji lengkap pada rekaman live_botsort_20261227_222804_potong

T terpilih = 10 s, R = 0.1629 m^2

## Sweep T, 10 calibration seeds

| | 5 s | 10 s | 15 s | 20 s | 25 s | 30 s |
| --- | --- | --- | --- | --- | --- | --- |
| R (m^2) | 0.1860 | 0.1629 | 0.1681 | 0.1460 | 0.1678 | 0.1609 |
| Residual No correction | 1.937 | 1.937 | 1.937 | 1.937 | 1.937 | 1.937 |
| Residual Grid correction (real-time) | 1.347 | 1.225 | 1.164 | 1.365 | 1.658 | 1.648 |
| Residual Grid correction + Kalman filter (real-time) | 0.953 | 0.946 | 1.040 | 1.213 | 1.348 | 1.447 |
| Residual Grid correction (offline) | 1.214 | 1.077 | 0.897 | 0.826 | 1.206 | 1.000 |
| Residual Grid correction + Kalman filter (offline) | 0.894 | 0.789 | 0.771 | 0.763 | 0.875 | 0.839 |
| Rata-rata Kalman ± 1 SE | 0.924 ± 0.030 | 0.867 ± 0.035 | 0.906 ± 0.021 | 0.988 ± 0.029 | 1.111 ± 0.039 | 1.143 ± 0.048 |
| Recall BoT-SORT, No correction | 0.847 | 0.847 | 0.847 | 0.847 | 0.847 | 0.847 |
| Recall BoT-SORT, Grid correction (real-time) | 1.000 | 0.997 | 0.990 | 0.957 | 0.913 | 0.937 |
| Recall BoT-SORT, Grid correction + Kalman filter (real-time) | 1.000 | 0.993 | 0.987 | 0.954 | 0.940 | 0.923 |
| Recall BoT-SORT, Grid correction (offline) | 0.993 | 1.000 | 1.000 | 1.000 | 0.987 | 0.997 |
| Recall BoT-SORT, Grid correction + Kalman filter (offline) | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 | 1.000 |
| Precision BoT-SORT, No correction | 0.826 | 0.826 | 0.826 | 0.826 | 0.826 | 0.826 |
| Precision BoT-SORT, Grid correction (real-time) | 1.000 | 0.994 | 0.980 | 0.960 | 0.926 | 0.942 |
| Precision BoT-SORT, Grid correction + Kalman filter (real-time) | 1.000 | 0.994 | 0.984 | 0.953 | 0.931 | 0.918 |
| Precision BoT-SORT, Grid correction (offline) | 0.990 | 1.000 | 1.000 | 1.000 | 0.996 | 0.997 |
| Precision BoT-SORT, Grid correction + Kalman filter (offline) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Uji akhir, 30 test seeds (rata-rata ± SD)

| Metode | Residual (m) | Recall BoT-SORT | Precision BoT-SORT | Recall Pelacak buku | Precision Pelacak buku |
| --- | --- | --- | --- | --- | --- |
| No correction | 2.096 ± 0.447 | 0.817 ± 0.105 | 0.818 ± 0.104 | 0.818 ± 0.105 | 0.813 ± 0.108 |
| Grid correction (real-time) | 1.443 ± 0.479 | 0.988 ± 0.027 | 0.976 ± 0.033 | 0.989 ± 0.027 | 0.980 ± 0.032 |
| Grid correction + Kalman filter (real-time) | 1.017 ± 0.119 | 0.993 ± 0.013 | 0.984 ± 0.020 | 0.994 ± 0.013 | 0.989 ± 0.016 |
| Grid correction (offline) | 1.284 ± 0.465 | 0.990 ± 0.029 | 0.987 ± 0.033 | 0.990 ± 0.029 | 0.986 ± 0.037 |
| Grid correction + Kalman filter (offline) | 0.820 ± 0.134 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
