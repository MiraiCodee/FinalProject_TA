"""Parameter koreksi posisi GPS."""

# error GPS (GM2, per sumbu)
BETA = 0.0425        # 1/s  dari log PX4 drone diam
SIGMA = 1.5          # m    akurasi hover DJI Lito 1

# grid correction
RANGE_TIME = 10.0    # s    range time T, hasil sweep T
RENTANG = 4.25       # m    search range ±
LANGKAH = 0.25       # m    grid step
KERNEL = 0.5         # m    kernel Gaussian
MIN_DET = 30         # deteksi minimal per range time
JARAK_MAKS = 25.0    # m    jarak ray maksimum ke batang

# Kalman filter
BATAS_LONCATAN = 3.0 # m    batas loncatan, cari ulang lokal
FILE_R = "R_final.txt"   # R (m^2 per sumbu), dari kalibrasi_R.py

# seed
SEED_KALIBRASI = list(range(2026, 2036))   # 10 seed: kalibrasi R dan sweep T
SEED_UJI = list(range(1000, 1030))         # 30 seed: uji akhir

# sweep T
SWEEP_T = [5, 10, 15, 20, 25, 30]

METODE = {
    "no_correction": "No correction",
    "grid_rt": "Grid correction (real-time)",
    "grid_kalman_rt": "Grid correction + Kalman filter (real-time)",
    "grid_offline": "Grid correction (offline)",
    "grid_kalman_offline": "Grid correction + Kalman filter (offline)",
}
