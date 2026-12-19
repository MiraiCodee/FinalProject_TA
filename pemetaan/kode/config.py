"""Parameter koreksi posisi GPS untuk pemetaan pohon sawit.
Semua skrip di folder ini membaca angka dari file ini."""

# --- error GPS (model simulasi Gauss-Markov orde 2, per sumbu) ---
BETA = 0.0425        # 1/s  dari log PX4 drone diam (segmen diam terpanjang, 324 s)
SIGMA = 1.5          # m    akurasi horizontal hover DJI Lito 1 (±1,5 m)

# --- grid correction ---
RANGE_TIME = 15.0    # s    panjang range time T, dipilih dengan sweep T
RENTANG = 4.25       # m    search range ±
LANGKAH = 0.25       # m    grid step
KERNEL = 0.5         # m    lebar kernel Gaussian score
MIN_DET = 30         # jumlah deteksi minimal per range time
JARAK_MAKS = 25.0    # m    jarak ray maksimum ke batang pohon

# --- Kalman filter ---
BATAS_LONCATAN = 3.0 # m    (2 sigma) jika puncak grid berjarak >= batas ini dari prediksi Kalman, cari ulang puncak lokal
FILE_R = "R_final.txt"   # measurement noise R (m^2 per sumbu), ditulis oleh kalibrasi_R.py

# --- seed ---
SEED_KALIBRASI = list(range(2026, 2036))   # 10 seed: kalibrasi R dan sweep T
SEED_UJI = list(range(1000, 1030))         # 30 seed: uji akhir

# --- sweep T ---
SWEEP_T = [10, 15, 20, 25, 30, 35, 40, 45]

METODE = {
    "no_correction": "No correction",
    "grid_rt": "Grid correction (real-time)",
    "grid_kalman_rt": "Grid correction + Kalman filter (real-time)",
    "grid_offline": "Grid correction (offline)",
    "grid_kalman_offline": "Grid correction + Kalman filter (offline)",
}
