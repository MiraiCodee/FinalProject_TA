"""Menulis LAPORAN_SIMULASI.md dan RINGKASAN_HASIL.md dari hasil yang benar-benar dihitung.

Aturan: semua angka dibaca dari config atau hasil simulasi; teks untuk pembaca tanpa singkatan
(lihat FORBIDDEN dan find_abbreviations, diuji di tests/test_sim.py).
"""
import math
import re
from pathlib import Path

import pandas as pd

from . import economics as eco

# singkatan yang tidak boleh muncul sebagai kata utuh di laporan dan ringkasan
FORBIDDEN = ["TBS", "HK", "BBM", "HP", "jt", "rb", "dtk", "mnt", "ha", "H-1", "CV", "dll", "dkk", "SD", "mis", "vs"]
_RX = re.compile(r"(?<![\w\-/.])(" + "|".join(re.escape(w) for w in FORBIDDEN) + r")(?![\w\-])")


def find_abbreviations(text):
    """Daftar singkatan terlarang yang muncul sebagai kata utuh (bagian URL dan nama file diabaikan)."""
    clean = re.sub(r"https?://\S+|\(grafik/[^)]*\)|`[^`]*`", " ", text)
    return sorted(set(m.group(1) for m in _RX.finditer(clean)))


# label parameter untuk tabel dan grafik (tanpa singkatan)
PARAM_LABEL = {
    "utama": "kondisi utama",
    "detection.recall": "recall deteksi S1",
    "detection.precision": "precision deteksi S1",
    "harvest.check_s": "waktu memeriksa pohon secara manual (detik)",
    "harvest.walk_mps": "kecepatan jalan kaki (m/s)",
    "harvest.harvest_min_per_tree": "waktu panen per pohon (menit)",
    "harvest.work_sharing": "berbagi beban",
    "harvest.collection_point": "letak titik kumpul",
    "harvest.s0_walk_mode": "pola jalan S0",
    "s1_drone.battery_capacity_min": "waktu terbang efektif per baterai (menit)",
    "s1_drone.battery_swap_mode": "cara ganti baterai",
    "economics.no_survey_day_frac": "fraksi hari tanpa survei",
    "economics.tbs_price_per_kg": "harga tandan buah segar (Rp per kg)",
    "economics.fn_loss_frac": "nilai tandan terlewat yang hilang (pada recall {r})",
    "economics.manual_miss_frac": "tandan terlewat oleh pemanen manual",
    "economics.harvester_wage_month": "upah pemanen per bulan (Rp)",
    "economics.hk_per_month": "hari kerja per orang per bulan",
}
VALUE_LABEL = {"True": "ya", "False": "tidak", "edge": "tepi", "center": "pusat", "straight": "lurus",
               "zigzag": "zigzag", "in_place": "di tempat", "return_home": "pulang ke titik awal",
               "yearly": "terjadwal per tahun", "cycles": "per siklus", "-": "-"}


def param_label(p, r_fn=0.95):
    return PARAM_LABEL.get(p, p).replace("{r}", f"{r_fn:.2f}".replace(".", ","))


def value_label(v):
    s = str(v)
    if s in VALUE_LABEL:
        return VALUE_LABEL[s]
    try:
        x = float(s)
    except ValueError:
        return s
    return f(x, 0) if x >= 1000 else s.replace(".", ",")


# ------------------------------------------------------------------ format angka Indonesia
def f(x, nd=1):
    """Format angka gaya Indonesia: 1.234,5"""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    s = f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def rp(x, unit="juta"):
    if x is None or (isinstance(x, float) and (math.isinf(x) or math.isnan(x))):
        return "-"
    if abs(x) < 0.5:
        return "Rp 0"
    sign = "-" if x < 0 else ""
    if unit == "miliar":
        return f"{sign}Rp {f(abs(x) / 1e9, 2)} miliar"
    return f"{sign}Rp {f(abs(x) / 1e6, 1)} juta"


def rp_harga(x):
    """Harga satuan: di bawah 1 juta ditulis dalam ribu (Rp 750 ribu), selain itu seperti rp()."""
    return f"Rp {f(x / 1e3, 0)} ribu" if 0.5 <= abs(x) < 1e6 else rp(x)


def pb(x):
    if x is None or (isinstance(x, float) and (math.isinf(x) or math.isnan(x))):
        return "tidak balik modal"
    return f"{f(x, 1)} bulan"


def pct(x, nd=1):
    return f"{f(x * 100, nd)}%"


def yn(b):
    return "ya" if bool(b) else "tidak"


def impas_value(p, v):
    """Format nilai titik impas menurut jenis parameter."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if p in ("detection.recall", "detection.precision"):
        return f(v, 3)
    if p in ("economics.manual_miss_frac", "economics.fn_loss_frac", "economics.no_survey_day_frac"):
        return pct(v, 1)
    if p == "harvest.check_s":
        return f"{f(v, 1)} detik"
    if p == "economics.harvester_wage_month":
        return rp(v)
    if p == "economics.tbs_price_per_kg":
        return f"Rp {f(v, 0)} per kg"
    if p == "economics.hk_per_month":
        return f"{f(v, 0)} hari"
    if p == "s1_drone.battery_capacity_min":
        return f"{f(v, 0)} menit"
    if p == "harvest.harvest_min_per_tree":
        return f"{f(v, 1)} menit"
    if p == "harvest.walk_mps":
        return f"{f(v, 1)} m/s"
    return f(v, 2)


def impas_cell(r):
    v = impas_value(r["parameter"], r.get("nilai_impas"))
    return v if v is not None else r["keterangan"]


# ------------------------------------------------------------------ bahan bersama
def _load(cfg, S, out):
    T = Path(out) / "tabel"
    h = pd.read_csv(T / "hasil_harian.csv")
    days = h[pd.to_numeric(h.hari, errors="coerce").notna()].copy()
    mean = h[h.hari == "rata-rata"].iloc[0]
    sd = h[h.hari == "simpangan baku"].iloc[0]
    tot = h[h.hari == "TOTAL"].iloc[0]
    sens = pd.read_csv(T / "sensitivitas.csv") if (T / "sensitivitas.csv").exists() and not S.get("cepat") else None
    cost = pd.read_csv(T / "ringkasan_biaya.csv")
    rinci = pd.read_csv(T / "rincian_biaya_utama.csv")
    sv = pd.read_csv(T / "survei_semua_varian.csv", dtype={"nilai": str}, keep_default_na=False)
    base = sv[sv.param == ""].iloc[0].copy()
    for c in base.index:
        if c not in ("param", "nilai", "proses_ok"):
            base[c] = float(base[c])
    e = cfg["economics"]
    E = S["ekonomi"][f"{e['main_lens']}_{e['main_weather_case']}"]
    return dict(T=T, days=days, mean=mean, sd=sd, tot=tot, sens=sens, cost=cost, rinci=rinci, sv=sv,
                base=base, E=E)


def _assumptions(cfg, S):
    """Daftar (parameter, nilai, status) dari config."""
    e, hv, d1, dt = cfg["economics"], cfg["harvest"], cfg["s1_drone"], cfg["detection"]
    v = S["validasi"]
    U = "ditetapkan pengguna"
    A = "[A] asumsi"
    rtf = cfg["data"].get("ripe_target_frac")
    k_year = float(e.get("battery_replace_per_year", 0) or 0)
    tiap = f"tiap {f(12 / k_year, 0)} bulan" if k_year > 0 else "tidak diganti"
    return [
        ("Jarak tanam", f"segitiga {f(cfg['data']['tree_spacing_m'], 0)} m", "data pohon (tree_ground_truth.csv)"),
        ("Pohon matang", f"{f(v['pohon_matang_maks1'], 0)} dari {f(v['pohon'], 0)} pohon "
                         f"({pct(v['pohon_matang_maks1'] / v['pohon'])}), maksimal 1 tandan per pohon",
         "data sintetis" + (f"; dikurangi acak ke {pct(rtf, 0)}" if rtf is not None else "")),
        ("Recall dan precision S1", f"{f(dt['recall'], 2)} dan {f(dt['precision'], 2)}",
         U + "; batas atas teoretis"),
        ("Tandan terlewat oleh pemanen manual", pct(e["manual_miss_frac"], 0), U + "; angka literatur tidak tersedia"),
        ("Waktu memeriksa pohon secara manual (S0)", f"{f(hv['check_s'], 0)} detik per pohon (tanpa berjalan)",
         A + "; Camperos-Reyes dan rekan (2024): sekitar 6 detik melewati pohon tanpa tandan"),
        ("Konfirmasi di pohon target (S1)", f"{f(hv['confirm_s'], 0)} detik", A),
        ("Panen per pohon matang", f"{f(hv['harvest_min_per_tree'], 1)} menit", A + "; potong, kumpulkan brondolan, muat"),
        ("Kecepatan jalan kaki, motor bermuatan, motor kosong",
         f"{f(hv['walk_mps'], 1)}; {f(hv['motor_loaded_mps'], 1)}; {f(hv['motor_empty_mps'], 1)} m/s", A),
        ("Naik atau turun motor; ambang naik motor", f"{f(hv['mount_s'], 0)} detik; lebih dari {f(hv['ride_threshold_m'], 0)} m", A),
        ("Kapasitas keranjang; waktu bongkar", f"{hv['motor_capacity']} tandan; {f(hv['unload_min'], 0)} menit", A),
        ("Jam kerja per hari", f"{f(hv['work_hours'], 0)} jam", U),
        ("Koefisien variasi kecepatan pemanen", f(hv["speed_cv"], 2), A),
        ("Drone", d1.get("model", "drone") + f"; {f(d1['speed_mps'], 1)} m/s, 1 lorong menutup "
         f"{d1.get('rows_per_lane', 2)} baris", U + "; kecepatan sesuai misi Gazebo"),
        ("Waktu terbang efektif per baterai",
         f"{f(d1['battery_capacity_min'] * (1 - d1['battery_reserve_frac']), 0)} menit, sudah termasuk cadangan aman",
         A + "; spesifikasi pabrik 36 menit, ulasan lapangan 20 sampai 30 menit"),
        ("Drone: mendarat, ganti baterai, lepas landas; pengisian baterai",
         f"{f(d1['cycle_min'], 0)} menit; {f(d1['charge_min'], 0)} menit", U),
        ("Jumlah drone; baterai per drone",
         f"{d1.get('fixed_units') or 'minimum'} aktif (1 pilot per drone aktif) + {d1.get('spare_units', 0)} cadangan "
         f"tanpa pilot; {d1['batteries_per_drone']} baterai per drone", U),
        ("Ketersediaan drone", pct(d1["availability"], 0) + " (hanya dilaporkan; tidak dipakai karena ada drone cadangan)", A),
        ("Inventaris posisi pohon (sekali)", f"1 lintasan motor ber-RTK {f(cfg['inventaris']['speed_mps'], 1)} m/s ke seluruh "
         f"kebun; modul RTK {rp(e['rtk_inventory_module'])}", A + "; dipakai koreksi posisi di bagian pemetaan"),
        ("Harga tandan buah segar; berat tandan", f"Rp {f(e['tbs_price_per_kg'], 0)} per kg; {f(e['bunch_kg'], 0)} kg", U),
        ("Nilai tandan terlewat yang hilang", pct(e["fn_loss_frac"], 0), A + "; hanya berpengaruh bila recall di bawah 1"),
        ("Hari tanpa survei (hujan atau angin)", pct(e["no_survey_day_frac"], 0), A),
        ("Hari panen per bulan; hari kerja per orang per bulan",
         f"{f(e['cycles_per_month'] * cfg['blocks']['days_per_cycle'], 0)}; {f(e['hk_per_month'], 0)}", U),
        ("Upah per bulan: pemanen; pilot; operator inventaris",
         f"{rp(e['harvester_wage_month'])}; {rp(e['pilot_wage_month'])}; {rp(e['operator_wage_month'])}", U),
        ("Harga drone", f"{rp(e['drone_unit_price'])} per unit, termasuk {d1['batteries_per_drone']} baterai; "
         f"drone cadangan dibeli sekali di awal", U),
        ("Penggantian baterai", f"{tiap}: untuk setiap drone aktif dihitung pembelian 1 drone baru (membawa baterai baru), "
         "drone lama menjadi cadangan; pembelian tepat di akhir horizon tidak dihitung", U),
        ("Harga satu baterai", f"{rp_harga(e['battery_price'])} (hanya dicatat, tidak masuk biaya)", U),
        ("Umur siklus baterai (pembanding)", f"{f(e['battery_life_cycles'], 0)} siklus", A + "; tidak dipakai di biaya"),
        ("Ponsel navigasi pemanen", rp(e["nav_phone_per_harvester"]) + " (ponsel pribadi atau peta cetak)", U),
        ("Google Colab Pro", f"Rp {f(e['colab_month'], 0)} per bulan", A),
        ("Bensin", f"Rp {f(e['fuel_price_per_l'], 0)} per liter; {f(e['harvester_motor_km_per_l'], 0)} km per liter", A),
        ("Perawatan alat", f"{pct(e['maintenance_frac_year'], 0)} per tahun dari harga drone aktif dan cadangan", A),
        ("Sertifikasi pilot", rp(e["pilot_cert_per_person"]) + " per orang",
         A + "; acuan Peraturan Menteri Perhubungan Nomor PM 163 Tahun 2015"),
        ("Umur pakai drone", (f"{e['life_drone_months']} bulan (dibeli ulang)" if e.get("life_drone_months")
                              else "tidak dihitung terpisah: badan drone ikut diperbarui saat penggantian baterai"), U),
        ("Inflasi dan diskonto", "tidak dihitung (harga dan upah tetap 5 tahun)", A),
    ]


LIMITS = [
    "Recall 1,0, precision 1,0, dan tandan terlewat oleh pemanen manual 0 adalah batas atas: hasil utama hanya mengukur "
    "penghematan waktu mencari pohon. Kondisi yang lebih realistis ada di bagian sensitivitas.",
    "Tandan terlewat oleh pemanen manual: belum ada angka terverifikasi dari literatur; perlu sensus lapangan "
    "(sisa tandan matang setelah satu putaran panen di 1 sampai 2 blok).",
    "Upah dimodelkan per orang per hari kerja. Bila kebun membayar premi per tandan atau per ton dan ancak melekat pada "
    "pemanen, penghematan baru nyata jika jumlah pemanen benar-benar dikurangi atau dialihkan ke pekerjaan lain.",
    "Upah pemanen yang lebih tinggi dari upah operator dan bekerja 7 hari seminggu tanpa libur adalah asumsi pengguna dan kebun.",
    "Peta dibuat satu hari sebelum panen; tandan yang matang setelah survei baru dipanen pada putaran berikutnya (belum dimodelkan).",
    "Data pohon matang adalah data sintetis; sebaran spasialnya perlu divalidasi di lapangan.",
    "Galat Global Positioning System (GPS) ponsel sekitar 3 sampai 5 m, sedangkan jarak antar pohon 9 m; galat navigasi belum "
    "dimodelkan. Pemanen dianggap selalu menemukan pohon target lewat penomoran baris dan pohon.",
    "Jadwal penggantian baterai adalah keputusan pengguna. Model siklus baterai hanya pembanding; bila baterai mencapai "
    "umur siklusnya sebelum jadwal penggantian, peringatannya tercantum di bagian survei.",
    "Drone tanpa RTK: posisi foto memakai GPS drone biasa, dan galat posisinya dikoreksi dengan peta posisi pohon hasil "
    "inventaris RTK (bagian pemetaan).",
    "Tanpa inflasi dan tanpa diskonto selama 5 tahun.",
    "Satu lorong menutup 2 baris sehingga tiap pohon terlihat dari satu sisi; tandan di sisi lain bisa tertutup pelepah.",
    "Drone terbang 3 sampai 5 m di antara baris dan diterbangkan pilot secara manual: risiko tabrakan pelepah, kelelahan "
    "pilot, dan penyimpangan dari jalur lorong tidak dimodelkan.",
    "Tanah dianggap datar, semua rute bisa dilalui, dan jarak dihitung lurus.",
    "Tidak ada simulasi Monte Carlo; variasi dilaporkan antar 10 blok (rata-rata dan simpangan baku) dengan seed tetap.",
]

FIELD_DATA = [
    "Tandan terlewat oleh pemanen manual: sensus sisa tandan matang setelah satu putaran panen di 1 sampai 2 blok.",
    "Nasib tandan terlewat: dipanen putaran berikutnya atau menjadi busuk (untuk nilai tandan terlewat yang hilang).",
    "Recall dan precision YOLO pada foto drone di lapangan nyata.",
    "Waktu memeriksa pohon secara manual dan waktu panen per pohon (pengukuran dengan stopwatch).",
    "Sistem upah pemanen di kebun (per hari kerja atau premi per tandan), dan apakah jumlah pemanen bisa dikurangi.",
    "Waktu terbang efektif baterai drone dan umur siklus baterainya pada kondisi kebun (panas, angin, terbang rendah).",
    "Kepadatan dan sebaran pohon matang yang sebenarnya per putaran panen.",
]


def drone_text(cfg, meta):
    """Kalimat aturan drone pengganti, harga baterai, dan peringatan model siklus (dipakai di semua laporan)."""
    e, d1 = cfg["economics"], cfg["s1_drone"]
    bm = meta.get("battery_months", [])
    n, sp = meta.get("n_drone", d1.get("fixed_units")), meta.get("n_spare", d1.get("spare_units", 0))
    txt = (f"Armada S1 adalah {n} drone aktif ({meta.get('pilots', n)} pilot) dan {sp} drone cadangan tanpa pilot yang dibeli "
           f"sekali di awal, masing-masing {rp(e['drone_unit_price'])} termasuk {d1['batteries_per_drone']} baterai. ")
    if bm:
        txt += (f"Pada akhir bulan {', '.join(str(m) for m in bm)} baterai dianggap habis; baterai tidak dibeli terpisah, "
                f"melainkan dihitung pembelian 1 drone baru untuk setiap drone aktif ({n} x {rp(e['drone_unit_price'])}), "
                "dan drone lama menjadi cadangan. Pembelian tepat di akhir horizon tidak dihitung karena horizon berakhir, "
                "dan pembelian ulang karena umur drone dimatikan agar tidak dihitung ganda. ")
    txt += f"Harga satu baterai {rp_harga(e['battery_price'])} hanya dicatat dan tidak masuk biaya."
    return txt


def cycle_text(cfg, meta):
    """Peringatan model siklus baterai (pembanding)."""
    c = meta.get("siklus") or {}
    if not c:
        return ""
    s = (f"Model siklus (pembanding): setiap baterai terbang sekitar {f(c['siklus_per_baterai_per_bulan'], 0)} siklus per "
         f"bulan, sehingga mencapai {f(c['umur_siklus'], 0)} siklus pada bulan ke-{f(c['bulan_mencapai_umur'], 1)}.")
    if c.get("peringatan"):
        s += (f" **Peringatan:** ini lebih cepat dari jadwal penggantian tiap {f(c['interval_ganti_bulan'], 0)} bulan, "
              "sehingga baterai kemungkinan sudah melemah sebelum diganti; hasil utama tetap memakai jadwal penggantian "
              "yang ditetapkan.")
    return s


def cycle_cost(cfg, E, sorties):
    """Perkiraan (catatan saja, tidak masuk biaya): baterai diganti setiap mencapai umur siklus selama horizon panjang,
    dibanding aturan pembelian drone pengganti. Semua angka dari config, jumlah sortie, dan hasil biaya."""
    e, d1 = cfg["economics"], cfg["s1_drone"]
    meta = E["meta"]
    c = meta.get("siklus") or {}
    per, month = c.get("siklus_per_baterai_per_bulan", 0), c.get("bulan_mencapai_umur", math.inf)
    if not per or not math.isfinite(month):
        return None
    ML = e.get("months_long", 60)
    n_active = meta["n_drone"] * d1["batteries_per_drone"]
    k = math.floor(ML / month)
    n_batt = k * n_active
    cost = n_batt * e["battery_price"]
    rule = float(meta.get("battery_total_long", 0.0))
    diff = cost - rule
    return dict(sortie=sorties, hari_blok=e["cycles_per_month"] * cfg["blocks"]["days_per_cycle"],
                tanpa_survei=e["no_survey_day_frac"], baterai_aktif=n_active, siklus_per_bulan=per, bulan_umur=month,
                umur=e["battery_life_cycles"], horizon=ML, kali=k, baterai=n_batt, biaya=cost, aturan=rule,
                aturan_baterai=len(meta.get("battery_months", [])) * n_active, selisih=diff,
                hemat60=E["S1"]["net60"], hemat60_siklus=E["S1"]["net60"] - diff)


def cycle_cost_text(cfg, E, sorties, money=None, rumus=True):
    """Kalimat perkiraan biaya baterai menurut model siklus (bagian survei dan keterbatasan laporan akhir)."""
    money = money or rp
    r = cycle_cost(cfg, E, sorties)
    if r is None:
        return ""
    model = cfg["s1_drone"].get("model", "drone").split(",")[0]
    s1 = (f"Siklus per baterai per bulan dihitung dari sortie per blok x hari-blok per bulan x (1 - fraksi hari tanpa "
         f"survei) / baterai aktif = {f(r['sortie'], 0)} x {f(r['hari_blok'], 0)} x (1 - {f(r['tanpa_survei'], 2)}) / "
         f"{r['baterai_aktif']} = {f(r['siklus_per_bulan'], 1)} siklus, sehingga umur {f(r['umur'], 0)} siklus tercapai "
         f"pada bulan ke-{f(r['bulan_umur'], 1)}. ")
    s = (f"Bila baterai diganti setiap kali mencapai umur {f(r['umur'], 0)} siklus, selama "
         f"{r['horizon']} bulan dibutuhkan {r['kali']} kali penggantian x {r['baterai_aktif']} baterai aktif = "
         f"{r['baterai']} baterai, sekitar {money(r['biaya'])} pada harga {rp_harga(cfg['economics']['battery_price'])} "
         f"per baterai. Aturan pembelian drone pengganti memberi {r['aturan_baterai']} baterai baru dengan biaya "
         f"{money(r['aturan'])}, sehingga selisihnya {money(abs(r['selisih']))} "
         f"{'lebih besar' if r['selisih'] > 0 else 'lebih kecil'} menurut model siklus. Perkiraan ini hanya catatan dan "
         f"tidak masuk biaya hasil utama. Bila selisih itu ditambahkan ke biaya S1, hemat bersih {r['horizon']} bulan "
         f"menjadi {money(r['hemat60_siklus'])} dari {money(r['hemat60'])}, sehingga S1 "
         f"{'tetap lebih hemat' if r['hemat60_siklus'] > 0 else 'tidak lagi lebih hemat'} dari S0. Umur "
         f"{f(r['umur'], 0)} siklus adalah asumsi umum baterai litium polimer, bukan spesifikasi resmi {model}.")
    return (s1 + s) if rumus else s


# ------------------------------------------------------------------ laporan lengkap
def write_report(cfg, S, out):
    out = Path(out)
    X = _load(cfg, S, out)
    days, mean, sd, tot, sens, cost, rinci, sv, base, E = (X[k] for k in
                                                         ("days", "mean", "sd", "tot", "sens", "cost", "rinci", "sv", "base", "E"))
    e, hv, d1, dt = cfg["economics"], cfg["harvest"], cfg["s1_drone"], cfg["detection"]
    dec = S.get("dekomposisi") or {}
    sw = S.get("sweep_cek") or {}
    imp = pd.DataFrame(S.get("titik_impas") or [])
    v = S["validasi"]
    one = pd.DataFrame(S.get("uji_1_drone") or [])
    s0n, s1n = mean.N0, mean.N1
    meta = E["meta"]
    D = e["cycles_per_month"] * cfg["blocks"]["days_per_cycle"]
    L = []
    a = L.append

    a("# Laporan Simulasi Efisiensi Panen Kelapa Sawit")
    a("## S0 panen manual dan S1 survei drone dengan rute Traveling Salesman Problem (TSP)\n")
    a("> Dokumen ini dibuat otomatis oleh `run_all.py`. Semua angka dihitung dari `config.yaml` dan hasil simulasi; "
      "ubah asumsi di `config.yaml` lalu jalankan ulang. Simulasi ini adalah model dua dimensi untuk "
      "ekstrapolasi ke skala kebun sekitar 1.000 hektar, bukan simulasi fisika penuh.\n")
    if S.get("cepat"):
        a("> **Mode cepat:** sensitivitas, titik impas, dan diagram tornado tidak dihitung. "
          "Jalankan `python run_all.py` tanpa `--cepat` untuk hasil lengkap.\n")

    # ------------------------------------------------------------ ringkasan
    a("## Ringkasan angka kunci\n")
    a(f"- **Kebun:** {f(v['pohon'], 0)} pohon (selisih dengan `sector_index.csv`: {v['mismatch']}), dibagi menjadi "
      f"10 blok harian masing-masing {f(mean.luas_ha, 2)} hektar. Rata-rata {f(mean.pohon_matang, 0)} pohon matang per blok "
      f"({pct(v['pohon_matang_maks1'] / v['pohon'])} dari semua pohon, maksimal 1 tandan per pohon).")
    a(f"- **Deteksi S1:** recall {f(dt['recall'], 2)}, precision {f(dt['precision'], 2)}; rata-rata "
      f"{f(mean.fn1, 0)} tandan terlewat dan {f(mean.fp1, 0)} pohon salah deteksi per blok.")
    a(f"- **S1 drone:** {d1.get('model', 'drone')}. {int(mean.s1_drone)} drone aktif + {meta.get('n_spare', 0)} cadangan, "
      f"{f(mean.s1_sortie, 0)} sortie per blok, survei rata-rata {f(mean.s1_survei_jam, 2)} jam dan paling lama "
      f"{f(X['days'].s1_survei_jam.max(), 2)} jam (batas {f(d1['survey_hours_limit'], 0)} jam; sebagai informasi "
      f"{f(mean.s1_survei_jam_avail80, 2)} jam bila ketersediaan {pct(d1['availability'], 0)}, faktor ini tidak dipakai "
      f"karena ada drone cadangan). Pilot: {meta['pilots']} orang.")
    a(f"- **Pemanen minimum agar selesai dalam {f(hv['work_hours'], 0)} jam:** S0 {f(s0n, 1)} orang per blok, "
      f"S1 {f(s1n, 1)} orang per blok (berkurang {f((1 - s1n / s0n) * 100, 1)}%). Jam-orang: "
      f"{f(mean.ph0, 0)} dibanding {f(mean.ph1, 0)} (berkurang {f((1 - mean.ph1 / mean.ph0) * 100, 1)}%).")
    a(f"- **Biaya total** (lensa {e['main_lens']}, hari tanpa survei memakai tenaga fleksibel):")
    a("")
    a("| Skenario | Modal awal | Biaya per bulan | Total 60 bulan | Total 36 bulan | Total 12 bulan |")
    a("|---|---|---|---|---|---|")
    for sc in eco.SCEN:
        a(f"| {eco.NAMES[sc]} | {rp(E[sc]['modal'])} | {rp(E[sc]['biaya_bulan'])} | {rp(E[sc]['total60'], 'miliar')} | "
          f"{rp(E[sc]['total36'], 'miliar')} | {rp(E[sc]['total12'], 'miliar')} |")
    a("")
    a("| Dibanding S0 | Hemat per bulan | Balik modal | Hemat bersih 60 bulan | Hemat bersih 36 bulan | Hemat bersih 12 bulan |")
    a("|---|---|---|---|---|---|")
    for sc in ("S1",):
        a(f"| {eco.NAMES[sc]} | {rp(E[sc]['hemat_bulan'])} | {pb(E[sc]['payback'])} | {rp(E[sc]['net60'])} | "
          f"{rp(E[sc]['net36'])} | {rp(E[sc]['net12'])} |")
    a("\nNilai negatif berarti lebih mahal dari S0.\n")

    # ------------------------------------------------------------ tujuan
    a("## 1. Tujuan dan skenario\n")
    a("Mengukur apakah panen yang dipandu peta pohon matang (hasil survei satu hari sebelum panen) lebih efisien dan lebih "
      f"murah daripada panen keliling manual, pada kebun sekitar 1.000 hektar yang dipanen 1 blok per hari "
      f"(rotasi {cfg['blocks']['days_per_cycle']} hari).\n")
    a("| Skenario | Survei satu hari sebelum panen | Pemanen mendatangi | Waktu di tiap pohon | Recall dan precision |")
    a("|---|---|---|---|---|")
    a(f"| S0 manual | tidak ada | semua pohon (jalan lurus di garis tengah lorong, memeriksa 2 baris) | "
      f"{f(hv['check_s'], 0)} detik memeriksa | melihat langsung |")
    a(f"| {eco.NAMES['S1']} | {meta['n_drone']} drone aktif + {meta.get('n_spare', 0)} cadangan, dipandu pilot, "
      f"{f(d1['speed_mps'], 1)} m/s | pohon target (rute TSP) | "
      f"{f(hv['confirm_s'], 0)} detik konfirmasi | {f(dt['recall'], 2)} dan {f(dt['precision'], 2)} |\n")

    # ------------------------------------------------------------ asumsi
    a("## 2. Asumsi dan sumber\n")
    a("Tanda **[A]** berarti asumsi yang belum divalidasi data lapangan. \"Ditetapkan pengguna\" berarti angka yang "
      "diputuskan pemilik penelitian, bukan fakta literatur.\n")
    a("| Parameter | Nilai | Status atau sumber |")
    a("|---|---|---|")
    for r in _assumptions(cfg, S):
        a(f"| {r[0]} | {r[1]} | {r[2]} |")
    a("")

    # ------------------------------------------------------------ metode
    a("## 3. Metode\n")
    a("1. **Data.** `tree_ground_truth.csv` dibaca apa adanya lalu dicocokkan per sektor dengan `sector_index.csv` "
      f"({f(v['sektor_index'], 0)} sektor, selisih {v['mismatch']}). Pohon dengan minimal 1 tandan matang dihitung 1 tandan.")
    a(f"2. **Blok harian.** Kebun dibagi grid 5 x 2. Garis potong jatuh di antara pohon (jarak pohon terdekat ke garis "
      f"potong {f(S['jarak_potong_min_m'][0], 2)} m arah x dan {f(S['jarak_potong_min_m'][1], 2)} m arah y). "
      "Hari 1 adalah blok kiri bawah yang berisi sektor S_000_000 (sektor misi Gazebo).")
    a("3. **Deteksi.** Tiap pohon matang diundi sekali dengan undian tetap: terdeteksi bila angka acak lebih kecil dari recall. "
      "Jumlah salah deteksi = deteksi benar x (1 - precision) / precision, dipilih dari pohon tanpa tandan matang.")
    a(f"4. **Survei S1.** Lintasan bolak-balik: 1 lorong = {d1.get('rows_per_lane', 2)} baris, drone di tengah lorong, "
      f"lorong sejajar baris (sekitar {f(base.panjang_lorong_m, 0)} m termasuk putar balik {d1['lane_overshoot_m']} m di luar blok). "
      f"Jumlah lorong per sortie dipilih otomatis sebanyak mungkin dalam rencana terbang "
      f"{f(d1['battery_capacity_min'] * (1 - d1['battery_reserve_frac']), 0)} menit. Drone mendarat di ujung lorong terakhir, "
      f"pilot menyusul dengan motor, siklus mendarat + ganti baterai + lepas landas {f(d1['cycle_min'], 0)} menit. "
      f"{d1['batteries_per_drone']} baterai per drone diisi bergiliran ({f(d1['charge_min'], 0)} menit); penjadwal mengecek "
      f"waktu tunggu pengisian. Armada utama {d1.get('fixed_units') or 'minimum'} drone aktif (dipandu pilot secara manual "
      f"mengikuti lorong) dan {d1.get('spare_units', 0)} drone cadangan, lorong dibagi rata ke drone aktif. Jumlah drone "
      "tidak ditambah otomatis bila survei melewati batas jam.")
    a(f"5. **Inventaris posisi pohon (sekali).** Satu motor ber-RTK melewati semua lorong, "
      f"{f(cfg['inventaris']['speed_mps'], 1)} m/s, persiapan {cfg['inventaris']['setup_min']} menit, putar balik "
      f"{cfg['inventaris']['turn_s']} detik; waktunya menentukan upah operator inventaris. Peta posisi pohon ini juga "
      "dipakai untuk koreksi posisi di bagian pemetaan.")
    a("6. **Panen per pemanen.** Tiap pemanen punya ancak dan motor berkeranjang, menyetor ke titik kumpul di tepi blok. "
      "S0 berjalan lurus di garis tengah lorong, berhenti memeriksa tiap pohon di kiri dan kanan, dan hanya berbelok ke pohon "
      "matang lalu kembali ke lorong. Pola zigzag (mendatangi tiap pohon) menjadi sensitivitas. Ancak S0 dibagi dengan jumlah "
      "pohon sama; ancak S1 dibagi dengan jumlah target sama (beban dari peta), lalu rute tiap ancak diselesaikan sebagai TSP.")
    a(f"7. **Aturan gerak.** Pindah lebih dari {hv['ride_threshold_m']} m naik motor (naik dan turun masing-masing "
      f"{hv['mount_s']} detik, {f(hv['motor_loaded_mps'], 0)} m/s bermuatan, {f(hv['motor_empty_mps'], 0)} m/s kosong), "
      f"selain itu jalan kaki {f(hv['walk_mps'], 1)} m/s. Keranjang penuh {hv['motor_capacity']} tandan dibawa ke titik kumpul, "
      f"bongkar {f(hv['unload_min'], 0)} menit. Waktu kerja dibagi faktor kecepatan pemanen (lognormal, koefisien variasi "
      f"{f(hv['speed_cv'], 2)}, seed tetap).")
    a("8. **Berbagi beban.** Pemanen yang selesai lebih awal mengambil separuh pohon yang belum dikerjakan di ujung rute pemanen "
      "dengan sisa waktu terpanjang. Aturan sama untuk S0 dan S1.")
    a("9. **TSP.** Tetangga terdekat (nearest neighbor), lalu perbaikan 2-opt, dibandingkan dengan batas bawah "
      "pohon rentang minimum (minimum spanning tree).")
    a(f"10. **Pemanen minimum.** Pencarian biner jumlah pemanen agar pemanen paling lama selesai dalam {f(hv['work_hours'], 0)} jam.")
    a(f"11. **Biaya.** Upah harian = upah bulanan / {e['hk_per_month']} hari kerja. Lensa A = jumlah pemanen x upah harian; "
      "lensa B = jam-orang / jam kerja x upah harian. Panen "
      f"{f(D, 0)} hari-blok per bulan. Pada hari tanpa survei ({pct(e['no_survey_day_frac'], 0)}) S1 memakai prosedur S0: "
      "kasus *tenaga fleksibel* (tambah tenaga harian hari itu) atau *jumlah pemanen tetap* (selalu setara S0). "
      "Nilai tandan terlewat yang hilang dihitung sebagai biaya. " + drone_text(cfg, meta) + " Pembelian drone pengganti "
      "dihitung sebagai kejadian pada bulan terjadwal (bukan biaya rata per bulan). Waktu balik modal = bulan pertama ketika "
      "biaya kumulatif S1 tidak lebih besar dari S0 (interpolasi antarbulan). Horizon utama 60 bulan; 12 bulan sebagai "
      "pembanding.\n")

    # ------------------------------------------------------------ hasil
    a("## 4. Hasil\n")
    a("### 4.1 Hasil per hari\n")
    a("| Hari | Pohon matang | Sortie S1 | Survei S1 (jam) | Pemanen S0 | Pemanen S1 | "
      "Jam-orang S0 | Jam-orang S1 | Tandan terlewat | Salah deteksi |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in days.iterrows():
        a(f"| {int(float(r.hari))} | {f(r.pohon_matang, 0)} | {int(r.s1_sortie)} | {f(r.s1_survei_jam, 2)} | "
          f"{int(r.N0)} | {int(r.N1)} | {f(r.ph0, 1)} | {f(r.ph1, 1)} | {int(r.fn1)} | {int(r.fp1)} |")
    a(f"| **Rata-rata ± simpangan baku** | {f(mean.pohon_matang, 0)} ± {f(sd.pohon_matang, 0)} | {f(mean.s1_sortie, 0)} | "
      f"{f(mean.s1_survei_jam, 2)} | {f(mean.N0, 1)} ± {f(sd.N0, 1)} | "
      f"{f(mean.N1, 1)} ± {f(sd.N1, 1)} | {f(mean.ph0, 1)} ± {f(sd.ph0, 1)} | {f(mean.ph1, 1)} ± {f(sd.ph1, 1)} | "
      f"{f(mean.fn1, 0)} | {f(mean.fp1, 0)} |")
    a(f"| **Total 10 hari** | {f(tot.pohon_matang, 0)} | {f(tot.s1_sortie, 0)} | {f(tot.s1_survei_jam, 1)} | "
      f"{f(tot.N0, 0)} hari kerja | {f(tot.N1, 0)} hari kerja | {f(tot.ph0, 0)} | "
      f"{f(tot.ph1, 0)} | {f(tot.fn1, 0)} | {f(tot.fp1, 0)} |\n")
    a("![Perbandingan harian](grafik/perbandingan_harian.png)\n")
    a(f"Porsi waktu mencari (memeriksa dan berjalan antar pohon) pada S0 = {f(mean.porsi_cari_S0_pct, 1)}% dari jam-orang. "
      "Inilah batas atas penghematan jam-orang yang bisa diberikan peta, karena waktu panen per pohon sama di semua skenario.\n")
    a("![Dekomposisi waktu](grafik/dekomposisi_waktu.png)\n")

    a("### 4.2 Survei, baterai, dan uji kelayakan 1 drone\n")
    a(f"- Lorong per blok: {int(base.lorong)} lorong x {f(base.panjang_lorong_m, 0)} m; {f(mean.s1_sortie, 0)} sortie per blok "
      f"dengan {int(mean.s1_drone)} drone.")
    a(f"- Satu sortie {int(base.s1_lorong_per_sortie)} lorong, terbang paling lama {f(base.s1_sortie_maks_mnt, 1)} menit dari "
      f"rencana {f(base.s1_budget_mnt, 0)} menit ({f(base.s1_util_kapasitas * 100, 0)}% dari kapasitas). Tunggu pengisian "
      f"baterai: {f(base.s1_tunggu_charge_mnt, 0)} menit. Pilot berpindah paling jauh {f(base.s1_pilot_geser_maks_mnt, 1)} "
      "menit (selalu lebih singkat dari waktu terbang).")
    if cycle_text(cfg, meta):
        a("- " + cycle_text(cfg, meta))
    a(f"- Inventaris posisi pohon (sekali): 1 lintasan motor {f(base.inventaris_jam, 2)} jam per blok, "
      f"{f(tot.inventaris_jam, 1)} jam untuk seluruh kebun.")
    a(f"- Pengolahan citra di Google Colab Pro: sekitar {f(base.proses_frame, 0)} frame, {f(base.proses_gb, 1)} gigabyte; "
      f"unggah {f(base.proses_unggah_jam, 1)} jam + inferensi {f(base.proses_infer_jam, 1)} jam = "
      f"{f(base.proses_total_jam, 1)} jam (batas semalam {cfg['processing']['overnight_limit_h']} jam; sangat bergantung "
      "kecepatan internet kebun).\n")
    if len(one):
        a("**Uji kelayakan 1 drone** (bukan skenario utama; hasil utama tetap memakai armada utama):\n")
        a("| Uji | Drone | Sortie per blok | Survei rata-rata (jam) | Survei terlama (jam) | Terlama dengan ketersediaan (jam) | "
          f"Tidak lebih dari {f(d1['survey_hours_limit'], 0)} jam | Juga dengan ketersediaan |")
        a("|---|---|---|---|---|---|---|---|")
        for _, r in one.iterrows():
            a(f"| {r['uji']} | {int(r['drone'])} | {f(r['sortie_per_blok'], 1)} | {f(r['survei_jam_rata'], 2)} | "
              f"{f(r['survei_jam_maks'], 2)} | {f(r['survei_jam_ketersediaan_maks'], 2)} | {yn(r['memenuhi_batas_jam'])} | "
              f"{yn(r['memenuhi_batas_dengan_ketersediaan'])} |")
        a("\nVariasi kecepatan 3 sampai 4 m/s dan lorong 3 baris mengubah jarak dan sudut pandang kamera, sehingga "
          "**harus divalidasi ulang terhadap akurasi deteksi** sebelum dipakai.\n")
    if sens is not None:
        a("| Varian survei S1 | Drone | Sortie per blok | Survei (jam) |")
        a("|---|---|---|---|")
        a(f"| Utama | {int(base.s1_drone)} | {int(base.s1_sortie)} | {f(base.s1_survei_jam, 2)} |")
        for _, r in sv[sv.param != ""].drop_duplicates(["param", "nilai"]).iterrows():
            sub = sv[(sv.param == r.param) & (sv.nilai == r.nilai)]
            lab = ("kapasitas baterai " + r.nilai + " menit" if "capacity" in r.param
                   else "pulang ke titik awal tiap sortie" if r.nilai == "return_home" else "ganti baterai di tempat")
            a(f"| {lab} | {int(float(sub.s1_drone.max()))} | {f(pd.to_numeric(sub.s1_sortie).mean(), 0)} | "
              f"{f(pd.to_numeric(sub.s1_survei_jam).mean(), 2)} |")
        a("")

    a("### 4.3 Kualitas rute TSP\n")
    a(f"Total panjang rute semua ancak per blok: tetangga terdekat {f(mean.tsp_nn_km, 1)} km, setelah perbaikan "
      f"{f(mean.tsp_opt_km, 1)} km (lebih pendek {f(mean.tsp_perbaikan_pct, 1)}%). Rasio terhadap batas bawah pohon rentang "
      f"minimum {f(mean.tsp_vs_mst, 2)} (rute optimal selalu tidak lebih pendek dari batas bawah ini).\n")

    a("### 4.4 Dekomposisi penghematan pemanen\n")
    if not dec:
        a("Tidak dihitung pada mode cepat.\n")
    else:
        a("| | S0 | S1 | Selisih |")
        a("|---|---|---|---|")
        a(f"| Tanpa berbagi beban | {f(dec['pemanen_S0_tanpa_ws'], 1)} | {f(dec['pemanen_S1_tanpa_ws'], 1)} | "
          f"{f(dec['hemat_pemanen_total_tanpa_ws'], 1)} |")
        a(f"| Dengan berbagi beban (utama) | {f(dec['pemanen_S0_ws'], 1)} | {f(dec['pemanen_S1_ws'], 1)} | "
          f"{f(dec['hemat_a_cek_dilewati'], 1)} |\n")
        a(f"- (a) Karena **pemeriksaan dan perjalanan ke pohon tanpa tandan dilewati**: {f(dec['hemat_a_cek_dilewati'], 1)} "
          f"pemanen per blok ({f(dec['hemat_jamorang_a'], 0)} jam-orang).")
        a(f"- (b) Karena **ancak seimbang dari peta** (hilang bila pemanen saling membantu): "
          f"{f(dec['hemat_b_ancak_seimbang'], 1)} pemanen per blok ({f(dec['hemat_jamorang_b'], 1)} jam-orang).\n")

    a("### 4.5 Biaya dan waktu balik modal\n")
    a("| Lensa | Hari tanpa survei | Skenario | Modal awal | Biaya per bulan | Hemat bersih 60 bulan | Hemat bersih 12 bulan | "
      "Balik modal |")
    a("|---|---|---|---|---|---|---|---|")
    for _, r in cost.iterrows():
        a(f"| {r.lensa} | {'tenaga fleksibel' if r.hari_tanpa_survei == 'flexible' else 'jumlah pemanen tetap'} | {r.skenario} | "
          f"{rp(r.modal_awal)} | {rp(r.biaya_bulan)} | "
          f"{'-' if r.skenario == 'S0' else rp(r.hemat_bersih_60_bulan)} | "
          f"{'-' if r.skenario == 'S0' else rp(r.hemat_bersih_12_bulan)} | "
          f"{'-' if r.skenario == 'S0' else pb(float(r.balik_modal_bulan))} |")
    a("\nRincian skenario utama:\n")
    a("| Skenario | Jenis | Pos | Rupiah |")
    a("|---|---|---|---|")
    for _, r in rinci.iterrows():
        if r.rupiah != 0:
            a(f"| {r.skenario} | {r.jenis} | {r.pos} | {rp(r.rupiah)} |")
    a("")
    # dari mana selisihnya
    o0, o1 = E["S0"]["opex"], E["S1"]["opex"]
    a("**Dari mana selisih biaya per bulan** (positif = lebih hemat dari S0):\n")
    a("| Pos | S1 |")
    a("|---|---|")
    keys = list(dict.fromkeys(list(o0) + list(o1)))
    for k in keys:
        d1_ = o0.get(k, 0.0) - o1.get(k, 0.0)
        if abs(d1_) > 0:
            a(f"| {k} | {rp(d1_)} |")
    a(f"| **Total** | **{rp(E['S1']['hemat_bulan'])}** |\n")
    a("![Biaya kumulatif 12 bulan (pembanding)](grafik/biaya_kumulatif.png)\n")

    a("### 4.6 Horizon 3 dan 5 tahun\n")
    a("Harga dan upah dianggap tetap. " + drone_text(cfg, meta) +
      f" Total pembelian drone pengganti dalam {e.get('months_long', 60)} bulan: {rp(meta.get('battery_total_long', 0))}.\n")
    a("| Skenario | Total 36 bulan | Hemat bersih 36 bulan | Total 60 bulan | Hemat bersih 60 bulan |")
    a("|---|---|---|---|---|")
    for sc in eco.SCEN:
        a(f"| {eco.NAMES[sc]} | {rp(E[sc]['total36'], 'miliar')} | {'-' if sc == 'S0' else rp(E[sc]['net36'])} | "
          f"{rp(E[sc]['total60'], 'miliar')} | {'-' if sc == 'S0' else rp(E[sc]['net60'])} |")
    a("\n![Biaya 5 tahun](grafik/biaya_kumulatif_5_tahun.png)\n")
    a("**Per tahun** (tahun 1 memuat modal awal; negatif = lebih mahal dari S0):\n")
    a("| Tahun | Biaya S0 | Biaya S1 | Hemat S1 | Hemat kumulatif S1 |")
    a("|---|---|---|---|---|")
    k1 = 0.0
    for i in range(len(E["S0"]["per_year"])):
        c0, c1 = (E[sc]["per_year"][i] for sc in eco.SCEN)
        k1 += c0 - c1
        a(f"| {i + 1} | {rp(c0, 'miliar')} | {rp(c1, 'miliar')} | {rp(c0 - c1)} | {rp(k1)} |")
    a("\n![Per tahun](grafik/biaya_per_tahun.png)\n")

    a("### 4.7 Sensitivitas dan titik impas\n")
    if sens is None:
        a("Tidak dihitung pada mode cepat.\n")
    else:
        a("**Titik impas** (nilai parameter saat S1 sama mahalnya dengan S0; parameter lain tetap pada nilai utama):\n")
        a("| Parameter | Rentang uji | S1, 60 bulan | S1, 12 bulan |")
        a("|---|---|---|---|")
        for p in dict.fromkeys(imp.parameter):
            sub = imp[imp.parameter == p]
            r0 = sub.iloc[0]
            rng = f"{impas_value(p, r0.rentang_min) or f(r0.rentang_min, 2)} sampai {impas_value(p, r0.rentang_maks) or f(r0.rentang_maks, 2)}"
            cells = []
            for sc in ("S1",):
                for hz in (60, 12):
                    q = sub[(sub.skenario == sc) & (sub.horizon_bulan == hz)]
                    cells.append(impas_cell(q.iloc[0]) if len(q) else "-")
            a(f"| {r0.label} | {rng} | " + " | ".join(cells) + " |")
        a(f"\nNilai tandan terlewat yang hilang dihitung pada recall {f(cfg['sensitivity'].get('fn_loss_at_recall', 0.95), 2)}, "
          "karena pada recall 1,0 tidak ada tandan terlewat.\n")
        a("**Grafik utama: waktu memeriksa pohon secara manual.** Hanya S0 yang bergantung pada waktu ini.\n")
        a("![Grafik utama](grafik/grafik_utama_waktu_cek.png)\n")
        a("| Parameter | Nilai | Pemanen S0 | Pemanen S1 | Hemat bersih 60 bulan S1 | Hemat bersih 12 bulan S1 |")
        a("|---|---|---|---|---|---|")
        for _, r in sens.iterrows():
            a(f"| {param_label(r.parameter, cfg['sensitivity'].get('fn_loss_at_recall', 0.95))} | {value_label(r.nilai)} | "
              f"{f(r.N0, 1)} | {f(r.N1, 1)} | {rp(r.hemat_bersih60_S1)} | {rp(r.hemat_bersih12_S1)} |")
        a("")
        rl = pd.DataFrame(S.get("recall_impas_kerugian") or [])
        if len(rl):
            a("**Recall impas S1 terhadap nilai tandan terlewat yang hilang:**\n")
            a("| Nilai tandan terlewat yang hilang | Recall impas 60 bulan | Recall impas 12 bulan |")
            a("|---|---|---|")
            for v_ in dict.fromkeys(rl.fn_loss_frac):
                cells = []
                for hz in (60, 12):
                    q = rl[(rl.fn_loss_frac == v_) & (rl.horizon_bulan == hz)].iloc[0]
                    cells.append(f(q.recall_impas, 3) if q.recall_impas is not None and q.recall_impas == q.recall_impas
                                 else q.keterangan)
                a(f"| {pct(v_, 0)} | " + " | ".join(cells) + " |")
            a("\n![Recall impas terhadap kerugian](grafik/recall_impas_vs_kerugian.png)\n")
        if (out / "grafik" / "sensitivitas_tandan_terlewat_manual.png").exists():
            a("![Tandan terlewat oleh pemanen manual](grafik/sensitivitas_tandan_terlewat_manual.png)\n")
        a("![Sensitivitas](grafik/sensitivitas.png)\n")
        a("![Tornado S1](grafik/tornado_S1.png)\n")
        if (out / "grafik" / "biaya_5_tahun_recall_rendah.png").exists():
            a("Ilustrasi kondisi lebih realistis (recall lebih rendah, parameter lain tetap):\n")
            a("![Recall lebih rendah](grafik/biaya_5_tahun_recall_rendah.png)\n")

    # ------------------------------------------------------------ diskusi
    a("## 5. Diskusi\n")
    red = (1 - s1n / s0n) * 100
    a(f"1. **Efisiensi tenaga.** Peta mengurangi kebutuhan pemanen sekitar {f(red, 0)}% karena pemanen tidak lagi berhenti "
      f"dan berjalan ke sekitar {f(100 - mean.kunjungan1 / mean.kunjungan0 * 100, 0)}% pohon yang tidak berbuah matang. "
      f"Sisanya ({f(100 - mean.porsi_cari_S0_pct, 0)}% jam-orang S0) adalah panen, perjalanan motor, naik dan turun motor, "
      "dan bongkar di titik kumpul yang tetap ada di S1.")
    for sc in ("S1",):
        n60 = E[sc]["net60"]
        a(f"2. **{eco.NAMES[sc]}.** Hemat per bulan {rp(E[sc]['hemat_bulan'])}, balik modal "
          f"{pb(E[sc]['payback'])}, hemat bersih 5 tahun {rp(n60)} "
          f"({'lebih murah' if n60 > 0 else 'lebih mahal'} dari S0 pada kondisi utama).")
    rec = ""
    if len(imp):
        q = imp[(imp.parameter == "detection.recall") & (imp.horizon_bulan == 60)].set_index("skenario")
        if "S1" in q.index:
            rec = (f" Pada horizon 5 tahun, S1 masih lebih murah dari S0 selama recall di atas {impas_cell(q.loc['S1'])} "
                   "(parameter lain tetap).")
    a("3. **Kondisi utama adalah batas atas.** Recall 1,0, precision 1,0, dan pemanen manual tanpa tandan terlewat berarti "
      "tidak ada kerugian akibat deteksi. Bila recall turun, nilai tandan terlewat menjadi biaya." + rec +
      " Titik impas lengkap ada di bagian 4.7.")
    fx = cost[(cost.lensa == e["main_lens"]) & (cost.hari_tanpa_survei == "fixed_heads")].set_index("skenario")
    a("4. **Sistem upah menentukan.** Penghematan hanya nyata bila jumlah pemanen benar-benar bisa dikurangi atau dialihkan. "
      f"Bila jumlah pemanen harus tetap setara S0 (kasus *jumlah pemanen tetap*), hemat bersih S1 menjadi "
      f"{rp(fx.loc['S1', 'hemat_bersih_60_bulan'])} dalam 60 bulan ({rp(fx.loc['S1', 'hemat_bersih_12_bulan'])} dalam 12 bulan). "
      "Bila kebun membayar premi per tandan, penghematan upah juga bisa jauh lebih kecil.")
    if dec:
        a(f"5. **Berbagi beban penting.** Tanpa aturan ini kebutuhan pemanen S0 naik sekitar "
          f"{f((dec['pemanen_S0_tanpa_ws'] / dec['pemanen_S0_ws'] - 1) * 100, 0)}% karena variasi kecepatan dan kepadatan buah antar ancak.")
    a("")

    a("## 6. Hubungan dengan simulasi Gazebo\n")
    a("- Kecepatan drone 2 m/s dan pola 1 lorong = 2 baris sama dengan misi 4 lorong di sektor S_000_000 "
      "(Gazebo Sim 8 + ArduPilot Software-In-The-Loop, drone Iris).")
    a("- Recall dan precision YOLOv8n dari Gazebo (lingkungan bersih) menjadi batas atas. Setelah evaluasi lapangan, ganti "
      "`detection.recall` dan `detection.precision` lalu jalankan ulang.")
    a("- Model dua dimensi ini tidak mensimulasikan dinamika terbang, angin, atau kamera; ia memakai geometri kebun dan parameter "
      "Gazebo untuk mengekstrapolasi ke skala kebun.\n")

    a("## 7. Keterbatasan\n")
    for t in LIMITS:
        a(f"- {t}")
    a("- Hasil tidak dipaksa menguntungkan S1; untuk kondisi yang rugi, syarat impasnya dilaporkan di bagian 4.7.\n")

    a("## 8. Data lapangan yang masih dibutuhkan\n")
    for i, t in enumerate(FIELD_DATA, 1):
        a(f"{i}. {t}")
    a("")

    a("## Rujukan\n")
    a("- Camperos-Reyes, J.E., Sánchez-Rodriguez, S., Pulido-Álvarez, N.F., Ruiz-Alvarez, E., Mosquera-Montoya, M. (2024). "
      "Assessing labor productivity in the harvest of crops planted with *Elaeis oleifera x Elaeis guineensis* crossings "
      "in an oil palm plantation from Colombia. *Oilseeds and fats, Crops and Lipids* 31, 16. https://doi.org/10.1051/ocl/2024014 "
      "(pemotong sekitar 6 detik melewati pohon tanpa tandan; sekitar 102,5 detik untuk pohon dengan 4 tandan).")
    a("- Peraturan Menteri Perhubungan Nomor PM 163 Tahun 2015 tentang pengoperasian pesawat tanpa awak: acuan jenis biaya "
      "sertifikasi pilot (nominal biaya adalah asumsi).")
    a("- Angka persentase tandan terlewat oleh pemanen manual: tidak tersedia dari literatur yang terverifikasi, dijadikan sensitivitas.")
    text = "\n".join(L) + "\n"
    (out / "LAPORAN_SIMULASI.md").write_text(text, encoding="utf-8")
    return text


# ------------------------------------------------------------------ ringkasan 1 halaman
def write_summary(cfg, S, out):
    out = Path(out)
    X = _load(cfg, S, out)
    mean, E = X["mean"], X["E"]
    e, dt, d1 = cfg["economics"], cfg["detection"], cfg["s1_drone"]
    v = S["validasi"]
    imp = pd.DataFrame(S.get("titik_impas") or [])
    L = []
    a = L.append
    a("# Ringkasan Hasil Simulasi Panen Kelapa Sawit\n")
    a(f"Kondisi utama: {f(v['pohon'], 0)} pohon, {pct(v['pohon_matang_maks1'] / v['pohon'])} pohon matang; "
      f"recall {f(dt['recall'], 2)} dan precision {f(dt['precision'], 2)} (batas atas); tandan terlewat oleh pemanen manual "
      f"{pct(e['manual_miss_frac'], 0)}; S1 {E['meta']['n_drone']} drone aktif + {E['meta'].get('n_spare', 0)} cadangan "
      f"({d1.get('model', 'drone')}); upah pemanen {rp(e['harvester_wage_month'])} per bulan ({e['hk_per_month']} hari kerja). "
      "Horizon utama 60 bulan, 12 bulan sebagai pembanding. Angka lengkap ada di LAPORAN_SIMULASI.md.\n")
    a(drone_text(cfg, E["meta"]) + "\n")
    if cycle_text(cfg, E["meta"]):
        a(cycle_text(cfg, E["meta"]) + "\n")
    a(f"**Pemanen per blok:** S0 {f(mean.N0, 1)} orang, S1 {f(mean.N1, 1)} orang "
      f"(berkurang {f((1 - mean.N1 / mean.N0) * 100, 1)}%).\n")
    a("| Skenario | Modal awal | Hemat per bulan | Hemat bersih 60 bulan | Hemat bersih 36 bulan | Hemat bersih 12 bulan | Balik modal |")
    a("|---|---|---|---|---|---|---|")
    a(f"| {eco.NAMES['S0']} | - | - | - | - | - | - |")
    for sc in ("S1",):
        a(f"| {eco.NAMES[sc]} | {rp(E[sc]['modal'])} | {rp(E[sc]['hemat_bulan'])} | {rp(E[sc]['net60'])} | "
          f"{rp(E[sc]['net36'])} | {rp(E[sc]['net12'])} | {pb(E[sc]['payback'])} |")
    a("\nNilai negatif berarti lebih mahal dari S0.\n")
    if len(imp):
        a("**Titik impas utama** (parameter lain tetap pada nilai utama):\n")
        a("| Parameter | S1, 60 bulan | S1, 12 bulan |")
        a("|---|---|---|")
        for p in ("detection.recall", "detection.precision", "economics.manual_miss_frac", "harvest.check_s",
                  "economics.harvester_wage_month"):
            sub = imp[imp.parameter == p]
            if sub.empty:
                continue
            cells = []
            for sc in ("S1",):
                for hz in (60, 12):
                    q = sub[(sub.skenario == sc) & (sub.horizon_bulan == hz)]
                    cells.append(impas_cell(q.iloc[0]) if len(q) else "-")
            a(f"| {sub.iloc[0].label} | " + " | ".join(cells) + " |")
        a("")
    else:
        a("Titik impas tidak dihitung (mode cepat).\n")
    a("**Asumsi utama yang belum divalidasi [A]:** waktu memeriksa pohon secara manual "
      f"{cfg['harvest']['check_s']} detik; waktu panen {f(cfg['harvest']['harvest_min_per_tree'], 1)} menit per pohon; "
      f"kecepatan jalan dan motor; nilai tandan terlewat yang hilang {pct(e['fn_loss_frac'], 0)}; hari tanpa survei "
      f"{pct(e['no_survey_day_frac'], 0)}; perawatan alat "
      f"{pct(e['maintenance_frac_year'], 0)} per tahun; harga bensin; biaya Google Colab Pro; biaya sertifikasi pilot; "
      "waktu terbang efektif baterai; umur siklus baterai.\n")
    a("**Data lapangan yang masih dibutuhkan:**\n")
    for i, t in enumerate(FIELD_DATA, 1):
        a(f"{i}. {t}")
    a("")
    text = "\n".join(L) + "\n"
    (out / "RINGKASAN_HASIL.md").write_text(text, encoding="utf-8")
    return text
