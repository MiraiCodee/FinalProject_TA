"""Laporan akhir bergaya Bab 4 tugas akhir: LAPORAN_AKHIR.md dan LAPORAN_AKHIR.docx.

Satu model dokumen (daftar elemen) dirender ke Markdown dan Word, sehingga isi, urutan, dan
penomoran gambar dan tabel selalu sama. Rujukan di teks ditulis [[gambar:kunci]] atau [[tabel:kunci]]
lalu diganti menjadi "Gambar 4.x" atau "Tabel 4.x" sesuai urutan kemunculan.
Semua angka dibaca dari config.yaml, ringkasan simulasi, dan tabel hasil (tidak ditulis di kode).
"""
import json
import math
import re
from pathlib import Path

import pandas as pd

from . import economics as eco
from .report import (FIELD_DATA, LIMITS, _assumptions, _load, cycle_cost_text, cycle_text, drone_text, f, impas_cell, pb,
                     pct, rp, yn)

CHAPTER = 4
KIND_ROWS = ["jalan kaki", "naik motor", "naik dan turun motor", "memeriksa pohon", "konfirmasi pohon target",
             "panen", "setor ke titik kumpul", "bongkar", "menganggur"]


# ------------------------------------------------------------------ model dokumen
class Doc:
    def __init__(self, base):
        self.base = Path(base)
        self.el = []

    def h(self, level, text):
        self.el.append(("h", level, text))

    def p(self, text):
        self.el.append(("p", text))

    def bullets(self, items, ordered=False):
        self.el.append(("list", list(items), ordered))

    def fig(self, key, rel, caption):
        if (self.base / rel).exists():
            self.el.append(("fig", key, rel, caption))
            return True
        return False

    def table(self, key, title, headers, rows, note=None):
        self.el.append(("table", key, title, headers, [[str(c) for c in r] for r in rows], note))

    # -------------------------------------------------- penomoran
    def numbering(self):
        num = {}
        nf = nt = 0
        for e in self.el:
            if e[0] == "fig":
                nf += 1
                num[("gambar", e[1])] = f"Gambar {CHAPTER}.{nf}"
            elif e[0] == "table":
                nt += 1
                num[("tabel", e[1])] = f"Tabel {CHAPTER}.{nt}"
        return num

    def resolve(self, text, num):
        def rep(m):
            k = (m.group(1), m.group(2))
            return num.get(k, "(tidak tersedia)")
        return re.sub(r"\[\[(gambar|tabel):([\w\-]+)\]\]", rep, text)

    # -------------------------------------------------- Markdown
    def to_markdown(self):
        num = self.numbering()
        L = []
        for e in self.el:
            if e[0] == "h":
                L.append("#" * e[1] + " " + self.resolve(e[2], num) + "\n")
            elif e[0] == "p":
                L.append(self.resolve(e[1], num) + "\n")
            elif e[0] == "list":
                for i, it in enumerate(e[1], 1):
                    L.append(f"{i}. " + self.resolve(it, num) if e[2] else "- " + self.resolve(it, num))
                L.append("")
            elif e[0] == "fig":
                lab = num[("gambar", e[1])]
                L.append(f"![{lab}]({e[2]})\n")
                L.append(f"*{lab}. {self.resolve(e[3], num)}*\n")
            elif e[0] == "table":
                lab = num[("tabel", e[1])]
                L.append(f"**{lab}. {self.resolve(e[2], num)}**\n")
                L.append("| " + " | ".join(e[3]) + " |")
                L.append("|" + "|".join(["---"] * len(e[3])) + "|")
                for r in e[4]:
                    L.append("| " + " | ".join(c.replace("|", "/") for c in r) + " |")
                if e[5]:
                    L.append(f"\n*{self.resolve(e[5], num)}*")
                L.append("")
        return "\n".join(L) + "\n"

    # -------------------------------------------------- Word
    def to_docx(self, path):
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn
        from docx.shared import Cm, Pt, RGBColor

        num = self.numbering()
        d = Document()
        sec = d.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin, sec.right_margin = Cm(4.0), Cm(3.0)
        sec.top_margin, sec.bottom_margin = Cm(3.0), Cm(3.0)
        st = d.styles["Normal"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.space_after = Pt(6)
        for lvl in (1, 2, 3):
            hs = d.styles[f"Heading {lvl}"]
            hs.font.name = "Times New Roman"
            hs.font.size = Pt({1: 14, 2: 12, 3: 12}[lvl])
            hs.font.bold = True
            hs.font.color.rgb = RGBColor(0, 0, 0)
            hs.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        width = sec.page_width - sec.left_margin - sec.right_margin
        for e in self.el:
            if e[0] == "h":
                d.add_heading(self.resolve(e[2], num), level=min(e[1], 3))
            elif e[0] == "p":
                para = d.add_paragraph(self.resolve(e[1], num))
                para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            elif e[0] == "list":
                # Daftar bernomor ditulis manual agar penomoran mulai dari 1 di setiap daftar
                # (gaya "List Number" Word melanjutkan nomor dari daftar sebelumnya).
                for k, it in enumerate(e[1], 1):
                    if e[2]:
                        para = d.add_paragraph(f"{k}.\t{self.resolve(it, num)}")
                        pf = para.paragraph_format
                        pf.left_indent, pf.first_line_indent = Cm(0.75), Cm(-0.75)
                        pf.tab_stops.add_tab_stop(Cm(0.75))
                    else:
                        d.add_paragraph(self.resolve(it, num), style="List Bullet")
            elif e[0] == "fig":
                lab = num[("gambar", e[1])]
                d.add_picture(str(self.base / e[2]), width=width)
                d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = d.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = cap.add_run(f"{lab}. ")
                r.bold = True
                r.font.size = Pt(10)
                r2 = cap.add_run(self.resolve(e[3], num))
                r2.font.size = Pt(10)
            elif e[0] == "table":
                lab = num[("tabel", e[1])]
                cap = d.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = cap.add_run(f"{lab}. ")
                r.bold = True
                r.font.size = Pt(10)
                r2 = cap.add_run(self.resolve(e[2], num))
                r2.font.size = Pt(10)
                cap.paragraph_format.keep_with_next = True
                t = d.add_table(rows=1, cols=len(e[3]))
                t.style = "Table Grid"
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                for i, hcell in enumerate(e[3]):
                    c = t.rows[0].cells[i]
                    c.text = ""
                    run = c.paragraphs[0].add_run(hcell)
                    run.bold = True
                    run.font.size = Pt(9)
                    c.paragraphs[0].paragraph_format.line_spacing = 1.0
                    c.paragraphs[0].paragraph_format.keep_with_next = True
                # baris judul kolom diulang di halaman berikutnya dan baris tidak terpotong
                from docx.oxml import OxmlElement
                trpr = t.rows[0]._tr.get_or_add_trPr()
                hdr = OxmlElement("w:tblHeader")
                hdr.set(qn("w:val"), "true")
                trpr.append(hdr)
                for row in e[4]:
                    nr = t.add_row()
                    cs = OxmlElement("w:cantSplit")
                    cs.set(qn("w:val"), "true")
                    nr._tr.get_or_add_trPr().append(cs)
                    cells = nr.cells
                    for i, v in enumerate(row):
                        cells[i].text = ""
                        run = cells[i].paragraphs[0].add_run(v.replace("**", ""))
                        run.font.size = Pt(9)
                        cells[i].paragraphs[0].paragraph_format.line_spacing = 1.0
                if e[5]:
                    np_ = d.add_paragraph()
                    rr = np_.add_run(self.resolve(e[5], num))
                    rr.italic = True
                    rr.font.size = Pt(9)
                else:
                    d.add_paragraph()
        d.save(str(path))


def docx_text(path):
    """Seluruh teks dokumen Word (paragraf dan sel tabel), untuk pemeriksaan singkatan."""
    from docx import Document
    d = Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts.extend(c.text for c in row.cells)
    return "\n".join(parts)


# ------------------------------------------------------------------ bantuan
def _day_fig(out, name):
    """Gambar hari 1 bila ada, selain itu hari pertama yang tersedia."""
    folder = Path(out) / "grafik" / "rute"
    for d in range(1, 11):
        rel = f"grafik/rute/{name}_hari_{d:02d}.png"
        if (Path(out) / rel).exists():
            return rel, d
    return None, None


def _fig_info(S, day):
    g = S.get("gambar") or {}
    return g.get(day) or g.get(str(day)) or {}


def _impas(S, p, sc, hz):
    for r in S.get("titik_impas") or []:
        if r["parameter"] == p and r["skenario"] == sc and int(r["horizon_bulan"]) == hz:
            return r
    return None


def _cmp(v):
    return "lebih murah" if v > 0 else "lebih mahal"


def rpa(x):
    """Rupiah otomatis: miliar bila nilainya 1 miliar atau lebih, selain itu juta."""
    try:
        return rp(x, "miliar") if abs(float(x)) >= 1e9 else rp(x)
    except (TypeError, ValueError):
        return rp(x)


def kepadatan_text(k):
    """Kalimat bagian 4.9 dari kepadatan_gabungan.csv: pengurangan pemanen, hemat bersih S1 60 bulan tiap kepadatan,
    dan selisih terbesar antar-kepadatan. Kata "hanya" dipakai bila selisih itu kurang dari 5% dari hemat bersih
    terkecil (dan hemat bersih terkecil positif)."""
    k = k.sort_values("pohon_matang_persen")
    hi, lo = k.iloc[-1], k.iloc[0]
    txt = (f"Pada kepadatan {f(hi.pohon_matang_persen, 1)}% pengurangan pemanen {f(hi.pengurangan_persen, 1)}%, sedangkan "
           f"pada {f(lo.pohon_matang_persen, 1)}% pengurangannya {f(lo.pengurangan_persen, 1)}%.")
    if len(k) < 2:
        return txt
    da = k.pemanen_S0 - k.pemanen_S1
    txt += (f" Selisih mutlaknya {f(da.min(), 1)} sampai {f(da.max(), 1)} pemanen per blok; persentase pengurangan naik pada "
            "kebun yang lebih jarang karena jumlah pemanen S0 ikut turun.")
    net = k.hemat_S1_60_bulan.astype(float)
    each = "; ".join(f"{f(r.pohon_matang_persen, 0)}% {rpa(r.hemat_S1_60_bulan)}" for r in k.itertuples())
    imax, imin = int(net.values.argmax()), int(net.values.argmin())
    sel = float(net.max() - net.min())
    kecil = float(net.min())
    hanya = "hanya " if kecil > 0 and sel < 0.05 * kecil else ""
    txt += (f" Hemat bersih S1 dalam 5 tahun pada tiap kepadatan adalah {each}. Selisih terbesar antar-kepadatan "
            f"{hanya}{rpa(sel)}, yaitu antara kepadatan {f(k.iloc[imax].pohon_matang_persen, 0)}% dan "
            f"{f(k.iloc[imin].pohon_matang_persen, 0)}%")
    txt += (f" ({f(sel / abs(kecil) * 100, 1)}% dari hemat bersih terkecil)." if kecil else ".")
    order = list(net.values)
    if not (all(a <= b for a, b in zip(order, order[1:])) or all(a >= b for a, b in zip(order, order[1:]))):
        txt += " Hubungan hemat bersih dengan kepadatan tidak searah, sehingga kepadatan tengah tidak dapat ditaksir dari kedua ujungnya."
    return txt


# ------------------------------------------------------------------ isi laporan
def build(cfg, S, out, kepadatan=None):
    out = Path(out)
    X = _load(cfg, S, out)
    T = X["T"]
    days, mean, sd, base, E, cost, rinci = (X[k] for k in ("days", "mean", "sd", "base", "E", "cost", "rinci"))
    e, hv, d1, dt = cfg["economics"], cfg["harvest"], cfg["s1_drone"], cfg["detection"]
    v = S["validasi"]
    dec = S.get("dekomposisi") or {}
    meta = E["meta"]
    blocks = pd.read_csv(T / "blok_harian.csv")
    D = Doc(out)

    D.h(1, f"BAB {CHAPTER} HASIL SIMULASI DAN PEMBAHASAN")
    D.p("Bab ini menyajikan hasil simulasi dua dimensi panen kelapa sawit pada kebun sekitar 1.000 hektar untuk dua "
        "skenario: S0 panen manual dan S1 panen dengan peta hasil survei drone dan rute Traveling Salesman Problem (TSP). "
        "Semua angka pada bab ini dihasilkan oleh program simulasi dari parameter yang sama dan dapat diulang "
        f"(seed {cfg['seed']}).")
    if S.get("cepat"):
        D.p("Catatan: laporan ini dibuat dari simulasi mode cepat, sehingga sensitivitas, titik impas, dan dekomposisi "
            "penghematan belum dihitung.")

    # ---------------------------------------------------------------- 4.1
    D.h(2, f"{CHAPTER}.1 Data Kebun dan Pembagian Blok Harian")
    D.p(f"Data pohon berasal dari tree_ground_truth.csv berisi {f(v['pohon'], 0)} pohon pada {f(v['sektor_index'], 0)} "
        f"sektor berukuran {cfg['data']['sector_size_m']} x {cfg['data']['sector_size_m']} m. Jumlah pohon, pohon campuran, "
        f"dan tandan per sektor dicocokkan dengan sector_index.csv dengan selisih {v['mismatch']} sektor. Pohon yang memiliki "
        f"tandan matang dihitung maksimal 1 tandan, sehingga terdapat {f(v['pohon_matang_maks1'], 0)} pohon matang "
        f"({pct(v['pohon_matang_maks1'] / v['pohon'])} dari semua pohon). Kebun dibagi menjadi grid "
        f"{cfg['blocks']['n_cols']} x {cfg['blocks']['n_rows']} sehingga diperoleh 10 blok harian dengan rotasi "
        f"{cfg['blocks']['days_per_cycle']} hari, seperti ditunjukkan pada [[tabel:blok]]. Garis potong blok jatuh di antara "
        f"pohon (jarak pohon terdekat ke garis potong {f(S['jarak_potong_min_m'][0], 2)} m arah x dan "
        f"{f(S['jarak_potong_min_m'][1], 2)} m arah y), sehingga tidak ada baris tanam yang terbelah.")
    D.table("blok", "Pembagian blok harian", ["Hari", "Luas (hektar)", "Pohon", "Pohon matang", "Berisi sektor S_000_000"],
            [[int(r.hari), f(r.luas_ha, 2), f(r.pohon, 0), f(r.pohon_matang, 0), yn(r.berisi_S_000_000)]
             for r in blocks.itertuples()])

    # ---------------------------------------------------------------- 4.2
    D.h(2, f"{CHAPTER}.2 Skenario dan Asumsi")
    D.p("Dua skenario yang dibandingkan dirangkum pada [[tabel:skenario]]. Asumsi yang dipakai beserta statusnya ditunjukkan pada [[tabel:asumsi]]; tanda [A] "
        "berarti asumsi yang belum divalidasi data lapangan.")
    D.table("skenario", "Skenario yang dibandingkan",
            ["Skenario", "Survei satu hari sebelum panen", "Pemanen mendatangi", "Waktu di tiap pohon", "Recall dan precision"],
            [["S0 manual", "tidak ada", "semua pohon, berjalan lurus di garis tengah lorong",
              f"{f(hv['check_s'], 0)} detik memeriksa", "melihat langsung"],
             ["S1 drone + TSP", f"{meta['n_drone']} drone aktif + {meta.get('n_spare', 0)} cadangan, "
                                f"{f(d1['speed_mps'], 1)} m/s", "pohon target (rute TSP)",
              f"{f(hv['confirm_s'], 0)} detik konfirmasi", f"{f(dt['recall'], 2)} dan {f(dt['precision'], 2)}"]])
    D.table("asumsi", "Parameter, nilai, dan status asumsi", ["Parameter", "Nilai", "Status atau sumber"],
            [list(r) for r in _assumptions(cfg, S)])

    # ---------------------------------------------------------------- 4.3
    D.h(2, f"{CHAPTER}.3 Survei Satu Hari Sebelum Panen")
    lim = d1["survey_hours_limit"]
    smax = float(days.s1_survei_jam.max())
    D.p(f"Survei S1 memakai {d1.get('model', 'drone')}. Armada terdiri atas {meta['n_drone']} drone aktif dengan "
        f"{meta['pilots']} pilot dan {meta.get('n_spare', 0)} drone cadangan tanpa pilot; lorong dibagi rata ke drone aktif. "
        f"Faktor ketersediaan drone tidak dipakai karena kerusakan satu drone ditutup oleh drone cadangan. "
        f"Setiap blok berisi {int(base.lorong)} lorong dengan panjang sekitar {f(base.panjang_lorong_m, 0)} m (1 lorong "
        f"menutup {d1.get('rows_per_lane', 2)} baris). Jumlah lorong per sortie dipilih sebanyak mungkin dalam "
        f"waktu terbang efektif {f(base.s1_budget_mnt, 0)} menit per baterai, yaitu {int(base.s1_lorong_per_sortie)} lorong "
        f"per sortie, dengan sortie terpanjang {f(base.s1_sortie_maks_mnt, 1)} menit dan waktu tunggu pengisian baterai "
        f"{f(base.s1_tunggu_charge_mnt, 0)} menit. Satu blok membutuhkan rata-rata {f(mean.s1_sortie, 0)} sortie, dan "
        f"setiap pergantian sortie memakan {f(d1['cycle_min'], 0)} menit untuk mendarat, mengganti baterai, dan lepas "
        f"landas. Hasil survei per hari ditunjukkan pada [[tabel:survei]]. Rata-rata "
        f"survei S1 dengan {int(mean.s1_drone)} drone aktif selesai dalam {f(mean.s1_survei_jam, 2)} jam"
        + (f" dan paling lama {f(smax, 2)} jam" if f(smax, 2) != f(mean.s1_survei_jam, 2) else "")
        + f", {'masih dalam' if smax <= lim else 'melebihi'} batas {f(lim, 0)} jam.")
    D.table("survei", "Survei per hari",
            ["Hari", "Sortie S1", "Survei S1 (jam)", "Pengolahan citra (jam)"],
            [[int(float(r.hari)), int(r.s1_sortie), f(r.s1_survei_jam, 2), f(r.proses_colab_jam, 1)]
             for r in days.itertuples()]
            + [["rata-rata", f(mean.s1_sortie, 1), f(mean.s1_survei_jam, 2), f(mean.proses_colab_jam, 1)]])
    cyc = cycle_text(cfg, meta)
    if cyc:
        D.p(cyc.replace("**", ""))
    cyc_cost = cycle_cost_text(cfg, E, float(mean.s1_sortie), money=rpa)
    if cyc_cost:
        D.p(cyc_cost)
    one = pd.DataFrame(S.get("uji_1_drone") or [])
    one1 = one[one.drone == 1] if len(one) else one
    if len(one1):
        r1 = one1.iloc[0]
        ok = one1[one1.memenuhi_batas_jam.astype(bool)]
        D.p(f"Uji kelayakan satu drone pada [[tabel:satudrone]] menunjukkan bahwa dengan parameter utama satu drone "
            f"membutuhkan {f(r1.survei_jam_maks, 2)} jam per blok, "
            f"{'masih dalam' if r1.survei_jam_maks <= lim else 'melebihi'} batas {f(lim, 0)} jam. "
            + ("Variasi satu drone yang memenuhi batas: " + ", ".join(ok.uji) + ". "
               if len(ok) else "Tidak ada variasi satu drone yang memenuhi batas. ")
            + "Kecepatan lebih tinggi dan lorong 3 baris mengubah jarak dan sudut pandang kamera, sehingga akurasi deteksinya "
              "harus divalidasi ulang sebelum dipakai.")
        D.table("satudrone", "Uji kelayakan satu drone (bukan skenario utama)",
                ["Uji", "Drone", "Sortie per blok", "Survei terlama (jam)", f"Tidak lebih dari {f(lim, 0)} jam"],
                [[r.uji, int(r.drone), f(r.sortie_per_blok, 1), f(r.survei_jam_maks, 2), yn(r.memenuhi_batas_jam)]
                 for r in one.itertuples()])
    D.p(f"Pengolahan citra satu blok di Google Colab Pro diperkirakan {f(base.proses_frame, 0)} frame atau "
        f"{f(base.proses_gb, 1)} gigabyte, dengan waktu unggah {f(base.proses_unggah_jam, 1)} jam dan inferensi "
        f"{f(base.proses_infer_jam, 1)} jam, sehingga total {f(base.proses_total_jam, 1)} jam "
        f"({'masuk' if str(base.proses_ok) in ('True', '1', 'true') else 'melebihi'} batas semalam "
        f"{cfg['processing']['overnight_limit_h']} jam). Angka ini sangat bergantung pada kecepatan internet kebun.")

    # ---------------------------------------------------------------- 4.4
    D.h(2, f"{CHAPTER}.4 Rute dan Pembagian Kerja Pemanen")
    rel, dday = _day_fig(out, "rute")
    info = _fig_info(S, dday) if dday else {}
    if rel:
        D.p(f"[[gambar:rute]] memperlihatkan rute seluruh pemanen pada hari {dday}. Pada S0 pemanen berjalan lurus di garis "
            "tengah lorong dan memeriksa setiap pohon di kiri dan kanan, lalu berbelok hanya ke pohon matang. Pada S1 "
            "pemanen hanya mendatangi pohon target dengan urutan hasil rute TSP. Garis putus-putus adalah perjalanan "
            "dengan motor, termasuk menyetor tandan ke titik kumpul di tepi blok.")
        D.fig("rute", rel, f"Rute pemanen hari {dday}: S0 manual (kiri) dan S1 dengan peta (kanan)")
    rel, dday2 = _day_fig(out, "ancak")
    if rel:
        a = _fig_info(S, dday2).get("ancak", {})
        txt = (f"[[gambar:ancak]] memperbesar rute satu pemanen dari berangkat sampai pulang pada hari {dday2}. "
               "Panel atas adalah pemanen S0 yang ancaknya berisi sektor S_000_000 (sektor misi Gazebo) bila sektor itu "
               "ada di blok tersebut; panel bawah adalah pemanen S1 yang paling banyak berbagi pohon dengan ancak itu")
        if a:
            txt += (f" ({a.get('pohon_bersama', 0)} pohon bersama). Batas ancak S1 tidak sama dengan S0 karena "
                    "dibagi menurut jumlah pohon target, dan sumbu y diperbesar "
                    f"{f(float(a.get('pembesaran_y', 1)), 1)} kali agar rute terbaca.")
            if a.get("pohon_bantuan_S0") or a.get("pohon_bantuan_S1"):
                txt += (f" Pemanen S0 tersebut juga membantu pemanen lain pada {a.get('pohon_bantuan_S0', 0)} pohon dan "
                        f"pemanen S1 pada {a.get('pohon_bantuan_S1', 0)} pohon di luar gambar (berbagi beban).")
        else:
            txt += "."
        D.p(txt)
        D.fig("ancak", rel, f"Rute lengkap satu pemanen hari {dday2}; angka menunjukkan urutan pohon yang dipanen")
    rel, dday3 = _day_fig(out, "pembagian_ancak")
    if rel:
        D.p(f"[[gambar:pembagian]] memperlihatkan pembagian ancak hari {dday3}. Ancak S0 dibagi rata menurut jumlah pohon "
            "karena tanpa peta mandor tidak mengetahui sebaran pohon matang, sedangkan ancak S1 dibagi rata menurut "
            "jumlah pohon target dari peta. Diagram batang di bawahnya menunjukkan jumlah tandan dan jam selesai tiap "
            "pemanen setelah berbagi beban.")
        D.fig("pembagian", rel, f"Pembagian ancak dan keseimbangan beban hari {dday3}")
    D.p(f"Kualitas rute TSP per hari ditunjukkan pada [[tabel:tsp]]. Rata-rata panjang seluruh rute per blok turun dari "
        f"{f(mean.tsp_nn_km, 1)} km (tetangga terdekat) menjadi {f(mean.tsp_opt_km, 1)} km setelah perbaikan 2-opt "
        f"({f(mean.tsp_perbaikan_pct, 1)}% lebih pendek), dengan rasio {f(mean.tsp_vs_mst, 2)} terhadap batas bawah "
        "pohon rentang minimum.")
    D.table("tsp", "Kualitas rute TSP S1 per hari",
            ["Hari", "Tetangga terdekat (km)", "Setelah perbaikan (km)", "Lebih pendek (%)", "Rasio terhadap batas bawah"],
            [[int(float(r.hari)), f(r.tsp_nn_km, 1), f(r.tsp_opt_km, 1), f(r.tsp_perbaikan_pct, 1), f(r.tsp_vs_mst, 2)]
             for r in days.itertuples()])

    # ---------------------------------------------------------------- 4.5
    D.h(2, f"{CHAPTER}.5 Waktu Kerja Pemanen")
    red = (1 - mean.N1 / mean.N0) * 100
    D.p(f"Jumlah pemanen minimum agar seluruh blok selesai dalam {f(hv['work_hours'], 0)} jam ditunjukkan pada "
        f"[[tabel:pemanen]] dan [[gambar:harian]]. Rata-rata S0 membutuhkan {f(mean.N0, 1)} pemanen per blok, sedangkan "
        f"S1 membutuhkan {f(mean.N1, 1)} pemanen (berkurang {f(red, 1)}%). Jam-orang turun dari {f(mean.ph0, 0)} menjadi "
        f"{f(mean.ph1, 0)} jam-orang per blok ({f((1 - mean.ph1 / mean.ph0) * 100, 1)}%).")
    D.table("pemanen", "Pemanen minimum dan jam-orang per hari",
            ["Hari", "Pohon matang", "Pemanen S0", "Pemanen S1", "Jam-orang S0", "Jam-orang S1",
             "Selesai S0 (jam)", "Selesai S1 (jam)"],
            [[int(float(r.hari)), f(r.pohon_matang, 0), int(r.N0), int(r.N1), f(r.ph0, 1), f(r.ph1, 1),
              f(r.makespan0, 2), f(r.makespan1, 2)] for r in days.itertuples()]
            + [["rata-rata ± simpangan baku", f"{f(mean.pohon_matang, 0)} ± {f(sd.pohon_matang, 0)}",
                f"{f(mean.N0, 1)} ± {f(sd.N0, 1)}", f"{f(mean.N1, 1)} ± {f(sd.N1, 1)}",
                f"{f(mean.ph0, 1)} ± {f(sd.ph0, 1)}", f"{f(mean.ph1, 1)} ± {f(sd.ph1, 1)}",
                f(mean.makespan0, 2), f(mean.makespan1, 2)]])
    D.fig("harian", "grafik/perbandingan_harian.png", "Pemanen minimum dan jam-orang per hari untuk S0 dan S1")
    rel, dday4 = _day_fig(out, "gantt")
    pw = _fig_info(S, dday4).get("porsi_waktu", {}) if dday4 else {}
    if rel:
        D.p(f"[[gambar:gantt]] menunjukkan garis waktu kegiatan setiap pemanen pada hari {dday4}, diurutkan menurut jam "
            "selesai. Warna menunjukkan jenis kegiatan; bagian abu-abu di ujung adalah waktu menganggur sampai pemanen "
            "terakhir selesai. Porsi waktu tiap kegiatan dirangkum pada [[tabel:porsi]].")
        D.fig("gantt", rel, f"Garis waktu kegiatan tiap pemanen hari {dday4}")
    if pw:
        rows = []
        for k in KIND_ROWS:
            a0, a1 = pw.get("S0", {}).get(k), pw.get("S1", {}).get(k)
            if a0 is None and a1 is None:
                continue
            rows.append([k, "-" if a0 is None else f"{f(a0, 1)}%", "-" if a1 is None else f"{f(a1, 1)}%"])
        D.table("porsi", f"Porsi waktu tiap kegiatan hari {dday4} (persentase dari jam tersedia)",
                ["Kegiatan", "S0 manual", "S1 dengan peta"], rows)
    D.p(f"Rata-rata porsi waktu mencari (memeriksa pohon dan berjalan antar pohon) pada S0 adalah "
        f"{f(mean.porsi_cari_S0_pct, 1)}% dari jam-orang. Karena waktu panen per pohon sama pada semua skenario, porsi "
        "inilah batas atas penghematan jam-orang yang dapat diberikan peta. Dekomposisi waktu sepuluh hari ditunjukkan "
        "pada [[gambar:dekomposisi]].")
    D.fig("dekomposisi", "grafik/dekomposisi_waktu.png", "Dekomposisi jam-orang sepuluh hari menurut jenis kegiatan")
    if dec:
        D.p(f"[[tabel:dekomposisi]] memisahkan sumber pengurangan pemanen. Dengan berbagi beban, pengurangan "
            f"{f(dec['hemat_a_cek_dilewati'], 1)} pemanen per blok berasal dari pemeriksaan dan perjalanan ke pohon tanpa "
            f"tandan yang tidak lagi dilakukan. Tanpa berbagi beban, selisihnya menjadi "
            f"{f(dec['hemat_pemanen_total_tanpa_ws'], 1)} pemanen; tambahan {f(dec['hemat_b_ancak_seimbang'], 1)} pemanen "
            "itu berasal dari ancak yang lebih seimbang karena dibagi menurut peta.")
        D.table("dekomposisi", "Dekomposisi pengurangan pemanen per blok",
                ["Kondisi", "Pemanen S0", "Pemanen S1", "Selisih"],
                [["tanpa berbagi beban", f(dec["pemanen_S0_tanpa_ws"], 1), f(dec["pemanen_S1_tanpa_ws"], 1),
                  f(dec["hemat_pemanen_total_tanpa_ws"], 1)],
                 ["dengan berbagi beban (utama)", f(dec["pemanen_S0_ws"], 1), f(dec["pemanen_S1_ws"], 1),
                  f(dec["hemat_a_cek_dilewati"], 1)]])

    # ---------------------------------------------------------------- 4.6
    D.h(2, f"{CHAPTER}.6 Biaya dan Waktu Balik Modal")
    lens_lab = "jumlah orang per hari kerja" if e["main_lens"] == "A" else "jam-orang"
    D.p(f"Biaya dihitung per bulan dengan upah harian = upah bulanan dibagi {e['hk_per_month']} hari kerja, dan upah "
        f"pemanen menurut {lens_lab}. Pada hari tanpa survei ({pct(e['no_survey_day_frac'], 0)} hari) S1 memakai "
        "prosedur S0 dengan tambahan tenaga harian. Hasilnya ditunjukkan pada [[tabel:biaya]], rinciannya pada "
        "[[tabel:rincian]], dan biaya kumulatif 12 bulan pada [[gambar:kumulatif]].")
    D.table("biaya", "Biaya per skenario (kondisi utama)",
            ["Skenario", "Modal awal", "Biaya per bulan", "Total 12 bulan", "Hemat bersih 12 bulan", "Balik modal"],
            [[eco.NAMES[s], rp(E[s]["modal"]), rp(E[s]["biaya_bulan"]), rp(E[s]["total12"], "miliar"),
              "-" if s == "S0" else rp(E[s]["net12"]), "-" if s == "S0" else pb(E[s]["payback"])] for s in eco.SCEN],
            note="Hemat bersih negatif berarti lebih mahal dari S0. Balik modal dihitung dari titik potong kurva biaya kumulatif.")
    rows = []
    for _, r in rinci.iterrows():
        if r.rupiah != 0:
            rows.append([r.skenario, r.jenis, r.pos, rp(r.rupiah)])
    D.table("rincian", "Rincian biaya per pos (kondisi utama)", ["Skenario", "Jenis", "Pos", "Rupiah"], rows,
            note="Pembelian drone pengganti pada baris biaya per bulan adalah rata-rata 12 bulan; perhitungan kumulatif "
                 "memakai jadwal pembelian per bulan.")
    D.fig("kumulatif", "grafik/biaya_kumulatif.png", "Biaya kumulatif 12 bulan S0 dan S1")
    alt = []
    for _, r in cost.iterrows():
        if r.skenario == "S0" or (r.lensa == e["main_lens"] and r.hari_tanpa_survei == e["main_weather_case"]):
            continue
        alt.append([f"lensa {r.lensa}, " + ("tenaga fleksibel" if r.hari_tanpa_survei == "flexible"
                                            else "jumlah pemanen tetap"), r.skenario, rp(r.hemat_bersih_12_bulan),
                    pb(float(r.balik_modal_bulan))])
    if alt:
        D.p("Sebagai pembanding, [[tabel:pembanding]] menunjukkan hasil bila upah dihitung menurut jam-orang (lensa B) atau "
            "bila jumlah pemanen harus tetap setara S0 (jumlah pemanen tetap).")
        D.table("pembanding", "Hemat bersih 12 bulan pada cara hitung pembanding",
                ["Cara hitung", "Skenario", "Hemat bersih 12 bulan", "Balik modal"], alt)

    # ---------------------------------------------------------------- 4.7
    D.h(2, f"{CHAPTER}.7 Proyeksi 3 dan 5 Tahun")
    D.p(drone_text(cfg, meta) + " Harga dan upah dianggap tetap tanpa inflasi dan diskonto. "
        "Biaya per tahun ditunjukkan pada [[tabel:pertahun]], kurva kumulatif pada [[gambar:limatahun]], dan "
        "penghematan per tahun pada [[gambar:pertahun]].")
    rows = []
    k1 = 0.0
    for i in range(len(E["S0"]["per_year"])):
        c0, c1 = (E[s]["per_year"][i] for s in eco.SCEN)
        k1 += c0 - c1
        rows.append([i + 1, rp(c0, "miliar"), rp(c1, "miliar"), rp(c0 - c1), rp(k1)])
    D.table("pertahun", "Biaya dan penghematan per tahun",
            ["Tahun", "Biaya S0", "Biaya S1", "Hemat S1", "Kumulatif S1"], rows,
            note="Tahun 1 memuat modal awal; pembelian ulang alat tampak pada tahun terkait.")
    D.fig("limatahun", "grafik/biaya_kumulatif_5_tahun.png", "Biaya kumulatif 5 tahun")
    D.fig("pertahun", "grafik/biaya_per_tahun.png", "Hemat bersih per tahun dibanding S0")
    D.p(f"Dalam 3 tahun, hemat bersih S1 adalah {rpa(E['S1']['net36'])}; dalam 5 tahun {rpa(E['S1']['net60'])}.")

    # ---------------------------------------------------------------- 4.8
    D.h(2, f"{CHAPTER}.8 Sensitivitas dan Titik Impas")
    imp = pd.DataFrame(S.get("titik_impas") or [])
    if imp.empty:
        D.p("Sensitivitas dan titik impas tidak dihitung pada mode cepat.")
    else:
        D.p("Setiap parameter diubah satu per satu sementara parameter lain tetap pada nilai utama. Titik impas adalah "
            "nilai parameter ketika S1 sama mahalnya dengan S0, seperti ditunjukkan pada [[tabel:impas]].")
        rows = []
        for p in dict.fromkeys(imp.parameter):
            sub = imp[imp.parameter == p]
            cells = []
            for sc in ("S1",):
                for hz in (60, 12):
                    q = sub[(sub.skenario == sc) & (sub.horizon_bulan == hz)]
                    cells.append(impas_cell(q.iloc[0]) if len(q) else "-")
            rows.append([sub.iloc[0].label] + cells)
        D.table("impas", "Titik impas terhadap S0",
                ["Parameter", "S1, 60 bulan", "S1, 12 bulan"], rows,
                note=f"Nilai tandan terlewat yang hilang dihitung pada recall "
                     f"{f(cfg['sensitivity'].get('fn_loss_at_recall', 0.95), 2)}, karena pada recall 1,0 tidak ada tandan "
                     "terlewat.")
        D.fig("waktucek", "grafik/grafik_utama_waktu_cek.png",
              "Pengaruh waktu memeriksa pohon secara manual terhadap pemanen dan biaya 60 bulan")
        D.fig("tornado1", "grafik/tornado_S1.png", "Tornado penghematan bersih 60 bulan S1")
        D.fig("sensitivitas", "grafik/sensitivitas.png", "Sensitivitas satu faktor terhadap pemanen minimum")
        D.p("[[gambar:waktucek]] menunjukkan bahwa hanya S0 yang bergantung pada waktu memeriksa pohon. [[gambar:tornado1]] "
            "mengurutkan parameter menurut pengaruhnya terhadap penghematan bersih 60 bulan, dan "
            "[[gambar:sensitivitas]] menunjukkan pengaruhnya terhadap jumlah pemanen.")
        rl = pd.DataFrame(S.get("recall_impas_kerugian") or [])
        if len(rl):
            rows = []
            for v_ in dict.fromkeys(rl.fn_loss_frac):
                cells = []
                for hz in (60, 12):
                    q = rl[(rl.fn_loss_frac == v_) & (rl.horizon_bulan == hz)]
                    if not len(q):
                        cells.append("-")
                        continue
                    q = q.iloc[0]
                    ok_ = q.recall_impas is not None and q.recall_impas == q.recall_impas
                    cells.append(f(q.recall_impas, 3) if ok_ else str(q.keterangan))
                rows.append([pct(v_, 0)] + cells)
            D.p("Recall impas bergantung pada besar nilai tandan terlewat yang hilang. [[tabel:recallimpas]] dan "
                "[[gambar:recallimpas]] menunjukkan recall terendah yang masih membuat S1 sama mahalnya dengan S0 pada "
                "beberapa nilai kerugian tandan terlewat.")
            D.table("recallimpas", "Recall impas S1 terhadap nilai tandan terlewat yang hilang",
                    ["Nilai tandan terlewat yang hilang", "Recall impas 60 bulan", "Recall impas 12 bulan"], rows)
            D.fig("recallimpas", "grafik/recall_impas_vs_kerugian.png",
                  "Recall impas S1 terhadap nilai tandan terlewat yang hilang (60 dan 12 bulan)")
        if D.fig("tandanmanual", "grafik/sensitivitas_tandan_terlewat_manual.png",
                 "Hemat bersih S1 terhadap fraksi tandan terlewat oleh pemanen manual (60 dan 12 bulan)"):
            D.p("[[gambar:tandanmanual]] dan [[tabel:tandanmanual]] menunjukkan hemat bersih S1 bila pemanen manual pada S0 "
                f"juga melewatkan sebagian tandan. Kondisi utama memakai nilai {pct(e['manual_miss_frac'], 0)}, sehingga "
                "setiap tandan terlewat pada S0 menambah keunggulan S1.")
            sens = X.get("sens")
            mm = sens[sens.parameter == "economics.manual_miss_frac"].copy() if sens is not None else pd.DataFrame()
            if len(mm):
                mm["x"] = mm.nilai.astype(float)
                D.table("tandanmanual", "Hemat bersih S1 terhadap tandan terlewat oleh pemanen manual",
                        ["Tandan terlewat oleh pemanen manual", "Pemanen S0", "Pemanen S1", "Hemat bersih S1 60 bulan",
                         "Hemat bersih S1 12 bulan"],
                        [[pct(r.x, 0), f(r.N0, 1), f(r.N1, 1), rpa(r.hemat_bersih60_S1), rpa(r.hemat_bersih12_S1)]
                         for r in mm.sort_values("x").itertuples()])

    # ---------------------------------------------------------------- 4.9
    D.h(2, f"{CHAPTER}.9 Pengaruh Kepadatan Pohon Matang")
    kp = Path(kepadatan) if kepadatan else None
    if kp is not None and kp.exists():
        k = pd.read_csv(kp).sort_values("pohon_matang_persen", ascending=False)
        D.p("[[tabel:kepadatan]] membandingkan hasil pada beberapa kepadatan pohon matang dengan parameter lain yang sama.")
        D.table("kepadatan", "Pengaruh kepadatan pohon matang",
                ["Pohon matang", "Pemanen S0", "Pemanen S1", "Pengurangan", "Hemat bersih S1 60 bulan",
                 "Hemat bersih S1 12 bulan", "Balik modal S1"],
                [[f"{f(r.pohon_matang_persen, 1)}%", f(r.pemanen_S0, 1), f(r.pemanen_S1, 1),
                  f"{f(r.pengurangan_persen, 1)}%", rpa(r.hemat_S1_60_bulan), rpa(r.hemat_S1_12_bulan),
                  pb(float(r.balik_modal_S1_bulan))] for r in k.itertuples()])
        D.p(kepadatan_text(k))
    else:
        D.p("Analisis kepadatan pohon matang dijalankan terpisah dengan gabung_kepadatan.py; berkas "
            "kepadatan_gabungan.csv belum diberikan saat laporan ini dibuat.")

    # ---------------------------------------------------------------- 4.10
    D.h(2, f"{CHAPTER}.10 Pembahasan")
    s0p, s1p = pw.get("S0", {}), pw.get("S1", {})
    src = (f"Peta mengurangi kebutuhan pemanen sekitar {f(red, 0)}% karena pemanen tidak lagi berhenti dan berjalan ke "
           f"sekitar {f(100 - mean.kunjungan1 / mean.kunjungan0 * 100, 0)}% pohon yang tidak berbuah matang.")
    if s0p and s1p:
        src += (f" Pada hari {dday4}, porsi memeriksa pohon pada S0 adalah {f(s0p.get('memeriksa pohon', 0), 1)}% dari jam "
                f"tersedia, sedangkan konfirmasi pada S1 hanya {f(s1p.get('konfirmasi pohon target', 0), 1)}%; porsi "
                f"jalan kaki turun dari {f(s0p.get('jalan kaki', 0), 1)}% menjadi {f(s1p.get('jalan kaki', 0), 1)}%.")
    src += (f" Sisanya, sekitar {f(100 - mean.porsi_cari_S0_pct, 0)}% jam-orang S0, adalah panen, perjalanan motor, naik "
            "dan turun motor, serta bongkar di titik kumpul yang tetap ada pada S1.")
    D.p("Sumber penghematan. " + src)
    cond = []
    for sc in ("S1",):
        n60 = E[sc]["net60"]
        cond.append(f"{eco.NAMES[sc]} {_cmp(n60)} dari S0 dalam 5 tahun dengan hemat bersih {rpa(n60)} dan balik modal "
                    f"{pb(E[sc]['payback'])}")
    req = []
    for p, lab in (("detection.recall", "recall"), ("economics.manual_miss_frac", "tandan terlewat oleh pemanen manual")):
        for sc in ("S1",):
            r = _impas(S, p, sc, 60)
            if r and r.get("nilai_impas") is not None and not (isinstance(r["nilai_impas"], float)
                                                               and math.isnan(r["nilai_impas"])):
                req.append(f"{lab} {sc} impas pada {impas_cell(r)}")
    D.p("Syarat untung. Pada kondisi utama, " + "; ".join(cond) + ". "
        + ("Titik impas 5 tahun: " + "; ".join(req) + ". " if req else "")
        + "Kondisi utama memakai recall dan precision 1,0 serta pemanen manual tanpa tandan terlewat, sehingga hasil "
          "ini adalah batas atas penghematan waktu mencari pohon.")
    fx = cost[(cost.lensa == e["main_lens"]) & (cost.hari_tanpa_survei == "fixed_heads")].set_index("skenario")
    if len(fx):
        D.p("Pengaruh sistem upah. Penghematan hanya nyata bila jumlah pemanen benar-benar dapat dikurangi atau dialihkan. "
            f"Bila jumlah pemanen harus tetap setara S0, hemat bersih 12 bulan S1 menjadi "
            f"{rp(fx.loc['S1', 'hemat_bersih_12_bulan'])}. Bila kebun membayar premi per tandan, "
            "penghematan upah dapat jauh lebih kecil.")

    # ---------------------------------------------------------------- 4.11
    D.h(2, f"{CHAPTER}.11 Keterbatasan dan Data Lapangan yang Dibutuhkan")
    D.p("Keterbatasan model:")
    cyc_lim = cycle_cost_text(cfg, E, float(mean.s1_sortie), money=rpa, rumus=False)
    D.bullets(LIMITS + (["Umur baterai: aturan pembelian drone pengganti adalah penyederhanaan. " + cyc_lim]
                        if cyc_lim else []))
    D.p("Data lapangan yang dibutuhkan untuk memvalidasi hasil:")
    D.bullets(FIELD_DATA, ordered=True)

    # ---------------------------------------------------------------- kesimpulan
    D.h(2, "Kesimpulan Bab")
    concl = [f"Dengan peta pohon matang, kebutuhan pemanen per blok turun dari {f(mean.N0, 1)} menjadi {f(mean.N1, 1)} "
             f"orang ({f(red, 1)}%) dan jam-orang turun {f((1 - mean.ph1 / mean.ph0) * 100, 1)}%."]
    for sc in ("S1",):
        concl.append(f"{eco.NAMES[sc]}: hemat bersih {rpa(E[sc]['net60'])} dalam 5 tahun dan {rpa(E[sc]['net12'])} dalam "
                     f"12 bulan dibanding S0, balik modal {pb(E[sc]['payback'])}.")
    if req:
        concl.append("Hasil sangat bergantung pada akurasi deteksi dan perilaku pemanen manual: " + "; ".join(req) + ".")
    s1txt = (f"Survei S1 dengan {int(mean.s1_drone)} drone aktif dan {meta.get('n_spare', 0)} cadangan selesai rata-rata "
             f"{f(mean.s1_survei_jam, 2)} jam"
             + (f" dan paling lama {f(smax, 2)} jam" if f(smax, 2) != f(mean.s1_survei_jam, 2) else "")
             + " per blok, "
             f"{'masih dalam' if smax <= lim else 'melebihi'} batas {f(lim, 0)} jam")
    if len(one1):
        s1txt += (f"; satu drone membutuhkan {f(one1.iloc[0].survei_jam_maks, 2)} jam, "
                  f"{'masih cukup' if one1.iloc[0].survei_jam_maks <= lim else 'tidak cukup'} pada parameter utama")
    concl.append(s1txt + ".")
    D.bullets(concl, ordered=True)

    # ---------------------------------------------------------------- lampiran
    folder = out / "grafik" / "rute"
    extra = sorted(p.name for p in folder.glob("*.png")) if folder.exists() else []
    used = {e[2].split("/")[-1] for e in D.el if e[0] == "fig"}
    extra = [x for x in extra if x not in used]
    if extra:
        D.h(2, "Lampiran: Gambar per Hari")
        D.p("Gambar hari lain tidak dimasukkan ke badan laporan dan tersedia di folder grafik/rute:")
        D.bullets(extra)
    return D


def write_final_report(cfg, S, out, kepadatan=None):
    out = Path(out)
    D = build(cfg, S, out, kepadatan)
    md = D.to_markdown()
    (out / "LAPORAN_AKHIR.md").write_text(md, encoding="utf-8")
    D.to_docx(out / "LAPORAN_AKHIR.docx")
    return md


if __name__ == "__main__":
    import sys

    from .config import load_config
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    cfg = load_config()
    S = json.loads((out / "ringkasan.json").read_text(encoding="utf-8"))
    write_final_report(cfg, S, out, sys.argv[2] if len(sys.argv) > 2 else None)
