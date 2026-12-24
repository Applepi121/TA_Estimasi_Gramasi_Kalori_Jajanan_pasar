"""
siapkan_tabel_primer.py
Menyusun tabel target regresi data primer dari Excel penimbangan.

Masalah yang ditangani: sel id_sampel di sheet komposisi_foto kadang berisi beberapa potongan
sekaligus ("OND001 + TMP001"), padahal rumus Excel hanya bisa mencari satu id per baris.
Skrip ini memecahnya menjadi satu baris per potongan.

Masukan : file .xlsx di 02_Dataset\\02_Data_Penimbangan\\ (atau path lewat argumen)
Keluaran: 04_Preprocessing\\primer_regresi.csv        foto yang beratnya lengkap
          04_Preprocessing\\primer_tidak_lengkap.csv  foto/id yang masih bermasalah

Pakai:  python scripts\\siapkan_tabel_primer.py [path_excel]
"""
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path("02_Dataset") / "02_Data_Penimbangan"
OUT_OK = Path("04_Preprocessing") / "primer_regresi.csv"
OUT_BAD = Path("04_Preprocessing") / "primer_tidak_lengkap.csv"

KODE = {"LAP": "kue_lapis", "KLU": "kue_lumpur", "OND": "onde_onde", "TMP": "tempe_goreng"}
SPLIT = {"TR": "train", "VL": "valid", "TS": "testing"}

if len(sys.argv) > 1:
    xlsx = Path(sys.argv[1])
else:
    cand = sorted(SRC_DIR.glob("*.xlsx"))
    if not cand:
        sys.exit(f"Tidak ada .xlsx di {SRC_DIR}. Beri path lewat argumen.")
    xlsx = cand[0]
print("Excel:", xlsx)

fisik = pd.read_excel(xlsx, sheet_name="data_sampel_fisik").dropna(subset=["id_sampel"])
komp = pd.read_excel(xlsx, sheet_name="komposisi_foto", usecols=[0, 1]).dropna(subset=["id_foto"])
tkpi = pd.read_excel(xlsx, sheet_name="referensi_tkpi", nrows=4).set_index("jenis")["kkal_per_100g"]

fisik["id_sampel"] = fisik["id_sampel"].astype(str).str.strip().str.upper()
komp["id_foto"] = komp["id_foto"].astype(str).str.strip()

# --- pengecekan sheet fisik ---
dup = fisik[fisik.id_sampel.duplicated(keep=False)]
print("Sampel fisik:", len(fisik), "| id duplikat:", sorted(set(dup.id_sampel)))
if len(dup):
    print("   -> hapus baris ganda di Excel (yang diambil hanya baris pertama):")
    print(dup[["id_sampel", "berat_g"]].to_string(index=False))
berat = fisik.drop_duplicates("id_sampel", keep="first").set_index("id_sampel")["berat_g"]

# --- pecah "A + B" menjadi satu baris per potongan ---
komp["id_sampel"] = komp["id_sampel"].astype(str).str.split("+")
komp = komp.explode("id_sampel")
komp["id_sampel"] = komp["id_sampel"].str.strip().str.upper()
komp = komp[komp.id_sampel.notna() & (komp.id_sampel != "") & (komp.id_sampel != "nan")]
komp["kode"] = komp.id_sampel.str[:3]
komp["jenis"] = komp.kode.map(KODE)
komp["berat_g"] = komp.id_sampel.map(berat)

salah_kode = komp[komp.jenis.isna()]
print("Potongan di komposisi:", len(komp), "| foto:", komp.id_foto.nunique())
print("Kode jenis tidak dikenal:", sorted(set(salah_kode.id_sampel))[:10])

# --- foto lengkap = semua potongannya punya berat dan kode jenis dikenal ---
bermasalah = komp.groupby("id_foto").apply(
    lambda g: g.berat_g.isna().any() or g.jenis.isna().any(), include_groups=False)
foto_bad = set(bermasalah[bermasalah].index)
ok = komp[~komp.id_foto.isin(foto_bad)]
bad = komp[komp.id_foto.isin(foto_bad)]

pivot = ok.pivot_table(index="id_foto", columns="jenis", values="berat_g", aggfunc="sum", fill_value=0)
for j in KODE.values():
    if j not in pivot:
        pivot[j] = 0.0
pivot = pivot[list(KODE.values())]
pivot["jumlah_item"] = ok.groupby("id_foto").size()
pivot["berat_total_g"] = pivot[list(KODE.values())].sum(axis=1)
pivot["kalori_total_kkal"] = sum(pivot[j] * tkpi[j] for j in KODE.values()) / 100
pivot.insert(0, "split", [SPLIT.get(i[:2], "?") for i in pivot.index])
pivot = pivot.reset_index().rename(columns={"id_foto": "image_id"})

OUT_OK.parent.mkdir(parents=True, exist_ok=True)
pivot.round(2).to_csv(OUT_OK, index=False)
bad.assign(split=bad.id_foto.str[:2].map(SPLIT)).to_csv(OUT_BAD, index=False)

print("\nFoto lengkap  :", len(pivot), pivot.split.value_counts().to_dict())
print("Foto bermasalah:", len(foto_bad))
print("  id_sampel tanpa berat (unik):", bad[bad.berat_g.isna()].id_sampel.nunique(),
      sorted(set(bad[bad.berat_g.isna()].id_sampel))[:8])
print("Tersimpan:", OUT_OK, "dan", OUT_BAD)