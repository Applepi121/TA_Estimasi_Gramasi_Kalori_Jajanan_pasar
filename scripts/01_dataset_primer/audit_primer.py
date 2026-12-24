"""Audit awal dataset primer. HANYA MEMBACA, tidak mengubah file apa pun.

Jalankan dari FOLDER INDUK proyek (bukan dari dalam scripts):
    python scripts\\01_dataset_primer\\audit_primer.py
"""
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path.cwd()
MAN = ROOT / "04_Preprocessing" / "primer_manifest_final.csv"
REG = ROOT / "04_Preprocessing" / "primer_regresi.csv"
RESIZE_DIR = ROOT / "02_Dataset" / "08_Foto_Resize_Zhao"
KELAS = ["kue_lapis", "kue_lumpur", "onde_onde", "tempe_goreng"]
BERAT = [f"berat_{k}_g" for k in KELAS]


def p(rel):
    return ROOT / str(rel).replace("\\", "/")


def judul(t):
    print("\n" + "=" * 8, t, "=" * 8)


man = pd.read_csv(MAN)
reg = pd.read_csv(REG)
print("Baris manifest:", len(man), "| baris regresi:", len(reg))

judul("1. split vs split_final vs awalan image_id")
man["awalan"] = man["image_id"].str[:2]
print(pd.crosstab(man["split"], man["split_final"]))
print(pd.crosstab(man["awalan"], man["split_final"]))

judul("2. Jumlah kelas jajanan per foto (n_kelas) dan jumlah_item")
print(man["n_kelas"].value_counts().sort_index().to_string())
print(reg["jumlah_item"].value_counts().sort_index().to_string())

man["jenis"] = man[BERAT].gt(0).idxmax(axis=1).str.replace(r"^berat_|_g$", "", regex=True)
satu = man[man["n_kelas"] == 1].copy()
print("\nFoto 1 jenis (n_kelas == 1):", len(satu), "dari", len(man))

judul("3. Foto 1 jenis: jumlah per jenis x split")
print(pd.crosstab(satu["jenis"], satu["split_final"], margins=True))

judul("4. Berat total per jenis (gram), foto 1 jenis")
rows = []
for k, g in satu.groupby("jenis"):
    w = g["berat_total_g"]
    rows.append([k, len(g), w.nunique(), w.mean(), w.std(), w.min(), w.max(), 100 * w.std() / w.mean()])
print(pd.DataFrame(rows, columns=["jenis", "n", "n_unik", "mean", "std", "min", "max", "CV%"]).round(2).to_string(index=False))

judul("5. Berat per jenis per split (apakah rentangnya serupa?)")
print(satu.groupby(["jenis", "split_final"])["berat_total_g"].agg(["count", "mean", "min", "max"]).round(1).to_string())

judul("6. Kolom potongan")
print("potongan unik:", man["potongan"].nunique(), "dari", len(man), "foto")
per = man.groupby("potongan")["split_final"].nunique()
print("potongan yang muncul di >1 split:", int((per > 1).sum()))
print("foto per potongan (distribusi):", man["potongan"].value_counts().value_counts().sort_index().to_dict())

judul("7. kkal per gram per jenis (harus tetap, = nilai TKPI/100)")
man["kkal_per_g"] = (man["kalori_total_kkal"] / man["berat_total_g"]).round(3)
print(man[man["n_kelas"] == 1].groupby("jenis")["kkal_per_g"].unique().to_string())

judul("8. Berkas foto/mask ada dan isi mask")
hilang = [r.image_id for r in man.itertuples() if not (p(r.foto).exists() and p(r.mask).exists())]
print("Foto/mask hilang:", len(hilang), hilang[:5])
nilai, ukuran, peta = Counter(), Counter(), Counter()
for r in man.itertuples():
    if not p(r.mask).exists():
        continue
    a = np.array(Image.open(p(r.mask)))
    if a.ndim != 2:
        nilai["MASK_BUKAN_INDEKS(ndim=%d)" % a.ndim] += 1
        continue
    u = tuple(int(x) for x in np.unique(a))
    nilai[u] += 1
    ukuran[a.shape] += 1
    if r.n_kelas == 1:
        peta[(str(r.kelas_jajanan_di_mask), r.jenis)] += 1
print("Kombinasi nilai piksel mask:", dict(nilai))
print("Ukuran mask:", dict(ukuran))
print("(kelas_jajanan_di_mask, jenis dari berat):", dict(peta))

judul("9. foto di manifest (06_Roboflow) vs 08_Foto_Resize_Zhao")
random.seed(0)
for r in random.sample(list(man.itertuples()), min(5, len(man))):
    f8 = RESIZE_DIR / f"{r.image_id}.jpg"
    if not f8.exists():
        print(r.image_id, "-> tidak ada di 08_Foto_Resize_Zhao")
        continue
    a, b = Image.open(p(r.foto)), Image.open(f8)
    if a.size != b.size:
        print(r.image_id, "ukuran beda:", a.size, b.size)
    else:
        d = np.abs(np.asarray(a.convert("RGB"), float) - np.asarray(b.convert("RGB"), float)).mean()
        print(r.image_id, "ukuran sama", a.size, "| selisih piksel rata-rata:", round(float(d), 2))
print("\nSelesai. Salin seluruh keluaran ini.")