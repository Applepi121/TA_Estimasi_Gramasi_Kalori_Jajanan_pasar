"""Audit lanjutan dataset primer. HANYA MEMBACA (kecuali menyimpan gambar perbandingan di 04_Preprocessing\\qc\\bandingkan_06_08).

Jalankan dari FOLDER INDUK proyek:
    python scripts\\01_dataset_primer\\audit_lanjutan.py
"""
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path.cwd()
MAN = ROOT / "04_Preprocessing" / "primer_manifest_final.csv"
RESIZE_DIR = ROOT / "02_Dataset" / "08_Foto_Resize_Zhao"
OUT = ROOT / "04_Preprocessing" / "qc" / "bandingkan_06_08"
KELAS = ["kue_lapis", "kue_lumpur", "onde_onde", "tempe_goreng"]


def p(rel):
    return ROOT / str(rel).replace("\\", "/")


def judul(t):
    print("\n" + "=" * 8, t, "=" * 8)


man = pd.read_csv(MAN)

judul("A. Berat per jenis, SEMUA foto yang memuat jenis itu (bukan hanya 1 jenis)")
rows = []
for k in KELAS:
    g = man[man[f"berat_{k}_g"] > 0]
    for sp, h in [("SEMUA", g)] + list(g.groupby("split_final")):
        w = h[f"berat_{k}_g"]
        rows.append([k, sp, len(h), w.nunique(), round(w.mean(), 1), round(w.std(), 1), w.min(), w.max()])
print(pd.DataFrame(rows, columns=["jenis", "split", "n_foto", "n_unik", "mean", "std", "min", "max"]).to_string(index=False))

judul("B. Isi kolom potongan (contoh) dan pemeriksaan kebocoran per token")
for n in (1, 2, 3):
    print(f"n_kelas={n}:", man.loc[man["n_kelas"] == n, "potongan"].head(4).tolist())
tok = {}
for r in man.itertuples():
    for t in re.split(r"[;,+|/\s]+", str(r.potongan)):
        if t:
            tok.setdefault(t, set()).add(r.split_final)
bocor = [t for t, s in tok.items() if len(s) > 1]
print("Token potongan unik:", len(tok), "| token yang muncul di >1 split:", len(bocor), bocor[:10])

judul("C. Foto 06_Roboflow vs 08_Foto_Resize_Zhao (selisih = 06 dikurangi 08)")
OUT.mkdir(parents=True, exist_ok=True)
random.seed(1)
pilih = []
for sp, g in man.groupby("split_final"):
    pilih += random.sample(list(g.itertuples()), min(4, len(g)))
hasil = []
for r in pilih:
    f8 = RESIZE_DIR / f"{r.image_id}.jpg"
    if not f8.exists():
        print(r.image_id, "tidak ada di 08")
        continue
    a = Image.open(p(r.foto)).convert("RGB")
    b = Image.open(f8).convert("RGB")
    if a.size != b.size:
        print(r.image_id, "ukuran beda", a.size, b.size)
        continue
    d = np.asarray(a, float) - np.asarray(b, float)
    hasil.append((float(np.abs(d).mean()), r, a, b))
    print(f"{r.image_id}  split={r.split_final:8s}  selisih_rata2={d.mean():+6.2f}  selisih_mutlak={np.abs(d).mean():5.2f}")
hasil.sort(key=lambda x: -x[0])
for _, r, a, b in hasil[:3]:
    c = Image.new("RGB", (a.width * 2, a.height))
    c.paste(a, (0, 0))
    c.paste(b, (a.width, 0))
    c.save(OUT / f"{r.image_id}_06_kiri_08_kanan.png")
print("Gambar perbandingan disimpan di:", OUT)
print("\nSelesai. Salin seluruh keluaran ini.")