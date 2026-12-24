"""Bandingkan SEMUA foto 06 vs 08, periksa kesesuaian mask dengan label berat, dan hitung potongan fisik per jenis.
HANYA MEMBACA, kecuali menyimpan CSV dan gambar di 04_Preprocessing\\qc\\bandingkan_06_08.

Jalankan dari FOLDER INDUK proyek:
    python scripts\\01_dataset_primer\\bandingkan_semua_06_08.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path.cwd()
MAN = ROOT / "04_Preprocessing" / "primer_manifest_final.csv"
RESIZE_DIR = ROOT / "02_Dataset" / "08_Foto_Resize_Zhao"
OUT = ROOT / "04_Preprocessing" / "qc" / "bandingkan_06_08"
KELAS = {2: "kue_lapis", 3: "kue_lumpur", 4: "onde_onde", 5: "tempe_goreng"}
WARNA = {1: (255, 255, 0), 2: (255, 0, 0), 3: (0, 200, 0), 4: (0, 120, 255), 5: (255, 0, 255)}
AMBANG = 3.0  # selisih mutlak rata-rata; kompresi JPEG biasa sekitar 1.0-1.4


def p(rel):
    return ROOT / str(rel).replace("\\", "/")


def judul(t):
    print("\n" + "=" * 8, t, "=" * 8)


def overlay(img, mask):
    a = np.asarray(img, np.float32).copy()
    for k, c in WARNA.items():
        m = mask == k
        a[m] = 0.5 * a[m] + 0.5 * np.array(c, np.float32)
    return Image.fromarray(a.astype("uint8"))


man = pd.read_csv(MAN)
OUT.mkdir(parents=True, exist_ok=True)

judul("1. Selisih foto 06 vs 08 untuk semua foto")
rows, simpan = [], {}
for r in man.itertuples():
    f8 = RESIZE_DIR / f"{r.image_id}.jpg"
    if not f8.exists():
        rows.append([r.image_id, r.split_final, np.nan, np.nan, "tidak ada di 08"])
        continue
    a, b = Image.open(p(r.foto)).convert("RGB"), Image.open(f8).convert("RGB")
    if a.size != b.size:
        rows.append([r.image_id, r.split_final, np.nan, np.nan, f"ukuran beda {a.size} {b.size}"])
        continue
    d = np.asarray(a, np.float32) - np.asarray(b, np.float32)
    rows.append([r.image_id, r.split_final, float(d.mean()), float(np.abs(d).mean()), ""])
df = pd.DataFrame(rows, columns=["image_id", "split", "selisih_rata2", "selisih_mutlak", "catatan"])
df.to_csv(OUT / "semua_selisih.csv", index=False)
df["beda"] = df["selisih_mutlak"] > AMBANG
print(df.groupby("split")["beda"].agg(["sum", "count"]).rename(columns={"sum": "n_beda", "count": "n_foto"}).to_string())
print("Tidak ada di 08 / ukuran beda:", int((df["catatan"] != "").sum()))
besar = df[df["beda"]].sort_values("selisih_mutlak", ascending=False)
print("10 selisih terbesar:\n", besar.head(10)[["image_id", "split", "selisih_rata2", "selisih_mutlak"]].round(2).to_string(index=False))
for r in man.set_index("image_id").loc[besar.head(6)["image_id"]].reset_index().itertuples():
    a, b = Image.open(p(r.foto)).convert("RGB"), Image.open(RESIZE_DIR / f"{r.image_id}.jpg").convert("RGB")
    m = np.array(Image.open(p(r.mask)))
    c = Image.new("RGB", (a.width * 3, a.height))
    for i, im in enumerate([a, b, overlay(a, m)]):
        c.paste(im, (a.width * i, 0))
    c.save(OUT / f"{r.image_id}_06_08_overlay.png")
print("Gambar (06 | 08 | 06+mask) disimpan di:", OUT)

judul("2. Kelas di mask vs kelas dengan berat > 0")
salah = []
for r in man.itertuples():
    m = np.array(Image.open(p(r.mask)))
    kmask = {KELAS[int(v)] for v in np.unique(m) if int(v) in KELAS}
    kberat = {k for k in KELAS.values() if getattr(r, f"berat_{k}_g") > 0}
    if kmask != kberat:
        salah.append((r.image_id, sorted(kmask), sorted(kberat)))
print("Foto yang kelas mask-nya tidak sama dengan kelas berat:", len(salah))
for s in salah[:10]:
    print(" ", s)

judul("3. Potongan fisik unik per jenis dan split")
tok = {}
for r in man.itertuples():
    for t in str(r.potongan).split(";"):
        if t:
            tok.setdefault(t, set()).add(r.split_final)
rt = [(re.sub(r"\d+", "", t), t, sorted(s)) for t, s in tok.items()]
tab = pd.DataFrame([(a, "+".join(s)) for a, t, s in rt], columns=["awalan", "split"])
print(pd.crosstab(tab["awalan"], tab["split"], margins=True).to_string())
print("\nSelesai. Salin seluruh keluaran ini.")