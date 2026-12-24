"""
buat_lembar_cek.py
Membuat gambar pembanding (foto + mask berwarna + keterangan) untuk:
  - NAMA_GANDA_ROBOFLOW : semua file yang memakai nama sama, berdampingan
  - MASK_VS_EXCEL       : foto dengan mask dan isi Excel-nya
Sumber daftar: laporan_masalah.txt (hasil buat_label_regresi.py) + label_regresi.csv.
Hasil: PNG di 08_Laporan\dokumentasi\lembar_cek\  (buka satu per satu, putuskan, catat keputusannya).

Pakai:  python scripts\buat_lembar_cek.py      Butuh: pillow numpy
"""
import csv, re
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw

BASE = Path(r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar")
ROBOFLOW = BASE / r"02_Dataset\06_Roboflow_Expert_Asli"
CSV_LABEL = BASE / r"02_Dataset\03_Label_Gramasi\label_regresi.csv"
LAPORAN = BASE / r"02_Dataset\03_Label_Gramasi\laporan_masalah.txt"
OUT = BASE / r"08_Laporan\dokumentasi\lembar_cek"
OUT.mkdir(parents=True, exist_ok=True)

NAMA = {1: "koin", 2: "kue_lapis", 3: "kue_lumpur", 4: "onde_onde", 5: "tempe_goreng"}
WARNA = {1: (255, 255, 0), 2: (255, 0, 0), 3: (0, 160, 255), 4: (0, 220, 0), 5: (255, 0, 255)}
TINGGI = 420

# nama dasar -> daftar (split, path jpg)
ada = defaultdict(list)
for split in ["train", "valid", "testing"]:
    for p in sorted((ROBOFLOW / split).glob("*.jpg")):
        ada[re.sub(r"_jpg\.rf\.[0-9a-f]+$", "", p.stem)].append((split, p))

excel = {}
with open(CSV_LABEL, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        excel[r["image_id"]] = r

target = []
for line in open(LAPORAN, encoding="utf-8"):
    m = re.match(r"\[(NAMA_GANDA_ROBOFLOW|MASK_VS_EXCEL)\] (\w+)", line)
    if m:
        target.append((m.group(1), m.group(2)))

def panel(split, jpg, judul):
    im = Image.open(jpg).convert("RGB")
    mp = jpg.with_name(jpg.stem + "_mask.png")
    kelas = []
    if mp.exists():
        mk = np.array(Image.open(mp))
        mk = mk[..., 0] if mk.ndim == 3 else mk
        ov = np.array(im).astype(float)
        for v, w in WARNA.items():
            sel = mk == v
            if sel.any():
                kelas.append(NAMA[v])
                ov[sel] = 0.5 * ov[sel] + 0.5 * np.array(w)
        im = Image.fromarray(ov.astype("uint8"))
    im = im.resize((int(im.width * TINGGI / im.height), TINGGI))
    kanvas = Image.new("RGB", (max(im.width, 360), TINGGI + 70), "white")
    kanvas.paste(im, (0, 70))
    d = ImageDraw.Draw(kanvas)
    d.text((4, 2), f"{split} | {jpg.name[:40]}", fill="black")
    d.text((4, 18), f"{judul}", fill="black")
    d.text((4, 34), "mask: " + ", ".join(kelas), fill=(180, 0, 0))
    return kanvas

for jenis, nama in target:
    if nama not in ada:
        continue
    ex = excel.get(nama)
    ket = f"Excel {nama}: {ex['id_sampel']}" if ex else f"{nama}: TIDAK ADA di Excel"
    panels = [panel(s, p, ket) for s, p in ada[nama]]
    W = sum(p.width for p in panels)
    img = Image.new("RGB", (W, TINGGI + 70), "white")
    x = 0
    for p in panels:
        img.paste(p, (x, 0)); x += p.width
    img.save(OUT / f"{jenis}_{nama}.png")
    print("tersimpan:", f"{jenis}_{nama}.png")
print("Selesai ->", OUT)