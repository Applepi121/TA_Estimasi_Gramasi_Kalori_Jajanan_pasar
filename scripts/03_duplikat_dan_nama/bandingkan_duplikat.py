"""
bandingkan_duplikat.py
Membandingkan pasangan foto+mask yang namanya sama di Roboflow (hasil cek_duplikat.py)
dan menyimpan gambar perbandingan supaya mudah dilihat.

Per grup (misal VL0001) dibuat satu gambar: tiap file satu baris = foto | foto+mask.
Selain itu dicetak vonis otomatis:
  FOTO SAMA + MASK SAMA   -> duplikat murni (hapus salah satu)
  FOTO SAMA + MASK BEDA   -> anotasi ganda (pilih mask yang benar)
  FOTO MIRIP SETELAH FLIP -> hasil augmentasi (tidak seharusnya ada di valid/testing)
  FOTO BEDA               -> kemungkinan dua foto berbeda dengan nama sama (tabrakan nama)

Pakai:  python scripts\\bandingkan_duplikat.py
Keluar: 08_Laporan\\dokumentasi\\duplikat_visual\\<id>.jpg  dan  ringkasan_duplikat.csv
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("02_Dataset") / "06_Roboflow_Expert_Asli"
OUT = Path("08_Laporan") / "dokumentasi" / "duplikat_visual"
KECIL = (128, 96)      # ukuran untuk perbandingan angka
TILE = (320, 240)      # ukuran tampilan di gambar
AMBANG_FOTO = 0.015    # selisih rata-rata piksel (0-1) maksimum untuk foto yang sama
AMBANG_KORELASI = 0.97 # korelasi piksel minimum untuk foto yang sama


def kecil_abu(im):
    return np.asarray(im.convert("L").resize(KECIL), dtype=np.int16)


def selisih(a, b):
    return float(np.abs(a - b).mean()) / 255.0


def korelasi(a, b):
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def sama(a, b):
    return selisih(a, b) < AMBANG_FOTO and korelasi(a, b) > AMBANG_KORELASI


def sama_setelah_flip(a, b):
    return any(sama(a, v) for v in (b[:, ::-1], b[::-1, :], b[::-1, ::-1]))


def iou_biner(ma, mb):
    a, b = ma > 0, mb > 0
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


foto_per_id = defaultdict(list)
for p in ROOT.rglob("*"):
    if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.stem.endswith("_mask"):
        m = re.match(r"([A-Z]{2}\d{4})_", p.name)
        if m:
            foto_per_id[m.group(1)].append(p)

grup = {k: sorted(v) for k, v in foto_per_id.items() if len(v) > 1}
print("Grup dengan nama sama:", len(grup))
OUT.mkdir(parents=True, exist_ok=True)
ringkas = []

for gid in sorted(grup):
    files = grup[gid]
    data = []
    for f in files:
        mask_p = f.with_name(f.stem + "_mask.png")
        with Image.open(f) as im:
            foto = im.convert("RGB")
        mask = Image.open(mask_p) if mask_p.exists() else None
        data.append((f, foto, mask))

    ref_f, ref_foto, ref_mask = data[0]
    ref_abu = kecil_abu(ref_foto)
    ref_m = np.asarray(ref_mask.resize(KECIL, Image.NEAREST)) if ref_mask else None

    kolom = []
    for i, (f, foto, mask) in enumerate(data):
        abu = kecil_abu(foto)
        d_lurus = selisih(ref_abu, abu)
        if mask is not None and ref_m is not None:
            iou = iou_biner(ref_m, np.asarray(mask.resize(KECIL, Image.NEAREST)))
            area = float((np.asarray(mask) > 0).mean())
        else:
            iou, area = float("nan"), float("nan")
        if i == 0:
            vonis = "(acuan)"
        elif sama(ref_abu, abu):
            vonis = "FOTO SAMA + MASK SAMA" if iou > 0.9 else "FOTO SAMA + MASK BEDA"
        elif sama_setelah_flip(ref_abu, abu):
            vonis = "FOTO MIRIP SETELAH FLIP (augmentasi)"
        else:
            vonis = "FOTO BEDA (kemungkinan tabrakan nama)"
        ringkas.append([gid, f.parent.name, f.name, foto.size[0], foto.size[1],
                        round(d_lurus, 3), round(iou, 3), round(area, 3), vonis])
        print(f"{gid} {f.parent.name:8s} {f.name[:34]:34s} {foto.size}  "
              f"selisih={d_lurus:.3f} IoU={iou:.2f} area={area:.2f}  {vonis}")

        tile = foto.resize(TILE)
        ov = foto.resize(TILE).copy()
        if mask is not None:
            mk = np.asarray(mask.resize(TILE, Image.NEAREST)) > 0
            arr = np.asarray(ov).copy()
            arr[mk] = (0.5 * arr[mk] + 0.5 * np.array([255, 60, 60])).astype(np.uint8)
            ov = Image.fromarray(arr)
        kolom.append((tile, ov, f"{f.parent.name} | {f.name[-26:]} | {vonis}"))

    kanvas = Image.new("RGB", (TILE[0] * 2, (TILE[1] + 18) * len(kolom)), "white")
    for r, (t, o, label) in enumerate(kolom):
        y = r * (TILE[1] + 18)
        ImageDraw.Draw(kanvas).text((4, y + 3), label, fill="black")
        kanvas.paste(t, (0, y + 18))
        kanvas.paste(o, (TILE[0], y + 18))
    kanvas.save(OUT / f"{gid}.jpg", quality=85)

with open(OUT / "ringkasan_duplikat.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "split", "file", "lebar", "tinggi", "selisih_foto", "iou_mask", "area_mask", "vonis"])
    w.writerows(ringkas)

print("\nRingkasan vonis:")
hitung = defaultdict(int)
for r in ringkas:
    if r[-1] != "(acuan)":
        hitung[r[-1]] += 1
for k, v in hitung.items():
    print(f"  {v:3d}  {k}")
print("Gambar perbandingan:", OUT)