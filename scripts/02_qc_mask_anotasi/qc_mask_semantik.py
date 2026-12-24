import csv, re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

ROOT = Path(r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar\02_Dataset\06_Roboflow_Expert_Asli")
SPLITS = ["train", "valid", "testing"]

def baca_classes(folder):
    """Baca _classes.csv: kolom 'Pixel Value' dan 'Class'."""
    for p in folder.glob("*.csv"):
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        if rows and "class" in rows[0][-1].lower():
            return {int(r[0]): r[1].strip() for r in rows[1:] if r}
    return None

def base(fn):
    return re.sub(r"_jpg\.rf\.[0-9a-f]+(_mask)?\.(jpg|png)$", "", fn)

kelas_split = {}
pix_per_kelas = defaultdict(Counter)   # split -> {kelas: total piksel}
img_per_kelas = defaultdict(Counter)   # split -> {kelas: jumlah foto}
masalah = []
asal = defaultdict(set)                # nama asal -> set split
jumlah = {}

for split in SPLITS:
    d = ROOT / split
    if not d.exists():
        print(f"[!] Folder tidak ada: {d}")
        continue
    cmap = baca_classes(d)
    kelas_split[split] = cmap
    jpgs = sorted(d.glob("*.jpg"))
    jumlah[split] = len(jpgs)
    print(f"\n== {split}: {len(jpgs)} foto | classes.csv: {cmap}")

    for jp in jpgs:
        asal[base(jp.name)].add(split)
        mp = jp.with_name(jp.stem + "_mask.png")
        if not mp.exists():
            masalah.append((split, jp.name, "mask tidak ada"))
            continue
        im = Image.open(jp)
        mk = Image.open(mp)
        if mk.mode not in ("L", "P"):
            masalah.append((split, jp.name, f"mode mask {mk.mode} (bukan 1 channel)"))
        if im.size != mk.size:
            masalah.append((split, jp.name, f"ukuran beda {im.size} vs {mk.size}"))
        arr = np.array(mk)
        if arr.ndim == 3:
            arr = arr[..., 0]
        nilai, cnt = np.unique(arr, return_counts=True)
        if cmap:
            asing = [int(v) for v in nilai if int(v) not in cmap]
            if asing:
                masalah.append((split, jp.name, f"nilai piksel tak terdaftar {asing}"))
        fg = arr[arr > 0].size / arr.size
        if fg == 0:
            masalah.append((split, jp.name, "MASK KOSONG (hanya background)"))
        elif fg < 0.01:
            masalah.append((split, jp.name, f"foreground sangat kecil {fg:.3%}"))
        elif fg > 0.90:
            masalah.append((split, jp.name, f"foreground sangat besar {fg:.1%}"))
        for v, c in zip(nilai, cnt):
            nama = (cmap or {}).get(int(v), f"nilai_{int(v)}")
            pix_per_kelas[split][nama] += int(c)
            img_per_kelas[split][nama] += 1

print("\n===== RINGKASAN =====")
print("Foto per split:", jumlah)
for s in kelas_split:
    print(f"\n[{s}] foto yang mengandung tiap kelas:")
    for k, v in sorted(img_per_kelas[s].items()):
        print(f"   {k}: {v}")

print("\nMasalah ditemukan:", len(masalah))
for m in masalah:
    print("  ", m)

multi = {k: v for k, v in asal.items() if len(v) > 1}
print(f"\nNama asal yang muncul di >1 split: {len(multi)}")
cnt_asal = Counter(base(p.name) for s in SPLITS if (ROOT/s).exists() for p in (ROOT/s).glob("*.jpg"))
dup = {k: v for k, v in cnt_asal.items() if v > 1}
print(f"Nama asal yang muncul >1x (indikasi augmentasi): {len(dup)}")

# Konsistensi classes.csv antar-split
ref = None
for s, c in kelas_split.items():
    if ref is None: ref = c
    elif c != ref: print(f"[!] classes.csv di {s} berbeda dengan split lain")