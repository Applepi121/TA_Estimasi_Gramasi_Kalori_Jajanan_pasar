r"""
cek_foto_vs_cutout.py
Memastikan foto RGB yang diunduh dari Nutrition5k benar-benar foto yang sama dengan anotasi Zhao.
Pada piksel makanan (mask), foto asli harus identik dengan _cutout.png; di luar mask, cutout harus hitam.
Pakai:  python scripts\cek_foto_vs_cutout.py
"""
import numpy as np
from pathlib import Path
from PIL import Image

BASE = Path(r"02_Dataset\07_Dataset_Sekunder")
RGB = BASE / "Nutrition5k_rgb"
CUT = BASE / "segmentation-labels" / "_cutout.png"
PSE = BASE / "segmentation-labels" / "_pseudo.png"
BATAS = 3.0   # selisih rata-rata piksel makanan yang masih dianggap sama

ok = curiga = 0
rusak = []
for f in sorted(RGB.glob("dish_*.png")):
    d = f.stem
    c, p = CUT / f"{d}_cutout.png", PSE / f"{d}_pseudo.png"
    if not (c.exists() and p.exists()):
        print(f"[?] {d}: cutout/pseudo tidak ada"); continue
    try:
        rgb = np.array(Image.open(f).convert("RGB")).astype(int)
        cut = np.array(Image.open(c).convert("RGB")).astype(int)
        m = np.array(Image.open(p).convert("RGB")).sum(axis=2) > 0
    except OSError as e:
        print(f"[RUSAK] {d}: {e}"); rusak.append(f.name); continue
    if rgb.shape != cut.shape:
        print(f"[!] {d}: ukuran beda foto {rgb.shape[:2]} vs cutout {cut.shape[:2]}"); curiga += 1; continue
    if m.sum() == 0:
        print(f"[!] {d}: mask kosong"); curiga += 1; continue
    selisih = np.abs(rgb[m] - cut[m]).mean()
    luar_hitam = (cut[~m].sum(axis=1) == 0).mean()
    status = "OK " if selisih <= BATAS else "[!]"
    print(f"{status} {d}: makanan {m.mean():.1%} area | selisih piksel makanan {selisih:.2f} | cutout hitam di luar mask {luar_hitam:.1%}")
    ok += selisih <= BATAS; curiga += selisih > BATAS
print(f"\nCocok: {ok} | mencurigakan: {curiga} | berkas rusak: {len(rusak)}")
if rusak:
    print("Berkas rusak (hapus, lalu jalankan skrip unduh lagi):", rusak)
