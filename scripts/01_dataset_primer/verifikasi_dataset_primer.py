"""
verifikasi_dataset_primer.py
Memeriksa ekspor Roboflow terhadap tabel regresi, lalu membuat manifest yang dipakai dataloader.

Yang diperiksa:
  1. satu foto + satu mask per id_foto (tidak ada duplikat, tidak ada yang yatim)
  2. folder split (train/valid/testing) sesuai awalan id (TR/VL/TS)
  3. id di Roboflow sama persis dengan id di primer_regresi.csv
  4. nilai piksel mask (0 = background, 1..n = kelas) dan mask tidak kosong
  5. kelas jajanan di mask (2..5) sama dengan jenis yang berberat > 0 di tabel
  6. ukuran foto dan mask sama, dan seragam antar-foto

Masukan : 02_Dataset\\06_Roboflow_Expert_Asli\\{train,valid,testing}   dan   04_Preprocessing\\primer_regresi.csv
Keluaran: 04_Preprocessing\\primer_manifest.csv   (hanya bila semua pemeriksaan wajib lolos)
          04_Preprocessing\\primer_masalah.csv    (daftar temuan, bila ada)

Pakai:  python scripts\\verifikasi_dataset_primer.py
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("02_Dataset") / "06_Roboflow_Expert_Asli"
TABEL = Path("04_Preprocessing") / "primer_regresi.csv"
OUT_MANIFEST = Path("04_Preprocessing") / "primer_manifest.csv"
OUT_MASALAH = Path("04_Preprocessing") / "primer_masalah.csv"
FOLDER = {"TR": "train", "VL": "valid", "TS": "testing"}
JENIS = ["kue_lapis", "kue_lumpur", "onde_onde", "tempe_goreng"]
# Nilai piksel mask hasil ekspor Roboflow (cek _classes.csv di folder ekspor bila berubah)
KELAS_KOIN = 1                                    # koin Rp500 (referensi skala), ada di semua foto
# nilai 0 = background, 6 = unlabeled (tidak dipakai)
KELAS_JENIS = {2: "kue_lapis", 3: "kue_lumpur", 4: "onde_onde", 5: "tempe_goreng"}

tabel = pd.read_csv(TABEL).set_index("image_id")
masalah = []          # (tingkat, id, keterangan)


def catat(tingkat, i, ket):
    masalah.append((tingkat, i, ket))


# --- 1. kumpulkan foto per id ---
foto = defaultdict(list)
for sp in FOLDER.values():
    d = ROOT / sp
    if not d.exists():
        catat("FATAL", sp, "folder tidak ada")
        continue
    for p in d.iterdir():
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.stem.endswith("_mask"):
            m = re.match(r"([A-Z]{2}\d{4})_", p.name)
            if m:
                foto[m.group(1)].append((sp, p))
            else:
                catat("FATAL", p.name, "nama tidak berpola XX0000_")

print("Foto di Roboflow:", sum(len(v) for v in foto.values()), "| id unik:", len(foto))
print("Per folder:", dict(Counter(sp for v in foto.values() for sp, _ in v)))

for i, v in foto.items():
    if len(v) > 1:
        catat("FATAL", i, f"duplikat: {len(v)} foto ({', '.join(p.name[-14:] for _, p in v)})")
    sp = v[0][0]
    if FOLDER.get(i[:2]) != sp:
        catat("FATAL", i, f"ada di folder {sp} tapi awalan {i[:2]} seharusnya {FOLDER.get(i[:2])}")

# --- 2. cocokkan dengan tabel ---
tdk_di_tabel = sorted(set(foto) - set(tabel.index))
tdk_ada_foto = sorted(set(tabel.index) - set(foto))
print("Foto tanpa baris di tabel regresi:", len(tdk_di_tabel), tdk_di_tabel[:5])
print("Baris tabel tanpa foto           :", len(tdk_ada_foto), tdk_ada_foto[:5])
for i in tdk_di_tabel:
    catat("FATAL", i, "foto ada, baris tabel tidak ada")
for i in tdk_ada_foto:
    catat("FATAL", i, "baris tabel ada, foto tidak ada")

# --- 3. periksa tiap pasangan foto+mask ---
baris, ukuran, nilai_global = [], Counter(), Counter()
luas0, luas_koin = [], []
for i in sorted(set(foto) & set(tabel.index)):
    sp, f = foto[i][0]
    mp = f.with_name(f.stem + "_mask.png")
    if not mp.exists():
        catat("FATAL", i, "mask tidak ada")
        continue
    with Image.open(f) as im:
        ukf = im.size
    with Image.open(mp) as im:
        mask = np.asarray(im)
        ukm = im.size
    if mask.ndim == 3:
        catat("FATAL", i, f"mask berkanal {mask.shape[2]}, seharusnya 1 kanal (indeks kelas)")
        continue
    if ukf != ukm:
        catat("FATAL", i, f"ukuran foto {ukf} != mask {ukm}")
    ukuran[ukf] += 1
    kelas = [int(v) for v in np.unique(mask)]
    for v in kelas:
        nilai_global[v] += 1
    luas0.append(float((mask == 0).mean()))
    luas_koin.append(float((mask == KELAS_KOIN).mean()))
    tak_dikenal = [v for v in kelas if v != 0 and v != KELAS_KOIN and v not in KELAS_JENIS]
    if tak_dikenal:
        catat("FATAL", i, f"nilai mask tak dikenal: {tak_dikenal}")
    if KELAS_KOIN not in kelas:
        catat("PERIKSA", i, f"koin (nilai {KELAS_KOIN}) tidak ada di mask")
    r = tabel.loc[i]
    ada_mask = {KELAS_JENIS[v] for v in kelas if v in KELAS_JENIS}
    ada_tabel = {j for j in JENIS if r[j] > 0}
    if not ada_mask:
        catat("FATAL", i, "mask tanpa kelas jajanan")
    if ada_mask != ada_tabel:
        catat("FATAL", i, f"jenis di mask {sorted(ada_mask)} != jenis di tabel {sorted(ada_tabel)}")
    kj = [v for v in kelas if v in KELAS_JENIS]
    baris.append([i, sp, str(f), str(mp), ukf[0], ukf[1], ";".join(map(str, kj)), len(kj)]
                 + [r[j] for j in JENIS] + [r.berat_total_g, r.kalori_total_kkal])

print("\nUkuran foto:", dict(ukuran))
print("Nilai kelas di mask (jumlah foto yang memuatnya):", dict(sorted(nilai_global.items())))
if luas0:
    print(f"Luas rata-rata background (0): {np.mean(luas0):.1%} (maks {np.max(luas0):.1%}) | "
          f"koin ({KELAS_KOIN}): {np.mean(luas_koin):.1%}")
if len(ukuran) > 1:
    catat("PERIKSA", "-", f"ukuran foto tidak seragam: {dict(ukuran)}")

fatal = [m for m in masalah if m[0] == "FATAL"]
periksa = [m for m in masalah if m[0] == "PERIKSA"]
print(f"\nTemuan: FATAL {len(fatal)} | PERIKSA {len(periksa)}")
for m in masalah[:15]:
    print("  ", *m)
if len(masalah) > 15:
    print(f"   ... dan {len(masalah) - 15} lagi, lihat {OUT_MASALAH}")

OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
if masalah:
    with open(OUT_MASALAH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tingkat", "id", "keterangan"])
        w.writerows(masalah)

if fatal:
    print("\nManifest TIDAK dibuat: perbaiki temuan FATAL dulu.")
else:
    kolom = (["image_id", "split", "foto", "mask", "lebar", "tinggi", "kelas_jajanan_di_mask", "n_kelas"]
             + [f"berat_{j}_g" for j in JENIS] + ["berat_total_g", "kalori_total_kkal"])
    pd.DataFrame(baris, columns=kolom).to_csv(OUT_MANIFEST, index=False)
    print(f"\nManifest dibuat: {OUT_MANIFEST} ({len(baris)} baris)")
    if periksa:
        print("Ada temuan PERIKSA: tidak menghalangi manifest, tapi cek dulu sebelum training.")