"""
siapkan_pretraining_zhao.py
Membuat daftar dish pretraining segmentasi (Zhao) beserta split train/valid.

Data Zhao tidak membawa informasi split, jadi split dibuat di sini:
  - satuan split = dish (satu dish = satu foto + satu mask), jadi tidak ada kebocoran antar-foto
  - acak dengan seed tetap supaya bisa direproduksi (catat SEED dan rasio di Bab III)

Masukan : 02_Dataset\\07_Dataset_Sekunder\\segmentation-labels\\{_pseudo.png, _cutout.png, .json}
          02_Dataset\\07_Dataset_Sekunder\\Nutrition5k_rgb   (hanya untuk pengecekan foto)
Keluaran: 04_Preprocessing\\pretrain_zhao_split.csv   (kolom: dish_id, split)

Pakai:  python scripts\\siapkan_pretraining_zhao.py
"""
import csv
import json
import random
import re
from pathlib import Path

BASE = Path("02_Dataset") / "07_Dataset_Sekunder"
ZHAO = BASE / "segmentation-labels"
RGB_DIR = BASE / "Nutrition5k_rgb"
OUT = Path("04_Preprocessing") / "pretrain_zhao_split.csv"

SEED = 42
RASIO_TRAIN = 0.90          # sisanya valid

ids_mask = {p.stem[:-len("_pseudo")] for p in (ZHAO / "_pseudo.png").glob("*_pseudo.png")}
ids_cut = {p.stem[:-len("_cutout")] for p in (ZHAO / "_cutout.png").glob("*_cutout.png")}
ids_json = {p.stem for p in (ZHAO / ".json").glob("*.json")}
print("mask pseudo :", len(ids_mask))
print("cutout      :", len(ids_cut))
print("json        :", len(ids_json))

lengkap = ids_mask & ids_cut & ids_json
tak_lengkap = (ids_mask | ids_cut | ids_json) - lengkap
print("dish lengkap (mask+cutout+json):", len(lengkap))
print("dish tidak lengkap, dibuang    :", len(tak_lengkap), sorted(tak_lengkap)[:5])

# anotasi tanpa polygon = mask kosong
kosong = []
for d in sorted(lengkap):
    try:
        isi = json.loads((ZHAO / ".json" / f"{d}.json").read_text(encoding="utf-8"))
    except Exception as e:
        print("[!] JSON rusak:", d, e)
        isi = []
    if not isi:
        kosong.append(d)
print("dish tanpa polygon, dibuang    :", len(kosong), kosong[:5])
dipakai = sorted(lengkap - set(kosong))

# cek foto RGB (hanya mencocokkan id, tidak memuat gambar)
if RGB_DIR.exists():
    ada_foto = {m for p in RGB_DIR.rglob("*") for m in re.findall(r"dish_\d+", str(p.relative_to(RGB_DIR)))}
    tanpa_foto = [d for d in dipakai if d not in ada_foto]
    print("dish tanpa foto di Nutrition5k_rgb:", len(tanpa_foto), tanpa_foto[:5])
    dipakai = [d for d in dipakai if d in ada_foto]
else:
    print("[!] Folder foto tidak ditemukan:", RGB_DIR)

rng = random.Random(SEED)
rng.shuffle(dipakai)
n_train = int(len(dipakai) * RASIO_TRAIN)
split = {d: ("train" if i < n_train else "valid") for i, d in enumerate(dipakai)}

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dish_id", "split"])
    for d in sorted(split):
        w.writerow([d, split[d]])

print(f"\nTersimpan: {OUT}")
print("train:", sum(v == "train" for v in split.values()),
      "| valid:", sum(v == "valid" for v in split.values()),
      f"| seed {SEED}")