r"""
siapkan_tabel_pretraining.py
Membuat tabel target regresi untuk pretraining dari metadata Nutrition5k (cafe1 + cafe2),
dicocokkan dengan dish yang dipakai di pretraining segmentasi Zhao.

Format metadata (tanpa baris judul): 6 kolom tetap lalu 7 kolom per bahan
  dish_id, total_calories, total_mass, total_fat, total_carb, total_protein,
  [ingr_id, nama, gram, kalori, lemak, karbo, protein] x jumlah bahan
Catatan: di cafe2 kolom total_* selain massa bernilai 0, jadi kalori dan makro dihitung dari
jumlah bahan (di cafe1 hasilnya sama dengan total_calories).

Keluaran: 04_Preprocessing\pretrain_regresi.csv
Pakai:  python scripts\siapkan_tabel_pretraining.py
"""
import csv
from pathlib import Path

META = [Path(r"02_Dataset\07_Dataset_Sekunder\Nutrition5k\dish_metadata_cafe1.csv"),
        Path(r"02_Dataset\07_Dataset_Sekunder\Nutrition5k\dish_metadata_cafe2.csv")]
SPLIT_CSV = Path(r"04_Preprocessing\pretrain_zhao_split.csv")
OUT = Path(r"04_Preprocessing\pretrain_regresi.csv")
TOL_MASSA = 0.05      # selisih relatif jumlah bahan vs total_mass yang masih diterima

meta = {}
for p in META:
    if not p.exists():
        print("[!] Tidak ada:", p); continue
    for r in csv.reader(open(p, encoding="utf-8-sig")):
        if not r or not r[0].startswith("dish_"):
            continue
        ing = [r[i:i + 7] for i in range(6, len(r) - 6, 7)]
        meta[r[0]] = dict(
            sumber=p.stem.replace("dish_metadata_", ""),
            massa=float(r[2]), n_bahan=len(ing),
            massa_bahan=sum(float(x[2]) for x in ing),
            kalori=sum(float(x[3]) for x in ing),
            lemak=sum(float(x[4]) for x in ing),
            karbo=sum(float(x[5]) for x in ing),
            protein=sum(float(x[6]) for x in ing))
print("Dish di metadata:", len(meta))

split = {r["dish_id"]: r["split"] for r in csv.DictReader(open(SPLIT_CSV, encoding="utf-8"))}
print("Dish di split pretraining Zhao:", len(split))
tdk = [d for d in split if d not in meta]
print("Dish Zhao yang tidak ada di metadata:", len(tdk), tdk[:5])

rows, buang = [], {"kalori_nol": 0, "massa_tidak_cocok": 0}
for d, s in split.items():
    m = meta.get(d)
    if not m:
        continue
    selisih = abs(m["massa_bahan"] - m["massa"]) / m["massa"] if m["massa"] > 0 else 9
    if m["kalori"] <= 0:
        buang["kalori_nol"] += 1; continue
    if selisih > TOL_MASSA:
        buang["massa_tidak_cocok"] += 1; continue
    rows.append([d, s, m["sumber"], round(m["massa"], 1), round(m["kalori"], 1), round(m["lemak"], 1),
                 round(m["karbo"], 1), round(m["protein"], 1), m["n_bahan"]])

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dish_id", "split", "sumber", "massa_g", "kalori_kkal", "lemak_g", "karbo_g", "protein_g", "n_bahan"])
    w.writerows(rows)

import statistics as st
print(f"\nDipakai untuk pretraining regresi: {len(rows)} | dibuang: {buang}")
if rows:
    for nama, k in (("massa_g", 3), ("kalori_kkal", 4)):
        v = [r[k] for r in rows]
        print(f"{nama}: min {min(v)} | median {st.median(v)} | maks {max(v)}")
print("CSV:", OUT)