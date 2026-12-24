"""Periksa kebocoran di tingkat INDUK sampel (LAP009-A, LAP009-B, LAP009-C -> induk LAP009).
HANYA MEMBACA.  Jalankan dari FOLDER INDUK proyek:
    python scripts\\01_dataset_primer\\cek_induk_sampel.py
"""
import re
from pathlib import Path

import pandas as pd

MAN = Path.cwd() / "04_Preprocessing" / "primer_manifest_final.csv"
man = pd.read_csv(MAN)

induk = {}   # induk -> himpunan split
potong = {}  # induk -> himpunan potongan
foto = {}    # induk -> jumlah foto
for r in man.itertuples():
    for t in str(r.potongan).split(";"):
        if not t:
            continue
        i = re.sub(r"-[A-Za-z]$", "", t)
        induk.setdefault(i, set()).add(r.split_final)
        potong.setdefault(i, set()).add(t)
        foto[i] = foto.get(i, 0) + 1

df = pd.DataFrame(
    [(i, re.sub(r"\d+.*", "", i), "+".join(sorted(s)), len(potong[i]), foto[i]) for i, s in induk.items()],
    columns=["induk", "jenis", "split", "n_potongan", "n_foto"],
)
print("Induk sampel unik:", len(df))
print("\nInduk per jenis x split:")
print(pd.crosstab(df["jenis"], df["split"], margins=True).to_string())
campur = df[df["split"].str.contains(r"\+")]
print("\nInduk yang potongannya tersebar di >1 split (BOCOR):", len(campur))
print(campur.to_string(index=False) if len(campur) else "  tidak ada")
print("\nInduk dengan potongan A/B/C:", int((df["n_potongan"] > 1).sum()))
print("\nInduk di valid dan testing (n_potongan, n_foto):")
print(df[df["split"].isin(["valid", "testing"])].sort_values(["split", "jenis", "induk"]).to_string(index=False))
