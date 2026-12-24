"""R0: pembanding paling sederhana.
Prediksi berat tiap jenis = rata-rata berat jenis itu pada foto TRAIN (yang memuat jenis itu).
Kelas yang ada di foto dianggap diketahui (dari mask). Kalori = berat prediksi x kkal/g jenis itu.
Dievaluasi pada valid dan testing. HANYA MEMBACA data; menulis satu CSV hasil.

Jalankan dari FOLDER INDUK proyek:
    python scripts\\06_eksperimen\\baseline_mean.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
MAN = ROOT / "04_Preprocessing" / "primer_manifest_final.csv"
OUT = ROOT / "06_Evaluasi" / "evaluasi_gramasi"
KELAS = ["kue_lapis", "kue_lumpur", "onde_onde", "tempe_goreng"]

man = pd.read_csv(MAN)
tr = man[man["split_final"] == "train"]
mean_w = {k: float(tr.loc[tr[f"berat_{k}_g"] > 0, f"berat_{k}_g"].mean()) for k in KELAS}
kkal = {}
for k in KELAS:
    s = man[(man["n_kelas"] == 1) & (man[f"berat_{k}_g"] > 0)]
    kkal[k] = float((s["kalori_total_kkal"] / s["berat_total_g"]).median())
print("Rata-rata berat train (g):", {k: round(v, 2) for k, v in mean_w.items()})
print("kkal per gram dari data  :", {k: round(v, 3) for k, v in kkal.items()})


def mae_rmse(e):
    e = np.asarray(e, float)
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2)))


rows = []
for sp in ["valid", "testing"]:
    d = man[man["split_final"] == sp]
    for nama, dd in [("semua foto", d), ("hanya foto 1 jenis", d[d["n_kelas"] == 1])]:
        if len(dd) == 0:
            continue
        for k in KELAS:
            x = dd[dd[f"berat_{k}_g"] > 0]
            if len(x):
                rows.append([sp, nama, f"berat {k} (g)", len(x), *mae_rmse(mean_w[k] - x[f"berat_{k}_g"])])
        ada = {k: (dd[f"berat_{k}_g"] > 0).astype(float) for k in KELAS}
        pw = sum(ada[k] * mean_w[k] for k in KELAS)
        pc = sum(ada[k] * mean_w[k] * kkal[k] for k in KELAS)
        rows.append([sp, nama, "berat total (g)", len(dd), *mae_rmse(pw - dd["berat_total_g"])])
        rows.append([sp, nama, "kalori total (kkal)", len(dd), *mae_rmse(pc - dd["kalori_total_kkal"])])

res = pd.DataFrame(rows, columns=["split", "subset", "target", "n_foto", "MAE", "RMSE"]).round(2)
print("\n" + res.to_string(index=False))
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / "baseline_R0.csv", index=False)
print("\nTersimpan:", OUT / "baseline_R0.csv")
