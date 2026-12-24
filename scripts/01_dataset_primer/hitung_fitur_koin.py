"""
hitung_fitur_koin.py
Mengubah luas piksel tiap jajanan menjadi mm2 memakai koin Rp500 (diameter 27 mm) sebagai skala,
lalu menguji baseline regresi sederhana (luas -> berat) sebagai pemeriksaan data dan pembanding.

Skala per foto:  mm_per_px = 27 / diameter_koin_px,  diameter_koin_px = 2 * sqrt(luas_koin_px / pi)
Baseline per jenis: berat = k * luas_mm2 (garis lewat titik asal), k dicari HANYA dari train.
Catatan: baseline ini memakai mask anotasi manual (bukan hasil prediksi U-Net), jadi ia
batas atas kualitas fitur luas, bukan hasil akhir sistem.

Masukan : 04_Preprocessing\\primer_manifest.csv
Keluaran: 04_Preprocessing\\primer_fitur_luas.csv

Pakai:  python scripts\\hitung_fitur_koin.py
"""
import numpy as np
import pandas as pd
from PIL import Image

MANIFEST = r"04_Preprocessing\primer_manifest.csv"
OUT = r"04_Preprocessing\primer_fitur_luas.csv"
DIAM_KOIN_MM = 27.0
KELAS = {2: "kue_lapis", 3: "kue_lumpur", 4: "onde_onde", 5: "tempe_goreng"}
# kkal per 100 g, sama dengan sheet referensi_tkpi (ubah di sini bila berubah di Excel)
KKAL = {"kue_lapis": 389, "kue_lumpur": 291, "onde_onde": 336, "tempe_goreng": 350}
KOIN_MIN_PX = 200      # di bawah ini koin dianggap tidak terbaca

m = pd.read_csv(MANIFEST)
baris = []
for r in m.itertuples():
    a = np.asarray(Image.open(r.mask))
    koin_px = int((a == 1).sum())
    d_px = 2 * np.sqrt(koin_px / np.pi) if koin_px >= KOIN_MIN_PX else np.nan
    mm_px = DIAM_KOIN_MM / d_px
    row = {"image_id": r.image_id, "split": r.split, "koin_px": koin_px, "diameter_koin_px": round(d_px, 1)}
    for v, j in KELAS.items():
        px = int((a == v).sum())
        row[f"px_{j}"] = px
        row[f"mm2_{j}"] = round(px * mm_px ** 2, 1)
        row[f"rasio_koin_{j}"] = round(px / koin_px, 3) if koin_px else np.nan
        row[f"berat_{j}_g"] = getattr(r, f"berat_{j}_g")
    row["berat_total_g"] = r.berat_total_g
    row["kalori_total_kkal"] = r.kalori_total_kkal
    baris.append(row)

d = pd.DataFrame(baris)
d.to_csv(OUT, index=False)
print("Fitur disimpan:", OUT, f"({len(d)} baris)")

# ---- konsistensi koin ----
k = d.koin_px
print(f"\nKoin: luas {k.mean():.0f} px (std {k.std():.0f}, CV {k.std() / k.mean():.1%}) | "
      f"min {k.min()} | maks {k.max()} | diameter rata-rata {d.diameter_koin_px.mean():.1f} px")
print("Koin tak terbaca (<%d px): %d foto" % (KOIN_MIN_PX, d.diameter_koin_px.isna().sum()))
if k.std() / k.mean() > 0.10:
    print("   [!] Luas koin bervariasi >10%: jarak/sudut kamera tidak seragam. Skala per foto jadi penting.")
d = d.dropna(subset=["diameter_koin_px"])

# ---- baseline luas -> berat ----
def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p) / y) * 100)

print("\nBaseline berat = k x luas_mm2 (k dari train), MAPE %")
pred = {}
koef = {}
for j in KELAS.values():
    tr = d[(d.split == "train") & (d[f"berat_{j}_g"] > 0)]
    x, y = tr[f"mm2_{j}"].values, tr[f"berat_{j}_g"].values
    k_ = float((x * y).sum() / (x * x).sum())
    koef[j] = k_
    r_ = np.corrcoef(x, y)[0, 1]
    print(f"  {j:13s} k={k_:.4f} g/mm2 | r(train)={r_:.2f}", end="")
    for sp in ("valid", "testing"):
        te = d[(d.split == sp) & (d[f"berat_{j}_g"] > 0)]
        print(f" | MAPE {sp} {mape(te[f'berat_{j}_g'], k_ * te[f'mm2_{j}']):.1f}% (n={len(te)})", end="")
    print()

for j in KELAS.values():
    pred[j] = koef[j] * d[f"mm2_{j}"]
d["berat_prediksi_g"] = sum(pred.values())
d["kalori_prediksi_kkal"] = sum(pred[j] * KKAL[j] / 100 for j in KELAS.values())
print("\nTotal per foto (jumlah semua jenis):")
for sp in ("valid", "testing"):
    te = d[d.split == sp]
    print(f"  {sp:8s} MAPE berat {mape(te.berat_total_g, te.berat_prediksi_g):.1f}% | "
          f"MAPE kalori {mape(te.kalori_total_kkal, te.kalori_prediksi_kkal):.1f}% (n={len(te)})")