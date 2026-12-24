"""
buat_split_final.py
Memastikan satu potongan jajanan fisik hanya muncul di SATU split, tanpa mengubah/menghapus file foto.

Masalah: id_foto memuat awalan split (TR/VL/TS), tapi satu potongan bisa tertulis di foto dengan awalan
berbeda (mis. LAP009-A di foto VL dan TS) sehingga valid dan testing berbagi potongan yang sama (bocor).

Aturan:
  - potongan yang fotonya ada di >1 split dipindahkan ke split yang ditunjuk kolom 'keterangan'
    di data_sampel_fisik (Training/Validasi/Testing); bila tidak jelas, ke split dengan foto terbanyak
  - foto di split lain yang memuat potongan itu diberi split_final = "dibuang"
  - diulang sampai tidak ada potongan yang tersebar di >1 split

Masukan : Excel penimbangan, 04_Preprocessing\\primer_manifest.csv
Keluaran: 04_Preprocessing\\primer_manifest_final.csv   (kolom baru: split_final, potongan)

Pakai:  python scripts\\buat_split_final.py [path_excel]
"""
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path("02_Dataset") / "02_Data_Penimbangan"
MAN = Path("04_Preprocessing") / "primer_manifest.csv"
OUT = Path("04_Preprocessing") / "primer_manifest_final.csv"
NAMA = {"TR": "train", "VL": "valid", "TS": "testing"}
KET = {"training": "train", "validasi": "valid", "testing": "testing"}

xlsx = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(SRC_DIR.glob("*.xlsx"))[0]
fisik = pd.read_excel(xlsx, sheet_name="data_sampel_fisik").dropna(subset=["id_sampel"])
fisik["id"] = fisik.id_sampel.astype(str).str.strip().str.upper()
fisik = fisik.drop_duplicates("id").set_index("id")
ket = fisik["keterangan"].astype(str).str.strip().str.lower().map(KET)
jenis_fisik = fisik["jenis"].astype(str).str.strip()
berat_fisik = fisik["berat_g"]

komp = pd.read_excel(xlsx, sheet_name="komposisi_foto", usecols=[0, 1]).dropna(subset=["id_foto"])
komp["id_foto"] = komp.id_foto.astype(str).str.strip()
komp["id"] = komp.id_sampel.astype(str).str.split("+")
komp = komp.explode("id")
komp["id"] = komp["id"].str.strip().str.upper()

man = pd.read_csv(MAN)
man["split_final"] = man["split"]
foto_split = man.set_index("image_id")["split_final"].to_dict()
komp = komp[komp.id_foto.isin(foto_split)]

putaran = 0
while True:
    komp["sp"] = komp.id_foto.map(foto_split)
    aktif = komp[komp.sp != "dibuang"]
    tersebar = aktif.groupby("id").sp.agg(lambda x: sorted(set(x)))
    tersebar = tersebar[tersebar.apply(len) > 1]
    if tersebar.empty:
        break
    putaran += 1
    for pid, daftar in tersebar.items():
        tujuan = ket.get(pid)
        if tujuan not in daftar:
            tujuan = aktif[aktif.id == pid].sp.value_counts().idxmax()
        for fid in aktif[(aktif.id == pid) & (aktif.sp != tujuan)].id_foto.unique():
            foto_split[fid] = "dibuang"
        print(f"putaran {putaran}: {pid} tersebar di {daftar} -> dipertahankan di {tujuan}")

man["split_final"] = man.image_id.map(foto_split)
man["potongan"] = man.image_id.map(komp.groupby("id_foto").id.agg(lambda x: ";".join(sorted(set(x)))))
man.to_csv(OUT, index=False)

print("\nSplit sebelum :", man["split"].value_counts().to_dict())
print("Split final   :", man["split_final"].value_counts().to_dict())

# pemeriksaan akhir
komp["sp"] = komp.id_foto.map(foto_split)
cek = komp[komp.sp != "dibuang"].groupby("id").sp.nunique()
print("Potongan yang masih di >1 split:", int((cek > 1).sum()))

# cakupan berat per jenis di tiap split (setelah perbaikan)
akhir = komp[komp.sp != "dibuang"].drop_duplicates(["id", "sp"]).copy()
akhir["jenis"] = akhir.id.map(jenis_fisik)
akhir["berat"] = akhir.id.map(berat_fisik)
print("\nPotongan unik per jenis dan split (jumlah | rata-rata g | min-maks):")
for (j, sp), g in akhir.groupby(["jenis", "sp"]):
    print(f"  {j:14s} {sp:8s} {len(g):3d} | {g.berat.mean():5.1f} | {g.berat.min():.0f}-{g.berat.max():.0f}")
print("\nTersimpan:", OUT)