"""
buat_label_regresi.py
Membaca template_data_penimbangan.xlsx (hanya sel INPUT: data_sampel_fisik, komposisi_foto kolom A-B,
referensi_tkpi), menghitung berat per jenis, berat total, dan kalori per foto di Python
(tidak bergantung pada rumus Excel), lalu menulis label_regresi.csv + laporan_masalah.txt.

Pakai:  python scripts\buat_label_regresi.py
Butuh:  pip install openpyxl   (Pillow + numpy hanya untuk cek mask, opsional)
"""
import csv, re, sys
from pathlib import Path
from collections import defaultdict, Counter
import openpyxl

BASE = Path(r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar")
XLSX = BASE / r"02_Dataset\02_Data_Penimbangan\template_data_penimbangan.xlsx"
ROBOFLOW = BASE / r"02_Dataset\06_Roboflow_Expert_Asli"
OUT_CSV = BASE / r"02_Dataset\03_Label_Gramasi\label_regresi.csv"
OUT_LOG = BASE / r"02_Dataset\03_Label_Gramasi\laporan_masalah.txt"
if len(sys.argv) > 1:
    XLSX = Path(sys.argv[1])

# nama di Excel -> nama kelas (sama dengan _classes.csv / referensi_tkpi)
JENIS_MAP = {"kue lumpur": "kue_lumpur", "lapis legit": "kue_lapis",
             "onde-onde": "onde_onde", "tempe goreng": "tempe_goreng"}
KELAS = ["kue_lapis", "kue_lumpur", "onde_onde", "tempe_goreng"]
PIX = {2: "kue_lapis", 3: "kue_lumpur", 4: "onde_onde", 5: "tempe_goreng"}  # nilai piksel mask
PREFIX = {"TR": "train", "VL": "valid", "TS": "testing"}
KET = {"training": "train", "validasi": "valid", "testing": "testing"}

# Koreksi typo ID di komposisi_foto. KONFIRMASI dulu, lalu perbaiki juga di Excel.
KOREKSI_ID = {"TMO009-A": "TMP009-A", "LAP0010-A": "LAP010-A", "LAP0010-C": "LAP010-C",
              "LAP11-A": "LAP011-A", "LAP12-A": "LAP012-A"}

log = []
def lapor(kategori, pesan):
    log.append((kategori, pesan))

wb = openpyxl.load_workbook(XLSX, data_only=False)

# ---- 1. sampel fisik
sampel = {}
for r in wb["data_sampel_fisik"].iter_rows(min_row=2, values_only=True):
    sid = (str(r[0]).strip().upper() if r[0] else "")
    if not sid:
        continue
    jenis = JENIS_MAP.get(str(r[1]).strip().lower())
    if jenis is None:
        lapor("JENIS", f"{sid}: jenis '{r[1]}' tidak dikenal"); continue
    rec = dict(jenis=jenis, berat=float(r[2]), ket=KET.get(str(r[5]).strip().lower()))
    if sid in sampel:
        if sampel[sid] != rec:
            lapor("DUPLIKAT_SAMPEL", f"{sid} muncul >1x dengan isi BERBEDA: {sampel[sid]} vs {rec}")
        else:
            lapor("DUPLIKAT_SAMPEL", f"{sid} baris ganda identik (dipakai sekali; hapus 1 baris di Excel)")
        continue
    sampel[sid] = rec

# ---- 2. TKPI
tkpi = {}
for r in wb["referensi_tkpi"].iter_rows(min_row=2, max_row=5, values_only=True):
    if r[0] and isinstance(r[1], (int, float)):
        tkpi[r[0]] = float(r[1])
for k in KELAS:
    if k not in tkpi:
        lapor("TKPI", f"kkal_per_100g untuk {k} belum terisi, kalori tidak dihitung")
kalori_ok = all(k in tkpi for k in KELAS)

# ---- 3. komposisi per foto
baris, dipakai = [], Counter()
ids_foto = Counter()
for r in wb["komposisi_foto"].iter_rows(min_row=2, values_only=True):
    foto = str(r[0]).strip().upper() if r[0] else ""
    if not foto:
        continue
    ids_foto[foto] += 1
    ids = [x.strip().upper() for x in str(r[1] or "").split("+") if x.strip()]
    berat = dict.fromkeys(KELAS, 0.0)
    ok = bool(ids)
    for i in ids:
        j = KOREKSI_ID.get(i, i)
        if j != i:
            lapor("TYPO_DIKOREKSI", f"{foto}: {i} -> {j}")
        if j not in sampel:
            lapor("ID_TIDAK_ADA", f"{foto}: id_sampel '{i}' tidak ada di data_sampel_fisik"); ok = False; continue
        dipakai[j] += 1
        berat[sampel[j]["jenis"]] += sampel[j]["berat"]
        pref = PREFIX.get(foto[:2])
        if sampel[j]["ket"] and pref != sampel[j]["ket"]:
            lapor("SPLIT_TIDAK_COCOK", f"{foto} ({pref}) memakai {j} yang ditandai '{sampel[j]['ket']}'")
    total = sum(berat.values())
    kal = sum(berat[k] * tkpi[k] / 100 for k in KELAS) if kalori_ok else ""
    baris.append(dict(image_id=foto, split=PREFIX.get(foto[:2], "?"), jumlah_item=len(ids),
                      **{f"berat_{k}_g": berat[k] for k in KELAS},
                      berat_total_g=total, kalori_total_kkal=(round(kal, 1) if kal != "" else ""),
                      id_sampel=" + ".join(KOREKSI_ID.get(i, i) for i in ids),
                      status="OK" if ok else "CEK"))
for f, n in ids_foto.items():
    if n > 1:
        lapor("FOTO_GANDA", f"{f} ada {n}x di komposisi_foto")
for s in sampel:
    if s not in dipakai:
        lapor("SAMPEL_TAK_TERPAKAI", f"{s} ada di data_sampel_fisik tapi tidak dipakai di foto mana pun")

# ---- 4. kebocoran split per objek (sampel yang muncul di >1 split foto)
sp = defaultdict(set)
for b in baris:
    for i in b["id_sampel"].split(" + "):
        if i:
            sp[i].add(b["split"])
for i, s in sp.items():
    if len(s) > 1:
        lapor("KEBOCORAN_SPLIT", f"{i} muncul di split {sorted(s)}")

# ---- 5. cocokkan dengan folder Roboflow + isi mask (opsional)
try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None
if ROBOFLOW.exists():
    ada = defaultdict(list)
    for split in ["train", "valid", "testing"]:
        for p in (ROBOFLOW / split).glob("*.jpg"):
            ada[re.sub(r"_jpg\.rf\.[0-9a-f]+$", "", p.stem)].append((split, p))
    excel_ids = {b["image_id"] for b in baris}
    for k in sorted(excel_ids - set(ada)):
        lapor("ROBOFLOW_HILANG", f"{k} ada di Excel tapi tidak ada di export Roboflow")
    for k in sorted(set(ada) - excel_ids):
        lapor("ROBOFLOW_LEBIH", f"{k} ada di Roboflow tapi tidak ada di Excel")
    for k, v in sorted(ada.items()):
        if len(v) > 1:
            lapor("NAMA_GANDA_ROBOFLOW", f"{k}: {len(v)} file berbeda memakai nama sama -> pilih yang benar")
    if np is not None:
        for b in baris:
            v = ada.get(b["image_id"])
            if not v or len(v) != 1:
                continue
            mp = v[0][1].with_name(v[0][1].stem + "_mask.png")
            if not mp.exists():
                continue
            arr = np.array(Image.open(mp))
            arr = arr[..., 0] if arr.ndim == 3 else arr
            di_mask = {PIX[int(x)] for x in np.unique(arr) if int(x) in PIX}
            di_excel = {k for k in KELAS if b[f"berat_{k}_g"] > 0}
            if di_mask != di_excel:
                lapor("MASK_VS_EXCEL", f"{b['image_id']}: mask={sorted(di_mask)} excel={sorted(di_excel)}")
else:
    lapor("INFO", f"Folder Roboflow tidak ditemukan: {ROBOFLOW}")

# ---- tulis keluaran
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(baris[0].keys()))
    w.writeheader(); w.writerows(baris)

ringkas = Counter(k for k, _ in log)
with open(OUT_LOG, "w", encoding="utf-8") as f:
    f.write("RINGKASAN\n")
    for k, n in sorted(ringkas.items()):
        f.write(f"  {k}: {n}\n")
    f.write("\nRINCIAN\n")
    for k, m in sorted(log):
        f.write(f"[{k}] {m}\n")

print(f"Foto di CSV: {len(baris)} | per split: {dict(Counter(b['split'] for b in baris))}")
print(f"Sampel fisik: {len(sampel)} | foto status CEK: {sum(b['status']=='CEK' for b in baris)}")
print("Ringkasan masalah:", dict(ringkas) or "bersih")
print("CSV   :", OUT_CSV)
print("Laporan:", OUT_LOG)