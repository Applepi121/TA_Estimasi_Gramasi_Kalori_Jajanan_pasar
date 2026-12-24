"""
cek_nama_ganda.py
Memeriksa export Roboflow setelah file diganti nama manual:
  1. nama dasar ganda (di dalam/antar split)
  2. pasangan foto <-> mask (hilang / yatim)
  3. foto dengan isi persis sama (duplikat murni, beda nama)
  4. prefix nama vs folder split (TR->train, VL->valid, TS->testing)
  5. kecocokan dengan label_regresi.csv (nomor hilang / lebih)
Pakai:  python scripts\cek_nama_ganda.py      (hanya library bawaan)
"""
import csv, re, hashlib
from pathlib import Path
from collections import defaultdict

BASE = Path(r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar")
ROBOFLOW = BASE / r"02_Dataset\06_Roboflow_Expert_Asli"
CSV_LABEL = BASE / r"02_Dataset\03_Label_Gramasi\label_regresi.csv"
SPLITS = {"train": "TR", "valid": "VL", "testing": "TS"}

def dasar(stem):
    """TR0001_jpg.rf.abc123 -> TR0001 ; TR0001 -> TR0001"""
    return re.sub(r"_jpg\.rf\.[0-9a-fA-F]+$", "", stem)

masalah = 0
def lapor(msg):
    global masalah
    masalah += 1
    print("  [!]", msg)

nama = defaultdict(list)     # nama dasar -> [(split, file)]
hashes = defaultdict(list)   # md5 isi foto -> [(split, file)]
jumlah = {}
for split, pre in SPLITS.items():
    d = ROBOFLOW / split
    jpgs = sorted(d.glob("*.jpg")) if d.exists() else []
    masks = {p.name for p in d.glob("*_mask.png")} if d.exists() else set()
    jumlah[split] = len(jpgs)
    pakai_mask = set()
    for p in jpgs:
        b = dasar(p.stem)
        nama[b].append((split, p.name))
        hashes[hashlib.md5(p.read_bytes()).hexdigest()].append((split, p.name))
        m = p.stem + "_mask.png"
        if m not in masks:
            lapor(f"foto tanpa mask: {split}/{p.name}")
        pakai_mask.add(m)
        if not b.startswith(pre):
            lapor(f"prefix tidak cocok folder: {split}/{p.name} (harusnya awalan {pre})")
    for m in sorted(masks - pakai_mask):
        lapor(f"mask tanpa foto: {split}/{m}")

print("Jumlah foto per split:", jumlah)

print("\n1. Nama dasar ganda")
n = 0
for b, v in sorted(nama.items()):
    if len(v) > 1:
        n += 1
        lapor(f"{b} dipakai {len(v)}x: {v}")
if n == 0:
    print("  OK, tidak ada nama ganda")

print("\n3. Foto berisi persis sama (duplikat murni)")
n = 0
for h, v in hashes.items():
    if len(v) > 1:
        n += 1
        lapor(f"isi sama: {v}")
if n == 0:
    print("  OK, tidak ada")

print("\n5. Kecocokan dengan label_regresi.csv")
if CSV_LABEL.exists():
    ids = {r["image_id"] for r in csv.DictReader(open(CSV_LABEL, encoding="utf-8"))}
    hilang = sorted(ids - set(nama))
    lebih = sorted(set(nama) - ids)
    print(f"  Di Excel/CSV: {len(ids)} | di Roboflow (nama unik): {len(nama)}")
    if hilang:
        lapor(f"ada di CSV, tidak ada di Roboflow ({len(hilang)}): {hilang}")
    if lebih:
        lapor(f"ada di Roboflow, tidak ada di CSV ({len(lebih)}): {lebih}")
    if not hilang and not lebih:
        print("  OK, daftar nama sama persis")
else:
    print("  (label_regresi.csv tidak ditemukan, dilewati)")

print("\n===== HASIL =====")
print("BERSIH, tidak ada masalah" if masalah == 0 else f"Ada {masalah} masalah, lihat tanda [!] di atas")
