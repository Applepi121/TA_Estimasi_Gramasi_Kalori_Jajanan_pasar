r"""
inspeksi_dataset_sekunder.py
Memeriksa dataset sekunder (Zhao / Nutrition5k) tanpa mengubah apa pun.
Melaporkan: jenis file, ukuran gambar, mode gambar, nilai piksel mask, pasangan foto-mask,
isi tabel CSV, dan apakah nama foto bisa dikaitkan ke dish_id di tabel.

Pakai (path boleh lebih dari satu, folder dan/atau .csv):
  python scripts\inspeksi_dataset_sekunder.py "PATH_FOLDER_ZHAO" "PATH_TABEL.csv"
Butuh: pillow numpy
"""
import sys, csv, re, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_UKUR = 3000      # batas gambar yang dibaca ukurannya
MAX_MASK = 150       # batas mask yang dibaca nilai pikselnya
random.seed(0)

def norm_stem(stem):
    s = stem.lower()
    s = re.sub(r"[_\-\. ]?(mask|label|labels|seg|segmentation|gt|annot|annotation)s?$", "", s)
    return s

def periksa_folder(root):
    print("=" * 70)
    print("FOLDER:", root)
    files = [p for p in root.rglob("*") if p.is_file()]
    print("Total file:", len(files))
    ext = Counter(p.suffix.lower() for p in files)
    print("Jenis file:", dict(ext))
    sub = Counter(p.relative_to(root).parts[0] for p in files if len(p.relative_to(root).parts) > 1)
    if sub:
        print("Isi level-1 (subfolder: jumlah file):", dict(sub.most_common(15)))
    for e in ext:
        ex = [str(p.relative_to(root)) for p in files if p.suffix.lower() == e][:5]
        print(f"  contoh {e}: {ex}")

    imgs = [p for p in files if p.suffix.lower() in IMG_EXT]
    if not imgs:
        return
    sampel = imgs if len(imgs) <= MAX_UKUR else random.sample(imgs, MAX_UKUR)
    ukuran, mode = Counter(), Counter()
    for p in sampel:
        try:
            with Image.open(p) as im:
                ukuran[im.size] += 1
                mode[im.mode] += 1
        except Exception as e:
            print("  [!] gagal dibuka:", p.name, e)
    print(f"Ukuran gambar (dari {len(sampel)} file):", dict(ukuran.most_common(8)))
    print("Mode gambar:", dict(mode))

    # kandidat mask: PNG mode L/P, atau nama/folder mengandung kata mask-ish
    kata = re.compile(r"mask|label|seg|annot|gt", re.I)
    cand = [p for p in imgs if kata.search(str(p.relative_to(root)))]
    if not cand:
        cand = [p for p in imgs if p.suffix.lower() == ".png" and Image.open(p).mode in ("L", "P", "1")][:MAX_MASK]
    print("Kandidat mask:", len(cand))
    if cand:
        samp = cand if len(cand) <= MAX_MASK else random.sample(cand, MAX_MASK)
        nilai = Counter(); n_ok = 0
        for p in samp:
            a = np.array(Image.open(p))
            a = a[..., 0] if a.ndim == 3 else a
            for v in np.unique(a):
                nilai[int(v)] += 1
            n_ok += 1
        print(f"Nilai piksel mask (dari {n_ok} mask) -> jumlah mask yang memuatnya:",
              dict(sorted(nilai.items())[:20]))
        if set(nilai) <= {0, 1} or set(nilai) <= {0, 255}:
            print("  => tampak BINER (2 nilai): makanan vs background")
        # pasangan foto-mask
        candset = set(cand)
        foto = [p for p in imgs if p not in candset]
        ms = defaultdict(list)
        for p in cand:
            ms[norm_stem(p.stem)].append(p)
        pasang = sum(1 for p in foto if norm_stem(p.stem) in ms)
        print(f"Foto: {len(foto)} | foto yang punya mask berpasangan (cocok nama): {pasang}")

    # nama dish_id
    ids = {m.group(0) for p in imgs for m in [re.search(r"dish_\d+", str(p))] if m}
    print("dish_id terdeteksi di path gambar:", len(ids), list(sorted(ids))[:3])
    return ids

def periksa_csv(path, ids_foto):
    print("=" * 70)
    print("CSV:", path)
    baris = []
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=enc, newline="") as f:
                baris = list(csv.reader(f))
            break
        except Exception:
            continue
    print("Jumlah baris:", len(baris))
    pnj = Counter(len(r) for r in baris)
    print("Jumlah kolom per baris (variasi):", dict(pnj.most_common(5)))
    for r in baris[:3]:
        print("  ", [c[:25] for c in r[:10]], "..." if len(r) > 10 else "")
    kolom0 = [r[0] for r in baris if r]
    dish = {c for c in kolom0 if re.match(r"dish_\d+", c)}
    print("Baris dengan dish_id di kolom 1:", len(dish))
    if ids_foto and dish:
        irisan = ids_foto & dish
        print(f"Foto Zhao yang punya baris di tabel: {len(irisan)} dari {len(ids_foto)}")
        print(f"Baris tabel tanpa foto di folder: {len(dish - ids_foto)}")

args = [Path(a) for a in sys.argv[1:]]
if not args:
    print(__doc__); sys.exit(0)
ids_foto = set()
for a in args:
    if a.is_dir():
        r = periksa_folder(a)
        if r: ids_foto |= r
csv_list = []
for a in args:
    if a.is_file() and a.suffix.lower() == ".csv":
        csv_list.append(a)
    elif a.is_dir():
        csv_list += sorted(a.rglob("*.csv"))[:5]   # CSV di dalam folder (maks 5 per folder)
    elif not a.exists():
        print("[!] Path tidak ada:", a)
for c in csv_list:
    periksa_csv(c, ids_foto)