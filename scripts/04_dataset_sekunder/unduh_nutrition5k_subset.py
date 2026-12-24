r"""
unduh_nutrition5k_subset.py
Mengunduh HANYA foto RGB tampak atas Nutrition5k untuk dish_id yang punya mask Zhao.
(Tidak mengunduh video, depth, atau tarball 181 GB.)

Cara kerja:
  1. Cari dish_id dari nama file/folder di folder mask Zhao.
  2. Unduh imagery/realsense_overhead/<dish_id>/rgb.png ke folder keluaran sebagai <dish_id>.png
  3. File yang sudah ada dilewati (aman diulang bila koneksi putus).

Pakai:
  pip install gcsfs
  python scripts\unduh_nutrition5k_subset.py --masks "02_Dataset\07_Dataset_Sekunder\segmentation-labels" ^
         --out "02_Dataset\07_Dataset_Sekunder\Nutrition5k_rgb" --dry-run
  (tanpa --dry-run untuk benar-benar mengunduh; --limit 50 untuk uji coba kecil)
Bisa juga dijalankan di Google Colab dengan --out menunjuk ke Google Drive.
"""
import argparse, os, re, sys
from pathlib import Path

BUCKET = "nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead"

ap = argparse.ArgumentParser()
ap.add_argument("--masks", required=True, help="folder mask Zhao (dish_id dibaca dari nama file/folder)")
ap.add_argument("--out", required=True, help="folder tujuan foto RGB")
ap.add_argument("--limit", type=int, default=0, help="batasi jumlah dish (0 = semua)")
ap.add_argument("--dry-run", action="store_true", help="hanya hitung dish_id, tidak mengunduh")
a = ap.parse_args()

# 1. kumpulkan dish_id
ids = set()
paths = [p for p in Path(a.masks).rglob("*") if p.is_file()]
for p in paths:
    ids.update(re.findall(r"dish_\d+", str(p.relative_to(a.masks))))
if not ids:   # cadangan: nama hanya berupa angka 10 digit
    for p in paths:
        ids.update("dish_" + x for x in re.findall(r"(?<!\d)\d{10}(?!\d)", p.stem))
ids = sorted(ids)
print(f"File di folder mask: {len(paths)} | dish_id unik terdeteksi: {len(ids)}")
print("Contoh:", ids[:5])
if not ids:
    print("Tidak ada dish_id terbaca. Kirim contoh nama file mask ke asisten."); sys.exit(1)
if a.limit:
    ids = ids[: a.limit]
if a.dry_run:
    print("Dry-run selesai, tidak ada yang diunduh."); sys.exit(0)

# 2. unduh
try:
    import gcsfs
except ImportError:
    print("Jalankan dulu: pip install gcsfs"); sys.exit(1)
fs = gcsfs.GCSFileSystem(token="anon")      # bucket publik, tanpa akun
from PIL import Image

def png_utuh(path):
    """True bila PNG bisa dibaca penuh (mendeteksi berkas terpotong)."""
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False

def ambil(remote, tujuan):
    tmp = tujuan.with_suffix(".tmp")
    fs.get(remote, str(tmp))
    os.replace(tmp, tujuan)          # baru dipakai setelah unduhan selesai

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ok = lewat = rusak = 0; hilang = []
for n, d in enumerate(ids, 1):
    tujuan = out / f"{d}.png"
    if tujuan.exists() and tujuan.stat().st_size > 0:
        if png_utuh(tujuan):
            lewat += 1; continue
        rusak += 1; tujuan.unlink()          # berkas terpotong -> unduh ulang
    try:
        ambil(f"{BUCKET}/{d}/rgb.png", tujuan)
        ok += 1
    except FileNotFoundError:
        # cadangan: cari berkas bernama rgb* di folder dish
        try:
            cand = [f for f in fs.ls(f"{BUCKET}/{d}") if Path(f).name.lower().startswith("rgb")]
            if cand:
                ambil(cand[0], tujuan); ok += 1
            else:
                hilang.append(d)
        except Exception:
            hilang.append(d)
    except Exception as e:
        print(f"[!] {d}: {e}"); hilang.append(d)
    if n % 100 == 0:
        print(f"  {n}/{len(ids)} diproses | terunduh {ok} | dilewati {lewat} | diperbaiki {rusak} | hilang {len(hilang)}")

(out / "dish_tidak_ditemukan.txt").write_text("\n".join(hilang), encoding="utf-8")
print(f"\nSelesai. Terunduh baru: {ok} | sudah ada & utuh: {lewat} | terpotong lalu diunduh ulang: {rusak} | tidak ditemukan: {len(hilang)}")
print("Daftar yang tidak ditemukan:", out / "dish_tidak_ditemukan.txt")