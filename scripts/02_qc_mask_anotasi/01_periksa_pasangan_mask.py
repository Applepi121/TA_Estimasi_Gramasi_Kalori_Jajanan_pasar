
from pathlib import Path
from PIL import Image
import csv

# Lokasi folder ekspor Roboflow
BASE_DIR = Path(
    r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar\02_Dataset\06_Roboflow_Expert_Asli"
)

# Folder yang akan diperiksa
SPLITS = ["train", "valid"]

# Akhiran nama file mask
MASK_SUFFIX = "_mask"

# Format gambar yang diperiksa
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

all_results = []

for split in SPLITS:

    folder = BASE_DIR / split

    print("\n" + "=" * 55)
    print(f"PEMERIKSAAN DATASET: {split.upper()}")
    print("=" * 55)

    if not folder.exists():
        print(f"[!] Folder tidak ditemukan: {folder}")
        continue

    # Ambil seluruh file gambar
    files = [
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    # Pisahkan gambar asli dan mask
    mask_files = [
        p for p in files
        if p.stem.endswith(MASK_SUFFIX)
    ]

    image_files = [
        p for p in files
        if not p.stem.endswith(MASK_SUFFIX)
    ]

    # Indeks gambar dan mask berdasarkan folder serta nama
    image_index = {
        (p.parent, p.stem): p
        for p in image_files
    }

    mask_index = {
        (p.parent, p.stem[:-len(MASK_SUFFIX)]): p
        for p in mask_files
    }

    print("Jumlah gambar asli :", len(image_files))
    print("Jumlah mask        :", len(mask_files))

    paired_count = 0
    missing_image_count = 0
    missing_mask_count = 0
    different_size_count = 0

    # Periksa setiap gambar
    for image_path in image_files:

        key = (image_path.parent, image_path.stem)
        mask_path = mask_index.get(key)

        if mask_path is None:
            missing_mask_count += 1

            all_results.append([
                split,
                image_path.name,
                "",
                "MASK TIDAK DITEMUKAN",
                "",
                "",
                ""
            ])

            print("\n[!] Mask tidak ditemukan:", image_path.name)
            continue

        paired_count += 1

        # Baca ukuran gambar
        with Image.open(image_path) as img:
            image_size = img.size

        # Baca ukuran mask
        with Image.open(mask_path) as mask:
            mask_size = mask.size
            mask_mode = mask.mode

        if image_size == mask_size:
            status = "SESUAI"
        else:
            status = "UKURAN BERBEDA"
            different_size_count += 1

        print("\nGambar :", image_path.name)
        print("Mask   :", mask_path.name)
        print("Ukuran gambar:", image_size)
        print("Ukuran mask  :", mask_size)
        print("Mode mask    :", mask_mode)
        print("Status       :", status)

        all_results.append([
            split,
            image_path.name,
            mask_path.name,
            status,
            str(image_size),
            str(mask_size),
            mask_mode
        ])

    # Periksa mask tanpa gambar
    for mask_path in mask_files:

        original_stem = mask_path.stem[:-len(MASK_SUFFIX)]
        key = (mask_path.parent, original_stem)

        if key not in image_index:
            missing_image_count += 1

            all_results.append([
                split,
                "",
                mask_path.name,
                "GAMBAR TIDAK DITEMUKAN",
                "",
                "",
                ""
            ])

            print("\n[!] Gambar tidak ditemukan:", mask_path.name)

    # Ringkasan setiap folder
    print("\n--- RINGKASAN", split.upper(), "---")
    print("Jumlah gambar        :", len(image_files))
    print("Jumlah mask          :", len(mask_files))
    print("Pasangan ditemukan   :", paired_count)
    print("Mask tidak ditemukan :", missing_mask_count)
    print("Gambar tidak ditemukan:", missing_image_count)
    print("Ukuran berbeda       :", different_size_count)

# Simpan laporan gabungan
report_path = BASE_DIR / "laporan_pemeriksaan_train_val.csv"

with open(report_path, "w", newline="", encoding="utf-8-sig") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Folder",
        "Nama Gambar",
        "Nama Mask",
        "Status",
        "Ukuran Gambar",
        "Ukuran Mask",
        "Mode Mask"
    ])

    writer.writerows(all_results)

print("\n" + "=" * 55)
print("PEMERIKSAAN SELESAI")
print("=" * 55)
print("Laporan tersimpan di:")
print(report_path)
