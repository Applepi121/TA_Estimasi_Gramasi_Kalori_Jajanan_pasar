
from pathlib import Path
from PIL import Image
import numpy as np
from collections import Counter

ROOT = Path(
    r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar"
    r"\02_Dataset\06_Roboflow_Expert_Asli"
)

SPLITS = ["train", "valid"]

CLASS_NAMES = {
    0: "background",
    1: "koin",
    2: "kue_lapis",
    3: "kue_lumpur",
    4: "onde_onde",
    5: "tempe_goreng",
    6: "unlabeled"
}

for split in SPLITS:
    folder = ROOT / split
    pixel_counts = Counter()
    image_counts = Counter()

    masks = list(folder.rglob("*_mask.png"))

    print(f"\n{'='*50}")
    print(f"PEMERIKSAAN SPLIT: {split.upper()}")
    print(f"Jumlah mask: {len(masks)}")
    print("="*50)

    for mask_path in masks:
        mask = np.array(Image.open(mask_path))

        if mask.ndim == 3:
            mask = mask[:, :, 0]

        values, counts = np.unique(
            mask, return_counts=True
        )

        for value, count in zip(values, counts):
            pixel_counts[int(value)] += int(count)
            image_counts[int(value)] += 1

    print("\nDISTRIBUSI KELAS:")

    for value, name in CLASS_NAMES.items():
        print(
            f"{name:15} | "
            f"Jumlah mask: {image_counts[value]:3} | "
            f"Jumlah piksel: {pixel_counts[value]:,}"
        )

    unknown = set(pixel_counts.keys()) - set(CLASS_NAMES.keys())

    if unknown:
        print("\nPERINGATAN! Nilai piksel tidak dikenal:", unknown)
    else:
        print("\nTidak ditemukan nilai piksel di luar pemetaan kelas.")
