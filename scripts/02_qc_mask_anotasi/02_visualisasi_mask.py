
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Folder dataset
ROOT = Path(
    r"E:\TA_Estimasi_Gramasi_Kalori_Jajanan_pasar"
    r"\02_Dataset\06_Roboflow_Expert_Asli"
)

# Pilih split dan jumlah sampel
SPLIT = "train"
JUMLAH_SAMPEL = 5

# Pemetaan kelas
CLASS_NAMES = {
    0: "background",
    1: "koin",
    2: "kue_lapis",
    3: "kue_lumpur",
    4: "onde_onde",
    5: "tempe_goreng",
    6: "unlabeled"
}

# Cari gambar
folder = ROOT / SPLIT
images = sorted([
    p for p in folder.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    and not p.stem.endswith("_mask")
])

samples = images[:JUMLAH_SAMPEL]

if not samples:
    raise FileNotFoundError("Gambar tidak ditemukan.")

fig, axes = plt.subplots(
    len(samples), 3,
    figsize=(12, 4 * len(samples))
)

if len(samples) == 1:
    axes = np.expand_dims(axes, axis=0)

for i, image_path in enumerate(samples):
    mask_path = image_path.with_name(
        image_path.stem + "_mask.png"
    )

    if not mask_path.exists():
        print("Mask tidak ditemukan:", mask_path)
        continue

    image = Image.open(image_path).convert("RGB")
    mask = np.array(Image.open(mask_path))

    # Jika mask RGB, gunakan channel pertama
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Gambar Asli")

    axes[i, 1].imshow(mask, cmap="nipy_spectral", vmin=0, vmax=6)
    axes[i, 1].set_title("Ground Truth Mask")

    axes[i, 2].imshow(image)
    axes[i, 2].imshow(mask, cmap="nipy_spectral",
                      alpha=0.45, vmin=0, vmax=6)
    axes[i, 2].set_title("Overlay")

    for ax in axes[i]:
        ax.axis("off")

    print(f"\n{image_path.name}")
    print("Nilai piksel:", np.unique(mask))
    print("Kelas ditemukan:", [
        CLASS_NAMES.get(int(v), "unknown")
        for v in np.unique(mask)
    ])

plt.tight_layout()
plt.show()
