"""Dataset reader untuk segmentasi semantik 6 kelas dan label gramasi/kalori."""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = [
    "background",
    "koin",
    "kue_lapis",
    "kue_lumpur",
    "onde_onde",
    "tempe_goreng",
]
NUM_CLASSES = len(CLASS_NAMES)
KELAS_JAJANAN = {
    2: "kue_lapis",
    3: "kue_lumpur",
    4: "onde_onde",
    5: "tempe_goreng",
}
KKAL_PER_100G = {
    "kue_lapis": 389.0,
    "kue_lumpur": 291.0,
    "onde_onde": 336.0,
    "tempe_goreng": 350.0,
}


class JajananSegmentationDataset(Dataset):
    """Dataset PyTorch yang membaca foto, mask segmentasi, dan target gramasi/kalori."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.transform = transform

        df = pd.read_csv(self.manifest_path)
        df = df[df["split_final"] == split].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"Tidak ada baris untuk split='{split}' di {self.manifest_path}")
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, rel_path: str) -> Path:
        normalized = str(rel_path).replace("\\", "/")
        return self.root_dir / normalized

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image_path = self._resolve_path(row["foto"])
        mask_path = self._resolve_path(row["mask"])

        with Image.open(image_path) as img:
            image = img.convert("RGB")
        with Image.open(mask_path) as msk:
            mask = msk.copy()

        if self.transform is not None:
            image_t, mask_t = self.transform(image, mask)
        else:
            img_np = np.asarray(image, dtype=np.float32) / 255.0
            image_t = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
            mask_np = np.asarray(mask, dtype=np.int64)
            if mask_np.ndim == 3:
                mask_np = mask_np[..., 0]
            mask_t = torch.from_numpy(mask_np).contiguous()

        meta = {
            "image_id": str(row["image_id"]),
            "berat_kue_lapis_g": float(row["berat_kue_lapis_g"]),
            "berat_kue_lumpur_g": float(row["berat_kue_lumpur_g"]),
            "berat_onde_onde_g": float(row["berat_onde_onde_g"]),
            "berat_tempe_goreng_g": float(row["berat_tempe_goreng_g"]),
            "berat_total_g": float(row["berat_total_g"]),
            "kalori_total_kkal": float(row["kalori_total_kkal"]),
        }
        return {"image": image_t, "mask": mask_t, "meta": meta}
