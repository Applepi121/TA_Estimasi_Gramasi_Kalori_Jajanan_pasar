"""Dataset reader untuk segmentasi semantik (primer 6 kelas & sekunder Zhao 2 kelas)."""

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
ZHAO_CLASS_NAMES = ["background", "makanan"]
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


def _apply_or_tensor(
    image: Image.Image, mask: Image.Image, transform: Optional[Callable]
) -> tuple[torch.Tensor, torch.Tensor]:
    if transform is not None:
        return transform(image, mask)
    img_np = np.asarray(image, dtype=np.float32) / 255.0
    image_t = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
    mask_np = np.asarray(mask, dtype=np.int64)
    if mask_np.ndim == 3:
        mask_np = mask_np[..., 0]
    mask_t = torch.from_numpy(mask_np).contiguous()
    return image_t, mask_t


class JajananSegmentationDataset(Dataset):
    """Dataset primer yang membaca foto, mask 6 kelas, dan target gramasi/kalori."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        n_kelas: Optional[int] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.transform = transform

        df = pd.read_csv(self.manifest_path)
        df = df[df["split_final"] == split]
        if n_kelas is not None:
            df = df[df["n_kelas"] == n_kelas]
        if max_samples is not None:
            df = df.iloc[:max_samples]
        df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError(
                f"Tidak ada baris untuk split='{split}' (n_kelas={n_kelas}) di {self.manifest_path}"
            )
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, rel_path: str) -> Path:
        return self.root_dir / str(rel_path).replace("\\", "/")

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        with Image.open(self._resolve_path(row["foto"])) as img:
            image = img.convert("RGB")
        with Image.open(self._resolve_path(row["mask"])) as msk:
            mask = msk.copy()

        image_t, mask_t = _apply_or_tensor(image, mask, self.transform)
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


class ZhaoSegmentationDataset(Dataset):
    """Dataset sekunder Nutrition5k + pseudo-mask Zhao (2 kelas: 0=background, 1=makanan)."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.transform = transform

        self.rgb_dir = self.root_dir / "02_Dataset" / "07_Dataset_Sekunder" / "Nutrition5k_rgb"
        self.mask_dir = (
            self.root_dir / "02_Dataset" / "07_Dataset_Sekunder" / "segmentation-labels" / "_pseudo.png"
        )

        df = pd.read_csv(self.manifest_path)
        df = df[df["split"] == split]
        if max_samples is not None:
            df = df.iloc[:max_samples]
        df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError(f"Tidak ada baris untuk split='{split}' di {self.manifest_path}")
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        dish_id = str(self.df.iloc[idx]["dish_id"])
        rgb_path = self.rgb_dir / f"{dish_id}.png"
        mask_path = self.mask_dir / f"{dish_id}_pseudo.png"

        with Image.open(rgb_path) as img:
            image = img.convert("RGB")
        with Image.open(mask_path) as msk:
            arr = np.asarray(msk)
            fg = (arr.max(axis=-1) > 0) if arr.ndim == 3 else (arr > 0)
            mask = Image.fromarray(fg.astype(np.uint8), mode="L")

        image_t, mask_t = _apply_or_tensor(image, mask, self.transform)
        return {"image": image_t, "mask": mask_t, "meta": {"image_id": dish_id}}


class Nutrition5kRegressionDataset(Dataset):
    """Dataset sekunder Nutrition5k untuk pretraining regresi berat total (Bab 1.4 & Bab 2.1.5)."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.transform = transform
        self.rgb_dir = self.root_dir / "02_Dataset" / "07_Dataset_Sekunder" / "Nutrition5k_rgb"

        df = pd.read_csv(self.manifest_path)
        df = df[df["split"] == split]
        if max_samples is not None:
            df = df.iloc[:max_samples]
        df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError(f"Tidak ada baris untuk split='{split}' di {self.manifest_path}")
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        dish_id = str(row["dish_id"])
        rgb_path = self.rgb_dir / f"{dish_id}.png"

        with Image.open(rgb_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image_t = self.transform(image)
        else:
            img_np = np.asarray(image, dtype=np.float32) / 255.0
            image_t = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()

        target = torch.tensor([float(row["massa_g"])], dtype=torch.float32)
        return {
            "image": image_t,
            "target": target,
            "meta": {"dish_id": dish_id, "kalori_kkal": float(row["kalori_kkal"])},
        }


REGRESSION_TARGETS = [
    "berat_kue_lapis_g",
    "berat_kue_lumpur_g",
    "berat_onde_onde_g",
    "berat_tempe_goreng_g",
]


class JajananRegressionDataset(Dataset):
    """Dataset primer untuk regresi 4 berat jenis jajanan (Bab 2.1.5)."""

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        n_kelas: Optional[int] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.transform = transform

        df = pd.read_csv(self.manifest_path)
        df = df[df["split_final"] == split]
        if n_kelas is not None:
            df = df[df["n_kelas"] == n_kelas]
        if max_samples is not None:
            df = df.iloc[:max_samples]
        df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError(
                f"Tidak ada baris untuk split='{split}' (n_kelas={n_kelas}) di {self.manifest_path}"
            )
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, rel_path: str) -> Path:
        return self.root_dir / str(rel_path).replace("\\", "/")

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        with Image.open(self._resolve_path(row["foto"])) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image_t = self.transform(image)
        else:
            img_np = np.asarray(image, dtype=np.float32) / 255.0
            image_t = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()

        target = torch.tensor([float(row[c]) for c in REGRESSION_TARGETS], dtype=torch.float32)
        meta = {
            "image_id": str(row["image_id"]),
            "n_kelas": int(row["n_kelas"]),
            "berat_total_g": float(row["berat_total_g"]),
            "kalori_total_kkal": float(row["kalori_total_kkal"]),
        }
        return {"image": image_t, "target": target, "meta": meta}
