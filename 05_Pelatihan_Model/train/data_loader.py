"""Preprocessing, augmentasi, dan DataLoader yang membungkus data_reader."""

import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from data.data_reader import JajananSegmentationDataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SegmentationTransform:
    """Preprocessing (resize + normalisasi) dan augmentasi sinkron untuk foto & mask."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (480, 640),
        is_train: bool = True,
    ) -> None:
        self.image_size = image_size
        self.is_train = is_train
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03)

    def __call__(
        self, image: Image.Image, mask: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Resize ke ukuran seragam (mask wajib NEAREST agar indeks kelas 0..5 tetap bulat)
        if image.size != (self.image_size[1], self.image_size[0]):
            image = TF.resize(image, list(self.image_size), interpolation=InterpolationMode.BILINEAR)
            mask = TF.resize(mask, list(self.image_size), interpolation=InterpolationMode.NEAREST)

        # 2. Augmentasi hanya pada split train
        if self.is_train:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.2:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            if random.random() < 0.5:
                angle = random.uniform(-15.0, 15.0)
                scale = random.uniform(0.9, 1.1)
                image = TF.affine(
                    image,
                    angle=angle,
                    translate=[0, 0],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                )
                mask = TF.affine(
                    mask,
                    angle=angle,
                    translate=[0, 0],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.NEAREST,
                    fill=0,
                )
            if random.random() < 0.5:
                image = self.color_jitter(image)

        # 3. Konversi ke Tensor + normalisasi ImageNet
        image_t = TF.to_tensor(image)
        image_t = TF.normalize(image_t, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        mask_np = np.asarray(mask, dtype=np.int64)
        if mask_np.ndim == 3:
            mask_np = mask_np[..., 0]
        mask_t = torch.from_numpy(mask_np).contiguous()
        return image_t, mask_t


def build_dataloaders(
    root_dir: str | Path,
    manifest_path: str | Path,
    image_size: Tuple[int, int] = (480, 640),
    batch_size: int = 8,
    num_workers: int = 2,
) -> Tuple[dict[str, DataLoader], dict[str, JajananSegmentationDataset]]:
    """Membangun dataset dan DataLoader untuk train, valid, dan testing."""
    pin_memory = torch.cuda.is_available()
    loaders = {}
    datasets = {}

    for split in ("train", "valid", "testing"):
        is_train = split == "train"
        transform = SegmentationTransform(image_size=image_size, is_train=is_train)
        ds = JajananSegmentationDataset(
            manifest_path=manifest_path,
            root_dir=root_dir,
            split=split,
            transform=transform,
        )
        datasets[split] = ds
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

    return loaders, datasets
