"""Preprocessing, augmentasi, dan DataLoader yang membungkus data_reader."""

import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from data.data_reader import JajananSegmentationDataset, ZhaoSegmentationDataset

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
        self.color_jitter = ColorJitter(brightness=0.3, contrast=0.3, saturation=0.4, hue=0.25)

    def __call__(
        self, image: Image.Image, mask: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if image.size != (self.image_size[1], self.image_size[0]):
            image = TF.resize(image, list(self.image_size), interpolation=InterpolationMode.BILINEAR)
            mask = TF.resize(mask, list(self.image_size), interpolation=InterpolationMode.NEAREST)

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
            if random.random() < 0.7:
                image = self.color_jitter(image)
            if random.random() < 0.15:
                image = TF.rgb_to_grayscale(image, num_output_channels=3)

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
    dataset_name: str = "primer",
    image_size: Tuple[int, int] = (480, 640),
    batch_size: int = 8,
    num_workers: int = 2,
    n_kelas: Optional[int] = None,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> Tuple[dict[str, DataLoader], dict]:
    """Membangun dataset dan DataLoader untuk dataset 'primer' atau 'zhao'."""
    pin_memory = torch.cuda.is_available()
    splits = ("train", "valid", "testing") if dataset_name == "primer" else ("train", "valid")
    loaders = {}
    datasets = {}

    for split in splits:
        is_train = split == "train"
        transform = SegmentationTransform(image_size=image_size, is_train=is_train)
        max_samples = max_train_samples if is_train else max_eval_samples

        if dataset_name == "primer":
            ds = JajananSegmentationDataset(
                manifest_path=manifest_path,
                root_dir=root_dir,
                split=split,
                transform=transform,
                n_kelas=n_kelas,
                max_samples=max_samples,
            )
        elif dataset_name == "zhao":
            ds = ZhaoSegmentationDataset(
                manifest_path=manifest_path,
                root_dir=root_dir,
                split=split,
                transform=transform,
                max_samples=max_samples,
            )
        else:
            raise ValueError(f"dataset_name tidak dikenal: {dataset_name}")

        datasets[split] = ds
        loaders[split] = DataLoader(
            ds,
            batch_size=min(batch_size, len(ds)),
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

    return loaders, datasets
