"""Inisialisasi model, class weights, fungsi loss, transfer bobot, optimizer, dan scheduler."""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.models import ResNet34UNet, ResNetRegressor, UNet


class SegmentationLoss(nn.Module):
    """Kombinasi CrossEntropyLoss (berbobot opsional) dan soft multi-class DiceLoss."""

    def __init__(
        self,
        num_classes: int = 6,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)

        probs = F.softmax(logits, dim=1)
        targets_oh = (
            F.one_hot(targets, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )
        dims = (0, 2, 3)
        intersection = (probs * targets_oh).sum(dim=dims)
        union = probs.sum(dim=dims) + targets_oh.sum(dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice_per_class.mean()

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def compute_class_weights(dataset, num_classes: int, max_weight: float = 2.5) -> torch.Tensor:
    """Menghitung bobot kelas 1/sqrt(frekuensi) yang dinormalisasi dari mask train."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for idx in range(len(dataset)):
        mask_np = dataset[idx]["mask"].cpu().numpy()
        vals, cnt = np.unique(mask_np, return_counts=True)
        for v, c in zip(vals, cnt):
            if 0 <= int(v) < num_classes:
                counts[int(v)] += float(c)

    freqs = counts / max(counts.sum(), 1.0)
    pos = freqs > 0
    weights = np.ones(num_classes, dtype=np.float64)
    if pos.any():
        raw = 1.0 / np.sqrt(freqs[pos])
        weights[pos] = np.clip(raw / raw.mean(), 0.4, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


def _load_pretrained_backbone(model: nn.Module, path: Path, device: torch.device) -> None:
    """Memuat bobot dari checkpoint pretraining dan melewati head outc jika beda jumlah kelas."""
    state = torch.load(path, map_location=device, weights_only=True)
    src_dict = state["model_state_dict"] if "model_state_dict" in state else state
    dst_dict = model.state_dict()

    matched = {k: v for k, v in src_dict.items() if k in dst_dict and dst_dict[k].shape == v.shape}
    skipped = [k for k in src_dict if k not in matched]
    dst_dict.update(matched)
    model.load_state_dict(dst_dict)
    print(f"Loaded pretrained weights from {path}: {len(matched)} tensor dimuat, dilewati={skipped}")


def init_model(
    arch: str = "unet",
    in_channels: int = 3,
    num_classes: int = 6,
    base_channels: int = 32,
    dropout_p: float = 0.1,
    pretrained_encoder: bool = True,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    class_weights: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str | Path] = None,
    pretrained_path: Optional[str | Path] = None,
) -> dict:
    """Menginisialisasi model (unet/resnet34_unet), criterion, optimizer, dan scheduler."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if arch == "unet":
        model: nn.Module = UNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            dropout_p=dropout_p,
        )
    elif arch == "resnet34_unet":
        model = ResNet34UNet(
            num_classes=num_classes,
            pretrained_encoder=pretrained_encoder,
            dropout_p=dropout_p,
        )
    else:
        raise ValueError(f"Arsitektur tidak dikenal: {arch}")

    model = model.to(device)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model_state = state["model_state_dict"] if "model_state_dict" in state else state
        model.load_state_dict(model_state)
    elif pretrained_path is not None and Path(pretrained_path).exists():
        _load_pretrained_backbone(model, Path(pretrained_path), device)

    cw = class_weights.to(device) if class_weights is not None else None
    criterion = SegmentationLoss(num_classes=num_classes, class_weights=cw).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=6
    )

    return {
        "model": model,
        "criterion": criterion,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "device": device,
    }


def init_regression_model(
    backbone: str = "resnet50",
    num_outputs: int = 4,
    pretrained: bool = True,
    dropout_p: float = 0.2,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    loss_name: str = "smooth_l1",
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str | Path] = None,
    pretrained_path: Optional[str | Path] = None,
) -> dict:
    """Menginisialisasi ResNetRegressor (50/101), loss regresi, optimizer, dan scheduler."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ResNetRegressor(
        backbone=backbone,
        num_outputs=num_outputs,
        pretrained=pretrained,
        dropout_p=dropout_p,
    ).to(device)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model_state = state["model_state_dict"] if "model_state_dict" in state else state
        model.load_state_dict(model_state)
    elif pretrained_path is not None and Path(pretrained_path).exists():
        _load_pretrained_backbone(model, Path(pretrained_path), device)

    if loss_name == "smooth_l1":
        criterion: nn.Module = nn.SmoothL1Loss(beta=5.0)
    elif loss_name == "mse":
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Loss regresi tidak dikenal: {loss_name}")
    criterion = criterion.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    return {
        "model": model,
        "criterion": criterion,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "device": device,
    }
