"""Inisialisasi model, fungsi loss, transfer bobot pretraining, optimizer, dan scheduler."""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.models import UNet


class SegmentationLoss(nn.Module):
    """Kombinasi CrossEntropyLoss dan soft multi-class DiceLoss."""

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


def _load_pretrained_backbone(model: nn.Module, path: Path, device: torch.device) -> None:
    """Memuat bobot dari checkpoint pretraining (mis. Zhao 2 kelas) dan melewati head outc jika beda ukuran."""
    state = torch.load(path, map_location=device, weights_only=True)
    src_dict = state["model_state_dict"] if "model_state_dict" in state else state
    dst_dict = model.state_dict()

    matched = {k: v for k, v in src_dict.items() if k in dst_dict and dst_dict[k].shape == v.shape}
    skipped = [k for k in src_dict if k not in matched]
    dst_dict.update(matched)
    model.load_state_dict(dst_dict)
    print(f"Loaded pretrained weights from {path}: {len(matched)} tensor dimuat, dilewati={skipped}")


def init_model(
    in_channels: int = 3,
    num_classes: int = 6,
    base_channels: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str | Path] = None,
    pretrained_path: Optional[str | Path] = None,
) -> dict:
    """Menginisialisasi UNet, criterion, optimizer, dan scheduler."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
    ).to(device)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model_state = state["model_state_dict"] if "model_state_dict" in state else state
        model.load_state_dict(model_state)
    elif pretrained_path is not None and Path(pretrained_path).exists():
        _load_pretrained_backbone(model, Path(pretrained_path), device)

    criterion = SegmentationLoss(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    return {
        "model": model,
        "criterion": criterion,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "device": device,
    }
