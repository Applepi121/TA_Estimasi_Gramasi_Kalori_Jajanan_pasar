"""Definisi arsitektur UNet, ResNet34UNet, dan ResNetRegressor untuk segmentasi & regresi."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet101_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    resnet101,
    resnet34,
    resnet50,
)


class DoubleConv(nn.Module):
    """Dua lapis Conv2d -> BatchNorm2d -> ReLU dengan opsional Dropout2d."""

    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Downsampling MaxPool2d diikuti DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels, dropout_p=dropout_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    """Upsampling bilinear + skip connection concatenation + DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels, dropout_p=dropout_p)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Arsitektur U-Net 4-tahap untuk segmentasi 6 kelas (background, koin, 4 jajanan)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 6,
        base_channels: int = 32,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        c = base_channels
        self.inc = DoubleConv(in_channels, c)
        self.down1 = DownBlock(c, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.down3 = DownBlock(c * 4, c * 8, dropout_p=dropout_p)
        self.down4 = DownBlock(c * 8, c * 16, dropout_p=dropout_p)

        self.up1 = UpBlock(c * 16, c * 8, c * 8, dropout_p=dropout_p)
        self.up2 = UpBlock(c * 8, c * 4, c * 4)
        self.up3 = UpBlock(c * 4, c * 2, c * 2)
        self.up4 = UpBlock(c * 2, c, c)
        self.outc = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class ResNet34UNet(nn.Module):
    """U-Net dengan encoder ResNet34 pretrained ImageNet untuk pembedaan warna/tekstur lebih kuat."""

    def __init__(
        self,
        num_classes: int = 6,
        pretrained_encoder: bool = True,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained_encoder else None
        backbone = resnet34(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.enc1 = backbone.layer1
        self.enc2 = backbone.layer2
        self.enc3 = backbone.layer3
        self.enc4 = backbone.layer4

        self.up1 = UpBlock(512, 256, 256, dropout_p=dropout_p)
        self.up2 = UpBlock(256, 128, 128, dropout_p=dropout_p)
        self.up3 = UpBlock(128, 64, 64)
        self.up4 = UpBlock(64, 64, 64)
        self.final_conv = DoubleConv(64, 32)
        self.outc = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        x0 = self.stem(x)
        x1 = self.enc1(self.pool(x0))
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        d = self.up1(x4, x3)
        d = self.up2(d, x2)
        d = self.up3(d, x1)
        d = self.up4(d, x0)
        d = F.interpolate(d, size=input_size, mode="bilinear", align_corners=False)
        d = self.final_conv(d)
        return self.outc(d)


class ResNetRegressor(nn.Module):
    """Jaringan regresi terpisah berbasis ResNet-50/101 untuk estimasi berat (Bab 2.1.3 & 2.1.5)."""

    def __init__(
        self,
        backbone: str = "resnet50",
        num_outputs: int = 4,
        pretrained: bool = True,
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()
        if backbone == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            net = resnet50(weights=weights)
        elif backbone == "resnet101":
            weights = ResNet101_Weights.DEFAULT if pretrained else None
            net = resnet101(weights=weights)
        else:
            raise ValueError(f"Backbone regresi tidak didukung: {backbone} (pilih resnet50/resnet101)")

        in_features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)
