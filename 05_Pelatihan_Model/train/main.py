"""Entry point pelatihan dan evaluasi model segmentasi + estimasi gramasi/kalori."""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Pastikan folder 05_Pelatihan_Model berada di sys.path agar import paket lokal selalu konsisten
MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from data.data_reader import (  # noqa: E402
    CLASS_NAMES,
    KELAS_JAJANAN,
    KKAL_PER_100G,
    NUM_CLASSES,
    JajananSegmentationDataset,
)
from models.init_model import init_model  # noqa: E402
from train.data_loader import build_dataloaders  # noqa: E402

DIAM_KOIN_MM = 27.0
KOIN_MIN_PX = 200


def _mask_to_mm2(mask_np: np.ndarray) -> dict[str, float]:
    """Menghitung luas mm2 tiap kelas jajanan dari mask menggunakan skala koin Rp500."""
    koin_px = int((mask_np == 1).sum())
    if koin_px < KOIN_MIN_PX:
        return {}
    d_px = 2.0 * np.sqrt(koin_px / np.pi)
    mm_per_px = DIAM_KOIN_MM / d_px
    scale = mm_per_px ** 2
    return {name: float((mask_np == cid).sum() * scale) for cid, name in KELAS_JAJANAN.items()}


def fit_density_coefficients(train_dataset: JajananSegmentationDataset) -> dict[str, float]:
    """Menghitung koefisien berat = k * luas_mm2 dari mask ground-truth split train."""
    areas = {name: [] for name in KELAS_JAJANAN.values()}
    weights = {name: [] for name in KELAS_JAJANAN.values()}

    for idx in range(len(train_dataset)):
        sample = train_dataset[idx]
        mask_np = sample["mask"].cpu().numpy()
        mm2 = _mask_to_mm2(mask_np)
        if not mm2:
            continue
        meta = sample["meta"]
        for name in KELAS_JAJANAN.values():
            w = meta[f"berat_{name}_g"]
            if w > 0 and mm2[name] > 0:
                areas[name].append(mm2[name])
                weights[name].append(w)

    coef = {}
    for name in KELAS_JAJANAN.values():
        x = np.asarray(areas[name], dtype=np.float64)
        y = np.asarray(weights[name], dtype=np.float64)
        coef[name] = float((x * y).sum() / (x * x).sum()) if len(x) and (x * x).sum() > 0 else 0.0
    return coef


def _compute_segmentation_metrics(conf_mat: np.ndarray) -> dict:
    tp = np.diag(conf_mat).astype(np.float64)
    fp = conf_mat.sum(axis=0) - tp
    fn = conf_mat.sum(axis=1) - tp

    iou_denom = tp + fp + fn
    dice_denom = 2 * tp + fp + fn
    iou = np.divide(tp, iou_denom, out=np.full_like(tp, np.nan), where=iou_denom > 0)
    dice = np.divide(2 * tp, dice_denom, out=np.full_like(tp, np.nan), where=dice_denom > 0)
    pixel_acc = float(tp.sum() / max(conf_mat.sum(), 1))

    return {
        "pixel_acc": pixel_acc,
        "mIoU": float(np.nanmean(iou)),
        "mDice": float(np.nanmean(dice)),
        "per_class_iou": {
            CLASS_NAMES[i]: (None if np.isnan(iou[i]) else float(iou[i]))
            for i in range(len(CLASS_NAMES))
        },
    }


@torch.no_grad()
def run(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    density_coef: Optional[dict[str, float]] = None,
    num_classes: int = NUM_CLASSES,
) -> dict:
    """Menjalankan evaluasi segmentasi dan estimasi gramasi/kalori pada satu DataLoader."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    err_berat_total = []
    err_kalori_total = []
    koin_missing = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += float(loss.item())
        n_batches += 1

        preds = logits.argmax(dim=1).cpu().numpy()
        targets = masks.cpu().numpy()

        for pred, target in zip(preds, targets):
            valid = (target >= 0) & (target < num_classes)
            hist = np.bincount(
                num_classes * target[valid].astype(np.int64) + pred[valid].astype(np.int64),
                minlength=num_classes * num_classes,
            )
            conf_mat += hist.reshape(num_classes, num_classes)

        if density_coef is not None:
            meta = batch["meta"]
            for i, pred in enumerate(preds):
                mm2 = _mask_to_mm2(pred)
                if not mm2:
                    koin_missing += 1
                    continue
                pred_w_total = sum(density_coef[n] * mm2[n] for n in KELAS_JAJANAN.values())
                pred_c_total = sum(
                    density_coef[n] * mm2[n] * KKAL_PER_100G[n] / 100.0
                    for n in KELAS_JAJANAN.values()
                )
                true_w_total = float(meta["berat_total_g"][i])
                true_c_total = float(meta["kalori_total_kkal"][i])
                err_berat_total.append(pred_w_total - true_w_total)
                err_kalori_total.append(pred_c_total - true_c_total)

    metrics = _compute_segmentation_metrics(conf_mat)
    metrics["loss"] = total_loss / max(n_batches, 1)

    if density_coef is not None and err_berat_total:
        ew = np.asarray(err_berat_total, dtype=np.float64)
        ec = np.asarray(err_kalori_total, dtype=np.float64)
        metrics["berat_total_mae_g"] = float(np.mean(np.abs(ew)))
        metrics["berat_total_rmse_g"] = float(np.sqrt(np.mean(ew ** 2)))
        metrics["kalori_total_mae_kkal"] = float(np.mean(np.abs(ec)))
        metrics["kalori_total_rmse_kkal"] = float(np.sqrt(np.mean(ec ** 2)))
        metrics["koin_tidak_terdeteksi"] = koin_missing

    return metrics


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    """Melatih model satu epoch."""
    model.train()
    running_loss = 0.0
    use_amp = device.type == "cuda"

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item())

    return running_loss / max(len(loader), 1)


def parse_args(argv=None) -> argparse.Namespace:
    default_root = MODULE_ROOT.parent
    parser = argparse.ArgumentParser(description="Training & evaluasi U-Net Jajanan Pasar")
    parser.add_argument("--root", type=Path, default=default_root, help="Root folder proyek")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_root / "04_Preprocessing" / "primer_manifest_final.csv",
        help="Path ke primer_manifest_final.csv",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path checkpoint awal/eval")
    parser.add_argument("--eval-only", action="store_true", help="Hanya jalankan run() evaluasi")
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=MODULE_ROOT / "checkpoints",
        help="Direktori penyimpanan checkpoint terbaik",
    )
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    image_size = (args.image_height, args.image_width)

    loaders, datasets = build_dataloaders(
        root_dir=args.root,
        manifest_path=args.manifest,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    bundle = init_model(
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
        lr=args.lr,
        checkpoint_path=args.checkpoint,
    )
    model = bundle["model"]
    criterion = bundle["criterion"]
    optimizer = bundle["optimizer"]
    scheduler = bundle["scheduler"]
    device = bundle["device"]

    print(f"Device: {device} | Train={len(datasets['train'])}, Valid={len(datasets['valid'])}, Test={len(datasets['testing'])}")

    density_coef = fit_density_coefficients(
        JajananSegmentationDataset(args.manifest, args.root, split="train", transform=None)
    )
    print("Koefisien gramasi train (g/mm2):", {k: round(v, 5) for k, v in density_coef.items()})

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.save_dir / "best_unet_jajanan_pasar.pth"

    if not args.eval_only:
        best_miou = -1.0
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device, scaler)
            val_metrics = run(model, loaders["valid"], criterion, device, density_coef=density_coef)
            scheduler.step(val_metrics["mIoU"])

            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | val_mIoU={val_metrics['mIoU']:.4f} | "
                f"val_Dice={val_metrics['mDice']:.4f}"
            )
            if val_metrics["mIoU"] > best_miou:
                best_miou = val_metrics["mIoU"]
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_mIoU": best_miou}, best_ckpt)

        if best_ckpt.exists():
            state = torch.load(best_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state["model_state_dict"])

    eval_results = {
        "valid": run(model, loaders["valid"], criterion, device, density_coef=density_coef),
        "testing": run(model, loaders["testing"], criterion, device, density_coef=density_coef),
    }
    print("\nHasil evaluasi akhir:")
    print(json.dumps(eval_results, indent=2))

    runs_dir = MODULE_ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "eval_results.json").write_text(json.dumps(eval_results, indent=2), encoding="utf-8")
    return eval_results


if __name__ == "__main__":
    main()
