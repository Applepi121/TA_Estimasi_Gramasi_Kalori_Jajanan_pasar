"""Entry point pretraining (Zhao) dan fine-tuning/evaluasi (dataset primer)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from data.data_reader import (  # noqa: E402
    CLASS_NAMES,
    KELAS_JAJANAN,
    KKAL_PER_100G,
    ZHAO_CLASS_NAMES,
    JajananSegmentationDataset,
)
from models.init_model import compute_class_weights, init_model  # noqa: E402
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


def _compute_segmentation_metrics(conf_mat: np.ndarray, class_names: list[str]) -> dict:
    tp = np.diag(conf_mat).astype(np.float64)
    fp = conf_mat.sum(axis=0) - tp
    fn = conf_mat.sum(axis=1) - tp

    iou_denom = tp + fp + fn
    dice_denom = 2 * tp + fp + fn
    iou = np.divide(tp, iou_denom, out=np.full_like(tp, np.nan), where=iou_denom > 0)
    dice = np.divide(2 * tp, dice_denom, out=np.full_like(tp, np.nan), where=dice_denom > 0)
    pixel_acc = float(tp.sum() / max(conf_mat.sum(), 1))

    row_sums = conf_mat.sum(axis=1, keepdims=True).astype(np.float64)
    conf_pct = np.divide(
        conf_mat * 100.0, row_sums, out=np.zeros_like(conf_mat, dtype=np.float64), where=row_sums > 0
    )

    return {
        "pixel_acc": pixel_acc,
        "mIoU": float(np.nanmean(iou)),
        "mDice": float(np.nanmean(dice)),
        "per_class_iou": {
            class_names[i]: (None if np.isnan(iou[i]) else float(iou[i]))
            for i in range(len(class_names))
        },
        "confusion_matrix_pct": {
            class_names[r]: {class_names[c]: round(float(conf_pct[r, c]), 2) for c in range(len(class_names))}
            for r in range(len(class_names))
        },
    }


@torch.no_grad()
def run(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    density_coef: Optional[dict[str, float]] = None,
    class_names: list[str] = CLASS_NAMES,
) -> dict:
    """Menjalankan evaluasi segmentasi (termasuk confusion matrix) dan estimasi gramasi/kalori."""
    num_classes = len(class_names)
    model.eval()
    total_loss = 0.0
    n_batches = 0
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    err_berat_total = []
    err_kalori_total = []
    err_per_jenis: dict[str, list[float]] = {n: [] for n in KELAS_JAJANAN.values()}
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
                pred_w = {n: density_coef[n] * mm2[n] for n in KELAS_JAJANAN.values()}
                pred_w_total = sum(pred_w.values())
                pred_c_total = sum(
                    pred_w[n] * KKAL_PER_100G[n] / 100.0 for n in KELAS_JAJANAN.values()
                )
                err_berat_total.append(pred_w_total - float(meta["berat_total_g"][i]))
                err_kalori_total.append(pred_c_total - float(meta["kalori_total_kkal"][i]))
                for n in KELAS_JAJANAN.values():
                    true_w_j = float(meta[f"berat_{n}_g"][i])
                    if true_w_j > 0:
                        err_per_jenis[n].append(pred_w[n] - true_w_j)

    metrics = _compute_segmentation_metrics(conf_mat, class_names=class_names)
    metrics["loss"] = total_loss / max(n_batches, 1)

    if density_coef is not None:
        metrics["koin_tidak_terdeteksi"] = koin_missing
        if err_berat_total:
            ew = np.asarray(err_berat_total, dtype=np.float64)
            ec = np.asarray(err_kalori_total, dtype=np.float64)
            metrics["berat_total_mae_g"] = float(np.mean(np.abs(ew)))
            metrics["berat_total_rmse_g"] = float(np.sqrt(np.mean(ew ** 2)))
            metrics["kalori_total_mae_kkal"] = float(np.mean(np.abs(ec)))
            metrics["kalori_total_rmse_kkal"] = float(np.sqrt(np.mean(ec ** 2)))
            metrics["per_jenis_mae_g"] = {
                n: (round(float(np.mean(np.abs(errs))), 2) if errs else None)
                for n, errs in err_per_jenis.items()
            }
            metrics["per_jenis_rmse_g"] = {
                n: (round(float(np.sqrt(np.mean(np.asarray(errs, dtype=np.float64) ** 2))), 2) if errs else None)
                for n, errs in err_per_jenis.items()
            }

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
    parser = argparse.ArgumentParser(
        description="Pretraining (Zhao) & Fine-tuning/Evaluasi U-Net Jajanan Pasar"
    )
    parser.add_argument("--dataset", choices=["primer", "zhao"], default="primer")
    parser.add_argument("--arch", choices=["unet", "resnet34_unet"], default="unet")
    parser.add_argument("--root", type=Path, default=default_root, help="Root folder proyek")
    parser.add_argument("--manifest", type=Path, default=None, help="Path manifest CSV opsional")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (0=mati)")
    parser.add_argument("--min-epochs", type=int, default=10, help="Epoch minimal sebelum early stopping aktif")
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--no-pretrained-encoder", action="store_true")
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--n-kelas", type=int, default=None, help="Filter jumlah kelas primer (mis. 1)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Batasi sampel train")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Batasi sampel valid/test")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint sama-kelas untuk lanjut/eval")
    parser.add_argument("--pretrained", type=Path, default=None, help="Checkpoint pretraining Zhao untuk transfer")
    parser.add_argument("--eval-only", action="store_true", help="Hanya jalankan run() evaluasi")
    parser.add_argument("--save-dir", type=Path, default=MODULE_ROOT / "checkpoints")
    parser.add_argument("--save-name", type=str, default=None, help="Nama file checkpoint terbaik")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.manifest is None:
        fname = "primer_manifest_final.csv" if args.dataset == "primer" else "pretrain_zhao_split.csv"
        args.manifest = args.root / "04_Preprocessing" / fname

    class_names = CLASS_NAMES if args.dataset == "primer" else ZHAO_CLASS_NAMES
    num_classes = len(class_names)
    image_size = (args.image_height, args.image_width)

    loaders, datasets = build_dataloaders(
        root_dir=args.root,
        manifest_path=args.manifest,
        dataset_name=args.dataset,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        n_kelas=args.n_kelas,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )

    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(datasets["train"], num_classes=num_classes)
        print("Class weights:", [round(float(w), 3) for w in class_weights])

    bundle = init_model(
        arch=args.arch,
        num_classes=num_classes,
        base_channels=args.base_channels,
        dropout_p=args.dropout,
        pretrained_encoder=not args.no_pretrained_encoder,
        lr=args.lr,
        weight_decay=args.weight_decay,
        class_weights=class_weights,
        checkpoint_path=args.checkpoint,
        pretrained_path=args.pretrained,
    )
    model = bundle["model"]
    criterion = bundle["criterion"]
    optimizer = bundle["optimizer"]
    scheduler = bundle["scheduler"]
    device = bundle["device"]

    split_info = ", ".join(f"{k}={len(v)}" for k, v in datasets.items())
    print(f"Arch={args.arch} | Dataset={args.dataset} ({num_classes} kelas) | Device={device} | {split_info}")

    density_coef = None
    if args.dataset == "primer":
        density_coef = fit_density_coefficients(
            JajananSegmentationDataset(
                args.manifest,
                args.root,
                split="train",
                transform=None,
                n_kelas=args.n_kelas,
                max_samples=args.max_train_samples,
            )
        )
        print("Koefisien gramasi train (g/mm2):", {k: round(v, 5) for k, v in density_coef.items()})

    args.save_dir.mkdir(parents=True, exist_ok=True)
    default_name = f"pretrained_zhao_{args.arch}.pth" if args.dataset == "zhao" else f"best_{args.arch}_jajanan_pasar.pth"
    best_ckpt = args.save_dir / (args.save_name or default_name)

    if not args.eval_only:
        best_miou = -1.0
        no_improve = 0
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device, scaler)
            val_metrics = run(
                model,
                loaders["valid"],
                criterion,
                device,
                density_coef=density_coef,
                class_names=class_names,
            )
            scheduler.step(val_metrics["mIoU"])

            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | val_mIoU={val_metrics['mIoU']:.4f} | "
                f"val_Dice={val_metrics['mDice']:.4f}"
            )
            if val_metrics["mIoU"] > best_miou:
                best_miou = val_metrics["mIoU"]
                no_improve = 0
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict(), "val_mIoU": best_miou},
                    best_ckpt,
                )
            else:
                if epoch >= args.min_epochs:
                    no_improve += 1
                    if args.patience > 0 and no_improve >= args.patience:
                        print(f"Early stopping di epoch {epoch} (best val_mIoU={best_miou:.4f})")
                        break

        if best_ckpt.exists():
            state = torch.load(best_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state["model_state_dict"])

    eval_results = {}
    for eval_split in ("valid", "testing"):
        if eval_split in loaders:
            eval_results[eval_split] = run(
                model,
                loaders[eval_split],
                criterion,
                device,
                density_coef=density_coef,
                class_names=class_names,
            )

    print("\nHasil evaluasi akhir:")
    print(json.dumps(eval_results, indent=2))

    runs_dir = MODULE_ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_tag = Path(args.save_name or default_name).stem
    (runs_dir / f"eval_{out_tag}.json").write_text(
        json.dumps(eval_results, indent=2), encoding="utf-8"
    )
    return eval_results


if __name__ == "__main__":
    main()
