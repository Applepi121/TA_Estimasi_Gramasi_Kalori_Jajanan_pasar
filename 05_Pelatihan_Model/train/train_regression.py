"""Entry point pretraining (Nutrition5k) & fine-tuning/evaluasi regresi ResNet-50/101."""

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

from data.data_reader import KKAL_PER_100G  # noqa: E402
from models.init_model import init_regression_model  # noqa: E402
from train.data_loader import build_regression_dataloaders  # noqa: E402

JENIS_ORDER = ["kue_lapis", "kue_lumpur", "onde_onde", "tempe_goreng"]


def _mae_rmse(errors: np.ndarray) -> tuple[float, float]:
    return float(np.mean(np.abs(errors))), float(np.sqrt(np.mean(errors ** 2)))


@torch.no_grad()
def run(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    dataset_name: str = "primer",
) -> dict:
    """Mengevaluasi model regresi (MAE & RMSE berat per jenis, berat total, dan kalori TKPI)."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    preds_all = []
    targets_all = []
    kalori_true_all = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)
        total_loss += float(loss.item())
        n_batches += 1

        preds_np = np.maximum(outputs.cpu().numpy(), 0.0)
        targets_np = targets.cpu().numpy()
        preds_all.append(preds_np)
        targets_all.append(targets_np)

        if dataset_name == "primer":
            kalori_true_all.extend(float(v) for v in batch["meta"]["kalori_total_kkal"])

    preds_mat = np.concatenate(preds_all, axis=0)
    targets_mat = np.concatenate(targets_all, axis=0)

    metrics: dict = {"loss": total_loss / max(n_batches, 1)}

    if dataset_name == "nutrition5k":
        err = preds_mat[:, 0] - targets_mat[:, 0]
        mae, rmse = _mae_rmse(err)
        metrics["berat_total_mae_g"] = mae
        metrics["berat_total_rmse_g"] = rmse
        return metrics

    err_total = preds_mat.sum(axis=1) - targets_mat.sum(axis=1)
    w_mae, w_rmse = _mae_rmse(err_total)
    metrics["berat_total_mae_g"] = w_mae
    metrics["berat_total_rmse_g"] = w_rmse

    kkal_vec = np.array([KKAL_PER_100G[n] / 100.0 for n in JENIS_ORDER], dtype=np.float64)
    pred_cal = (preds_mat * kkal_vec).sum(axis=1)
    true_cal = np.asarray(kalori_true_all, dtype=np.float64)
    c_mae, c_rmse = _mae_rmse(pred_cal - true_cal)
    metrics["kalori_total_mae_kkal"] = c_mae
    metrics["kalori_total_rmse_kkal"] = c_rmse

    per_jenis_mae = {}
    per_jenis_rmse = {}
    for idx, name in enumerate(JENIS_ORDER):
        mask = targets_mat[:, idx] > 0
        if mask.any():
            j_mae, j_rmse = _mae_rmse(preds_mat[mask, idx] - targets_mat[mask, idx])
            per_jenis_mae[name] = round(j_mae, 2)
            per_jenis_rmse[name] = round(j_rmse, 2)
        else:
            per_jenis_mae[name] = None
            per_jenis_rmse[name] = None

    metrics["per_jenis_mae_g"] = per_jenis_mae
    metrics["per_jenis_rmse_g"] = per_jenis_rmse
    return metrics


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    """Melatih ResNetRegressor satu epoch."""
    model.train()
    running_loss = 0.0
    use_amp = device.type == "cuda"

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)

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
        description="Pretraining (Nutrition5k) & Fine-tuning/Evaluasi ResNetRegressor"
    )
    parser.add_argument("--dataset", choices=["primer", "nutrition5k"], default="primer")
    parser.add_argument("--backbone", choices=["resnet50", "resnet101"], default="resnet50")
    parser.add_argument("--loss", choices=["smooth_l1", "mse"], default="smooth_l1")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--no-pretrained-imagenet", action="store_true")
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--n-kelas", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--pretrained", type=Path, default=None, help="Checkpoint Nutrition5k untuk transfer")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=MODULE_ROOT / "checkpoints")
    parser.add_argument("--save-name", type=str, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.manifest is None:
        fname = "primer_manifest_final.csv" if args.dataset == "primer" else "pretrain_regresi.csv"
        args.manifest = args.root / "04_Preprocessing" / fname

    num_outputs = 4 if args.dataset == "primer" else 1
    image_size = (args.image_height, args.image_width)

    loaders, datasets = build_regression_dataloaders(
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

    bundle = init_regression_model(
        backbone=args.backbone,
        num_outputs=num_outputs,
        pretrained=not args.no_pretrained_imagenet,
        dropout_p=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        loss_name=args.loss,
        checkpoint_path=args.checkpoint,
        pretrained_path=args.pretrained,
    )
    model = bundle["model"]
    criterion = bundle["criterion"]
    optimizer = bundle["optimizer"]
    scheduler = bundle["scheduler"]
    device = bundle["device"]

    split_info = ", ".join(f"{k}={len(v)}" for k, v in datasets.items())
    print(f"Backbone={args.backbone} | Dataset={args.dataset} ({num_outputs} out) | Device={device} | {split_info}")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    default_name = (
        f"pretrained_n5k_{args.backbone}.pth"
        if args.dataset == "nutrition5k"
        else f"best_reg_{args.backbone}_primer.pth"
    )
    best_ckpt = args.save_dir / (args.save_name or default_name)

    if not args.eval_only:
        best_val_mae = float("inf")
        no_improve = 0
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device, scaler)
            val_metrics = run(model, loaders["valid"], criterion, device, dataset_name=args.dataset)
            val_mae = val_metrics["berat_total_mae_g"]
            scheduler.step(val_mae)

            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | val_berat_MAE={val_mae:.2f}g | "
                f"val_berat_RMSE={val_metrics['berat_total_rmse_g']:.2f}g"
            )
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                no_improve = 0
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict(), "val_berat_mae_g": best_val_mae},
                    best_ckpt,
                )
            else:
                if epoch >= args.min_epochs:
                    no_improve += 1
                    if args.patience > 0 and no_improve >= args.patience:
                        print(f"Early stopping di epoch {epoch} (best val_berat_MAE={best_val_mae:.2f}g)")
                        break

        if best_ckpt.exists():
            state = torch.load(best_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state["model_state_dict"])

    eval_results = {}
    for eval_split in ("valid", "testing"):
        if eval_split in loaders:
            eval_results[eval_split] = run(
                model, loaders[eval_split], criterion, device, dataset_name=args.dataset
            )

    print("\nHasil evaluasi regresi akhir:")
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
