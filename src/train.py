"""Training and evaluation pipeline for VanaDrishti wildlife classifiers."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.config import get_project_root, get_species_display_map, load_config, resolve_project_path
from src.dataset import (
    WildlifeDataset,
    build_splits,
    compute_class_weights,
    get_eval_transforms,
    get_train_transforms,
)
from src.utils import count_parameters, ensure_dir, get_device, get_file_size_mb, get_logger, set_seed

logger = get_logger("vanadrishti.train")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze the feature backbone while keeping classifier head trainable."""
    for param in model.parameters():
        param.requires_grad = trainable

    if not trainable:
        head = model.get_classifier() if hasattr(model, "get_classifier") else None
        if isinstance(head, nn.Module):
            for param in head.parameters():
                param.requires_grad = True
        else:
            # Fallback by common classifier attribute names
            for name, param in model.named_parameters():
                if any(k in name for k in ("fc.", "classifier.", "head.fc.", "head.norm.")):
                    param.requires_grad = True


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine annealing learning rate schedule with linear warmup."""
    total_epochs = max(1, total_epochs)
    warmup_epochs = min(warmup_epochs, max(0, total_epochs - 1))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = float(epoch_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_clip: float = 1.0,
) -> tuple[float, float, float]:
    """Run a single training or validation epoch and return (loss, acc, macro_f1)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1).detach().cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.detach().cpu().tolist())

    n_samples = max(1, len(all_labels))
    avg_loss = total_loss / n_samples
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels))) if all_labels else 0.0
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0)) if all_labels else 0.0
    return avg_loss, acc, macro_f1


@torch.no_grad()
def _evaluate_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect true labels, predicted labels, and max softmax confidences."""
    model.eval()
    all_labels: list[int] = []
    all_preds: list[int] = []
    all_confs: list[float] = []

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)
        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_confs.extend(confs.cpu().numpy().tolist())

    return np.array(all_labels), np.array(all_preds), np.array(all_confs)


def _compute_confidence_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confs: np.ndarray,
    thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, Any]]:
    """Compute accuracy vs coverage across confidence thresholds."""
    total = len(y_true)
    table: list[dict[str, Any]] = []
    for thr in thresholds:
        mask = confs >= thr
        retained = int(mask.sum())
        coverage = float(retained / total) if total > 0 else 0.0
        acc = float((y_pred[mask] == y_true[mask]).mean()) if retained > 0 else None
        table.append(
            {
                "threshold": round(float(thr), 2),
                "coverage": round(coverage, 4),
                "accuracy": round(acc, 4) if acc is not None else None,
                "retained_samples": retained,
                "total_samples": int(total),
            }
        )
    return table


def _benchmark_cpu_latency_ms(model: nn.Module, img_size: int, runs: int = 20) -> float:
    """Measure average CPU inference time per image in milliseconds."""
    cpu_model = model.to(torch.device("cpu")).eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        for _ in range(3):
            _ = cpu_model(dummy)
        start = time.perf_counter()
        for _ in range(runs):
            _ = cpu_model(dummy)
        elapsed = time.perf_counter() - start
    return round((elapsed / runs) * 1000.0, 2)


def _plot_training_curves(history_df: pd.DataFrame, out_path: Path) -> None:
    """Save loss and accuracy/F1 training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = history_df["epoch"]

    axes[0].plot(epochs, history_df["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(epochs, history_df["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history_df["train_acc"], label="Train Acc", marker="o")
    axes[1].plot(epochs, history_df["val_acc"], label="Val Acc", marker="s")
    axes[1].plot(epochs, history_df["val_macro_f1"], label="Val Macro F1", marker="^")
    axes[1].set_title("Accuracy & Macro F1 Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> None:
    """Save labeled confusion matrix heatmap."""
    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.9), max(6, len(class_names) * 0.75)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("True Species")
    ax.set_title("Test Set Confusion Matrix")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _subset_df(df: pd.DataFrame, subset_n: int, seed: int) -> pd.DataFrame:
    """Take at most `subset_n` samples per class while keeping group integrity where possible."""
    parts = []
    for _, grp in df.groupby("label_idx", sort=True):
        parts.append(grp.sample(n=min(len(grp), subset_n), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def train_model(
    model_name: str,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    img_size: Optional[int] = None,
    subset: Optional[int] = None,
    device_arg: str = "auto",
    out_dir: Optional[str] = None,
    num_workers: Optional[int] = None,
    pretrained: bool = True,
    config_path: Optional[str] = None,
) -> dict[str, Any]:
    """Train a timm backbone with two-stage fine-tuning and evaluate day + night-sim test sets."""
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    train_cfg = cfg.get("training", {})
    epochs = epochs if epochs is not None else int(train_cfg.get("epochs", 20))
    batch_size = batch_size if batch_size is not None else int(train_cfg.get("batch_size", 32))
    finetune_lr = lr if lr is not None else float(train_cfg.get("finetune_lr", 2e-4))
    head_lr = min(1e-3, finetune_lr * 5.0)
    img_size = img_size if img_size is not None else int(cfg.get("img_size", 224))
    num_workers = num_workers if num_workers is not None else int(train_cfg.get("num_workers", 2))
    freeze_epochs = int(train_cfg.get("freeze_epochs", 2))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.1))
    patience = int(train_cfg.get("patience", 5))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    device = get_device(device_arg)
    root = get_project_root()
    output_dir = ensure_dir(Path(out_dir) if out_dir else resolve_project_path(cfg, "outputs_dir") / model_name)

    splits_df = build_splits(config_path=config_path, force_rebuild=False)
    display_map = get_species_display_map(cfg)

    # Determine ordered class list matching label_idx 0..N-1
    idx_to_slug = (
        splits_df[["label_idx", "species"]]
        .drop_duplicates()
        .sort_values("label_idx")
        .set_index("label_idx")["species"]
        .to_dict()
    )
    num_classes = len(idx_to_slug)
    class_names = [display_map.get(idx_to_slug[i], idx_to_slug[i]) for i in range(num_classes)]

    train_df = splits_df[splits_df["split"] == "train"].copy()
    val_df = splits_df[splits_df["split"] == "val"].copy()
    test_df = splits_df[splits_df["split"] == "test"].copy()

    # Fall back gracefully if a tiny smoke dataset yielded empty val or test split
    if val_df.empty:
        val_df = train_df.copy()
    if test_df.empty:
        test_df = val_df.copy()

    if subset is not None and subset > 0:
        train_df = _subset_df(train_df, subset, seed)
        val_df = _subset_df(val_df, max(1, subset // 2), seed)
        test_df = _subset_df(test_df, max(1, subset // 2), seed)
        logger.info(
            "Subset mode (%d/class): train=%d, val=%d, test=%d",
            subset,
            len(train_df),
            len(val_df),
            len(test_df),
        )

    train_ds = WildlifeDataset(train_df, root_dir=root, transform=get_train_transforms(img_size))
    val_ds = WildlifeDataset(val_df, root_dir=root, transform=get_eval_transforms(img_size, night_sim=False, seed=seed))
    test_day_ds = WildlifeDataset(
        test_df, root_dir=root, transform=get_eval_transforms(img_size, night_sim=False, seed=seed)
    )
    test_night_ds = WildlifeDataset(
        test_df, root_dir=root, transform=get_eval_transforms(img_size, night_sim=True, seed=seed)
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_day_loader = DataLoader(
        test_day_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_night_loader = DataLoader(
        test_night_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    logger.info("Creating model '%s' (pretrained=%s, num_classes=%d) on %s", model_name, pretrained, num_classes, device)
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes).to(device)

    class_weights = compute_class_weights(train_df, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Save class_names.json early
    class_names_path = output_dir / "class_names.json"
    with class_names_path.open("w", encoding="utf-8") as handle:
        json.dump(class_names, handle, indent=2)

    best_score = -1.0
    best_ckpt = output_dir / "best.pth"
    epochs_no_improve = 0
    history_rows: list[dict[str, Any]] = []

    stage1_epochs = min(freeze_epochs, epochs)
    stage2_epochs = max(0, epochs - stage1_epochs)

    # Stage 1: Frozen backbone, train classifier head
    set_backbone_trainable(model, False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=head_lr,
        weight_decay=weight_decay,
    )
    scheduler = _build_scheduler(optimizer, stage1_epochs, warmup_epochs=0)

    logger.info("Stage 1 (frozen backbone): %d epoch(s), head_lr=%.2e", stage1_epochs, head_lr)
    for ep in range(1, stage1_epochs + 1):
        tr_loss, tr_acc, _ = _run_epoch(model, train_loader, criterion, device, optimizer, scaler, grad_clip)
        va_loss, va_acc, va_f1 = _run_epoch(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history_rows.append(
            {
                "epoch": ep,
                "stage": "head_only",
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(va_loss, 5),
                "val_acc": round(va_acc, 4),
                "val_macro_f1": round(va_f1, 4),
                "lr": current_lr,
            }
        )
        logger.info(
            "Epoch %d/%d [head] | train_loss=%.4f acc=%.3f | val_loss=%.4f acc=%.3f macro_f1=%.3f",
            ep,
            epochs,
            tr_loss,
            tr_acc,
            va_loss,
            va_acc,
            va_f1,
        )

        score = va_f1 + 0.01 * va_acc
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_ckpt)

    # Stage 2: Unfreeze entire network with lower LR + warmup + cosine schedule
    if stage2_epochs > 0:
        set_backbone_trainable(model, True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=finetune_lr, weight_decay=weight_decay)
        scheduler = _build_scheduler(optimizer, stage2_epochs, warmup_epochs=min(2, max(1, stage2_epochs // 5)))
        logger.info("Stage 2 (full fine-tune): %d epoch(s), lr=%.2e", stage2_epochs, finetune_lr)

        for ep_offset in range(1, stage2_epochs + 1):
            ep = stage1_epochs + ep_offset
            tr_loss, tr_acc, _ = _run_epoch(model, train_loader, criterion, device, optimizer, scaler, grad_clip)
            va_loss, va_acc, va_f1 = _run_epoch(model, val_loader, criterion, device)
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            history_rows.append(
                {
                    "epoch": ep,
                    "stage": "full_finetune",
                    "train_loss": round(tr_loss, 5),
                    "train_acc": round(tr_acc, 4),
                    "val_loss": round(va_loss, 5),
                    "val_acc": round(va_acc, 4),
                    "val_macro_f1": round(va_f1, 4),
                    "lr": current_lr,
                }
            )
            logger.info(
                "Epoch %d/%d [full] | train_loss=%.4f acc=%.3f | val_loss=%.4f acc=%.3f macro_f1=%.3f",
                ep,
                epochs,
                tr_loss,
                tr_acc,
                va_loss,
                va_acc,
                va_f1,
            )

            score = va_f1 + 0.01 * va_acc
            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), best_ckpt)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    logger.info("Early stopping triggered after %d epochs without improvement.", patience)
                    break

    # Persist history and training curves
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(output_dir / "history.csv", index=False)
    _plot_training_curves(history_df, output_dir / "training_curves.png")

    # Reload best checkpoint for final test evaluations
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    y_true_day, y_pred_day, confs_day = _evaluate_predictions(model, test_day_loader, device)
    y_true_night, y_pred_night, _ = _evaluate_predictions(model, test_night_loader, device)

    logger.warning(
        "Night-sim test accuracy is SIMULATED using InfraredSim transforms, NOT real infrared camera-trap data."
    )

    test_acc = float((y_pred_day == y_true_day).mean()) if len(y_true_day) else 0.0
    macro_f1 = float(f1_score(y_true_day, y_pred_day, average="macro", zero_division=0)) if len(y_true_day) else 0.0
    night_acc = float((y_pred_night == y_true_night).mean()) if len(y_true_night) else 0.0
    night_f1 = float(f1_score(y_true_night, y_pred_night, average="macro", zero_division=0)) if len(y_true_night) else 0.0

    labels_list = list(range(num_classes))
    per_class_f1_arr = f1_score(y_true_day, y_pred_day, labels=labels_list, average=None, zero_division=0)
    per_class_f1 = {class_names[i]: round(float(per_class_f1_arr[i]), 4) for i in range(num_classes)}

    report_dict = classification_report(
        y_true_day,
        y_pred_day,
        labels=labels_list,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(output_dir / "classification_report.csv")
    _plot_confusion_matrix(y_true_day, y_pred_day, class_names, output_dir / "confusion_matrix.png")

    confidence_coverage = _compute_confidence_coverage(y_true_day, y_pred_day, confs_day)
    num_params = count_parameters(model)
    size_mb = get_file_size_mb(best_ckpt)
    cpu_ms = _benchmark_cpu_latency_ms(model, img_size=img_size)

    metrics: dict[str, Any] = {
        "model_name": model_name,
        "img_size": img_size,
        "epochs_completed": int(len(history_df)),
        "top1_accuracy": round(test_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": per_class_f1,
        "night_sim_accuracy": round(night_acc, 4),
        "night_sim_macro_f1": round(night_f1, 4),
        "night_sim_is_simulated": True,
        "night_sim_note": "SIMULATED using InfraredSim transform, not real infrared data.",
        "confidence_coverage": confidence_coverage,
        "num_parameters": int(num_params),
        "model_size_mb": size_mb,
        "cpu_inference_ms_per_image": cpu_ms,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    logger.info(
        "Training complete [%s] | test_acc=%.4f | macro_f1=%.4f | night_sim_acc=%.4f (SIMULATED) | cpu=%.2f ms/img",
        model_name,
        test_acc,
        macro_f1,
        night_acc,
        cpu_ms,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a VanaDrishti wildlife species classifier.")
    parser.add_argument("--model", type=str, required=True, help="timm model name (e.g. efficientnet_b0, resnet50)")
    parser.add_argument("--epochs", type=int, default=20, help="Total training epochs (default: 20)")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=None, help="Stage-2 fine-tuning learning rate")
    parser.add_argument("--img-size", type=int, default=None, help="Input image resolution")
    parser.add_argument("--subset", type=int, default=None, help="Use N images per class for smoke testing")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: auto, cpu, cuda, mps")
    parser.add_argument("--out", type=str, default=None, help="Output directory (default: outputs/<model>)")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable downloading ImageNet pretrained weights")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        subset=args.subset,
        device_arg=args.device,
        out_dir=args.out,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
