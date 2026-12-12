"""Train the ConvLSTM-UNet with hybrid focal + Dice supervision.

Example:
    python train.py --samples 512 --epochs 20 --batch-size 8 --t-lead 6

Use ``--data-mode real --data-root /path/to/netcdf`` after adapting variable
names in dataset.py (or pass a mapping from a small project-specific wrapper).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from dataset import StormDataset, make_splits
from model import ConvLSTMUNet, count_parameters


class HybridFocalDiceLoss(nn.Module):
    """Focal loss for hard pixels plus soft Dice loss for sparse storm regions.

    Args:
        alpha: Positive-class weight in focal loss; 0.75 emphasizes lightning.
        gamma: Focal focusing exponent.
        focal_weight / dice_weight: Relative contributions to the total loss.
    """

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        focal_weight: float = 0.7,
        dice_weight: float = 0.3,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute loss for logits/targets both shaped ``(B,1,H,W)``."""
        targets = targets.to(dtype=logits.dtype)
        probabilities = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = (alpha_t * (1.0 - p_t).pow(self.gamma) * bce).mean()

        # Sum over pixels per sample, preserving batch independence for Dice.
        dimensions = (1, 2, 3)
        intersection = (probabilities * targets).sum(dim=dimensions)
        denominator = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
        dice = 1.0 - ((2.0 * intersection + self.smooth) / (denominator + self.smooth)).mean()
        return self.focal_weight * focal + self.dice_weight * dice


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (including CUDA) for repeatable demos."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    return device


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: HybridFocalDiceLoss,
    device: torch.device,
    *,
    optimizer: AdamW | None = None,
    scaler: torch.amp.GradScaler | None = None,
    clip_norm: float = 1.0,
) -> float:
    """Run one training or validation epoch and return the mean sample loss."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    amp_enabled = device.type == "cuda"
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)   # (B,T,6,H,W)
            targets = targets.to(device, non_blocking=True)  # (B,1,H,W)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(inputs)
                loss = criterion(logits, targets)
            if training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
                scaler.step(optimizer)
                scaler.update()
            batch_size = inputs.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size
            total_samples += batch_size
    return total_loss / max(total_samples, 1)


def _save_loss_curve(history: list[dict[str, float]], output_path: Path) -> None:
    """Save train/validation loss curves without requiring a display server."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [entry["epoch"] for entry in history]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, [entry["train_loss"] for entry in history], marker="o", label="Train")
    axis.plot(epochs, [entry["val_loss"] for entry in history], marker="o", label="Validation")
    axis.set(xlabel="Epoch", ylabel="Hybrid focal + Dice loss", title="Nowcasting training history")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-mode", choices=("synthetic", "real"), default="synthetic")
    parser.add_argument("--data-root", type=Path, default=None, help="Directory of real NetCDF/HDF5 files")
    parser.add_argument("--target-variable", default=None, help="Optional real-file binary target variable")
    parser.add_argument("--samples", type=int, default=512, help="Synthetic scenario count")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--t-in", type=int, default=6)
    parser.add_argument("--t-lead", type=int, default=6, help="Future steps; 6=30 min at 5-min cadence")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0, help="0 is safest on Windows")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    seed_everything(args.seed)
    device = _device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = StormDataset(
        mode=args.data_mode,
        num_samples=args.samples,
        t_in=args.t_in,
        t_lead=args.t_lead,
        height=args.height,
        width=args.width,
        seed=args.seed,
        data_root=args.data_root,
        target_variable=args.target_variable,
    )
    train_set, val_set, _ = make_splits(
        dataset, val_fraction=args.val_fraction, test_fraction=args.test_fraction, seed=args.seed
    )
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, generator=loader_generator, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    model = ConvLSTMUNet(in_channels=6, base_channels=args.base_channels).to(device)
    print(f"Device: {device} | train/val/test: {len(train_set)}/{len(val_set)}/{len(dataset) - len(train_set) - len(val_set)}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    criterion = HybridFocalDiceLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.05)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    data_config = dataset.config()
    data_config.update(
        {
            "data_root": str(args.data_root) if args.data_root else None,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
        }
    )
    model_config = {"in_channels": 6, "base_channels": args.base_channels}
    best_val = float("inf")
    history: list[dict[str, float]] = []
    checkpoint_path = args.checkpoint_dir / "best_model.pt"
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler
        )
        val_loss = _run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train {train_loss:.5f} | "
            f"val {val_loss:.5f} | lr {learning_rate:.2e}"
        )
        if val_loss < best_val:
            best_val = val_loss
            # CPU copies make the checkpoint portable across machines and GPUs.
            state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save(
                {
                    "model_state": state,
                    "model_config": model_config,
                    "data_config": data_config,
                    "epoch": epoch,
                    "best_val_loss": best_val,
                    "loss_config": {
                        "name": "HybridFocalDiceLoss",
                        "alpha": criterion.alpha,
                        "gamma": criterion.gamma,
                        "focal_weight": criterion.focal_weight,
                        "dice_weight": criterion.dice_weight,
                    },
                },
                checkpoint_path,
            )
        _save_loss_curve(history, args.output_dir / "loss_curve.png")

    with (args.output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    elapsed = time.perf_counter() - start_time
    print(f"Best validation loss: {best_val:.5f}; checkpoint: {checkpoint_path}")
    print(f"Finished in {elapsed / 60:.1f} minutes. Loss curve: {args.output_dir / 'loss_curve.png'}")


if __name__ == "__main__":
    main()
