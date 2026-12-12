"""Meteorological verification of a trained nowcasting checkpoint.

Computes CSI/POD/FAR at several probability thresholds, Brier score, and PR-AUC
(average precision), then writes metrics.json and a four-panel sample figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Subset

from dataset import StormDataset, denormalize_radar, denormalize_satellite_ir, split_indices
from model import load_checkpoint, model_from_checkpoint


def contingency_metrics(
    probabilities: np.ndarray, targets: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    """Compute a deterministic contingency table and nowcasting scores.

    Empty denominators are assigned zero rather than NaN, which keeps JSON and
    dashboard output well-defined for storm-free samples.  CSI=TP/(TP+FP+FN),
    POD=TP/(TP+FN), and FAR=FP/(TP+FP).
    """
    predicted = np.asarray(probabilities) >= threshold
    observed = np.asarray(targets) >= 0.5
    tp = int(np.logical_and(predicted, observed).sum())
    fp = int(np.logical_and(predicted, np.logical_not(observed)).sum())
    fn = int(np.logical_and(np.logical_not(predicted), observed).sum())
    tn = int(np.logical_and(np.logical_not(predicted), np.logical_not(observed)).sum())

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "CSI": ratio(tp, tp + fp + fn),
        "POD": ratio(tp, tp + fn),
        "FAR": ratio(fp, tp + fp),
    }


def collect_predictions(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a loader and return flattened probabilities and labels."""
    model.eval()
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            logits = model(inputs)  # (B,1,H,W), no sigmoid inside the model
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(probabilities).ravel(), np.concatenate(targets).ravel()


def _dataset_from_checkpoint(
    checkpoint: dict[str, Any], data_root: str | None = None, samples: int | None = None
) -> StormDataset:
    """Recreate the exact data contract stored by train.py."""
    config = checkpoint.get("data_config", {})
    return StormDataset(
        mode=config.get("mode", "synthetic"),
        num_samples=samples or config.get("num_samples", 512),
        t_in=config.get("t_in", 6),
        t_lead=config.get("t_lead", 6),
        height=config.get("height", 64),
        width=config.get("width", 64),
        seed=config.get("seed", 42),
        data_root=data_root or config.get("data_root"),
        variable_map=config.get("variable_map"),
        target_variable=config.get("target_variable"),
    )


def save_evaluation_figure(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    target: torch.Tensor,
    device: torch.device,
    output_path: Path,
) -> None:
    """Plot t0 radar/IR, future truth, and the predicted probability map."""
    with torch.no_grad():
        probability = model(inputs.unsqueeze(0).to(device))[0, 0].cpu().numpy()
    radar = denormalize_radar(inputs[-1, 0].numpy())
    satellite = denormalize_satellite_ir(inputs[-1, 1].numpy())
    truth = target[0].numpy()
    panels = (
        (radar, "Input radar at $t_0$ (dBZ)", "viridis", 0, 75),
        (satellite, "Input satellite IR at $t_0$ (K)", "inferno_r", 190, 300),
        (truth, "Ground-truth future lightning", "Greys", 0, 1),
        (probability, "Predicted hazard probability", "magma", 0, 1),
    )
    figure, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    for axis, (values, title, cmap, vmin, vmax) in zip(axes, panels):
        image = axis.imshow(values, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title, fontsize=11)
        axis.set_xticks([])
        axis.set_yticks([])
        # Physical BMP280/AS3935 station: array (row=H//2, col=W//2).
        axis.plot(
            values.shape[1] // 2,
            values.shape[0] // 2,
            marker="+",
            color="cyan",
            markersize=14,
            markeredgewidth=2.2,
        )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle("Thunderstorm / lightning nowcast verification", fontsize=14)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-index", type=int, default=0, help="Index within the held-out test split")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default=None, help="Optional real-data path override")
    parser.add_argument("--samples", type=int, default=None, help="Optional synthetic sample-count override")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    model = model_from_checkpoint(checkpoint, device=device)
    dataset = _dataset_from_checkpoint(checkpoint, args.data_root, args.samples)
    config = checkpoint.get("data_config", {})
    indices = split_indices(
        len(dataset),
        val_fraction=config.get("val_fraction", 0.15),
        test_fraction=config.get("test_fraction", 0.15),
        seed=config.get("seed", 42),
    )
    test_set = Subset(dataset, indices["test"])
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    probabilities, targets = collect_predictions(model, loader, device)

    threshold_scores = {
        f"{threshold:.2f}": contingency_metrics(probabilities, targets, threshold)
        for threshold in args.thresholds
    }
    # Average precision is the standard threshold-independent PR-AUC summary.
    pr_auc = float(average_precision_score(targets, probabilities)) if np.any(targets > 0.5) else 0.0
    brier = float(np.mean((probabilities - targets) ** 2))
    results: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "test_samples": len(test_set),
        "test_pixels": int(targets.size),
        "positive_pixel_fraction": float(np.mean(targets)),
        "brier_score": brier,
        "pr_auc_average_precision": pr_auc,
        "threshold_metrics": threshold_scores,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    if not 0 <= args.sample_index < len(test_set):
        raise IndexError(f"sample-index must be in [0, {len(test_set) - 1}]")
    sample_inputs, sample_target = test_set[args.sample_index]
    save_evaluation_figure(
        model, sample_inputs, sample_target, device, args.output_dir / "evaluation_sample.png"
    )

    print(f"Brier score: {brier:.5f} | PR-AUC (average precision): {pr_auc:.5f}")
    print("Threshold    CSI       POD       FAR       TP/FP/FN")
    for threshold in args.thresholds:
        score = threshold_scores[f"{threshold:.2f}"]
        print(
            f"{threshold:8.2f}    {score['CSI']:.4f}    {score['POD']:.4f}    "
            f"{score['FAR']:.4f}    {score['tp']}/{score['fp']}/{score['fn']}"
        )
    print(f"Saved {args.output_dir / 'metrics.json'} and {args.output_dir / 'evaluation_sample.png'}")


if __name__ == "__main__":
    main()
