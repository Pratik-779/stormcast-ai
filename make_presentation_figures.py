"""Generate presentation figures from the trained checkpoint and test split.

Writes a precision-recall curve and a prediction-vs-truth map into outputs/.
Relies only on the same deterministic test split used by evaluate.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader, Subset

from evaluate import collect_predictions
from dataset import split_indices
from model import load_checkpoint, model_from_checkpoint

CHECKPOINT = Path("checkpoints/best_model.pt")
OUTPUT_DIR = Path("outputs")
THRESHOLD = 0.50


def _load() -> tuple[torch.nn.Module, torch.device, list[int], object, dict]:
    checkpoint = load_checkpoint(CHECKPOINT, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_from_checkpoint(checkpoint, device=device)
    config = checkpoint.get("data_config", {})
    from dataset import StormDataset

    dataset = StormDataset(
        mode=config.get("mode", "synthetic"),
        num_samples=config.get("num_samples", 512),
        t_in=config.get("t_in", 6),
        t_lead=config.get("t_lead", 6),
        height=config.get("height", 64),
        width=config.get("width", 64),
        seed=config.get("seed", 42),
        data_root=config.get("data_root"),
        variable_map=config.get("variable_map"),
        target_variable=config.get("target_variable"),
    )
    indices = split_indices(
        len(dataset),
        val_fraction=config.get("val_fraction", 0.15),
        test_fraction=config.get("test_fraction", 0.15),
        seed=config.get("seed", 42),
    )["test"]
    return model, device, indices, dataset, config


def save_precision_recall(model, device, indices, dataset) -> Path:
    """Plot the full test-set precision-recall curve with the 0.50 operating point."""
    loader = DataLoader(Subset(dataset, indices), batch_size=16, shuffle=False, num_workers=0)
    probabilities, targets = collect_predictions(model, loader, device)
    precision, recall, _ = precision_recall_curve(targets, probabilities)
    average_precision = average_precision_score(targets, probabilities)

    predicted = probabilities >= THRESHOLD
    observed = targets >= 0.5
    tp = int(np.logical_and(predicted, observed).sum())
    precision_at = tp / max(int(predicted.sum()), 1)
    recall_at = tp / max(int(observed.sum()), 1)

    figure, axis = plt.subplots(figsize=(7.2, 5.4))
    axis.plot(recall, precision, color="#1565c0", linewidth=2.2, label=f"ConvLSTM-U-Net (AP = {average_precision:.3f})")
    axis.scatter([recall_at], [precision_at], color="#b71c1c", zorder=5, s=55, label=f"p >= {THRESHOLD:.2f} operating point")
    axis.axhline(float(np.mean(targets)), color="#616161", linestyle="--", linewidth=1.2, label="No-skill (climatology)")
    axis.set(xlabel="Recall (POD)", ylabel="Precision (1 - FAR)", title="Precision-recall curve: held-out test set")
    axis.set_xlim(0, 1.02)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right", fontsize=9)
    figure.tight_layout()
    path = OUTPUT_DIR / "precision_recall_curve.png"
    figure.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(figure)
    return path


def save_prediction_map(model, device, indices, dataset) -> Path:
    """Plot an illustrative test sample: ground truth versus predicted probability.

    The sample with the highest per-sample pixel CSI is selected and labelled as
    such, so the figure is a best case rather than a claim of typical skill.
    """
    from evaluate import contingency_metrics

    best_position, best_csi = 0, -1.0
    for position, index in enumerate(indices):
        inputs, target = dataset[index]
        with torch.no_grad():
            logits = model(inputs.unsqueeze(0).to(device))
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
        score = contingency_metrics(probability, target[0].numpy(), THRESHOLD)
        if float(score["CSI"]) > best_csi:
            best_position, best_csi = position, float(score["CSI"])

    inputs, target = dataset[indices[best_position]]
    with torch.no_grad():
        logits = model(inputs.unsqueeze(0).to(device))
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
    truth = target[0].numpy()

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    panels = (
        (truth, "Ground truth (t + 30 min)", "Greys", 0, 1),
        (probability, f"Predicted probability (threshold {THRESHOLD:.2f})", "magma", 0, 1),
    )
    for axis, (values, title, cmap, vmin, vmax) in zip(axes, panels):
        image = axis.imshow(values, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title, fontsize=12)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(
        f"Prediction vs ground truth: held-out test sample (best pixel CSI = {best_csi:.3f})",
        fontsize=14,
    )
    figure.tight_layout()
    path = OUTPUT_DIR / "prediction_vs_truth.png"
    figure.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(figure)
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, device, indices, dataset, _ = _load()
    print("Saved", save_precision_recall(model, device, indices, dataset))
    print("Saved", save_prediction_map(model, device, indices, dataset))


if __name__ == "__main__":
    main()
