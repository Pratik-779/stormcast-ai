"""Verify motion skill and six-channel IoT sensitivity of a trained nowcaster.

Checks performed on the checkpoint's deterministic held-out test split:
1. ConvLSTM-UNet versus a t0 observed-lightning persistence baseline.
2. Controlled BMP280/AS3935 perturbations on one test storm.
3. Export of that storm for the Streamlit NPZ upload mode.

Typical use:
    python verify_model.py
    python verify_model.py --strict  # nonzero exit if diagnostic checks fail
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Subset

from dataset import StormDataset, fuse_live_iot_with_background, split_indices
from evaluate import _dataset_from_checkpoint, contingency_metrics
from model import ConvLSTMUNet, load_checkpoint, model_from_checkpoint

THRESHOLDS: tuple[float, ...] = (0.3, 0.5, 0.7)


@dataclass(frozen=True)
class SensitivityResult:
    """One controlled hardware-fusion inference result."""

    label: str
    pressure_hpa: float
    lightning_distance_km: float
    probability: np.ndarray
    peak_probability: float
    station_probability: float
    warned_cells: int
    warned_area_percent: float


def resolve_device(requested: str) -> torch.device:
    """Resolve auto/cpu/cuda consistently across verification environments."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def held_out_test_set(
    checkpoint: dict[str, Any],
) -> tuple[StormDataset, Subset[tuple[torch.Tensor, torch.Tensor]]]:
    """Reconstruct exactly the data and test indices used by evaluate.py."""
    dataset = _dataset_from_checkpoint(checkpoint)
    config = checkpoint.get("data_config", {})
    indices = split_indices(
        len(dataset),
        val_fraction=config.get("val_fraction", 0.15),
        test_fraction=config.get("test_fraction", 0.15),
        seed=config.get("seed", 42),
    )
    return dataset, Subset(dataset, indices["test"])


def collect_model_and_persistence(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return flattened model probabilities, t0 persistence masks, and truth.

    Model input is (B,T,6,H,W). Persistence is the observed lightning-density
    mask at the final input frame: (B,H,W) -> (B,1,H,W) binary probabilities.
    """
    model.eval()
    model_parts: list[np.ndarray] = []
    persistence_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            # Channel 2 > 0 means at least one observed flash at t0.
            persistence = (inputs[:, -1, 2] > 0.0).float().unsqueeze(1)
            inputs = inputs.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(inputs)
            model_parts.append(torch.sigmoid(logits.float()).cpu().numpy())
            persistence_parts.append(persistence.numpy())
            target_parts.append(targets.numpy())
    return (
        np.concatenate(model_parts).ravel(),
        np.concatenate(persistence_parts).ravel(),
        np.concatenate(target_parts).ravel(),
    )


def score_predictions(
    probabilities: np.ndarray,
    targets: np.ndarray,
    thresholds: Iterable[float] = THRESHOLDS,
) -> dict[str, Any]:
    """Calculate threshold contingency scores plus Brier and PR-AUC."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    pr_auc = float(average_precision_score(targets, probabilities)) if np.any(targets > 0.5) else 0.0
    return {
        "thresholds": {
            f"{threshold:.1f}": contingency_metrics(probabilities, targets, threshold)
            for threshold in thresholds
        },
        "brier_score": float(np.mean((probabilities - targets) ** 2)),
        "pr_auc_average_precision": pr_auc,
    }


def print_skill_table(model_scores: dict[str, Any], persistence_scores: dict[str, Any]) -> bool:
    """Print side-by-side metrics and return the primary skill-check verdict."""
    print("\n=== Skill vs. t0 Lightning Persistence ===")
    print(f"{'Metric':<22}{'ConvLSTM-UNet':>16}{'Persistence':>14}{'Skill delta':>14}")
    print("-" * 66)
    for threshold in THRESHOLDS:
        key = f"{threshold:.1f}"
        for metric in ("CSI", "POD", "FAR"):
            model_value = float(model_scores["thresholds"][key][metric])
            baseline_value = float(persistence_scores["thresholds"][key][metric])
            # Positive is better; FAR is inverted because lower is better.
            delta = baseline_value - model_value if metric == "FAR" else model_value - baseline_value
            print(f"{metric + ' @ ' + key:<22}{model_value:>16.5f}{baseline_value:>14.5f}{delta:>+14.5f}")
    for key, label, lower_is_better in (
        ("brier_score", "Brier Score", True),
        ("pr_auc_average_precision", "PR-AUC", False),
    ):
        model_value = float(model_scores[key])
        baseline_value = float(persistence_scores[key])
        delta = baseline_value - model_value if lower_is_better else model_value - baseline_value
        print(f"{label:<22}{model_value:>16.5f}{baseline_value:>14.5f}{delta:>+14.5f}")

    # Use independent regional, calibration, and ranking measures for the verdict.
    model_csi = model_scores["thresholds"]["0.5"]["CSI"]
    baseline_csi = persistence_scores["thresholds"]["0.5"]["CSI"]
    passed = bool(
        model_csi > baseline_csi
        and model_scores["brier_score"] < persistence_scores["brier_score"]
        and model_scores["pr_auc_average_precision"]
        > persistence_scores["pr_auc_average_precision"]
    )
    print("\nPrimary skill check: higher CSI@0.5 and PR-AUC, lower Brier versus persistence")
    print("RESULT: PASS - model outperforms persistence." if passed else "RESULT: FAIL - model does not consistently outperform persistence.")
    return passed


def sensor_history(t_in: int, pressure_hpa: float, distance_km: float) -> pd.DataFrame:
    """Create a steady controlled telemetry history for sensitivity isolation."""
    return pd.DataFrame(
        {
            "temperature": [28.0] * t_in,
            "pressure": [pressure_hpa] * t_in,
            "lightning_distance_km": [distance_km] * t_in,
            "lightning_energy": [0 if distance_km < 0 else 450] * t_in,
        }
    )


def run_hardware_sensitivity(
    model: ConvLSTMUNet,
    sample_inputs: torch.Tensor,
    device: torch.device,
    output_path: Path,
) -> tuple[list[SensitivityResult], bool]:
    """Run three controlled sensor states and save their probability maps."""
    conditions = (
        ("Baseline - no local storm", 1013.25, -1.0),
        ("AS3935-only - 5 km", 1013.25, 5.0),
        ("AS3935 + BMP280 - 994 hPa, 5 km", 994.0, 5.0),
    )
    results: list[SensitivityResult] = []
    for label, pressure, distance in conditions:
        fused = fuse_live_iot_with_background(
            sample_inputs.numpy(), sensor_history(sample_inputs.shape[0], pressure, distance)
        )
        batch = torch.from_numpy(fused[None]).float().to(device)  # (1,T,6,H,W)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            probability = torch.sigmoid(model(batch).float())[0, 0].cpu().numpy()
        warned_cells = int(np.count_nonzero(probability >= 0.5))
        results.append(
            SensitivityResult(
                label=label,
                pressure_hpa=pressure,
                lightning_distance_km=distance,
                probability=probability,
                peak_probability=float(probability.max()),
                station_probability=float(probability[probability.shape[0] // 2, probability.shape[1] // 2]),
                warned_cells=warned_cells,
                warned_area_percent=float(100.0 * warned_cells / probability.size),
            )
        )

    print("\n=== Hardware Channel Sensitivity ===")
    print(f"{'Condition':<40}{'Peak':>12}{'Station':>12}{'Warned cells':>15}{'Warned area':>15}")
    print("-" * 94)
    for result in results:
        print(
            f"{result.label:<40}{result.peak_probability:>12.6f}{result.station_probability:>12.6f}"
            f"{result.warned_cells:>15d}{result.warned_area_percent:>14.3f}%"
        )

    as3935_delta = results[1].peak_probability - results[0].peak_probability
    pressure_delta = results[2].peak_probability - results[1].peak_probability
    as3935_station_delta = results[1].station_probability - results[0].station_probability
    pressure_station_delta = results[2].station_probability - results[1].station_probability
    as3935_sensitive = not np.allclose(results[1].probability, results[0].probability, atol=1e-7, rtol=0.0)
    pressure_sensitive = not np.allclose(results[2].probability, results[1].probability, atol=1e-7, rtol=0.0)
    print(
        f"AS3935-only response: delta_peak={as3935_delta:+.6f}; "
        f"delta_station={as3935_station_delta:+.6f}; field changed={as3935_sensitive}"
    )
    print(
        f"Added pressure response: delta_peak={pressure_delta:+.6f}; "
        f"delta_station={pressure_station_delta:+.6f}; field changed={pressure_sensitive}"
    )
    fusion_sensitive = as3935_sensitive and pressure_sensitive
    print(
        "FUSION SENSITIVITY: PASS - both hardware channels affect inference."
        if fusion_sensitive
        else "FUSION SENSITIVITY: FAIL - one or both hardware channels do not affect inference."
    )
    print("Note: sensitivity establishes channel use, not whether a perturbation is meteorologically correct.")

    figure, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for axis, result in zip(axes, results):
        image = axis.imshow(result.probability, origin="lower", cmap="magma", vmin=0.0, vmax=1.0)
        # A common p=0.5 contour makes warned-region shifts visible even when
        # global peak probabilities are dominated by a remote intense storm.
        axis.contour(result.probability, levels=[0.5], colors=["#00e5ff"], linewidths=0.8)
        axis.plot(
            result.probability.shape[1] // 2,
            result.probability.shape[0] // 2,
            marker="+",
            color="cyan",
            markersize=17,
            markeredgewidth=2.5,
        )
        axis.set_title(
            f"{result.label}\npeak={result.peak_probability:.4f} · warned={result.warned_area_percent:.2f}%",
            fontsize=11,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Hazard probability")
    figure.suptitle("Controlled hardware sensitivity · cyan + marks the physical sensor", fontsize=14)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return results, fusion_sensitive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-index", type=int, default=0, help="Index within the held-out test split")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 2 if persistence skill or either hardware-channel sensitivity check fails",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    model = model_from_checkpoint(checkpoint, device=device)
    if model.in_channels != 6:
        raise ValueError(f"This verification suite requires a six-channel checkpoint, got {model.in_channels}")
    _, test_set = held_out_test_set(checkpoint)
    if not 0 <= args.sample_index < len(test_set):
        raise IndexError(f"sample-index must be in [0, {len(test_set) - 1}]")
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Checkpoint: {args.checkpoint}\nDevice: {device}\nHeld-out scenarios: {len(test_set)}")

    model_probability, persistence_probability, targets = collect_model_and_persistence(model, loader, device)
    model_scores = score_predictions(model_probability, targets)
    persistence_scores = score_predictions(persistence_probability, targets)
    skill_passed = print_skill_table(model_scores, persistence_scores)

    sample_inputs, sample_target = test_set[args.sample_index]
    sensitivity_path = args.output_dir / "hardware_sensitivity.png"
    sensitivity_results, fusion_passed = run_hardware_sensitivity(
        model, sample_inputs, device, sensitivity_path
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / "sample_storm.npz"
    np.savez_compressed(
        sample_path,
        X=sample_inputs.numpy().astype(np.float32),  # (T,6,H,W), normalized [0,1]
        Y=sample_target[0].numpy().astype(np.float32),  # (H,W), binary future target
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "test_samples": len(test_set),
        "test_pixels": int(targets.size),
        "model": model_scores,
        "persistence": persistence_scores,
        "skill_check_passed": skill_passed,
        "fusion_sensitivity_passed": fusion_passed,
        "hardware_sensitivity": [
            {
                "label": result.label,
                "pressure_hpa": result.pressure_hpa,
                "lightning_distance_km": result.lightning_distance_km,
                "peak_probability": result.peak_probability,
                "station_probability": result.station_probability,
                "warned_cells": result.warned_cells,
                "warned_area_percent": result.warned_area_percent,
            }
            for result in sensitivity_results
        ],
    }
    report_path = args.output_dir / "verification_metrics.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"\nSaved: {sensitivity_path}\nSaved: {sample_path}\nSaved: {report_path}")
    if args.strict and not (skill_passed and fusion_passed):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
