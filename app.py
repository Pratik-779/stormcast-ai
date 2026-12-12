"""Streamlit dashboard for software-only, uploaded, and live ESP32 nowcasts.

Run after six-channel training:
    streamlit run app.py

Start local telemetry in another terminal (Mosquitto must be running):
    python iot_mqtt_client.py --simulate

NPZ uploads accept normalized X(time,4,H,W) or X(time,6,H,W); four-channel
backgrounds receive neutral IoT fields. NetCDF uploads use dataset.py's hook.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch.utils.data import Subset

from dataset import (
    CHANNEL_NAMES,
    StormDataset,
    denormalize_iot_pressure,
    denormalize_radar,
    denormalize_satellite_ir,
    fuse_live_iot_with_background,
    load_npz_arrays,
    load_real_file,
    read_iot_buffer,
    split_indices,
)
from evaluate import contingency_metrics
from model import load_checkpoint, model_from_checkpoint

st.set_page_config(page_title="StormCast AI | Lightning Nowcasting", page_icon="⛈️", layout="wide")
LIVE_SOURCE = "Live Hardware Node (ESP32 + BMP280 + AS3935)"


@st.cache_resource(show_spinner="Loading checkpoint and test scenarios…")
def load_demo(checkpoint_path: str) -> tuple[Any, StormDataset, list[int], dict[str, Any], torch.device]:
    """Load model and deterministic test indices once per checkpoint path."""
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_from_checkpoint(checkpoint, device=device)
    config = checkpoint.get("data_config", {})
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
    return model, dataset, indices, config, device


def _resize_inputs(inputs: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize an uploaded ``(T,C,H,W)`` tensor to the checkpoint's grid."""
    if inputs.shape[-2:] == (height, width):
        return inputs
    tensor = torch.from_numpy(inputs)
    batch = tensor.shape[0] * tensor.shape[1]
    resized = torch.nn.functional.interpolate(
        tensor.reshape(1, batch, *tensor.shape[-2:]),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return resized.reshape(*tensor.shape[:2], height, width).numpy()


def _resize_target(target: np.ndarray, height: int, width: int) -> np.ndarray:
    if target.shape[-2:] == (height, width):
        return target
    tensor = torch.from_numpy(target[None, None]).float()
    resized = torch.nn.functional.interpolate(tensor, size=(height, width), mode="nearest")
    return (resized[0, 0] > 0.5).numpy().astype(np.float32)


def read_upload(uploaded: Any, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Read a dashboard sample, choosing the first T_in frames as observations."""
    t_in = int(config.get("t_in", 6))
    t_lead = int(config.get("t_lead", 6))
    height = int(config.get("height", 64))
    width = int(config.get("width", 64))
    suffix = Path(uploaded.name).suffix.lower()
    if suffix == ".npz":
        inputs, targets = load_npz_arrays(uploaded)
    elif suffix in {".nc", ".nc4", ".h5", ".hdf5"}:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
                temporary.write(uploaded.read())
                temporary_path = Path(temporary.name)
            inputs, targets = load_real_file(
                temporary_path,
                variable_map=config.get("variable_map"),
                target_variable=config.get("target_variable"),
                height=height,
                width=width,
            )
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    else:
        raise ValueError("Upload a .npz, .nc, .nc4, .h5, or .hdf5 file")

    if inputs.shape[0] < t_in:
        raise ValueError(f"The sample has {inputs.shape[0]} frames but T_in={t_in} is required")
    inputs = _resize_inputs(inputs[:t_in], height, width)
    target_index = 0 if targets.shape[0] == 1 else min(t_in - 1 + t_lead, targets.shape[0] - 1)
    target = _resize_target(targets[target_index], height, width)
    return np.ascontiguousarray(inputs, dtype=np.float32), np.ascontiguousarray(target, dtype=np.float32)


def _station_marker(axis: Any, field: np.ndarray) -> None:
    """Mark the physical node at x=W//2, y=H//2 in imshow coordinates."""
    axis.plot(
        field.shape[1] // 2,
        field.shape[0] // 2,
        marker="+",
        color="cyan",
        markersize=13,
        markeredgewidth=2.0,
    )


def show_input_frames(inputs: np.ndarray, frame: int) -> None:
    """Display all six atmospheric/IoT channels in a clean 3 x 2 grid."""
    values = (
        (denormalize_radar(inputs[frame, 0]), "Radar reflectivity (dBZ)", "viridis", 0, 75),
        (denormalize_satellite_ir(inputs[frame, 1]), "Satellite IR cloud-top temperature (K)", "inferno_r", 190, 300),
        (inputs[frame, 2], "Lightning density (log-normalized)", "cividis", 0, 1),
        (inputs[frame, 3] * 4000.0, "NWP CAPE (J/kg)", "YlOrRd", 0, 4000),
        (denormalize_iot_pressure(inputs[frame, 4]), "BMP280 surface pressure (hPa)", "coolwarm", 950, 1050),
        (inputs[frame, 5], "AS3935 lightning proximity", "magma", 0, 1),
    )
    figure, axes = plt.subplots(3, 2, figsize=(12, 12))
    for axis, (field, title, cmap, vmin, vmax) in zip(axes.ravel(), values):
        image = axis.imshow(field, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        _station_marker(axis, field)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(f"Atmospheric + IoT observations at t-{inputs.shape[0] - 1 - frame}", fontsize=15)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def show_forecast_maps(probability: np.ndarray, target: np.ndarray, threshold: float) -> None:
    """Render continuous probability, binary warning, and future truth maps."""
    fields = (
        (probability, "Predicted lightning hazard probability", "magma", 0, 1),
        ((probability >= threshold).astype(float), f"Warning mask (p ≥ {threshold:.2f})", "Reds", 0, 1),
        (target, "Ground-truth future hazard", "Greys", 0, 1),
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for axis, (field, title, cmap, vmin, vmax) in zip(axes, fields):
        image = axis.imshow(field, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        _station_marker(axis, field)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def alert_badge(probability: np.ndarray, threshold: float) -> tuple[str, str]:
    """Convert the grid's peak probability into a simple presentation alert."""
    peak = float(np.max(probability))
    if peak < threshold:
        return "Low", "#2e7d32"
    if peak < 0.60:
        return "Moderate", "#b8860b"
    if peak < 0.80:
        return "High", "#e65100"
    return "Severe", "#b71c1c"


def apply_demo_override(
    sensor_df: pd.DataFrame,
    *,
    pressure_drop_hpa: float,
    lightning_distance_km: float,
    lightning_energy: int,
) -> pd.DataFrame:
    """Apply sidebar values to the latest frame without mutating cached data."""
    overridden = sensor_df.copy()
    latest = overridden.index[-1]
    base_pressure = float(overridden.iloc[0]["pressure"])
    overridden.loc[latest, "pressure"] = max(950.0, base_pressure - pressure_drop_hpa)
    overridden.loc[latest, "lightning_distance_km"] = lightning_distance_km
    overridden.loc[latest, "lightning_energy"] = int(lightning_energy)
    overridden.loc[latest, "timestamp_unix"] = time.time()
    overridden.loc[latest, "timestamp_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    overridden.loc[latest, "source"] = "simulated"
    return overridden


def apply_pressure_only_override(
    sensor_df: pd.DataFrame,
    *,
    pressure_drop_hpa: float,
) -> pd.DataFrame:
    """Simulate only pressure while preserving live AS3935 values and timestamps.

    Unlike ``apply_demo_override``, this does not change lightning distance,
    strike energy, source, or telemetry age. Real AS3935 interrupts therefore
    continue to affect the next dashboard refresh during indoor demonstrations.
    """
    overridden = sensor_df.copy()
    latest = overridden.index[-1]
    base_pressure = float(overridden.loc[latest, "pressure"])
    overridden.loc[latest, "pressure"] = max(950.0, base_pressure - pressure_drop_hpa)
    overridden.loc[latest, "pressure_simulated"] = True
    return overridden


def uses_fallback_pressure(sensor_df: pd.DataFrame, *, tolerance_hpa: float = 0.01) -> bool:
    """Detect the firmware's constant 1013.25 hPa AS3935-only fallback."""
    pressures = pd.to_numeric(sensor_df["pressure"], errors="coerce").to_numpy(dtype=float)
    return bool(
        pressures.size > 0
        and np.all(np.isfinite(pressures))
        and np.all(np.isclose(pressures, 1013.25, atol=tolerance_hpa, rtol=0.0))
    )


def flag_is_true(value: Any) -> bool:
    """Interpret CSV/MQTT boolean flags robustly (NaN, bool, 'true'/'1')."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in {"true", "1", "yes", "on"}


def sensor_status(sensor_df: pd.DataFrame, *, stale_after_seconds: float = 30.0) -> tuple[str, str, float]:
    """Return Live/Stale/Simulated badge text, color, and telemetry age."""
    latest = sensor_df.iloc[-1]
    timestamp = float(latest.get("timestamp_unix", 0.0))
    age = max(0.0, time.time() - timestamp) if timestamp > 0 else float("inf")
    source = str(latest.get("source", "mqtt")).lower()
    if age > stale_after_seconds:
        return "Stale", "#b71c1c", age
    if source == "simulated" or bool(latest.get("simulated", False)):
        return "Simulated", "#6a1b9a", age
    return "Live", "#2e7d32", age


def buffer_health(sensor_df: pd.DataFrame, *, stale_after_seconds: float = 30.0) -> tuple[str, str, float]:
    """Report buffer Live/Stale strictly from the newest Unix timestamp."""
    timestamp = float(sensor_df.iloc[-1].get("timestamp_unix", 0.0))
    age = max(0.0, time.time() - timestamp) if timestamp > 0 else float("inf")
    if age > stale_after_seconds:
        return "Stale", "#b71c1c", age
    return "Live", "#2e7d32", age


def show_live_metrics(sensor_df: pd.DataFrame) -> None:
    """Display live metrics plus independent sensor and buffer health badges."""
    latest = sensor_df.iloc[-1]
    pressure_trend = float(latest["pressure"] - sensor_df.iloc[0]["pressure"])
    distance = float(latest["lightning_distance_km"])
    source_status, _, age = sensor_status(sensor_df)
    buffer_label, buffer_color, age = buffer_health(sensor_df)

    columns = st.columns(4)
    columns[0].metric("Live Temperature", f"{float(latest.get('temperature', np.nan)):.1f} °C")
    columns[1].metric(
        "Live Pressure",
        f"{float(latest['pressure']):.1f} hPa",
        delta=f"{pressure_trend:+.1f} hPa across history",
        delta_color="inverse",
    )
    columns[2].metric("Lightning Distance", "No strike" if distance < 0 else f"{distance:.1f} km")
    columns[3].metric("Strike Energy", f"{int(latest.get('lightning_energy', 0))} (raw)")

    # Fresh MQTT data with non-fallback pressure means both physical sensors are
    # online. Overrides and fallback remain explicit rather than masquerading as
    # live BMP280 hardware. Buffer freshness is independent of simulation source.
    pressure_simulated = bool(sensor_df.get("pressure_simulated", pd.Series(False)).any())
    lightning_simulated = flag_is_true(latest.get("lightning_simulated", False))
    if source_status == "Stale":
        as3935_label, as3935_color = "Offline (stale)", "#b71c1c"
    elif lightning_simulated:
        as3935_label, as3935_color = "Simulated", "#6a1b9a"
    elif source_status == "Simulated":
        as3935_label, as3935_color = "Simulated", "#6a1b9a"
    else:
        as3935_label, as3935_color = "Online", "#2e7d32"

    if source_status == "Stale":
        bmp280_label, bmp280_color = "Offline (stale)", "#b71c1c"
    elif pressure_simulated:
        bmp280_label, bmp280_color = "Simulated pressure", "#6a1b9a"
    elif uses_fallback_pressure(sensor_df):
        bmp280_label, bmp280_color = "Fallback (1013.25 hPa)", "#e65100"
    elif source_status == "Simulated":
        bmp280_label, bmp280_color = "Simulated", "#6a1b9a"
    else:
        bmp280_label, bmp280_color = "Online", "#2e7d32"

    badge_columns = st.columns(3)
    for column, label, value, badge_color in (
        (badge_columns[0], "BMP280", bmp280_label, bmp280_color),
        (badge_columns[1], "AS3935", as3935_label, as3935_color),
        (badge_columns[2], "Buffer", buffer_label, buffer_color),
    ):
        column.markdown(
            f"<div style='padding:0.65rem;border-radius:0.5rem;background:{badge_color};"
            f"color:white;text-align:center;font-size:1.05rem'><b>{label}: {value}</b></div>",
            unsafe_allow_html=True,
        )
    age_text = "unknown" if not np.isfinite(age) else f"{age:.0f} s"
    st.caption(f"Last telemetry age: {age_text} · UTC: {latest.get('timestamp_utc', 'unavailable')}")
    if lightning_simulated:
        st.caption(
            "⚠️ AS3935 lightning values are simulated (calm/distant) because the "
            "physical lightning sensor is not connected."
        )


def show_sensor_trends(sensor_df: pd.DataFrame) -> None:
    """Plot compact rolling pressure/temperature histories above spatial maps."""
    recent = sensor_df.tail(60).copy()
    if "timestamp_utc" in recent.columns:
        timestamps = pd.to_datetime(recent["timestamp_utc"], errors="coerce", utc=True)
        x_values = timestamps.dt.tz_convert(None)
        x_label = "UTC time"
    else:
        x_values = pd.Series(np.arange(len(recent)), index=recent.index)
        x_label = "Recent samples"

    figure, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    axes[0].plot(x_values, recent["pressure"], color="#1565c0", marker="o", markersize=3, linewidth=1.5)
    axes[0].set(title="BMP280 Pressure", ylabel="hPa", xlabel=x_label)
    axes[1].plot(x_values, recent["temperature"], color="#ef6c00", marker="o", markersize=3, linewidth=1.5)
    axes[1].set(title="BMP280 Temperature", ylabel="°C", xlabel=x_label)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.margins(y=0.12)
        axis.tick_params(axis="x", labelrotation=25, labelsize=8)
    figure.suptitle("Live rolling sensor telemetry", fontsize=13)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def main() -> None:
    st.title("⛈️ StormCast AI")
    st.caption("Six-channel ConvLSTM–U-Net | Radar + Satellite + Lightning + CAPE + BMP280 + AS3935")
    st.info("Research / college demonstration only — not an operational weather warning product.")

    with st.sidebar:
        st.header("Demo controls")
        checkpoint_path = st.text_input("Checkpoint", "checkpoints/best_model.pt")
        threshold = st.slider(
            "Warning probability threshold",
            0.05,
            0.999,
            0.50,
            0.001,
            help=(
                "Alert badge shows Low only when the map's peak probability is below "
                "this value. This changes alert sensitivity; it does not change the "
                "underlying forecast. The current checkpoint is saturated near 97-99.9%."
            ),
        )
        iot_buffer_path = st.text_input("IoT telemetry CSV", "data/iot_buffer.csv")
        with st.expander("Indoor Demo Override (Optional)", expanded=False):
            demo_override = st.checkbox("Override latest telemetry", value=False)
            pressure_drop = st.slider("Manual pressure drop (hPa)", 0.0, 35.0, 12.0, 0.5)
            demo_distance = st.slider("Lightning distance (km; -1 = none)", -1.0, 40.0, 8.0, 0.5)
            demo_energy = st.slider("Strike energy (raw AS3935 value)", 0, 10000, 450, 50)
            simulate_pressure_drop = st.checkbox(
                "Simulate Pressure Drop Alongside Live AS3935",
                value=False,
                disabled=demo_override,
                help="Changes only pressure; real AS3935 strikes and timestamps continue from the ESP32.",
            )
        st.markdown("**Forecast metrics**")
        st.caption("CSI = hits / (hits + false alarms + misses)")

    if not Path(checkpoint_path).exists():
        st.error(f"Checkpoint not found: `{checkpoint_path}`")
        st.code("python train.py --samples 512 --epochs 20\nstreamlit run app.py", language="bash")
        st.stop()
    try:
        model, dataset, test_indices, config, device = load_demo(checkpoint_path)
    except Exception as error:
        st.exception(error)
        st.stop()

    st.sidebar.caption(f"Inference device: `{device}`")
    lead_minutes = int(config.get("t_lead", 6)) * 5
    st.sidebar.caption(f"Forecast lead: **{lead_minutes} minutes** ({config.get('t_lead', 6)} steps)")

    source = st.radio(
        "Scenario source",
        ("Held-out test storm", "Upload sample", LIVE_SOURCE),
        horizontal=True,
    )
    test_set = Subset(dataset, test_indices)
    sensor_df: pd.DataFrame | None = None

    if source == "Upload sample":
        uploaded = st.file_uploader(
            "Upload .npz or xarray-compatible .nc/.h5", type=("npz", "nc", "nc4", "h5", "hdf5")
        )
        if uploaded is None:
            st.write("Upload a sample to enable inference, or choose another scenario source.")
            st.stop()
        try:
            inputs, target = read_upload(uploaded, config)
        except Exception as error:
            st.error(f"Could not read upload: {error}")
            st.stop()
    else:
        selector_label = "Select a test storm scenario" if source == "Held-out test storm" else "Select held-out background storm"
        scenario = st.selectbox(
            selector_label,
            options=list(range(len(test_indices))),
            format_func=lambda index: f"Storm {index:03d} · source scenario {test_indices[index]}",
        )
        background_tensor, target_tensor = test_set[scenario]
        background = background_tensor.numpy()
        target = target_tensor[0].numpy()
        if source == "Held-out test storm":
            inputs = background
        else:
            if st.button("Refresh Sensor Data", type="primary"):
                st.rerun()
            try:
                sensor_df = read_iot_buffer(
                    iot_buffer_path,
                    int(config.get("t_in", 6)),
                    allow_fallback=demo_override,
                )
                if demo_override:
                    sensor_df = apply_demo_override(
                        sensor_df,
                        pressure_drop_hpa=pressure_drop,
                        lightning_distance_km=demo_distance,
                        lightning_energy=demo_energy,
                    )
                elif simulate_pressure_drop:
                    sensor_df = apply_pressure_only_override(
                        sensor_df,
                        pressure_drop_hpa=pressure_drop,
                    )
                inputs = fuse_live_iot_with_background(background, sensor_df)
            except (OSError, ValueError) as error:
                st.error(str(error))
                st.code("python iot_mqtt_client.py --simulate", language="bash")
                st.write("Or enable **Indoor Demo Override (Optional) → Override latest telemetry** in the sidebar.")
                st.stop()
            show_live_metrics(sensor_df)
            show_sensor_trends(sensor_df)

    st.subheader("1 · Inspect the six input channels")
    frame = st.slider(
        "Past-frame time slider",
        min_value=0,
        max_value=inputs.shape[0] - 1,
        value=inputs.shape[0] - 1,
        help="t-5 is the oldest frame and t0 is the latest observation for the default T_in=6.",
    )
    st.caption(f"Selected frame: **t-{inputs.shape[0] - 1 - frame}** · channel order: {', '.join(CHANNEL_NAMES)}")
    show_input_frames(inputs, frame)

    st.subheader(f"2 · Live {lead_minutes}-minute forecast")
    batch = torch.from_numpy(inputs[None]).float().to(device)  # (1,T,6,H,W)
    try:
        with torch.no_grad():
            probability = model.predict_proba(batch)[0, 0].cpu().numpy()
    except ValueError as error:
        st.error(f"{error}. This dashboard requires a newly trained six-channel checkpoint.")
        st.stop()
    label, color = alert_badge(probability, threshold)
    peak = float(probability.max())
    warning_area = float((probability >= threshold).mean() * 100.0)
    st.markdown(
        f"<div style='display:inline-block;padding:0.65rem 1.2rem;border-radius:0.6rem;"
        f"background:{color};color:white;font-size:1.35rem;font-weight:700'>Alert: {label}</div>",
        unsafe_allow_html=True,
    )
    metric_columns = st.columns(5)
    metric_columns[0].metric("Peak probability", f"{peak:.1%}")
    metric_columns[1].metric("Warning area", f"{warning_area:.2f}%")
    scores = contingency_metrics(probability, target, threshold)
    metric_columns[2].metric("CSI", f"{scores['CSI']:.3f}")
    metric_columns[3].metric("POD", f"{scores['POD']:.3f}")
    metric_columns[4].metric("FAR", f"{scores['FAR']:.3f}")
    show_forecast_maps(probability, target, threshold)
    st.caption(
        f"Contingency table at p ≥ {threshold:.2f}: TP={scores['tp']}, FP={scores['fp']}, "
        f"FN={scores['fn']}, TN={scores['tn']}. Metrics use the selected background scenario's truth."
    )


if __name__ == "__main__":
    main()
