"""Spatiotemporal weather datasets with BMP280/AS3935 sensor fusion.

The public sample contract is:
    X: float32 (T_in, 6, H, W), normalized to [0, 1]
    Y: float32 (1, H, W), a binary future hazard mask

Synthetic frames represent five-minute observations by default.  Thus T_lead=6
is a 30-minute forecast and T_lead=12 is a 60-minute forecast.  Real files can
use any cadence; the caller is responsible for choosing T_lead accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset, Subset

CHANNEL_NAMES: tuple[str, ...] = (
    "radar_reflectivity",
    "satellite_ir",
    "lightning_density",
    "nwp_cape",
    "iot_pressure",
    "iot_lightning_proximity",
)
BACKGROUND_CHANNEL_NAMES = CHANNEL_NAMES[:4]
MAX_LIGHTNING_DENSITY = 20.0
GRID_CELL_KM = 2.0
DEFAULT_IOT_PRESSURE_HPA = 1013.25
IOT_REQUIRED_COLUMNS = ("pressure", "lightning_distance_km")

# Alternative names make the NetCDF hook useful without renaming every file.
DEFAULT_VARIABLE_MAP: dict[str, tuple[str, ...]] = {
    "radar_reflectivity": ("radar_reflectivity", "reflectivity", "dbz", "radar", "vil"),
    "satellite_ir": ("satellite_ir", "ir_brightness_temperature", "bt_ir", "ir", "tbb"),
    "lightning_density": ("lightning_density", "flash_extent_density", "flashes", "lightning"),
    "nwp_cape": ("nwp_cape", "cape", "convective_available_potential_energy"),
}
DEFAULT_TARGET_NAMES = ("target", "hazard", "future_lightning", "lightning_target", "y")


# ---------------------------------------------------------------------------
# Physical-unit normalization (shared by synthetic and real data)
# ---------------------------------------------------------------------------
def normalize_radar(reflectivity_dbz: np.ndarray) -> np.ndarray:
    """Map -10..75 dBZ to [0, 1]."""
    return np.clip((reflectivity_dbz + 10.0) / 85.0, 0.0, 1.0).astype(np.float32)


def denormalize_radar(value: np.ndarray) -> np.ndarray:
    """Convert normalized radar values back to dBZ for plots."""
    return value * 85.0 - 10.0


def normalize_satellite_ir(brightness_temperature_k: np.ndarray) -> np.ndarray:
    """Invert 180..330 K cloud-top temperature so cold tops approach one."""
    return np.clip((330.0 - brightness_temperature_k) / 150.0, 0.0, 1.0).astype(np.float32)


def denormalize_satellite_ir(value: np.ndarray) -> np.ndarray:
    """Convert inverted IR values back to approximate Kelvin for plots."""
    return 330.0 - value * 150.0


def normalize_lightning(flash_density: np.ndarray) -> np.ndarray:
    """Log-compress 0..20 flashes/grid-cell/frame into [0, 1]."""
    density = np.clip(flash_density, 0.0, MAX_LIGHTNING_DENSITY)
    return (np.log1p(density) / np.log1p(MAX_LIGHTNING_DENSITY)).astype(np.float32)


def normalize_cape(cape_j_kg: np.ndarray) -> np.ndarray:
    """Map 0..4000 J/kg CAPE to [0, 1]."""
    return np.clip(cape_j_kg / 4000.0, 0.0, 1.0).astype(np.float32)


def normalize_iot_pressure(pressure_hpa: np.ndarray | float) -> np.ndarray:
    """Map BMP280 surface pressure from 950..1050 hPa to [0, 1]."""
    return np.clip((np.asarray(pressure_hpa, dtype=np.float32) - 950.0) / 100.0, 0.0, 1.0).astype(np.float32)


def denormalize_iot_pressure(value: np.ndarray) -> np.ndarray:
    """Convert normalized pressure back to hPa for dashboard plots."""
    return np.asarray(value) * 100.0 + 950.0


def iot_lightning_proximity_field(
    distance_km: float,
    height: int,
    width: int,
    *,
    sigma_cells: float | None = None,
) -> np.ndarray:
    """Create the AS3935 distance-decay field centered on the physical node.

    The field is exactly zero for no strike (negative/non-finite distance).
    Otherwise it is ``exp(-distance/25 km)`` multiplied by a Gaussian centered
    at ``(H//2, W//2)``.  The returned array is normalized to [0,1].
    """
    if not np.isfinite(distance_km) or distance_km < 0.0:
        return np.zeros((height, width), dtype=np.float32)
    if sigma_cells is None:
        sigma_cells = max(2.0, min(height, width) / 16.0)
    if sigma_cells <= 0.0:
        raise ValueError("sigma_cells must be positive")
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radius_squared = (yy - height // 2) ** 2 + (xx - width // 2) ** 2
    spatial = np.exp(-radius_squared / (2.0 * sigma_cells**2))
    amplitude = np.exp(-float(distance_km) / 25.0)
    return np.clip(amplitude * spatial, 0.0, 1.0).astype(np.float32)


def ensure_six_channels(inputs: np.ndarray) -> np.ndarray:
    """Upgrade ``(T,4,H,W)`` backgrounds with neutral IoT fields if needed."""
    if inputs.ndim != 4 or inputs.shape[1] not in {4, 6}:
        raise ValueError(f"Expected (T,4,H,W) or (T,6,H,W), got {inputs.shape}")
    if inputs.shape[1] == 6:
        return np.ascontiguousarray(inputs, dtype=np.float32)
    time, _, height, width = inputs.shape
    pressure = np.full(
        (time, 1, height, width),
        float(normalize_iot_pressure(DEFAULT_IOT_PRESSURE_HPA)),
        dtype=np.float32,
    )
    proximity = np.zeros((time, 1, height, width), dtype=np.float32)
    return np.concatenate((inputs, pressure, proximity), axis=1).astype(np.float32)


def _pad_sensor_rows(sensor_df: pd.DataFrame, t_in: int) -> pd.DataFrame:
    """Select newest rows in chronological order and prepend the oldest if short."""
    if t_in <= 0:
        raise ValueError("t_in must be positive")
    if sensor_df.empty:
        raise ValueError("Sensor data is empty")
    missing = [column for column in IOT_REQUIRED_COLUMNS if column not in sensor_df.columns]
    if missing:
        raise ValueError(f"Sensor data is missing required columns: {missing}")
    recent = sensor_df.tail(t_in).copy()
    if len(recent) < t_in:
        # Backward padding replicates the oldest known state before observed history.
        padding = pd.DataFrame([recent.iloc[0].to_dict()] * (t_in - len(recent)))
        recent = pd.concat((padding, recent), ignore_index=True)
    return recent.reset_index(drop=True)


def read_iot_buffer(
    csv_path: str | Path = "data/iot_buffer.csv",
    t_in: int = 6,
    *,
    allow_fallback: bool = False,
) -> pd.DataFrame:
    """Read the newest ``t_in`` telemetry rows with backward history padding.

    The MQTT writer uses atomic replacement, so readers never see a partial CSV.
    A missing file raises a clear error unless ``allow_fallback=True``; the
    optional fallback is a motionless, no-strike simulated station for demos.
    """
    path = Path(csv_path)
    if not path.exists():
        if not allow_fallback:
            raise FileNotFoundError(
                f"IoT buffer not found: {path}. Start `python iot_mqtt_client.py` "
                "or `python iot_mqtt_client.py --simulate`."
            )
        now = pd.Timestamp.now(tz="UTC")
        return pd.DataFrame(
            {
                "temperature": [28.0] * t_in,
                "pressure": [DEFAULT_IOT_PRESSURE_HPA] * t_in,
                "lightning_distance_km": [-1.0] * t_in,
                "lightning_energy": [0] * t_in,
                "timestamp_utc": [(now - pd.Timedelta(seconds=5 * (t_in - 1 - i))).isoformat() for i in range(t_in)],
                "timestamp_unix": [(now - pd.Timedelta(seconds=5 * (t_in - 1 - i))).timestamp() for i in range(t_in)],
                "source": ["simulated"] * t_in,
            }
        )
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"IoT buffer is empty or unreadable: {path}") from error
    if frame.empty:
        raise ValueError(f"IoT buffer contains no telemetry rows: {path}")
    missing = [column for column in IOT_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"IoT buffer {path} is missing columns: {missing}")
    if "timestamp_unix" in frame.columns:
        frame = frame.sort_values("timestamp_unix", kind="stable")
    return _pad_sensor_rows(frame, t_in)


def fuse_live_iot_with_background(
    background_x: np.ndarray | torch.Tensor,
    sensor_df: pd.DataFrame,
) -> np.ndarray:
    """Overwrite channels 4/5 with BMP280 and AS3935 fields.

    ``background_x`` is ``(T,4,H,W)`` or ``(T,6,H,W)``.  The first four
    channels are never modified; a new six-channel float32 array is returned.
    """
    if isinstance(background_x, torch.Tensor):
        background = background_x.detach().cpu().numpy()
    else:
        background = np.asarray(background_x)
    fused = ensure_six_channels(np.clip(background, 0.0, 1.0).astype(np.float32)).copy()
    sensor_rows = _pad_sensor_rows(sensor_df, fused.shape[0])
    height, width = fused.shape[-2:]
    for time_index, (_, row) in enumerate(sensor_rows.iterrows()):
        pressure = float(row["pressure"])
        distance = float(row["lightning_distance_km"])
        if not np.isfinite(pressure):
            raise ValueError(f"Invalid BMP280 pressure at sensor row {time_index}")
        fused[time_index, 4, :, :] = float(normalize_iot_pressure(pressure))
        fused[time_index, 5] = iot_lightning_proximity_field(distance, height, width)
    return np.ascontiguousarray(fused, dtype=np.float32)


def normalize_channels(channels: Mapping[str, np.ndarray]) -> np.ndarray:
    """Normalize 2-D fields to ``(4,H,W)`` or time series to ``(T,4,H,W)``."""
    normalized = [
        normalize_radar(channels["radar_reflectivity"]),
        normalize_satellite_ir(channels["satellite_ir"]),
        normalize_lightning(channels["lightning_density"]),
        normalize_cape(channels["nwp_cape"]),
    ]
    if normalized[0].ndim == 2:
        return np.stack(normalized, axis=0).astype(np.float32)  # (4,H,W)
    if normalized[0].ndim == 3:
        return np.stack(normalized, axis=1).astype(np.float32)  # (T,4,H,W)
    raise ValueError("Each channel must have shape (H,W) or (time,H,W)")


# ---------------------------------------------------------------------------
# Physics-inspired synthetic nowcasting sequences
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _StormCell:
    """Lagrangian cell parameters; positions and velocities are in pixels."""

    x: float
    y: float
    vx: float
    vy: float
    birth: int
    lifetime: int
    growth_time: float
    peak_age: float
    decay_time: float
    width: float
    strength: float


def _environmental_field(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """Create smooth synoptic-scale CAPE structure without a SciPy dependency."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    field = np.zeros((height, width), dtype=np.float32)
    for _ in range(6):
        cx = rng.uniform(0.0, width)
        cy = rng.uniform(0.0, height)
        sx = rng.uniform(width * 0.18, width * 0.60)
        sy = rng.uniform(height * 0.18, height * 0.60)
        field += rng.uniform(0.15, 0.50) * np.exp(
            -((xx - cx) ** 2 / (2.0 * sx**2) + (yy - cy) ** 2 / (2.0 * sy**2))
        )
    # A weak large-scale gradient prevents every environment from being isotropic.
    field += rng.uniform(-0.15, 0.15) * xx / width
    field += rng.uniform(-0.15, 0.15) * yy / height
    return np.clip(field, 0.0, 1.0)


def _make_cells(
    rng: np.random.Generator, height: int, width: int, total_frames: int, t_in: int, t_lead: int
) -> list[_StormCell]:
    """Initialize a multi-cell system with one persistent, trackable primary cell."""
    wind_x = rng.normal(0.30, 0.12)
    wind_y = rng.normal(0.10, 0.12)
    cells: list[_StormCell] = []
    count = int(rng.integers(4, 8))
    for index in range(count):
        primary = index == 0
        birth = int(rng.integers(-6, -1)) if primary else int(rng.integers(-5, total_frames - 2))
        peak_age = float(t_in + 0.35 * t_lead + rng.uniform(-1.0, 2.0)) if primary else rng.uniform(3, 10)
        lifetime = max(
            int(peak_age + rng.uniform(5, 12)),
            total_frames - birth + (2 if primary else -2),
        )
        cells.append(
            _StormCell(
                x=rng.uniform(width * 0.25, width * 0.70) if primary else rng.uniform(5, width - 5),
                y=rng.uniform(height * 0.25, height * 0.70) if primary else rng.uniform(5, height - 5),
                vx=wind_x + rng.normal(0.0, 0.14),
                vy=wind_y + rng.normal(0.0, 0.14),
                birth=birth,
                lifetime=lifetime,
                growth_time=rng.uniform(1.0, 3.0),
                peak_age=max(2.0, peak_age),
                decay_time=rng.uniform(3.0, 8.0),
                width=rng.uniform(2.0, 4.5) * (height / 64.0),
                strength=rng.uniform(0.90, 1.30) if primary else rng.uniform(0.45, 1.10),
            )
        )
    return cells


def generate_synthetic_sequence(
    index: int,
    *,
    t_in: int = 6,
    t_lead: int = 6,
    height: int = 64,
    width: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one deterministic, advecting multi-cell storm and future target.

    Cells grow, travel with a shared wind plus cell-scale perturbations, broaden,
    and decay.  Radar, cold IR tops, lightning, and CAPE are generated from the
    same latent convection field.  The target uses *future observed flashes* and
    severe-convection thresholds, so it is correlated with—but not identical to—
    the input channels.

    A virtual BMP280/AS3935 station is fixed at the grid center.  Pressure falls
    as convective outflow approaches it, while AS3935 proximity follows the
    nearest active lightning cell at a two-kilometre grid-cell scale.

    Returns:
        sequence: ``(T_in + T_lead, 6, H, W)`` normalized observations.
        target: ``(H, W)`` binary mask at ``T_in - 1 + T_lead``.
    """
    if min(t_in, t_lead, height, width) <= 0:
        raise ValueError("t_in, t_lead, height, and width must be positive")

    # A large prime avoids correlated random streams between adjacent scenarios.
    rng = np.random.default_rng(seed + index * 1_000_003)
    total_frames = t_in + t_lead
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cells = _make_cells(rng, height, width, total_frames, t_in, t_lead)
    environment = _environmental_field(rng, height, width)

    # Broad CAPE anomalies are tied to the initiation region, not each future flash.
    cape_base = 650.0 + 2450.0 * environment
    for cell in cells:
        cape_base += 450.0 * np.exp(
            -((xx - cell.x) ** 2 + (yy - cell.y) ** 2) / (2.0 * (height * 0.20) ** 2)
        )
    cape_base = np.clip(cape_base, 250.0, 4000.0)
    station_x, station_y = width // 2, height // 2
    synoptic_pressure = 1013.25 + 5.0 * (float(environment.mean()) - 0.5)
    synoptic_pressure -= 2.0 * (float(cape_base.mean()) - 1800.0) / 1000.0

    normalized_frames: list[np.ndarray] = []
    future_target: np.ndarray | None = None
    target_time = t_in - 1 + t_lead

    for frame in range(total_frames):
        convection = np.zeros((height, width), dtype=np.float32)
        anvil = np.zeros_like(convection)
        convective_pressure_drop = 0.0
        nearest_lightning_km = -1.0
        for cell in cells:
            age = frame - cell.birth
            if age < 0 or age > cell.lifetime:
                continue
            growth = 1.0 - np.exp(-age / cell.growth_time)
            decay = np.exp(-max(age - cell.peak_age, 0.0) / cell.decay_time)
            amplitude = cell.strength * growth * decay
            amplitude *= 1.0 + 0.08 * np.sin(0.9 * age + cell.x)
            cx = cell.x + cell.vx * age
            cy = cell.y + cell.vy * age
            sigma = cell.width * (1.0 + 0.025 * max(age, 0))
            distance = (xx - cx) ** 2 + (yy - cy) ** 2
            core = amplitude * np.exp(-distance / (2.0 * sigma**2))
            convection += core
            anvil += amplitude * np.exp(-distance / (2.0 * (1.8 * sigma) ** 2))

            # Mesoscale pressure perturbation is broader than the radar core.
            station_r2 = (station_x - cx) ** 2 + (station_y - cy) ** 2
            convective_pressure_drop += 13.0 * amplitude * np.exp(
                -station_r2 / (2.0 * (2.8 * sigma) ** 2)
            )
            station_distance_km = float(np.sqrt(station_r2) * GRID_CELL_KM)
            if amplitude >= 0.28 and station_distance_km <= 80.0:
                if nearest_lightning_km < 0.0 or station_distance_km < nearest_lightning_km:
                    nearest_lightning_km = station_distance_km

        # CAPE evolves slowly compared with radar-scale convection.
        cape = np.clip(cape_base + rng.normal(0.0, 35.0, (height, width)), 0.0, 4000.0)
        instability = np.clip((cape - 600.0) / 2600.0, 0.03, 1.0)
        radar = 4.0 + 68.0 * np.clip(convection * (0.45 + 0.75 * instability), 0.0, 1.15)
        radar += rng.normal(0.0, 1.0, (height, width))
        radar = np.clip(radar, -10.0, 75.0)

        cloud_top = np.clip(0.72 * convection + 0.34 * anvil, 0.0, 1.35)
        satellite = 291.0 - 102.0 * cloud_top
        satellite += rng.normal(0.0, 2.0, (height, width))
        satellite = np.clip(satellite, 180.0, 330.0)

        # Poisson sampling represents discrete flashes while preserving a smooth rate.
        flash_rate = 14.0 * np.clip((radar - 27.0) / 38.0, 0.0, 1.0) ** 1.5
        flash_rate *= np.clip((288.0 - satellite) / 85.0, 0.0, 1.0) ** 1.2
        flash_rate *= instability
        lightning = rng.poisson(flash_rate).astype(np.float32)

        background = normalize_channels(
            {
                "radar_reflectivity": radar,
                "satellite_ir": satellite,
                "lightning_density": lightning,
                "nwp_cape": cape,
            }
        )  # (4,H,W)
        # BMP280 reports one surface value, broadcast uniformly over the grid.
        pressure_hpa = synoptic_pressure - convective_pressure_drop + rng.normal(0.0, 0.35)
        pressure_hpa = float(np.clip(pressure_hpa, 950.0, 1050.0))
        pressure_field = np.full(
            (1, height, width), float(normalize_iot_pressure(pressure_hpa)), dtype=np.float32
        )
        proximity_field = iot_lightning_proximity_field(
            nearest_lightning_km, height, width
        )[None]  # (1,H,W), centered at the virtual station
        normalized_frames.append(np.concatenate((background, pressure_field, proximity_field), axis=0))

        if frame == target_time:
            lightning_occurrence = (lightning > 0) & (radar >= 30.0) & (cape >= 900.0)
            severe_core = (radar >= 50.0) & (satellite <= 220.0) & (cape >= 1400.0)
            future_target = (lightning_occurrence | severe_core).astype(np.float32)

    if future_target is None:  # Defensive: target_time is inside the loop by construction.
        raise RuntimeError("The synthetic target frame was not generated")
    return np.stack(normalized_frames).astype(np.float32), future_target


# ---------------------------------------------------------------------------
# Real xarray/NetCDF/HDF5 adapter
# ---------------------------------------------------------------------------
def _find_name(available: Sequence[str], candidates: Sequence[str]) -> str | None:
    """Find exact names first, then case-insensitive matches."""
    for name in candidates:
        if name in available:
            return name
    lookup = {name.lower(): name for name in available}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def _time_y_x(array: xr.DataArray) -> np.ndarray:
    """Convert common xarray dimension conventions to ``(time, y, x)``."""
    if array.ndim == 2:
        return np.asarray(array.values, dtype=np.float32)[None, ...]
    if array.ndim != 3:
        raise ValueError(f"Expected a 2-D or 3-D variable, got {array.dims}")

    time_dim = next((d for d in array.dims if d.lower() in {"time", "t", "valid_time", "frame"}), None)
    y_dim = next((d for d in array.dims if d.lower() in {"y", "lat", "latitude", "row"}), None)
    x_dim = next((d for d in array.dims if d.lower() in {"x", "lon", "longitude", "col"}), None)
    if time_dim is None:
        time_dim = array.dims[0]
    remaining = [d for d in array.dims if d != time_dim]
    if y_dim is None or x_dim is None:
        y_dim, x_dim = remaining[-2:]
    return np.asarray(array.transpose(time_dim, y_dim, x_dim).values, dtype=np.float32)


def _resize(array: np.ndarray, height: int, width: int, *, nearest: bool = False) -> np.ndarray:
    """Resize ``(T,H,W)`` arrays using bilinear inputs/nearest-neighbour targets."""
    if array.shape[-2:] == (height, width):
        return np.ascontiguousarray(array, dtype=np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(array))[:, None]  # (T,1,H,W)
    mode = "nearest" if nearest else "bilinear"
    kwargs: dict[str, Any] = {} if nearest else {"align_corners": False}
    resized = torch.nn.functional.interpolate(tensor, size=(height, width), mode=mode, **kwargs)
    return resized[:, 0].numpy().astype(np.float32)


def load_real_file(
    path: str | Path,
    *,
    variable_map: Mapping[str, str | Sequence[str]] | None = None,
    target_variable: str | None = None,
    height: int = 64,
    width: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Load physical-unit variables from NetCDF/HDF5 through xarray.

    Each input variable must have dimensions ``(time, y, x)``; ``lat/lon`` and
    other common dimension names are recognized.  If no explicit target exists,
    nonzero lightning density at each time becomes that time's target.  An
    explicit target may be time-aligned or a single ``(H,W)`` map (the latter is
    primarily useful for uploaded dashboard samples).
    """
    path = Path(path)
    candidates: dict[str, Sequence[str]] = {}
    for channel in BACKGROUND_CHANNEL_NAMES:
        configured = (variable_map or {}).get(channel, DEFAULT_VARIABLE_MAP[channel])
        candidates[channel] = (configured,) if isinstance(configured, str) else tuple(configured)

    # h5netcdf handles both NetCDF-4/HDF5 and many gridded HDF5 exports.
    opener: dict[str, Any] = {} if path.suffix.lower() in {".nc", ".nc4"} else {"engine": "h5netcdf"}
    with xr.open_dataset(path, **opener) as ds:
        raw: dict[str, np.ndarray] = {}
        for channel in BACKGROUND_CHANNEL_NAMES:
            name = _find_name(list(ds.data_vars), candidates[channel])
            if name is None:
                raise KeyError(f"Missing {channel!r}. Tried: {list(candidates[channel])}")
            raw[channel] = _time_y_x(ds[name])

        target_names = (target_variable,) if target_variable else DEFAULT_TARGET_NAMES
        target_name = _find_name(list(ds.data_vars), tuple(n for n in target_names if n))
        if target_name is not None:
            targets = (_time_y_x(ds[target_name]) > 0).astype(np.float32)
        else:
            targets = (raw["lightning_density"] > 0).astype(np.float32)

    lengths = {values.shape[0] for values in raw.values()}
    if len(lengths) != 1:
        raise ValueError(f"Input variables have inconsistent time lengths: {lengths}")
    if targets.shape[0] not in {1, lengths.pop()}:
        raise ValueError("Target must have one frame or the same time length as the inputs")

    inputs = normalize_channels(raw)  # (time,4,H,W), before spatial resizing
    inputs = np.stack([_resize(inputs[:, c], height, width) for c in range(4)], axis=1)
    # Real background files remain valid: live/default IoT fields are appended.
    inputs = ensure_six_channels(inputs)
    targets = _resize(targets, height, width, nearest=True)
    targets = (targets > 0.5).astype(np.float32)
    return np.ascontiguousarray(inputs), np.ascontiguousarray(targets)


def load_npz_arrays(path_or_file: str | Path | Any) -> tuple[np.ndarray, np.ndarray]:
    """Read an NPZ with ``X``/``inputs`` and ``Y``/``target`` arrays.

    X must be ``(time,4,H,W)`` or ``(time,6,H,W)`` and normalized to [0,1].
    Four-channel inputs receive neutral IoT channels. Y can be ``(H,W)``,
    ``(time,H,W)``, or have a singleton channel dimension.
    """
    with np.load(path_or_file, allow_pickle=False) as data:
        x_key = next((key for key in ("X", "x", "inputs") if key in data), None)
        y_key = next((key for key in ("Y", "y", "target", "targets") if key in data), None)
        if x_key is None or y_key is None:
            raise KeyError("NPZ uploads require X/inputs and Y/target arrays")
        inputs = np.asarray(data[x_key], dtype=np.float32)
        targets = np.asarray(data[y_key], dtype=np.float32).squeeze()

    if inputs.ndim != 4 or inputs.shape[1] not in {4, 6}:
        raise ValueError("X must have shape (time, 4, H, W) or (time, 6, H, W)")
    if targets.ndim == 2:
        targets = targets[None]
    if targets.ndim != 3:
        raise ValueError("Y must have shape (H,W) or (time,H,W)")
    if targets.shape[-2:] != inputs.shape[-2:]:
        raise ValueError("X and Y spatial dimensions must agree")
    inputs = ensure_six_channels(np.clip(inputs, 0.0, 1.0))
    return inputs, (targets > 0.5).astype(np.float32)


class StormDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Synthetic or real spatiotemporal storm windows.

    Args:
        mode: ``"synthetic"`` or ``"real"``.
        num_samples: Number of synthetic scenarios (ignored in real mode).
        data_root: Directory containing real ``.nc/.nc4/.h5/.hdf5`` files.
        variable_map: Optional real-file channel-to-variable mapping.
        target_variable: Optional time-aligned binary future hazard variable.
    """

    def __init__(
        self,
        mode: str = "synthetic",
        num_samples: int = 512,
        t_in: int = 6,
        t_lead: int = 6,
        height: int = 64,
        width: int = 64,
        seed: int = 42,
        data_root: str | Path | None = None,
        variable_map: Mapping[str, str | Sequence[str]] | None = None,
        target_variable: str | None = None,
    ) -> None:
        super().__init__()
        if mode not in {"synthetic", "real"}:
            raise ValueError("mode must be 'synthetic' or 'real'")
        self.mode = mode
        self.num_samples = num_samples
        self.t_in = t_in
        self.t_lead = t_lead
        self.height = height
        self.width = width
        self.seed = seed
        self.data_root = str(data_root) if data_root is not None else None
        self.variable_map = dict(variable_map) if variable_map is not None else None
        self.target_variable = target_variable
        self._real_sequences: list[tuple[np.ndarray, np.ndarray]] = []
        self._windows: list[tuple[int, int]] = []

        if mode == "real":
            if data_root is None:
                raise ValueError("data_root is required in real mode")
            files = sorted(
                path
                for pattern in ("*.nc", "*.nc4", "*.h5", "*.hdf5")
                for path in Path(data_root).glob(pattern)
            )
            if not files:
                raise FileNotFoundError(f"No NetCDF/HDF5 files found under {data_root}")
            for path in files:
                inputs, targets = load_real_file(
                    path,
                    variable_map=variable_map,
                    target_variable=target_variable,
                    height=height,
                    width=width,
                )
                if targets.shape[0] != inputs.shape[0]:
                    raise ValueError(f"{path}: training requires a time-aligned target variable")
                self._real_sequences.append((inputs, targets))
                # start + T_in - 1 + T_lead is the target's exact time index.
                for start in range(inputs.shape[0] - t_in - t_lead + 1):
                    self._windows.append((len(self._real_sequences) - 1, start))
            if not self._windows:
                raise ValueError("Real files have no complete T_in + T_lead windows")

    def __len__(self) -> int:
        return len(self._windows) if self.mode == "real" else self.num_samples

    def get_numpy(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return X ``(T_in,6,H,W)`` and Y ``(H,W)`` without tensor conversion."""
        if self.mode == "synthetic":
            sequence, target = generate_synthetic_sequence(
                index,
                t_in=self.t_in,
                t_lead=self.t_lead,
                height=self.height,
                width=self.width,
                seed=self.seed,
            )
            return sequence[: self.t_in], target
        file_index, start = self._windows[index]
        inputs, targets = self._real_sequences[file_index]
        target_index = start + self.t_in - 1 + self.t_lead
        return (
            np.ascontiguousarray(inputs[start : start + self.t_in]),
            np.ascontiguousarray(targets[target_index]),
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, target = self.get_numpy(index)
        # Add the target channel: (H,W) -> (1,H,W).
        return torch.from_numpy(inputs).float(), torch.from_numpy(target[None]).float()

    def config(self) -> dict[str, Any]:
        """Serializable settings stored in checkpoints for exact reproduction."""
        return {
            "mode": self.mode,
            "num_samples": self.num_samples,
            "t_in": self.t_in,
            "t_lead": self.t_lead,
            "height": self.height,
            "width": self.width,
            "seed": self.seed,
            "data_root": self.data_root,
            "variable_map": self.variable_map,
            "target_variable": self.target_variable,
        }


def split_indices(
    size: int, *, val_fraction: float = 0.15, test_fraction: float = 0.15, seed: int = 42
) -> dict[str, list[int]]:
    """Create deterministic, disjoint scenario-level train/validation/test indices."""
    if size < 3:
        raise ValueError("At least three samples are needed for train/validation/test splits")
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Fractions must be positive and sum to less than one")
    permutation = np.random.default_rng(seed).permutation(size)
    n_test = max(1, int(round(size * test_fraction)))
    n_val = max(1, int(round(size * val_fraction)))
    return {
        "test": permutation[:n_test].tolist(),
        "val": permutation[n_test : n_test + n_val].tolist(),
        "train": permutation[n_test + n_val :].tolist(),
    }


def make_splits(
    dataset: StormDataset, *, val_fraction: float = 0.15, test_fraction: float = 0.15, seed: int = 42
) -> tuple[Subset[tuple[torch.Tensor, torch.Tensor]], ...]:
    """Return train, validation, and test ``Subset`` objects in that order."""
    indices = split_indices(len(dataset), val_fraction=val_fraction, test_fraction=test_fraction, seed=seed)
    return tuple(Subset(dataset, indices[name]) for name in ("train", "val", "test"))  # type: ignore[return-value]
