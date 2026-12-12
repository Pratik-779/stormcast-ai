---
title: StormCast AI
emoji: ⛈️
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
tags:
- streamlit
- pytorch
- nowcasting
- weather
---

# StormCast AI — Multimodal Thunderstorm & Lightning Nowcasting

A GPU-accelerated PyTorch + ESP32 project that fuses **radar reflectivity**, **inverted satellite IR**, **gridded lightning**, **NWP CAPE**, **BMP280 pressure**, and **AS3935 lightning proximity** to estimate a binary lightning/severe-storm hazard mask on a 2-D grid. All original software-only modes remain available.

> **Scope:** this is a college engineering/research demonstration, not an operational weather-warning system. Real deployment requires calibrated observations, quality control, geolocation, temporal alignment, independent case studies, and meteorological validation.

## Project layout

| File | Responsibility |
|---|---|
| `dataset.py` | Six-channel synthetic generator, IoT normalization/fusion, rolling CSV reader, xarray/NetCDF/HDF5 adapter, reproducible splits |
| `model.py` | Four-level ConvLSTM–U-Net, GroupNorm/GELU blocks, probability helper, checkpoint utilities |
| `train.py` | Hybrid focal + Dice loss, AdamW, cosine annealing, gradient clipping, CUDA AMP, best checkpoint and loss curve |
| `evaluate.py` | CSI, POD, FAR at multiple thresholds, Brier score, PR-AUC (average precision), verification figure |
| `verify_model.py` | Held-out persistence comparison, controlled six-channel hardware sensitivity, NPZ demo export |
| `app.py` | Streamlit scenario/upload/live-hardware demo, six-channel inspector, sensor health, manual strike simulator |
| `iot_mqtt_client.py` | Validated paho 1.x/2.x MQTT subscriber, thread-safe atomic rolling CSV, approaching-storm publisher |
| `launch_system.py` | One-command checkpoint/IP/broker diagnostics and managed MQTT + Streamlit startup |
| `HARDWARE_SETUP.md` | Complete wiring, Arduino, Mosquitto LAN, live verification, and troubleshooting runbook |
| `firmware/esp32_weather_node/esp32_weather_node.ino` | ESP32 shared-I²C BMP280 + AS3935 firmware with periodic and interrupt-driven MQTT publishing |

## 1. Installation

Use a virtual environment with Python 3.10+ (3.11/3.12 recommended). Install a CUDA-enabled PyTorch build appropriate for your NVIDIA driver if you want GPU training; see [pytorch.org/get-started](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The code automatically selects CUDA when available and otherwise runs on CPU. `--device cuda:0` selects a specific GPU. A base width of 32 and batch size 4–8 are reasonable starting points for an 8 GB GPU; reduce `--batch-size` or `--base-channels` if memory is limited.

## 2. Train on synthetic storms (default)

```bash
python train.py --samples 512 --epochs 20 --batch-size 8 --t-in 6 --t-lead 6 --height 64 --width 64
```

For a quick pipeline check:

```bash
python train.py --samples 48 --epochs 2 --batch-size 4 --output-dir outputs_smoke --checkpoint-dir checkpoints_smoke
```

The default synthetic cadence is five minutes. Therefore `--t-lead 6` forecasts **30 minutes** ahead and `--t-lead 12` forecasts **60 minutes** ahead. For real observations, choose the lead step according to their actual cadence.

Outputs:

- `checkpoints/best_model.pt`: best validation-loss weights plus model/data configuration.
- `outputs/loss_curve.png`: training and validation loss curves.
- `outputs/history.json`: epoch-level losses.

## 3. Evaluate on the held-out test split

```bash
python evaluate.py --checkpoint checkpoints/best_model.pt --thresholds 0.3 0.5 0.7
```

Outputs:

- `outputs/metrics.json`: aggregate test metrics and contingency tables.
- `outputs/evaluation_sample.png`: latest input radar, latest input satellite IR, future ground truth, and predicted probability side by side.

The evaluator reconstructs the same synthetic/real data configuration and deterministic split stored in the checkpoint. Use `--sample-index 3` to inspect another test scenario. CSI is hits/(hits + false alarms + misses), POD is hits/(hits + misses), and FAR is false alarms/(hits + false alarms). Empty denominators are reported as zero for well-defined demo output.

## 4. Verify motion skill and hardware-channel use

```bash
python verify_model.py --checkpoint checkpoints/best_model.pt --device auto
# Optional CI-style check: exits 2 if skill or either channel response fails
python verify_model.py --strict
```

This compares the model with a binary t0 observed-lightning persistence baseline using identical held-out pixels, then isolates baseline pressure/no strike, AS3935-only, and combined AS3935+BMP280 inputs. It writes `outputs/verification_metrics.json`, `outputs/hardware_sensitivity.png`, and `outputs/sample_storm.npz`. A channel-sensitivity pass confirms that inference uses both inputs; it does not by itself prove that every response has the correct meteorological sign.

## 5. Launch the presentation dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Select a held-out storm, upload a sample, or choose **Live Hardware Node (ESP32 + BMP280 + AS3935)**. The dashboard includes:

- Six-channel inspection from `t-5` through `t0`, with a cyan `+` at the physical station.
- Continuous future hazard probability and a user-controlled warning threshold.
- Low / Moderate / High / Severe alert badge and live CSI/POD/FAR against background truth.
- Live temperature, pressure trend, strike distance/energy, and Live / Stale / Simulated sensor health.
- **Refresh Sensor Data** plus sidebar pressure-drop and lightning-distance overrides for indoor demonstrations.
- Independent AS3935/BMP280 badges: constant 1013.25 hPa is labeled **BMP280: Fallback** rather than live.
- **Simulate Pressure Drop Alongside Live AS3935** changes only pressure, preserving real strike distance, energy, source, and timestamps.

### NPZ upload format

```text
X or inputs: float array (time, 4 or 6, height, width), already normalized to [0, 1]
Y or target: binary array (height, width) or (time, height, width)
```

For a sequence longer than `T_in`, the first `T_in` frames are observations and the target at `T_in - 1 + T_lead` is selected when available. NetCDF uploads accept physical-unit variables and use the same normalizers as training.

## Live ESP32 + MQTT workflow

Install and start Mosquitto using your operating system's standard package/service manager. For a foreground local broker, run `mosquitto -v`. Then use a separate terminal for ingestion:

```bash
# Real ESP32 packets: subscribe and maintain data/iot_buffer.csv
python iot_mqtt_client.py --host localhost --port 1883

# OR test publisher -> Mosquitto -> subscriber -> atomic CSV without hardware
python iot_mqtt_client.py --host localhost --simulate --interval 5

# Optional finite simulation smoke test
python iot_mqtt_client.py --simulate --max-packets 12 --interval 0.2
```

The subscriber expects `weather/esp32/telemetry` JSON:

```json
{"temperature":31.4,"pressure":1004.8,"lightning_distance_km":12,"lightning_energy":450}
```

Distance `-1` means no active strike. The service validates sensor ranges, adds UTC ISO-8601/Unix timestamps and a source label, and writes a rolling 720-row buffer with a temporary sibling file plus `os.replace`. A lock serializes paho callback-thread writes. `read_iot_buffer()` selects the newest `T_in` rows and prepends the oldest row when history is short.

### Firmware and wiring

Open `firmware/esp32_weather_node/esp32_weather_node.ino`, set Wi-Fi credentials and `MQTT_HOST` to the broker computer's LAN IP, then flash it to the ESP32. Install these Arduino libraries: **Adafruit BMP280**, **Adafruit Unified Sensor**, **SparkFun AS3935 Lightning Detector**, **PubSubClient**, and **ArduinoJson**.

| Signal | ESP32 connection |
|---|---|
| Shared I²C SDA | GPIO 21 |
| Shared I²C SCL | GPIO 22 |
| AS3935 IRQ | GPIO 4 |
| BMP280 address | 0x76, with automatic 0x77 fallback |
| AS3935 address | 0x03 default |

Use the voltage levels and external antenna specified by your MCU-3935 board manufacturer, and tie **SI to 3.3 V for I²C**. The firmware publishes every five seconds and immediately for validated AS3935 lightning interrupts; noise and disturber interrupts are not reported as strikes. Strike energy is the sensor's raw unitless 20-bit value, not joules.

The BMP280 is optional. If neither 0x76 nor 0x77 responds, firmware continues in AS3935-only mode with 28.0 °C and 1013.25 hPa fallback values. After the sensor arrives, connect it to the same GPIO21/GPIO22 I²C bus and press Reset; startup probing automatically enables real readings without changing firmware.

For an indoor evaluation without weather or hardware, enable **Indoor Demo Override (Optional)** in the Streamlit sidebar. It can operate with an existing buffer or create a simulated fallback history, then alter the latest pressure and lightning proximity seen by the model. For complete dual-sensor wiring and startup, follow `HARDWARE_SETUP.md`; `python launch_system.py` starts MQTT ingestion and Streamlit together.

## Tensor contract and normalization

For every dataset sample:

```text
X: (T_in, 6, H, W) -> DataLoader -> (B, T_in, 6, H, W)
Y: (1, H, W)       -> DataLoader -> (B, 1, H, W)
model(X):          -> (B, 1, H, W) logits
sigmoid(logits):   -> probabilities in [0, 1]
```

Channels are ordered as follows:

1. **Radar:** `(dBZ + 10) / 85`, clipped to [-10, 75] dBZ.
2. **Satellite IR:** `(330 - brightness_temperature_K) / 150`, clipped to [180, 330] K; cold tops become high values.
3. **Lightning:** `log1p(flash_density) / log1p(20)`, clipped to [0, 20] flashes/grid-cell/frame.
4. **NWP CAPE:** `CAPE_J_per_kg / 4000`, clipped to [0, 4000] J/kg.
5. **BMP280 pressure:** `(pressure_hPa - 950) / 100`, clipped to [950, 1050] hPa and broadcast uniformly.
6. **AS3935 proximity:** zero for distance `< 0`; otherwise `exp(-distance_km/25) * exp(-r²/(2*sigma_cells²))`, centered at `(H//2, W//2)`.

Each synthetic scenario contains several Lagrangian cells with shared advection, growth/decay lifecycles, cold anvils, and smooth CAPE structure. Radar, IR, and Poisson lightning are derived from the same evolving convection field. A virtual station at grid center experiences pressure drops as cells approach and measures proximity to the nearest active lightning cell at a 2 km/grid-cell scale. The future mask still uses future lightning/severe-core conditions.

Four-channel historical files and NPZ arrays are accepted for compatibility. They receive a neutral 1013.25 hPa pressure channel and zero proximity channel; `fuse_live_iot_with_background()` overwrites these with real telemetry without changing the first four channels.

## Real-data hook

In real mode, point `--data-root` at a directory of xarray-compatible files:

```bash
python train.py --data-mode real --data-root /path/to/gridded_files --t-in 6 --t-lead 6
```

Each file should expose four variables with `(time, y, x)` dimensions (common `lat/lon`, `latitude/longitude`, and `row/col` names are recognized). Default aliases include:

| Channel | Example accepted variable names |
|---|---|
| Radar | `radar_reflectivity`, `reflectivity`, `dbz`, `radar`, `vil` |
| Satellite | `satellite_ir`, `ir_brightness_temperature`, `bt_ir`, `ir`, `tbb` |
| Lightning | `lightning_density`, `flash_extent_density`, `flashes`, `lightning` |
| CAPE | `nwp_cape`, `cape`, `convective_available_potential_energy` |

If an explicit `target`, `hazard`, or `future_lightning` variable is present, it is used as a time-aligned binary target. Use `--target-variable your_name` for another target name. Otherwise, nonzero lightning at each time is used as the target source. Training requires a target at every time so windows can be formed exactly. The target time for a window starting at `s` is `s + T_in - 1 + T_lead`.

For SEVIR or institution-specific IMD/INSAT exports with different names or layouts, adapt `DEFAULT_VARIABLE_MAP` and `_time_y_x` in `dataset.py`, or pass a custom mapping to `load_real_file`. No training-loop changes are needed. Keep all modalities on the same grid and ensure observation times are synchronized before training.

## Design notes

- The encoder processes every frame at four spatial scales. A ConvLSTM integrates the bottleneck sequence; last-frame skip connections preserve fine storm structure in the decoder.
- Focal loss addresses sparse/hard pixels, while soft Dice loss directly optimizes regional overlap.
- CUDA automatic mixed precision uses `torch.amp.autocast`; gradient clipping and AdamW stabilize training.
- Scenario-level splitting avoids leaking different windows from one synthetic case into train and test. Real files are indexed by non-overlapping *split assignments at the window level*; for strict operational evaluation, split whole files/cases before constructing windows.
- A single checkpoint contains architecture and data metadata, making evaluation and presentation reproducible.
