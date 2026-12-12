# ESP32 + BMP280 + AS3935 Hardware & Demo Runbook

This runbook brings up the trained six-channel ConvLSTM–U-Net with simultaneous BMP280 environmental telemetry and AS3935 lightning telemetry. **No model retraining is required.**

> Use 3.3 V logic throughout. Do not power these sensor boards from 5 V unless your specific breakout documentation explicitly permits it. The AS3935 lightning-energy value is a raw, unitless register value—not joules. This project is a demonstration, not an operational lightning-safety system.

## 1. Complete breadboard wiring

Power down the ESP32 before changing wiring. Place both sensors on the same 3.3 V and GND rails as the ESP32.

| ESP32 / rail | BMP280 pin | AS3935 / MCU-3935 pin | Purpose |
|---|---|---|---|
| **3.3 V** | VCC | VCC **and SI** | Sensor power; SI=3.3 V selects AS3935 I²C mode |
| **GND** | GND | GND | Required common ground |
| **GPIO 21** | SDA | SDA / MOSI | Shared I²C data |
| **GPIO 22** | SCL | SCL / SCK | Shared I²C clock |
| **GPIO 4** | Leave unconnected | IRQ | AS3935 hardware interrupt |
| — | I²C address 0x76 or 0x77 | I²C address 0x03 | Auto-detected/configured in firmware |

Additional checks:

- Connect the AS3935 antenna exactly as specified by the breakout manufacturer.
- Keep I²C jumpers short and firmly seated. The shared bus runs at 100 kHz.
- Do not connect the AS3935 IRQ line to a BMP280 pin.
- If an I²C scanner sees neither sensor, check 3.3 V, GND, SDA/SCL swapping, and breadboard rail continuity.
- The firmware probes BMP280 at `0x76`, then `0x77`, on every reset. AS3935 uses `0x03`.

## 2. Arduino IDE setup and flashing

Install these libraries through **Arduino IDE → Library Manager**:

1. **PubSubClient** by Nick O'Leary.
2. **Adafruit BMP280 Library**.
3. **Adafruit Unified Sensor**.
4. **SparkFun AS3935 Lightning Detector Arduino Library**.
5. **ArduinoJson** by Benoit Blanchon.

Open `firmware/esp32_weather_node/esp32_weather_node.ino` and set:

```cpp
constexpr char WIFI_SSID[] = "YOUR_WIFI_SSID";
constexpr char WIFI_PASSWORD[] = "YOUR_WIFI_PASSWORD";
constexpr char MQTT_SERVER[] = "192.168.1.100";  // Replace with laptop IPv4
```

Use the IPv4 printed by `python launch_system.py`; it must be an address on the same LAN/hotspot visible to the ESP32. Do not use `localhost` in firmware because that would refer to the ESP32 itself.

Select the correct ESP32 board and serial port, then upload. Open **Serial Monitor at 115200 baud**. With both sensors connected, the boot diagnostics include:

```text
BMP280 ONLINE at 0x76 (weather monitoring mode).
AS3935 ONLINE at 0x03 (indoor mode, disturber rejection enabled).
BOOT STATUS: BMP280 ONLINE + AS3935 ONLINE | SDA=21 SCL=22 IRQ=4
```

Every successful MQTT publication is logged as `MQTT PUBLISH:` followed by the exact four-field JSON payload. Wi-Fi and MQTT reconnect attempts are non-blocking. If a BMP280 connection fails during operation, the node stays online and temporarily publishes 28.0 °C and 1013.25 hPa until valid reads recover.

## 3. Configure Mosquitto for LAN access

On Windows, open:

```text
C:\Program Files\mosquitto\mosquitto.conf
```

Ensure these two lines are present and not commented out:

```conf
listener 1883 0.0.0.0
allow_anonymous true
```

Restart **Mosquitto Broker** in Windows Services (`services.msc`) after editing. On Linux, the equivalent settings belong in your active Mosquitto configuration followed by `sudo systemctl restart mosquitto`.

Security note: anonymous listening on all interfaces is suitable only for a trusted, isolated college-demo LAN/hotspot. For other networks, restrict the listener/firewall and configure MQTT authentication instead.

Allow TCP port **1883** through the laptop firewall for the trusted private network. The ESP32 and laptop must be on the same subnet or have an explicit route between them.

## 4. Launch the laptop pipeline

From the project directory:

```bash
python launch_system.py
```

The launcher:

1. Verifies `checkpoints/best_model.pt` and prints the training command if absent.
2. Prints the active laptop LAN/Wi-Fi IPv4 to compare with `MQTT_SERVER`.
3. Tests TCP connectivity to `localhost:1883`.
4. Starts `python iot_mqtt_client.py --host localhost`.
5. Starts `streamlit run app.py` and manages both processes until Ctrl+C.

For diagnostics without starting the applications:

```bash
python launch_system.py --check-only
```

If Mosquitto is stopped, the launcher warns you. Start/restart Mosquitto and then rerun the launcher if MQTT ingestion exits. In Streamlit, choose **Live Hardware Node (ESP32 + BMP280 + AS3935)**. Real sensor values drive inference automatically; overrides are disabled by default.

## 5. Three-step live verification

### Step 1 — Verify BMP280 live environmental updates

Watch Serial Monitor and the dashboard's **Live Temperature**, **Live Pressure**, health badges, and rolling trend strip. Gently warm the BMP280 with a fingertip held near—not pressed hard against—the package, or breathe lightly across it from a short distance.

- Temperature should change gradually within a few five-second packets.
- Pressure changes may be small; avoid interpreting every raw fluctuation as weather.
- Do not blow moisture directly onto the board or heat it with a hair dryer, flame, or soldering tool.
- `BMP280: Online`, `AS3935: Online`, and `Buffer: Live` should appear when fresh real packets arrive.

### Step 2 — Verify MQTT and model fusion

Confirm Serial Monitor prints payloads such as:

```json
{"temperature":29.80,"pressure":1008.40,"lightning_distance_km":-1,"lightning_energy":0}
```

Confirm `data/iot_buffer.csv` receives new timestamps. The dashboard rolling charts should advance and the six-channel spatial panels should show live pressure and AS3935 proximity. The forecast uses these fields together with the selected held-out radar/satellite/lightning/CAPE background.

### Step 3 — Exercise the AS3935 interrupt path

An indoor piezoelectric igniter can produce RF interference, but it is **not a calibrated lightning simulator**. If your lab safety rules permit this test:

- Use a piezoelectric igniter only—no flame, fuel, exposed heating element, or improvised high-voltage circuit.
- Keep the igniter away from direct contact with the antenna/board and begin at a conservative distance (for example, 10–20 cm). Never touch the ESP32, sensor, antenna, or USB connector during the spark.
- Use brief, infrequent activations. Excessive or very close discharge can damage electronics.
- Watch Serial Monitor for `AS3935 LIGHTNING`, immediate `MQTT PUBLISH`, a nonzero strike energy, and a finite distance.

The AS3935 may correctly classify a spark as **noise** or a **disturber** rather than validated lightning. That does not indicate a firmware failure; validated-lightning packets are emitted only when the sensor returns `LIGHTNING`. For a deterministic classroom demonstration, use the collapsed **Indoor Demo Override (Optional)** controls instead of repeatedly generating RF interference.

## 6. Useful troubleshooting checks

| Symptom | Checks |
|---|---|
| BMP280 offline | Address 0x76/0x77, 3.3 V, GND, SDA=21, SCL=22; press Reset after rewiring |
| AS3935 offline | Address 0x03, SI=3.3 V, common ground, antenna connection |
| No lightning interrupt | IRQ=GPIO4, noise/disturber Serial messages, antenna orientation; sparks are not guaranteed lightning events |
| MQTT offline | `MQTT_SERVER` equals laptop LAN IPv4, Mosquitto listener, port 1883 firewall, same hotspot/subnet |
| Buffer stale | `iot_mqtt_client.py` process, fresh JSON in Serial Monitor, system clock/time zone |
| BMP280 fallback badge | Runtime I²C read failure or constant fallback pressure; inspect wiring and Serial warnings |
| Dashboard not forecasting | Verify checkpoint exists and Live Hardware Node is selected; upload `outputs/sample_storm.npz` for a software-only control test |
