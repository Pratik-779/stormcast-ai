"""Thread-safe ESP32 MQTT telemetry ingestion and local storm simulation.

Subscribe to ``weather/esp32/telemetry`` and maintain an atomic rolling CSV:

    python iot_mqtt_client.py --host localhost

With Mosquitto running locally, exercise publisher -> MQTT -> subscriber -> CSV:

    python iot_mqtt_client.py --host localhost --simulate --interval 5

Expected JSON fields are temperature, pressure, lightning_distance_km, and
lightning_energy.  A distance of -1 means no detected strike.  paho-mqtt 1.x
and 2.x callback APIs are both supported.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time
from typing import Any, Mapping, Protocol
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import paho.mqtt.client as mqtt

LOGGER = logging.getLogger("iot_mqtt")
DEFAULT_TOPIC = "weather/esp32/telemetry"
CSV_COLUMNS = (
    "temperature",
    "pressure",
    "lightning_distance_km",
    "lightning_energy",
    "lightning_simulated",
    "environment_source",
    "timestamp_utc",
    "timestamp_unix",
    "source",
)


def validate_telemetry(payload: str | bytes | Mapping[str, Any]) -> dict[str, float | int | bool]:
    """Decode and validate physical BMP280/AS3935 ranges.

    BMP280: -40..85 °C and 300..1100 hPa (full sensor measurement range).
    AS3935: -1 for no strike or 0..40 km; energy is its unsigned 20-bit,
    unitless register value (0..1,048,575), not a physical joule measurement.
    """
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    if isinstance(payload, str):
        decoded = json.loads(payload)
    else:
        decoded = dict(payload)
    if not isinstance(decoded, dict):
        raise ValueError("Telemetry JSON must be an object")

    required = ("temperature", "pressure", "lightning_distance_km", "lightning_energy")
    missing = [name for name in required if name not in decoded]
    if missing:
        raise ValueError(f"Telemetry is missing fields: {missing}")
    temperature = float(decoded["temperature"])
    pressure = float(decoded["pressure"])
    distance = float(decoded["lightning_distance_km"])
    energy = int(decoded["lightning_energy"])
    if not math.isfinite(temperature) or not -40.0 <= temperature <= 85.0:
        raise ValueError(f"BMP280 temperature outside -40..85 °C: {temperature}")
    if not math.isfinite(pressure) or not 300.0 <= pressure <= 1100.0:
        raise ValueError(f"BMP280 pressure outside 300..1100 hPa: {pressure}")
    if not math.isfinite(distance) or (distance != -1.0 and not 0.0 <= distance <= 40.0):
        raise ValueError(f"AS3935 distance must be -1 or 0..40 km: {distance}")
    if not 0 <= energy <= 0xFFFFF:
        raise ValueError(f"AS3935 energy outside unsigned 20-bit range: {energy}")
    simulated = decoded.get("lightning_simulated", False)
    if isinstance(simulated, str):
        simulated = simulated.strip().lower() in {"true", "1", "yes", "on"}
    return {
        "temperature": temperature,
        "pressure": pressure,
        "lightning_distance_km": distance,
        "lightning_energy": energy,
        "lightning_simulated": bool(simulated),
    }


class WeatherFallback(Protocol):
    """Provider interface used only while the firmware reports BMP280 fallback."""

    def current(self) -> dict[str, float] | None:
        """Return temperature/pressure, or None when internet weather is unavailable."""


class OpenMeteoWeatherFallback:
    """Fetch and cache current local weather from Open-Meteo (no API key required)."""

    def __init__(
        self,
        latitude: float = 18.5204,
        longitude: float = 73.8567,
        *,
        cache_seconds: float = 600.0,
        retry_seconds: float = 60.0,
        timeout: float = 10.0,
    ) -> None:
        self.latitude = latitude
        self.longitude = longitude
        self.cache_seconds = cache_seconds
        self.retry_seconds = retry_seconds
        self.timeout = timeout
        self._lock = threading.Lock()
        self._cached: dict[str, float] | None = None
        self._cached_at = 0.0
        self._next_attempt = 0.0

    def current(self) -> dict[str, float] | None:
        """Return cached weather; rate-limit both API requests and failed retries."""
        with self._lock:
            now = time.monotonic()
            if self._cached is not None and now - self._cached_at < self.cache_seconds:
                return dict(self._cached)
            if now < self._next_attempt:
                return dict(self._cached) if self._cached is not None else None

            query = urlencode(
                {
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "current": "temperature_2m,surface_pressure",
                    "timezone": "UTC",
                }
            )
            request = Request(
                f"https://api.open-meteo.com/v1/forecast?{query}",
                headers={"User-Agent": "StormCast-AI-weather-fallback/1.0"},
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    current = json.load(response)["current"]
                temperature = float(current["temperature_2m"])
                pressure = float(current["surface_pressure"])
                if not math.isfinite(temperature) or not -40.0 <= temperature <= 85.0:
                    raise ValueError(f"Open-Meteo temperature out of range: {temperature}")
                if not math.isfinite(pressure) or not 300.0 <= pressure <= 1100.0:
                    raise ValueError(f"Open-Meteo pressure out of range: {pressure}")
                self._cached = {"temperature": temperature, "pressure": pressure}
                self._cached_at = now
                LOGGER.info(
                    "Open-Meteo fallback: %.1f °C, %.1f hPa at %.4f, %.4f",
                    temperature,
                    pressure,
                    self.latitude,
                    self.longitude,
                )
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                self._next_attempt = now + self.retry_seconds
                LOGGER.warning("Open-Meteo unavailable; keeping firmware fallback: %s", error)
            return dict(self._cached) if self._cached is not None else None


def is_firmware_environment_fallback(record: Mapping[str, Any]) -> bool:
    """Recognize the exact constants emitted by the firmware when BMP280 is absent."""
    return math.isclose(float(record["temperature"]), 28.0, abs_tol=0.001) and math.isclose(
        float(record["pressure"]), 1013.25, abs_tol=0.001
    )


class TelemetryBuffer:
    """A lock-protected rolling buffer with same-directory atomic CSV writes."""

    def __init__(
        self,
        csv_path: str | Path = "data/iot_buffer.csv",
        max_rows: int = 720,
        source: str = "mqtt",
        weather_fallback: WeatherFallback | None = None,
    ) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        self.csv_path = Path(csv_path)
        self.max_rows = max_rows
        self.source = source
        self.weather_fallback = weather_fallback
        self._lock = threading.Lock()
        self._records: deque[dict[str, Any]] = deque(maxlen=max_rows)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._restore_existing()

    def _restore_existing(self) -> None:
        """Restore recent valid rows after a service restart, if available."""
        if not self.csv_path.exists():
            return
        try:
            frame = pd.read_csv(self.csv_path)
            for record in frame.tail(self.max_rows).to_dict(orient="records"):
                self._records.append(record)
            LOGGER.info("Restored %d telemetry rows from %s", len(self._records), self.csv_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            LOGGER.warning("Could not restore existing buffer: %s", error)

    def append_payload(self, payload: str | bytes | Mapping[str, Any]) -> dict[str, Any]:
        """Validate, timestamp, append, and atomically persist one MQTT payload."""
        record: dict[str, Any] = validate_telemetry(payload)
        source = self.source
        record["environment_source"] = "bmp280"
        # Internet weather replaces local sensor readings for display. The
        # existing dashboard "Simulated" badge keeps this distinct from live
        # BMP280 hardware; app.py is deliberately unchanged.
        weather = self.weather_fallback.current() if self.weather_fallback is not None else None
        if weather is not None:
            record.update(weather)
            record["environment_source"] = "open-meteo"
            source = "simulated"
        elif is_firmware_environment_fallback(record):
            record["environment_source"] = "firmware-fallback"
        now = datetime.now(timezone.utc)
        record.update(
            {
                "timestamp_utc": now.isoformat(timespec="milliseconds"),
                "timestamp_unix": now.timestamp(),
                "source": source,
            }
        )
        with self._lock:
            self._records.append(record)
            self._write_atomic_locked()
        return record

    def _write_atomic_locked(self) -> None:
        """Write a temporary sibling then os.replace it; caller holds the lock."""
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.csv_path.stem}_", suffix=".tmp", dir=self.csv_path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                pd.DataFrame(list(self._records), columns=CSV_COLUMNS).to_csv(handle, index=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self.csv_path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def snapshot(self) -> pd.DataFrame:
        """Return a consistent copy safe for use outside the callback thread."""
        with self._lock:
            return pd.DataFrame(list(self._records), columns=CSV_COLUMNS).copy()


class MQTTIngestor:
    """Own the paho client and bridge version-specific connection callbacks."""

    def __init__(
        self,
        buffer: TelemetryBuffer,
        *,
        host: str = "localhost",
        port: int = 1883,
        topic: str = DEFAULT_TOPIC,
        username: str | None = None,
        password: str | None = None,
        client_id: str = "",
    ) -> None:
        self.buffer = buffer
        self.host = host
        self.port = port
        self.topic = topic
        self.connected = threading.Event()
        # paho 2.x explicitly selects VERSION2; paho 1.x uses its legacy API.
        if hasattr(mqtt, "CallbackAPIVersion"):
            self.client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=client_id,
            )
        else:
            self.client = mqtt.Client(client_id=client_id)
        if username:
            self.client.username_pw_set(username, password)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        connect_flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        """Compatible with paho 1.x (no properties) and 2.x VERSION2 callbacks."""
        code = getattr(reason_code, "value", reason_code)
        if code == 0:
            client.subscribe(self.topic, qos=0)
            self.connected.set()
            LOGGER.info("Connected to %s:%d; subscribed to %s", self.host, self.port, self.topic)
        else:
            self.connected.clear()
            LOGGER.error("MQTT connection failed: %s", reason_code)

    def _on_message(self, client: mqtt.Client, userdata: Any, message: mqtt.MQTTMessage) -> None:
        """Run in paho's network thread; TelemetryBuffer serializes CSV writes."""
        try:
            record = self.buffer.append_payload(message.payload)
            LOGGER.info(
                "Stored pressure=%.1f hPa temperature=%.1f °C distance=%.1f km energy=%d",
                record["pressure"],
                record["temperature"],
                record["lightning_distance_km"],
                record["lightning_energy"],
            )
        except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as error:
            LOGGER.warning("Rejected telemetry packet: %s", error)
        except OSError as error:
            LOGGER.error("Could not persist telemetry: %s", error)

    def start(self) -> None:
        self.client.connect(self.host, self.port, keepalive=60)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()


def simulated_packet(index: int, *, rng: random.Random | None = None) -> dict[str, float | int]:
    """Generate a repeatable three-minute approaching-storm cycle."""
    rng = rng or random.Random()
    phase = (index % 36) / 35.0
    nominal_distance = 70.0 * (1.0 - phase) + 2.0
    # AS3935 reports no strike beyond its 40 km detection range.
    distance = -1.0 if nominal_distance > 40.0 else max(1.0, nominal_distance + rng.uniform(-1.0, 1.0))
    energy = 0 if distance < 0 else int(150 + 6500 * (1.0 - min(distance, 40.0) / 40.0))
    return {
        "temperature": round(31.5 - 5.0 * phase + rng.uniform(-0.2, 0.2), 2),
        "pressure": round(1015.0 - 29.0 * phase + rng.uniform(-0.3, 0.3), 2),
        "lightning_distance_km": round(distance, 1),
        "lightning_energy": energy,
        "lightning_simulated": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost", help="Mosquitto broker hostname")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--username", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--client-id", default="")
    parser.add_argument("--csv", type=Path, default=Path("data/iot_buffer.csv"))
    parser.add_argument("--max-rows", type=int, default=720)
    parser.add_argument("--simulate", action="store_true", help="Publish approaching-storm packets through MQTT")
    parser.add_argument("--interval", type=float, default=5.0, help="Simulation publish interval in seconds")
    parser.add_argument("--max-packets", type=int, default=0, help="Stop after N simulated packets; 0 runs forever")
    parser.add_argument(
        "--no-weather-fallback",
        action="store_true",
        help="Keep firmware fallback constants instead of substituting Open-Meteo weather",
    )
    parser.add_argument("--weather-latitude", type=float, default=18.5204, help="Fallback weather latitude")
    parser.add_argument("--weather-longitude", type=float, default=73.8567, help="Fallback weather longitude")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    weather_fallback = None
    if not args.no_weather_fallback:
        weather_fallback = OpenMeteoWeatherFallback(args.weather_latitude, args.weather_longitude)
    buffer = TelemetryBuffer(
        args.csv,
        args.max_rows,
        source="simulated" if args.simulate else "mqtt",
        weather_fallback=weather_fallback,
    )
    ingestor = MQTTIngestor(
        buffer,
        host=args.host,
        port=args.port,
        topic=args.topic,
        username=args.username,
        password=args.password,
        client_id=args.client_id,
    )
    ingestor.start()
    try:
        if not ingestor.connected.wait(timeout=15.0):
            raise ConnectionError("Timed out waiting for the MQTT broker")
        if args.simulate:
            rng = random.Random(3935)
            packet_index = 0
            while args.max_packets <= 0 or packet_index < args.max_packets:
                packet = simulated_packet(packet_index, rng=rng)
                # Firmware uses this same four-field JSON telemetry contract.
                ingestor.client.publish(args.topic, json.dumps(packet), qos=0)
                packet_index += 1
                time.sleep(max(args.interval, 0.05))
            # Allow the final local QoS-0 callback to arrive before shutdown.
            time.sleep(0.5)
        else:
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        LOGGER.info("Stopping on user request")
    finally:
        ingestor.stop()


if __name__ == "__main__":
    main()
