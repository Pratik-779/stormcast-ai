"""Launch the complete local nowcasting software stack with one command.

Usage:
    python launch_system.py
    python launch_system.py --check-only  # diagnostics without starting apps

The launcher checks the trained checkpoint, prints the active LAN/Wi-Fi IPv4,
probes Mosquitto, starts MQTT ingestion and Streamlit as managed children, and
terminates both on Ctrl+C. No model files or tensor settings are changed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Sequence

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "best_model.pt"


def active_ipv4_address() -> str | None:
    """Return the default-route LAN IPv4, preferring non-loopback addresses."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # UDP connect chooses the active route without sending application data.
        probe.connect(("192.0.2.1", 80))
        address = probe.getsockname()[0]
        if address and not address.startswith(("127.", "169.254.")):
            return address
    except OSError:
        pass
    finally:
        probe.close()

    try:
        addresses = socket.gethostbyname_ex(socket.gethostname())[2]
        return next(
            (address for address in addresses if not address.startswith(("127.", "169.254."))),
            None,
        )
    except socket.gaierror:
        return None


def broker_is_reachable(host: str, port: int, timeout: float = 2.0) -> bool:
    """Test the broker's TCP listener without publishing or altering MQTT state."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def print_diagnostics(host: str, port: int) -> None:
    """Print actionable checkpoint, firmware-IP, and broker diagnostics."""
    print("=" * 68)
    print("StormCast AI - dual-sensor live system diagnostics")
    print("=" * 68)
    if not CHECKPOINT.exists():
        print(f"ERROR: trained checkpoint not found: {CHECKPOINT}")
        print("Train it first with:")
        print("  python train.py --samples 512 --epochs 20 --batch-size 8 --t-lead 6")
        return

    print(f"Checkpoint: OK ({CHECKPOINT})")
    address = active_ipv4_address()
    if address:
        print(f"Active LAN/Wi-Fi IPv4: {address}")
        print(f"Set this in firmware/esp32_weather_node/esp32_weather_node.ino: MQTT_SERVER = \"{address}\";")
    else:
        print("WARNING: no active non-loopback IPv4 found. Check Wi-Fi/LAN connectivity.")

    if broker_is_reachable(host, port):
        print(f"Mosquitto TCP {host}:{port}: ONLINE")
    else:
        print(f"Mosquitto TCP {host}:{port}: NOT REACHABLE")
        print("WARNING: start/restart the Mosquitto broker before expecting live CSV data.")
        if os.name == "nt":
            print("Windows: check 'Mosquitto Broker' in services.msc, then restart it.")
        else:
            print("Linux: sudo systemctl start mosquitto")
    print("=" * 68)


def child_popen_kwargs() -> dict[str, object]:
    """Create an isolated process group for reliable cross-platform shutdown."""
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    kwargs: dict[str, object] = {"cwd": ROOT, "env": environment}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return kwargs


def terminate_process(name: str, process: subprocess.Popen[bytes] | None) -> None:
    """Terminate one child/process group, escalating only if necessary."""
    if process is None or process.poll() is not None:
        return
    print(f"Stopping {name}...")
    try:
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        try:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            print(f"WARNING: {name} did not exit cleanly; check its process ID {process.pid}.")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost", help="Mosquitto host used by ingestion")
    parser.add_argument("--port", type=int, default=1883, help="Mosquitto TCP port")
    parser.add_argument("--streamlit-port", type=int, default=8501)
    parser.add_argument("--check-only", action="store_true", help="Run diagnostics without starting children")
    parser.add_argument("--no-browser", action="store_true", help="Run Streamlit headless")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not CHECKPOINT.exists():
        print_diagnostics(args.host, args.port)
        return 1
    print_diagnostics(args.host, args.port)
    if args.check_only:
        return 0

    popen_kwargs = child_popen_kwargs()
    mqtt_process: subprocess.Popen[bytes] | None = None
    streamlit_process: subprocess.Popen[bytes] | None = None
    try:
        print("Starting MQTT telemetry ingestion...")
        mqtt_process = subprocess.Popen(
            [sys.executable, str(ROOT / "iot_mqtt_client.py"), "--host", args.host, "--port", str(args.port)],
            **popen_kwargs,
        )
        streamlit_command = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app.py"),
            "--server.port",
            str(args.streamlit_port),
            "--browser.gatherUsageStats",
            "false",
        ]
        if args.no_browser:
            streamlit_command.extend(["--server.headless", "true"])
        print(f"Starting Streamlit at http://localhost:{args.streamlit_port}")
        streamlit_process = subprocess.Popen(streamlit_command, **popen_kwargs)
        print("System running. Press Ctrl+C to stop both services cleanly.")

        mqtt_exit_reported = False
        while streamlit_process.poll() is None:
            if not mqtt_exit_reported and mqtt_process.poll() is not None:
                print(
                    "WARNING: MQTT ingestion exited. Streamlit remains available; "
                    "check Mosquitto and restart launch_system.py after fixing it."
                )
                mqtt_exit_reported = True
            time.sleep(0.5)
        return int(streamlit_process.returncode or 0)
    except KeyboardInterrupt:
        print("\nCtrl+C received; shutting down StormCast AI...")
        return 0
    except OSError as error:
        print(f"ERROR: could not start a system process: {error}")
        return 1
    finally:
        terminate_process("Streamlit", streamlit_process)
        terminate_process("MQTT ingestion", mqtt_process)


if __name__ == "__main__":
    raise SystemExit(main())
