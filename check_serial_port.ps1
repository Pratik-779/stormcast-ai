# check_serial_port.ps1
# Read the ESP32 boot report from any COM port.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\check_serial_port.ps1 -Port COM9
#   powershell -ExecutionPolicy Bypass -File .\check_serial_port.ps1 -Port COM5 -Seconds 20

param(
    [string]$Port = "COM9",
    [int]$Baud = 115200,
    [int]$Seconds = 18
)

$available = [System.IO.Ports.SerialPort]::GetPortNames()
if ($available -notcontains $Port) {
    Write-Host "Port $Port is not available. Available ports: $($available -join ', ')"
    exit 1
}

Write-Host "Listening on $Port at $Baud baud for $Seconds seconds..."
Write-Host "Press EN/RST on the ESP32 now (optional, but gives the boot report)."
Write-Host "-" * 70

$serial = New-Object System.IO.Ports.SerialPort $Port, $Baud, None, 8, one
$serial.ReadTimeout = 700
try {
    $serial.Open()
    $serial.DiscardInBuffer()
    # Try to force a clean boot; harmless if the board ignores DTR/RTS.
    $serial.DtrEnable = $false
    $serial.RtsEnable = $true
    Start-Sleep -Milliseconds 250
    $serial.RtsEnable = $false
    $serial.DtrEnable = $true

    $watch = [Diagnostics.Stopwatch]::StartNew()
    $count = 0
    while ($watch.Elapsed.TotalSeconds -lt $Seconds) {
        try {
            $line = $serial.ReadLine().Trim()
            if ($line -and $line -match 'BOOT|BMP280|AS3935|STATUS|SIMULAT|Wi-Fi|MQTT|rst:') {
                Write-Host $line
                $count++
            }
        } catch {
            # Timeout is expected between packets.
        }
    }

    if ($count -eq 0) {
        Write-Host "No boot report captured. Check: correct port, baud 115200, and that the board is powered."
    }
} catch {
    Write-Host "Could not open $Port : $($_.Exception.Message)"
} finally {
    if ($serial.IsOpen) { $serial.Close() }
    $serial.Dispose()
}
