# check_connection.ps1
# One-shot health check for the ESP32 + Mosquitto + dashboard link.
# Usage:  powershell -ExecutionPolicy Bypass -File .\check_connection.ps1 -EspIp <ESP32_IP>
# Example: powershell -ExecutionPolicy Bypass -File .\check_connection.ps1 -EspIp 192.168.1.50

param(
    [string]$EspIp = "EDIT_ESP32_IP",
    [string]$ExpectedLaptopIp = ""
)

$ErrorActionPreference = "SilentlyContinue"
$espIp = $EspIp
$port  = 1883

function Line($text) { Write-Host $text }

Line "=== 1. LAPTOP WI-FI (needs 2.4 GHz + WPA2-Personal) ==="
$wifi = netsh wlan show interfaces
$wifi | Select-String -Pattern "SSID|Band|Authentication|State" | ForEach-Object { $_.ToString().Trim() }
$band = ($wifi | Select-String -Pattern "^\s*Band").ToString()
$auth = ($wifi | Select-String -Pattern "Authentication").ToString()
$wifiOk = ($band -match "2\.4") -and ($auth -match "WPA2")

Line ""
Line "=== 2. LAPTOP IP (this is the broker address in the firmware) ==="
$laptopIp = (Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway -ne $null }).IPv4Address.IPAddress
Line "Laptop IPv4: $laptopIp"
$ipOk = [string]::IsNullOrWhiteSpace($ExpectedLaptopIp) -or $laptopIp -eq $ExpectedLaptopIp

Line ""
Line "=== 3. MOSQUITTO BROKER ==="
$svc = (Get-Service mosquitto).Status
$listen = @(Get-NetTCPConnection -LocalPort $port -State Listen).Count -gt 0
Line "Service: $svc | Listening on ${port}: $listen"

Line ""
Line "=== 4. CAN THE LAPTOP SEE THE ESP32 ($espIp)? ==="
$ping = Test-Connection -ComputerName $espIp -Count 2 -Quiet
$arp = (arp -a $espIp) -join "`n"
Line "Ping: $ping"
if ($arp -match "dynamic") { Line "ARP: $($arp.Trim())" } else { Line "ARP: no entry (device invisible)" }

Line ""
Line "=== 5. IS TELEMETRY FRESH? ==="
$csv = Join-Path $PSScriptRoot "data\iot_buffer.csv"
if (Test-Path $csv) {
    $last = Import-Csv $csv | Select-Object -Last 1
    $t = [datetimeoffset]::Parse($last.timestamp_utc)
    $age = [math]::Round(((Get-Date).ToUniversalTime() - $t.UtcDateTime).TotalSeconds, 0)
    Line "Newest row: $($last.timestamp_utc) | age: $age s | temp: $($last.temperature) C | pressure: $($last.pressure) hPa"
} else {
    $age = [int]::MaxValue
    Line "No CSV found."
}

Line ""
Line "=== VERDICT ==="
if (-not $wifiOk) { Line "FAIL - laptop Wi-Fi is not 2.4 GHz WPA2 (ESP32 cannot join)." }
elseif (-not $ipOk) { Line "FAIL - laptop IP changed; firmware broker address is stale." }
elseif (-not $listen) { Line "FAIL - Mosquitto is not listening on port $port." }
elseif (-not $ping) { Line "FAIL - laptop cannot reach the ESP32 (hotspot client isolation)." }
elseif ($age -gt 30) { Line "FAIL - ESP32 reachable but no fresh telemetry." }
else { Line "OK - all layers connected and telemetry is live." }
