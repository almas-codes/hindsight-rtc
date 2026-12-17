# Hindsight network test kit: records call-like traffic to a probe server.
# Start the server first:  py udp_probe.py server --port 9000 --key <your key>
# Sends small packets (like a voice call, ~75 kbit/s) for about 10 minutes.
# Collects NO names, Wi-Fi names, passwords or browsing data.
param([Parameter(Mandatory = $true)][string]$Server, [Parameter(Mandatory = $true)][string]$Key,
      [int]$Port = 9000, [switch]$Quick, [string]$Kind, [switch]$NoPause)

$Runs   = 3
$Secs   = 180
if ($Quick) { $Runs = 1; $Secs = 10 }

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
Write-Host "`n=== Hindsight network test ===`n"

# 1. Find Python
$py = $null
foreach ($c in @("py", "python3", "python")) {
    try { $v = & $c --version 2>&1; if ($LASTEXITCODE -eq 0 -and "$v" -match "Python 3") { $py = $c; break } } catch {}
}
if (-not $py) {
    Write-Host "Python 3 is not installed. Install it from the Microsoft Store (search 'Python 3.12')" -ForegroundColor Yellow
    Write-Host "or python.org, then run this kit again."
    if (-not $NoPause) { Read-Host "Press Enter to close" }; exit 1
}

# 2. Connection type (used as the label; no personal names)
Write-Host "How is this computer connected right now?"
Write-Host "  1) Wi-Fi    2) Ethernet cable    3) Phone hotspot    4) Mobile data (dongle/SIM)    5) Other"
if ($Kind) { $choice = $Kind } else { $choice = Read-Host "Type a number" }
$kind = @{ "1" = "wifi"; "2" = "ethernet"; "3" = "hotspot"; "4" = "mobile"; "5" = "other" }[$choice]
if (-not $kind) { $kind = "other" }
$id = -join ((97..122) | Get-Random -Count 4 | ForEach-Object { [char]$_ })
$label = "$kind-$id"
$out = Join-Path $here "results_$label"
New-Item -ItemType Directory -Force $out | Out-Null

# 3. Link details without identifying names (no SSID / BSSID / MAC)
$info = @("label=$label", "date=$(Get-Date -Format s)", "os=$([Environment]::OSVersion.VersionString)")
$wl = netsh wlan show interfaces 2>$null | Select-String "^\s+(Description|Radio type|Band|Channel|Receive rate \(Mbps\)|Transmit rate \(Mbps\)|Signal)\s+:"
if ($wl) { $info += $wl | ForEach-Object { $_.Line.Trim() } }
$b = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($b) { $info += "on_battery=$($b.BatteryStatus -eq 1)" }
$info | Out-File (Join-Path $out "info.txt") -Encoding utf8

# 4. Quick reachability check
Write-Host "`nChecking the test server..."
& $py udp_probe.py client --server $Server --port $Port --key $Key --seconds 5 --label "check" --out (Join-Path $out "check.csv")
$rows = Get-Content (Join-Path $out "check.csv") | Where-Object { $_ -notmatch "^#" } | ConvertFrom-Csv
$ok = @($rows | Where-Object { $_.server_rx_ms -ne "" }).Count
Remove-Item (Join-Path $out "check.csv")
if ($ok -eq 0) {
    Write-Host "The test server did not answer. It may be outside the test window, or blocked." -ForegroundColor Yellow
    Write-Host "Please tell the person who sent you this kit, and include the label: $label"
    if (-not $NoPause) { Read-Host "Press Enter to close" }; exit 1
}

# 5. Recordings
Write-Host "`nServer reachable. Recording $Runs x $Secs seconds. Keep using the computer normally;"
Write-Host "please avoid big downloads or uploads during the test.`n"
for ($r = 1; $r -le $Runs; $r++) {
    Write-Host "Run $r of $Runs..."
    & $py udp_probe.py client --server $Server --port $Port --key $Key --seconds $Secs --label $label --out (Join-Path $out "run$r.csv")
}

# 6. Package
$zip = Join-Path ([Environment]::GetFolderPath("Desktop")) "netprobe_$label.zip"
Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip -Force
Write-Host "`nDone. Please send this file back:" -ForegroundColor Green
Write-Host "  $zip`n"
if (-not $NoPause) { Read-Host "Press Enter to close" }
