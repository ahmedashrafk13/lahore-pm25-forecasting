# Issue one live forecast and score older ones. Meant to run every hour (Windows Task Scheduler)
# so the live track record keeps growing until the demo, even when the dashboard is closed.
#
# Register (once, by you):
#   schtasks /Create /SC HOURLY /MO 1 /ST 00:20 /TN "SmogCast live forecast" `
#     /TR "powershell -NoProfile -ExecutionPolicy Bypass -File `"$PWD\scripts\live_hourly.ps1`""
# Remove:
#   schtasks /Delete /TN "SmogCast live forecast" /F
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
& "$root\.venv\Scripts\python.exe" -m src.live *>> "$root\data\live\cron.log"
