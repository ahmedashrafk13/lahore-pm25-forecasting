# Final pre-submission refresh: airport visibility check, observation log, final report,
# then commit and push. Scheduled once for 27 Dec 2026 (task "SmogCast final refresh");
# safe to run by hand at any time.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\final_refresh.ps1 [-NoPush]
#
# It only processes data that already exists: observation-log rows come from the team,
# never from this script.
param([switch]$NoPush)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$py  = "$root\.venv\Scripts\python.exe"
$log = "$root\results\final_refresh.log"

function Write-Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File $log -Append -Encoding utf8 }
function Invoke-Step($name, [string[]]$pyArgs) {
    Write-Log "START $name"
    & $py @pyArgs 2>&1 | ForEach-Object { "$_" } | Out-File $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { Write-Log "FAILED $name (exit $LASTEXITCODE)"; return $false }
    Write-Log "OK    $name"; return $true
}

Write-Log "==== final refresh ===="
# The airport fetch needs the network; if it fails the report keeps the last good copy.
$null = Invoke-Step "fetch_metar"      @("-m", "src.fetch_metar")
$null = Invoke-Step "visibility_check" @("-m", "src.visibility_check")
$null = Invoke-Step "airport_log"      @("-m", "src.airport_log")
$null = Invoke-Step "obs_log"          @("-m", "src.obs_log")
if (-not (Invoke-Step "build_final_report" @("reports\build_final_report.py"))) {
    Write-Log "report build failed; nothing committed"; exit 1
}

git add -A 2>&1 | ForEach-Object { "$_" } | Out-File $log -Append -Encoding utf8
git diff --cached --quiet
if ($LASTEXITCODE -eq 0) { Write-Log "no changes to commit"; exit 0 }
git commit -q -m "Final refresh: airport visibility check, observation log and report ($(Get-Date -Format 'yyyy-MM-dd'))" 2>&1 | ForEach-Object { "$_" } | Out-File $log -Append -Encoding utf8
Write-Log "committed $(git log -1 --format=%h)"
if ($NoPush) { Write-Log "push skipped (-NoPush)"; exit 0 }
git push origin main 2>&1 | ForEach-Object { "$_" } | Out-File $log -Append -Encoding utf8
if ($LASTEXITCODE -ne 0) { Write-Log "PUSH FAILED (exit $LASTEXITCODE)"; exit 1 }
Write-Log "pushed"
