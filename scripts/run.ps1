# Build if needed and start the local web UI on http://127.0.0.1:8787 (or pass a port).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 [port]
param([int]$Port = 8787)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $exe = Join-Path $root "target\release\reflux-solver.exe"
    if (-not (Test-Path $exe)) {
        & (Join-Path $PSScriptRoot "build.ps1")
    }
    Write-Host "Starting reflux-solver on http://127.0.0.1:$Port  (Ctrl+C to stop)"
    & $exe serve --port $Port
}
finally {
    Pop-Location
}
