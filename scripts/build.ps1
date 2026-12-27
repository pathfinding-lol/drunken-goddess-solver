# Build reflux-solver in release mode.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $cargo = Get-Command cargo -ErrorAction SilentlyContinue
    if (-not $cargo) {
        $cargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
    }
    & $cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    Write-Host ""
    Write-Host "Built:" (Join-Path $root "target\release\reflux-solver.exe")
    Write-Host "Start the web UI with: .\target\release\reflux-solver.exe serve"
}
finally {
    Pop-Location
}
