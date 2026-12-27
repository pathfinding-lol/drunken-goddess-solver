# Build if needed and start the local web UI on http://127.0.0.1:8787 (or pass a port).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run.ps1 [port]
param([int]$Port = 8787)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $exe = Join-Path $root "target\release\reflux-solver.exe"
    # The UI files are embedded in the binary, so an old exe would serve an old page.
    # Rebuild when the exe is missing or older than the manifest, src or ui files.
    $stale = -not (Test-Path $exe)
    if (-not $stale) {
        $exeTime = (Get-Item $exe).LastWriteTimeUtc
        $sources = @(Get-ChildItem -Path (Join-Path $root "src"), (Join-Path $root "ui") -Recurse -File -ErrorAction SilentlyContinue)
        $manifest = Join-Path $root "Cargo.toml"
        if (Test-Path $manifest) { $sources += Get-Item $manifest }
        if (@($sources | Where-Object { $_.LastWriteTimeUtc -gt $exeTime }).Count -gt 0) { $stale = $true }
    }
    if ($stale) {
        Write-Host "Release binary is missing or older than the source; rebuilding..."
        & (Join-Path $PSScriptRoot "build.ps1")
    }
    Write-Host "Starting reflux-solver on http://127.0.0.1:$Port  (Ctrl+C to stop)"
    & $exe serve --port $Port
}
finally {
    Pop-Location
}
