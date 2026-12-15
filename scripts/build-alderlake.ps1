param(
    [string]$DeployTo = "",
    [switch]$SkipTests,
    [switch]$Online
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    $env:RUSTFLAGS = "-C target-cpu=alderlake"
    Write-Host "[build-alderlake] RUSTFLAGS=$($env:RUSTFLAGS)" -ForegroundColor Cyan

    $offlineArgs = if ($Online) { @("--locked") } else { @("--offline", "--locked") }

    if (-not $SkipTests) {
        Write-Host "[build-alderlake] Running unit tests (larp-hle, larp-gpu, larp)..." -ForegroundColor Cyan
        & cargo test @offlineArgs --lib -p larp-hle
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        & cargo test @offlineArgs --lib -p larp-gpu -- --skip telemetry_never_claims_calibration_when_blocked_or_failed --skip texture_reader_sizing_and_routing
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        & cargo test @offlineArgs -p larp
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        & cargo test @offlineArgs -p larp-gpu --test v072_cache_compat -- --skip shipped_replacements
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "[build-alderlake] Building Fat-LTO release vodka.exe for Intel Alder Lake..." -ForegroundColor Cyan
    & cargo build @offlineArgs --release -p larp
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $built = Join-Path $repoRoot "target\release\vodka.exe"
    if (-not (Test-Path $built)) {
        throw "Built binary not found at $built"
    }

    $hash = (Get-FileHash -Path $built -Algorithm SHA256).Hash
    $size = (Get-Item $built).Length
    Write-Host "[build-alderlake] Built: $built ($size bytes, SHA256=$hash)" -ForegroundColor Green

    if ($DeployTo -ne "") {
        $backup = "$DeployTo.bak"
        if ((Test-Path $DeployTo) -and -not (Test-Path $backup)) {
            Copy-Item -Path $DeployTo -Destination $backup -Force
            Write-Host "[build-alderlake] Backed up original binary to $backup" -ForegroundColor Yellow
        }
        Copy-Item -Path $built -Destination $DeployTo -Force
        Write-Host "[build-alderlake] Deployed to $DeployTo" -ForegroundColor Green
        & $DeployTo --version
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}
