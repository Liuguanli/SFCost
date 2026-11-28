<#
.SYNOPSIS
    One-command Native Windows DevBox bootstrap & experiment runner for SFCost.
    Stores all datasets, Hadoop winutils, Python venv, and temp tables in C:\sfc_workspace
    and writes compact Git-tracked results + Go/No-Go verdict into .\exp_results\.

.EXAMPLE
    # Step 1 (3-minute smoke verification right after cloning):
    powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode smoke

    # Step 2 (Full paper benchmark on 16-thread / 64 GB DevBox):
    powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full

    # Optional: automatically commit & push .\exp_results\ if run succeeds:
    powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -GitPush
#>
param(
    [ValidateSet("smoke", "full")]
    [string]$Mode = "smoke",
    [string]$Workspace = "C:\sfc_workspace",
    [switch]$SkipEngines,
    [switch]$GitPush
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== [1/4] Preparing C: drive workspace at $Workspace ===" -ForegroundColor Cyan
$DataDir   = Join-Path $Workspace "data"
$HadoopDir = Join-Path $Workspace "hadoop"
$HadoopBin = Join-Path $HadoopDir "bin"
$TmpDir    = Join-Path $Workspace "tmp"
$VenvDir   = Join-Path $Workspace "venv"
foreach ($d in @($DataDir, $HadoopBin, $TmpDir)) {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

# Set short temp paths so Spark/Hudi/Delta never hit Windows 260-char MAX_PATH
$env:TEMP = $TmpDir
$env:TMP  = $TmpDir

if (-not $SkipEngines) {
    Write-Host "=== [2/4] Checking JDK 17+, Maven, and Hadoop winutils.exe ===" -ForegroundColor Cyan
    if (-not (Get-Command java -ErrorAction SilentlyContinue)) {
        throw "Java (JDK 17+) not found in PATH. Install via: winget install Microsoft.OpenJDK.17"
    }
    if (-not (Get-Command mvn -ErrorAction SilentlyContinue)) {
        throw "Maven not found in PATH. Install via: winget install Apache.Maven"
    }
    $WinUtils = Join-Path $HadoopBin "winutils.exe"
    $HadoopDll = Join-Path $HadoopBin "hadoop.dll"
    $BaseUrl = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.3.6/bin"
    if (-not (Test-Path $WinUtils)) {
        Write-Host "Downloading winutils.exe -> $WinUtils ..."
        Invoke-WebRequest -Uri "$BaseUrl/winutils.exe" -OutFile $WinUtils -UseBasicParsing
    }
    if (-not (Test-Path $HadoopDll)) {
        Write-Host "Downloading hadoop.dll -> $HadoopDll ..."
        Invoke-WebRequest -Uri "$BaseUrl/hadoop.dll" -OutFile $HadoopDll -UseBasicParsing
    }
    $env:HADOOP_HOME = $HadoopDir
    $env:PATH = "$HadoopBin;$env:PATH"
} else {
    Write-Host "=== [2/4] Skipping Java/Spark check (-SkipEngines specified) ===" -ForegroundColor Yellow
}

Write-Host "=== [3/4] Setting up Python virtual environment in $VenvDir ===" -ForegroundColor Cyan
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    python -m venv $VenvDir
}
& $VenvPython -m pip install --quiet --upgrade pip
& $VenvPython -m pip install --quiet numpy pyarrow duckdb matplotlib fsspec

# Optional: build C extension if clang/gcc is installed; otherwise pure-Python exact fallback is used automatically
& $VenvPython -m pip install --quiet --no-build-isolation -e .\sfc_crossings_lib 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Note: GCC/Clang (__int128) not found; using exact pure-Python 2D counter fallback." -ForegroundColor Yellow
}

Write-Host "=== [4/4] Running evaluation suite (Mode=$Mode, Workspace=$Workspace) ===" -ForegroundColor Cyan
$ArgsList = @("-B", "-m", "tools.eval_devbox_suite", "run", "--mode", $Mode, "--workspace", $Workspace)
if ($SkipEngines) { $ArgsList += "--skip-engines" }
& $VenvPython @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "Experiment suite failed with exit code $LASTEXITCODE"
}

Write-Host "Results written to .\exp_results\ (VERDICT.md + compact JSON summaries)." -ForegroundColor Green
if ($GitPush) {
    git add exp_results
    git commit -m "Update Windows DevBox ($Mode) experiment results"
    git push
    Write-Host "Pushed .\exp_results\ to remote." -ForegroundColor Green
} else {
    Write-Host "If VERDICT above shows PASS, upload results with:" -ForegroundColor Cyan
    Write-Host "  git add exp_results && git commit -m 'Add Windows DevBox results' && git push"
}
