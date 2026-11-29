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
    [ValidateSet("1", "2", "3", "all")]
    [string]$Batch = "all",
    [string]$Only = "",
    [string]$Workspace = "C:\sfc_workspace",
    [string]$RgMbList = "64,128",
    [string]$S3Endpoint = "",
    [switch]$PreserveExisting,
    [switch]$SkipEngines,
    [switch]$GitPush
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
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
    # Auto-discover JAVA_HOME on Windows if not set in current session
    if (-not $env:JAVA_HOME -or -not (Test-Path (Join-Path $env:JAVA_HOME "bin\java.exe"))) {
        $JdkRoots = @(
            (Join-Path $Workspace "jdk\jdk-*"),
            "C:\Program Files\Microsoft\jdk-*",
            "C:\Program Files\Eclipse Adoptium\jdk-*",
            "C:\Program Files\Java\jdk-*",
            "C:\Program Files\Amazon Corretto\jdk*",
            "C:\Program Files\Android\openjdk\jdk-*"
        )
        $FoundJdk = Get-Item $JdkRoots -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '17|21' } |
            Sort-Object @{Expression = { if ($_.Name -match '^jdk-17') { 0 } else { 1 } }}, @{Expression = { $_.Name }; Descending = $true} |
            Select-Object -First 1
        if ($FoundJdk) {
            $env:JAVA_HOME = $FoundJdk.FullName
            $env:PATH = "$(Join-Path $env:JAVA_HOME 'bin');$env:PATH"
            Write-Host "Auto-detected JAVA_HOME: $env:JAVA_HOME" -ForegroundColor Green
        }
    }
    if (-not (Get-Command java -ErrorAction SilentlyContinue)) {
        throw "Java (JDK 17+) not found. Install via: winget install -e --id Microsoft.OpenJDK.17"
    }
    # Auto-discover Maven if installed via WinGet/Choco/Program Files but PATH not refreshed
    if (-not (Get-Command mvn -ErrorAction SilentlyContinue)) {
        $MvnBins = @(
            "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Apache.Maven*\*\bin",
            "C:\ProgramData\chocolatey\lib\maven\*\bin",
            "C:\Program Files\Apache\maven*\bin",
            "C:\tools\apache-maven*\bin"
        )
        $FoundMvn = Get-Item $MvnBins -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($FoundMvn) {
            $env:PATH = "$($FoundMvn.FullName);$env:PATH"
            Write-Host "Auto-detected Maven: $($FoundMvn.FullName)" -ForegroundColor Green
        }
    }
    if (-not (Get-Command mvn -ErrorAction SilentlyContinue)) {
        throw "Maven not found. Install via: winget install -e --id Apache.Maven"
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

# Auto-discover WinLibs / MinGW64 / LLVM GCC or Clang on Windows for native-c (__int128)
if (-not (Get-Command gcc -ErrorAction SilentlyContinue) -and -not (Get-Command clang -ErrorAction SilentlyContinue)) {
    $CcBins = @(
        "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\BrechtSanders.WinLibs*\mingw64\bin",
        "C:\Program Files\LLVM\bin",
        "C:\msys64\ucrt64\bin",
        "C:\msys64\mingw64\bin"
    )
    $FoundCc = Get-Item $CcBins -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($FoundCc) {
        $env:PATH = "$($FoundCc.FullName);$env:PATH"
        Write-Host "Auto-detected C11 compiler: $($FoundCc.FullName)" -ForegroundColor Green
    }
}

& $VenvPython -m pip install --quiet setuptools wheel

# Optional: build C extension if clang/gcc is installed; otherwise pure-Python exact fallback is used automatically
$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $VenvPython -c "import sfc_crossings._native" *> $null
$HasNative = ($LASTEXITCODE -eq 0)
if (-not $HasNative) {
    & $VenvPython -m pip install --quiet --no-build-isolation -e .\sfc_crossings_lib *> $null
    $BuildRc = $LASTEXITCODE
} else {
    $BuildRc = 0
}
$ErrorActionPreference = $PrevEap
if ($BuildRc -ne 0) {
    Write-Host "Note: GCC/Clang (__int128) not found; using exact pure-Python 2D counter fallback." -ForegroundColor Yellow
}

Write-Host "=== [4/4] Running evaluation suite (Mode=$Mode, Batch=$Batch, Only='$Only', Workspace=$Workspace) ===" -ForegroundColor Cyan
$ArgsList = @("-B", "-m", "tools.eval_devbox_suite", "run", "--mode", $Mode, "--batch", $Batch, "--workspace", $Workspace, "--rg-mb-list", $RgMbList)
if ($Only -ne "") { $ArgsList += @("--only", $Only) }
if ($PreserveExisting) { $ArgsList += "--preserve-existing" }
if ($S3Endpoint -ne "") { $ArgsList += @("--s3-endpoint", $S3Endpoint) }
if ($SkipEngines) { $ArgsList += "--skip-engines" }
& $VenvPython @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "Experiment suite failed with exit code $LASTEXITCODE"
}

Write-Host "Results written to .\exp_results\ (VERDICT.md + compact JSON summaries)." -ForegroundColor Green
if ($GitPush) {
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    git add exp_results
    git commit -m "Update Windows DevBox ($Mode) experiment results"
    git push
    $PushRc = $LASTEXITCODE
    $ErrorActionPreference = $PrevEap
    if ($PushRc -ne 0) {
        throw "git push failed with exit code $PushRc"
    }
    Write-Host "Pushed .\exp_results\ to remote." -ForegroundColor Green
} else {
    Write-Host "If VERDICT above shows PASS, upload results with:" -ForegroundColor Cyan
    Write-Host "  git add exp_results && git commit -m 'Add Windows DevBox results' && git push"
}
