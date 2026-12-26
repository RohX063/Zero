param(
    [string]$DataRoot = "C:\ZERO_TEXEL_DATA",
    [int]$FeatureSmokeRows = 0,
    [int]$MaxIterations = 200
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ProcessedDir = Join-Path $DataRoot "processed_final"
$FeatureDir = Join-Path $DataRoot "texel_features"
$BuildDir = Join-Path $RepoRoot "build"
$FeatureExe = Join-Path $BuildDir "Release\zero_texel_feature_dump.exe"
$FeatureExeSingleConfig = Join-Path $BuildDir "zero_texel_feature_dump.exe"
$TunerDir = Join-Path $RepoRoot "tuning\texel"

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments, [string]$Label)
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

$required = @(
    (Join-Path $ProcessedDir "train.csv.gz"),
    (Join-Path $ProcessedDir "validation.csv.gz"),
    (Join-Path $ProcessedDir "holdout.csv.gz")
)
foreach ($file in $required) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Required dataset export is missing: $file"
    }
}

python -c "import numpy, scipy; print('NumPy', numpy.__version__, '| SciPy', scipy.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "Install tuning dependencies first: python -m pip install -r tuning\texel\requirements.txt"
}

New-Item -ItemType Directory -Force -Path $FeatureDir | Out-Null

Invoke-Checked "cmake" @("-S", $RepoRoot, "-B", $BuildDir, "-DBUILD_TESTING=ON") "Configure ZERO"
Invoke-Checked "cmake" @("--build", $BuildDir, "--config", "Release", "--parallel", "4") "Build ZERO and Texel tools"
Invoke-Checked "ctest" @("--test-dir", $BuildDir, "-C", "Release", "--output-on-failure") "Run all C++ tests"
Invoke-Checked "python" @("-m", "unittest", "discover", "-s", $TunerDir, "-p", "test_tune_texel.py", "-v") "Run Texel optimizer unit tests"

if (-not (Test-Path -LiteralPath $FeatureExe -PathType Leaf)) {
    if (Test-Path -LiteralPath $FeatureExeSingleConfig -PathType Leaf) {
        $FeatureExe = $FeatureExeSingleConfig
    } else {
        throw "Feature dumper executable not found in either multi-config or single-config build output."
    }
}

$splits = @("train", "validation", "holdout")
if ($FeatureSmokeRows -gt 0) {
    $splits = @("train")
}

foreach ($split in $splits) {
    $extractArgs = @(
        (Join-Path $TunerDir "extract_features.py"),
        "--input", (Join-Path $ProcessedDir "$split.csv.gz"),
        "--binary", $FeatureExe,
        "--output", (Join-Path $FeatureDir "${split}_features.csv.gz")
    )
    if ($FeatureSmokeRows -gt 0 -and $split -eq "train") {
        $extractArgs += @("--max-rows", [string]$FeatureSmokeRows)
    }
    Invoke-Checked "python" $extractArgs "Extract $split HCE features"
}

if ($FeatureSmokeRows -gt 0) {
    Write-Warning "Smoke extraction requested; NOT running the optimizer on a partial training set."
    Write-Host "Rerun without -FeatureSmokeRows to extract all rows."
    exit 0
}

Invoke-Checked "python" @(
    (Join-Path $TunerDir "tune_texel.py"),
    "--train", (Join-Path $FeatureDir "train_features.csv.gz"),
    "--validation", (Join-Path $FeatureDir "validation_features.csv.gz"),
    "--holdout", (Join-Path $FeatureDir "holdout_features.csv.gz"),
    "--output", (Join-Path $DataRoot "texel_tuning_v0.1_report.json"),
    "--maxiter", [string]$MaxIterations
) "Run ZERO Texel Tuner V0.1"

Write-Host "`nTEXEL TUNING V0.1 COMPLETE" -ForegroundColor Green
Write-Host "Report: $(Join-Path $DataRoot 'texel_tuning_v0.1_report.json')"
Write-Host "Feature files: $FeatureDir"
Write-Host "Note: optimizer output is a candidate calibration report; it does not modify engine weights automatically."
