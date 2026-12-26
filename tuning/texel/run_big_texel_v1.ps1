<#
.SYNOPSIS
    Builds and runs ZERO Big Texel Tuning V1.0.
.DESCRIPTION
    Configures the project, builds the engine and feature dumper, runs C++ and
    Python regression tests, extracts sparse 324-feature matrices, and runs the
    bounded Texel optimizer. The generated candidate does not modify production
    evaluation automatically.
.PARAMETER DataRoot
    Directory containing train.csv.gz, validation.csv.gz, and holdout.csv.gz.
.PARAMETER OutputRoot
    New directory for feature matrices, report, JSON parameters, and candidate header.
.PARAMETER BuildDir
    CMake build directory relative to the repository root.
.PARAMETER MaxIterations
    L-BFGS-B maximum iteration limit.
.PARAMETER SmokeOnly
    Run build/tests and extract only a small training subset; do not optimize.
.PARAMETER SmokeRows
    Number of training rows used by SmokeOnly.
.PARAMETER Force
    Remove and recreate OutputRoot if it already exists.
.EXAMPLE
    .	uning	exelun_big_texel_v1.ps1 -SmokeOnly
.EXAMPLE
    .	uning	exelun_big_texel_v1.ps1 -MaxIterations 200
#>
[CmdletBinding()]
param(
    [string]$DataRoot = "C:\ZERO_TEXEL_DATA\processed_final",
    [string]$OutputRoot = "C:\ZERO_TEXEL_DATA\big_texel_v1",
    [string]$BuildDir = "build-big-texel-v1",
    [int]$MaxIterations = 200,
    [switch]$SmokeOnly,
    [int]$SmokeRows = 1000,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Program,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$Label
    )
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

$repoRoot = (Resolve-Path ".").Path
$trainPath = Join-Path $DataRoot "train.csv.gz"
$validationPath = Join-Path $DataRoot "validation.csv.gz"
$holdoutPath = Join-Path $DataRoot "holdout.csv.gz"
$extractor = Join-Path $repoRoot "tuning\texel\extract_big_features.py"
$optimizer = Join-Path $repoRoot "tuning\texel\tune_big_texel_v1.py"
$pythonTests = Join-Path $repoRoot "tuning\texel\test_big_texel_optimizer.py"

if ($MaxIterations -lt 1) { throw "MaxIterations must be at least 1." }
if ($SmokeRows -lt 1) { throw "SmokeRows must be at least 1." }
foreach ($required in @($extractor, $optimizer, $pythonTests, $trainPath)) {
    if (-not (Test-Path $required -PathType Leaf)) { throw "Required file not found: $required" }
}
if (-not $SmokeOnly) {
    foreach ($required in @($validationPath, $holdoutPath)) {
        if (-not (Test-Path $required -PathType Leaf)) { throw "Required split not found: $required" }
    }
}

Write-Host "ZERO Big Texel V1.0 preflight" -ForegroundColor Green
Write-Host "Repository: $repoRoot"
Write-Host "Training:   $trainPath"
if (-not $SmokeOnly) {
    Write-Host "Validation: $validationPath"
    Write-Host "Holdout:    $holdoutPath"
}
Write-Host "Mode:       $(if ($SmokeOnly) { 'smoke only' } else { 'full dataset' })"

Invoke-Checked -Program "python" -Arguments @("-c", "import numpy, scipy; print('NumPy', numpy.__version__, '| SciPy', scipy.__version__)") -Label "Check Python dependencies"
Invoke-Checked -Program "cmake" -Arguments @("-S", ".", "-B", $BuildDir, "-DBUILD_TESTING=ON", "-DCMAKE_BUILD_TYPE=Release") -Label "Configure ZERO and feature extractor"
Invoke-Checked -Program "cmake" -Arguments @("--build", $BuildDir, "--config", "Release", "--parallel", "4") -Label "Build ZERO, dumper and tests"
Invoke-Checked -Program "ctest" -Arguments @("--test-dir", $BuildDir, "-C", "Release", "--output-on-failure") -Label "Run C++ regression suite"
Invoke-Checked -Program "python" -Arguments @($pythonTests) -Label "Run Big Texel Python tests"

$featureDumpCandidates = @(
    (Join-Path $BuildDir "Release\zero_big_texel_feature_dump.exe"),
    (Join-Path $BuildDir "zero_big_texel_feature_dump.exe"),
    (Join-Path $BuildDir "zero_big_texel_feature_dump")
)
$featureDump = $featureDumpCandidates | Where-Object { Test-Path $_ -PathType Leaf } | Select-Object -First 1
if (-not $featureDump) { throw "Built feature-dump executable was not found under $BuildDir." }

if ((Test-Path $OutputRoot) -and -not $Force) {
    throw "Output directory already exists: $OutputRoot. Choose a new OutputRoot or pass -Force to reuse it."
}
if ((Test-Path $OutputRoot) -and $Force) {
    Remove-Item -LiteralPath $OutputRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

if ($SmokeOnly) {
    $smokePrefix = Join-Path $OutputRoot "smoke_train"
    Invoke-Checked -Program "python" -Arguments @(
        $extractor, "--input", $trainPath, "--binary", $featureDump,
        "--out-prefix", $smokePrefix, "--max-rows", "$SmokeRows",
        "--work-dir", $OutputRoot
    ) -Label "Extract smoke subset ($SmokeRows rows)"
    Write-Host "`nSMOKE COMPLETE. No tuning was run." -ForegroundColor Green
    Write-Host "Feature files: $OutputRoot"
    exit 0
}

$trainPrefix = Join-Path $OutputRoot "train"
$validationPrefix = Join-Path $OutputRoot "validation"
$holdoutPrefix = Join-Path $OutputRoot "holdout"
foreach ($spec in @(
    @{ Input = $trainPath; Prefix = $trainPrefix; Name = "training" },
    @{ Input = $validationPath; Prefix = $validationPrefix; Name = "validation" },
    @{ Input = $holdoutPath; Prefix = $holdoutPrefix; Name = "holdout" }
)) {
    Invoke-Checked -Program "python" -Arguments @(
        $extractor, "--input", $spec.Input, "--binary", $featureDump,
        "--out-prefix", $spec.Prefix, "--work-dir", $OutputRoot
    ) -Label "Extract $($spec.Name) features"
}

$reportPath = Join-Path $OutputRoot "big_texel_v1_report.json"
Invoke-Checked -Program "python" -Arguments @(
    $optimizer,
    "--train-prefix", $trainPrefix,
    "--validation-prefix", $validationPrefix,
    "--holdout-prefix", $holdoutPrefix,
    "--output", $reportPath,
    "--maxiter", "$MaxIterations"
) -Label "Optimize 324 HCE parameters + Texel K"

Write-Host "`nBIG TEXEL V1.0 PIPELINE COMPLETE" -ForegroundColor Green
Write-Host "Report:    $reportPath"
Write-Host "Candidate: $(Join-Path $OutputRoot 'big_texel_v1_candidate_parameters.json')"
Write-Host "Header:    $(Join-Path $OutputRoot 'big_texel_v1_candidate.hpp')"
Write-Host "Reminder: candidate parameters are not integrated into the production engine automatically."
