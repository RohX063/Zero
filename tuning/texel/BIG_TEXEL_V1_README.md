# ZERO Big Texel Tuning V1.0 — Windows Quick Start

## 1. Apply the rebased patch

The patch is generated against the exact `ZERO_2.6_R3.5_QS-L0(2).zip` source tree supplied for this work. From your ZERO repository root:

```powershell
git apply --check .\ZERO_BIG_TEXEL_V1.0_REBASED.patch
git apply .\ZERO_BIG_TEXEL_V1.0_REBASED.patch
```

If `git apply --check` fails, stop and send the complete error output. Do not force-apply it.

## 2. Install Python dependencies

```powershell
python -m pip install -r tuning\texel\requirements.txt
```

Requires Python with NumPy and SciPy, plus CMake and a C++17 compiler.

## 3. Smoke test

This configures/builds the feature dumper, runs the C++ regression suite and Python optimizer tests, then extracts a small subset from training only. It does not run optimization:

```powershell
.\tuning\texel\run_big_texel_v1.ps1 -SmokeOnly
```

Expected checks: 10 CTest tests and 4 Python tests pass; the feature dumper accepts all selected rows. Inspect the reported maximum reconstruction residual.

## 4. Full run

Make sure the three exports exist:

```text
C:\ZERO_TEXEL_DATA\processed_final\train.csv.gz
C:\ZERO_TEXEL_DATA\processed_final\validation.csv.gz
C:\ZERO_TEXEL_DATA\processed_final\holdout.csv.gz
```

Then run:

```powershell
.\tuning\texel\run_big_texel_v1.ps1 -MaxIterations 200
```

The run performs build, tests, feature extraction, then optimization. It defaults to `C:\ZERO_TEXEL_DATA\big_texel_v1`. To use a different destination:

```powershell
.\tuning\texel\run_big_texel_v1.ps1 `
  -DataRoot "C:\ZERO_TEXEL_DATA\processed_final" `
  -OutputRoot "C:\ZERO_TEXEL_DATA\big_texel_v1_run2" `
  -MaxIterations 200
```

## 5. Read the result

Open `big_texel_v1_report.json` and check:

- `optimizer.success` and `optimizer.message`;
- initial vs optimized training and validation metrics;
- initial vs optimized holdout metrics;
- `extraction_residuals_cp`;
- `mobility_monotonicity` and `parameter_bound_hits`;
- `candidate_eligible_for_match_test`.

The generated `.hpp` is a candidate parameter artifact only. It does not modify the search evaluator or production weights. A separate integration patch and playing-strength tournament are required.

## Important operational notes

- Preserve a clean checkpoint/backup before applying the patch.
- Do not point the script at the SQLite database; it consumes the exported CSV.GZ splits.
- The feature matrices are sparse, but full extraction creates temporary TSV data and sizable `.npz` files. Ensure several GB of free disk space and adequate available RAM before starting.
- Keep the laptop on AC power, disable sleep for the run, and avoid opening the holdout split manually during model selection.
- The optimizer is a 325-variable calibration (324 HCE coefficients plus logistic K), not a playing-strength optimizer. Lower loss is not an Elo claim.
