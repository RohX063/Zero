# ZERO Texel Tuner V0.1 — HCE block-calibration pilot

This is the first reproducible Texel-tuning stage for ZERO 2.6 R3.5 QS-L0.

## Scope

V0.1 exposes the exact aggregate score contributions produced by the existing HCE:

- material
- pawn structure
- mobility
- king safety
- threats
- piece-square tables (PST)

The feature dumper calls the production ZERO evaluation modules. `evaluatePosition()` remains the sum of the same six components. A regression test compares the new breakdown against an independent reconstruction of the previous evaluation expression.

The V0.1 optimizer tunes five relative component scales while keeping material at 1.0 as the centipawn anchor, and calibrates the Texel logistic constant `K`. This is deliberately a *block-level calibration*, not yet individual tuning of every internal coefficient or the 384 PST square entries. Those are later stages.

## Requirements

- CMake 3.16+
- C++17 compiler (MSVC, GCC or Clang)
- Python 3.10+
- Python packages in `requirements.txt` (`numpy`, `scipy`)

No change is made to search parameters. The production HCE at all scales equal to 1.0 must match the original evaluator exactly.

## Windows build

Run from the ZERO repository root in PowerShell:

```powershell
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

Expected: 9 tests pass, including `texel_evaluation_breakdown`.

The feature dumper should be at:

```text
build\Release\zero_texel_feature_dump.exe
```

Install Python dependencies:

```powershell
python -m pip install -r tuning/texel/requirements.txt
```

## Extract feature datasets

The collector exports must be present locally:

```text
C:\ZERO_TEXEL_DATA\processed_final\
    train.csv.gz
    validation.csv.gz
    holdout.csv.gz
```

Extract features separately for each split:

```powershell
python tuning/texel/extract_features.py `
  --input "C:\ZERO_TEXEL_DATA\processed_final\train.csv.gz" `
  --binary "build\Release\zero_texel_feature_dump.exe" `
  --output "C:\ZERO_TEXEL_DATA\texel_features\train_features.csv.gz"

python tuning/texel/extract_features.py `
  --input "C:\ZERO_TEXEL_DATA\processed_final\validation.csv.gz" `
  --binary "build\Release\zero_texel_feature_dump.exe" `
  --output "C:\ZERO_TEXEL_DATA\texel_features\validation_features.csv.gz"

python tuning/texel/extract_features.py `
  --input "C:\ZERO_TEXEL_DATA\processed_final\holdout.csv.gz" `
  --binary "build\Release\zero_texel_feature_dump.exe" `
  --output "C:\ZERO_TEXEL_DATA\texel_features\holdout_features.csv.gz"
```

Optional first smoke test: append `--max-rows 1000` to the training extraction command. Do not use smoke-test files for tuning.

The script makes a temporary TSV file in the output directory, invokes the C++ evaluator, then compresses the feature CSV. It removes temporary files after success.

## Run the Texel optimizer

```powershell
python tuning/texel/tune_texel.py `
  --train "C:\ZERO_TEXEL_DATA\texel_features\train_features.csv.gz" `
  --validation "C:\ZERO_TEXEL_DATA\texel_features\validation_features.csv.gz" `
  --holdout "C:\ZERO_TEXEL_DATA\texel_features\holdout_features.csv.gz" `
  --output "C:\ZERO_TEXEL_DATA\texel_tuning_v0.1_report.json" `
  --maxiter 200
```

The holdout split is evaluated only after optimization; it is not used to fit parameters.

## Source weighting

Default sample weights:

| Source | Weight |
|---|---:|
| Lichess Broadcast (both ratings >= 2200) | 1.00 |
| Lichess Standard Rated supplementary | 0.25 |
| ZERO R3.4 self-play | 0.20 |
| ZERO R3.5 vs R3.4 pre-repetition-fix | 0.00 (excluded) |

Rows tagged with multiple sources are treated according to the highest-priority matching source, except any row tagged with the pre-fix R3.5 source is excluded. This is a pragmatic first-pass policy; the provenance-level targets are already aggregated by the collector, so source-specific outcome components cannot be perfectly separated after aggregation.

## Interpretation and safeguards

- Evaluation and target are White-centric: positive evaluation predicts a White-favourable result.
- Targets may be soft labels because repeated positions can have multiple game outcomes.
- Loss is weighted mean-squared error between the Texel logistic probability and target.
- Material is fixed at scale 1.0 to anchor the engine's centipawn scale and avoid an identifiability problem between all component scales and `K`.
- Validation is used for model assessment, not gradient updates.
- Holdout remains untouched during optimization.
- A lower Texel loss is not proof of stronger play. A tuned candidate must be tested in paired-color engine matches against a frozen baseline.
- Preserve the original HCE parameter values and the report. Do not overwrite the engine with optimized weights automatically.

## Output

The optimizer writes a JSON report containing source counts, exclusions, baseline/tuned weights, optimizer status, training/validation metrics, and optional holdout metrics. It does not modify ZERO source code or engine parameters.
