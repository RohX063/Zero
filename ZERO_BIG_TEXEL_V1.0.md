# ZERO Big Texel Tuning V1.0

## Purpose

Build a source-derived, offline Texel calibration pipeline for ZERO's current handcrafted evaluation. The pipeline extracts a sparse 324-feature representation, fits those coefficients plus the logistic calibration constant, reports train/validation/holdout metrics, and writes a candidate parameter header. It does **not** change the production evaluator automatically.

All feature definitions, defaults, parameter bounds, and regularization are derived from this uploaded ZERO source tree and its dataset. The implementation is independently engineered; it does not import external engine code or parameter tables.

## Parameter inventory

| Feature family | Count | Source-derived contents |
|---|---:|---|
| Pawn structure | 7 | Doubled, isolated, backward, connected, islands, passed-pawn base, passed-pawn advancement units |
| Mobility | 67 | 9 knight curve values, 14 bishop values, 15 rook values, 28 queen values, 1 safe-mobility coefficient |
| King safety | 14 | First-/second-rank shield, missing shield, pawn storm, ring squares/attackers, pawn-ring pressure, heavy attackers, direct attackers, x-ray, safe/unsafe escapes, nonlinear danger, proximity |
| Threats | 12 | Attacked pieces, hanging/loose material, multi-attacks, pawn threats, forks, high-value forks, pins, x-ray targets, skewers, promotion threats, convergence-squared |
| Piece-square tables | 224 | Five horizontally symmetric 8x8 tables represented as 8x4 (160 values), plus the full asymmetric queen table (64 values) |
| **HCE coefficients** | **324** | Material is excluded and remains the fixed centipawn anchor |
| Texel logistic K | 1 | Optimized in log space |
| **Total variables** | **325** | |

The generated `tuning/texel/parameter_inventory.json` and each extracted split's `*_schema.json` are the executable schema; the summary above is explanatory.

## Starting point

The optimizer starts from the V0.1 block-calibrated component scales applied to ZERO's source-derived coefficients:

- Pawns: 1.4531978243083161
- Mobility: 1.191812097688241
- King safety: 1.1106622999939653
- Threats: 1.2721086084319426
- PST: 0.7825110977147867
- Material: fixed at 1.0
- Texel K: 0.5927750804251387

For each training row, the exact V0.1 Q30 score is retained as a score anchor. The candidate score is that anchor plus the dot product of extracted features with parameter deltas. This preserves the integer-rounded starting profile rather than re-creating it with floating-point block multipliers.

## Dataset policy

Expected inputs under `C:\ZERO_TEXEL_DATA\processed_final`:

- `train.csv.gz`
- `validation.csv.gz`
- `holdout.csv.gz`

The source weights are:

| Source | Weight |
|---|---:|
| Lichess Broadcast, both rated 2200+ | 1.00 |
| Lichess Standard Rated, both rated 1800+ | 0.25 |
| ZERO R3.4 Clean self-play | 0.20 |
| ZERO R3.5 pre-repetition-fix | 0.00 |
| Unrecognized source | 0.00 |

Some identical position rows carry more than one provenance tag. Such rows are assigned the highest-priority eligible provenance: Broadcast, then Standard Rated, then ZERO R3.4 self-play. A pre-fix tag does not suppress a position that also has an eligible source. A row whose only source is pre-fix or unrecognized remains excluded.

Training contributes gradients. Validation is evaluated after fitting and is not used for optimizer updates. Holdout is loaded only after the optimizer returns and does not influence parameter selection.

## Objective

The optimizer uses a Texel logistic outcome model:

`p = 1 / (1 + 10^(-K * eval_cp / 400))`

with weighted mean-squared probability error. Material remains fixed. The code uses an analytical gradient with bounded L-BFGS-B and applies:

- L2 anchoring to V0.1's start parameters;
- second-difference smoothness on the four mobility curves;
- a soft nondecreasing constraint on mobility curves;
- neighboring-cell smoothness on PST adjustments.

The output candidate is eligible for a playing-strength pilot only when the optimizer reports convergence, validation and untouched holdout weighted MSE both improve over the V0.1 starting candidate, and mobility curves have no monotonicity violations. Eligibility is a gate for testing, not an Elo claim.

## Exactness and approximation notes

- The extractor obtains raw features from ZERO's own evaluation functions and PST tables.
- The V0.1 Q30 score is computed from the source-derived `EvaluationBreakdown` and exact fixed-point V0.1 coefficients.
- King-safety phase scaling includes integer division in the engine; the exported feature basis represents those phase weights continuously.
- Hanging/loose material terms also use integer division in the engine; the feature basis represents the `/100` scale continuously.
- Consequently, the source reconstruction is checked with a per-position residual. In the 10,000-row smoke extraction against the supplied training export, all rows were accepted and the maximum absolute original-HCE reconstruction residual was 2.200781 cp. Re-run this check on the complete Windows dataset; do not assume the smoke maximum is universal.
- This is an offline feature model. The generated candidate header is not automatically included in ZERO's production search. A separate, reviewed integration step and engine matches are required before promotion.
- A separate original-vs-patched parity check on 10,000 training positions produced exactly zero centipawn difference in each original evaluation component (material, pawns, mobility, king safety, threats, PST, total). The feature-instrumentation changes therefore preserved the current evaluator's scores over that sample.

## Run on Windows

From the repository root, after applying the rebased patch:

```powershell
python -m pip install -r tuning\texel\requirements.txt

# Build, run C++/Python checks, and exercise 1,000 training rows only:
.\tuning\texel\run_big_texel_v1.ps1 -SmokeOnly

# Full feature extraction and 200-iteration maximum optimization:
.\tuning\texel\run_big_texel_v1.ps1 -MaxIterations 200
```

The full run creates a new output directory at `C:\ZERO_TEXEL_DATA\big_texel_v1`. If it already exists, choose a new `-OutputRoot` or explicitly pass `-Force` to replace it.

For a custom root or paths, see the script parameters with:

```powershell
Get-Help .\tuning\texel\run_big_texel_v1.ps1 -Detailed
```

## Outputs

- `features\train_X.npz`, `train_meta.npz`, `train_schema.json`, `train_manifest.json`
- equivalent `validation_*` and `holdout_*` files
- `big_texel_v1_report.json`
- `big_texel_v1_candidate_parameters.json`
- `big_texel_v1_candidate.hpp`

The original production weights remain unchanged. Review the report and candidate before any production integration.
