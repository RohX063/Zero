# ZERO Big Texel V1.0 — Validation Status

## Source/rebase target

- Exact input archive: `ZERO_2.6_R3.5_QS-L0(2).zip`
- SHA-256: `29d71b657736109359865d2c5f674ccf18f00109fc441894f5825edda769d60b`
- The patch was generated against the extracted contents of that archive.
- `git apply --check` passed against a fresh copy of that exact source tree.
- The patch was then applied to that fresh copy, configured, built, and tested.

## Automated checks completed

| Check | Result |
|---|---|
| CMake Release build | Passed with GNU C++ 14.2 |
| CTest | 10/10 passed |
| Python optimizer tests | 4/4 passed |
| Python syntax checks (`extract_big_features.py`, `tune_big_texel_v1.py`, `test_big_texel_optimizer.py`) | Passed |
| Analytic-gradient finite-difference check | Passed |
| Source-provenance priority tests | Passed |
| Candidate parameter schema | 324 HCE parameters + 1 Texel K |

The build emitted two existing warnings in `tests/repetition_search_test.cpp` (`notYet` and `result` set but unused). They did not fail the build or tests.

## Feature-extraction smoke

Using the uploaded `train.csv.gz` export:

- 10,000 positions prepared;
- 10,000 accepted, 0 rejected;
- 281,762 sparse nonzero feature entries;
- maximum absolute original-HCE feature reconstruction residual: **2.200781 cp**.

The residual exists because the source evaluation contains integer division/phase truncation in some terms; the exact V0.1 Q30 score is stored per row as the optimization score anchor.

## Production-score parity check

The original source and patched source were separately built with the same compiler settings. The same 10,000 positions were passed through each version's original `zero_texel_feature_dump`.

Maximum absolute difference was exactly **0 cp** for each of:

- material;
- pawns;
- mobility;
- king safety;
- threats;
- PST;
- total evaluation.

This confirms that the feature-instrumentation changes preserved the original HCE scoring over this 10,000-position sample.

## Optimizer software smoke

The full optimizer path was exercised with a 200-iteration maximum and converged in 38 iterations on a 10,000-row training subset. Smaller validation and holdout stand-ins were taken from the same uploaded training file solely to test the pipeline. **Those smoke metrics are not valid out-of-sample tuning results and must not be used to judge the candidate.**

## Not yet completed

- Windows/MSVC build and tests;
- full feature extraction over all 912,867 training rows, 49,126 validation rows, and 37,140 holdout rows;
- full-data optimization on the user's machine;
- production integration of optimized parameters;
- engine match testing of a Big Texel V1.0 candidate.

The generated header is a candidate artifact only. Production evaluation weights are not overwritten automatically.
