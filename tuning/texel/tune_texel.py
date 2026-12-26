#!/usr/bin/env python3
"""Block-level Texel tuner for ZERO's current handcrafted evaluation.

The first experiment calibrates five HCE component scales while keeping the
material component as the centipawn anchor. It does not yet optimize individual
PST squares or every internal pawn/king/threat coefficient.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

FEATURES = ["material", "pawns", "mobility", "king_safety", "threats", "pst"]
TEXEL_ALPHA = math.log(10.0) / 400.0


def source_weight(source_text: str) -> tuple[float, str]:
    source = source_text.lower()
    # Known pre-fix engine games are quarantined from the first tuning run.
    if "zero_r35_vs_r34_pre_repetition_fix" in source:
        return 0.0, "excluded_pre_repetition_fix"
    if "lichess_broadcast" in source:
        return 1.0, "broadcast_primary"
    if "lichess_standard_rated" in source:
        return 0.25, "standard_supplementary"
    if "zero_r34_clean_vs_r34" in source:
        return 0.20, "zero_selfplay_supplementary"
    return 0.0, "unrecognized_source"


def load_dataset(path: Path, max_rows: int = 0):
    if not path.is_file():
        raise FileNotFoundError(path)

    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        row_count = max(0, sum(1 for _ in f) - 1)
    if max_rows:
        row_count = min(row_count, max_rows)
    if row_count == 0:
        raise ValueError(f"No data rows found in {path}")

    x = np.empty((row_count, len(FEATURES)), dtype=np.float64)
    y = np.empty(row_count, dtype=np.float64)
    w = np.empty(row_count, dtype=np.float64)
    counters = Counter()
    source_counts = Counter()
    kept = 0

    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"target", "sources", *FEATURES}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")

        for row_index, row in enumerate(reader):
            if max_rows and row_index >= max_rows:
                break
            sample_weight, category = source_weight(row["sources"])
            counters[category] += 1
            source_counts[row["sources"]] += 1
            if sample_weight <= 0.0:
                continue

            try:
                target = float(row["target"])
                values = [float(row[name]) for name in FEATURES]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric field at data row {row_index + 2}") from exc

            if not 0.0 <= target <= 1.0:
                raise ValueError(f"Target outside [0,1] at data row {row_index + 2}")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite feature at data row {row_index + 2}")

            x[kept, :] = values
            y[kept] = target
            w[kept] = sample_weight
            kept += 1

    if kept == 0:
        raise ValueError(f"No rows eligible for tuning in {path}")
    x, y, w = x[:kept], y[:kept], w[:kept]
    return x, y, w, counters, source_counts


def evaluate_model(x: np.ndarray, params: np.ndarray):
    # material is the fixed scale anchor; tune remaining five HCE blocks.
    k = float(np.exp(params[0]))
    scales = np.exp(params[1:])
    scores = x[:, 0] + x[:, 1:] @ scales
    probabilities = expit(TEXEL_ALPHA * k * scores)
    return scores, probabilities


def weighted_metrics(x, y, w, params):
    scores, probs = evaluate_model(x, params)
    total_weight = float(w.sum())
    mse = float(np.sum(w * np.square(probs - y)) / total_weight)
    mae = float(np.sum(w * np.abs(probs - y)) / total_weight)
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0 - eps)
    logloss = float(
        np.sum(w * (-(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped))))
        / total_weight
    )
    return {
        "weighted_mse": mse,
        "weighted_mae": mae,
        "weighted_log_loss": logloss,
        "mean_abs_eval_cp": float(np.sum(w * np.abs(scores)) / total_weight),
        "effective_weight": total_weight,
        "rows": int(len(y)),
    }


def objective_and_gradient(params, x, y, w, regularization):
    k = float(np.exp(params[0]))
    scales = np.exp(params[1:])
    eval_cp = x[:, 0] + x[:, 1:] @ scales
    z = TEXEL_ALPHA * k * eval_cp
    p = expit(z)
    residual = p - y
    total_weight = float(w.sum())
    weighted_residual = w * residual * p * (1.0 - p)
    loss = float(np.sum(w * residual * residual) / total_weight)
    loss += regularization * float(np.dot(params[1:], params[1:]))

    common = (2.0 / total_weight) * weighted_residual * TEXEL_ALPHA * k
    grad_scales = common @ x[:, 1:]
    grad_logs = grad_scales * scales
    grad_log_k = float(np.sum(common * eval_cp))
    grad = np.concatenate(([grad_log_k], grad_logs))
    grad[1:] += 2.0 * regularization * params[1:]
    return loss, grad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True, help="Training feature CSV.GZ")
    ap.add_argument("--validation", required=True, help="Validation feature CSV.GZ")
    ap.add_argument("--holdout", help="Optional holdout feature CSV.GZ; evaluation only")
    ap.add_argument("--output", required=True, help="Output JSON parameter/report file")
    ap.add_argument("--max-train-rows", type=int, default=0, help="Smoke test only")
    ap.add_argument("--max-validation-rows", type=int, default=0, help="Smoke test only")
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--regularization", type=float, default=0.001)
    args = ap.parse_args()

    train_path = Path(args.train)
    validation_path = Path(args.validation)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading training features...", flush=True)
    x_train, y_train, w_train, train_counts, train_sources = load_dataset(
        train_path, args.max_train_rows
    )
    print("Loading validation features...", flush=True)
    x_val, y_val, w_val, val_counts, val_sources = load_dataset(
        validation_path, args.max_validation_rows
    )

    # Initial baseline uses every current component at scale 1.0. K is calibrated
    # on training data only, then the comparison is made on validation.
    baseline_result = minimize_scalar(
        lambda log_k: weighted_metrics(
            x_train, y_train, w_train,
            np.array([log_k] + [0.0] * 5, dtype=np.float64)
        )["weighted_mse"],
        bounds=(math.log(0.2), math.log(3.0)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    baseline_params = np.array([baseline_result.x] + [0.0] * 5, dtype=np.float64)

    print("Optimizing HCE block scales (material scale remains fixed at 1.0)...", flush=True)
    initial = np.zeros(6, dtype=np.float64)
    bounds = [(math.log(0.2), math.log(3.0))] + [
        (math.log(0.25), math.log(4.0))
    ] * 5

    result = minimize(
        objective_and_gradient,
        initial,
        args=(x_train, y_train, w_train, args.regularization),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": args.maxiter, "ftol": 1e-10, "maxls": 30},
    )
    tuned_params = result.x

    report = {
        "project": "ZERO Texel Tuner V0.1",
        "method": "Texel logistic model with weighted mean-squared probability error",
        "model_scope": "Block-level HCE component scaling; material is fixed as the cp anchor",
        "features": FEATURES,
        "source_weight_policy": {
            "lichess_broadcast": 1.0,
            "lichess_standard_rated": 0.25,
            "zero_r34_clean_vs_r34": 0.20,
            "zero_r35_vs_r34_pre_repetition_fix": 0.0,
        },
        "training_source_categories": dict(train_counts),
        "validation_source_categories": dict(val_counts),
        "training_rows_used": int(len(y_train)),
        "validation_rows_used": int(len(y_val)),
        "optimizer": {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "iterations": int(result.nit),
            "function_evaluations": int(result.nfev),
            "final_training_objective": float(result.fun),
        },
        "baseline_weights": {
            "material": 1.0,
            "pawns": 1.0,
            "mobility": 1.0,
            "king_safety": 1.0,
            "threats": 1.0,
            "pst": 1.0,
            "sigmoid_k": float(np.exp(baseline_params[0])),
        },
        "tuned_weights": {
            "material": 1.0,
            "pawns": float(np.exp(tuned_params[1])),
            "mobility": float(np.exp(tuned_params[2])),
            "king_safety": float(np.exp(tuned_params[3])),
            "threats": float(np.exp(tuned_params[4])),
            "pst": float(np.exp(tuned_params[5])),
            "sigmoid_k": float(np.exp(tuned_params[0])),
        },
        "training_metrics_baseline": weighted_metrics(
            x_train, y_train, w_train, baseline_params
        ),
        "training_metrics_tuned": weighted_metrics(
            x_train, y_train, w_train, tuned_params
        ),
        "validation_metrics_baseline": weighted_metrics(
            x_val, y_val, w_val, baseline_params
        ),
        "validation_metrics_tuned": weighted_metrics(
            x_val, y_val, w_val, tuned_params
        ),
        "notes": [
            "This V0.1 tuner calibrates six aggregate HCE blocks, not individual internal coefficients or the 384 individual PST square entries.",
            "The 200 R3.5-vs-R3.4 pre-repetition-fix source is excluded.",
            "The Standard Rated mixed-time-control corpus is downweighted to 0.25.",
            "Validation is used for model assessment, not optimizer gradient updates.",
            "The holdout split is deliberately not read by this optimizer.",
            "A lower Texel loss is not proof of higher playing strength; an engine match is still required.",
        ],
    }

    if args.holdout:
        print("Evaluating untouched holdout...", flush=True)
        x_hold, y_hold, w_hold, hold_counts, _ = load_dataset(Path(args.holdout))
        report["holdout_source_categories"] = dict(hold_counts)
        report["holdout_rows_used"] = int(len(y_hold))
        report["holdout_metrics_baseline"] = weighted_metrics(
            x_hold, y_hold, w_hold, baseline_params
        )
        report["holdout_metrics_tuned"] = weighted_metrics(
            x_hold, y_hold, w_hold, tuned_params
        )

    report["training_sources_top"] = train_sources.most_common(20)
    report["validation_sources_top"] = val_sources.most_common(20)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "optimizer_success": bool(result.success),
        "iterations": int(result.nit),
        "baseline_validation_mse": report["validation_metrics_baseline"]["weighted_mse"],
        "tuned_validation_mse": report["validation_metrics_tuned"]["weighted_mse"],
        "tuned_weights": report["tuned_weights"],
        "report": str(output_path),
    }, indent=2))
    return 0 if result.success else 2


if __name__ == "__main__":
    raise SystemExit(main())
