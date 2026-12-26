#!/usr/bin/env python3
"""Full 324-coefficient Texel calibration for ZERO's source-derived HCE."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import load_npz

FEATURE_COUNT = 324
ALPHA = math.log(10.0) / 400.0
V01_K = 0.5927750804251387
BASELINE_K = 0.5834515189903924
SOURCE_NAMES = {
    1: "broadcast_primary",
    2: "standard_supplementary",
    3: "zero_selfplay_supplementary",
    4: "excluded_pre_repetition_fix",
    5: "unrecognized_source",
}
PHASE_NAMES = {0: "unknown", 1: "opening", 2: "middlegame", 3: "endgame"}
MOBILITY_CURVES = ((7, 16), (16, 30), (30, 45), (45, 73))


def source_weight(source_code: int) -> float:
    return {1: 1.0, 2: 0.25, 3: 0.20, 4: 0.0, 5: 0.0}.get(int(source_code), 0.0)


def pst_neighbor_edges() -> np.ndarray:
    edges: list[tuple[int, int]] = []
    base = 100
    # Five horizontally symmetric tables, represented as 8 x 4 independent cells.
    for table in range(5):
        offset = base + table * 32
        for row in range(8):
            for file_pair in range(4):
                index = offset + row * 4 + file_pair
                if row < 7:
                    edges.append((index, index + 4))
                if file_pair < 3:
                    edges.append((index, index + 1))
    # Queen table retains all 64 current source cells (8 x 8).
    offset = base + 160
    for row in range(8):
        for file in range(8):
            index = offset + row * 8 + file
            if row < 7:
                edges.append((index, index + 8))
            if file < 7:
                edges.append((index, index + 1))
    return np.asarray(edges, dtype=np.int32)


def _load_split(prefix: Path, schema: list[dict]) -> dict:
    x_path = prefix.with_name(prefix.name + "_X.npz")
    meta_path = prefix.with_name(prefix.name + "_meta.npz")
    manifest_path = prefix.with_name(prefix.name + "_manifest.json")
    if not x_path.is_file() or not meta_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Incomplete feature split at prefix: {prefix}")
    x = load_npz(x_path).tocsr()
    with np.load(meta_path) as meta:
        arrays = {name: meta[name].copy() for name in meta.files}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_rows = int(manifest["rows"])
    if x.shape != (n_rows, FEATURE_COUNT):
        raise ValueError(f"{prefix}: feature matrix shape {x.shape}, expected {(n_rows, FEATURE_COUNT)}")
    for required in ("y", "material_cp", "baseline_eval_cp", "v01_eval_cp",
                     "reconstruction_residual_cp", "source_code", "phase_code"):
        if required not in arrays or len(arrays[required]) != n_rows:
            raise ValueError(f"{prefix}: missing or misaligned metadata array {required}")
    if not np.isfinite(x.data).all() or not np.isfinite(arrays["y"]).all():
        raise ValueError(f"{prefix}: non-finite feature or target values")
    weights = np.fromiter((source_weight(code) for code in arrays["source_code"]),
                          dtype=np.float64, count=n_rows)
    if float(weights.sum()) <= 0.0:
        raise ValueError(f"{prefix}: no positively weighted rows under source policy")
    return {
        "x": x,
        "y": arrays["y"].astype(np.float64, copy=False),
        "baseline_eval": arrays["baseline_eval_cp"].astype(np.float64, copy=False),
        "v01_eval": arrays["v01_eval_cp"].astype(np.float64, copy=False),
        "residual": arrays["reconstruction_residual_cp"].astype(np.float64, copy=False),
        "source_code": arrays["source_code"],
        "phase_code": arrays["phase_code"],
        "weights": weights,
        "manifest": manifest,
        "rows": n_rows,
    }


def _regularization(params: np.ndarray, anchor: np.ndarray, theta: np.ndarray,
                    scales: np.ndarray, lambda_l2: float, lambda_curve: float,
                    lambda_mono: float, lambda_pst: float) -> tuple[float, np.ndarray]:
    loss = lambda_l2 * float(np.dot(theta, theta))
    grad_theta = 2.0 * lambda_l2 * theta

    # Smooth parameter movement, rather than forcing source curves to be linear.
    for start, end in MOBILITY_CURVES:
        delta = params[start:end] - anchor[start:end]
        if delta.size >= 3:
            curvature = np.diff(delta, n=2)
            loss += lambda_curve * float(np.dot(curvature, curvature))
            grad_params = np.zeros(delta.size, dtype=np.float64)
            for i, value in enumerate(curvature):
                grad_params[i] += 2.0 * lambda_curve * value
                grad_params[i + 1] -= 4.0 * lambda_curve * value
                grad_params[i + 2] += 2.0 * lambda_curve * value
            grad_theta[start:end] += grad_params * scales[start:end]

        # Soft monotonicity: maintain nondecreasing mobility curves.
        differences = params[start + 1:end] - params[start:end - 1]
        violations = np.minimum(differences, 0.0)
        loss += lambda_mono * float(np.dot(violations, violations))
        grad_params = np.zeros(end - start, dtype=np.float64)
        for i, value in enumerate(violations):
            grad_params[i] -= 2.0 * lambda_mono * value
            grad_params[i + 1] += 2.0 * lambda_mono * value
        grad_theta[start:end] += grad_params * scales[start:end]

    edges = pst_neighbor_edges()
    pst_delta = params[100:324] - anchor[100:324]
    edge_delta = pst_delta[edges[:, 0] - 100] - pst_delta[edges[:, 1] - 100]
    loss += lambda_pst * float(np.dot(edge_delta, edge_delta))
    pst_grad = np.zeros(224, dtype=np.float64)
    np.add.at(pst_grad, edges[:, 0] - 100, 2.0 * lambda_pst * edge_delta)
    np.add.at(pst_grad, edges[:, 1] - 100, -2.0 * lambda_pst * edge_delta)
    grad_theta[100:324] += pst_grad * scales[100:324]
    return loss, grad_theta


def objective_and_gradient(variables: np.ndarray, dataset: dict, anchor: np.ndarray,
                           scales: np.ndarray, lambda_l2: float, lambda_curve: float,
                           lambda_mono: float, lambda_pst: float) -> tuple[float, np.ndarray]:
    theta = variables[:FEATURE_COUNT]
    log_k = float(variables[FEATURE_COUNT])
    params = anchor + theta * scales
    x = dataset["x"]
    y = dataset["y"]
    weights = dataset["weights"]
    total_weight = float(weights.sum())

    eval_cp = dataset["v01_eval"] + np.asarray(x.dot(params - anchor)).reshape(-1)
    z = ALPHA * math.exp(log_k) * eval_cp
    probs = expit(z)
    residual = probs - y
    loss = float(np.dot(weights, residual * residual) / total_weight)

    dloss_dz = (2.0 * weights * residual * probs * (1.0 - probs)) / total_weight
    dloss_deval = dloss_dz * (ALPHA * math.exp(log_k))
    grad_params = np.asarray(x.T.dot(dloss_deval)).reshape(-1)
    grad_log_k = float(np.dot(dloss_dz, z))

    reg_loss, reg_grad_theta = _regularization(
        params, anchor, theta, scales, lambda_l2, lambda_curve, lambda_mono, lambda_pst
    )
    loss += reg_loss
    grad = np.empty(FEATURE_COUNT + 1, dtype=np.float64)
    grad[:FEATURE_COUNT] = grad_params * scales + reg_grad_theta
    grad[FEATURE_COUNT] = grad_log_k
    return loss, grad


def weighted_metrics(dataset: dict, params: np.ndarray, anchor: np.ndarray,
                     log_k: float, score_key: str = "v01_eval") -> dict:
    weights = dataset["weights"]
    total = float(weights.sum())
    eval_cp = dataset[score_key] + np.asarray(dataset["x"].dot(params - anchor)).reshape(-1)
    probability = expit(ALPHA * math.exp(float(log_k)) * eval_cp)
    target = dataset["y"]
    residual = probability - target
    clipped = np.clip(probability, 1e-12, 1.0 - 1e-12)
    log_loss = -(target * np.log(clipped) + (1.0 - target) * np.log(1.0 - clipped))
    return {
        "weighted_mse": float(np.dot(weights, residual * residual) / total),
        "weighted_mae": float(np.dot(weights, np.abs(residual)) / total),
        "weighted_log_loss": float(np.dot(weights, log_loss) / total),
        "mean_abs_eval_cp": float(np.dot(weights, np.abs(eval_cp)) / total),
        "effective_weight": total,
        "rows": int(len(target)),
    }


def grouped_metrics(dataset: dict, params: np.ndarray, anchor: np.ndarray,
                    log_k: float, code_key: str, labels: dict, score_key: str = "v01_eval") -> dict:
    result = {}
    codes = dataset[code_key]
    eval_cp = dataset[score_key] + np.asarray(dataset["x"].dot(params - anchor)).reshape(-1)
    probs = expit(ALPHA * math.exp(float(log_k)) * eval_cp)
    residual = probs - dataset["y"]
    for code, label in labels.items():
        mask = codes == code
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        weights = dataset["weights"][mask]
        entry = {"rows": count, "effective_weight": float(weights.sum())}
        if weights.sum() > 0:
            entry["weighted_mse"] = float(np.dot(weights, residual[mask] ** 2) / weights.sum())
        else:
            entry["excluded_from_objective"] = True
        result[label] = entry
    return result


def _load_schema(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    schema = json.loads(path.read_text(encoding="utf-8"))
    if len(schema) != FEATURE_COUNT or [item["index"] for item in schema] != list(range(FEATURE_COUNT)):
        raise ValueError(f"Expected a contiguous {FEATURE_COUNT}-feature schema in {path}")
    names = [item["name"] for item in schema]
    defaults = np.asarray([item["default"] for item in schema], dtype=np.float64)
    start = np.asarray([item["v01_start"] for item in schema], dtype=np.float64)
    lower = np.asarray([item["lower"] for item in schema], dtype=np.float64)
    upper = np.asarray([item["upper"] for item in schema], dtype=np.float64)
    scales = np.asarray([item["step_scale"] for item in schema], dtype=np.float64)
    groups = [item["group"] for item in schema]
    if np.any(lower >= upper) or np.any(scales <= 0) or not np.isfinite(start).all():
        raise ValueError("Invalid parameter bounds, scales, or starts in feature schema")
    return names, defaults, start, lower, upper, scales, groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-prefix", required=True)
    parser.add_argument("--validation-prefix", required=True)
    parser.add_argument("--holdout-prefix", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--mobility-curvature", type=float, default=1e-3)
    parser.add_argument("--mobility-monotonic", type=float, default=0.1)
    parser.add_argument("--pst-smoothness", type=float, default=1e-4)
    args = parser.parse_args()
    if args.maxiter <= 0:
        parser.error("--maxiter must be positive")

    train_prefix = Path(args.train_prefix)
    validation_prefix = Path(args.validation_prefix)
    holdout_prefix = Path(args.holdout_prefix)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    schema_path = train_prefix.with_name(train_prefix.name + "_schema.json")
    names, defaults, start_params, lower, upper, scales, groups = _load_schema(schema_path)
    for prefix in (validation_prefix,):
        other = prefix.with_name(prefix.name + "_schema.json")
        other_names, other_defaults, other_start, *_ = _load_schema(other)
        if other_names != names or not np.allclose(other_defaults, defaults) or not np.allclose(other_start, start_params):
            raise ValueError(f"Feature schemas differ between training and {prefix}")

    print("Loading training sparse feature matrix...", flush=True)
    train = _load_split(train_prefix, json.loads(schema_path.read_text(encoding="utf-8")))
    print(f"Training: {train['rows']:,} rows, {train['x'].nnz:,} nonzeros", flush=True)
    print("Loading validation sparse feature matrix...", flush=True)
    validation = _load_split(validation_prefix, json.loads(schema_path.read_text(encoding="utf-8")))
    print(f"Validation: {validation['rows']:,} rows, {validation['x'].nnz:,} nonzeros", flush=True)

    start_log_k = math.log(V01_K)
    baseline_log_k = math.log(BASELINE_K)
    initial_variables = np.zeros(FEATURE_COUNT + 1, dtype=np.float64)
    initial_variables[-1] = start_log_k
    normalized_bounds = [((lower[i] - start_params[i]) / scales[i],
                          (upper[i] - start_params[i]) / scales[i])
                         for i in range(FEATURE_COUNT)]
    bounds = normalized_bounds + [(math.log(0.2), math.log(3.0))]

    print("Computing original-HCE and V0.1 starting metrics...", flush=True)
    initial_metrics = {
        "original_hce": {
            "training": weighted_metrics(train, defaults, defaults, baseline_log_k, "baseline_eval"),
            "validation": weighted_metrics(validation, defaults, defaults, baseline_log_k, "baseline_eval"),
        },
        "v0_1_candidate": {
            "training": weighted_metrics(train, start_params, start_params, start_log_k, "v01_eval"),
            "validation": weighted_metrics(validation, start_params, start_params, start_log_k, "v01_eval"),
        },
    }

    print(f"Optimizing {FEATURE_COUNT} HCE coefficients + Texel K (maxiter={args.maxiter})...", flush=True)
    result = minimize(
        objective_and_gradient,
        initial_variables,
        args=(train, start_params, scales, args.l2, args.mobility_curvature,
              args.mobility_monotonic, args.pst_smoothness),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": args.maxiter, "ftol": 1e-10, "maxls": 30, "maxcor": 12},
    )
    tuned_params = start_params + result.x[:FEATURE_COUNT] * scales
    tuned_log_k = float(result.x[FEATURE_COUNT])

    print("Optimization finished. Loading untouched holdout now...", flush=True)
    holdout_schema_path = holdout_prefix.with_name(holdout_prefix.name + "_schema.json")
    holdout_names, holdout_defaults, holdout_start, *_ = _load_schema(holdout_schema_path)
    if holdout_names != names or not np.allclose(holdout_defaults, defaults) or not np.allclose(holdout_start, start_params):
        raise ValueError("Holdout feature schema mismatch")
    holdout = _load_split(holdout_prefix, json.loads(holdout_schema_path.read_text(encoding="utf-8")))
    print(f"Holdout: {holdout['rows']:,} rows, {holdout['x'].nnz:,} nonzeros", flush=True)

    holdout_v01_baseline = weighted_metrics(holdout, start_params, start_params, start_log_k, "v01_eval")
    holdout_original_baseline = weighted_metrics(holdout, defaults, defaults, baseline_log_k, "baseline_eval")
    optimized_metrics = {
        "training": weighted_metrics(train, tuned_params, start_params, tuned_log_k, "v01_eval"),
        "validation": weighted_metrics(validation, tuned_params, start_params, tuned_log_k, "v01_eval"),
        "holdout": weighted_metrics(holdout, tuned_params, start_params, tuned_log_k, "v01_eval"),
    }
    initial_metrics["original_hce"]["holdout"] = holdout_original_baseline
    initial_metrics["v0_1_candidate"]["holdout"] = holdout_v01_baseline

    monotonicity = {}
    all_monotonic = True
    for name, (start, end) in zip(("knight", "bishop", "rook", "queen"), MOBILITY_CURVES):
        violations = int(np.count_nonzero(np.diff(tuned_params[start:end]) < -1e-8))
        monotonicity[name] = {"nondecreasing": violations == 0, "violations": violations}
        all_monotonic = all_monotonic and violations == 0

    bound_hits = []
    for i, name in enumerate(names):
        tolerance = max(1e-7, 1e-6 * max(1.0, abs(lower[i]), abs(upper[i])))
        if abs(tuned_params[i] - lower[i]) <= tolerance:
            bound_hits.append({"feature": name, "bound": "lower", "value": float(tuned_params[i])})
        elif abs(tuned_params[i] - upper[i]) <= tolerance:
            bound_hits.append({"feature": name, "bound": "upper", "value": float(tuned_params[i])})

    parameter_rows = []
    for i, name in enumerate(names):
        parameter_rows.append({
            "index": i, "name": name, "group": groups[i],
            "default_original_hce": float(defaults[i]),
            "start_v0_1": float(start_params[i]),
            "optimized": float(tuned_params[i]),
            "delta_from_v0_1": float(tuned_params[i] - start_params[i]),
            "lower_bound": float(lower[i]), "upper_bound": float(upper[i]),
        })

    report = {
        "project": "ZERO Big Texel Tuning V1.0",
        "method": "Source-derived 324-feature Texel logistic weighted-MSE with analytic gradients and bounded L-BFGS-B",
        "independent_engineering": "All features, parameter definitions, bounds, and regularization terms are derived from ZERO's uploaded source tree and its own dataset. No external engine code or parameter data is used.",
        "feature_count": FEATURE_COUNT,
        "optimization_variables_including_logistic_k": FEATURE_COUNT + 1,
        "material_policy": "Material values fixed as the centipawn anchor; no material parameters optimized.",
        "source_weight_policy": SOURCE_NAMES,
        "effective_source_weights": {SOURCE_NAMES[k]: source_weight(k) for k in SOURCE_NAMES},
        "optimizer": {
            "success": bool(result.success), "status": int(result.status),
            "message": str(result.message), "iterations": int(result.nit),
            "function_evaluations": int(result.nfev), "objective": float(result.fun),
            "max_iterations": args.maxiter,
        },
        "initial_metrics": initial_metrics,
        "optimized_metrics": optimized_metrics,
        "source_metrics": {
            "training": grouped_metrics(train, tuned_params, start_params, tuned_log_k, "source_code", SOURCE_NAMES),
            "validation": grouped_metrics(validation, tuned_params, start_params, tuned_log_k, "source_code", SOURCE_NAMES),
            "holdout": grouped_metrics(holdout, tuned_params, start_params, tuned_log_k, "source_code", SOURCE_NAMES),
        },
        "phase_metrics": {
            "training": grouped_metrics(train, tuned_params, start_params, tuned_log_k, "phase_code", PHASE_NAMES),
            "validation": grouped_metrics(validation, tuned_params, start_params, tuned_log_k, "phase_code", PHASE_NAMES),
            "holdout": grouped_metrics(holdout, tuned_params, start_params, tuned_log_k, "phase_code", PHASE_NAMES),
        },
        "extraction_residuals_cp": {
            "training_max_abs": float(train["manifest"]["max_abs_original_hce_reconstruction_residual_cp"]),
            "validation_max_abs": float(validation["manifest"]["max_abs_original_hce_reconstruction_residual_cp"]),
            "holdout_max_abs": float(holdout["manifest"]["max_abs_original_hce_reconstruction_residual_cp"]),
        },
        "mobility_monotonicity": monotonicity,
        "parameter_bound_hits": bound_hits,
        "optimized_parameters": parameter_rows,
        "candidate_eligible_for_match_test": bool(
            result.success and np.isfinite(result.fun) and np.isfinite(tuned_params).all()
            and optimized_metrics["validation"]["weighted_mse"] < initial_metrics["v0_1_candidate"]["validation"]["weighted_mse"]
            and optimized_metrics["holdout"]["weighted_mse"] < holdout_v01_baseline["weighted_mse"]
            and all_monotonic
        ),
        "promotion_note": "Candidate only. Lower Texel loss is not an Elo claim; independent paired-colour engine matches are required before promotion.",
        "holdout_policy": "Holdout was opened only after the optimizer returned; it did not contribute to objective gradients or parameter selection.",
    }

    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    candidate_json = output_path.with_name("big_texel_v1_candidate_parameters.json")
    candidate_json.write_text(json.dumps({
        "feature_count": FEATURE_COUNT,
        "logistic_k": math.exp(tuned_log_k),
        "parameters": parameter_rows,
    }, indent=2), encoding="utf-8")

    header_values = ",\n    ".join(f"{value:.17g}" for value in tuned_params)
    header_path = output_path.with_name("big_texel_v1_candidate.hpp")
    header_text = (
        "#pragma once\n\n#include <array>\n\n"
        "// Candidate generated by ZERO Big Texel V1.0; not included automatically.\n"
        "namespace Zero::Evaluation::BigTexelV1 {\n"
        f"inline constexpr std::array<double, {FEATURE_COUNT}> HCE_WEIGHTS = {{{{\n    {header_values}\n}}}};\n"
        f"inline constexpr double TEXEL_LOGISTIC_K = {math.exp(tuned_log_k):.17g};\n"
        "} // namespace Zero::Evaluation::BigTexelV1\n"
    )
    header_path.write_text(header_text, encoding="utf-8")

    print(json.dumps({
        "success": bool(result.success), "iterations": int(result.nit),
        "training_mse_v0_1": initial_metrics["v0_1_candidate"]["training"]["weighted_mse"],
        "validation_mse_v0_1": initial_metrics["v0_1_candidate"]["validation"]["weighted_mse"],
        "validation_mse_optimized": optimized_metrics["validation"]["weighted_mse"],
        "holdout_mse_optimized": optimized_metrics["holdout"]["weighted_mse"],
        "candidate_eligible_for_match_test": report["candidate_eligible_for_match_test"],
        "report": str(output_path), "candidate": str(candidate_json), "header": str(header_path),
    }, indent=2), flush=True)
    return 0 if np.isfinite(result.fun) and np.isfinite(tuned_params).all() else 2


if __name__ == "__main__":
    raise SystemExit(main())
