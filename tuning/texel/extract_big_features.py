#!/usr/bin/env python3
"""Extract a sparse, source-derived 324-feature matrix for ZERO Big Texel V1.0."""
from __future__ import annotations

import argparse
import array
import csv
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz

SOURCE_LABELS = {
    1: "broadcast_primary",
    2: "standard_supplementary",
    3: "zero_selfplay_supplementary",
    4: "excluded_pre_repetition_fix",
    5: "unrecognized_source",
}
PHASE_LABELS = {0: "unknown", 1: "opening", 2: "middlegame", 3: "endgame"}


def classify_source(text: str) -> int:
    # Position rows can aggregate identical FENs from multiple game sources.
    # Assign the highest-priority eligible provenance rather than excluding an
    # expert row merely because a pre-fix source also contributed to the key.
    source = text.lower()
    tokens = [token.strip() for token in source.replace(";", ",").split(",") if token.strip()]
    if any("lichess_broadcast" in token for token in tokens):
        return 1
    if any("lichess_standard_rated" in token for token in tokens):
        return 2
    if any("zero_r34_clean_vs_r34" in token for token in tokens):
        return 3
    if any("pre_repetition_fix" in token for token in tokens):
        return 4
    return 5


def classify_phase(text: str) -> int:
    value = text.strip().lower()
    return {"opening": 1, "middlegame": 2, "endgame": 3}.get(value, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Collector CSV.GZ export")
    parser.add_argument("--binary", required=True, help="zero_big_texel_feature_dump(.exe)")
    parser.add_argument("--out-prefix", required=True, help="Output prefix, e.g. C:/.../train")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional smoke limit; 0 means all")
    parser.add_argument("--work-dir", default=None)
    args = parser.parse_args()

    input_path = Path(args.input)
    binary_path = Path(args.binary)
    prefix = Path(args.out_prefix)
    if not input_path.is_file():
        parser.error(f"Input dataset not found: {input_path}")
    if not binary_path.is_file():
        parser.error(f"Feature dumper not found: {binary_path}")
    if args.max_rows < 0:
        parser.error("--max-rows must be zero or positive")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    work_root = Path(args.work_dir) if args.work_dir else prefix.parent
    work_root.mkdir(parents=True, exist_ok=True)

    x_path = prefix.with_name(prefix.name + "_X.npz")
    meta_path = prefix.with_name(prefix.name + "_meta.npz")
    schema_json_path = prefix.with_name(prefix.name + "_schema.json")
    manifest_path = prefix.with_name(prefix.name + "_manifest.json")

    with tempfile.TemporaryDirectory(prefix="zero_big_texel_", dir=work_root) as temp_dir:
        temp = Path(temp_dir)
        input_tsv = temp / "input.tsv"
        rows_tsv = temp / "rows.tsv"
        schema_tsv = temp / "schema.tsv"

        input_rows = 0
        with gzip.open(input_path, "rt", encoding="utf-8-sig", newline="") as src, \
                input_tsv.open("w", encoding="utf-8", newline="") as dst:
            reader = csv.DictReader(src)
            required = {"position_key", "fen", "target", "phase", "sources"}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Input CSV missing columns: {sorted(missing)}")
            for row_number, row in enumerate(reader, start=2):
                fields = [row["position_key"], row["fen"], row["target"], row["phase"], row["sources"]]
                if any("\t" in value or "\n" in value or "\r" in value for value in fields):
                    raise ValueError(f"Tab/newline found in input field at CSV row {row_number}")
                dst.write("\t".join(fields) + "\n")
                input_rows += 1
                if args.max_rows and input_rows >= args.max_rows:
                    break

        if input_rows == 0:
            raise ValueError("Input dataset contains no positions")
        print(f"Prepared {input_rows:,} positions for Big Texel extraction.", flush=True)

        completed = subprocess.run(
            [str(binary_path), str(input_tsv), str(rows_tsv), str(schema_tsv)],
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"C++ feature dumper failed with exit code {completed.returncode}; "
                "partial feature output must not be used."
            )

        schema = []
        with schema_tsv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            required_schema = {"index", "name", "default_parameter", "v01_start_parameter",
                               "lower_bound", "upper_bound", "step_scale", "group"}
            missing = required_schema - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"C++ schema missing columns: {sorted(missing)}")
            for row in reader:
                schema.append({
                    "index": int(row["index"]),
                    "name": row["name"],
                    "default": float(row["default_parameter"]),
                    "v01_start": float(row["v01_start_parameter"]),
                    "lower": float(row["lower_bound"]),
                    "upper": float(row["upper_bound"]),
                    "step_scale": float(row["step_scale"]),
                    "group": row["group"],
                })
        if len(schema) != 324 or [item["index"] for item in schema] != list(range(324)):
            raise ValueError(f"Expected ordered 324-parameter schema, got {len(schema)} entries")
        schema_json_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

        data = array.array("d")
        indices = array.array("i")
        indptr = array.array("q", [0])
        targets = array.array("d")
        baseline_evals = array.array("i")
        v01_evals = array.array("i")
        materials = array.array("i")
        residuals = array.array("d")
        source_codes = array.array("B")
        phase_codes = array.array("B")

        max_abs_residual = 0.0
        residual_sum = 0.0
        output_rows = 0
        with rows_tsv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            required_meta = {"position_key", "target", "phase", "sources", "material_cp",
                             "baseline_eval_cp", "v01_eval_cp", "reconstructed_eval_cp",
                             "reconstruction_residual_cp", "sparse_features"}
            missing = required_meta - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"C++ output missing columns: {sorted(missing)}")

            for row_number, row in enumerate(reader, start=2):
                try:
                    target = float(row["target"])
                    material = int(row["material_cp"])
                    baseline_eval = int(row["baseline_eval_cp"])
                    v01_eval = int(row["v01_eval_cp"])
                    residual = float(row["reconstruction_residual_cp"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid numeric metadata on C++ output row {row_number}") from exc
                if not (math.isfinite(target) and 0.0 <= target <= 1.0 and math.isfinite(residual)):
                    raise ValueError(f"Non-finite/out-of-range metadata on C++ output row {row_number}")

                previous_index = -1
                sparse = row["sparse_features"]
                if sparse:
                    for token in sparse.split(";"):
                        if not token:
                            continue
                        try:
                            index_text, value_text = token.split(":", 1)
                            index = int(index_text)
                            value = float(value_text)
                        except (ValueError, TypeError) as exc:
                            raise ValueError(f"Malformed sparse feature at output row {row_number}") from exc
                        if index <= previous_index or not (0 <= index < 324) or not math.isfinite(value):
                            raise ValueError(f"Invalid or unsorted sparse feature index at output row {row_number}")
                        if value != 0.0:
                            indices.append(index)
                            data.append(value)
                        previous_index = index
                indptr.append(len(data))
                targets.append(target)
                materials.append(material)
                baseline_evals.append(baseline_eval)
                v01_evals.append(v01_eval)
                residuals.append(residual)
                source_codes.append(classify_source(row["sources"]))
                phase_codes.append(classify_phase(row["phase"]))
                output_rows += 1
                max_abs_residual = max(max_abs_residual, abs(residual))
                residual_sum += residual

                if output_rows % 50000 == 0:
                    print(f"parsed {output_rows:,} sparse feature rows", flush=True)

        if output_rows != input_rows:
            raise RuntimeError(f"Input/output row mismatch: {input_rows} input, {output_rows} output")
        if output_rows == 0:
            raise RuntimeError("Feature dumper produced no rows")

        matrix = csr_matrix(
            (np.frombuffer(data, dtype=np.float64),
             np.frombuffer(indices, dtype=np.int32),
             np.frombuffer(indptr, dtype=np.int64)),
            shape=(output_rows, 324),
        )
        save_npz(x_path, matrix, compressed=True)
        np.savez_compressed(
            meta_path,
            y=np.frombuffer(targets, dtype=np.float64),
            material_cp=np.frombuffer(materials, dtype=np.int32),
            baseline_eval_cp=np.frombuffer(baseline_evals, dtype=np.int32),
            v01_eval_cp=np.frombuffer(v01_evals, dtype=np.int32),
            reconstruction_residual_cp=np.frombuffer(residuals, dtype=np.float64),
            source_code=np.frombuffer(source_codes, dtype=np.uint8),
            phase_code=np.frombuffer(phase_codes, dtype=np.uint8),
        )

    manifest = {
        "rows": output_rows,
        "feature_count": 324,
        "nonzero_features": int(matrix.nnz),
        "max_abs_original_hce_reconstruction_residual_cp": max_abs_residual,
        "mean_signed_original_hce_reconstruction_residual_cp": residual_sum / output_rows,
        "files": {
            "matrix": str(x_path),
            "metadata": str(meta_path),
            "schema": str(schema_json_path),
        },
        "source_code_map": {str(k): v for k, v in SOURCE_LABELS.items()},
        "phase_code_map": {str(k): v for k, v in PHASE_LABELS.items()},
        "notes": [
            "Material is a fixed centipawn anchor and is not among the 324 tuned features.",
            "The stored V0.1 evaluation uses the Q30 block coefficients from ZERO Texel V0.1.",
            "King-safety and threat features linearize small integer-division effects; exact V0.1 score is stored as the per-row score anchor.",
            "Source rows tagged pre_repetition_fix are retained in the matrix but assigned zero objective weight by the optimizer.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Big Texel features complete: {output_rows:,} rows, {matrix.nnz:,} nonzeros", flush=True)
    print(f"Maximum reconstruction residual: {max_abs_residual:.6f} cp", flush=True)
    print(f"Feature matrix: {x_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
