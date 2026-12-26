#!/usr/bin/env python3
"""Prepare a ZERO HCE feature dump from a collector CSV.GZ dataset."""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Collector CSV.GZ export")
    parser.add_argument("--binary", required=True, help="zero_texel_feature_dump(.exe)")
    parser.add_argument("--output", required=True, help="Output feature CSV.GZ")
    parser.add_argument("--work-dir", default=None, help="Temporary working directory")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional smoke-test limit (0 = all)")
    args = parser.parse_args()

    input_path = Path(args.input)
    binary_path = Path(args.binary)
    output_path = Path(args.output)
    if not input_path.is_file():
        parser.error(f"Input dataset does not exist: {input_path}")
    if not binary_path.is_file():
        parser.error(f"Feature dumper does not exist: {binary_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    work_root = Path(args.work_dir) if args.work_dir else output_path.parent
    work_root.mkdir(parents=True, exist_ok=True)

    fd, tsv_name = tempfile.mkstemp(prefix="zero_texel_", suffix=".tsv", dir=work_root)
    os.close(fd)
    tsv_path = Path(tsv_name)
    raw_csv_path = output_path.with_suffix("")

    rows = 0
    try:
        with gzip.open(input_path, "rt", encoding="utf-8-sig", newline="") as src, \
             open(tsv_path, "w", encoding="utf-8", newline="") as dst:
            reader = csv.DictReader(src)
            required = {"position_key", "fen", "target", "phase", "sources"}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
            for row in reader:
                fields = [row["position_key"], row["fen"], row["target"], row["phase"], row["sources"]]
                if any("\t" in value or "\n" in value or "\r" in value for value in fields):
                    raise ValueError(f"Unexpected tab/newline in source row {rows + 2}")
                dst.write("\t".join(fields) + "\n")
                rows += 1
                if args.max_rows and rows >= args.max_rows:
                    break

        if rows == 0:
            raise ValueError("Input dataset contains no rows")

        print(f"Prepared {rows:,} positions for feature extraction.", flush=True)
        completed = subprocess.run([str(binary_path), str(tsv_path), str(raw_csv_path)], check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                f"Feature dumper exited with code {completed.returncode}; "
                "do not use a partial feature file."
            )

        with open(raw_csv_path, "rb") as raw, gzip.open(output_path, "wb", compresslevel=6) as compressed:
            shutil.copyfileobj(raw, compressed, length=1024 * 1024)

        print(f"Feature dataset written: {output_path}")
        print(f"Rows expected: {rows:,}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        tsv_path.unlink(missing_ok=True)
        raw_csv_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
