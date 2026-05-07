#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path

import rust_hdf_cruncher as rhc


def parse_factors(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LODs through the Rust Python module")
    parser.add_argument("file", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--factors", default="100,1000,10000", type=parse_factors)
    parser.add_argument("--mode", choices=["raw", "pyramid"], default="raw")
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    rhc.create_lods(
        args.file,
        args.dataset,
        args.factors,
        mode=args.mode,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
    )
    elapsed = time.perf_counter() - started

    print(
        f"rust_python_lod elapsed_seconds={elapsed:.6f} "
        f"file={args.file} dataset={args.dataset} factors={args.factors} mode={args.mode}"
    )


if __name__ == "__main__":
    main()
