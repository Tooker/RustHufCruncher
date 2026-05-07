#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import h5py
import numpy as np


class BucketAggregator:
    def __init__(self, factor: int, dtype: np.dtype) -> None:
        self.factor = factor
        self.dtype = dtype
        self.bucket_len = 0
        self.current_min = None
        self.current_max = None
        self.mins = []
        self.maxes = []

    def push(self, value) -> None:
        if not self._is_nan(value):
            if self.current_min is None:
                self.current_min = value
                self.current_max = value
            else:
                if value < self.current_min:
                    self.current_min = value
                if value > self.current_max:
                    self.current_max = value

        self.bucket_len += 1
        if self.bucket_len == self.factor:
            self.flush()

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        if self.bucket_len:
            self.flush()

        return np.asarray(self.mins, dtype=self.dtype), np.asarray(self.maxes, dtype=self.dtype)

    def flush(self) -> None:
        if self.current_min is None:
            missing = np.nan if np.issubdtype(self.dtype, np.floating) else 0
            self.mins.append(missing)
            self.maxes.append(missing)
        else:
            self.mins.append(self.current_min)
            self.maxes.append(self.current_max)

        self.bucket_len = 0
        self.current_min = None
        self.current_max = None

    def _is_nan(self, value) -> bool:
        return np.issubdtype(self.dtype, np.floating) and math.isnan(float(value))


def parse_factors(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def lod_base_path(output_root: str, source_dataset: str, factor: int) -> str:
    return f"/{output_root.strip('/')}/{source_dataset.strip('/')}/factor_{factor}"


def delete_if_exists(file: h5py.File, path: str) -> None:
    if path in file:
        del file[path]


def write_lod(
    file: h5py.File,
    source_dataset: str,
    factor: int,
    mins: np.ndarray,
    maxes: np.ndarray,
    output_root: str,
    overwrite: bool,
) -> None:
    base_path = lod_base_path(output_root, source_dataset, factor)
    min_path = f"{base_path}/min"
    max_path = f"{base_path}/max"

    if min_path in file or max_path in file:
        if not overwrite:
            raise FileExistsError(f"LOD output already exists at {base_path}; pass --overwrite")
        delete_if_exists(file, min_path)
        delete_if_exists(file, max_path)

    group = file.require_group(base_path.strip("/"))
    chunk_len = min(max(len(mins), 1), 1_000_000)
    group.create_dataset("min", data=mins, chunks=(chunk_len,))
    group.create_dataset("max", data=maxes, chunks=(chunk_len,))


def aggregate_raw_many(dataset: h5py.Dataset, factors: list[int], chunk_size: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    aggregators = [(factor, BucketAggregator(factor, dataset.dtype)) for factor in factors]

    for start in range(0, dataset.shape[0], chunk_size):
        stop = min(start + chunk_size, dataset.shape[0])
        values = dataset[start:stop]
        for value in values:
            for _, aggregator in aggregators:
                aggregator.push(value)

    return {factor: aggregator.finish() for factor, aggregator in aggregators}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate raw LODs with pure Python loops for comparison")
    parser.add_argument("file", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--factors", default="100,1000,10000", type=parse_factors)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--output-root", default="lod_python_raw")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    with h5py.File(args.file, "r+") as file:
        dataset = file[args.dataset]
        results = aggregate_raw_many(dataset, args.factors, args.chunk_size)
        for factor, (mins, maxes) in results.items():
            write_lod(file, args.dataset, factor, mins, maxes, args.output_root, args.overwrite)
    elapsed = time.perf_counter() - started

    print(
        f"pure_python_raw_lod elapsed_seconds={elapsed:.6f} "
        f"file={args.file} dataset={args.dataset} factors={args.factors} output_root=/{args.output_root.strip('/')}"
    )


if __name__ == "__main__":
    main()
