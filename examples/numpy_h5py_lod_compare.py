#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np


def parse_factors(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def lod_base_path(output_root: str, source_dataset: str, factor: int) -> str:
    return f"/{output_root.strip('/')}/{source_dataset.strip('/')}/factor_{factor}"


def ensure_group(file: h5py.File, path: str) -> h5py.Group:
    return file.require_group(path.strip("/"))


def delete_if_exists(file: h5py.File, path: str) -> None:
    if path in file:
        del file[path]


def append_reduced(
    values: np.ndarray,
    factor: int,
    assume_no_nan: bool,
    mins: list[np.ndarray],
    maxes: list[np.ndarray],
) -> np.ndarray:
    full_len = values.size - (values.size % factor)
    if full_len:
        buckets = values[:full_len].reshape(-1, factor)
        if np.issubdtype(values.dtype, np.floating) and not assume_no_nan:
            with np.errstate(all="ignore"):
                mins.append(np.nanmin(buckets, axis=1))
                maxes.append(np.nanmax(buckets, axis=1))
        else:
            mins.append(np.min(buckets, axis=1))
            maxes.append(np.max(buckets, axis=1))

    return values[full_len:].copy()


def append_pending(
    pending: np.ndarray,
    assume_no_nan: bool,
    mins: list[np.ndarray],
    maxes: list[np.ndarray],
) -> None:
    if not pending.size:
        return

    if np.issubdtype(pending.dtype, np.floating) and not assume_no_nan:
        with np.errstate(all="ignore"):
            mins.append(np.array([np.nanmin(pending)], dtype=pending.dtype))
            maxes.append(np.array([np.nanmax(pending)], dtype=pending.dtype))
    else:
        mins.append(np.array([np.min(pending)], dtype=pending.dtype))
        maxes.append(np.array([np.max(pending)], dtype=pending.dtype))


def concat_or_empty(parts: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
    if not parts:
        return np.empty((0,), dtype=dtype)
    return np.concatenate(parts)


def aggregate_many_chunked(
    dataset: h5py.Dataset,
    factors: list[int],
    chunk_size: int,
    assume_no_nan: bool,
    read_direct: bool,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    states = {
        factor: {
            "mins": [],
            "maxes": [],
            "pending": np.empty((0,), dtype=dataset.dtype),
        }
        for factor in factors
    }
    read_buffer = np.empty((min(chunk_size, dataset.shape[0]),), dtype=dataset.dtype) if read_direct else None

    for start in range(0, dataset.shape[0], chunk_size):
        stop = min(start + chunk_size, dataset.shape[0])
        if read_buffer is None:
            values = dataset[start:stop]
        else:
            count = stop - start
            values = read_buffer[:count]
            dataset.read_direct(read_buffer, np.s_[start:stop], np.s_[:count])

        for factor, state in states.items():
            factor_values = values
            pending = state["pending"]
            if pending.size:
                factor_values = np.concatenate((pending, values))
            state["pending"] = append_reduced(
                factor_values,
                factor,
                assume_no_nan,
                state["mins"],
                state["maxes"],
            )

    results = {}
    for factor, state in states.items():
        append_pending(state["pending"], assume_no_nan, state["mins"], state["maxes"])
        results[factor] = (
            concat_or_empty(state["mins"], dataset.dtype),
            concat_or_empty(state["maxes"], dataset.dtype),
        )

    return results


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

    group = ensure_group(file, base_path)
    chunk_len = min(max(len(mins), 1), 1_000_000)
    group.create_dataset("min", data=mins, chunks=(chunk_len,))
    group.create_dataset("max", data=maxes, chunks=(chunk_len,))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LODs with h5py/numpy for comparison")
    parser.add_argument("file", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--factors", default="100,1000,10000", type=parse_factors)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--output-root", default="lod_numpy")
    parser.add_argument(
        "--assume-no-nan",
        action="store_true",
        help="Use faster min/max reductions for float datasets by assuming no NaN values are present.",
    )
    parser.add_argument(
        "--read-direct",
        action="store_true",
        help="Reuse one NumPy input buffer and fill it with h5py Dataset.read_direct().",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    with h5py.File(args.file, "r+") as file:
        dataset = file[args.dataset]
        results = aggregate_many_chunked(
            dataset,
            args.factors,
            args.chunk_size,
            args.assume_no_nan,
            args.read_direct,
        )
        for factor, (mins, maxes) in results.items():
            write_lod(file, args.dataset, factor, mins, maxes, args.output_root, args.overwrite)
    elapsed = time.perf_counter() - started

    print(
        f"numpy_h5py_lod elapsed_seconds={elapsed:.6f} "
        f"file={args.file} dataset={args.dataset} factors={args.factors} "
        f"assume_no_nan={args.assume_no_nan} read_direct={args.read_direct} "
        f"output_root=/{args.output_root.strip('/')}"
    )


if __name__ == "__main__":
    main()
