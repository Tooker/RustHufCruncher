#!/usr/bin/env python3
# /// script
# dependencies = [
#   "h5py",
#   "numpy",
# ]
# ///

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def chunk_tuple(samples: int, chunk_size: int) -> tuple[int]:
    return (min(samples, chunk_size),)


def write_time(file: h5py.File, samples: int, chunk_size: int) -> None:
    file.create_dataset("/time", data=np.arange(samples, dtype=np.float64), chunks=chunk_tuple(samples, chunk_size))


def create_simple(output: Path, samples: int, chunk_size: int) -> None:
    x = np.linspace(0.0, 200.0, samples, dtype=np.float64)
    adc0 = np.sin(x) + 0.05 * np.cos(17.0 * x)
    adc1 = np.cos(0.5 * x)
    if samples > 500:
        adc0[123] = 50.0
        adc0[456] = -40.0
        adc1[250] = 30.0

    with h5py.File(output, "w") as file:
        write_time(file, samples, chunk_size)
        streams = file.require_group("/streams")
        streams.create_dataset("adc0", data=adc0, chunks=chunk_tuple(samples, chunk_size), compression="gzip", compression_opts=1)
        streams.create_dataset("adc1", data=adc1, chunks=chunk_tuple(samples, chunk_size), compression="gzip", compression_opts=1)


def create_integer(output: Path, samples: int, chunk_size: int) -> None:
    values = (np.arange(samples, dtype=np.int32) % 4096).astype(np.int16)
    unsigned = np.abs(values).astype(np.uint16)
    if samples > 100:
        values[31] = np.iinfo(np.int16).min
        values[89] = np.iinfo(np.int16).max
        unsigned[47] = np.iinfo(np.uint16).max

    with h5py.File(output, "w") as file:
        write_time(file, samples, chunk_size)
        streams = file.require_group("/streams")
        streams.create_dataset("adc_i16", data=values, chunks=chunk_tuple(samples, chunk_size))
        streams.create_dataset("adc_u16", data=unsigned, chunks=chunk_tuple(samples, chunk_size))


def create_nan(output: Path, samples: int, chunk_size: int) -> None:
    values = np.linspace(-1.0, 1.0, samples, dtype=np.float64)
    if samples >= 20:
        values[4:8] = np.nan
        values[14] = np.nan

    with h5py.File(output, "w") as file:
        write_time(file, samples, chunk_size)
        file.require_group("/streams").create_dataset("with_nan", data=values, chunks=chunk_tuple(samples, chunk_size))


def create_boundary(output: Path, chunk_size: int) -> None:
    values = np.arange(103, dtype=np.float64)
    values[17] = -1000.0
    values[64] = 1000.0

    with h5py.File(output, "w") as file:
        write_time(file, len(values), chunk_size)
        file.require_group("/streams").create_dataset("boundary", data=values, chunks=(17,))


def create_large(output: Path, samples: int, chunk_size: int) -> None:
    write_chunk = 1_000_000
    with h5py.File(output, "w") as file:
        write_time(file, samples, chunk_size)
        dataset = file.require_group("/streams").create_dataset(
            "large",
            shape=(samples,),
            dtype=np.float64,
            chunks=chunk_tuple(samples, chunk_size),
            compression="gzip",
            compression_opts=1,
        )
        for start in range(0, samples, write_chunk):
            stop = min(start + write_chunk, samples)
            x = np.arange(start, stop, dtype=np.float64)
            dataset[start:stop] = np.sin(x / 1000.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HDF5 test data for rust-hdf-cruncher")
    parser.add_argument("kind", choices=["simple", "integer", "nan", "boundary", "large"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--chunk-size", type=int, default=1024)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.kind == "simple":
        create_simple(args.output, args.samples, args.chunk_size)
    elif args.kind == "integer":
        create_integer(args.output, args.samples, args.chunk_size)
    elif args.kind == "nan":
        create_nan(args.output, args.samples, args.chunk_size)
    elif args.kind == "boundary":
        create_boundary(args.output, args.chunk_size)
    elif args.kind == "large":
        create_large(args.output, args.samples, args.chunk_size)


if __name__ == "__main__":
    main()
