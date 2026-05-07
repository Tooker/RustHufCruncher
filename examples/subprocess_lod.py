#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def parse_factors(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LODs by calling the Rust CLI as a subprocess")
    parser.add_argument("file", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--factors", default="100,1000,10000", type=parse_factors)
    parser.add_argument("--mode", choices=["raw", "pyramid"], default="raw")
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--binary", default="target/release/rust-hdf-cruncher")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    command = [
        args.binary,
        str(args.file),
        "--dataset",
        args.dataset,
        "--factors",
        ",".join(str(factor) for factor in args.factors),
        "--mode",
        args.mode,
        "--chunk-size",
        str(args.chunk_size),
        "--progress",
        "json",
    ]
    if args.overwrite:
        command.append("--overwrite")

    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    events = 0
    assert process.stdout is not None
    for line in process.stdout:
        event = json.loads(line)
        events += 1
        if event["type"] in {"factor_started", "factor_finished", "finished"}:
            print(event)

    stderr = process.stderr.read() if process.stderr is not None else ""
    returncode = process.wait()
    elapsed = time.perf_counter() - started

    if returncode != 0:
        raise RuntimeError(f"LOD subprocess failed with exit code {returncode}:\n{stderr}")

    print(
        f"subprocess_lod elapsed_seconds={elapsed:.6f} events={events} "
        f"file={args.file} dataset={args.dataset} factors={args.factors} mode={args.mode}"
    )


if __name__ == "__main__":
    main()
