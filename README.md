# Rust HDF Cruncher

Generates min/max LOD pyramids for 1D HDF5 datasets without loading the full source dataset into memory.

```bash
cargo run -- file.h5 \
  --dataset /streams/adc0 \
  --factors 100,1000,10000 \
  --mode raw \
  --overwrite \
  --progress json
```

Output paths mirror the source dataset under `/lod`:

```text
/streams/adc0
/lod/streams/adc0/factor_100/min
/lod/streams/adc0/factor_100/max
```

Test data can be generated with `uv`:

```bash
uv run scripts/generate_test_hdf5.py simple --output tests/data/simple.h5
uv run scripts/generate_test_hdf5.py integer --output tests/data/integer.h5
uv run scripts/generate_test_hdf5.py nan --output tests/data/nan.h5
uv run scripts/generate_test_hdf5.py boundary --output tests/data/boundary.h5
```

Python integration is available as a PyO3/maturin module:

```bash
uv run --with maturin maturin develop
```

Use `uv run --with maturin maturin develop --release` for performance tests.

```python
import rust_hdf_cruncher as rhc

rhc.create_lods(
    "tests/data/simple.h5",
    "/streams/adc0",
    [100, 1000],
    mode="raw",
    overwrite=True,
)
```

For structured progress events from Python, use the CLI as a subprocess with `--progress json`.

Example scripts:

```bash
uv run --with h5py python examples/rust_python_lod.py tests/data/simple.h5 --dataset /streams/adc0 --factors 100,1000 --overwrite
uv run python examples/subprocess_lod.py tests/data/simple.h5 --dataset /streams/adc0 --factors 100,1000 --overwrite
uv run --with h5py python examples/numpy_h5py_lod_compare.py tests/data/simple.h5 --dataset /streams/adc0 --factors 100,1000 --overwrite
uv run --with h5py python examples/numpy_h5py_lod_compare.py tests/data/simple.h5 --dataset /streams/adc0 --factors 100,1000 --assume-no-nan --overwrite
uv run --with h5py python examples/numpy_h5py_lod_compare.py tests/data/simple.h5 --dataset /streams/adc0 --factors 100,1000 --read-direct --overwrite
uv run --with h5py python examples/pure_python_raw_lod.py tests/data/simple.h5 --dataset /streams/adc0 --factors 100,1000 --overwrite
```

The Rust example writes to `/lod/...`; the NumPy/h5py comparison writes to `/lod_numpy/...`, and the pure-Python raw comparison writes to `/lod_python_raw/...` by default.

## Benchmarks

Local smoke benchmark on `tests/data/large_10m_chunk1000.h5`:

- source dataset: `/streams/large`
- source shape/chunks: `10_000_000` samples, HDF5 chunks of `1000`
- factors: `100,1000,10000`
- processing chunk size: `1_000_000`

| Path | Mode | Command entrypoint | Time |
| --- | --- | --- | ---: |
| Rust CLI | `raw` | `target/release/rust-hdf-cruncher` | `0.40 s` |
| Rust CLI | `pyramid` | `target/release/rust-hdf-cruncher` | `0.53 s` |
| Rust Python binding | `raw` | `examples/rust_python_lod.py` | `1.13 s` |
| Rust Python binding | `pyramid` | `examples/rust_python_lod.py` | `0.49 s` |
| Python subprocess | `raw` | `examples/subprocess_lod.py` | `0.95 s` |
| NumPy/h5py | `raw` | `examples/numpy_h5py_lod_compare.py` | `0.99 s` |
| Pure Python/h5py | `raw` | `examples/pure_python_raw_lod.py` | `10.95 s` |

Benchmark numbers are local smoke-test timings, not stable CI performance guarantees. Use release builds for Rust/PyO3 comparisons.

Local larger benchmark on `tests/data/large_100m_chunk1000.h5`:

- source dataset: `/streams/large`
- source shape/chunks: `100_000_000` samples, HDF5 chunks of `1000`
- factors: `100,1000,10000`
- processing chunk size: `1_000_000`

| Path | Mode | Command entrypoint | Time |
| --- | --- | --- | ---: |
| Rust CLI | `raw`, reusable read buffer | `target/release/rust-hdf-cruncher` | `5.14 s` |
| Rust CLI | `pyramid`, reusable read buffer | `target/release/rust-hdf-cruncher` | `3.40 s` |
| Python subprocess | `raw` | `examples/subprocess_lod.py` | `3.74 s` |
| Rust Python binding | `raw` | `examples/rust_python_lod.py` | `10.87 s` |
| Rust Python binding | `pyramid` | `examples/rust_python_lod.py` | `3.61 s` |
| NumPy/h5py | `raw`, single scan | `examples/numpy_h5py_lod_compare.py` | `4.37 s` |
| NumPy/h5py | `raw`, single scan, `--assume-no-nan` | `examples/numpy_h5py_lod_compare.py` | `3.34 s` |
| NumPy/h5py | `raw`, single scan, `--read-direct` | `examples/numpy_h5py_lod_compare.py` | `3.32 s` |
| NumPy/h5py | `raw`, single scan, `--read-direct --assume-no-nan` | `examples/numpy_h5py_lod_compare.py` | `3.36 s` |

The NumPy/h5py comparison computes all requested factors in one HDF5 scan. Avoid committing generated `tests/data/*.h5` files.
