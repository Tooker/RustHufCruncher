# AGENTS.md

## Project Shape

- This repo is a Rust CLI plus Rust library; keep LOD logic in `src/lib.rs`/modules and keep `src/main.rs` as a thin CLI wrapper.
- Main public API is `create_lods(LodConfig, progress_callback)` in `src/lib.rs`; the PyO3 module in `src/python.rs` binds this API rather than duplicating CLI logic.
- HDF5 output is in-place and mirrors source paths under `/lod`, e.g. `/streams/adc0` -> `/lod/streams/adc0/factor_100/{min,max}`.
- Current supported source datasets are 1D numeric HDF5 datasets: `f32`, `f64`, signed ints, unsigned ints.
- Float aggregation ignores `NaN`; buckets containing only `NaN` produce `NaN` min/max.

## Commands

- Format: `cargo fmt`
- Check formatting: `cargo fmt --check`
- Run all tests: `cargo test`
- Focused Rust test: `cargo test writes_raw_lods_for_float_dataset`
- CLI help: `cargo run -- --help`
- Release smoke run: `cargo run --release -- tests/data/simple.h5 --dataset /streams/adc0 --factors 100,1000 --mode raw --overwrite --progress json`
- Check Python feature compile: `cargo check --features python`
- Build/install Python module in a venv: `uv run --with maturin maturin develop`
- Build/install optimized Python module: `uv run --with maturin maturin develop --release`

## Test Data

- HDF5 fixture files under `tests/data/*.h5` are generated artifacts and ignored by git.
- Generate fixtures with `uv`; dependencies are declared inline in `scripts/generate_test_hdf5.py`.
- Small fixture example: `uv run scripts/generate_test_hdf5.py simple --output tests/data/simple.h5`
- Large fixture example: `uv run scripts/generate_test_hdf5.py large --output tests/data/large_10m_chunk1000.h5 --samples 10000000 --chunk-size 1000`
- Inspect generated HDF5 metadata with: `uv run --with h5py python -c "import h5py; f=h5py.File('tests/data/simple.h5','r'); print(f['/streams/adc0'].shape, f['/streams/adc0'].chunks); f.close()"`

## HDF5 / Build Notes

- `Cargo.toml` enables `hdf5-sys` with `static` and `zlib`; do not assume Homebrew/system HDF5 is required.
- The first release build may spend significant time compiling static HDF5 via `hdf5-src`.
- Avoid uncontrolled parallel writes to the same HDF5 file; the current code keeps HDF5 writes serialized even though `rayon` is available.
- Python import name is `rust_hdf_cruncher`; package/project name remains `rust-hdf-cruncher`.
- The Python binding currently has no progress callback; use CLI `--progress json` for structured progress from Python.

## Verification Habits

- After changing Rust code, run `cargo fmt --check` and `cargo test`.
- After changing `src/python.rs`, `Cargo.toml` features, or `pyproject.toml`, run `cargo check --features python` and a maturin smoke test.
- After changing CLI behavior, also run `cargo run -- --help` and one generated-fixture smoke test.
- After changing the Python fixture generator, run one `uv run scripts/generate_test_hdf5.py ...` command because `cargo test` does not execute the generator.
