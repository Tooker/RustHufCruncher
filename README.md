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

Python integration is supported today via subprocess and JSON-lines progress. The Rust core is separated from the CLI so a PyO3/maturin package can be added without moving the LOD logic.
