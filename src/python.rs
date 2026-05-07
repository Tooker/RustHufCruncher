use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

use crate::{LodConfig, LodMode};

#[pyfunction(name = "create_lods", signature = (file_path, dataset, factors, mode = "raw", chunk_size = 1_000_000, overwrite = false))]
fn create_lods_py(
    py: Python<'_>,
    file_path: PathBuf,
    dataset: String,
    factors: Vec<usize>,
    mode: &str,
    chunk_size: usize,
    overwrite: bool,
) -> PyResult<()> {
    let mode = match mode {
        "raw" => LodMode::Raw,
        "pyramid" => LodMode::Pyramid,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid mode {other:?}; expected 'raw' or 'pyramid'"
            )));
        }
    };

    let config = LodConfig {
        file_path,
        dataset,
        factors,
        mode,
        chunk_size,
        overwrite,
    };

    py.allow_threads(move || crate::create_lods(config, |_| {}))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pymodule]
fn rust_hdf_cruncher(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(create_lods_py, module)?)?;
    Ok(())
}
