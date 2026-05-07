pub mod config;
pub mod hdf;
pub mod lod;
pub mod progress;

#[cfg(feature = "python")]
mod python;

use anyhow::Result;

pub use config::{LodConfig, LodMode};
pub use progress::ProgressEvent;

pub fn create_lods<F>(config: LodConfig, progress: F) -> Result<()>
where
    F: Fn(ProgressEvent) + Send + Sync,
{
    hdf::create_lods(config, &progress)
}
