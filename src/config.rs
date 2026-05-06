use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct LodConfig {
    pub file_path: PathBuf,
    pub dataset: String,
    pub factors: Vec<usize>,
    pub mode: LodMode,
    pub chunk_size: usize,
    pub overwrite: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LodMode {
    Raw,
    Pyramid,
}
