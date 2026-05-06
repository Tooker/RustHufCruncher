use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProgressEvent {
    Started {
        dataset: String,
    },
    FactorStarted {
        factor: usize,
    },
    ChunkProcessed {
        factor: usize,
        processed_samples: usize,
        total_samples: usize,
    },
    FactorFinished {
        factor: usize,
        output_samples: usize,
    },
    Finished,
}

pub type ProgressCallback<'a> = &'a (dyn Fn(ProgressEvent) + Send + Sync);
