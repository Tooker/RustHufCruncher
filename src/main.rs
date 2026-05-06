use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use rust_hdf_cruncher::{LodConfig, LodMode, ProgressEvent, create_lods};

#[derive(Debug, Parser)]
#[command(version, about = "Generate min/max LOD pyramids for 1D HDF5 datasets")]
struct Cli {
    /// HDF5 file to modify in place.
    file: PathBuf,

    /// Source dataset path, for example /streams/adc0.
    #[arg(long)]
    dataset: String,

    /// Comma-separated LOD factors, for example 100,1000,10000.
    #[arg(long)]
    factors: String,

    /// LOD generation mode.
    #[arg(long, value_enum, default_value_t = CliMode::Raw)]
    mode: CliMode,

    /// Number of source samples read per HDF5 slice.
    #[arg(long, default_value_t = 1_000_000)]
    chunk_size: usize,

    /// Replace existing LOD datasets.
    #[arg(long)]
    overwrite: bool,

    /// Progress output format.
    #[arg(long, value_enum, default_value_t = ProgressFormat::Text)]
    progress: ProgressFormat,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMode {
    Raw,
    Pyramid,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ProgressFormat {
    Text,
    Json,
    None,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let progress_format = cli.progress;
    let factors = parse_factors(&cli.factors).map_err(anyhow::Error::msg)?;
    let config = LodConfig {
        file_path: cli.file,
        dataset: cli.dataset,
        factors,
        mode: match cli.mode {
            CliMode::Raw => LodMode::Raw,
            CliMode::Pyramid => LodMode::Pyramid,
        },
        chunk_size: cli.chunk_size,
        overwrite: cli.overwrite,
    };

    create_lods(config, |event| print_progress(progress_format, event))
}

fn parse_factors(value: &str) -> Result<Vec<usize>, String> {
    let factors = value
        .split(',')
        .map(|part| {
            let factor = part
                .trim()
                .parse::<usize>()
                .map_err(|error| format!("invalid LOD factor {part:?}: {error}"))?;
            if factor == 0 {
                return Err("LOD factors must be greater than zero".to_string());
            }
            Ok(factor)
        })
        .collect::<Result<Vec<_>, _>>()?;

    if factors.is_empty() {
        return Err("at least one LOD factor is required".to_string());
    }

    Ok(factors)
}

fn print_progress(format: ProgressFormat, event: ProgressEvent) {
    match format {
        ProgressFormat::None => {}
        ProgressFormat::Json => {
            if let Ok(line) = serde_json::to_string(&event) {
                println!("{line}");
            }
        }
        ProgressFormat::Text => match event {
            ProgressEvent::Started { dataset } => eprintln!("processing {dataset}"),
            ProgressEvent::FactorStarted { factor } => eprintln!("factor {factor}: started"),
            ProgressEvent::ChunkProcessed {
                factor,
                processed_samples,
                total_samples,
            } => {
                let percent = if total_samples == 0 {
                    100.0
                } else {
                    processed_samples as f64 * 100.0 / total_samples as f64
                };
                eprintln!("factor {factor}: {percent:.1}% ({processed_samples}/{total_samples})");
            }
            ProgressEvent::FactorFinished {
                factor,
                output_samples,
            } => eprintln!("factor {factor}: finished ({output_samples} buckets)"),
            ProgressEvent::Finished => eprintln!("finished"),
        },
    }
}
