use crate::config::{LodConfig, LodMode};
use crate::lod::{BucketAggregator, LodValue, MinMax, aggregate_min_max};
use crate::progress::{ProgressCallback, ProgressEvent};
use anyhow::{Context, Result, bail};
use hdf5::{
    Dataset, Dataspace, Datatype, File, H5Type,
    types::{FloatSize, IntSize, TypeDescriptor},
};
use hdf5_sys::{h5d::H5Dread, h5p::H5P_DEFAULT};

pub fn create_lods(config: LodConfig, progress: ProgressCallback<'_>) -> Result<()> {
    validate_config(&config)?;

    progress(ProgressEvent::Started {
        dataset: config.dataset.clone(),
    });

    let file = File::open_rw(&config.file_path)
        .with_context(|| format!("failed to open HDF5 file {}", config.file_path.display()))?;
    let dataset = file
        .dataset(&config.dataset)
        .with_context(|| format!("dataset {} not found", config.dataset))?;

    ensure_1d(&dataset)?;

    match dataset.dtype()?.to_descriptor()? {
        TypeDescriptor::Float(FloatSize::U4) => {
            create_lods_for_type::<f32>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Float(FloatSize::U8) => {
            create_lods_for_type::<f64>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Integer(IntSize::U1) => {
            create_lods_for_type::<i8>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Integer(IntSize::U2) => {
            create_lods_for_type::<i16>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Integer(IntSize::U4) => {
            create_lods_for_type::<i32>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Integer(IntSize::U8) => {
            create_lods_for_type::<i64>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Unsigned(IntSize::U1) => {
            create_lods_for_type::<u8>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Unsigned(IntSize::U2) => {
            create_lods_for_type::<u16>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Unsigned(IntSize::U4) => {
            create_lods_for_type::<u32>(&file, &dataset, &config, progress)
        }
        TypeDescriptor::Unsigned(IntSize::U8) => {
            create_lods_for_type::<u64>(&file, &dataset, &config, progress)
        }
        other => bail!("unsupported dataset type: {other:?}"),
    }?;

    progress(ProgressEvent::Finished);
    Ok(())
}

fn validate_config(config: &LodConfig) -> Result<()> {
    if config.dataset.trim().is_empty() {
        bail!("dataset path must not be empty");
    }
    if config.factors.is_empty() {
        bail!("at least one LOD factor is required");
    }
    if config.factors.iter().any(|&factor| factor == 0) {
        bail!("LOD factors must be greater than zero");
    }
    if config.chunk_size == 0 {
        bail!("chunk size must be greater than zero");
    }

    Ok(())
}

fn ensure_1d(dataset: &Dataset) -> Result<()> {
    let shape = dataset.shape();
    if shape.len() != 1 {
        bail!("only 1D datasets are supported, got shape {shape:?}");
    }
    Ok(())
}

fn create_lods_for_type<T>(
    file: &File,
    dataset: &Dataset,
    config: &LodConfig,
    progress: ProgressCallback<'_>,
) -> Result<()>
where
    T: LodValue + H5Type,
{
    match config.mode {
        LodMode::Raw => create_raw_lods_for_type::<T>(file, dataset, config, progress),
        LodMode::Pyramid => create_pyramid_lods_for_type::<T>(file, dataset, config, progress),
    }
}

fn create_raw_lods_for_type<T>(
    file: &File,
    dataset: &Dataset,
    config: &LodConfig,
    progress: ProgressCallback<'_>,
) -> Result<()>
where
    T: LodValue + H5Type,
{
    for &factor in &config.factors {
        progress(ProgressEvent::FactorStarted { factor });
    }

    let results =
        aggregate_dataset_many::<T>(dataset, &config.factors, config.chunk_size, progress)?;

    for (factor, result) in results {
        write_factor(file, &config.dataset, factor, &result, config.overwrite)?;
        progress(ProgressEvent::FactorFinished {
            factor,
            output_samples: result.min.len(),
        });
    }

    Ok(())
}

fn aggregate_dataset_many<T>(
    dataset: &Dataset,
    factors: &[usize],
    chunk_size: usize,
    progress: ProgressCallback<'_>,
) -> Result<Vec<(usize, MinMax<T>)>>
where
    T: LodValue + H5Type,
{
    let total_samples = dataset.size();
    let mut aggregators = factors
        .iter()
        .copied()
        .map(|factor| (factor, BucketAggregator::new(factor)))
        .collect::<Vec<_>>();
    let mem_dtype = Datatype::from_type::<T>()?;
    let mut read_buffer = vec![T::missing(); chunk_size.min(total_samples)];
    let mut offset = 0;

    while offset < total_samples {
        let end = (offset + chunk_size).min(total_samples);
        let count = end - offset;
        let values = &mut read_buffer[..count];
        read_slice_into(dataset, &mem_dtype, offset, end, values)
            .with_context(|| format!("failed to read dataset slice {offset}..{end}"))?;

        for (_, aggregator) in &mut aggregators {
            aggregator.push_slice(values);
        }

        offset = end;

        for &(factor, _) in &aggregators {
            progress(ProgressEvent::ChunkProcessed {
                factor,
                processed_samples: offset,
                total_samples,
            });
        }
    }

    Ok(aggregators
        .into_iter()
        .map(|(factor, aggregator)| (factor, aggregator.finish()))
        .collect())
}

fn create_pyramid_lods_for_type<T>(
    file: &File,
    dataset: &Dataset,
    config: &LodConfig,
    progress: ProgressCallback<'_>,
) -> Result<()>
where
    T: LodValue + H5Type,
{
    let mut factors = config.factors.clone();
    factors.sort_unstable();
    factors.dedup();

    let mut previous_factor: Option<usize> = None;
    let mut previous_min: Option<Vec<T>> = None;
    let mut previous_max: Option<Vec<T>> = None;

    for factor in factors {
        progress(ProgressEvent::FactorStarted { factor });

        let result = if let (Some(base_factor), Some(base_min), Some(base_max)) = (
            previous_factor,
            previous_min.as_ref(),
            previous_max.as_ref(),
        ) {
            if factor % base_factor == 0 {
                let relative_factor = factor / base_factor;
                MinMax {
                    min: aggregate_min_max(base_min, relative_factor).min,
                    max: aggregate_min_max(base_max, relative_factor).max,
                }
            } else {
                aggregate_dataset::<T>(dataset, factor, config.chunk_size, progress)?
            }
        } else {
            aggregate_dataset::<T>(dataset, factor, config.chunk_size, progress)?
        };

        write_factor(file, &config.dataset, factor, &result, config.overwrite)?;
        progress(ProgressEvent::FactorFinished {
            factor,
            output_samples: result.min.len(),
        });

        previous_factor = Some(factor);
        previous_min = Some(result.min);
        previous_max = Some(result.max);
    }

    Ok(())
}

fn aggregate_dataset<T>(
    dataset: &Dataset,
    factor: usize,
    chunk_size: usize,
    progress: ProgressCallback<'_>,
) -> Result<MinMax<T>>
where
    T: LodValue + H5Type,
{
    let total_samples = dataset.size();
    let mut aggregator = BucketAggregator::new(factor);
    let mem_dtype = Datatype::from_type::<T>()?;
    let mut read_buffer = vec![T::missing(); chunk_size.min(total_samples)];
    let mut offset = 0;

    while offset < total_samples {
        let end = (offset + chunk_size).min(total_samples);
        let count = end - offset;
        let values = &mut read_buffer[..count];
        read_slice_into(dataset, &mem_dtype, offset, end, values)
            .with_context(|| format!("failed to read dataset slice {offset}..{end}"))?;
        aggregator.push_slice(values);
        offset = end;

        progress(ProgressEvent::ChunkProcessed {
            factor,
            processed_samples: offset,
            total_samples,
        });
    }

    Ok(aggregator.finish())
}

fn read_slice_into<T>(
    dataset: &Dataset,
    mem_dtype: &Datatype,
    start: usize,
    end: usize,
    buffer: &mut [T],
) -> Result<()>
where
    T: H5Type,
{
    let count = end - start;
    if count == 0 {
        return Ok(());
    }
    if buffer.len() != count {
        bail!(
            "read buffer length mismatch: buffer has {}, slice has {} samples",
            buffer.len(),
            count
        );
    }

    let file_space = dataset.space()?.select(start..end)?;
    let mem_space = Dataspace::try_new(count)?;
    let status = hdf5::sync::sync(|| unsafe {
        H5Dread(
            dataset.id(),
            mem_dtype.id(),
            mem_space.id(),
            file_space.id(),
            H5P_DEFAULT,
            buffer.as_mut_ptr().cast(),
        )
    });
    if status < 0 {
        bail!("H5Dread failed");
    }

    Ok(())
}

fn write_factor<T>(
    file: &File,
    source_dataset: &str,
    factor: usize,
    result: &MinMax<T>,
    overwrite: bool,
) -> Result<()>
where
    T: H5Type,
{
    let base_path = lod_factor_path(source_dataset, factor);
    let min_path = format!("{base_path}/min");
    let max_path = format!("{base_path}/max");

    if file.link_exists(&min_path) || file.link_exists(&max_path) {
        if overwrite {
            if file.link_exists(&min_path) {
                file.unlink(&min_path)?;
            }
            if file.link_exists(&max_path) {
                file.unlink(&max_path)?;
            }
        } else {
            bail!("LOD output already exists at {base_path}; pass --overwrite to replace it");
        }
    }

    ensure_group_path(file, &base_path)?;
    let chunk_len = result.min.len().clamp(1, 1_000_000);

    file.new_dataset::<T>()
        .shape(result.min.len())
        .chunk(chunk_len)
        .create(min_path.as_str())?
        .write(&result.min)?;
    file.new_dataset::<T>()
        .shape(result.max.len())
        .chunk(chunk_len)
        .create(max_path.as_str())?
        .write(&result.max)?;

    Ok(())
}

fn ensure_group_path(file: &File, path: &str) -> Result<()> {
    let mut current = String::new();
    for part in path.trim_matches('/').split('/') {
        current.push('/');
        current.push_str(part);
        if !file.link_exists(&current) {
            file.create_group(&current)?;
        }
    }
    Ok(())
}

fn lod_factor_path(source_dataset: &str, factor: usize) -> String {
    let mirrored = source_dataset.trim_matches('/');
    format!("/lod/{mirrored}/factor_{factor}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrors_lod_path() {
        assert_eq!(
            lod_factor_path("/streams/adc0", 100),
            "/lod/streams/adc0/factor_100"
        );
    }
}
