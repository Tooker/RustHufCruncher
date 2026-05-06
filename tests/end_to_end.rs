use rust_hdf_cruncher::{LodConfig, LodMode, create_lods};
use tempfile::NamedTempFile;

#[test]
fn writes_raw_lods_for_float_dataset() {
    let temp = NamedTempFile::new().unwrap();
    let file = hdf5::File::create(temp.path()).unwrap();
    file.create_group("/streams").unwrap();
    file.new_dataset::<f64>()
        .shape(6)
        .create("/streams/adc0")
        .unwrap()
        .write(&[1.0, 9.0, f64::NAN, 3.0, -5.0, 2.0])
        .unwrap();
    drop(file);

    create_lods(
        LodConfig {
            file_path: temp.path().to_path_buf(),
            dataset: "/streams/adc0".to_string(),
            factors: vec![2],
            mode: LodMode::Raw,
            chunk_size: 3,
            overwrite: false,
        },
        |_| {},
    )
    .unwrap();

    let file = hdf5::File::open(temp.path()).unwrap();
    let min = file
        .dataset("/lod/streams/adc0/factor_2/min")
        .unwrap()
        .read_1d::<f64>()
        .unwrap()
        .to_vec();
    let max = file
        .dataset("/lod/streams/adc0/factor_2/max")
        .unwrap()
        .read_1d::<f64>()
        .unwrap()
        .to_vec();

    assert_eq!(min, vec![1.0, 3.0, -5.0]);
    assert_eq!(max, vec![9.0, 3.0, 2.0]);
}

#[test]
fn writes_pyramid_lods_for_integer_dataset() {
    let temp = NamedTempFile::new().unwrap();
    let file = hdf5::File::create(temp.path()).unwrap();
    file.create_group("/streams").unwrap();
    file.new_dataset::<i16>()
        .shape(8)
        .create("/streams/adc_i16")
        .unwrap()
        .write(&[8, 1, 7, 2, 6, 3, 5, 4])
        .unwrap();
    drop(file);

    create_lods(
        LodConfig {
            file_path: temp.path().to_path_buf(),
            dataset: "/streams/adc_i16".to_string(),
            factors: vec![2, 4],
            mode: LodMode::Pyramid,
            chunk_size: 3,
            overwrite: false,
        },
        |_| {},
    )
    .unwrap();

    let file = hdf5::File::open(temp.path()).unwrap();
    let min = file
        .dataset("/lod/streams/adc_i16/factor_4/min")
        .unwrap()
        .read_1d::<i16>()
        .unwrap()
        .to_vec();
    let max = file
        .dataset("/lod/streams/adc_i16/factor_4/max")
        .unwrap()
        .read_1d::<i16>()
        .unwrap()
        .to_vec();

    assert_eq!(min, vec![1, 3]);
    assert_eq!(max, vec![8, 6]);
}
