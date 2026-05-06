#[derive(Debug, Clone, PartialEq)]
pub struct MinMax<T> {
    pub min: Vec<T>,
    pub max: Vec<T>,
}

pub trait LodValue: Copy + Send + Sync + 'static {
    fn missing() -> Self;
    fn is_missing(self) -> bool;
    fn lt(self, other: Self) -> bool;
    fn gt(self, other: Self) -> bool;
}

macro_rules! impl_integer_lod_value {
    ($($ty:ty),* $(,)?) => {
        $(
            impl LodValue for $ty {
                fn missing() -> Self {
                    Self::default()
                }

                fn is_missing(self) -> bool {
                    false
                }

                fn lt(self, other: Self) -> bool {
                    self < other
                }

                fn gt(self, other: Self) -> bool {
                    self > other
                }
            }
        )*
    };
}

impl_integer_lod_value!(i8, i16, i32, i64, u8, u16, u32, u64);

impl LodValue for f32 {
    fn missing() -> Self {
        f32::NAN
    }

    fn is_missing(self) -> bool {
        self.is_nan()
    }

    fn lt(self, other: Self) -> bool {
        self < other
    }

    fn gt(self, other: Self) -> bool {
        self > other
    }
}

impl LodValue for f64 {
    fn missing() -> Self {
        f64::NAN
    }

    fn is_missing(self) -> bool {
        self.is_nan()
    }

    fn lt(self, other: Self) -> bool {
        self < other
    }

    fn gt(self, other: Self) -> bool {
        self > other
    }
}

#[derive(Debug, Clone)]
pub struct BucketAggregator<T> {
    factor: usize,
    bucket_len: usize,
    current_min: T,
    current_max: T,
    has_value: bool,
    min: Vec<T>,
    max: Vec<T>,
}

impl<T: LodValue> BucketAggregator<T> {
    pub fn new(factor: usize) -> Self {
        assert!(factor > 0, "LOD factor must be greater than zero");

        Self {
            factor,
            bucket_len: 0,
            current_min: T::missing(),
            current_max: T::missing(),
            has_value: false,
            min: Vec::new(),
            max: Vec::new(),
        }
    }

    pub fn push_slice(&mut self, values: &[T]) {
        for &value in values {
            self.push(value);
        }
    }

    pub fn finish(mut self) -> MinMax<T> {
        if self.bucket_len > 0 {
            self.flush_bucket();
        }

        MinMax {
            min: self.min,
            max: self.max,
        }
    }

    fn push(&mut self, value: T) {
        if !value.is_missing() {
            if !self.has_value {
                self.current_min = value;
                self.current_max = value;
                self.has_value = true;
            } else {
                if value.lt(self.current_min) {
                    self.current_min = value;
                }
                if value.gt(self.current_max) {
                    self.current_max = value;
                }
            }
        }

        self.bucket_len += 1;
        if self.bucket_len == self.factor {
            self.flush_bucket();
        }
    }

    fn flush_bucket(&mut self) {
        if self.has_value {
            self.min.push(self.current_min);
            self.max.push(self.current_max);
        } else {
            self.min.push(T::missing());
            self.max.push(T::missing());
        }

        self.bucket_len = 0;
        self.current_min = T::missing();
        self.current_max = T::missing();
        self.has_value = false;
    }
}

pub fn aggregate_min_max<T: LodValue>(values: &[T], factor: usize) -> MinMax<T> {
    let mut aggregator = BucketAggregator::new(factor);
    aggregator.push_slice(values);
    aggregator.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_integer_values() {
        let result = aggregate_min_max(&[3_i16, 1, 5, 2, 9], 2);

        assert_eq!(result.min, vec![1, 2, 9]);
        assert_eq!(result.max, vec![3, 5, 9]);
    }

    #[test]
    fn ignores_nan_values() {
        let result = aggregate_min_max(&[1.0_f64, f64::NAN, 4.0, 2.0], 2);

        assert_eq!(result.min[0], 1.0);
        assert_eq!(result.max[0], 1.0);
        assert_eq!(result.min[1], 2.0);
        assert_eq!(result.max[1], 4.0);
    }

    #[test]
    fn emits_nan_for_all_nan_bucket() {
        let result = aggregate_min_max(&[f32::NAN, f32::NAN, 3.0], 2);

        assert!(result.min[0].is_nan());
        assert!(result.max[0].is_nan());
        assert_eq!(result.min[1], 3.0);
        assert_eq!(result.max[1], 3.0);
    }

    #[test]
    fn handles_bucket_across_multiple_slices() {
        let mut aggregator = BucketAggregator::new(3);
        aggregator.push_slice(&[4_i32, 2]);
        aggregator.push_slice(&[8, 1]);
        let result = aggregator.finish();

        assert_eq!(result.min, vec![2, 1]);
        assert_eq!(result.max, vec![8, 1]);
    }
}
