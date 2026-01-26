// Copyright 2017 TiKV Project Authors. Licensed under Apache-2.0.

use std::hash::Hasher;

use collections::HashSet;
use mur3::Hasher128;

/// FMSketch (Flajolet-Martin Sketch) is a probabilistic data structure that
/// estimates the count of unique elements in a stream. It employs a hash
/// function to convert each element into a binary number and then counts the
/// trailing zeroes in each hashed value. **This variant of the FM sketch uses a
/// set to store unique hashed values and a binary mask to track the maximum
/// number of trailing zeroes.** The estimated count of distinct values is
/// calculated as 2^r * count, where 'r' is the maximum number of trailing
/// zeroes observed and 'count' is the number of unique hashed values. The
/// fundamental idea is that our hash function maps the input domain onto a
/// logarithmic scale. This is achieved by hashing the input value and counting
/// the number of trailing zeroes in the binary representation of the hash
/// value. Each distinct value is mapped to 'i' with a probability of 2^-(i+1).
/// For example, a value is mapped to 0 with a probability of 1/2, to 1 with a
/// probability of 1/4, to 2 with a probability of 1/8, and so on. This is
/// achieved by hashing the input value and counting the trailing zeroes in the
/// hash value. If we have a set of 'n' distinct values, the count of distinct
/// values with 'r' trailing zeroes is n / 2^r. Therefore, the estimated count
/// of distinct values is 2^r * count = n. The level-by-level approach increases
/// the accuracy of the estimation by ensuring a minimum count of distinct
/// values at each level. This way, the final estimation is less likely to be
/// skewed by outliers. For more details, refer to the following papers:
///  1. https://www.vldb.org/conf/2001/P541.pdf
///  2. https://algo.inria.fr/flajolet/Publications/FlMa85.pdf
#[derive(Clone)]
pub struct FmSketch {
    /// A binary mask used to track the maximum number of trailing zeroes in the
    /// hashed values. Also used to track the level of the sketch.
    /// Every time the size of the hashset exceeds the maximum size, the mask
    /// will be moved to the next level.
    mask: u64,
    /// The maximum size of the hashset. If the size exceeds this value, the
    /// mask will be moved to the next level. And the hashset will only keep
    /// the hashed values with trailing zeroes greater than or equal to the
    /// new mask.
    max_size: usize,
    /// A set to store unique hashed values.
    hash_set: HashSet<u64>,
    batch_hashes: Vec<u64>,
}

impl FmSketch {
    /// Creates a new FmSketch with the given maximum size.
    pub fn new(max_size: usize) -> FmSketch {
        FmSketch {
            mask: 0,
            max_size,
            hash_set: HashSet::with_capacity_and_hasher(max_size + 1, Default::default()),
            batch_hashes: Vec::new(),
        }
    }

    pub fn insert(&mut self, bytes: &[u8]) {
        let mut hasher = Hasher128::with_seed(0);
        hasher.write(bytes);
        self.insert_hash_value(hasher.finish());
    }

    /// Inserts a batch of values.
    ///
    /// Hash values are computed for the whole batch first, then inserted one by
    /// one.
    pub fn insert_batch<T: AsRef<[u8]>>(&mut self, values: &[T]) {
        let mut hashes = std::mem::take(&mut self.batch_hashes);
        hashes.reserve(values.len());
        for v in values {
            let mut hasher = Hasher128::with_seed(0);
            hasher.write(v.as_ref());
            hashes.push(hasher.finish());
        }
        self.insert_hash_values_batch(&hashes);
        hashes.clear();
        self.batch_hashes = hashes;
    }

    pub fn insert_hash_values_batch(&mut self, hash_vals: &[u64]) {
        for &hash_val in hash_vals {
            // If the hashed value is already covered by the mask, we can skip it.
            // This is because the number of trailing zeroes in the hashed value is less
            // than the mask.
            if (hash_val & self.mask) != 0 {
                continue;
            }
            // Put the hashed value into the hashset.
            self.hash_set.insert(hash_val);
        }
        // We track the unique hashed values level by level to ensure a minimum count of
        // distinct values at each level. This way, the final estimation is less
        // likely to be skewed by outliers.
        while self.hash_set.len() > self.max_size {
            // If the size of the hashset exceeds the maximum size, move the mask to the
            // next level.
            let mask = (self.mask << 1) | 1;
            // Clean up the hashset by removing the hashed values with trailing zeroes less
            // than the new mask.
            self.hash_set.retain(|&x| x & mask == 0);
            self.mask = mask;
        }
    }

    pub fn insert_hash_value(&mut self, hash_val: u64) {
        // If the hashed value is already covered by the mask, we can skip it.
        // This is because the number of trailing zeroes in the hashed value is less
        // than the mask.
        if (hash_val & self.mask) != 0 {
            return;
        }
        // Put the hashed value into the hashset.
        self.hash_set.insert(hash_val);
        // We track the unique hashed values level by level to ensure a minimum count of
        // distinct values at each level. This way, the final estimation is less
        // likely to be skewed by outliers.
        if self.hash_set.len() > self.max_size {
            // If the size of the hashset exceeds the maximum size, move the mask to the
            // next level.
            let mask = (self.mask << 1) | 1;
            // Clean up the hashset by removing the hashed values with trailing zeroes less
            // than the new mask.
            self.hash_set.retain(|&x| x & mask == 0);
            self.mask = mask;
        }
    }

    /// Returns the approximate number of distinct values (NDV).
    ///
    /// This is the estimator used by the existing TiDB-compatible sketch:
    /// `2^level * |hash_set|`, where `level` is encoded by `mask`.
    pub fn estimate_ndv(&self) -> u64 {
        // `mask` is `(1 << level) - 1`, so `mask + 1` is `1 << level`.
        let multiplier = self.mask.checked_add(1).unwrap_or(u64::MAX);
        multiplier.saturating_mul(self.hash_set.len() as u64)
    }
}

/// HyperLogLog (HLL) cardinality estimator.
///
/// The implementation uses a 64-bit hash and follows the standard HLL estimator
/// with small-range correction (linear counting).
#[derive(Clone)]
pub struct HyperLogLog {
    precision: u8,
    registers: Vec<u8>,
    batch_hashes: Vec<u64>,
}

impl HyperLogLog {
    pub fn new(precision: u8) -> Self {
        let precision = precision.clamp(4, 18);
        let m = 1usize << precision;
        Self {
            precision,
            registers: vec![0; m],
            batch_hashes: Vec::new(),
        }
    }

    pub fn insert(&mut self, bytes: &[u8]) {
        let mut hasher = Hasher128::with_seed(0);
        hasher.write(bytes);
        self.insert_hash_value(hasher.finish());
    }

    /// Inserts a batch of values.
    ///
    /// Hash values are computed for the whole batch first, then inserted one by
    /// one.
    pub fn insert_batch<T: AsRef<[u8]>>(&mut self, values: &[T]) {
        let mut hashes = std::mem::take(&mut self.batch_hashes);
        hashes.reserve(values.len());
        for v in values {
            let mut hasher = Hasher128::with_seed(0);
            hasher.write(v.as_ref());
            hashes.push(hasher.finish());
        }
        for i in 0..hashes.len() {
            self.insert_hash_value(hashes[i]);
        }
        hashes.clear();
        self.batch_hashes = hashes;
    }

    pub fn insert_hash_values_batch(&mut self, hash_vals: &[u64]) {
        for &hash_val in hash_vals {
            self.insert_hash_value(hash_val);
        }
    }

    pub fn insert_hash_value(&mut self, hash_val: u64) {
        // Use the top `precision` bits for the register index.
        let p = self.precision as u32;
        let idx = (hash_val >> (64 - p)) as usize;
        let w = hash_val << p;
        // rho(w): position of the first 1-bit, starting from MSB, in the remaining
        // bits.
        let max_rho = 64 - p + 1;
        let rho = (w.leading_zeros() + 1).min(max_rho) as u8;
        let reg = &mut self.registers[idx];
        if rho > *reg {
            *reg = rho;
        }
    }

    pub fn estimate_ndv(&self) -> u64 {
        let m = self.registers.len() as f64;
        let alpha = match self.registers.len() {
            16 => 0.673,
            32 => 0.697,
            64 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / m),
        };

        let mut sum = 0.0f64;
        let mut zeros = 0usize;
        for &v in &self.registers {
            sum += 2f64.powi(-(v as i32));
            if v == 0 {
                zeros += 1;
            }
        }

        let mut est = alpha * m * m / sum;

        // Small-range correction (linear counting).
        if est <= 2.5 * m && zeros > 0 {
            est = m * (m / zeros as f64).ln();
        }

        if est.is_finite() && est > 0.0 {
            est.round().min(u64::MAX as f64) as u64
        } else {
            0
        }
    }
}

impl From<FmSketch> for tipb::FmSketch {
    fn from(fm: FmSketch) -> tipb::FmSketch {
        let mut proto = tipb::FmSketch::default();
        proto.set_mask(fm.mask);
        let hash = fm.hash_set.into_iter().collect();
        proto.set_hashset(hash);
        proto
    }
}

#[cfg(test)]
mod tests {
    use std::{iter::repeat_n, slice::from_ref};

    use tidb_query_datatype::{
        codec::{Result, datum, datum::Datum},
        expr::EvalContext,
    };

    use super::*;

    const BATCH_SIZE: usize = 1024;

    struct TestData {
        samples: Vec<Datum>,
        rc: Vec<Datum>,
        pk: Vec<Datum>,
    }

    fn generate_samples(count: usize) -> Vec<Datum> {
        let start = 1000;
        let mut samples: Vec<usize> = (0..1)
            .chain(repeat_n(2, start - 1))
            .chain(1000..count)
            .collect();
        let mut id = start;
        while id < count {
            samples[id] += 1;
            id += 3;
        }

        id = start;
        while id < count {
            samples[id] += 2;
            id += 5;
        }
        samples.into_iter().map(|v| Datum::I64(v as i64)).collect()
    }

    impl Default for TestData {
        fn default() -> TestData {
            let samples = generate_samples(10000);
            let count = 100000;
            let rc = generate_samples(count);
            TestData {
                samples,
                rc,
                pk: (0..count as i64).map(Datum::I64).collect(),
            }
        }
    }

    fn build_fmsketch(values: &[Datum], max_size: usize) -> Result<FmSketch> {
        let mut s = FmSketch::new(max_size);
        for value in values {
            let bytes = datum::encode_value(&mut EvalContext::default(), from_ref(value))?;
            s.insert(&bytes);
        }
        Ok(s)
    }

    // This test was ported from tidb.
    #[test]
    fn test_sketch() {
        let max_size = 1000;
        let data = TestData::default();
        let sample = build_fmsketch(&data.samples, max_size).unwrap();
        assert_eq!(sample.estimate_ndv(), 6232);
        let rc = build_fmsketch(&data.rc, max_size).unwrap();
        assert_eq!(rc.estimate_ndv(), 73344);
        let pk = build_fmsketch(&data.pk, max_size).unwrap();
        assert_eq!(pk.estimate_ndv(), 100480);

        let max_size = 2;
        let mut sketch = FmSketch::new(max_size);
        sketch.insert_hash_value(1);
        sketch.insert_hash_value(2);
        assert_eq!(sketch.hash_set.len(), max_size);
        sketch.insert_hash_value(4);
        assert_eq!(sketch.hash_set.len(), max_size);
    }

    #[test]
    fn test_sketch_batch_insert_equivalent() {
        let max_size = 64;
        let n = 10_000u64;
        let keys: Vec<[u8; 8]> = (0..n).map(|i| i.to_le_bytes()).collect();

        let mut fm1 = FmSketch::new(max_size);
        for k in &keys {
            fm1.insert(k);
        }

        let mut fm2 = FmSketch::new(max_size);
        for chunk in keys.chunks(BATCH_SIZE) {
            fm2.insert_batch(chunk);
        }

        assert_eq!(fm1.estimate_ndv(), fm2.estimate_ndv());
    }

    #[test]
    fn test_hyperloglog_basic() {
        let mut hll = HyperLogLog::new(12);
        let n = 10_000u64;
        for i in 0..n {
            hll.insert(&i.to_le_bytes());
        }
        let est = hll.estimate_ndv() as f64;
        // With 4096 registers, the expected relative error is ~1.6%.
        // Use a wider bound to keep the test stable.
        let lower = n as f64 * 0.9;
        let upper = n as f64 * 1.1;
        assert!(est >= lower && est <= upper, "est={est}, n={n}");
    }

    #[test]
    fn test_hyperloglog_batch_insert_equivalent() {
        let n = 10_000u64;
        let keys: Vec<[u8; 8]> = (0..n).map(|i| i.to_le_bytes()).collect();

        let mut hll1 = HyperLogLog::new(12);
        for k in &keys {
            hll1.insert(k);
        }

        let mut hll2 = HyperLogLog::new(12);
        for chunk in keys.chunks(BATCH_SIZE) {
            hll2.insert_batch(chunk);
        }

        assert_eq!(hll1.estimate_ndv(), hll2.estimate_ndv());
    }
}
