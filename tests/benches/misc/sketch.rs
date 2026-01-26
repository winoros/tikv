// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::hash::Hasher;

use mur3::Hasher128;
use test::{Bencher, black_box};
use tikv::coprocessor::statistics::fmsketch::{FmSketch, HyperLogLog};

const N: usize = 1_000_000;
const BATCH_SIZE: usize = 1024;
const FM_MAX_SIZE: usize = 10000;
const HLL_PRECISION_10: u8 = 10; // 2^10 = 1024 registers
const HLL_PRECISION_12: u8 = 12; // 2^12 = 4096 registers
const HLL_PRECISION_14: u8 = 14; // 2^14 = 16384 registers

fn gen_hashes() -> Vec<u64> {
    let keys = gen_keys();
    keys.iter()
        .map(|k| {
            let mut hasher = Hasher128::with_seed(0);
            hasher.write(&k[..]);
            hasher.finish()
        })
        .collect()
}

fn gen_keys() -> Vec<[u8; 8]> {
    (0..N as u64).map(|i| i.to_le_bytes()).collect()
}

#[bench]
fn bench_tikv_fmsketch_insert_hashes(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = FmSketch::new(FM_MAX_SIZE);
        for &h in &hashes {
            s.insert_hash_value(black_box(h));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_tikv_fmsketch_insert_hashes_batch(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = FmSketch::new(FM_MAX_SIZE);
        for chunk in hashes.chunks(BATCH_SIZE) {
            s.insert_hash_values_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p10_insert_hashes(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_10);
        for &h in &hashes {
            s.insert_hash_value(black_box(h));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p10_insert_hashes_batch(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_10);
        for chunk in hashes.chunks(BATCH_SIZE) {
            s.insert_hash_values_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p12_insert_hashes(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_12);
        for &h in &hashes {
            s.insert_hash_value(black_box(h));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p12_insert_hashes_batch(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_12);
        for chunk in hashes.chunks(BATCH_SIZE) {
            s.insert_hash_values_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p14_insert_hashes(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_14);
        for &h in &hashes {
            s.insert_hash_value(black_box(h));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p14_insert_hashes_batch(b: &mut Bencher) {
    let hashes = gen_hashes();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_14);
        for chunk in hashes.chunks(BATCH_SIZE) {
            s.insert_hash_values_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_tikv_fmsketch_insert_bytes(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = FmSketch::new(FM_MAX_SIZE);
        for k in &keys {
            s.insert(black_box(&k[..]));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_tikv_fmsketch_insert_bytes_batch(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = FmSketch::new(FM_MAX_SIZE);
        for chunk in keys.chunks(BATCH_SIZE) {
            s.insert_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p10_insert_bytes(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_10);
        for k in &keys {
            s.insert(black_box(&k[..]));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p10_insert_bytes_batch(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_10);
        for chunk in keys.chunks(BATCH_SIZE) {
            s.insert_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p12_insert_bytes(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_12);
        for k in &keys {
            s.insert(black_box(&k[..]));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p12_insert_bytes_batch(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_12);
        for chunk in keys.chunks(BATCH_SIZE) {
            s.insert_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p14_insert_bytes(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_14);
        for k in &keys {
            s.insert(black_box(&k[..]));
        }
        black_box(s.estimate_ndv());
    });
}

#[bench]
fn bench_hyperloglog_p14_insert_bytes_batch(b: &mut Bencher) {
    let keys = gen_keys();
    b.iter(|| {
        let mut s = HyperLogLog::new(HLL_PRECISION_14);
        for chunk in keys.chunks(BATCH_SIZE) {
            s.insert_batch(black_box(chunk));
        }
        black_box(s.estimate_ndv());
    });
}
