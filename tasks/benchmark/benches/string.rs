//! The `fearless_simd` string kernels of `sje_value`.

use std::{env::consts::ARCH, hint::black_box};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use sje_malloc as _;
use sje_value::simd_str;

/// The JavaScript fixtures, repeated to make an ASCII text of about 64 KiB.
fn ascii_text() -> Vec<u8> {
    let fixtures = [
        include_str!("../fixtures/fib.js"),
        include_str!("../fixtures/loops.js"),
        include_str!("../fixtures/objects.js"),
        include_str!("../fixtures/strings.js"),
    ]
    .concat();
    fixtures
        .repeat((64 * 1024) / fixtures.len() + 1)
        .into_bytes()
}

fn bench_string(c: &mut Criterion) {
    let text = ascii_text();
    // The text without the characters that JSON escapes, so that
    // `needs_json_escape` reads all of it.
    let json_safe: Vec<u8> = text
        .iter()
        .map(|&b| match b {
            b'"' | b'\\' | 0..=0x1f => b' ',
            _ => b,
        })
        .collect();
    // The needles do not occur in the text, so each search reads all of it.
    let mut group = c.benchmark_group("ascii-64k");
    group.throughput(Throughput::Bytes(text.len() as u64));
    group.bench_function(format!("is_ascii/{ARCH}"), |b| {
        b.iter(|| simd_str::is_ascii(black_box(&text)))
    });
    group.bench_function(format!("find_byte/{ARCH}"), |b| {
        b.iter(|| simd_str::find_byte(black_box(&text), b'@'))
    });
    group.bench_function(format!("find_bytes/{ARCH}"), |b| {
        b.iter(|| simd_str::find_bytes(black_box(&text), b"not-in-text"))
    });
    group.bench_function(format!("count_byte/{ARCH}"), |b| {
        b.iter(|| simd_str::count_byte(black_box(&text), b'\n'))
    });
    group.bench_function(format!("to_ascii_lowercase/{ARCH}"), |b| {
        b.iter_with_large_drop(|| simd_str::to_ascii_lowercase(black_box(&text)))
    });
    group.bench_function(format!("to_ascii_uppercase/{ARCH}"), |b| {
        b.iter_with_large_drop(|| simd_str::to_ascii_uppercase(black_box(&text)))
    });
    group.bench_function(format!("needs_json_escape/{ARCH}"), |b| {
        b.iter(|| simd_str::needs_json_escape(black_box(&json_safe)))
    });
    group.finish();
}

criterion_group!(benches, bench_string);
criterion_main!(benches);
