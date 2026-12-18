//! Compilation of JavaScript source to register bytecode, and the `.sjec`
//! encoding of the result.

use std::{env::consts::ARCH, hint::black_box};

use criterion::{Criterion, criterion_group, criterion_main};
use sje_compiler::{compile_source, decode_module, encode_module};
use sje_malloc as _;

const FIXTURES: &[(&str, &str)] = &[
    ("fib", include_str!("../fixtures/fib.js")),
    ("loops", include_str!("../fixtures/loops.js")),
    ("objects", include_str!("../fixtures/objects.js")),
    ("strings", include_str!("../fixtures/strings.js")),
];

fn bench_compiler(c: &mut Criterion) {
    for &(name, source) in FIXTURES {
        c.bench_function(&format!("{name}/compile/{ARCH}"), |b| {
            b.iter_with_large_drop(|| compile_source(black_box(source), name).unwrap())
        });

        let module = compile_source(source, name).unwrap();
        c.bench_function(&format!("{name}/encode/{ARCH}"), |b| {
            b.iter_with_large_drop(|| encode_module(black_box(&module)))
        });

        let bytes = encode_module(&module);
        c.bench_function(&format!("{name}/decode/{ARCH}"), |b| {
            b.iter_with_large_drop(|| decode_module(black_box(&bytes)).unwrap())
        });
    }
}

criterion_group!(benches, bench_compiler);
criterion_main!(benches);
