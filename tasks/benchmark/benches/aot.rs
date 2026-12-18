//! Cranelift code generation, native object emission, and execution of the
//! generated machine code.

use std::{env::consts::ARCH, hint::black_box};

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use sje_aot::{AotEngine, emit_object_bytes};
use sje_compiler::compile_source;
use sje_malloc as _;
use sje_runtime::Heap;
use sje_vm::Vm;

const FIXTURES: &[(&str, &str)] = &[
    ("fib", include_str!("../fixtures/fib.js")),
    ("loops", include_str!("../fixtures/loops.js")),
    ("objects", include_str!("../fixtures/objects.js")),
    ("strings", include_str!("../fixtures/strings.js")),
];

fn bench_aot(c: &mut Criterion) {
    for &(name, source) in FIXTURES {
        let module = compile_source(source, name).unwrap();

        c.bench_function(&format!("{name}/codegen/{ARCH}"), |b| {
            b.iter_with_large_drop(|| AotEngine::compile(black_box(&module)).unwrap())
        });

        c.bench_function(&format!("{name}/object/{ARCH}"), |b| {
            b.iter_with_large_drop(|| emit_object_bytes(black_box(&module), name).unwrap())
        });

        // Each iteration runs the native code on a new heap. The measurement
        // does not include code generation and the creation of the heap and
        // the VM.
        let engine = AotEngine::compile(&module).unwrap();
        c.bench_function(&format!("{name}/run/{ARCH}"), |b| {
            b.iter_batched(
                || {
                    let mut heap = Heap::new();
                    let vm = Vm::new(module.clone(), &mut heap);
                    (heap, vm)
                },
                |(mut heap, mut vm)| {
                    black_box(engine.execute(&mut vm, &mut heap).unwrap());
                    (heap, vm)
                },
                BatchSize::LargeInput,
            )
        });
    }
}

criterion_group!(benches, bench_aot);
criterion_main!(benches);
