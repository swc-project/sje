//! Execution of compiled modules in the register bytecode VM.

use std::{env::consts::ARCH, hint::black_box};

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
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

fn bench_vm(c: &mut Criterion) {
    for &(name, source) in FIXTURES {
        let module = compile_source(source, name).unwrap();
        // Each iteration runs the module on a new heap. The measurement does
        // not include the creation of the heap and the VM.
        c.bench_function(&format!("{name}/run/{ARCH}"), |b| {
            b.iter_batched(
                || {
                    let mut heap = Heap::new();
                    let vm = Vm::new(module.clone(), &mut heap);
                    (heap, vm)
                },
                |(mut heap, mut vm)| {
                    black_box(vm.run(&mut heap).unwrap());
                    (heap, vm)
                },
                BatchSize::LargeInput,
            )
        });
    }
}

criterion_group!(benches, bench_vm);
criterion_main!(benches);
