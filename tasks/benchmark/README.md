# Benchmarks

Wall-time benchmarks for SJE's compiler, register VM, Cranelift AOT backend,
and SIMD string kernels. Run commands from the workspace root.

```sh
cargo bench -p benchmark --bench vm
```

Select `compiler`, `aot`, or `string` instead of `vm` for those components.

| Target | Measures |
| --- | --- |
| `compiler` | Compilation of the [fixtures](fixtures) to register bytecode, and `.sjec` encoding and decoding |
| `vm` | Execution of the compiled fixtures in the register VM |
| `aot` | Cranelift code generation, native object emission, and native execution of the fixtures |
| `string` | The `fearless_simd` string kernels of `sje_value` on 64 KiB of ASCII text |

The `vm` and `aot` targets run each iteration on a new heap. Their measurement
does not include compilation or the creation of the heap and the VM.

The [CodSpeed workflow](../../.github/workflows/codspeed.yml) measures all four
targets on CodSpeed Macro Runners for x86_64 and arm64. Pull requests run only
with the `Codspeed` label, and only the targets that the change can affect run.
A scheduled run on `main` refreshes the baselines at most once per hour, and
only when `main` has benchmark-affecting commits since the last complete
baseline. A manual dispatch runs every target.

The CodSpeed benchmark IDs end with the target architecture, such as
`fib/run/x86_64`, so the two runners report separate benchmarks.
