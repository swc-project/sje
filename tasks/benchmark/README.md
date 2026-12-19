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

The [Paired Wall Time workflow](../../.github/workflows/paired-walltime.yml)
compares a `base` and a `head` revision without CodSpeed. It runs only by
manual dispatch, for the `optimize-performance` skill. Each architecture builds
both revisions on one GitHub-hosted runner (`ubuntu-24.04` for x86_64,
`ubuntu-24.04-arm` for arm64) and runs them in alternating rounds, so both see
the same runner noise. By default it measures only the targets that depend on a
changed file:

```sh
gh workflow run paired-walltime.yml -f base=<base-sha> -f head=<head-sha>
```

The job summary and the `paired-walltime-<arch>` artifact contain the results.
Add `-f targets=all` or `-f rounds=<even number>` to change the targets or the
number of rounds. The workflow must exist on the default branch before it can be
dispatched.

[engines](engines) compares SJE with other JavaScript engines: binary size,
startup time, memory, and run time of whole processes.
