# Execution parity

On Linux or macOS with a C compiler and `nm`, run the full suite from the
repository root.

```sh
cargo test --locked -p sje --test parity --features jit
```

The runner checks each source script in the VM against its expected output
and exit behavior. It compares stdout, stderr and exit status with the
serialized `.sjec` file, JIT, linked AOT executable and eager GC runs of the
VM and JIT. Without the `jit` feature, it skips both JIT runs.

Fixtures print return values and state changes explicitly because file
execution discards the script completion value. The runner checks the CLI
profile on successful runs and removes that line before comparison. For
eager GC it also ignores the heap slot number in an uncaught object
diagnostic. The fixture prints the error name and message before rethrowing.

Each fixture needs a native entry point. The runner checks for its symbol in
the linked executable. Nested functions such as closures and async functions
can still use the VM. The eager GC runs set the collection threshold to one.
The roots fixture must trigger a collection in both engines.

Each script, compiler, linker driver and symbol check has a 30-second limit.
On failure, inspect the fixture directory under Cargo's `target/tmp`.
