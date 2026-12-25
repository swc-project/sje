# sje_embed

Run JavaScript in a Rust program with the SJE interpreter. Add one dependency
to the host. For a checkout at `../sje`, use this Cargo configuration.

```toml
[dependencies]
sje_embed = { path = "../sje/crates/sje_embed" }
```

```rust
use sje_embed::{Engine, Result};

fn main() -> Result<()> {
    let mut cx = Engine::new().context();
    cx.register("double", |x: i32| x * 2)?;
    let answer = cx.eval("double(21)")?;
    assert_eq!(cx.read::<i32>(&answer)?, 42);
    Ok(())
}
```

To embed a precompiled script, run `sje compile plugin.js -o plugin.sjec`.
Place the output next to the Rust source and call
`cx.eval_bytecode(include_bytes!("plugin.sjec"))?`. Only use trusted scripts
that you compiled with the same version of SJE.

Contexts are single-threaded. Each has its own globals, heap, and handles.
Keep a function handle for repeated calls. The context retains compiled
scripts until it drops. Use `Host<T>` to share Rust state with an object.
Enable the `serde` feature to convert JSON-compatible data with `Json<T>`.

Run a context on a thread with at least 8 MiB of stack. On a smaller stack,
such as the 2 MiB of `std::thread::spawn`, call
`Context::set_native_stack_limit` with a limit below the stack size.
Otherwise, runaway recursion can abort the process instead of throwing a
`RangeError`.

Use `Engine::context_with_limits` to set cooperative execution budgets or
to request cancellation from another thread. The budgets apply to the whole
context. Discard the context after termination.

Use `register_async` to expose a Rust future as a JavaScript Promise.
Drive the context with `await_promise` or `run_jobs` on a local executor.
The context drops pending futures when it shuts down.

Run the host example and tests from the workspace root.

```sh
cargo run -p sje_embed --example host
cargo test -p sje_embed --all-features
```

Use `Context::import_module` to load a JavaScript or TypeScript module and
read its exports. This example reads the port from a TypeScript configuration
file and its relative import. It needs no Node.js installation.

```sh
cargo run -p sje_embed --example config -- crates/sje_embed/examples/app.config.ts
```
