<p align="center">
  <a href="https://discord.com/invite/GnHbXTdZz6"><img alt="Discord" src="https://img.shields.io/discord/889779439272075314?label=Discord&amp;logo=discord"></a>
  <a href="./LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://app.codspeed.io/swc-project/sje?utm_source=badge"><img src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" alt="CodSpeed"/></a>
</p>

# SJE

SJE is a JavaScript runtime with ahead-of-time compilation built on [SWC Next](https://github.com/swc-project/swc-next). It is part of the [SWC](https://swc.rs/) project.

Say SJE as one word: [sɯ.dʑe] in IPA (Korean: 스제), roughly "suh-jeh" in English with unrounded lips. Do not say "soo-jeh", and do not spell out the letters.

- **JavaScript runtime:** Executes ECMAScript (BigInt, Symbols, classes, private fields, iterators, generators, `async`/`await`, Promises, `RegExp`, `Proxy`/`Reflect`, weak collections, `ArrayBuffer`/`TypedArray`/`DataView`/`Atomics`, ES modules, and standard built-ins) with a 64-bit NaN-boxed value representation, hidden-class shapes with inline caches, mark-and-sweep GC, `fearless_simd`-accelerated string kernels, and mimalloc v3 as the global allocator.
- **Ahead-of-time compilation:** Compiles SWC Next ASTs into optimized register bytecode (`.sjec`) and Cranelift native machine code (in-memory execution and native `.o` object files).

## Usage

```bash
# Run a JavaScript file (Cranelift AOT with automatic VM fallback)
cargo run --release -p sje -- run script.js

# Run an ES module (.mjs is auto-detected, or pass --module)
cargo run --release -p sje -- run app.mjs

# Evaluate inline JavaScript
cargo run --release -p sje -- -e "1 + 2 * 3"

# Compile ahead of time to .sjec bytecode and execute it
cargo run --release -p sje -- compile script.js -o script.sjec
cargo run --release -p sje -- run script.sjec

# Emit a native object file with Cranelift
cargo run --release -p sje -- build script.js -o script.o
```

Pass `--engine=vm` or `--engine=aot` to select the execution backend, `--module` to run as an ES module, and `--profile` to print compilation and execution timings.

## Limitations

SJE focuses on the ECMAScript language specification. Host Web APIs (`fetch`, DOM, timers), Node.js built-in modules, and `Intl` localization are not implemented yet.

## Testing

```bash
cargo test --workspace --locked
```

## License

SJE is licensed under the Apache License, Version 2.0, as are [SWC](https://swc.rs/) and [SWC Next](https://github.com/swc-project/swc-next).

See the [LICENSE](LICENSE) file for more details.
