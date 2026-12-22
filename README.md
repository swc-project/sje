<p align="center">
  <a href="https://discord.com/invite/GnHbXTdZz6"><img alt="Discord" src="https://img.shields.io/discord/889779439272075314?label=Discord&amp;logo=discord"></a>
  <a href="./LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://app.codspeed.io/swc-project/sje?utm_source=badge"><img src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" alt="CodSpeed"/></a>
</p>

# SJE

SJE is a JavaScript engine with ahead-of-time compilation, built on [SWC Next](https://github.com/swc-project/swc-next). It is part of the [SWC](https://swc.rs/) project.

Say SJE as one word: [sɯ.dʑe] in IPA (Korean: 스제), roughly "suh-jeh" in English with unrounded lips. Do not say "soo-jeh", and do not spell out the letters.

- **JavaScript engine:** Executes ECMAScript (BigInt, Symbols, classes, private fields, iterators, generators, `async`/`await`, Promises, `RegExp`, `Proxy`/`Reflect`, weak collections, `ArrayBuffer`/`TypedArray`/`DataView`/`Atomics`, ES modules, and standard built-ins) with a 64-bit NaN-boxed value representation, hidden-class shapes with inline caches, mark-and-sweep GC, `fearless_simd`-accelerated string kernels, and mimalloc v3 as the global allocator.
- **Ahead-of-time compilation:** Compiles SWC Next ASTs into optimized register bytecode (`.sjec`), and into native executables and object files with Cranelift. The default build generates no machine code at run time; the optional `jit` feature adds in-memory Cranelift compilation.

## Usage

```bash
# Run a JavaScript file in the bytecode VM
cargo run --release -p sje -- run script.js

# Run an ES module (.mjs is auto-detected, or pass --module)
cargo run --release -p sje -- run app.mjs

# Run a TypeScript module
cargo run --release -p sje -- run app.ts

# Evaluate inline JavaScript
cargo run --release -p sje -- -e "1 + 2 * 3"

# Compile ahead of time to .sjec bytecode and execute it
cargo run --release -p sje -- compile script.js -o script.sjec
cargo run --release -p sje -- run script.sjec

# Compile ahead of time to a native executable with Cranelift
cargo build --release -p sje -p sje_aot_launcher
./target/release/sje build script.js -o script
./script

# Emit only the native object file
./target/release/sje build script.js -o script.o
```

`sje run` treats `.ts` and `.mts` files as ES modules. SWC Next removes types without type checking.
Use explicit extensions when you import TypeScript files. `compile` and `build` only accept scripts.

Pass `--module` to run as an ES module and `--profile` to print compilation and execution timings.
`sje build` links the object file with the `sje_aot_launcher` static library through the system C compiler (`$CC` or `cc`). It looks for the library next to the `sje` binary; pass `--runtime-lib` to use another path. Pass `--target <triple>` to generate code for another `x86_64` or `aarch64` target; a target with another architecture than the host needs `--features cross-target`. Linking executables is not supported on Windows yet.
A binary built with `--features jit` also accepts `--engine=jit`, which compiles functions to machine code in memory before execution and runs the other functions in the VM.

## Limitations

SJE is an engine, not a Node.js-compatible runtime. The program that embeds SJE defines the host environment. SJE does not try to provide Node.js built-in modules, npm compatibility, or a full set of host Web APIs (`fetch`, DOM). The `sje` command provides only `console` and `queueMicrotask`; timers are not implemented yet.

SJE focuses on the ECMAScript language specification. Standard (TC39 stage 3) decorators work on classes, methods, getters, setters, public fields, and public `accessor` fields. Decorators on private elements are compile errors, and decorator metadata is not implemented yet. `Intl` localization is not implemented yet. `Temporal` supports only the ISO 8601 calendar and the time zones that need no time zone data: `UTC` (and its aliases), `Etc/GMT±N`, and UTC offsets such as `+05:30`.

`Function.prototype.toString` returns the source text of JavaScript functions and classes. A `.sjec` file and an executable from `sje build` keep the source text of the script for it. For functions in TypeScript modules, it returns the `[native code]` text, because the source differs from the code that runs.

## Testing

```bash
cargo test --workspace --all-features --locked
```

`--all-features` also runs the tests of the optional `jit` and `cross-target` features. The `sje build` tests link executables, so they need a C compiler.

## License

SJE is licensed under the Apache License, Version 2.0, as are [SWC](https://swc.rs/) and [SWC Next](https://github.com/swc-project/swc-next).

See the [LICENSE](LICENSE) file for more details.
