# Compilation

SJE uses SWC Next to parse JavaScript and compiles the syntax tree to register bytecode.
The virtual machine (VM) can execute this bytecode directly.
The ahead-of-time (AOT) compiler uses Cranelift to translate functions into native machine code.

The examples use [hello.js](./getting-started.md#run-a-script).

## Choose an execution engine

By default, SJE executes the bytecode in the VM. It generates no machine code at run time.

A binary built with the `jit` feature can also compile functions to native code in memory before execution.
The VM handles functions that Cranelift does not support.

```sh
cargo build --release -p sje --features jit
sje run hello.js --engine=jit
```

The VM runs all [ES modules](./modules.md). SJE ignores `--engine` for a module.

## Save and run bytecode

Use `compile` to save the bytecode of a script. Use the `.sjec` extension so that `run` recognizes the file as bytecode.

```sh
sje compile hello.js -o hello.sjec
sje run hello.sjec
```

The second command loads the bytecode and prints `42`. It skips parsing and bytecode generation.
You can still choose which engine executes the file.

## Compare execution stages

Add `--profile` to send timing data to standard error.
Compare these runs to see how much time SJE spends compiling source, loading bytecode, and generating native code.

```sh
sje run hello.js --profile
sje run hello.sjec --profile
sje run hello.sjec --engine=jit --profile
```

Look for `compile` when you run source and `load` when you run bytecode.
With `--engine=jit`, the profile also reports `codegen` time and the number of functions compiled to native code.
For an ES module, the profile reports only `compile` and `exec` time.

## Build a native executable

`build` compiles a script ahead of time and links it into an executable.
Build the `sje_aot_launcher` static library with the same profile as `sje`, because `build` links it into the executable.
Linking also needs a C compiler. Windows is not supported yet.

```sh
cargo build --release --locked -p sje -p sje_aot_launcher
sje build hello.js -o hello
./hello
```

The executable prints `42`. It contains native code for the functions that Cranelift supports, the bytecode for the VM, and the SJE runtime.
It does not generate machine code at run time.

To write only the object file, use the `.o` extension or `--emit=obj`. You can inspect it with tools such as `llvm-objdump -d hello.o`.

```sh
sje build hello.js -o hello.o
```
