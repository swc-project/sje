# CLI reference

[Build SJE](./guide/getting-started.md#build-sje) to use the `sje` command.

## run

```sh
sje run <file.js|file.mjs|file.sjec> [--module] [--engine=vm|jit] [--profile]
```

Run a script, an ES module, or a compiled bytecode file. SJE treats files with the `.sjec` extension as bytecode.
It runs files with the `.mjs` extension, and other files with `--module`, as [ES modules](./guide/modules.md). It reads other files as scripts.
You can omit `run` and pass the file path directly.

## eval

```sh
sje eval <code> [--module] [--engine=vm|jit] [--profile]
```

Evaluate inline JavaScript and print the result unless it is `undefined`.
With `--module`, SJE evaluates the code as an ES module and does not print the result.
The aliases are `-e` and `--eval`. Quote the code so your shell passes it as a single argument.

## compile

```sh
sje compile <file.js> -o <out.sjec> [--profile]
```

Write register bytecode to a file without executing it. The input must be a script, not an ES module.
Specify the `.sjec` suffix explicitly. If you omit `-o`, SJE appends `c` to the input path, so `hello.js` becomes `hello.jsc`.
Rename that file to `hello.sjec` before you pass it to `run`.

## build

```sh
sje build <file.js> [-o <out>] [--emit=exe|obj] [--target <triple>] [--runtime-lib <path>] [--linker <cmd>] [--profile]
```

Compile a script ahead of time to a [native executable or object file](./guide/compilation.md#build-a-native-executable) with Cranelift. The input must be a script, not an ES module.
By default, SJE links an executable. It writes an object file instead when you pass `--emit=obj` or when the output path ends with `.o` or `.obj`.
If you omit `-o`, SJE removes the input extension for an executable, and replaces it with `.o` for an object file.

## Diagnostics

SJE reports one-based lines and UTF-16 columns. An error's `stack` property shows where the program created it. An uncaught exception also prints JavaScript frames, up to 64 per stack.

By default, `compile` and `build` include source filenames and positions in the output. Use `--strip-debug` to omit this information before you distribute a file. Stack traces still show function names. The compiler writes version 2 of `.sjec` with positions and version 1 without them. SJE reads both versions.

## Options

| Option | Effect |
| --- | --- |
| `--engine=vm`, `--vm` | Execute bytecode in the VM. This is the default. |
| `--engine=jit`, `--jit` | Compile functions to machine code in memory before execution, and run the other functions in the VM. Only a binary built with the `jit` feature accepts it. |
| `--module` | Run the file or the inline code as an ES module. ES modules always run in the VM. |
| `-o`, `--out` | Set the output path for `compile` or `build`. |
| `--emit=exe`, `--emit=obj` | Select the output of `build`: a linked executable or a native object file. |
| `--target <triple>` | Generate code for another target of `build`, for example `aarch64-unknown-linux-gnu`. SJE supports `x86_64` and `aarch64` targets. A target with another architecture than the build machine needs a binary built with the `cross-target` feature. |
| `--runtime-lib <path>` | Set the path of the `sje_aot_launcher` static library that `build` links. The default is the `SJE_RUNTIME_LIB` environment variable, or the library next to the `sje` binary. |
| `--linker <cmd>` | Set the C compiler driver that `build` uses to link. SJE splits the value at whitespace, so it can include arguments. The default is the `CC` environment variable, or `cc`. |
| `--strip-debug` | Omit source filenames and positions from the output of `compile` or `build`. |
| `--profile` | Write timing data to standard error. |
| `-h`, `--help` | Print command usage. |
| `-v`, `--version` | Print the SJE version. |
