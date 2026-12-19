# CLI reference

[Build SJE](./guide/getting-started.md#build-sje) to use the `sje` command.

## run

```sh
sje run <file.js|file.mjs|file.ts|file.mts|file.sjec> [--module] [--engine=vm|jit] [--profile]
```

Run a script, an ES module, or a compiled bytecode file. SJE treats files with the `.sjec` extension as bytecode.
SJE runs `.mjs`, `.ts`, and `.mts` files as [ES modules](./guide/modules.md). For other source files, use `--module` to select module mode.
See [Run TypeScript](./guide/modules.md#run-typescript) for the supported syntax.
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
sje compile <file.js|file.ts|file.mts> [-o <out.sjec>] [--profile]
```

Write register bytecode to a file without executing it. The input can be a JavaScript script or a TypeScript module.
If you omit `-o`, SJE replaces `.ts` or `.mts` with `.sjec`. For JavaScript, SJE appends `c` to the input path, so `hello.js` becomes `hello.jsc`.
Use the `.sjec` extension for files you pass to `run`.

## build

```sh
sje build <file.js> [-o <out>] [--emit=exe|obj] [--target <triple>] [--runtime-lib <path>] [--linker <cmd>] [--profile]
```

Compile a script ahead of time to a [native executable or object file](./guide/compilation.md#build-a-native-executable) with Cranelift. The input must be a script, not an ES module.
By default, SJE links an executable. It writes an object file instead when you pass `--emit=obj` or when the output path ends with `.o` or `.obj`.
If you omit `-o`, SJE removes the input extension for an executable, and replaces it with `.o` for an object file.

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
| `--profile` | Write timing data to standard error. |
| `-h`, `--help` | Print command usage. |
| `-v`, `--version` | Print the SJE version. |
