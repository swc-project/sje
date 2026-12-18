# CLI reference

[Build SJE](./guide/getting-started.md#build-sje) to use the `sje` command.

## run

```sh
sje run <file.js|file.mjs|file.sjec> [--module] [--engine=auto|aot|vm] [--profile]
```

Run a script, an ES module, or a compiled bytecode file. SJE treats files with the `.sjec` extension as bytecode.
It runs files with the `.mjs` extension, and other files with `--module`, as [ES modules](./guide/modules.md). It reads other files as scripts.
You can omit `run` and pass the file path directly.

## eval

```sh
sje eval <code> [--module] [--engine=auto|aot|vm] [--profile]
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
sje build <file.js> -o <out.o> [--profile]
```

Emit a [native object file](./guide/compilation.md#emit-a-native-object-file) with Cranelift. The input must be a script, not an ES module.
If you omit `-o`, SJE replaces the input extension with `.o`.

## Options

| Option | Effect |
| --- | --- |
| `--engine=auto` | Use AOT compilation with VM fallback. This is the default. |
| `--engine=aot`, `--aot` | Select the AOT engine. It currently uses the same fallback as `auto`. |
| `--engine=vm`, `--vm` | Execute bytecode in the VM without native code generation. |
| `--module` | Run the file or the inline code as an ES module. ES modules always run in the VM. |
| `-o`, `--out` | Set the output path for `compile` or `build`. |
| `--profile` | Write timing data to standard error. |
| `-h`, `--help` | Print command usage. |
| `-v`, `--version` | Print the SJE version. |
