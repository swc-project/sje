# CLI reference

[Build SJE](./guide/getting-started.md#build-sje) to use the `sje` command.

## run

```sh
sje run <file.js|file.sjec> [--engine=auto|aot|vm] [--profile]
```

Run a script or load a compiled module. SJE treats files with the `.sjec` extension as bytecode and reads other files as JavaScript source.
You can omit `run` and pass the file path directly.

## eval

```sh
sje eval <code> [--engine=auto|aot|vm] [--profile]
```

Evaluate inline JavaScript and print the result unless it is `undefined`.
The aliases are `-e` and `--eval`. Quote the code so your shell passes it as a single argument.

## compile

```sh
sje compile <file.js> -o <out.sjec> [--profile]
```

Write register bytecode to a file without executing it.
Specify the `.sjec` suffix explicitly. If you omit `-o`, SJE appends `c` to the input path, so `hello.js` becomes `hello.jsc`.
Rename that file to `hello.sjec` before you pass it to `run`.

## build

```sh
sje build <file.js> -o <out.o> [--profile]
```

Emit a [native object file](./guide/compilation.md#emit-a-native-object-file) with Cranelift.
If you omit `-o`, SJE replaces the input extension with `.o`.

## Options

| Option | Effect |
| --- | --- |
| `--engine=auto` | Use AOT compilation with VM fallback. This is the default. |
| `--engine=aot`, `--aot` | Select the AOT engine. It currently uses the same fallback as `auto`. |
| `--engine=vm`, `--vm` | Execute bytecode in the VM without native code generation. |
| `-o`, `--out` | Set the output path for `compile` or `build`. |
| `--profile` | Write timing data to standard error. |
| `-h`, `--help` | Print command usage. |
| `-v`, `--version` | Print the SJE version. |
