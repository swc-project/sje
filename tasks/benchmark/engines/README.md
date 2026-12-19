# Engine comparison

Compares SJE with [QuickJS-ng](https://github.com/quickjs-ng/quickjs),
[Hermes](https://github.com/facebook/hermes), [Boa](https://github.com/boa-dev/boa),
and [V8](https://v8.dev/) with `--jitless`. None of these engines generates
machine code at run time. The script measures, for each engine:

- **Binary size:** the size of the files that the command-line program needs,
  without symbols. For V8, this includes the snapshot and the ICU data. For the
  SJE AOT engine, it is the executable that `sje build` makes from an empty
  script.
- **Startup time and memory:** the wall time and the peak resident memory of a
  process that runs an empty script.
- **Run time and peak memory:** the wall time and the peak resident memory of
  a process that runs each script in [fixtures](fixtures).

SJE has three rows: the VM with source code, the VM with precompiled `.sjec`
bytecode, and a native executable from `sje build`. Hermes has two rows: source
code, and bytecode from `hermesc` that `hvm` runs. The script checks that each
engine prints the same result as most of the other engines.

Run commands from the workspace root. `install-engines.sh` downloads fixed
versions of the other engines and supports only Linux x86_64.

```sh
cargo build --release -p sje -p sje_aot_launcher
tasks/benchmark/engines/install-engines.sh target/engines
python3 tasks/benchmark/engines/compare.py --sje target/release/sje --engines target/engines/engines.json
```

Pass `--only <engine>...` or `--benchmarks <name>...` to measure fewer engines or
fixtures, and `--help` for the other options.

The sizes are of command-line programs, not of the libraries that a host
program embeds. The Hermes release on GitHub is from 2024 and is older than the
other engines. The [Engine Comparison workflow](../../../.github/workflows/engine-comparison.yml)
runs the comparison every week, by manual dispatch, and for pull requests that
change this directory. The job summary shows the report, and the
`engine-comparison` artifact contains the report and the measurements in JSON.
