# Bundled library compatibility

Run the same browser bundle in Node.js and the SJE bytecode VM. Each case
prints one JSON value. The runner checks the Node result against the fixture,
then compares stdout, stderr and the exit code. It sets `TZ=UTC` and limits
each process to 15 seconds and 64 KiB per output stream.

From the repository root, use Node.js 26.15.1 and npm as in CI.

```sh
cargo build --locked -p sje
npm ci --prefix tests/compat --ignore-scripts --no-audit --no-fund
node tests/compat/run.mjs target/debug/sje
```

Only `pass` means the two engines agree. A `known` case must reproduce the
recorded runtime error. An `unsupported` case must reproduce the recorded
compiler diagnostic. Both still run on every invocation. Any other outcome,
including a timeout, crash, or unexpected pass, fails the suite. When SJE
starts to match Node, remove the corresponding exception in `run.mjs`.

The fixtures cover Zod validation, Effect generators, functions, schemas and
Either, Immer updates, Lodash array and collection helpers, date-fns calendar
arithmetic, RxJS subscriptions and Prettier standalone formatting. They test
specific operations, not whole packages. Use synchronous work or promise
jobs without timers, network access, Node built-ins or locale-dependent data.

The lockfile pins npm packages and records their licenses. RxJS uses
Apache-2.0. The other six libraries use MIT. See the installed packages for
their license files and third-party notices. esbuild preserves legal comments
in temporary bundles. The runner removes the bundles after the run. Do not
commit or publish them.
