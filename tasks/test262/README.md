# Test262

Runs the [Test262](https://github.com/tc39/test262) conformance suite against
the SJE bytecode VM and reports the pass rate. Run commands from the workspace
root.

```sh
git submodule update --init --depth 1 tasks/test262/test262
cargo run --release -p test262
```

Pass paths relative to the `test` directory of Test262 to run only some tests,
for example `built-ins/Array language/statements/class`. The default paths are
`annexB`, `built-ins`, and `language`. Pass `--verbose` to print the reason of
each failure, and `--help` for the other options.

The runner starts a new process for each test, so a crash or an infinite loop
affects only that test. A test passes when it passes in each mode that its
flags select: non-strict and strict mode by default. The pass rate counts the
tests that ran: the runner skips tests that need a host capability that it
does not provide (`IsHTMLDDA`, `$262.gc`, and agents that cannot block).
`$262` has `global`, `evalScript`, and `detachArrayBuffer`, but no
`createRealm` or `agent`, so tests that use them fail.

The `tasks/test262/test262` submodule selects the Test262 revision. The
[Test262 workflow](../../.github/workflows/test262.yml) runs the suite for
each push to `main` and for each pull request that changes the engine. The
job summary shows the pass rate, and the `test262` artifact contains the
summary and the result of each test that does not pass.
