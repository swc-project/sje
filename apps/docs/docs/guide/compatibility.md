# Compatibility

SJE targets synchronous ECMAScript. Start with a self-contained script that uses functions, objects, arrays, and arithmetic.

## Language features

SJE does not yet implement the following features.

- Async functions and `await`
- Generators and `yield`
- Regular expressions and `RegExp`
- ES modules with `import` or `export`
- `Proxy`

Both execution engines use the same JavaScript frontend. Switching engines cannot add support for missing language features.

## Host APIs

SJE provides `console.log` for script output. It does not provide a browser or Node.js environment.
For example, a script that reads from `document`, calls `fetch`, or loads `node:fs` needs a different host.

If a script fails, first [evaluate a small expression](./getting-started.md#evaluate-an-expression).
Then isolate the failing code in a single file and try [both execution engines](./compilation.md#choose-an-execution-engine).
