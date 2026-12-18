# Compatibility

SJE targets the ECMAScript language specification. It does not provide a browser or Node.js environment.

## Language features

SJE supports the core language, including the following features.

- Classes, private fields, BigInt, symbols, and property descriptors
- Iterators, generators, and iterator helpers
- Promises, async functions, and `await`
- Regular expressions with `RegExp`
- `Proxy`, `Reflect`, `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry`
- `ArrayBuffer`, `SharedArrayBuffer`, typed arrays, `DataView`, and `Atomics`
- [ES modules](./modules.md) with `import`, `export`, dynamic `import()`, and `import.meta`
- Standard built-ins such as `Date`, `Math`, `JSON`, `Map`, `Set`, and `Error`

Both execution engines use the same JavaScript frontend. Switching engines cannot add support for missing language features.

## Host APIs

SJE provides `console` and `queueMicrotask`. The `console` object has the `log`, `info`, `warn`, `error`, `assert`, `time`, and `timeEnd` methods.

SJE does not yet provide the following APIs.

- Timers such as `setTimeout` and `setInterval`
- Web APIs such as `fetch` and the DOM
- Node.js globals such as `process` and `require`, and built-in modules such as `node:fs`
- `Intl` localization

For example, a script that reads from `document`, calls `fetch`, or loads `node:fs` needs a different host.

If a script fails, first [evaluate a small expression](./getting-started.md#evaluate-an-expression).
Then isolate the failing code in a single file and try [both execution engines](./compilation.md#choose-an-execution-engine).
