# Modules

SJE runs files with the `.mjs` extension as ES modules. To run a file with a different extension as a module, add `--module`.

## Run a module

Save this code as `math.mjs`.

```js
export const double = n => n * 2;
```

Save this code as `main.mjs` in the same directory.

```js
import { double } from './math.mjs';

console.log(double(21));
```

Run the entry module.

```sh
sje run main.mjs
```

The module prints `42`. If you save the entry file as `main.js`, use `sje run main.js --module`.
Without `--module`, SJE reads a `.js` file as a script and reports a `SyntaxError` for `import`.

Modules can use top-level `await` and `import.meta.url`. Scripts and modules can load modules with dynamic `import()`.

## Resolve module specifiers

SJE resolves a specifier that starts with `./` or `../` relative to the importing module.
If the exact file does not exist, SJE tries the `.js`, `.mjs`, and `.json` extensions in that order.
SJE also accepts a file system path, such as an absolute path.

SJE does not resolve package names or `node:` specifiers. For example, `import fs from 'node:fs'` fails.

SJE loads each module once and shares it between importers. Imported bindings are live, and circular imports are supported.

## Import JSON

Import a JSON file with the `type: 'json'` attribute. The default export contains the parsed value.

```js
import config from './config.json' with { type: 'json' };

console.log(config.name);
```

## Limitations

The VM runs all modules. SJE ignores `--engine` for a module and does not compile it to native code.
The `compile` and `build` commands accept only scripts.

When you evaluate code with `sje -e <code> --module`, SJE does not print the result.
