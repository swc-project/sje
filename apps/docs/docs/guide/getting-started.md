# Getting started

SJE is a JavaScript runtime built on [SWC Next](https://github.com/swc-project/swc-next).
Say SJE as one word: [sɯ.dʑe] in IPA (Korean: 스제), roughly "suh-jeh" in English with unrounded lips. Do not say "soo-jeh", and do not spell out the letters.
It runs JavaScript scripts and ES modules. Check [compatibility](./compatibility.md) before you try a script that uses Node.js or browser APIs.

## Build SJE

Install [Git](https://git-scm.com/downloads), [Rust with rustup](https://rustup.rs/), and a C compiler.
The repository pins the Rust toolchain. Run these commands in a terminal.

```sh
git clone https://github.com/swc-project/sje.git
cd sje
cargo build --release --locked -p sje
```

The examples use a POSIX shell. Add the release directory to your path for this session.

```sh
export PATH="$PWD/target/release:$PATH"
```

## Evaluate an expression

```sh
sje -e "1 + 2 * 3"
```

SJE prints `7`. In evaluation mode, SJE prints the result unless it is `undefined`.

## Run a script

Save this code as `hello.js`.

```js
const double = n => n * 2;
console.log(double(21));
```

Run the file from the directory where you saved it.

```sh
sje run hello.js
```

The script prints `42`. When you run a file, use `console.log` to print a value.
SJE does not print the last expression automatically.

Next, [compile the same script](./compilation.md) to bytecode or a native object file, or [run an ES module](./modules.md).
