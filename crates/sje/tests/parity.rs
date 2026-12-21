//! Run the same script in fresh processes, including a linked executable.
//! The CLI does not expose the GC threshold, so this binary also runs the two
//! eager GC modes. A separate process bounds hangs and preserves both streams.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode, Output},
    thread,
    time::{Duration, Instant},
};

use object::{Object, ObjectSymbol, SymbolKind};
use sje_compiler::compile_source;
use sje_runtime::Heap;
use sje_vm::Vm;

const SJE: &str = env!("CARGO_BIN_EXE_sje");

fn main() -> ExitCode {
    if let Some(mode) = env::var_os("SJE_PARITY_CHILD") {
        return eager(mode.to_str().unwrap());
    }
    if cfg!(any(target_vendor = "apple", target_os = "linux")) {
        if !cfg!(feature = "jit") {
            eprintln!("skipping JIT and eager GC JIT (enable the jit feature)");
        }
        executable();
    } else {
        eprintln!("skipping parity (linked executables require Linux or macOS)");
    }
    ExitCode::SUCCESS
}

fn eager(mode: &str) -> ExitCode {
    let source = fs::read_to_string("main.js").unwrap();
    let module = compile_source(&source, "main.js").unwrap();
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    heap.set_gc_threshold(1);
    let result = match mode {
        "vm" => vm.run(&mut heap),
        #[cfg(feature = "jit")]
        "jit" => {
            let module = vm.prepared().module();
            let engine = sje_aot::AotEngine::compile(module).unwrap();
            let eligible = |proto| sje_aot::codegen::is_native_eligible(module, proto);
            assert!(eligible(&module.functions[0]));
            assert_eq!(
                engine.compiled_count,
                module.functions.iter().filter(|f| eligible(f)).count()
            );
            engine.execute(&mut vm, &mut heap)
        }
        _ => panic!("unknown engine {mode}"),
    };
    if env::var_os("SJE_REQUIRE_GC").is_some() {
        assert!(heap.gc_collections > 0);
    }
    match result {
        Ok(_) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Builds the static library of `sje_aot_launcher` with the profile of the
/// `sje` binary, once per test process, and returns its path.
fn runtime_lib() -> PathBuf {
    let profile_dir = Path::new(SJE).parent().unwrap();
    let profile = match profile_dir.file_name().unwrap().to_str().unwrap() {
        "debug" => "dev",
        name => name,
    };
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let status = Command::new(cargo)
        .args([
            "build",
            "--locked",
            "-p",
            "sje_aot_launcher",
            "--profile",
            profile,
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .unwrap();
    assert!(status.success());
    let lib = profile_dir.join("libsje_aot_launcher.a");
    assert!(lib.is_file());
    lib
}

// Redirect to files so a full pipe cannot block the child before try_wait.
fn run(dir: &Path, command: &mut Command) -> Output {
    let stdout = dir.join("stdout");
    let stderr = dir.join("stderr");
    let mut child = command
        .current_dir(dir)
        .stdout(fs::File::create(&stdout).unwrap())
        .stderr(fs::File::create(&stderr).unwrap())
        .spawn()
        .unwrap_or_else(|e| panic!("{command:?}: {e}"));
    let start = Instant::now();
    let too_large = || {
        [&stdout, &stderr]
            .iter()
            .any(|file| fs::metadata(file).unwrap().len() > 8 * 1024 * 1024)
    };
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > Duration::from_secs(30) || too_large() {
            let _ = child.kill();
            child.wait().unwrap();
            panic!("time or output limit exceeded: {command:?}");
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert!(status.code().is_some(), "{command:?}: {status}");
    assert!(!too_large(), "output limit exceeded: {command:?}");
    Output {
        status,
        stdout: fs::read(stdout).unwrap(),
        stderr: fs::read(stderr).unwrap(),
    }
}

fn checked(dir: &Path, command: &mut Command) -> String {
    let output = run(dir, command);
    assert!(output.status.success(), "{command:?}: {output:?}");
    String::from_utf8(output.stdout).unwrap()
}

fn script(dir: &Path, file: &str, engine: &str) -> Output {
    let mut output = run(
        dir,
        Command::new(SJE).args(["run", file, &format!("--engine={engine}"), "--profile"]),
    );
    // The CLI emits a profile only after a successful run. Keep all other
    // stderr, including console.error output, for the comparison.
    if output.status.success() {
        let stderr = std::str::from_utf8(&output.stderr).unwrap();
        let frontend = if file.ends_with(".sjec") {
            "load"
        } else {
            "compile"
        };
        let profile = stderr.lines().next_back().unwrap();
        assert!(profile.starts_with(&format!("[sje profile/{engine}] {frontend}:")));
        if engine == "jit" {
            let (_, counts) = profile.split_once('(').unwrap();
            let (compiled, _) = counts.split_once('/').unwrap();
            assert!(compiled.parse::<usize>().unwrap() > 0);
        }
        output.stderr.truncate(stderr.len() - profile.len() - 1);
    }
    output
}

// An uncaught object currently includes its heap slot, which changes under
// eager GC. Normalize only that number. The fixture logs the name and message.
fn normalize(mut output: Output) -> Output {
    if let Some(slot) = output
        .stderr
        .strip_prefix(b"Uncaught JsValue::Object(ObjId(")
        .and_then(|rest| rest.strip_suffix(b"))\n"))
        && !slot.is_empty()
        && slot.iter().all(u8::is_ascii_digit)
    {
        output.stderr = b"Uncaught JsValue::Object(ObjId(_))\n".to_vec();
    }
    output
}

fn compare(lib: &Path, name: &str, source: &str, stdout: &str, error: Option<&str>) {
    eprintln!("parity: {name}");
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"));
    fs::create_dir_all(root).unwrap();
    let dir = root.join(format!("parity-{}-{name}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.js"), source).unwrap();
    let vm = script(&dir, "main.js", "vm");
    assert_eq!(vm.status.code(), Some(i32::from(error.is_some())), "{vm:?}");
    assert_eq!(vm.stdout, stdout.as_bytes());
    if let Some(prefix) = error {
        assert!(vm.stderr.starts_with(prefix.as_bytes()), "{vm:?}");
    } else {
        assert!(vm.stderr.is_empty(), "{vm:?}");
    }

    let check_eager = |engine: &str| {
        let mut child = Command::new(env::current_exe().unwrap());
        child.env("SJE_PARITY_CHILD", engine);
        if name == "roots" {
            child.env("SJE_REQUIRE_GC", "1");
        }
        assert_eq!(
            normalize(run(&dir, &mut child)),
            normalize(vm.clone()),
            "eager GC {engine}"
        );
    };
    check_eager("vm");
    #[cfg(feature = "jit")]
    check_eager("jit");

    checked(
        &dir,
        Command::new(SJE).args(["compile", "main.js", "-o", "main.sjec"]),
    );
    #[cfg(feature = "jit")]
    assert_eq!(script(&dir, "main.js", "jit"), vm, "JIT");

    checked(
        &dir,
        Command::new(SJE)
            .args(["build", "main.js", "-o", "main", "--runtime-lib"])
            .arg(lib),
    );
    // The bytecode and executable must run without access to the source.
    fs::remove_file(dir.join("main.js")).unwrap();
    assert_eq!(script(&dir, "main.sjec", "vm"), vm, "serialized VM");

    // The linker removes unused code. A VM-only executable has no native entry.
    // Read the symbol table directly. A full debug symbol listing can exceed
    // the output limit that protects the script runner.
    let binary = fs::read(dir.join("main")).unwrap();
    let file = object::File::parse(binary.as_slice()).unwrap();
    assert!(file.symbols().any(|symbol| {
        symbol.is_global()
            && symbol.is_definition()
            && symbol.kind() == SymbolKind::Text
            && matches!(symbol.name(), Ok("sje_fn_0" | "_sje_fn_0"))
    }));
    assert_eq!(
        run(&dir, &mut Command::new(dir.join("main"))),
        vm,
        "linked AOT"
    );

    fs::remove_dir_all(dir).unwrap();
}

fn executable() {
    let lib = runtime_lib();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("build-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let source = "console.log(42)";
    fs::write(dir.join("prog"), source).unwrap();
    checked(
        &dir,
        Command::new(SJE)
            .args(["build", "prog", "--runtime-lib"])
            .arg(&lib),
    );
    assert_eq!(fs::read_to_string(dir.join("prog")).unwrap(), source);
    assert_eq!(
        checked(&dir, &mut Command::new(dir.join("prog.out"))),
        "42\n"
    );
    fs::remove_dir_all(dir).unwrap();

    let check = |name, source, stdout| compare(&lib, name, source, stdout, None);

    check(
        "numbers",
        "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nconsole.log(fib(20));",
        "6765\n",
    );

    check(
        "objects",
        "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function (o) { return new Point(this.x + o.x, this.y + o.y); };\nconsole.log(JSON.stringify(new Point(1, 2).add(new Point(3, 4))));",
        "{\"x\":4,\"y\":6}\n",
    );

    check(
        "fused_object_literals",
        "function run(n) { const list = []; for (let i = 0; i < n; i++) list.push({ id: i, name: 'item' + i, score: i % 97 }); const o1 = { a: n }; const o2 = { a: n, b: list[n - 1].name }; const o4 = { a: 1, b: 2, c: 3, d: list[n - 1].score }; return [JSON.stringify(o1), JSON.stringify(o2), JSON.stringify(o4)].join('|'); }\nconsole.log(run(50));",
        "{\"a\":50}|{\"a\":50,\"b\":\"item49\"}|{\"a\":1,\"b\":2,\"c\":3,\"d\":49}\n",
    );

    check(
        "method_and_push",
        "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function (o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction run() { let p = new Point(0, 0); const step = new Point(2, 3); const parts = []; for (let i = 0; i < 10; i++) { p = p.add(step); parts.push('p-' + i); } const extra = [1]; extra.tag = 7; extra.push(2); const text = parts.join(','); return [p.x, p.y, extra.length, extra.tag, text.indexOf('p-9')].join(','); }\nconsole.log(run());",
        "20,30,2,7,36\n",
    );

    check(
        "sloppy_this",
        "function self() { return this; }\nfunction Box() { this.v = 1; }\nconst o = { m: self };\nconst lexical = function () { return () => this; };\nlet n = 0;\nfor (let i = 0; i < 3; i++) { if (self() === globalThis) n++; }\nconsole.log(n, o.m() === o, self.call(null) === globalThis, lexical()() === globalThis, new Box().v, (function () { 'use strict'; return this; })());",
        "3 true true true 1 undefined\n",
    );

    check(
        "sloppy_this_primitive",
        "const h = { churn() { const a = []; for (let i = 0; i < 64; i++) a.push({ i }); return a.length; } };\nfunction m() { h.churn(); return this.toFixed(1) + (this instanceof Number); }\nNumber.prototype.m = m;\nlet s = '';\nfor (let i = 0; i < 3; i++) s += i.m() + ' ';\nconsole.log(s + (function () { return this.length; }).call('ab'));",
        "0.0true 1.0true 2.0true 2\n",
    );

    check(
        "closures",
        "const add = (a) => (b) => a + b;\nconsole.log([1, 2, 3].map(add(10)).join(','));",
        "11,12,13\n",
    );

    check(
        "default_parameters",
        "function f(a, b = 23) { return b; }\nfunction g(a, b = 23) { return () => b; }\nconsole.log(f(1), g(1)(), g(1, 2)());",
        "23 23 2\n",
    );

    check(
        "binary_operand_write",
        "function f(a, b = 0) { return a + a++; }\nfunction g(a) { let n = 1; return [a * (a += 2), n + (n = 5)]; }\nconsole.log(f(1), g(1).join());",
        "2 3,6\n",
    );

    check(
        "compound_assignment_operand_write",
        "function f(a, b = 0) { return a += (a = 2); }\nfunction g() { let n = 1; n *= (n = 5); return n; }\nconsole.log(f(1), g());",
        "3 5\n",
    );

    check(
        "method_receiver_operand_write",
        "function f(a, b = 0) { return a.concat(a = [2]).join(); }\nconsole.log(f([1]));",
        "1,2\n",
    );

    check(
        "computed_member_operand_write",
        "function f(a, b = 0) { return a[(a = [9], 0)]; }\nfunction g(a, b = 0) { var o = a; a[(a = {}, \"k\")] = 5; return o.k; }\nconsole.log(f([1]), g({}));",
        "1 5\n",
    );

    check(
        "destructuring_member_target_order",
        "function f(a, b = 0) { let i = 0, c = a; [a[i++] = (a = {}, i)] = []; ({ x: c[i++] = i } = {}); return c.join(); }\nconsole.log(f([]));",
        "1,2\n",
    );

    check(
        "with_shadows_register_local",
        "function f(a, b = 0) { if (a) { with ({ a: 2 }) { return a + 0; } } }\nconsole.log(f(1));",
        "2\n",
    );

    check(
        "upvalue_closures",
        "function counter() { let n = 0; return function () { n += 1; return n; }; }\nconst next = counter();\nlet last = 0;\nfor (let i = 0; i < 50; i++) last = next();\nconsole.log(last);",
        "50\n",
    );

    check(
        "microtasks",
        "Promise.resolve(1).then((v) => console.log('then', v));\nconsole.log('sync');",
        "sync\nthen 1\n",
    );

    check(
        "eval",
        "console.log(eval('1 + 2') + new Function('a', 'return a * 2')(4));",
        "11\n",
    );

    check(
        "eval_this",
        "const o = { m() { return eval('this'); } };\nfunction strict() { 'use strict'; return eval('this'); }\nconsole.log(o.m() === o, strict());",
        "true undefined\n",
    );

    check(
        "roots",
        "const root = { item: { value: 'kept' } };\nconst alias = root.item;\nfor (let i = 0; i < 8; i++) { root.tmp = { i }; }\nalias.value += '!';\nconsole.log(root.item.value, root.tmp.i, root.item === alias);",
        "kept! 7 true\n",
    );

    check(
        "mutation",
        "function update(row) { console.log('before', row.n); return ++row.n; }\nconst row = { n: 4 };\nconsole.log('result', update(row));\nconsole.log('after', row.n);",
        "before 4\nresult 5\nafter 5\n",
    );

    check(
        "overflow",
        "function add(n) { return n + 1; }\nconsole.log(add(2147483647), add('a'));",
        "2147483648 a1\n",
    );

    check(
        "finally",
        "function f() { try { throw new RangeError('bad'); } catch (e) { console.log(e.name); return 7; } finally { console.log('finally'); } }\nconsole.log(f());",
        "RangeError\nfinally\n7\n",
    );

    check(
        "await",
        "async function f() { const a = { x: 1 }; await 0; console.log('resume', a.x); }\nf();\nconsole.log('start');",
        "start\nresume 1\n",
    );

    compare(
        &lib,
        "throw",
        "function fail() { try { throw new Error('boom'); } catch (e) { console.log(e.name, e.message); throw e; } }\nconsole.log('before');\nfail();",
        "before\nError boom\n",
        Some("Uncaught "),
    );

    compare(
        &lib,
        "type_error",
        "function read(obj) { return obj.x; }\nconsole.error('reading');\nread(null);",
        "",
        Some("reading\nTypeError:"),
    );

    dynamic_imports(&lib);
}

// A linked executable resolves relative dynamic imports from its script.
fn dynamic_imports(lib: &Path) {
    let root =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dynamic-{}", std::process::id()));
    let app = root.join("app");
    fs::create_dir_all(&app).unwrap();
    fs::write(app.join("dep.mjs"), "export const x = 42;").unwrap();
    fs::write(
        app.join("main.js"),
        "import('./dep.mjs').then(m => console.log(m.x));",
    )
    .unwrap();
    checked(
        &root,
        Command::new(SJE)
            .args(["build", "app/main.js", "-o", "app/main", "--runtime-lib"])
            .arg(lib),
    );
    assert_eq!(
        checked(&root, &mut Command::new(root.join("app/main"))),
        "42\n"
    );
    assert_eq!(checked(&app, &mut Command::new(app.join("main"))), "42\n");

    fs::write(root.join("dep.mjs"), "export const x = 7;").unwrap();
    assert_eq!(
        checked(&root, &mut Command::new(root.join("app/main"))),
        "42\n"
    );
    fs::remove_dir_all(root).unwrap();
}
