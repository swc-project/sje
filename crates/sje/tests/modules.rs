//! Module resolution through the CLI filesystem loader.

use std::{fs, path::Path, process::Command};

fn run_module(dir: &Path, source: &str) -> String {
    run_entry(dir, "main.mjs", source)
}

fn run_entry(dir: &Path, filename: &str, source: &str) -> String {
    fs::write(dir.join(filename), source).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sje"))
        .current_dir(dir)
        .args(["run", filename])
        .output()
        .unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn typescript() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("typescript");
    fs::create_dir_all(&dir).unwrap();
    let out = run_entry(&dir, "main.ts", "console.log(this === undefined)");
    assert_eq!(out, "true\n");

    let out = run_entry(
        &dir,
        "main.mts",
        "import type { Id } from './absent.ts'; console.log(42 as Id)",
    );
    assert_eq!(out, "42\n");

    fs::write(
        dir.join("math.ts"),
        "export const twice = (x: number) => x * 2",
    )
    .unwrap();
    let out = run_entry(
        &dir,
        "main.mts",
        "import { twice } from './math.ts'; console.log(twice(21))",
    );
    assert_eq!(out, "42\n");

    fs::write(
        dir.join("options.mts"),
        "export default { port: 3000 } satisfies { port: number }",
    )
    .unwrap();
    let out = run_module(
        &dir,
        "import options from './options.mts'; console.log(options.port)",
    );
    assert_eq!(out, "3000\n");

    let out = run_entry(
        &dir,
        "main.ts",
        "function dec(c: any, ctx: any) { console.log(ctx.kind, ctx.name); return c; } @dec class A { @dec m() {} }",
    );
    assert_eq!(out, "method m\nclass A\n");

    let out = run_entry(
        &dir,
        "main.mjs",
        "function dec(c, ctx) { console.log(ctx.kind, ctx.name); return c; } @dec class A { @dec static f = 1; }",
    );
    assert_eq!(out, "field f\nclass A\n");

    let out = run_entry(
        &dir,
        "main.ts",
        "function dec(v: any, ctx: any) { console.log(ctx.kind, ctx.name); return v; } class A { @dec accessor y = 2; } console.log(new A().y);",
    );
    assert_eq!(out, "accessor y\n2\n");

    let source = "const x: number = 1";
    assert!(sje_compiler::compile_module_source(source, "main.js").is_err());
    assert!(sje_compiler::compile_module_source("const x: = 1", "main.ts").is_err());
}

#[test]
fn extensionless_imports() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("extensionless");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("math.mjs"), "export default 'mjs';").unwrap();
    fs::write(dir.join("math.js"), "export default 'js';").unwrap();

    let out = run_module(
        &dir,
        "import './math.mjs'; import x from './math'; console.log(x);",
    );
    assert_eq!(out, "js\n");

    let out = run_module(&dir, "import x from './math'; console.log(x);");
    assert_eq!(out, "js\n");

    fs::remove_file(dir.join("math.js")).unwrap();
    let out = run_module(
        &dir,
        "import * as a from './math.mjs'; import * as b from './math'; console.log(a === b);",
    );
    assert_eq!(out, "true\n");

    fs::write(dir.join("math"), "export default 'exact';").unwrap();
    let out = run_module(
        &dir,
        "import './math.mjs'; import x from './math'; console.log(x);",
    );
    assert_eq!(out, "exact\n");
}

#[test]
fn extensionless_directory() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("extensionless_directory");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("utils")).unwrap();
    fs::write(dir.join("utils/index.js"), "export default 'index';").unwrap();
    fs::write(dir.join("utils.mjs"), "export default 'mjs';").unwrap();
    let out = run_module(&dir, "import x from './utils'; console.log(x);");
    assert_eq!(out, "mjs\n");

    fs::write(dir.join("utils.js"), "export default 'js';").unwrap();
    let out = run_module(&dir, "import x from './utils'; console.log(x);");
    assert_eq!(out, "js\n");

    fs::remove_file(dir.join("utils.js")).unwrap();
    fs::remove_file(dir.join("utils.mjs")).unwrap();
    fs::write(dir.join("utils.json"), "\"json\"").unwrap();
    let out = run_module(
        &dir,
        "import x from './utils' with { type: 'json' }; console.log(x);",
    );
    assert_eq!(out, "json\n");

    fs::remove_file(dir.join("utils.json")).unwrap();
    fs::write(dir.join("main.mjs"), "import './utils';").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sje"))
        .current_dir(&dir)
        .args(["run", "main.mjs"])
        .output()
        .unwrap();
    assert!(!output.status.success());
}

#[test]
fn memory_only_imports() {
    use sje_compiler::compile_module_source;
    use sje_runtime::Heap;
    use sje_vm::{MemoryLoader, Vm};

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("memory_only");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("disk.js"), "export default 42;").unwrap();
    let entry = dir.join("main.mjs");
    let name = entry.to_str().unwrap();
    let src = "import n from './disk.js'; console.log(n);";
    assert_eq!(run_module(&dir, src), "42\n");

    let mut heap = Heap::new();
    let module = compile_module_source(src, name).unwrap();
    let mut vm = Vm::with_module_loader(module, &mut heap, MemoryLoader::default());
    assert!(vm.run_module(&mut heap, name).is_err());

    let mut heap = Heap::new();
    heap.enable_output_capture();
    let src = "import('./disk.js').then(m => console.log(m.default), e => console.log(e.name));";
    let module = compile_module_source(src, name).unwrap();
    let mut vm = Vm::with_module_loader(module, &mut heap, MemoryLoader::default());
    vm.run_module(&mut heap, name).unwrap();
    assert_eq!(heap.captured_output(), ["Error"]);
}

#[test]
fn module_artifacts() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("module_artifacts");
    fs::create_dir_all(&dir).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_sje"))
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap()
    };
    let reject = |args: &[&str]| {
        let output = run(args);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("module"));
    };

    let source = "console.log(this === undefined);";
    fs::write(dir.join("input.js"), source).unwrap();
    assert_eq!(run_module(&dir, source), "true\n");

    reject(&["compile", "--module", "input.js", "-o", "out.sjec"]);
    reject(&["compile", "main.mjs", "-o", "out.sjec"]);
    reject(&["build", "--module", "input.js", "-o", "out"]);
    reject(&["build", "main.mjs", "-o", "out"]);
    reject(&["compile", "main.ts"]);
    reject(&["build", "main.mts"]);

    assert!(
        run(&["compile", "input.js", "-o", "script.sjec"])
            .status
            .success()
    );
    reject(&["run", "--module", "script.sjec"]);
    assert_eq!(run(&["run", "script.sjec"]).stdout, b"false\n");
}
