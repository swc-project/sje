//! TypeScript entry points, module dependencies, and bytecode execution.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use sje_compiler::compile_module_source;
use sje_runtime::Heap;
use sje_vm::Vm;

const CONFIG: &str = include_str!("fixtures/typescript/build.config.ts");
const HELPERS: &str = include_str!("fixtures/typescript/helpers.mts");

fn work_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("typescript")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_config(dir: &Path) {
    fs::write(dir.join("build.config.ts"), CONFIG).unwrap();
    fs::write(dir.join("helpers.mts"), HELPERS).unwrap();
}

fn sje(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sje"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn run(dir: &Path, args: &[&str]) -> String {
    let output = sje(dir, args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn config_from_rust() {
    let module = compile_module_source(CONFIG, "build.config.ts").unwrap();
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    vm.register_virtual_module("helpers.mts", HELPERS);
    let namespace = vm.run_module(&mut heap, "build.config.ts").unwrap();
    let default = heap.intern("default");
    let config = heap
        .get_object_prop(namespace, default)
        .as_obj_id()
        .unwrap();
    let target = heap.intern("target");
    assert_eq!(
        heap.value_to_string(heap.get_object_prop(config, target)),
        "es2022"
    );
}

#[test]
fn modules() {
    let dir = work_dir("modules");
    write_config(&dir);
    assert_eq!(run(&dir, &["run", "build.config.ts"]), "");

    let source = "import config from './build.config.ts';\nconsole.log(config.entryPoints[0], config.outdir, config.minify)";
    fs::write(dir.join("main.mjs"), source).unwrap();
    assert_eq!(run(&dir, &["main.mjs"]), "src/index.ts dist true\n");

    let source = "const config: { target: string } = (await import('./build.config.ts')).default;\nconsole.log(config.target)";
    fs::write(dir.join("main.mts"), source).unwrap();
    assert_eq!(run(&dir, &["run", "main.mts"]), "es2022\n");
}

#[test]
fn bytecode() {
    let dir = work_dir("bytecode");
    let source = "console.log((42 as number)!)";
    fs::write(dir.join("main.ts"), source).unwrap();
    assert_eq!(run(&dir, &["compile", "main.ts"]), "");
    fs::remove_file(dir.join("main.ts")).unwrap();
    assert_eq!(run(&dir, &["run", "main.sjec"]), "42\n");

    write_config(&dir);
    let source = "import config from './build.config.ts';\nconsole.log(config.target as string)";
    fs::write(dir.join("main.mts"), source).unwrap();
    assert_eq!(run(&dir, &["compile", "main.mts", "-o", "app.sjec"]), "");
    fs::remove_file(dir.join("main.mts")).unwrap();
    assert_eq!(run(&dir, &["app.sjec"]), "es2022\n");

    fs::write(dir.join("main.js"), "console.log(6 * 7)").unwrap();
    assert_eq!(run(&dir, &["compile", "main.js", "-o", "script.sjec"]), "");
    assert_eq!(run(&dir, &["script.sjec"]), "42\n");
}

#[test]
fn syntax_errors() {
    let dir = work_dir("errors");
    fs::write(
        dir.join("bad.ts"),
        "console.log('before');\nenum Mode { Dev }",
    )
    .unwrap();
    let output = sje(&dir, &["run", "bad.ts"]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("bad.ts:2:1"));

    let output = sje(&dir, &["compile", "bad.ts"]);
    assert!(!output.status.success());
    assert!(!dir.join("bad.sjec").exists());

    fs::write(dir.join("bad.js"), "const x: number = 1").unwrap();
    let output = sje(&dir, &["bad.js"]);
    assert!(!output.status.success());

    let output = sje(&dir, &["eval", "const x: number = 1"]);
    assert!(!output.status.success());
}
