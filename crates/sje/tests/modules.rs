//! Module resolution through the CLI filesystem loader.

use std::{fs, path::Path, process::Command};

fn run_module(dir: &Path, source: &str) -> String {
    fs::write(dir.join("main.mjs"), source).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sje"))
        .current_dir(dir)
        .args(["run", "main.mjs"])
        .output()
        .unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap()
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
