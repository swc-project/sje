//! Object emission, linker errors, and native diagnostics for `sje build`.

#![cfg(any(target_vendor = "apple", target_os = "linux"))]

mod common;

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const SJE: &str = env!("CARGO_BIN_EXE_sje");

fn work_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("build")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn object_file() {
    let dir = work_dir("object_file");
    let script = dir.join("main.js");
    fs::write(&script, "console.log(1);").unwrap();

    let by_extension = Command::new(SJE)
        .arg("build")
        .arg(&script)
        .arg("-o")
        .arg(dir.join("main.o"))
        .status()
        .unwrap();
    assert!(by_extension.success());
    assert!(dir.join("main.o").is_file());

    let by_flag = Command::new(SJE)
        .arg("build")
        .arg(&script)
        .arg("-o")
        .arg(dir.join("main.out"))
        .arg("--emit=obj")
        .status()
        .unwrap();
    assert!(by_flag.success());
    assert!(fs::read(dir.join("main.out")).unwrap() == fs::read(dir.join("main.o")).unwrap());
}

#[test]
fn missing_runtime_lib() {
    let dir = work_dir("missing_runtime_lib");
    let script = dir.join("main.js");
    fs::write(&script, "console.log(1);").unwrap();

    let build = Command::new(SJE)
        .arg("build")
        .arg(&script)
        .arg("--runtime-lib")
        .arg(dir.join("none.a"))
        .output()
        .unwrap();
    assert!(!build.status.success());
    assert!(!dir.join("main").exists());
}

#[test]
fn native_diagnostics() {
    let dir = work_dir("diagnostics");
    let script = dir.join("fault.js");
    let exe = dir.join("fault");
    fs::write(&script, "function fail() {\n  missing;\n}\nfail();").unwrap();
    let lib = common::runtime_lib();
    let run = |args: &[&str]| {
        let status = Command::new(SJE)
            .arg("build")
            .arg(&script)
            .arg("-o")
            .arg(&exe)
            .arg("--runtime-lib")
            .arg(&lib)
            .args(args)
            .status()
            .unwrap();
        assert!(status.success());
        let output = Command::new(&exe).output().unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };

    let out = run(&[]);
    assert!(out.contains("ReferenceError:"));
    assert!(out.contains("at fail ("));
    assert!(out.contains("fault.js:2:3)"));
    assert!(out.contains("fault.js:4:1)"));

    let stripped = run(&["--strip-debug"]);
    assert!(stripped.contains("at fail\n    at <main>"));
    assert!(!stripped.contains("fault.js"));
}
