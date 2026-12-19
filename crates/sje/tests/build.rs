//! Object emission and linker errors for `sje build`.

#![cfg(any(target_vendor = "apple", target_os = "linux"))]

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
