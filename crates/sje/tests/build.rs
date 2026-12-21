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

fn assert_input_kept(dir: &Path, args: &[&str]) {
    let output = Command::new(SJE)
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(!output.status.success(), "{args:?}");
    assert_eq!(fs::read(dir.join("a.js")).unwrap(), b"console.log(1);");
}

#[test]
fn output_names_input() {
    let dir = work_dir("output_names_input");
    fs::write(dir.join("a.js"), "console.log(1);").unwrap();
    let absolute = dir.join("a.js");
    let absolute = absolute.to_str().unwrap();

    assert_input_kept(&dir, &["build", "a.js", "-o", "a.js"]);
    assert_input_kept(&dir, &["build", "a.js", "-o", "./a.js"]);
    assert_input_kept(&dir, &["build", "a.js", "-o", absolute]);
    assert_input_kept(&dir, &["build", "a.js", "--emit=obj", "-o", "a.js"]);
    assert_input_kept(&dir, &["compile", "a.js", "-o", "a.js"]);
    assert_input_kept(&dir, &["compile", "a.js", "-o", "./a.js"]);
    assert_input_kept(&dir, &["compile", "a.js", "-o", absolute]);

    std::os::unix::fs::symlink("a.js", dir.join("a.lnk")).unwrap();
    assert_input_kept(&dir, &["compile", "a.js", "-o", "a.lnk"]);
    assert_input_kept(&dir, &["build", "a.js", "-o", "a.lnk"]);

    fs::hard_link(dir.join("a.js"), dir.join("a.hard")).unwrap();
    assert_input_kept(&dir, &["compile", "a.js", "-o", "a.hard"]);
}

#[test]
fn output_differs_from_input() {
    let dir = work_dir("output_differs_from_input");
    fs::write(dir.join("a.js"), "console.log(1);").unwrap();

    let compile = Command::new(SJE)
        .current_dir(&dir)
        .args(["compile", "a.js", "-o", "a.sjec"])
        .status()
        .unwrap();
    assert!(compile.success());
    assert!(dir.join("a.sjec").is_file());
    assert_eq!(fs::read(dir.join("a.js")).unwrap(), b"console.log(1);");

    let build = Command::new(SJE)
        .current_dir(&dir)
        .args(["build", "a.js", "-o", "a.o"])
        .status()
        .unwrap();
    assert!(build.success());
    assert!(dir.join("a.o").is_file());
    assert_eq!(fs::read(dir.join("a.js")).unwrap(), b"console.log(1);");
}
