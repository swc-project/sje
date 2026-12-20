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
fn build_output_paths() {
    let dir = work_dir("paths.with.dots");
    let build = |args: &[&str]| {
        Command::new(SJE)
            .current_dir(&dir)
            .arg("build")
            .args(args)
            .output()
            .unwrap()
            .status
    };
    let source = "console.log(1)";
    fs::write(dir.join("prog"), source).unwrap();
    fs::write(dir.join("app.js"), source).unwrap();
    fs::write(dir.join("link.sh"), r#"printf EXE > "$4""#).unwrap();
    let link = |input: &str| build(&[input, "--linker", "sh link.sh", "--runtime-lib", "link.sh"]);

    assert!(link("prog").success());
    assert_eq!(fs::read_to_string(dir.join("prog")).unwrap(), source);
    assert_eq!(fs::read(dir.join("prog.out")).unwrap(), b"EXE");

    assert!(link("app.js").success());
    assert_eq!(fs::read(dir.join("app")).unwrap(), b"EXE");

    fs::hard_link(dir.join("app.js"), dir.join("alias.o")).unwrap();
    assert!(!build(&["app.js", "-o", "alias.o"]).success());
    assert_eq!(fs::read_to_string(dir.join("app.js")).unwrap(), source);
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
