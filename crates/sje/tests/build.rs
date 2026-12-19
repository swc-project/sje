//! Tests of `sje build`: each script compiles ahead of time to a native
//! executable, and the executable must print the same output as `sje run`.

#![cfg(any(target_vendor = "apple", target_os = "linux"))]

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::OnceLock,
};

const SJE: &str = env!("CARGO_BIN_EXE_sje");

/// Builds the static library of `sje_aot_launcher` with the profile of the
/// `sje` binary, once per test process, and returns its path.
fn runtime_lib() -> &'static Path {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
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
    })
}

fn work_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("build")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Runs `source` with `sje run` and as an executable from `sje build`, and
/// returns both outputs and both exit statuses.
fn run_both(name: &str, source: &str) -> ((String, bool), (String, bool)) {
    let dir = work_dir(name);
    let script = dir.join("main.js");
    fs::write(&script, source).unwrap();
    let exe = dir.join("main");

    let vm = Command::new(SJE).arg("run").arg(&script).output().unwrap();
    let build = Command::new(SJE)
        .arg("build")
        .arg(&script)
        .arg("-o")
        .arg(&exe)
        .arg("--runtime-lib")
        .arg(runtime_lib())
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let native = Command::new(&exe).output().unwrap();
    (
        (text(&vm), vm.status.success()),
        (text(&native), native.status.success()),
    )
}

#[test]
fn executable() {
    let (vm, native) = run_both(
        "numbers",
        "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nconsole.log(fib(20));",
    );
    assert_eq!(vm, ("6765\n".to_owned(), true));
    assert_eq!(native, vm);

    let (vm, native) = run_both(
        "objects",
        "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function (o) { return new Point(this.x + o.x, this.y + o.y); };\nconsole.log(JSON.stringify(new Point(1, 2).add(new Point(3, 4))));",
    );
    assert_eq!(vm, ("{\"x\":4,\"y\":6}\n".to_owned(), true));
    assert_eq!(native, vm);

    let (vm, native) = run_both(
        "closures",
        "const add = (a) => (b) => a + b;\nconsole.log([1, 2, 3].map(add(10)).join(','));",
    );
    assert_eq!(vm, ("11,12,13\n".to_owned(), true));
    assert_eq!(native, vm);

    let (vm, native) = run_both(
        "microtasks",
        "Promise.resolve(1).then((v) => console.log('then', v));\nconsole.log('sync');",
    );
    assert_eq!(vm, ("sync\nthen 1\n".to_owned(), true));
    assert_eq!(native, vm);

    let (vm, native) = run_both(
        "eval",
        "console.log(eval('1 + 2') + new Function('a', 'return a * 2')(4));",
    );
    assert_eq!(vm, ("11\n".to_owned(), true));
    assert_eq!(native, vm);

    let (vm, native) = run_both("throw", "console.log('before');\nthrow new Error('boom');");
    assert_eq!(vm, ("before\n".to_owned(), false));
    assert_eq!(native, vm);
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
    let run = |args: &[&str]| {
        let status = Command::new(SJE)
            .arg("build")
            .arg(&script)
            .arg("-o")
            .arg(&exe)
            .arg("--runtime-lib")
            .arg(runtime_lib())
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
