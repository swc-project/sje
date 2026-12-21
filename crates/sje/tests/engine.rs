//! Tests of the execution engine that `sje run` and `sje eval` select.

use std::process::{Command, Output};

const SJE: &str = env!("CARGO_BIN_EXE_sje");

fn eval(args: &[&str]) -> Output {
    Command::new(SJE)
        .args(["-e", "1 + 2", "--profile"])
        .args(args)
        .output()
        .unwrap()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn engine() {
    let default = eval(&[]);
    assert_eq!(stdout(&default), "3\n");
    assert!(stderr(&default).contains("[sje profile/vm]"));

    let vm = eval(&["--engine=vm"]);
    assert_eq!(stdout(&vm), "3\n");
    assert!(stderr(&vm).contains("[sje profile/vm]"));

    let jit = eval(&["--engine=jit"]);
    if cfg!(feature = "jit") {
        assert_eq!(stdout(&jit), "3\n");
        assert!(stderr(&jit).contains("[sje profile/jit]"));
    } else {
        assert!(!jit.status.success());
        assert_eq!(stdout(&jit), "");
    }

    let unknown = eval(&["--engine=aot"]);
    assert!(!unknown.status.success());
    assert_eq!(stdout(&unknown), "");
}

fn run_file(dir: &std::path::Path, args: &[&str]) -> String {
    let output = Command::new(SJE)
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(output.status.success());
    stdout(&output)
}

#[test]
fn bytecode() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("bytecode");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("input.js"), "console.log(42)").unwrap();
    run_file(&dir, &["compile", "input.js"]);
    let output = run_file(&dir, &["run", "input.sjec"]);
    assert_eq!(output, "42\n");

    let bytes = std::fs::read(dir.join("input.sjec")).unwrap();
    let result = Command::new(SJE)
        .current_dir(&dir)
        .args(["compile", "input.sjec"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(std::fs::read(dir.join("input.sjec")).unwrap(), bytes);
}

#[test]
fn truncated_bytecode() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("truncated_bytecode");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("input.js"), "console.log(42)").unwrap();
    run_file(&dir, &["compile", "input.js"]);
    let mut bytes = std::fs::read(dir.join("input.sjec")).unwrap();
    bytes.pop();
    std::fs::write(dir.join("input.sjec"), bytes).unwrap();

    let output = Command::new(SJE)
        .current_dir(&dir)
        .args(["run", "input.sjec"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(stdout(&output), "");
}

#[test]
fn dynamic_imports() {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("dynamic_imports");
    let app = root.join("app");
    std::fs::create_dir_all(&app).unwrap();
    std::fs::write(app.join("dep.mjs"), "export const x = 42;").unwrap();
    std::fs::write(
        app.join("main.js"),
        "import('./dep.mjs').then(m => console.log(m.x));",
    )
    .unwrap();

    let output = run_file(&root, &["run", "app/main.js"]);
    assert_eq!(output, "42\n");

    let output = run_file(&app, &["run", "main.js"]);
    assert_eq!(output, "42\n");

    let output = run_file(&root, &["--module", "run", "app/main.js"]);
    assert_eq!(output, "42\n");
}

#[test]
fn local_date_fields() {
    fn in_zone(zone: &str, source: &str) -> String {
        let result = Command::new(SJE)
            .env("TZ", zone)
            .args(["-e", source])
            .output()
            .unwrap();
        assert!(result.status.success());
        stdout(&result).trim().to_owned()
    }

    let result = in_zone("Asia/Seoul", "new Date('2024-01-01T00:00:00Z').getHours()");
    assert_eq!(result, "9");

    let result = in_zone(
        "Asia/Seoul",
        "new Date('2024-01-01T00:00:00Z').getUTCHours()",
    );
    assert_eq!(result, "0");

    let result = in_zone("Asia/Seoul", "new Date(2024, 0, 1, 9).toISOString()");
    assert_eq!(result, "2024-01-01T00:00:00.000Z");

    let result = in_zone(
        "America/New_York",
        "new Date('2024-07-01').getTimezoneOffset()",
    );
    assert_eq!(result, "240");

    let result = in_zone(
        "America/New_York",
        "new Date('2024-03-10T02:30:00').getHours()",
    );
    assert_eq!(result, "3");

    let result = in_zone(
        "Asia/Seoul",
        "const d = new Date(0); d.setHours(10); d.getUTCHours()",
    );
    assert_eq!(result, "1");
}

#[test]
fn unhandled_rejections() {
    let run = |src: &str| Command::new(SJE).args(["-e", src]).output().unwrap();

    let out = run("async function main(){ await null; throw new Error('fail') } main()");
    assert!(!out.status.success());
    assert!(stderr(&out).contains("fail"));

    let out = run("Promise.reject(new Error('rejected'))");
    assert!(!out.status.success());
    assert!(stderr(&out).contains("rejected"));

    let out = run("const p=Promise.reject(1); queueMicrotask(() => p.catch(console.log))");
    assert!(out.status.success());
    assert_eq!(stdout(&out), "1\n");

    let out = run("Promise.reject(1).catch(() => {})");
    assert!(out.status.success());
}

#[test]
fn closed_output_pipe() {
    use std::io::Read;
    use std::process::Stdio;

    let mut child = Command::new(SJE)
        .args(["-e", "for (let i = 0; i < 100000; i++) console.log(i)"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut first = [0u8; 1];
    child.stdout.take().unwrap().read_exact(&mut first).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!stderr(&output).contains("panicked"));
    assert!(output.status.success());
}

#[test]
fn uncaught() {
    fn eval_error(source: &str) -> (bool, String) {
        let output = Command::new(SJE).args(["-e", source]).output().unwrap();
        (output.status.success(), stderr(&output))
    }

    let (ok, error) = eval_error("throw new Error('boom')");
    assert!(!ok);
    assert_eq!(error, "Uncaught Error: boom\n");

    let (ok, error) =
        eval_error("class V extends Error { get name() { return 'V'; } }; throw new V('bad')");
    assert!(!ok);
    assert_eq!(error, "Uncaught V: bad\n");

    let (ok, error) = eval_error("throw 5");
    assert!(!ok);
    assert_eq!(error, "Uncaught 5\n");

    let (ok, error) = eval_error("null.x");
    assert!(!ok);
    assert_eq!(
        error,
        "TypeError: Cannot read properties of null (reading 'x')\n"
    );
}
