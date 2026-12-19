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
fn diagnostics() {
    use std::{fs, path::Path};

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("diagnostics");
    fs::create_dir_all(&dir).unwrap();
    let script = dir.join("example.js");
    let bytecode = dir.join("out.sjec");
    let run = |path: &Path| {
        let output = Command::new(SJE).arg("run").arg(path).output().unwrap();
        assert!(!output.status.success());
        stderr(&output)
    };
    let compile = |options: &[&str]| {
        let output = Command::new(SJE)
            .arg("compile")
            .arg(&script)
            .arg("-o")
            .arg(&bytecode)
            .args(options)
            .output()
            .unwrap();
        assert!(output.status.success());
        run(&bytecode)
    };

    fs::write(&script, "\nconst value = ;").unwrap();
    assert!(run(&script).contains("example.js:2:15"));

    fs::write(
        &script,
        "function fail() {\n  throw new Error('boom');\n}\nfail();",
    )
    .unwrap();
    let source = run(&script);
    assert!(source.contains("Error: boom"));
    assert!(source.contains("at fail ("));
    assert!(source.contains("example.js:2:9)"));
    assert!(source.contains("example.js:4:1)"));
    assert_eq!(compile(&[]), source);

    let stripped = compile(&["--strip-debug"]);
    assert!(stripped.contains("Error: boom\n    at fail\n    at <main>"));
    assert!(!stripped.contains("example.js"));

    fs::write(&script, "function fail() {\n  throw 'bad';\n}\nfail();").unwrap();
    let primitive = run(&script);
    assert!(primitive.contains("Uncaught: bad"));
    assert!(primitive.contains("example.js:2:3)"));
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
