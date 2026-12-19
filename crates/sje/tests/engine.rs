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
