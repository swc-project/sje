//! Finds Test262 tests, runs them in child processes, and classifies the
//! results.

use std::{
    collections::HashMap,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use crate::metadata::{self, Metadata};

/// Features that need a host capability that the runner does not provide.
/// The runner skips tests that use them.
const SKIPPED_FEATURES: &[&str] = &[
    // `$262.IsHTMLDDA` exists only in hosts that can provide it.
    "IsHTMLDDA",
    // `$262.gc` must exist for these tests.
    "host-gc-required",
];

/// Flags of tests that the runner skips. The runner runs tests in an agent
/// that can block, like a shell, so it skips the tests for agents that cannot.
const SKIPPED_FLAGS: &[&str] = &["CanBlockIsFalse"];

/// The result of one test file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Outcome {
    Pass,
    Fail,
    /// The child process exceeded the time limit.
    Timeout,
    /// The child process ended without a result, for example because of a
    /// panic or a stack overflow.
    Crash,
    /// The test needs a host capability that the runner does not provide.
    Skip,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Timeout => "timeout",
            Self::Crash => "crash",
            Self::Skip => "skip",
        }
    }
}

/// The result of one test file, with the reason of a failure.
pub struct TestResult {
    /// The path of the test, relative to the `test` directory of Test262.
    pub path: String,
    pub outcome: Outcome,
    pub detail: String,
}

pub struct Options {
    pub test262_dir: PathBuf,
    pub filters: Vec<String>,
    pub jobs: usize,
    pub timeout: Duration,
    pub verbose: bool,
}

/// Returns the paths of the test files under `filters`, relative to the
/// `test` directory, in sorted order.
pub fn discover(test_dir: &Path, filters: &[String]) -> Result<Vec<String>, String> {
    let mut tests = Vec::new();
    for filter in filters {
        let path = test_dir.join(filter);
        if path.is_file() {
            tests.push(filter.trim_end_matches('/').to_owned());
        } else if path.is_dir() {
            collect(&path, test_dir, &mut tests)
                .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        } else {
            return Err(format!("no test file or directory at `{}`", path.display()));
        }
    }
    tests.sort();
    tests.dedup();
    Ok(tests)
}

fn collect(dir: &Path, root: &Path, tests: &mut Vec<String>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, root, tests)?;
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.ends_with(".js") || name.contains("_FIXTURE") {
            continue;
        }
        let relative = path.strip_prefix(root).unwrap_or(&path);
        tests.push(relative.to_string_lossy().replace('\\', "/"));
    }
    Ok(())
}

/// Runs `tests` in parallel and returns their results in the same order.
pub fn run_all(options: &Options, tests: &[String]) -> Vec<TestResult> {
    let harness = Harness::new(&options.test262_dir.join("harness"));
    let exe = std::env::current_exe().expect("the path of the runner executable");
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<TestResult>>> =
        Mutex::new((0..tests.len()).map(|_| None).collect());
    let started = Instant::now();

    thread::scope(|scope| {
        for _ in 0..options.jobs.max(1) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = tests.get(index) else {
                        break;
                    };
                    let result = run_test(options, &harness, &exe, path);
                    if options.verbose && !matches!(result.outcome, Outcome::Pass | Outcome::Skip) {
                        eprintln!("{} {}: {}", result.outcome.label(), path, result.detail);
                    }
                    results.lock().unwrap()[index] = Some(result);
                    let count = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if count.is_multiple_of(5000) {
                        eprintln!(
                            "[{count}/{}] {:.0}s",
                            tests.len(),
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });

    results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|r| r.expect("every test has a result"))
        .collect()
}

/// The harness files of Test262, read once.
struct Harness {
    dir: PathBuf,
    files: Mutex<HashMap<String, std::sync::Arc<str>>>,
}

impl Harness {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_owned(),
            files: Mutex::new(HashMap::new()),
        }
    }

    fn get(&self, name: &str) -> Result<std::sync::Arc<str>, String> {
        if let Some(source) = self.files.lock().unwrap().get(name) {
            return Ok(source.clone());
        }
        let source: std::sync::Arc<str> = fs::read_to_string(self.dir.join(name))
            .map_err(|e| format!("failed to read harness file `{name}`: {e}"))?
            .into();
        self.files
            .lock()
            .unwrap()
            .insert(name.to_owned(), source.clone());
        Ok(source)
    }
}

/// How the runner executes one test file.
#[derive(Clone, Copy)]
enum Mode {
    NonStrict,
    Strict,
    Module,
    Raw,
}

fn run_test(options: &Options, harness: &Harness, exe: &Path, path: &str) -> TestResult {
    let result = |outcome, detail: String| TestResult {
        path: path.to_owned(),
        outcome,
        detail,
    };
    let full_path = options.test262_dir.join("test").join(path);
    let source = match fs::read_to_string(&full_path) {
        Ok(source) => source,
        Err(e) => return result(Outcome::Fail, format!("cannot read the test: {e}")),
    };
    let Some(meta) = metadata::parse(&source) else {
        return result(Outcome::Fail, "invalid frontmatter".to_owned());
    };
    if let Some(feature) = meta
        .features
        .iter()
        .find(|f| SKIPPED_FEATURES.contains(&f.as_str()))
    {
        return result(Outcome::Skip, format!("feature `{feature}`"));
    }
    if let Some(flag) = meta
        .flags
        .iter()
        .find(|f| SKIPPED_FLAGS.contains(&f.as_str()))
    {
        return result(Outcome::Skip, format!("flag `{flag}`"));
    }

    let modes: &[Mode] = if meta.has_flag("raw") {
        &[Mode::Raw]
    } else if meta.has_flag("module") {
        &[Mode::Module]
    } else if meta.has_flag("onlyStrict") {
        &[Mode::Strict]
    } else if meta.has_flag("noStrict") {
        &[Mode::NonStrict]
    } else {
        &[Mode::NonStrict, Mode::Strict]
    };

    for &mode in modes {
        let program = match build_program(harness, &meta, &source, mode) {
            Ok(program) => program,
            Err(e) => return result(Outcome::Fail, e),
        };
        let (outcome, detail) = run_program(options, exe, &full_path, &program, mode, &meta);
        if outcome != Outcome::Pass {
            let detail = match mode {
                Mode::Strict => format!("strict mode: {detail}"),
                _ => detail,
            };
            return result(outcome, detail);
        }
    }
    result(Outcome::Pass, String::new())
}

fn build_program(
    harness: &Harness,
    meta: &Metadata,
    source: &str,
    mode: Mode,
) -> Result<String, String> {
    if let Mode::Raw = mode {
        return Ok(source.to_owned());
    }
    let mut program = String::new();
    if let Mode::Strict = mode {
        program.push_str("\"use strict\";\n");
    }
    let mut includes = vec!["assert.js", "sta.js"];
    if meta.has_flag("async") {
        includes.push("doneprintHandle.js");
    }
    includes.extend(meta.includes.iter().map(String::as_str));
    for include in includes {
        program.push_str(&harness.get(include)?);
        program.push('\n');
    }
    program.push_str(source);
    Ok(program)
}

fn run_program(
    options: &Options,
    exe: &Path,
    path: &Path,
    program: &str,
    mode: Mode,
    meta: &Metadata,
) -> (Outcome, String) {
    let kind = if let Mode::Module = mode {
        "module"
    } else {
        "script"
    };
    let mut command = Command::new(exe);
    command.arg("__exec").arg(kind).arg(path);
    // The VM resolves the specifier of `import()` in a script relative to the
    // working directory, not to the script. Test262 resolves it relative to
    // the test file.
    if let Some(dir) = path.parent() {
        command.current_dir(dir);
    }
    let child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(child) => child,
        Err(e) => {
            return (
                Outcome::Crash,
                format!("cannot start the child process: {e}"),
            );
        }
    };
    let Some(output) = wait_child(&mut child, program, options.timeout) else {
        return (Outcome::Timeout, format!("exceeded {:?}", options.timeout));
    };

    let mut prints = Vec::new();
    let mut error = None;
    let mut completed = false;
    for line in output.stdout.lines() {
        if let Some(text) = line.strip_prefix("PRINT ") {
            prints.push(unescape(text));
        } else if line == "OK" {
            completed = true;
        } else if let Some(rest) = line.strip_prefix("ERROR ") {
            let (name, message) = rest.split_once('\t').unwrap_or((rest, ""));
            error = Some((name.to_owned(), unescape(message)));
            completed = true;
        }
    }
    if !completed {
        let stderr = output.stderr.trim();
        let reason = stderr
            .lines()
            .find(|l| l.contains("panicked"))
            .unwrap_or(stderr);
        return (
            Outcome::Crash,
            format!("{}: {}", output.status, truncate(reason, 300)),
        );
    }

    match (&meta.negative, error) {
        (Some(negative), Some((name, _))) if name == negative.error_type => {
            (Outcome::Pass, String::new())
        }
        (Some(negative), Some((name, message))) => (
            Outcome::Fail,
            format!(
                "expected {}, got {name}: {}",
                negative.error_type,
                truncate(&message, 300)
            ),
        ),
        (Some(negative), None) => (
            Outcome::Fail,
            format!("expected {}, but the test completed", negative.error_type),
        ),
        (None, Some((name, message))) => (
            Outcome::Fail,
            format!("{name}: {}", truncate(&message, 300)),
        ),
        (None, None) if meta.has_flag("async") => {
            if let Some(failure) = prints
                .iter()
                .find_map(|p| p.strip_prefix("Test262:AsyncTestFailure:"))
            {
                (Outcome::Fail, truncate(failure, 300))
            } else if prints.iter().any(|p| p == "Test262:AsyncTestComplete") {
                (Outcome::Pass, String::new())
            } else {
                (
                    Outcome::Fail,
                    "the async test did not call $DONE".to_owned(),
                )
            }
        }
        (None, None) => (Outcome::Pass, String::new()),
    }
}

struct ChildOutput {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

/// Writes `input` to the child, and waits for it to exit. Kills the child and
/// returns `None` when it runs longer than `timeout`.
fn wait_child(child: &mut Child, input: &str, timeout: Duration) -> Option<ChildOutput> {
    let mut stdin = child.stdin.take().expect("piped stdin");
    let mut stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let input = input.to_owned();
    let writer = thread::spawn(move || {
        // The child can exit before it reads the whole program.
        let _ = stdin.write_all(input.as_bytes());
    });
    let stdout_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    });
    let stderr_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.take(64 * 1024).read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    });

    let deadline = Instant::now() + timeout;
    let mut delay = Duration::from_micros(200);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => {
                thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_millis(20));
            }
            Err(_) => break None,
        }
    };
    let _ = writer.join();
    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    Some(ChildOutput {
        status: status?,
        stdout,
        stderr,
    })
}

fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('u') => {
                let code: String = chars.by_ref().take(4).collect();
                if let Some(c) = u32::from_str_radix(&code, 16).ok().and_then(char::from_u32) {
                    out.push(c);
                }
            }
            Some(c) => out.push(c),
            None => out.push('\\'),
        }
    }
    out
}

fn truncate(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_owned(),
    }
}
