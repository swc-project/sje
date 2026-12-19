//! Runs the Test262 conformance suite against the SJE bytecode VM.
//!
//! See the README of this package for the usage.

mod exec;
mod metadata;
mod report;
mod runner;

use std::{env, fs, path::PathBuf, process::ExitCode, thread, time::Duration};

use sje_malloc as _;

use crate::runner::Options;

/// The directories of `test` that the runner runs when no filter is given.
/// `intl402` tests `Intl`, which SJE does not implement. `staging` contains
/// tests that are not final.
const DEFAULT_DIRS: &[&str] = &["annexB", "built-ins", "language"];

const USAGE: &str = "\
Usage: test262 [options] [<path>...]

Runs the Test262 tests under each <path>, relative to the `test` directory of
Test262. The default paths are `annexB`, `built-ins`, and `language`.

Options:
  --test262-dir <dir>  The Test262 checkout (default: tasks/test262/test262)
  -j, --jobs <n>       The number of tests to run at the same time
  --timeout <secs>     The time limit of each test (default: 10)
  --summary <file>     Write a Markdown summary of the results to <file>
  --results <file>     Write the result of each test that does not pass to <file>
  -v, --verbose        Print each test that does not pass
";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("__exec") {
        return match (args.get(1).map(String::as_str), args.get(2)) {
            (Some("script"), Some(path)) => exec::run(path, false),
            (Some("module"), Some(path)) => exec::run(path, true),
            _ => {
                eprintln!("error: invalid arguments of __exec");
                ExitCode::FAILURE
            }
        };
    }
    match run(&args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    let mut options = Options {
        test262_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test262"),
        filters: Vec::new(),
        jobs: thread::available_parallelism().map_or(1, |n| n.get()),
        timeout: Duration::from_secs(10),
        verbose: false,
    };
    let mut summary_path = None;
    let mut results_path = None;

    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(ExitCode::SUCCESS);
            }
            "--test262-dir" => options.test262_dir = PathBuf::from(value(arg)?),
            "-j" | "--jobs" => {
                options.jobs = value(arg)?
                    .parse()
                    .map_err(|e| format!("invalid value for {arg}: {e}"))?;
            }
            "--timeout" => {
                let secs: f64 = value(arg)?
                    .parse()
                    .map_err(|e| format!("invalid value for {arg}: {e}"))?;
                options.timeout = Duration::try_from_secs_f64(secs)
                    .map_err(|e| format!("invalid value for {arg}: {e}"))?;
            }
            "--summary" => summary_path = Some(PathBuf::from(value(arg)?)),
            "--results" => results_path = Some(PathBuf::from(value(arg)?)),
            "-v" | "--verbose" => options.verbose = true,
            _ if arg.starts_with('-') => return Err(format!("unknown option `{arg}`\n\n{USAGE}")),
            _ => options.filters.push(arg.clone()),
        }
    }
    if options.filters.is_empty() {
        options.filters = DEFAULT_DIRS.iter().map(|d| (*d).to_owned()).collect();
    }

    let test_dir = options.test262_dir.join("test");
    if !test_dir.is_dir() {
        return Err(format!(
            "no Test262 checkout at `{}`; see tasks/test262/README.md",
            options.test262_dir.display()
        ));
    }
    let tests = runner::discover(&test_dir, &options.filters)?;
    eprintln!("Running {} tests with {} jobs", tests.len(), options.jobs);
    let results = runner::run_all(&options, &tests);

    let revision = report::test262_revision(&options.test262_dir);
    let summary = report::summary(&results, revision.as_deref());
    print!("{summary}");
    if let Some(path) = summary_path {
        fs::write(&path, &summary)
            .map_err(|e| format!("failed to write `{}`: {e}", path.display()))?;
    }
    if let Some(path) = results_path {
        fs::write(&path, report::failures(&results))
            .map_err(|e| format!("failed to write `{}`: {e}", path.display()))?;
    }
    Ok(ExitCode::SUCCESS)
}
