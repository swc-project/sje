//! Formats the results of a Test262 run.

use std::{collections::BTreeMap, fmt::Write, path::Path, process::Command};

use crate::runner::{Outcome, TestResult};

#[derive(Default)]
struct Counts {
    total: usize,
    pass: usize,
    fail: usize,
    timeout: usize,
    crash: usize,
    skip: usize,
}

impl Counts {
    fn add(&mut self, outcome: Outcome) {
        self.total += 1;
        match outcome {
            Outcome::Pass => self.pass += 1,
            Outcome::Fail => self.fail += 1,
            Outcome::Timeout => self.timeout += 1,
            Outcome::Crash => self.crash += 1,
            Outcome::Skip => self.skip += 1,
        }
    }

    /// The percentage of the tests that passed, of the tests that ran.
    fn pass_rate(&self) -> f64 {
        let ran = self.total - self.skip;
        if ran == 0 {
            return 0.0;
        }
        self.pass as f64 / ran as f64 * 100.0
    }

    fn row(&self, name: &str) -> String {
        format!(
            "| {name} | {} | {} | {} | {} | {} | {} | {:.2}% |\n",
            self.total,
            self.pass,
            self.fail,
            self.timeout,
            self.crash,
            self.skip,
            self.pass_rate()
        )
    }
}

const HEADER: &str = "| Directory | Tests | Passed | Failed | Timed out | Crashed | Skipped | Pass rate |\n\
                      | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";

/// Returns the commit of the Test262 checkout at `dir`.
pub fn test262_revision(dir: &Path) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// Returns a Markdown summary with the pass rate of all tests, of each
/// top-level directory, and of each directory on the second level.
pub fn summary(results: &[TestResult], revision: Option<&str>) -> String {
    let mut total = Counts::default();
    let mut top: BTreeMap<&str, Counts> = BTreeMap::new();
    let mut second: BTreeMap<String, Counts> = BTreeMap::new();
    for result in results {
        total.add(result.outcome);
        let mut parts = result.path.split('/');
        let first = parts.next().unwrap_or_default();
        top.entry(first).or_default().add(result.outcome);
        if let (Some(dir), Some(_)) = (parts.next(), parts.next()) {
            second
                .entry(format!("{first}/{dir}"))
                .or_default()
                .add(result.outcome);
        }
    }

    let mut out = String::from("## Test262\n\n");
    let _ = writeln!(
        out,
        "SJE passes **{:.2}%** ({} of {}) of the Test262 tests that ran, in the bytecode VM.\n",
        total.pass_rate(),
        total.pass,
        total.total - total.skip
    );
    if let Some(revision) = revision {
        let _ = writeln!(
            out,
            "Test262 revision: [`{short}`](https://github.com/tc39/test262/tree/{revision}).\n",
            short = &revision[..revision.len().min(12)]
        );
    }
    out.push_str(HEADER);
    for (name, counts) in &top {
        out.push_str(&counts.row(&format!("`{name}`")));
    }
    out.push_str(&total.row("**Total**"));
    if !second.is_empty() {
        out.push_str("\n<details>\n<summary>Pass rate by directory</summary>\n\n");
        out.push_str(HEADER);
        for (name, counts) in &second {
            out.push_str(&counts.row(&format!("`{name}`")));
        }
        out.push_str("\n</details>\n");
    }
    out
}

/// Returns one line for each test that did not pass: the path, the outcome,
/// and the reason, separated by tabs.
pub fn failures(results: &[TestResult]) -> String {
    let mut out = String::new();
    for result in results.iter().filter(|r| r.outcome != Outcome::Pass) {
        let detail = result.detail.replace(['\n', '\t'], " ");
        let _ = writeln!(out, "{}\t{}\t{detail}", result.path, result.outcome.label());
    }
    out
}
