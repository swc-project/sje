# Paired Wall-Time CI Reference

Read this before dispatching, auditing, or extending the paired wall-time measurement in `.github/workflows/paired-walltime.yml`.
The implementation is `.github/scripts/paired-walltime.mjs`; component usage is in
[tasks/benchmark/README.md](../../../../tasks/benchmark/README.md).

## Existing measurement boundary

- The script builds the `benchmark` package's available `compiler`, `vm`, `aot`, and `string` Criterion targets with `cargo bench --locked --no-run`. It measures cases present in both builds. Check `head_only` and `base_only`; a successful run can still omit required cases.
- The `targets` input selects the targets to build and measure. The default, `affected`, keeps only the targets that use a file changed between base and head: the target source, a file it includes, or a file in a workspace package that it depends on directly or through normal and build dependencies (from `cargo metadata`). A change to `Cargo.toml`, `Cargo.lock`, the Rust toolchain file, `.cargo/`, the workflow, the script, or the benchmark manifest selects all targets. Use `all` or a comma-separated list to measure other targets. `skipped_targets` in `results.json` lists the targets that did not run.
- Each round runs each case once with each binary in the same job. Odd rounds run base first; even rounds run head first. Each recorded value is Criterion's median point estimate in nanoseconds, not process startup time or the workflow duration.
- Defaults are 6 rounds, 1 second of warm-up, and 2 seconds of measurement. `rounds` must be a positive even integer. The script also reads `PAIRED_WALLTIME_WARM_UP` and `PAIRED_WALLTIME_MEASUREMENT`, but the existing workflow exposes neither as dispatch inputs.
- The workflow is dispatch-only and is used by this skill. It does not run for pushes or pull requests, and it does not use CodSpeed or its Macro Runners. A matrix runs one job per architecture: `ubuntu-24.04` (x86_64) and `ubuntu-24.04-arm` (arm64). Each job checks out and builds base and head once in the same Cargo target directory, then runs both on that runner in alternating rounds, so base and head share the runner noise. Never compare a time from one job with a time from another, and never compare architectures. Hosted runners can differ across jobs; every artifact records the CPU and runner information of its job.
- The driver scripts come from the dispatch revision; the build job copies its script outside the checkout before switching revisions. Manual runs use head's Rust toolchain for both builds. Benchmark definitions, fixtures, manifests, Cargo configuration, and features still come from each measured revision: inspect them for identical workloads and settings.
- The artifact contains raw round estimates and a rendered summary. It does not include statistical confidence intervals, raw Criterion samples, flamegraphs, or allocation profiles. Use optional diagnostic tools separately when needed.

## Base and head comparison

The workflow must exist on the default branch for manual dispatch. If dispatch is unavailable, report the blocker; do not create experiment PRs to trigger measurement.

Push task-owned branches, resolve comparison refs to immutable SHAs, and dispatch:

```bash
gh workflow run paired-walltime.yml --ref <workflow-branch> \
  -f base=<base-sha> -f head=<head-sha> -f rounds=6
```

- The inputs are `base` and `head` (both required), `targets` (`affected`, `all`, or a comma-separated list; default `affected`), and `rounds` (positive even integer; default 6). `head` is the measured head, not the dispatch revision. Keep the workflow branch at a recorded fixed revision across comparable runs. One dispatch starts both architecture jobs.
- Compare each attempt against its parent only. Do not measure accepted optimizations together. Reuse a run only when both base and head SHAs match exactly.
- Record dispatch time and workflow revision. Identify the matching task-owned run by event, dispatch SHA, time, and run ID:

```bash
gh run list --workflow paired-walltime.yml --event workflow_dispatch \
  --branch <workflow-branch> --json databaseId,headSha,createdAt,status,url
```

- Follow the environment's supported run-wait mechanism for that run ID. Ignore cancelled or superseded runs. Download each run into a separate directory:

```bash
gh run download <run-id> --name paired-walltime-x86_64 --dir <x86_64-artifact-directory>
gh run download <run-id> --name paired-walltime-arm64 --dir <arm64-artifact-directory>
```

- An architecture job can fail while the other succeeds. Treat the missing architecture as a measurement failure and retry it once if the cause is transient. The step summary of each job shows the same rendered Markdown.

- Verify full `base_sha` and `head_sha`, `environment.arch`, rounds, timing settings, and benchmark identities in each `results.json`. The Actions run's `headSha` is the dispatch revision, which need not be the measured head. If concurrent dispatches are possible, inspect artifact identities; never choose the latest run by list order.
- Retain both architectures' `results.json` and `summary.md`, run URL, workflow/script revision, build settings, and any measured-to-published SHA mapping. Missing or failed baselines are measurement failures, not regressions.
- Pull requests and pushes never start this workflow. A CodSpeed run on `main` does not substitute for an attempt's exact-SHA comparison.

## CodSpeed walltime baseline

Run `.github/workflows/codspeed.yml` once per task, for the frozen trunk SHA only. A manual dispatch measures all four targets in walltime mode on the CodSpeed Macro Runners of x86_64 and arm64, and uploads the results to CodSpeed. Macro Runners are expensive. Do not dispatch this workflow for any other revision.

- Before you dispatch, find a run of this workflow whose `headSha` is the frozen SHA. If its `Measure walltime (x86_64)` and `Measure walltime (arm64)` jobs both succeeded, or if it is still running, use that run as the baseline and do not dispatch. A scheduled run on trunk can already measure the frozen SHA:

```bash
gh run list --workflow codspeed.yml --branch <trunk> \
  --json databaseId,event,headSha,createdAt,status,conclusion,url
```

- Otherwise, dispatch the workflow on trunk immediately after you freeze its SHA. The dispatch has no inputs and measures the current revision of the ref:

```bash
gh workflow run codspeed.yml --ref <trunk>
```

- Identify the dispatched run by event, `headSha`, time, and run ID. Do not select the latest run by list order. The workflow queues a dispatch on trunk behind a running scheduled run; it does not cancel it.
- Make sure that the run's `headSha` is the frozen SHA. If trunk moved before the dispatch, the run measured another revision. Because no attempt exists yet, freeze trunk again at the measured SHA, and use that SHA as the base of the paired baseline run and of all attempts. Do not dispatch CodSpeed again.
- Do not block the paired measurements and the optimization loop on this run. Wait for it with the environment's supported run-wait mechanism before you finish. If a job fails for a clearly transient cause, rerun only the failed jobs once with `gh run rerun <run-id> --failed`. Report a repeated failure. A CodSpeed failure does not block the paired measurements.
- Record the run URL, the measured SHA, the conclusion of each architecture job, and the CodSpeed report link from the job log or summary.
- CodSpeed builds the benchmarks with `cargo codspeed` and runs them on other machines than the paired workflow. Never compare or pool its times with paired wall-time times, and never use it to accept or reject an attempt. Use it only as baseline context, for example to rank cases or to read the profiles that CodSpeed shows.

## Read results and account for noise

For `schema_version: 1`, `results.json` contains:

- `base_sha`, `head_sha`, and `environment` (`arch`, CPU model, topology, caches, SIMD flags, OS/kernel, runner image/name, and Rust version);
- `rounds`, `warm_up_seconds`, `measurement_seconds`, and `threshold` (currently `0.02`);
- `benchmarks`, each with `target`, `id`, and aligned `base` and `head` arrays of per-round nanosecond estimates;
- `head_only` and `base_only` lists of unmatched case IDs.

Validate the schema and require every frozen target and related `(target, id)` pair to have the expected number of finite positive estimates. Compare the same cases and operations in both revisions. New, removed, renamed, skipped, or failed cases do not establish an improvement.

For each case, calculate `head[r] / base[r]` per round. The summary's change is the median paired ratio minus one. Its displayed base/head times are separate medians, so their ratio need not equal the reported change. A case appears as faster or slower only when all rounds agree on direction and the absolute median change is at least 2%. Omitted cases still need inspection for the skill's portfolio and regression rules.

Use the per-round portfolio calculations and acceptance rules in `SKILL.md`. Preserve pairing when aggregating. The agreement rule and observed range are noise checks, not confidence intervals. Retain both original and repeat runs; do not repeat until a favorable result appears. If noise, CPU differences, or disagreement between architectures leave the effect unresolved, report it as inconclusive.

## Temporary harness branches

Use temporary plumbing only when the existing suite does not cover the requested operation or cannot compare base and head. Keep it on task-owned branches without PRs.

- Create a harness branch from frozen trunk. Commit only benchmark definitions, fixtures, required manifests, and workflow/script changes. Record all temporary paths and manifest hunks. This harness-only revision is the parent of independent attempts for measurement.
- Reuse the paired workflow's same-job, alternating-order design. Add representative Criterion targets to the driver's target list when needed. Verify that the base API supports the identical workload before changing production code.
- Keep setup outside the measured operation unless it belongs to the requested boundary. Prevent elimination of Rust inputs/results with `std::hint::black_box`. Keep case identities and fixtures stable. Do not compare changed workloads under the same ID.
- Push the task-owned harness branch and dispatch the workflow there. Keep the driver revision fixed across that set of comparisons. If measurement settings or plumbing must change, document why and remeasure all affected comparisons with matching plumbing.
- Create attempts from the harness baseline or a measured dependency. Every baseline and head must contain identical plumbing; never bootstrap optimized production code onto a baseline.
- On acceptance, create a publication branch from trunk or the dependency's publication branch. Transfer only the accepted production commit. Verify one optimization commit relative to its parent, identical production diffs, correctness, and no temporary harness ancestry or hunks. If transfer changes production code, remeasure before publication.
- Preserve measured/published SHA mappings and CI evidence. Delete only task-owned temporary branches after finishing; retain accepted publication branches. Verify no temporary changes or commits entered any published branch.

## Failures and reporting

Fix build, harness, parsing, and artifact failures before interpreting results. Retry a clearly transient Actions failure once. Treat repeated failures, missing runner access, missing permissions, or non-comparable workloads as measurement blockers.

Keep performance reporting non-blocking; do not add failing regression limits. Keep workflow token permissions minimal, do not execute untrusted code with `pull_request_target`, and use summaries/artifacts when fork PR comments are unavailable. Manual dispatch produces a summary and one artifact per architecture without creating an experiment PR.
