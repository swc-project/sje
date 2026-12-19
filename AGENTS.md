# AGENTS.md

## Versioning

- Private (`publish = false`) Rust crates use version `0.0.0`.

## SIMD

- Write SIMD code with the [`fearless_simd`](https://crates.io/crates/fearless_simd) crate.
  Do not use `core::arch` or `std::arch` intrinsics, `std::simd`, or other SIMD crates directly.

## Testing

### Adding Rust Unit Tests

- Add tests to the existing module; group related cases by broad feature and use a coarse
  feature name for the test function.
- Keep each input small; do not combine independently testable JavaScript statements.
- Move repeated setup boilerplate into local helper functions so the test body only shows the
  input, result, and assertions.
- Keep independent input cases and their assertions explicit rather than in a cases table.
- Keep each input and result acquisition on one source line, separate cases with a blank line,
  and encode input line breaks as `\n`.
- Assert observable behavior and structure; avoid exact diagnostic messages and verbose custom
  failure output unless the text itself is part of the contract.

## README Writing

- Follow the root README: briefly describe purpose, capabilities, basic usage,
  essential limitations, and crate testing where relevant.
- Write necessary document API, options, and attributes in Rust doc rather than README.
- Document commands in the relevant component README.
- Omit development history, step-by-step contributor workflows, implementation
  walkthroughs, and exhaustive command lists.

## Issues

- File issues found in bulk by static analysis of source code, or by similar methods, in
  [swc-project/sje-issues](https://github.com/swc-project/sje-issues). Do not file them
  in this repository.
- Do not file issues that are not worth fixing in real-world use. Skip these cases:
  - The input is contrived: code that people and tools do not write or generate, such as lone
    surrogates, unusual combinations of property descriptors on built-ins, or inputs with tens of
    thousands of nested or chained nodes.
  - The feature is a documented limitation in the root README, such as host Web APIs, Node.js
    built-in modules, or `Intl` localization.
  - The change has no user-visible effect: test harnesses, benchmarks, CI scripts, internal APIs
    with no known caller, documentation wording, or duplicates of an existing issue.
- Set the `Priority` and `Effort` GitHub issue fields on each issue in sje-issues. Do not use
  labels for them. Set them with the `setIssueFieldValue` GraphQL mutation; get the field and
  option IDs from the `issueFields` of the `swc-project` organization.
- Choose `Priority` by how much the bug is likely to affect real users:
  - `Urgent`: common code crashes the runtime, is rejected, or produces incorrect results.
  - `High`: incorrect results, exceptions, or diagnostics for code that users commonly write.
  - `Medium`: incorrect behavior for less common but realistic code.
  - `Low`: rare or contrived input, or a problem that users are unlikely to notice.
- Choose `Effort` by the estimated size of the fix: `Low` for a local change, `Medium` for a change
  across several functions or modules, and `High` for a design change or a large rewrite.
- Add a component label to each issue in sje-issues, for example `VM` for a bug in `sje_vm`. Add
  more than one component label only when the fix must change each of those components. The
  description of each component label names the crate that it covers. List the labels with
  `gh label list -R swc-project/sje-issues`.

## Code Review

For code reviews, use the [code-review skill](.agents/skills/code-review/SKILL.md).
