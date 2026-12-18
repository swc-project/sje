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

## Code Review

For code reviews, use the [code-review skill](.agents/skills/code-review/SKILL.md).
