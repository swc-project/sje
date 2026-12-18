import assert from 'node:assert/strict'
import { test } from 'node:test'

import { selectJobs } from './ci-changes.mjs'

const path = (name, kind = null) => ({ name, kind, path: `/repo/crates/${name}` })
const pkg = (name, dir, dependencies = []) => ({ name, dir, dependencies })

// The rules for Cargo.toml and Cargo.lock are in cargo-changes.mjs. This
// workspace has the same dependency graph as the real one.
const packages = [
  pkg('sje_value', 'crates/sje_value', [{ name: 'fearless_simd', kind: null }]),
  pkg('sje_runtime', 'crates/sje_runtime', [path('sje_value')]),
  pkg('sje_compiler', 'crates/sje_compiler', [path('sje_value')]),
  pkg('sje_vm', 'crates/sje_vm', [path('sje_compiler'), path('sje_runtime'), path('sje_value')]),
  pkg('sje_aot', 'crates/sje_aot', [path('sje_compiler'), path('sje_runtime'), path('sje_value'), path('sje_vm')]),
  pkg('sje_malloc', 'crates/sje_malloc'),
  pkg('sje', 'crates/sje', [
    path('sje_aot'),
    path('sje_compiler'),
    path('sje_malloc'),
    path('sje_runtime'),
    path('sje_vm'),
  ]),
  pkg('benchmark', 'tasks/benchmark', [
    { name: 'criterion', kind: 'dev' },
    path('sje_aot', 'dev'),
    path('sje_malloc', 'dev'),
    path('sje_vm', 'dev'),
  ]),
]

const allNames = 'benchmark sje sje_aot sje_compiler sje_malloc sje_runtime sje_value sje_vm'

const none = { rust: false, 'rust-all': false, 'rust-packages': '', 'cargo-args': '', scripts: false }

const every = { rust: true, 'rust-all': true, 'rust-packages': allNames, 'cargo-args': '--all', scripts: true }

test('selects nothing for files outside the Cargo packages', () => {
  assert.deepEqual(selectJobs({ files: ['README.md', 'AGENTS.md', '.github/workflows/codspeed.yml'], packages }), none)
})

test('selects every job with --all', () => {
  assert.deepEqual(selectJobs({ files: [], packages, all: true }), every)
})

test('selects every job when the CI workflow or its scripts change', () => {
  assert.deepEqual(selectJobs({ files: ['.github/workflows/CI.yml'], packages }), every)

  assert.deepEqual(selectJobs({ files: ['.github/scripts/ci-changes.mjs'], packages }), every)

  assert.deepEqual(selectJobs({ files: ['.github/scripts/cargo-changes.mjs'], packages }), every)
})

test('selects the changed crate and the crates that use it', () => {
  const outputs = selectJobs({ files: ['crates/sje_runtime/src/lib.rs'], packages })
  assert.deepEqual(outputs, {
    ...none,
    rust: true,
    'rust-packages': 'benchmark sje sje_aot sje_runtime sje_vm',
    'cargo-args': '-p benchmark -p sje -p sje_aot -p sje_runtime -p sje_vm',
  })
})

test('selects only a leaf crate', () => {
  const outputs = selectJobs({ files: ['crates/sje/src/main.rs'], packages })
  assert.deepEqual(outputs, { ...none, rust: true, 'rust-packages': 'sje', 'cargo-args': '-p sje' })
})

test('selects the benchmark package for a changed fixture', () => {
  const outputs = selectJobs({ files: ['tasks/benchmark/fixtures/fib.js'], packages })
  assert.deepEqual(outputs, { ...none, rust: true, 'rust-packages': 'benchmark', 'cargo-args': '-p benchmark' })
})

test('selects every Cargo package for a toolchain change', () => {
  const outputs = selectJobs({ files: ['rust-toolchain.toml'], packages })
  assert.deepEqual(outputs, { ...every, scripts: false })

  const cargoConfig = selectJobs({ files: ['.cargo/config.toml'], packages })
  assert.deepEqual(cargoConfig, { ...every, scripts: false })
})

test('checks the whole workspace for a rustfmt change only', () => {
  const outputs = selectJobs({ files: ['.rustfmt.toml'], packages })
  assert.deepEqual(outputs, { ...none, rust: true, 'rust-all': true, 'cargo-args': '--all' })
})

test('ignores AGENTS.md in a package', () => {
  assert.deepEqual(selectJobs({ files: ['crates/sje_vm/AGENTS.md'], packages }), none)
})

test('selects the script tests for another script change', () => {
  const outputs = selectJobs({ files: ['.github/scripts/codspeed-changes.mjs'], packages })
  assert.deepEqual(outputs, { ...none, scripts: true })
})

test('selects only the users of a changed workspace dependency', () => {
  const manifest = (simd) => `[workspace]\nmembers = ["crates/*"]\n\n[workspace.dependencies]\nfearless_simd = "${simd}"\n`
  const outputs = selectJobs({
    files: ['Cargo.toml', 'Cargo.lock'],
    manifest: { base: manifest('1.3.0'), head: manifest('1.4.0') },
    // Cargo.lock has no package in this test, so it changes no package.
    lock: { base: 'version = 4\n', head: 'version = 4\n' },
    packages,
  })
  assert.deepEqual(outputs, {
    ...none,
    rust: true,
    'rust-packages': 'benchmark sje sje_aot sje_compiler sje_runtime sje_value sje_vm',
    'cargo-args': '-p benchmark -p sje -p sje_aot -p sje_compiler -p sje_runtime -p sje_value -p sje_vm',
  })
})

test('selects only the benchmark package for a dev-only dependency change', () => {
  const manifest = (version) => `[workspace]\nmembers = ["crates/*"]\n\n[workspace.dependencies]\ncriterion = "${version}"\n`
  const outputs = selectJobs({
    files: ['Cargo.toml'],
    manifest: { base: manifest('6.1.0'), head: manifest('6.2.0') },
    packages,
  })
  assert.deepEqual(outputs, { ...none, rust: true, 'rust-packages': 'benchmark', 'cargo-args': '-p benchmark' })
})

test('selects every Cargo package when Cargo.toml changes a profile', () => {
  const manifest = (lto) => `[workspace]\nmembers = ["crates/*"]\n\n[profile.release]\nlto = ${lto}\n`
  const outputs = selectJobs({ files: ['Cargo.toml'], manifest: { base: manifest('true'), head: manifest('false') }, packages })
  assert.deepEqual(outputs, { ...every, scripts: false })
})

test('rejects an unexpected package name', () => {
  assert.throws(() => selectJobs({ files: ['crates/bad/src/lib.rs'], packages: [pkg('bad name', 'crates/bad')] }))
})
