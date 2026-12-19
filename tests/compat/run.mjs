import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdtempSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { build } from 'esbuild'

const sje = process.argv[2]
if (!sje) throw new Error('Usage: node tests/compat/run.mjs <path-to-sje>')

// Keep the Node result explicit so a broken fixture cannot pass on both engines.
const schedulerRunner = 'ReferenceError: _SchedulerRunner is not defined'
const cases = {
  'date-fns': { result: ['2024-02-29', 2] },
  'effect-either': { result: [6, 'invalid'] },
  'effect-fn': { result: [8, 'invalid amount'], known: schedulerRunner },
  'effect-gen': { result: { id: 42, steps: ['reserve', 'charge'] }, known: schedulerRunner },
  'effect-schema': { result: [{ id: 'abc', count: 2 }, false], known: schedulerRunner },
  immer: {
    result: [[{ done: false }], [{ done: true }, { done: false }], true, true],
    known: "TypeError: Cannot read properties of undefined (reading 'toString')",
  },
  lodash: {
    result: { a: [{ team: 'a', n: 3 }, { team: 'a', n: 2 }], b: [{ team: 'b', n: 1 }] },
    known: 'Uncaught JsValue::Object(ObjId(_))',
  },
  'lodash-compact': { result: [['red', 'blue'], 7] },
  prettier: {
    result: 'const f = (x) => ({ n: x + 1 })\n',
    unsupported: 'Unsupported expression syntax in SJE v1',
  },
  rxjs: { result: [[4], true] },
  zod: {
    result: [{ id: 'a', count: 3 }, [[['id'], 'invalid_type'], [['count'], 'too_small']]],
    known: 'ReferenceError: initialized is not defined',
  },
}

function run(command, args) {
  const { status, signal, stdout, stderr, error } = spawnSync(command, args, {
    env: { ...process.env, TZ: 'UTC' },
    encoding: 'utf8',
    timeout: 15_000,
    killSignal: 'SIGKILL',
    maxBuffer: 64 * 1024,
  })
  if (error) throw error
  if (signal) throw new Error(`${command} terminated by ${signal}`)
  return { status, stdout, stderr }
}

async function compare(dir, name, { result, known, unsupported }) {
  const bundle = join(dir, name + '.js')
  await build({
    absWorkingDir: import.meta.dirname,
    entryPoints: [`cases/${name}.js`],
    outfile: bundle,
    bundle: true,
    platform: 'browser',
    format: 'iife',
    target: 'es2022',
    define: { 'process.env.NODE_ENV': '"production"' },
    legalComments: 'inline',
  })

  const node = run(process.execPath, [bundle])
  assert.deepEqual(node, { status: 0, stdout: JSON.stringify(result) + '\n', stderr: '' })
  const actual = run(sje, ['run', bundle, '--engine=vm'])
  // An uncaught object includes its heap slot, which changes when built-ins change.
  actual.stderr = actual.stderr.replace(/^(Uncaught JsValue::Object\(ObjId\()\d+(\)\)\n)$/, '$1_$2')
  const diagnostic = known ?? unsupported
  if (!diagnostic) {
    assert.deepEqual(actual, node)
    return 'pass'
  }

  if (actual.status === 0) {
    assert.deepEqual(actual, node)
    throw new Error('Unexpected pass. Remove the recorded discrepancy.')
  }
  assert.deepEqual(actual, { status: 1, stdout: '', stderr: diagnostic + '\n' })
  return unsupported ? 'unsupported' : 'known'
}

const files = readdirSync(join(import.meta.dirname, 'cases')).filter((file) => file.endsWith('.js'))
assert.deepEqual(files.sort(), Object.keys(cases).map((name) => name + '.js').sort())

const counts = { pass: 0, known: 0, unsupported: 0, fail: 0 }
const dir = mkdtempSync(join(tmpdir(), 'sje-compat-'))
try {
  for (const [name, fixture] of Object.entries(cases)) {
    try {
      const status = await compare(dir, name, fixture)
      counts[status]++
      console.log(status, name, fixture.known ?? fixture.unsupported ?? '')
    } catch (error) {
      counts.fail++
      console.error('fail', name, error)
    }
  }
} finally {
  rmSync(dir, { recursive: true, force: true })
}
console.log(counts)
if (counts.fail) process.exitCode = 1
