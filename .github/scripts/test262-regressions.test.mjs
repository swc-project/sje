import assert from 'node:assert/strict'
import { test } from 'node:test'

import { regressions } from './test262-regressions.mjs'

test('an improvement cannot hide a new failure', () => {
  const base = 'a.js\tfail\twrong value\n'
  const head = 'b.js\tfail\twrong value\n'
  assert.deepEqual(regressions(base, head), ['pass -> fail  b.js'])
})

test('new crashes, timeouts and skips count as regressions', () => {
  const base = 'a.js\tfail\terror\nb.js\ttimeout\t10s\n'
  const head = 'a.js\ttimeout\t10s\nb.js\tcrash\tsignal\nc.js\tskip\tfeature\n'
  assert.deepEqual(regressions(base, head), [
    'fail -> timeout  a.js',
    'timeout -> crash  b.js',
    'pass -> skip  c.js',
  ])
  assert.deepEqual(regressions('', 'a.js\tcrash\tsignal\n'), ['pass -> crash  a.js'])
})

test('known failures, changed diagnostics and improvements are allowed', () => {
  const base = 'a.js\tfail\terror\nb.js\tcrash\tsignal\nc.js\tskip\tfeature\n'
  assert.deepEqual(regressions(base, 'a.js\tfail\tother\nb.js\tfail\terror\nc.js\tskip\tfeature\n'), [])
  assert.deepEqual(regressions(base, ''), [])
})

test('invalid reports fail the comparison', () => {
  assert.throws(() => regressions('a.js\tunknown\treason\n', ''))
  assert.throws(() => regressions('', 'a.js\tfail'))
  assert.throws(() => regressions('', 'a.js\tfail\t\na.js\tfail\t\n'))
})
