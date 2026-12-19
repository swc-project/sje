import { appendFileSync, readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'

// The runner omits passes from results.tsv. Both runs use the same test files.
const severity = ['pass', 'skip', 'fail', 'timeout', 'crash']

function outcomes(tsv) {
  const results = new Map()
  for (const line of tsv.split('\n')) {
    if (!line) continue
    const [path, outcome, detail] = line.split('\t')
    if (!path || !severity.includes(outcome) || detail === undefined || results.has(path)) {
      throw new Error(`Invalid Test262 result for ${path}`)
    }
    results.set(path, outcome)
  }
  return results
}

export function regressions(base, head) {
  const previous = outcomes(base)
  const changes = []
  for (const [path, after] of outcomes(head)) {
    const before = previous.get(path) ?? 'pass'
    if (severity.indexOf(after) > severity.indexOf(before)) {
      changes.push(`${before} -> ${after}  ${path}`)
    }
  }
  return changes
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [base, head] = process.argv.slice(2)
  const changes = regressions(readFileSync(base, 'utf8'), readFileSync(head, 'utf8'))
  const title = `Test262 regressions: ${changes.length}`
  console.log(title)
  for (const change of changes) console.log(change)
  if (process.env.GITHUB_STEP_SUMMARY) {
    const lines = changes.slice(0, 50).map((line) => '    ' + line)
    if (changes.length > lines.length) lines.push('    See the job log for the full list.')
    appendFileSync(process.env.GITHUB_STEP_SUMMARY, `\n## ${title}\n\n${lines.join('\n')}\n`)
  }
  if (changes.length) process.exitCode = 1
}
