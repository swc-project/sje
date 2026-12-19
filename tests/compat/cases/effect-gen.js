import * as Effect from 'effect/Effect'

const steps = []
const order = Effect.gen(function* () {
  const id = yield* Effect.sync(() => {
    steps.push('reserve')
    return 42
  })
  yield* Effect.sync(() => steps.push('charge'))
  return { id, steps }
})
console.log(JSON.stringify(Effect.runSync(order)))
