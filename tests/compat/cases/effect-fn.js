import * as Effect from 'effect/Effect'

const charge = Effect.fn(function* (amount) {
  if (amount < 0) return yield* Effect.fail('invalid amount')
  return yield* Effect.succeed(amount * 2)
})
const run = (n) => Effect.runSync(Effect.catchAll(charge(n), Effect.succeed))
console.log(JSON.stringify([run(4), run(-1)]))
