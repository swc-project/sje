import * as Either from 'effect/Either'

const check = (n) => n > 0 ? Either.right(n) : Either.left('invalid')
const run = (n) => Either.getOrElse(Either.map(check(n), (x) => x * 2), (error) => error)
console.log(JSON.stringify([run(3), run(-1)]))
