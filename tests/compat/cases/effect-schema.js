import * as Schema from 'effect/Schema'

const order = Schema.Struct({ id: Schema.String, count: Schema.NumberFromString })
const decode = Schema.decodeUnknownSync(order)
console.log(JSON.stringify([decode({ id: 'abc', count: '2' }), Schema.is(order)({ id: 'abc' })]))
