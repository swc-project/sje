import { z } from 'zod'

const order = z.object({ id: z.string().trim(), count: z.coerce.number().int().positive() })
const valid = order.parse({ id: ' a ', count: '3', extra: true })
const invalid = order.safeParse({ id: 1, count: 0 })
console.log(JSON.stringify([valid, invalid.error.issues.map(({ path, code }) => [path, code])]))
