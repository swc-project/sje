import { Subject, filter, map } from 'rxjs'

const source = new Subject()
const events = []
const subscription = source.pipe(
  filter((n) => n % 2 === 0),
  map((n) => n * n),
).subscribe((n) => events.push(n))
source.next(1)
source.next(2)
subscription.unsubscribe()
source.next(4)
console.log(JSON.stringify([events, subscription.closed]))
