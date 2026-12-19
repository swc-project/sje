import { addDays, differenceInCalendarDays, format, parseISO } from 'date-fns'

const start = parseISO('2024-02-28T12:00:00Z')
const end = addDays(start, 2)
console.log(JSON.stringify([format(addDays(start, 1), 'yyyy-MM-dd'), differenceInCalendarDays(end, start)]))
