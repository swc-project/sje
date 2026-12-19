import compact from 'lodash/compact'

const input = [0, 'red', null, false, 'blue', '', NaN]
console.log(JSON.stringify([compact(input), input.length]))
