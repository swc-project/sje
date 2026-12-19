import groupBy from 'lodash/groupBy'
import orderBy from 'lodash/orderBy'

const rows = [{ team: 'a', n: 2 }, { team: 'b', n: 1 }, { team: 'a', n: 3 }]
console.log(JSON.stringify(groupBy(orderBy(rows, ['n'], ['desc']), 'team')))
