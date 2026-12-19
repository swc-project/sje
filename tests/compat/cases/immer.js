import { produce } from 'immer'

const state = { todos: [{ done: false }], user: { id: 1 } }
const next = produce(state, (draft) => {
  draft.todos[0].done = true
  draft.todos.push({ done: false })
})
console.log(JSON.stringify([state.todos, next.todos, state.user === next.user, Object.isFrozen(next)]))
