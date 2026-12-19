// JSON serialization and parsing of nested objects.
const log = typeof console !== "undefined" ? console.log : print;

function tree(depth) {
  if (depth === 0) return { name: "leaf", value: 1.5, tags: ["a", "b"], ok: true };
  return { name: "node" + depth, left: tree(depth - 1), right: tree(depth - 1), n: depth };
}

let total = 0;
const data = tree(12);
for (let i = 0; i < 10; i++) {
  const text = JSON.stringify(data);
  const parsed = JSON.parse(text);
  total += text.length + parsed.n;
}
log(total);
