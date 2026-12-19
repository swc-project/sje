// String building, searching, splitting, and case conversion.
const log = typeof console !== "undefined" ? console.log : print;

function build(n) {
  const parts = [];
  for (let i = 0; i < n; i++) parts.push("token-" + i);
  return parts.join(",");
}

function search(text, n) {
  let found = 0;
  for (let i = 0; i < n; i++) {
    if (text.indexOf("token-" + i * 7) >= 0) found++;
  }
  return found;
}

function concat(n) {
  let s = "";
  for (let i = 0; i < n; i++) s += String.fromCharCode(97 + (i % 26));
  return s.length;
}

let total = 0;
for (let round = 0; round < 10; round++) {
  const text = build(20000);
  total += search(text, 300);
  total += text.toUpperCase().toLowerCase().length;
  total += text.split(",").length;
  total += concat(100000);
}
log(total);
