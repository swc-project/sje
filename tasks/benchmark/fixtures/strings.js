// String building, searching, and case conversion.
function build(n) {
  const parts = [];
  for (let i = 0; i < n; i++) parts.push("token-" + i);
  return parts.join(",");
}

function search(text, n) {
  let found = 0;
  for (let i = 0; i < n; i++) {
    if (text.indexOf("token-" + (i * 7)) >= 0) found++;
  }
  return found;
}

const text = build(5000);
const upper = text.toUpperCase();
search(text, 200) + upper.toLowerCase().length + text.split(",").length;
