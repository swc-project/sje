// Array building, higher-order methods, and sorting.
const log = typeof console !== "undefined" ? console.log : print;

function random(seed) {
  let state = seed;
  return function () {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    return state;
  };
}

let total = 0;
for (let round = 0; round < 20; round++) {
  const next = random(round + 1);
  const values = [];
  for (let i = 0; i < 50000; i++) values.push(next() % 100000);
  const doubled = values.map(function (v) {
    return v * 2;
  });
  const even = doubled.filter(function (v) {
    return v % 4 === 0;
  });
  total += even.reduce(function (a, b) {
    return (a + b) | 0;
  }, 0);
  const sorted = values.slice().sort(function (a, b) {
    return a - b;
  });
  total = (total + sorted[0] + sorted[sorted.length - 1] + sorted.indexOf(sorted[100])) | 0;
}
log(total);
