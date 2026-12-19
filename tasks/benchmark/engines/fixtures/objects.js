// Object allocation, property access through hidden classes, and closures.
const log = typeof console !== "undefined" ? console.log : print;

function Point(x, y) {
  this.x = x;
  this.y = y;
}

Point.prototype.add = function (other) {
  return new Point(this.x + other.x, this.y + other.y);
};

function walk(n) {
  let p = new Point(0, 0);
  const step = new Point(1, 2);
  for (let i = 0; i < n; i++) p = p.add(step);
  return p.x + p.y;
}

function counter() {
  let count = 0;
  return function () {
    count += 1;
    return count;
  };
}

function closures(n) {
  const next = counter();
  let last = 0;
  for (let i = 0; i < n; i++) last = next();
  return last;
}

function shapes(n) {
  const objects = [
    { a: 1, b: 2 },
    { b: 3, a: 4 },
    { a: 5, b: 6, c: 7 },
    { c: 8, a: 9, b: 10 },
  ];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const o = objects[i & 3];
    sum = (sum + o.a + o.b) | 0;
  }
  return sum;
}

log(walk(2000000), closures(5000000), shapes(5000000));
