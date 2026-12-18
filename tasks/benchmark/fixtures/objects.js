// Object allocation, property access through hidden classes, and closures.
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

function records(n) {
  const list = [];
  for (let i = 0; i < n; i++) list.push({ id: i, name: "item" + i, score: i % 97 });
  let total = 0;
  for (let i = 0; i < list.length; i++) total += list[i].score;
  return total;
}

walk(50000) + closures(50000) + records(20000);
