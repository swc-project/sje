// Recursive calls with small-integer arithmetic.
const log = typeof console !== "undefined" ? console.log : print;

function fib(n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}

log(fib(30));
