// Integer and floating-point arithmetic in nested loops.
const log = typeof console !== "undefined" ? console.log : print;

function mix(n) {
  let s = 0;
  for (let i = 0; i < n; i++) {
    s = (s + ((i * 3) ^ (i >> 1))) | 0;
  }
  return s;
}

function sieve(n) {
  const flags = [];
  for (let i = 0; i <= n; i++) flags.push(true);
  let count = 0;
  for (let i = 2; i <= n; i++) {
    if (flags[i]) {
      count++;
      for (let j = i * 2; j <= n; j += i) flags[j] = false;
    }
  }
  return count;
}

function mandelbrot(size) {
  let inside = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cr = (2 * x) / size - 1.5;
      const ci = (2 * y) / size - 1;
      let zr = 0;
      let zi = 0;
      let escaped = false;
      for (let i = 0; i < 50; i++) {
        const t = zr * zr - zi * zi + cr;
        zi = 2 * zr * zi + ci;
        zr = t;
        if (zr * zr + zi * zi > 4) {
          escaped = true;
          break;
        }
      }
      if (!escaped) inside++;
    }
  }
  return inside;
}

log(mix(5000000), sieve(1000000), mandelbrot(400));
