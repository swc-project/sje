//! Register bytecode VM for SJE.

mod vm;

pub use vm::{PreparedModule, Vm};

use sje_compiler::compile_source;
use sje_runtime::{Heap, JsError, JsResult};
use sje_value::JsValue;

/// Compiles and executes JavaScript `source` on a fresh [`Heap`], returning the
/// completion value and the heap for inspection.
pub fn eval_source(source: &str, filename: &str) -> JsResult<(JsValue, Heap)> {
    let module = compile_source(source, filename).map_err(|e| JsError::syntax_error(e.message))?;
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    let val = vm.run(&mut heap)?;
    Ok((val, heap))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_js(src: &str) -> String {
        let module = compile_source(src, "test.js").unwrap();
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        let val = vm.run(&mut heap).unwrap();
        if !heap.captured_output().is_empty() {
            heap.captured_output().join("\n")
        } else {
            heap.value_to_string(val)
        }
    }

    #[test]
    fn arithmetic_control_flow_and_recursion() {
        assert_eq!(run_js("1 + 2 * 3 - 4 / 2"), "5");

        assert_eq!(
            run_js(
                "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(15);"
            ),
            "610"
        );

        assert_eq!(
            run_js("let sum = 0; for (let i = 1; i <= 100; i++) { sum += i; }\nsum;"),
            "5050"
        );
    }

    #[test]
    fn closures_classes_and_exceptions() {
        assert_eq!(
            run_js(
                "function makeCounter(start) { let n = start; return () => ++n; }\nconst c = makeCounter(10);\nc() + c() + c();"
            ),
            "36"
        );

        assert_eq!(
            run_js(
                "class Point { constructor(x, y) { this.x = x; this.y = y; } sum() { return this.x + this.y; } }\nconst p = new Point(3, 4);\np.sum();"
            ),
            "7"
        );

        assert_eq!(
            run_js(
                "let res = ''; try { throw new Error('boom'); } catch (e) { res = e.message; } finally { res += '!'; }\nres;"
            ),
            "boom!"
        );
    }

    #[test]
    fn arrays_objects_strings_and_builtins() {
        assert_eq!(
            run_js(
                "[1, 2, 3, 4, 5].filter(x => x % 2 === 1).map(x => x * 10).reduce((a, b) => a + b, 0);"
            ),
            "90"
        );

        assert_eq!(
            run_js(
                "const o = { a: 1, b: 2 }; const { a, b } = { ...o, c: 3 }; console.log(a + b, JSON.stringify(o));"
            ),
            "3 {\"a\":1,\"b\":2}"
        );

        assert_eq!(
            run_js("'  Hello, SJE World!  '.trim().toLowerCase().includes('sje');"),
            "true"
        );

        assert_eq!(
            run_js(
                "const m = new Map(); m.set('k', 42); const s = new Set([1, 2, 2, 3]); m.get('k') + s.size;"
            ),
            "45"
        );
    }

    #[test]
    fn bigint_symbols_and_property_descriptors() {
        assert_eq!(
            run_js("const a = 123456789012345678901234567890n; (a * 2n + 10n).toString();"),
            "246913578024691357802469135790"
        );

        assert_eq!(
            run_js(
                "[typeof 1n, Boolean(0n), Boolean(1n), 1n === 1, 1n == 1, 2n ** 10n, BigInt.asIntN(8, 255n), BigInt.asUintN(8, -1n)].join(',');"
            ),
            "bigint,false,true,false,true,1024,-1,255"
        );

        assert_eq!(run_js("let x = 10n; x++; x += 5n; (x << 2n) | 1n;"), "65");

        assert_eq!(
            run_js("let caught = ''; try { 1n + 1; } catch (e) { caught = e.name; }\ncaught;"),
            "TypeError"
        );

        assert_eq!(
            run_js(
                "const s1 = Symbol.for('k'); const s2 = Symbol.for('k'); const o = { [s1]: 99, [Symbol.toStringTag]: 'Custom' }; [s1 === s2, Symbol.keyFor(s1), s1.description, o[s2], Object.prototype.toString.call(o), Object.getOwnPropertySymbols(o).length].join(',');"
            ),
            "true,k,k,99,[object Custom],2"
        );

        assert_eq!(
            run_js(
                "const obj = { _v: 1, get v() { return this._v * 2; }, set v(x) { this._v = x + 1; } }; obj.v = 10; obj.v;"
            ),
            "22"
        );

        assert_eq!(
            run_js(
                "const o = {}; Object.defineProperty(o, 'a', { value: 7, writable: false, enumerable: false, configurable: false }); o.a = 99; [o.a, Object.keys(o).length, Object.getOwnPropertyNames(o).join(','), Object.getOwnPropertyDescriptor(o, 'a').writable].join(',');"
            ),
            "7,0,a,false"
        );

        assert_eq!(
            run_js(
                "const o = { a: 1 }; Object.seal(o); o.b = 2; o.a = 3; [o.a, o.b, Object.isSealed(o), Object.isFrozen(o), Object.isExtensible(o)].join(',');"
            ),
            "3,,true,false,false"
        );

        assert_eq!(
            run_js(
                "const box = { [Symbol.toPrimitive](hint) { return hint === 'string' ? 'hi' : 40; } }; [box + 2, `${box}`].join(',');"
            ),
            "42,hi"
        );

        assert_eq!(
            run_js(
                "const g = Object.groupBy([1, 2, 3, 4], x => x % 2 === 0 ? 'even' : 'odd'); [g.odd.join('-'), g.even.join('-')].join('|');"
            ),
            "1-3|2-4"
        );
    }

    #[test]
    fn control_flow_scoping_and_operators() {
        let out = run_js(
            "let log = ''; function f() { try { log += 't'; return 1; } finally { log += 'f'; } }\n[f(), log].join(',');",
        );
        assert_eq!(out, "1,tf");

        let out = run_js(
            "let log = ''; for (let i = 0; i < 3; i++) { try { if (i === 1) break; log += i; } finally { log += 'F'; } }\nlog;",
        );
        assert_eq!(out, "0FF");

        let out = run_js(
            "let log = ''; try { try { throw 'boom'; } finally { log += 'inner;'; } } catch (e) { log += e; }\nlog;",
        );
        assert_eq!(out, "inner;boom");

        let out = run_js(
            "let hits = 0; const bump = () => ++hits; const o = null; const a = o?.x.y(bump()); const b = o?.[bump()]; [a, b, hits].join(',');",
        );
        assert_eq!(out, ",,0");

        let out = run_js(
            "let hits = 0; let a = 0; let b = 1; let c = null; a &&= ++hits; b ||= ++hits; c ??= 42; [a, b, c, hits].join(',');",
        );
        assert_eq!(out, "0,1,42,0");

        let out = run_js("typeof neverDeclaredBefore;");
        assert_eq!(out, "undefined");

        let out =
            run_js("const x = 1; let err = ''; try { x = 2; } catch (e) { err = e.name; }\nerr;");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "function f() { let before = v; var v = 9; return [before, v].join(','); }\nf();",
        );
        assert_eq!(out, ",9");

        let out = run_js(
            "const fns = []; for (let i = 0; i < 3; i++) { fns.push(() => i); }\nfns.map(f => f()).join(',');",
        );
        assert_eq!(out, "0,1,2");
    }

    #[test]
    fn classes_private_fields_and_semantics() {
        let out = run_js(
            "class Base { #secret = 10; constructor(x) { this.x = x; } getSecret() { return this.#secret; } static check(o) { return #secret in o; } greet() { return 'hi:' + this.x; } }\nclass Sub extends Base { static tag = 'S'; static { Sub.tag += '!'; } constructor(x, y) { super(x); this.y = y; } greet() { return super.greet() + '+' + this.y; } }\nconst s = new Sub(2, 3); [s.greet(), s.getSecret(), Base.check(s), Base.check({}), Sub.tag, s instanceof Base, s instanceof Sub].join(',');",
        );
        assert_eq!(out, "hi:2+3,10,true,false,S!,true,true");

        let out = run_js(
            "class Counter { #n = 0; get val() { return this.#n; } set val(v) { this.#n = v; } #double(x) { return x * 2; } run() { return this.#double(this.#n); } }\nconst c = new Counter(); c.val = 6; [c.val, c.run(), Object.keys(c).length].join(',');",
        );
        assert_eq!(out, "6,12,0");

        let out = run_js(
            "function Foo() { return new.target === Foo; }\n[Foo(), new Foo() instanceof Foo].join(',');",
        );
        assert_eq!(out, "false,true");

        let out = run_js(
            "function sum() { let t = 0; for (let i = 0; i < arguments.length; i++) t += arguments[i]; return t; }\nsum(1, 2, 3, 4);",
        );
        assert_eq!(out, "10");

        let out = run_js(
            "function tag(strs, a, b) { return [strs.join('|'), strs.raw[0], Object.isFrozen(strs), a + b].join(','); }\ntag`a\\nb${10}c${5}`;",
        );
        assert_eq!(out, "a\nb|c|,a\\nb,true,15");

        let out = run_js(
            "const obj = { a: 10, b: 20, [Symbol.unscopables]: { b: true } }; let b = 99; let out = 0; with (obj) { out = a + b; }\nout;",
        );
        assert_eq!(out, "109");

        let out = run_js(
            "const f = new Function('a', 'b', 'return a * b + 1'); [eval('2 + 3 * 4'), f(6, 7)].join(',');",
        );
        assert_eq!(out, "14,43");

        let out = run_js(
            "const log = []; { using a = { [Symbol.dispose]() { log.push('a'); } }; using b = { [Symbol.dispose]() { log.push('b'); } }; log.push('body'); }\nlog.join(',');",
        );
        assert_eq!(out, "body,b,a");

        let out = run_js(
            "const log = []; const ds = new DisposableStack(); ds.defer(() => log.push('first')); ds.defer(() => log.push('second')); ds.dispose(); [log.join(','), ds.disposed].join('|');",
        );
        assert_eq!(out, "second,first|true");

        let out = run_js(
            "const Custom = { [Symbol.hasInstance](x) { return x && x.magic === 7; } }; [{ magic: 7 } instanceof Custom, { magic: 1 } instanceof Custom].join(',');",
        );
        assert_eq!(out, "true,false");
    }
}
