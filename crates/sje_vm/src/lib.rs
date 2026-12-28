//! Register bytecode VM for SJE.
//!
//! Use [`Heap::with_limits`] to bound VM execution. Host termination bypasses
//! JavaScript catch handlers. Discard the VM and heap after termination.
//! The budgets apply to the VM. Generated native code has no instruction
//! or cancellation checkpoints.
//!
//! ```
//! use sje_compiler::compile_source;
//! use sje_runtime::{ExecutionLimits, Heap, TerminationReason};
//! use sje_vm::Vm;
//!
//! let mut heap = Heap::with_limits(ExecutionLimits {
//!     instructions: Some(1000),
//!     ..Default::default()
//! });
//! let module = compile_source("while (true) {}", "plugin.js").unwrap();
//! let mut vm = Vm::new(module, &mut heap);
//! assert!(vm.run(&mut heap).is_err());
//! assert_eq!(heap.termination_reason(), Some(TerminationReason::Instructions));
//! ```

mod loader;
mod module_record;
mod packed;
mod vm;

pub use loader::{FileSystemLoader, HostModule, MemoryLoader, ModuleLoader, ModuleSource};
pub use vm::{
    GlobalCacheEntry, NO_PURE_CTOR, PreparedFuncMeta, PreparedModule, PureCtorFastPath, Vm, VmIc,
    class_constructor_call_error,
};

use sje_compiler::compile_source;
use sje_runtime::{Heap, JsError, JsResult};
use sje_value::JsValue;

/// Compiles and executes JavaScript `source` on a fresh [`Heap`], returning the
/// completion value and the heap for inspection.
pub fn eval_source(source: &str, filename: &str) -> JsResult<(JsValue, Heap)> {
    let module =
        compile_source(source, filename).map_err(|e| JsError::syntax_error(e.to_string()))?;
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    vm.set_script_referrer(filename);
    let val = vm.run(&mut heap)?;
    Ok((val, heap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sje_runtime::{CancellationToken, ExecutionLimits, TerminationReason};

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

    fn run_js_with_temp_root_gc(src: &str) -> String {
        let module = compile_source(src, "test.js").unwrap();
        let mut heap = Heap::new();
        heap.set_gc_threshold(8);
        let mut vm = Vm::new(module, &mut heap);
        let val = vm.run(&mut heap).unwrap();
        assert!(heap.gc_collections > 0);
        assert_eq!(heap.temp_roots_mark(), 0);
        heap.value_to_string(val)
    }

    fn run_js_err_name(src: &str) -> String {
        run_js(&format!(
            "let err = ''; try {{ {src} }} catch (e) {{ err = e.name; }}\nerr;"
        ))
    }

    fn run_js_err(src: &str) -> String {
        run_js(&format!("try {{ {src}; 'ok'; }} catch (e) {{ e.name; }}"))
    }

    fn run_strict_err(src: &str) -> String {
        run_js(&format!(
            "'use strict';\ntry {{ {src}; 'ok'; }} catch (e) {{ e.name; }}"
        ))
    }

    /// Runs `src` with a native stack limit that fits the 2 MiB stack of a test thread.
    fn run_js_small_stack(src: &str) -> String {
        let module = compile_source(src, "test.js").unwrap();
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        vm.set_native_stack_limit(1024 * 1024);
        vm.run(&mut heap).unwrap();
        heap.captured_output().join("\n")
    }

    fn run_js_gc(src: &str, gc_threshold: usize) -> (String, usize) {
        let module = compile_source(src, "test_gc.js").unwrap();
        let mut heap = Heap::new();
        heap.set_gc_threshold(gc_threshold);
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        let val = vm.run(&mut heap).unwrap();
        let out = if !heap.captured_output().is_empty() {
            heap.captured_output().join("\n")
        } else {
            heap.value_to_string(val)
        };
        (out, heap.gc_collections)
    }

    /// Runs `src` with a collection after `units` more allocation units than
    /// the heap and VM setup charged, and returns the output and collection count.
    fn run_js_gc_after_setup(src: &str, units: usize) -> (String, usize) {
        let module = compile_source(src, "test_gc.js").unwrap();
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        heap.set_gc_threshold(heap.alloc_since_gc + units);
        let val = vm.run(&mut heap).unwrap();
        (heap.value_to_string(val), heap.gc_collections)
    }

    fn limited_vm(src: &str, limits: ExecutionLimits) -> (Vm, Heap) {
        let module = compile_source(src, "limit.js").unwrap();
        let mut heap = Heap::with_limits(limits);
        heap.enable_output_capture();
        (Vm::new(module, &mut heap), heap)
    }

    fn terminated(src: &str, limits: ExecutionLimits) -> TerminationReason {
        let (mut vm, mut heap) = limited_vm(src, limits);
        assert!(vm.run(&mut heap).is_err());
        assert!(heap.captured_output().is_empty());
        heap.termination_reason().unwrap()
    }

    #[test]
    fn instruction_budget() {
        let limits = ExecutionLimits {
            instructions: Some(200),
            ..Default::default()
        };
        let stop = |src| terminated(src, limits.clone());
        let reason = stop("try { for (;;) {} } catch { console.log(1) }");
        assert_eq!(reason, TerminationReason::Instructions);

        let reason = stop("eval('while (true) {}')");
        assert_eq!(reason, TerminationReason::Instructions);

        let reason = stop("Promise.resolve().then(() => { for (;;) {} })");
        assert_eq!(reason, TerminationReason::Instructions);

        let reason = stop("(async () => { for (;;) {} })()");
        assert_eq!(reason, TerminationReason::Instructions);

        let module = sje_compiler::compile_module_source("for (;;) {}", "entry.mjs").unwrap();
        let mut heap = Heap::with_limits(limits);
        let mut vm = Vm::new(module, &mut heap);
        assert!(vm.run_module(&mut heap, "entry.mjs").is_err());
        assert_eq!(
            heap.termination_reason(),
            Some(TerminationReason::Instructions)
        );
    }

    #[test]
    fn execution_boundaries() {
        let limits = ExecutionLimits {
            instructions: Some(0),
            ..Default::default()
        };
        let reason = terminated("console.log(1)", limits);
        assert_eq!(reason, TerminationReason::Instructions);

        let limits = ExecutionLimits {
            call_depth: Some(0),
            ..Default::default()
        };
        let reason = terminated("1", limits);
        assert_eq!(reason, TerminationReason::CallDepth);

        let limits = ExecutionLimits {
            call_depth: Some(1),
            ..Default::default()
        };
        let (mut vm, mut heap) = limited_vm("try { throw 1 } catch (e) { e + 1 }", limits);
        assert_eq!(vm.run(&mut heap).unwrap().as_i32(), Some(2));
        assert_eq!(heap.termination_reason(), None);
    }

    #[test]
    fn cancellation() {
        use std::sync::{OnceLock, mpsc};
        use std::time::Duration;

        static STARTED: OnceLock<mpsc::Sender<()>> = OnceLock::new();
        let token = CancellationToken::default();
        let limits = ExecutionLimits {
            cancellation: Some(token.clone()),
            ..Default::default()
        };
        let src = "try { started(); for (;;) {} } catch { console.log(1) }";
        let (mut vm, mut heap) = limited_vm(src, limits);
        let (tx, rx) = mpsc::channel();
        STARTED.set(tx).unwrap();
        let started = heap.register_native_fn("started", 0, |_, _, _, _| {
            STARTED.get().unwrap().send(()).unwrap();
            Ok(JsValue::UNDEFINED)
        });
        heap.set_global("started", JsValue::from_native_fn_id(started));
        let worker = std::thread::spawn(move || {
            rx.recv_timeout(Duration::from_secs(10)).unwrap();
            token.cancel();
        });
        let result = vm.run(&mut heap);
        worker.join().unwrap();
        assert!(result.is_err());
        assert_eq!(
            heap.termination_reason(),
            Some(TerminationReason::Cancelled)
        );
        assert!(heap.captured_output().is_empty());
    }

    #[test]
    fn call_depth() {
        let limits = ExecutionLimits {
            call_depth: Some(4),
            ..Default::default()
        };
        let stop = |src| terminated(src, limits.clone());
        let reason = stop("function f() { f() } try { f() } catch { console.log(1) }");
        assert_eq!(reason, TerminationReason::CallDepth);

        let reason = stop("function f(...a) { f(...a) } f(1)");
        assert_eq!(reason, TerminationReason::CallDepth);

        let reason = stop("function* g() { yield g().next() } g().next()");
        assert_eq!(reason, TerminationReason::CallDepth);
    }

    #[test]
    fn native_recursion_depth() {
        let out = run_js_small_stack(
            "try { var o = { get a() { return this.a } }; o.a } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "try { function f() { [1].map(f) } f() } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "try { var p = new Proxy({}, { get(t, k, r) { return r[k] } }); p.x } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "try { function f() { f.call() } f() } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "try { var o = { toString() { return '' + o } }; '' + o } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "try { function f() { [2, 1].sort(f) } f() } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "var d = 0; function f() { d++; if (d < 10) [1].forEach(f) } f(); console.log(d)",
        );
        assert_eq!(out, "10");
    }

    #[test]
    fn async_and_generator_recursion_depth() {
        let out = run_js_small_stack(
            "async function f(n) { if (n) await f(n - 1); return n } f(100000).catch(e => console.log(e.name))",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "async function f(n) { if (n) await f(n - 1); return n } f(10).then(v => console.log(v))",
        );
        assert_eq!(out, "10");

        let out = run_js_small_stack(
            "function* g(n) { if (n) yield* g(n - 1); else yield 1 } try { [...g(100000)] } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_small_stack(
            "function* g(n) { if (n) yield* g(n - 1); else yield 1 } console.log([...g(10)].length)",
        );
        assert_eq!(out, "1");

        let out = run_js_small_stack(
            "function* g(n) { if (n) { yield g(n - 1).next().value } else yield 1 } try { g(100000).next() } catch (e) { console.log(e.name) }",
        );
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn microtask_budget() {
        let limits = ExecutionLimits {
            microtasks: Some(2),
            ..Default::default()
        };
        let src = "function f() { console.log(1); queueMicrotask(f) } queueMicrotask(f)";
        let (mut vm, mut heap) = limited_vm(src, limits.clone());
        assert!(vm.run(&mut heap).is_err());
        assert_eq!(
            heap.termination_reason(),
            Some(TerminationReason::Microtasks)
        );
        assert_eq!(heap.captured_output(), ["1", "1"]);
        assert!(heap.drain_microtasks(&mut vm).is_err());
        assert_eq!(heap.captured_output(), ["1", "1"]);

        let reason = terminated("function f() { Promise.resolve().then(f) } f()", limits);
        assert_eq!(reason, TerminationReason::Microtasks);
    }

    fn run_script_failed(src: &str) -> (bool, Vec<String>) {
        let module = compile_source(src, "test.js").unwrap();
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        let failed = vm.run(&mut heap).is_err();
        (failed, heap.captured_output().to_vec())
    }

    #[rustfmt::skip]
    #[test]
    fn microtask_exceptions() {
        let (failed, output) = run_script_failed("queueMicrotask(() => { throw new Error('boom') }); queueMicrotask(() => console.log('later'))");
        assert!(failed);
        assert!(output.is_empty());

        let (failed, output) = run_script_failed("queueMicrotask(() => { try { throw 1 } catch (e) { console.log('caught') } })");
        assert!(!failed);
        assert_eq!(output, ["caught"]);

        let (failed, output) = run_script_failed("Promise.resolve({ then() { throw 1 } }).catch(() => console.log('rejected'))");
        assert!(!failed);
        assert_eq!(output, ["rejected"]);
    }

    #[test]
    fn completion_value_survives_microtask_gc() {
        let churn = "Promise.resolve().then(() => { for (let i = 0; i < 64; i++) globalThis.sink = { i }; });";

        let out = run_js_with_temp_root_gc(&format!("{churn} [1, 2, 3];"));
        assert_eq!(out, "1,2,3");

        let out = run_js_with_temp_root_gc(&format!("{churn} ({{ marker: 1 }});"));
        assert_eq!(out, "[object Object]");

        let out = run_js_with_temp_root_gc(&format!("{churn} (() => 7);"));
        assert!(out.starts_with("function"));
    }

    #[test]
    fn join_separator_survives_gc() {
        let churn = "for (let i = 0; i < 64; i++) globalThis.sink = { i, s: 's' + i };";
        let el = format!("{{ toString() {{ {churn} return 'e'; }} }}");
        let sep = "{ toString() { return 'a-' + 'b'.repeat(2); } }";

        let out = run_js_with_temp_root_gc(&format!("[{el}, {el}, {el}].join({sep});"));
        assert_eq!(out, "ea-bbea-bbe");

        let out = run_js_with_temp_root_gc(&format!(
            "Array.prototype.join.call({{ length: 3, 0: {el}, 1: {el}, 2: {el} }}, {sep});"
        ));
        assert_eq!(out, "ea-bbea-bbe");
    }

    #[test]
    fn container_growth_triggers_collection() {
        let (out, gcs) = run_js_gc_after_setup(
            "function f() { const m = new Map(); for (let i = 0; i < 1000; i++) m.set(i, 1); return m.size; } let n = 0; for (let r = 0; r < 4; r++) n += f(); n",
            100,
        );
        assert_eq!(out, "4000");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc_after_setup(
            "function f() { const s = new Set(); for (let i = 0; i < 1000; i++) s.add(i); return s.size; } let n = 0; for (let r = 0; r < 4; r++) n += f(); n",
            100,
        );
        assert_eq!(out, "4000");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc_after_setup(
            "function f() { const a = []; for (let i = 0; i < 4000; i++) a.push(i); return a.length; } let n = 0; for (let r = 0; r < 4; r++) n += f(); n",
            20,
        );
        assert_eq!(out, "16000");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc_after_setup(
            "function f() { const a = []; for (let i = 0; i < 4000; i++) a[i] = i; return a.length; } let n = 0; for (let r = 0; r < 4; r++) n += f(); n",
            20,
        );
        assert_eq!(out, "16000");
        assert!(gcs > 0);

        let (out, _) = run_js_gc_after_setup(
            "const keep = new Map(); for (let i = 0; i < 1000; i++) keep.set(i, i * 2); function f() { const m = new Map(); for (let i = 0; i < 1000; i++) m.set(i, 1); return m.size; } for (let r = 0; r < 4; r++) f(); let bad = 0; for (let i = 0; i < 1000; i++) if (keep.get(i) !== i * 2) bad++; bad",
            100,
        );
        assert_eq!(out, "0");
    }

    #[test]
    fn heap_budget() {
        let limits = ExecutionLimits {
            heap_bytes: Some(4096),
            ..Default::default()
        };
        let stop = |src| terminated(src, limits.clone());
        let src = "for (let i = 0; i < 1000; i++) { ({ i }) }";
        let (mut vm, mut heap) = limited_vm(src, limits.clone());
        heap.set_gc_threshold(1);
        assert!(vm.run(&mut heap).is_err());
        assert!(heap.gc_collections > 0);
        assert_eq!(
            heap.termination_reason(),
            Some(TerminationReason::HeapBytes)
        );

        let reason = stop("try { new Uint8Array(65536) } catch { console.log(1) }");
        assert_eq!(reason, TerminationReason::HeapBytes);

        let reason = stop("new ArrayBuffer(0, {maxByteLength: 65536}).resize(65536)");
        assert_eq!(reason, TerminationReason::HeapBytes);

        let reason = stop("'x'.repeat(65536)");
        assert_eq!(reason, TerminationReason::HeapBytes);

        let reason = stop("let a = []; for (let i = 0; i < 1000; i++) a.push(i)");
        assert_eq!(reason, TerminationReason::HeapBytes);

        let reason = stop("const a = []; a[65536] = 1");
        assert_eq!(reason, TerminationReason::HeapBytes);

        let reason = stop("function f() {} for (let i = 0; i < 500; i++) queueMicrotask(f)");
        assert_eq!(reason, TerminationReason::HeapBytes);

        let reason = stop("const m = new Map(); for (let i = 0; i < 1000; i++) m.set(i, i)");
        assert_eq!(reason, TerminationReason::HeapBytes);

        let limits = ExecutionLimits {
            heap_bytes: Some(40_000),
            ..Default::default()
        };
        let (mut vm, mut heap) = limited_vm(
            "const a = Array(2000).fill(0); Array.from(a).length",
            limits,
        );
        assert_eq!(vm.run(&mut heap).unwrap().as_i32(), Some(2000));

        let limits = ExecutionLimits {
            heap_bytes: Some(25_000),
            ..Default::default()
        };
        let (mut vm, mut heap) = limited_vm("'x'.padEnd(10000, '\\u00e9').length", limits);
        assert_eq!(vm.run(&mut heap).unwrap().as_i32(), Some(10000));
    }

    #[test]
    fn execution_after_termination() {
        let limits = ExecutionLimits {
            microtasks: Some(1),
            ..Default::default()
        };
        let src = "console.log('run'); queueMicrotask(() => console.log(1))";
        let (mut vm, mut heap) = limited_vm(src, limits.clone());
        assert!(vm.run(&mut heap).is_ok());
        assert!(vm.run(&mut heap).is_err());
        assert_eq!(
            heap.termination_reason(),
            Some(TerminationReason::Microtasks)
        );
        assert!(vm.run(&mut heap).is_err());
        assert_eq!(heap.captured_output(), ["run", "1", "run"]);

        let (mut vm, mut heap) = limited_vm("40 + 2", limits);
        assert_eq!(vm.run(&mut heap).unwrap().as_i32(), Some(42));
        assert_eq!(heap.termination_reason(), None);
    }

    #[test]
    fn console_value_format() {
        let out = run_js("console.log([], [[]], {a: []}, [[], []])");
        assert_eq!(out, "[] [ [] ] { a: [] } [ [], [] ]");

        let out = run_js("console.log([1, 2], ['a'], {})");
        assert_eq!(out, "[ 1, 2 ] [ 'a' ] {}");

        let out = run_js("console.log(-0, [-0], 0)");
        assert_eq!(out, "-0 [ -0 ] 0");

        let out = run_js("console.log([1, , 3], [, ,])");
        assert_eq!(out, "[ 1, <1 empty item>, 3 ] [ <2 empty items> ]");

        let out = run_js("console.log(new Map([[1, 'a']]), new Map())");
        assert_eq!(out, "Map(1) { 1 => 'a' } Map(0) {}");

        let out = run_js("console.log(new Set([1, 'a']), new Set())");
        assert_eq!(out, "Set(2) { 1, 'a' } Set(0) {}");

        let out = run_js("console.log(new Date(0), new Date(NaN))");
        assert_eq!(out, "1970-01-01T00:00:00.000Z Invalid Date");

        let out = run_js("console.log(/a+/g, new RegExp('a/b'), new RegExp(''))");
        assert_eq!(out, "/a+/g /a\\/b/ /(?:)/");

        let out = run_js("const d = new Date(0); d.tag = 'saved'; console.log(d)");
        assert_eq!(out, "1970-01-01T00:00:00.000Z { tag: 'saved' }");

        let out = run_js("const r = /a/g; r.tag = 1; console.log(r)");
        assert_eq!(out, "/a/g { tag: 1 }");

        let out = run_js("const p = Promise.resolve(1); p.tag = 2; console.log(p)");
        assert_eq!(out, "Promise { 1, tag: 2 }");

        let out = run_js("const n = new Number(3); n.tag = 'x'; console.log(n)");
        assert_eq!(out, "[Number: 3] { tag: 'x' }");

        let out = run_js("console.log(Promise.resolve(1), new Promise(() => {}))");
        assert_eq!(out, "Promise { 1 } Promise { <pending> }");

        let out = run_js(
            "class P { constructor() { this.x = 1 } }; console.log(new P(), new (class Q {}))",
        );
        assert_eq!(out, "P { x: 1 } Q {}");

        let out =
            run_js("console.log(Object.create(null), Object.assign(Object.create(null), {a: 1}))");
        assert_eq!(
            out,
            "[Object: null prototype] {} [Object: null prototype] { a: 1 }"
        );

        let out = run_js("console.log(new Boolean(true), new Number(3), new String('s'))");
        assert_eq!(out, "[Boolean: true] [Number: 3] [String: 's']");

        let out = run_js("console.log({ f() {}, g: () => 1 }, Object)");
        assert_eq!(
            out,
            "{ f: [Function: f], g: [Function: g] } [Function: Object]"
        );

        let out = run_js("console.log({ get x() { return 1 } }, { set y(v) {} })");
        assert_eq!(out, "{ x: [Getter] } { y: [Setter] }");

        let out = run_js(
            "console.log({ get z() { return 1 }, set z(v) {} }, { a: { get b() { return 2 } } })",
        );
        assert_eq!(out, "{ z: [Getter/Setter] } { a: { b: [Getter] } }");

        let out = run_js(
            "const o = {}; Object.defineProperty(o, 'a', { get() { return 5 }, enumerable: true }); console.log(o, { a: 1, b: undefined, c: 's' })",
        );
        assert_eq!(out, "{ a: [Getter] } { a: 1, b: undefined, c: 's' }");
    }

    #[test]
    fn console_nested_strings() {
        let out = run_js(r#"console.log(["a'b", "a\nb"], "a'b", ["abc"])"#);
        assert_eq!(out, r#"[ "a'b", 'a\nb' ] a'b [ 'abc' ]"#);

        let out = run_js(r#"console.log(["x\\y", "p\"q'r", "'\"`", "'\"${"])"#);
        assert_eq!(out, r#"[ 'x\\y', `p"q'r`, '\'"`', '\'"${' ]"#);

        let out = run_js(r#"console.log(["\x01", "\b\t\f\r\v\x7f\x9f", "\xa0é😀"])"#);
        assert_eq!(
            out,
            "[ '\\x01', '\\b\\t\\f\\r\\x0B\\x7F\\x9F', '\u{a0}é😀' ]"
        );

        let out = run_js(r#"console.log(["\ud83d", "x\udc00'"])"#);
        assert_eq!(out, r#"[ '\ud83d', "x\udc00'" ]"#);

        let out = run_js(r#"console.log(new Map([["a'b", 1]]), new Set(["d'"]), { a: "v'" })"#);
        assert_eq!(out, r#"Map(1) { "a'b" => 1 } Set(1) { "d'" } { a: "v'" }"#);

        let out = run_js(r#"console.log(Promise.resolve("it's"), new String("w'"))"#);
        assert_eq!(out, r#"Promise { "it's" } [String: "w'"]"#);
    }

    #[test]
    fn console_property_keys() {
        let out = run_js("console.log({ 'content-type': 'json', b: 1, ok_id: 3, _x: 4, A1: 5 })");
        assert_eq!(
            out,
            "{ 'content-type': 'json', b: 1, ok_id: 3, _x: 4, A1: 5 }"
        );

        let out = run_js("console.log({ 'a b': 1, '1x': 2, '': 5, 10: 'n' })");
        assert_eq!(out, "{ '10': 'n', 'a b': 1, '1x': 2, '': 5 }");

        let out = run_js(r#"console.log({ "it's": 1, 'a\\b': 6, 'x\ny': 7 })"#);
        assert_eq!(out, r#"{ "it's": 1, 'a\\b': 6, 'x\ny': 7 }"#);

        let out = run_js("console.log({ $d: 8, 'é': 9 }, [{ 'x-y': true }])");
        assert_eq!(out, "{ '$d': 8, 'é': 9 } [ { 'x-y': true } ]");

        let out = run_js(
            "console.log(Object.defineProperty({}, 'x-y', { get() { return 1 }, enumerable: true }))",
        );
        assert_eq!(out, "{ 'x-y': [Getter] }");
    }

    #[test]
    fn console_binary_data() {
        let out = run_js("console.log(new Uint8Array([1, 2, 3]), new Uint8Array(0))");
        assert_eq!(out, "Uint8Array(3) [ 1, 2, 3 ] Uint8Array(0) []");

        let out = run_js("console.log(new Int8Array([-1]), new Uint8ClampedArray([300]))");
        assert_eq!(out, "Int8Array(1) [ -1 ] Uint8ClampedArray(1) [ 255 ]");

        let out = run_js("console.log(new Int16Array([-2]), new Uint16Array([65535]))");
        assert_eq!(out, "Int16Array(1) [ -2 ] Uint16Array(1) [ 65535 ]");

        let out = run_js("console.log(new Int32Array([-3]), new Uint32Array([4294967295]))");
        assert_eq!(out, "Int32Array(1) [ -3 ] Uint32Array(1) [ 4294967295 ]");

        let out = run_js(
            "console.log(new Float16Array([0.5]), new Float32Array([1.5, -0]), new Float64Array([NaN]))",
        );
        assert_eq!(
            out,
            "Float16Array(1) [ 0.5 ] Float32Array(2) [ 1.5, -0 ] Float64Array(1) [ NaN ]"
        );

        let out = run_js("console.log(new BigInt64Array([-1n]), new BigUint64Array([1n]))");
        assert_eq!(out, "BigInt64Array(1) [ -1n ] BigUint64Array(1) [ 1n ]");

        let out = run_js("console.log([new Uint8Array([1, 2])], { a: new Uint8Array([1]) })");
        assert_eq!(out, "[ Uint8Array(2) [ 1, 2 ] ] { a: Uint8Array(1) [ 1 ] }");

        let out = run_js("const t = new Uint8Array(1); t.tag = 'x'; console.log(t)");
        assert_eq!(out, "Uint8Array(1) [ 0, tag: 'x' ]");

        let out = run_js("console.log(new Uint8Array([1, 2, 3, 4]).subarray(1, 3))");
        assert_eq!(out, "Uint8Array(2) [ 2, 3 ]");

        let out = run_js("class Sub extends Uint8Array {} console.log(new Sub(1))");
        assert_eq!(out, "Sub(1) [Uint8Array] [ 0 ]");

        let out = run_js("console.log(Object.setPrototypeOf(new Uint8Array(1), null))");
        assert_eq!(out, "[Uint8Array(1): null prototype] [ 0 ]");

        let out = run_js("console.log(new Uint8Array([1, 255]).buffer, new ArrayBuffer(0))");
        assert_eq!(
            out,
            "ArrayBuffer { [Uint8Contents]: <01 ff>, [byteLength]: 2 } ArrayBuffer { [Uint8Contents]: <>, [byteLength]: 0 }"
        );

        let out = run_js("console.log(new SharedArrayBuffer(1))");
        assert_eq!(
            out,
            "SharedArrayBuffer { [Uint8Contents]: <00>, [byteLength]: 1 }"
        );

        let out = run_js("console.log(new DataView(new ArrayBuffer(2), 1))");
        assert_eq!(
            out,
            "DataView { [byteLength]: 1, [byteOffset]: 1, [buffer]: ArrayBuffer { [Uint8Contents]: <00 00>, [byteLength]: 2 } }"
        );

        let out = run_js(
            "const b = new ArrayBuffer(1); const t = new Uint8Array(b); b.transfer(); console.log(b, t)",
        );
        assert_eq!(
            out,
            "ArrayBuffer { (detached), [byteLength]: 0 } Uint8Array(0) []"
        );

        let out = run_js("console.log(new Uint8Array(101))");
        assert!(out.ends_with(" 0, ... 1 more item ]"));

        let out = run_js("console.log(new ArrayBuffer(102))");
        assert!(out.ends_with(" 00 ... 2 more bytes>, [byteLength]: 102 }"));
    }

    #[test]
    fn console_error_accessors() {
        let out = run_js(
            "class V extends Error { get name() { return 'V'; } }; console.log(new V('bad'))",
        );
        assert_eq!(out, "V: bad");

        let out =
            run_js("class M extends Error { get message() { return 'G'; } }; console.log(new M())");
        assert_eq!(out, "Error: G");

        let out = run_js(
            "class E extends Error { constructor(m) { super(m); this.name = 'E'; } }; console.log(new E('x'))",
        );
        assert_eq!(out, "E: x");

        let out = run_js("console.log(new Error('plain'))");
        assert_eq!(out, "Error: plain");
    }

    #[test]
    fn console_group_indentation() {
        let out = run_js(
            "console.group('G'); console.log('a\\nb'); console.error('c\\nd'); console.groupEnd()",
        );
        assert_eq!(out, "G\n  a\n  b\n  c\n  d");

        let out = run_js(
            "console.group('O'); console.group('I'); console.log('x', 'p\\nq'); console.groupEnd(); console.groupEnd()",
        );
        assert_eq!(out, "O\n  I\n    x p\n    q");

        let out = run_js(
            "console.log('a\\nb'); console.group('G'); console.log('c'); console.groupEnd(); console.log('d')",
        );
        assert_eq!(out, "a\nb\nG\n  c\nd");
    }

    #[test]
    fn console_operations() {
        let out = run_js("Object.prototype.toString.call(console)");
        assert_eq!(out, "[object console]");

        let out = run_js(
            "console.group('g'); console.groupCollapsed(); console.debug('x'); console.groupEnd(); console.dir({a:1}); console.groupEnd(); console.dirxml('y')",
        );
        assert_eq!(out, "g\n    x\n  { a: 1 }\ny");

        let out = run_js(
            "console.count(); console.count(); console.count('x'); console.countReset(); console.count()",
        );
        assert_eq!(out, "default: 1\ndefault: 2\nx: 1\ndefault: 1");

        let out = run_js("console.count({toString(){return 'x'}}); console.count('x')");
        assert_eq!(out, "x: 1\nx: 2");

        let out = run_js_err_name("console.countReset({toString(){throw new RangeError()}})");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("console.timeLog(Symbol())");
        assert_eq!(out, "TypeError");

        let out = run_js("console.time('t'); console.timeLog('t'); console.timeEnd('t')");
        assert_eq!(out.lines().count(), 2);
        assert!(
            out.lines()
                .all(|line| line.starts_with("t: ") && line.ends_with("ms"))
        );

        let out = run_js("console.table([42])");
        assert!(out.contains("42"));

        let out = run_js("console.table({get total(){return 42}})");
        assert_eq!(out, "(index) | Values\ntotal | 42");

        let out = run_js("console.table({get a(){delete this.b; return 1}, b: 2})");
        assert_eq!(out, "(index) | Values\na | 1");

        let out = run_js_err_name("console.table({get x(){throw new RangeError()}})");
        assert_eq!(out, "RangeError");

        let out = run_js("console.table(new Uint8Array([42, 7]))");
        assert_eq!(out, "(index) | Values\n0 | 42\n1 | 7");

        let out = run_js("console.table(Object.assign(new Int8Array([-1]), {tag: 3}))");
        assert_eq!(out, "(index) | Values\n0 | -1\ntag | 3");

        let out = run_js("console.table([{name:'Ada', age:36}], ['name'])");
        assert_eq!(out, "(index) | name\n0 | Ada");

        let out = run_js("console.table({r:{x:1, get y(){return 2}}}, ['y','z','x'])");
        assert_eq!(out, "(index) | y | z | x\nr | 2 |  | 1");

        let out = run_js("console.table([{get x(){throw 1}, y:2}], ['y','y'])");
        assert_eq!(out, "(index) | y\n0 | 2");

        let out = run_js("console.table([[1,2]], new Set([1]))");
        assert_eq!(out, "(index) | 1\n0 | 2");

        let (out, _) = run_js_gc("console.table({get a(){return {x:1}}}, ['x'])", 1);
        assert_eq!(out, "(index) | x\na | 1");

        let out = run_js("console.table([{x:1}], [])");
        assert_eq!(out, "(index)\n0");

        let out = run_js_err_name("console.table([], [Symbol()])");
        assert_eq!(out, "TypeError");

        let out = run_js("console.clear(); console.trace('m')");
        assert!(out.starts_with("Trace"));
    }

    #[test]
    fn math_argument_conversion() {
        let out = run_js("Math.abs({valueOf() { return -2; }})");
        assert_eq!(out, "2");

        let out = run_js_err_name("Math.floor({valueOf() { throw new RangeError(); }})");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Math.max(NaN, Symbol())");
        assert_eq!(out, "TypeError");

        let out = run_js("Math.min(new Date(5), new Date(2))");
        assert_eq!(out, "2");

        let out = run_js_err_name("Math.pow(1n, 2n)");
        assert_eq!(out, "TypeError");

        let out = run_js("Math.atan2(new Date(0), 1)");
        assert_eq!(out, "0");

        let out = run_js("Math.imul(new Date(3), 2)");
        assert_eq!(out, "6");

        let out = run_js("Math.clz32(new Date(1))");
        assert_eq!(out, "31");

        let out = run_js("Math.fround({valueOf() { return 1.5; }})");
        assert_eq!(out, "1.5");

        let out = run_js("Math.sign(new Date(-3))");
        assert_eq!(out, "-1");
    }

    #[test]
    fn math_hypot() {
        let result = run_js("Math.abs(Math.hypot(1e308, 1e308) / 1e308 - Math.SQRT2) < 1e-15");
        assert_eq!(result, "true");

        let result = run_js("Math.abs(Math.hypot(3e-300, 4e-300) / 1e-300 - 5) < 1e-14");
        assert_eq!(result, "true");

        let result = run_js("Math.hypot(1.3e308, 1.3e308, NaN)");
        assert_eq!(result, "NaN");

        let result = run_js("Math.hypot(-Infinity, NaN)");
        assert_eq!(result, "Infinity");

        let result = run_js("Math.hypot(NaN, Infinity)");
        assert_eq!(result, "Infinity");

        let result = run_js_err_name("Math.hypot(Infinity, Symbol())");
        assert_eq!(result, "TypeError");

        let result = run_js("Math.hypot(3, 4)");
        assert_eq!(result, "5");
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
    fn numeric_arithmetic() {
        fn eval(expr: &str, args: &str) -> String {
            run_js(&format!("function f(a, b) {{ return {expr}; }}\nf({args})"))
        }

        let result = eval("a + b", "1.5, -0.25");
        assert_eq!(result, "1.25");

        let result = eval("a - b", "1.5, -0.25");
        assert_eq!(result, "1.75");

        let result = eval("a + b", "1, 0.5");
        assert_eq!(result, "1.5");

        let result = eval("a * b", "1.5, -0.5");
        assert_eq!(result, "-0.75");

        let result = eval("Object.is(a * b, -0)", "-0, 0.5");
        assert_eq!(result, "true");

        let result = eval("Number.isNaN(a * b)", "Infinity, -0");
        assert_eq!(result, "true");

        let result = eval("a * b", "3, 0.5");
        assert_eq!(result, "1.5");

        let result = eval("a * b", "'4', 0.5");
        assert_eq!(result, "2");

        let result = eval("a + b", "2147483647, 1");
        assert_eq!(result, "2147483648");

        let result = eval("a - b", "-2147483648, 1");
        assert_eq!(result, "-2147483649");

        let result = eval("a + b", "'x', 0.5");
        assert_eq!(result, "x0.5");
    }

    #[test]
    fn register_lifetimes() {
        let out = run_js("function f(x) { const k = 5; const y = x + k; return y + k; } f(1)");
        assert_eq!(out, "11");

        let out =
            run_js("function f(x) { const k = 7; const y = x - k; return [y, k].join(); } f(10)");
        assert_eq!(out, "3,7");

        let out = run_js(
            "function f(x) { const k = 5; if (x < k) return k; return k + 100; } [f(1), f(9)].join()",
        );
        assert_eq!(out, "5,105");

        let out = run_js("function f(a, b) { return a < b && 'then'; } f(2, 1)");
        assert_eq!(out, "false");

        let out = run_js("function f(a, b) { return a <= b && 'then'; } f(2, 1)");
        assert_eq!(out, "false");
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

        assert_eq!(
            run_js(
                "let res = ''; try { ({ ...{ get x() { throw 'boom'; } } }); } catch (e) { res = e; } finally { res += '!'; }\nres;"
            ),
            "boom!"
        );

        let out = run_js(
            "function f() { class A {} class B {} return [typeof A, typeof B, A === B]; }\nf().join();",
        );
        assert_eq!(out, "function,function,false");
    }

    #[test]
    fn named_expression_bindings() {
        let result = run_js("const f = function recur(n) { return n ? recur(n - 1) : 42 }; f(3)");
        assert_eq!(result, "42");

        let result = run_js("const f = function inner() { return () => inner }; f()() === f");
        assert_eq!(result, "true");

        let result = run_js("var f = function g() { g = 1; return g }; f() === f");
        assert_eq!(result, "true");

        let result = run_js("var f = function g() { ++g; return g }; f() === f");
        assert_eq!(result, "true");

        let result = run_js_err("var f = function g() { 'use strict'; g = 1 }; f()");
        assert_eq!(result, "TypeError");

        let result = run_js("var f = function arguments() { return arguments[0] }; f(42)");
        assert_eq!(result, "42");

        let result = run_js("var f = function arguments(arguments) { return arguments }; f(42)");
        assert_eq!(result, "42");

        let result =
            run_js("var f = function arguments() { let arguments = 42; return arguments }; f()");
        assert_eq!(result, "42");

        let result = run_js("const f = function inner(inner) { return inner }; f(3)");
        assert_eq!(result, "3");

        let result =
            run_js("const C = class Inner { static self() { return Inner } }; C.self() === C");
        assert_eq!(result, "true");

        let result = run_js_err("(class C extends C {})");
        assert_eq!(result, "ReferenceError");

        let result = run_js_err("let C = 1; (class C { [C]() {} })");
        assert_eq!(result, "ReferenceError");

        let result = run_js_err("(class C extends (() => C)() {})");
        assert_eq!(result, "ReferenceError");

        let result = run_js("let f; let C = class X { [(f = () => X, 1)]() {} }; f() === C");
        assert_eq!(result, "true");

        let result = run_js("const C = class Inner { static value = Inner }; C.value === C");
        assert_eq!(result, "true");

        let result = run_js(
            "const Inner = 1; const C = class Inner { get() { return Inner } }; new C().get() === C && Inner === 1",
        );
        assert_eq!(result, "true");
    }

    #[test]
    fn class_decorators() {
        let result = run_js("function d(c, x) { console.log(x.kind, x.name); } @d class A {}");
        assert_eq!(result, "class A");

        let result = run_js(
            "function d(c) { return class extends c { t = 1; }; } @d class A {}\nnew A().t;",
        );
        assert_eq!(result, "1");

        let result = run_js(
            "function d(c) { return class extends c { t = 1; }; } const B = @d class {};\nnew B().t;",
        );
        assert_eq!(result, "1");

        let result = run_js("function d(c, x) { console.log(x.name); } const B = @d class {};");
        assert_eq!(result, "B");

        let result = run_js("function d(c, x) { console.log(typeof x.name); } (@d class {});");
        assert_eq!(result, "undefined");

        let result = run_js(
            "function d(c, x) { console.log(typeof x.name, x.name); } const k = Symbol('x'); const o = { [k]: @d class {} };",
        );
        assert_eq!(result, "string [x]");

        let result =
            run_js("const C = () => { console.log('decorated'); }; const D = @C class C {};");
        assert_eq!(result, "decorated");

        let result =
            run_js("function d(n) { return () => console.log(n); } @d(1) @d(2) @d(3) class A {}");
        assert_eq!(result, "3\n2\n1");

        let result = run_js(
            "const l = []; function d(n) { l.push('eval' + n); return () => { l.push('call' + n); }; } @d(1) @d(2) class A {}\nl.join();",
        );
        assert_eq!(result, "eval1,eval2,call2,call1");

        let result = run_js("function d() { return () => 1; } @d class A {}\ntypeof A;");
        assert_eq!(result, "function");

        let result = run_js(
            "let seen; function d(c) { return class extends c {}; } @d class A { static m() { return A; } static { seen = A; } }\n[A.m() === A, seen === A, A.name].join();",
        );
        assert_eq!(result, "true,true,");

        let result = run_js(
            "function d(c) { return class extends c {}; } @d class A { static x = 1; }\nA.x;",
        );
        assert_eq!(result, "1");

        let result = run_js(
            "let original; function d(c) { original = c; return class extends c {}; } @d class A { static x = 1; }\nconsole.log(Object.hasOwn(original, 'x'), Object.hasOwn(A, 'x'));",
        );
        assert_eq!(result, "true false");

        let result = run_js(
            "let original; function d(c) { original = c; return class extends c {}; } @d class A { static x = this === original; static { console.log(this === original); } }\nconsole.log(A.x);",
        );
        assert_eq!(result, "true\ntrue");

        let result = run_js(
            "function d(c, x) { x.addInitializer(function () { console.log(this === A); }); } @d class A { static { console.log('block'); } }",
        );
        assert_eq!(result, "block\ntrue");

        let result = run_js(
            "function d(c, x) { console.log('decorated'); } @d class A { static f = console.log('field'); }",
        );
        assert_eq!(result, "decorated\nfield");

        let result = run_js_err_name("function d() { return 1; } @d class A {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("@undefined class A {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("@d class A {}");
        assert_eq!(result, "ReferenceError");
    }

    #[test]
    fn decorator_receivers() {
        let result = run_js("const o = { d(v) { console.log(this === o); } }; @o.d class A {}");
        assert_eq!(result, "true");

        let result = run_js(
            "const o = { p: { d(v) { console.log(this === o.p); } } }; class A { @o.p.d m() {} }",
        );
        assert_eq!(result, "true");

        let result = run_js(
            "const o = { d(v) { console.log(this === o); } }; class A { @o.d static f = 1; }",
        );
        assert_eq!(result, "true");

        let result = run_js(
            "const o = { d() { return function () { console.log(this === o); }; } }; @o.d() class A {}",
        );
        assert_eq!(result, "false");

        let result = run_js(
            "const o = { d(v) { 'use strict'; console.log(this === undefined); } }; const f = o.d; @f class A {}",
        );
        assert_eq!(result, "true");
    }

    #[test]
    fn class_element_decorators() {
        let result = run_js(
            "function d(v, x) { console.log(x.kind, x.name, x.static); } class A { @d m() {} @d static s() {} @d get g() { return 1; } @d set g(v) {} @d f = 1; @d static sf = 2; }",
        );
        assert_eq!(
            result,
            "method s true\nmethod m false\ngetter g false\nsetter g false\nfield sf true\nfield f false"
        );

        let result = run_js(
            "function d(v, c) { console.log(c.name); } class A { @d x; @d m() {} @d static s() {} }",
        );
        assert_eq!(result, "s\nm\nx");

        let result = run_js(
            "function d(v, c) { console.log(c.name); } class A { @d x; @d static y; @d m() {} @d static s() {} @d n() {} }",
        );
        assert_eq!(result, "s\nm\nn\ny\nx");

        let result = run_js(
            "function d(v) { return () => 1; } class A { @d b() {} static c() {} @d a() {} @d static e() {} }\nReflect.ownKeys(A.prototype).join() + ' ' + Reflect.ownKeys(A).filter(k => k !== 'length' && k !== 'name' && k !== 'prototype').join();",
        );
        assert_eq!(result, "constructor,b,a c,e");

        let result = run_js(
            "function d(v, x) { console.log(x.name === k, typeof x.name); } const k = Symbol('k'); class A { @d [k]() {} }",
        );
        assert_eq!(result, "true symbol");

        let result = run_js(
            "function d(v, x) { console.log(x.name); } class A { @d ['a' + 'b']() {} @d 1() {} @d 'q r'() {} }",
        );
        assert_eq!(result, "ab\n1\nq r");

        let result = run_js(
            "function d(n) { console.log('eval' + n); return () => console.log('call' + n); } class A { @d(1) @d(2) m() {} @d(3) f; }",
        );
        assert_eq!(result, "eval1\neval2\neval3\ncall2\ncall1\ncall3");

        let result = run_js(
            "function d(v, x) { return function () { return 'r' + v.call(this); }; } class A { @d m() { return 'm'; } }\nnew A().m();",
        );
        assert_eq!(result, "rm");

        let result = run_js(
            "function d(v) { return () => 'static'; } class A { @d static m() { return 'm'; } }\nA.m();",
        );
        assert_eq!(result, "static");

        let result = run_js(
            "function d(v, x) { return x.kind === 'getter' ? () => 'g' : () => 'x'; } class A { @d get v() { return 1; } @d set v(n) {} }\nconst o = new A(); o.v = 1;\no.v;",
        );
        assert_eq!(result, "g");

        let result = run_js(
            "function d(v) { return () => 1; } class A { @d m() {} }\n[Object.keys(A.prototype).length, Reflect.ownKeys(A.prototype).join()].join();",
        );
        assert_eq!(result, "0,constructor,m");

        let result = run_js(
            "class B { m() { return 'b'; } } function d(v) { return function () { return v.call(this) + '!'; }; } class A extends B { @d m() { return super.m() + 'a'; } }\nnew A().m();",
        );
        assert_eq!(result, "ba!");

        let result = run_js_err_name("function d() { return 1; } class A { @d m() {} }");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("function d() { return 1; } class A { @d f; }");
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn decorated_fields() {
        let result =
            run_js("function d() { return v => v * 10; } class A { @d x = 4; }\nnew A().x;");
        assert_eq!(result, "40");

        let result =
            run_js("function d() { return v => v * 10; } class A { @d static x = 4; }\nA.x;");
        assert_eq!(result, "40");

        let result =
            run_js("function d() { return v => v === undefined; } class A { @d x; }\nnew A().x;");
        assert_eq!(result, "true");

        let result = run_js(
            "function d(n) { return () => v => v + n; } class A { @d(1) @d(2) x = 'a'; }\nnew A().x;",
        );
        assert_eq!(result, "a12");

        let result = run_js(
            "function d(n) { return () => v => v + n; } class A { @d(1) @d(2) @d(3) static x = 'a'; }\nA.x;",
        );
        assert_eq!(result, "a123");

        let result = run_js(
            "function d() { return function (v) { return this instanceof A; }; } class A { @d x = 1; }\nnew A().x;",
        );
        assert_eq!(result, "true");

        let result =
            run_js("function d() { return v => v + 1; } class A { @d [1 + 1] = 5; }\nnew A()[2];");
        assert_eq!(result, "6");

        let result = run_js(
            "function d() { return v => v + 1; } class A { @d x = 1; } class B extends A { @d y = 2; }\nconst b = new B(); [b.x, b.y].join();",
        );
        assert_eq!(result, "2,3");

        let result = run_js(
            "const l = []; function d(v, x) { x.addInitializer(function () { l.push(this.x); }); } class A { @d x = 1; y = l.push('y'); }\nnew A(); l.join();",
        );
        assert_eq!(result, "1,y");

        let result = run_js(
            "function d(v, x) { return () => 1; } const l = []; for (let i = 0; i < 2; i++) { class A { @d x = 0; } l.push(new A().x); }\nl.join();",
        );
        assert_eq!(result, "1,1");
    }

    #[test]
    fn decorator_initializers_and_access() {
        let result = run_js(
            "function d(v, x) { x.addInitializer(function () { console.log('init', this === A.prototype, this instanceof A); }); } class A { @d m() {} }\nnew A();",
        );
        assert_eq!(result, "init false true");

        let result = run_js(
            "function d(v, x) { x.addInitializer(function () { console.log('static', this === A); }); } class A { @d static m() {} static f = console.log('field'); }",
        );
        assert_eq!(result, "static true\nfield");

        let result = run_js(
            "const l = []; function d(n) { return (v, x) => { x.addInitializer(() => l.push(n)); }; } class A { @d(1) @d(2) m() {} @d(3) k() {} }\nnew A(); new A(); l.join();",
        );
        assert_eq!(result, "2,1,3,2,1,3");

        let result = run_js(
            "function d(v, x) { x.addInitializer(function () { this[x.name] = v.bind(this); }); } class A { n = 'n'; @d who() { return this.n; } }\nconst { who } = new A(); who();",
        );
        assert_eq!(result, "n");

        let result =
            run_js_err_name("function d(v, x) { x.addInitializer(1); } class A { @d m() {} }");
        assert_eq!(result, "TypeError");

        let result = run_js(
            "function d(v, x) { const { addInitializer } = x; addInitializer(() => console.log('ok')); } class A { @d static m() {} }",
        );
        assert_eq!(result, "ok");

        let result = run_js(
            "function d(v, x) { console.log(Object.keys(x.access).join(), x.access.has({ m: 1 }), x.access.get({ m: 2 })); } class A { @d m() {} }",
        );
        assert_eq!(result, "has,get true 2");

        let result = run_js(
            "function d(v, x) { const o = {}; x.access.set(o, 5); console.log(Object.keys(x.access).join(), o.f, x.access.has(o)); } class A { @d f = 1; }",
        );
        assert_eq!(result, "has,get,set 5 true");

        let result = run_js_err_name("function d(v, x) { x.access.get(1); } class A { @d f; }");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "let add; function d(v, x) { add = x.addInitializer; } class A { @d m() {} }\nadd(() => {});",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "let add; function d(v, x) { add = x.addInitializer; } @d class A {}\nadd(() => {});",
        );
        assert_eq!(result, "TypeError");

        let result = run_js(
            "const l = []; function d(n) { return (v, x) => { x.addInitializer(() => l.push(n)); }; } class A { @d(1) @d(2) static m() {} @d(3) static k() {} }\nl.join();",
        );
        assert_eq!(result, "2,1,3");
    }

    #[test]
    fn accessor_fields() {
        let result = run_js("class A { accessor x = 1; }\nconst o = new A(); o.x = 2; o.x;");
        assert_eq!(result, "2");

        let result =
            run_js("class A { accessor x = 1; }\nObject.getOwnPropertyNames(new A()).length;");
        assert_eq!(result, "0");

        let result = run_js(
            "class A { accessor x = 1; }\nconst d = Object.getOwnPropertyDescriptor(A.prototype, 'x'); [d.get.name, d.set.name, d.enumerable, d.configurable].join();",
        );
        assert_eq!(result, "get x,set x,false,true");

        let result = run_js("class A { static accessor x = 3; }\nA.x;");
        assert_eq!(result, "3");

        let result = run_js("const k = 'kk'; class A { accessor [k] = 4; }\nnew A().kk;");
        assert_eq!(result, "4");

        let result = run_js(
            "class A { accessor x = 1; }\nconst o = new A(); const p = new A(); o.x = 5; p.x;",
        );
        assert_eq!(result, "1");

        let result = run_js_err_name(
            "class A { accessor x = 1; }\nObject.getOwnPropertyDescriptor(A.prototype, 'x').get.call({});",
        );
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn accessor_decorators() {
        let result = run_js(
            "function d(v, x) { console.log(x.kind, x.name, x.static, typeof v.get, typeof v.set); } class A { @d accessor y = 1; @d static accessor z = 2; }",
        );
        assert_eq!(
            result,
            "accessor z true function function\naccessor y false function function"
        );

        let result = run_js(
            "function d(v) { return { get() { return v.get.call(this) * 2; } }; } class A { @d accessor y = 3; }\nnew A().y;",
        );
        assert_eq!(result, "6");

        let result = run_js(
            "function d(v) { return { set(x) { v.set.call(this, x + 1); } }; } class A { @d accessor y = 3; }\nconst o = new A(); o.y = 5; o.y;",
        );
        assert_eq!(result, "6");

        let result = run_js(
            "function d(v) { return { init(x) { return x + 10; } }; } class A { @d accessor y = 3; @d static accessor z = 4; }\nnew A().y + A.z;",
        );
        assert_eq!(result, "27");

        let result = run_js(
            "function d(n) { return () => ({ init(x) { console.log('init' + n); return x; } }); } class A { @d(1) @d(2) accessor y = 1; }\nnew A();",
        );
        assert_eq!(result, "init1\ninit2");

        let result = run_js(
            "const l = []; function d(v, x) { x.addInitializer(function () { l.push(this instanceof A); }); } class A { @d accessor y = 1; }\nnew A(); l.join();",
        );
        assert_eq!(result, "true");

        let result = run_js(
            "let a; function d(v, x) { a = x.access; } class A { @d accessor y = 1; }\nconst o = new A(); a.set(o, 7); [a.has(o), a.get(o), o.y].join();",
        );
        assert_eq!(result, "true,7,7");

        let result = run_js(
            "function d(v, x) { console.log(x.name); } class A { @d accessor y = 1; @d get g() { return 1; } @d static m() {} @d f = 1; }",
        );
        assert_eq!(result, "m\ny\ng\nf");

        let result = run_js(
            "function d(_, x) { console.log(x.name); } class A { @d accessor x; @d m() {} }",
        );
        assert_eq!(result, "x\nm");

        let result = run_js(
            "function d(_, x) { console.log(x.name); } class A { @d f = 1; @d accessor x; @d static accessor s; @d m() {} }",
        );
        assert_eq!(result, "s\nx\nm\nf");

        let result = run_js_err_name("function d() { return 1; } class A { @d accessor y = 1; }");
        assert_eq!(result, "TypeError");

        let result =
            run_js_err_name("function d() { return { get: 1 }; } class A { @d accessor y = 1; }");
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn private_element_decorators() {
        let result = run_js(
            "function d(v, x) { console.log(x.kind, x.name, x.static, x.private, Object.keys(x.access).join()); } class A { @d #m() {} @d get #g() { return 1; } @d set #g(v) {} @d #f = 1; @d accessor #a = 1; }",
        );
        assert_eq!(
            result,
            "method #m false true has,get\ngetter #g false true has,get\nsetter #g false true has,set\naccessor #a false true has,get,set\nfield #f false true has,get,set"
        );

        let result = run_js(
            "function d(v, x) { console.log(x.kind, x.name, x.static); } class A { @d static #f; @d static accessor #a; @d static #m() {} }",
        );
        assert_eq!(result, "accessor #a true\nmethod #m true\nfield #f true");

        let result = run_js(
            "function d(v) { return function () { return 'r' + v.call(this); }; } class A { @d @d #m() { return 'm'; } t() { return this.#m(); } }\nnew A().t();",
        );
        assert_eq!(result, "rrm");

        let result = run_js(
            "function d(v) { return () => v() + 1; } class A { @d static #m() { return 1; } static t() { return A.#m(); } }\nA.t();",
        );
        assert_eq!(result, "2");

        let result = run_js(
            "function d(v, x) { return x.kind === 'getter' ? function () { return v.call(this) + 1; } : function (n) { v.call(this, n * 10); }; } class A { @d get #v() { return this.n; } @d set #v(n) { this.n = n; } t() { this.#v = 2; return this.#v; } }\nnew A().t();",
        );
        assert_eq!(result, "21");

        let result = run_js(
            "function d() { return v => v * 10; } class A { @d #f = 1; @d static #s = 2; t() { return this.#f + A.#s; } }\nnew A().t();",
        );
        assert_eq!(result, "30");

        let result = run_js(
            "function d(v) { return { init: n => n + 1, get() { return v.get.call(this) * 2; }, set(n) { v.set.call(this, n + 5); } }; } class A { @d accessor #a = 1; @d static accessor #s = 2; t() { const r = [this.#a, A.#s]; this.#a = 1; return r.concat(this.#a).join(); } }\nnew A().t();",
        );
        assert_eq!(result, "4,6,12");

        let result = run_js(
            "let a; function d(v, x) { a = x.access; } class A { @d #f = 1; t() { return this.#f; } }\nconst o = new A(); a.set(o, 7); [a.has(o), a.has({}), a.get(o), o.t()].join();",
        );
        assert_eq!(result, "true,false,7,7");

        let result = run_js(
            "let a; function d(v, x) { a = x.access; } class A { @d accessor #a = 1; t() { return this.#a; } }\nconst o = new A(); a.set(o, 7); [a.has(o), a.has({}), a.get(o), o.t()].join();",
        );
        assert_eq!(result, "true,false,7,7");

        let result = run_js(
            "function d(v, x) { x.addInitializer(function () { this.f = v.bind(this); }); } class A { n = 'n'; @d #m() { return this.n; } }\nconst { f } = new A(); f();",
        );
        assert_eq!(result, "n");

        let result = run_js(
            "const l = []; for (let i = 0; i < 2; i++) l.push(class { @(() => () => i) #m() {} t() { return this.#m(); } });\nl.map(C => new C().t()).join();",
        );
        assert_eq!(result, "0,1");

        let result = run_js(
            "class B { m() { return 'b'; } } function d(v) { return function () { return v.call(this) + '!'; }; } class A extends B { @d #m() { return super.m(); } t() { return this.#m(); } }\nnew A().t();",
        );
        assert_eq!(result, "b!");

        let result = run_js_err_name(
            "let a; function d(v, x) { a = x.access; } class A { @d #f = 1; }\na.get({});",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "let a; function d(v, x) { a = x.access; } class A { @d #m() {} }\na.has(1);",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("function d() { return 1; } class A { @d #m() {} }");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "function d() { return () => 1; } class A { @d #m() {} t() { this.#m = 1; } }\nnew A().t();",
        );
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn decorators_under_gc() {
        let (out, collections) = run_js_gc(
            "function d(v, x) { x.addInitializer(function () {}); return v; } class A { @d m() {} @d f = 1; @d static s() {} @d get g() { return 1; } }\nlet n = 0; for (let i = 0; i < 20; i++) { n += new A().f + A.prototype.g; }\nn;",
            1,
        );
        assert_eq!(out, "40");
        assert!(collections > 0);

        let (out, collections) = run_js_gc(
            "function d(v, x) { x.access.has({}); return v; } class A { @d #m() { return 1; } @d accessor #a = 1; t() { return this.#m() + this.#a; } }\nlet n = 0; for (let i = 0; i < 20; i++) n += new A().t();\nn;",
            1,
        );
        assert_eq!(out, "40");
        assert!(collections > 0);
    }

    #[test]
    fn function_and_class_names() {
        let out = run_js("var f = function () {};\nf.name;");
        assert_eq!(out, "f");

        let out = run_js("var a = () => 1;\na.name;");
        assert_eq!(out, "a");

        let out = run_js("var c = class {};\nc.name;");
        assert_eq!(out, "c");

        let out = run_js("let g = function* () {};\ng.name;");
        assert_eq!(out, "g");

        let out = run_js("const h = async () => {};\nh.name;");
        assert_eq!(out, "h");

        let out = run_js("var f = function inner() {};\nf.name;");
        assert_eq!(out, "inner");

        let out = run_js("(function () {}).name;");
        assert_eq!(out, "");

        let out = run_js("(() => {}).name;");
        assert_eq!(out, "");

        let out = run_js("(class {}).name;");
        assert_eq!(out, "");

        let out = run_js("var cover = (function () {});\ncover.name;");
        assert_eq!(out, "cover");

        let out = run_js("var comma = (0, function () {});\ncomma.name;");
        assert_eq!(out, "");

        let out = run_js("var x;\nx = () => {};\nx.name;");
        assert_eq!(out, "x");

        let out = run_js("var y;\n(y) = () => {};\ny.name;");
        assert_eq!(out, "");

        let out = run_js("var o = {};\no.m = () => {};\no.m.name;");
        assert_eq!(out, "");

        let out = run_js("var x;\nx ??= function () {};\nx.name;");
        assert_eq!(out, "x");

        let out = run_js("var [a = function () {}] = [];\na.name;");
        assert_eq!(out, "a");

        let out = run_js("var { b = class {} } = {};\nb.name;");
        assert_eq!(out, "b");

        let out = run_js("var { k: c = () => {} } = {};\nc.name;");
        assert_eq!(out, "c");

        let out = run_js("var a;\n[a = function () {}] = [];\na.name;");
        assert_eq!(out, "a");

        let out = run_js("var b;\n({ b = () => {} } = {});\nb.name;");
        assert_eq!(out, "b");

        let out = run_js("({ m() {} }).m.name;");
        assert_eq!(out, "m");

        let out = run_js("({ f: function () {} }).f.name;");
        assert_eq!(out, "f");

        let out = run_js("({ 1: () => {} })[1].name;");
        assert_eq!(out, "1");

        let out = run_js("({ ['c' + 'k']: class {} }).ck.name;");
        assert_eq!(out, "ck");

        let out =
            run_js("Object.getOwnPropertyDescriptor({ get x() { return 1; } }, 'x').get.name;");
        assert_eq!(out, "get x");

        let out = run_js("Object.getOwnPropertyDescriptor({ set x(v) {} }, 'x').set.name;");
        assert_eq!(out, "set x");

        let out = run_js("var s = Symbol('desc');\n({ [s]: function () {} })[s].name;");
        assert_eq!(out, "[desc]");

        let out = run_js("var t = Symbol();\n({ [t]: () => {} })[t].name;");
        assert_eq!(out, "");

        let out = run_js("({ [Symbol.iterator]() {} })[Symbol.iterator].name;");
        assert_eq!(out, "[Symbol.iterator]");

        let out = run_js(
            "Object.getOwnPropertyDescriptor({ get ['g' + 1]() { return 1; } }, 'g1').get.name;",
        );
        assert_eq!(out, "get g1");

        let out = run_js("class C {}\nC.name;");
        assert_eq!(out, "C");

        let out = run_js("class C { m() {} }\nC.prototype.m.name;");
        assert_eq!(out, "m");

        let out = run_js("class C { static s() {} }\nC.s.name;");
        assert_eq!(out, "s");

        let out = run_js(
            "class C { get g() { return 1; } }\nObject.getOwnPropertyDescriptor(C.prototype, 'g').get.name;",
        );
        assert_eq!(out, "get g");

        let out = run_js("class C { #m() {} t() { return this.#m.name; } }\nnew C().t();");
        assert_eq!(out, "#m");

        let out = run_js("class C { f = () => {}; }\nnew C().f.name;");
        assert_eq!(out, "f");

        let out =
            run_js("class C { #p = function () {}; t() { return this.#p.name; } }\nnew C().t();");
        assert_eq!(out, "#p");

        let out = run_js("class C { ['k' + 1] = class {}; }\nnew C().k1.name;");
        assert_eq!(out, "k1");

        let out = run_js("class C { static f = function () {}; }\nC.f.name;");
        assert_eq!(out, "f");

        let out = run_js("var k = 'dyn';\nclass C { static [k] = () => {}; }\nC.dyn.name;");
        assert_eq!(out, "dyn");

        let out = run_js(
            "class C { static ['x'] = class { static observed = this.name; }; }\nC.x.observed;",
        );
        assert_eq!(out, "x");

        let out =
            run_js("var o = { ['x']: class { static observed = this.name; } };\no.x.observed;");
        assert_eq!(out, "x");

        let out = run_js("class C { static [Symbol.iterator]() {} }\nC[Symbol.iterator].name;");
        assert_eq!(out, "[Symbol.iterator]");

        let out = run_js("var C = class { constructor() {} };\nC.name;");
        assert_eq!(out, "C");

        let out = run_js("var D = class { static name() { return 1; } };\ntypeof D.name;");
        assert_eq!(out, "function");

        let out = run_js("var E = class { static get name() { return 'e'; } };\nE.name;");
        assert_eq!(out, "e");

        let out = run_js(
            "var o = { [Symbol('s')]: class { static name = 'own'; } };\no[Object.getOwnPropertySymbols(o)[0]].name;",
        );
        assert_eq!(out, "own");

        let out = run_js("function f() {}\nf.bind().name;");
        assert_eq!(out, "bound f");

        let out = run_js("(() => {}).bind().name;");
        assert_eq!(out, "bound ");

        let out = run_js("String(function () {});");
        assert_eq!(out, "function () {}");
    }

    #[test]
    fn function_name_property() {
        let out = run_js(
            "function f() {}\nconst d = Object.getOwnPropertyDescriptor(f, 'name'); [d.value, d.writable, d.enumerable, d.configurable, f.hasOwnProperty('name')].join(',');",
        );
        assert_eq!(out, "f,false,false,true,true");

        let out = run_js("function f() {}\nf.name = 'x'; f.name;");
        assert_eq!(out, "f");

        let out = run_js(
            "function f() {}\nconst ok = delete f.name; [ok, f.hasOwnProperty('name'), JSON.stringify(f.name), Reflect.ownKeys(f).join('|')].join(',');",
        );
        assert_eq!(out, r#"true,false,"",length|prototype"#);

        let out = run_js(
            "function f() {}\nObject.defineProperty(f, 'name', { value: 'g' }); [f.name, Object.getOwnPropertyDescriptor(f, 'name').configurable, Reflect.ownKeys(f).join('|')].join(',');",
        );
        assert_eq!(out, "g,true,length|name|prototype");

        let out =
            run_js("class A { static m() {} static name() {} }\nReflect.ownKeys(A).join('|');");
        assert_eq!(out, "length|name|prototype|m");

        let out = run_js(
            "class C { static length = 7; }\n[Reflect.ownKeys(C).join('|'), Object.getOwnPropertyNames(C).join('|')].join(',');",
        );
        assert_eq!(out, "length|name|prototype,length|name|prototype");

        let out = run_js(
            "function f() {}\nf.z = 1; f[10] = 2; f[0] = 3;\n[Reflect.ownKeys(f).join('|'), Object.getOwnPropertyNames(f).join('|')].join(',');",
        );
        assert_eq!(
            out,
            "0|10|length|name|prototype|z,0|10|length|name|prototype|z"
        );

        let out = run_js("const k = Object.keys; k[1] = 1; Reflect.ownKeys(k).join('|');");
        assert_eq!(out, "1|length|name");

        let out = run_js(
            "class C { static get name() { return 'g'; } static get x() { return 1; } }\n[C.name, C.x].join(',');",
        );
        assert_eq!(out, "g,1");

        let out = run_js(
            "class C { static get name() { return 'g'; } static set x(v) {} }\n[Object.getOwnPropertyDescriptor(C, 'name').enumerable, C.propertyIsEnumerable('x')].join(',');",
        );
        assert_eq!(out, "false,false");

        let out = run_js(
            "const k = Object.keys; const ok = delete k.name; [ok, k.hasOwnProperty('name'), JSON.stringify(k.name)].join(',');",
        );
        assert_eq!(out, r#"true,false,"""#);

        let out = run_js(
            "function f() {}\ndelete f.name; f.name = 'x'; [JSON.stringify(f.name), f.hasOwnProperty('name')].join(',');",
        );
        assert_eq!(out, r#""",false"#);

        let out = run_js(
            "const k = Object.keys; delete k.name; k.name = 'x'; [JSON.stringify(k.name), k.hasOwnProperty('name')].join(',');",
        );
        assert_eq!(out, r#""",false"#);

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Function.prototype, 'name'); [JSON.stringify(d.value), d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, r#""",false,false,true"#);

        let out = run_js(
            "function f() {}\nlet e; try { Object.defineProperty(f, 'name', { get: 42 }); } catch (err) { e = err; } [e instanceof TypeError, f.name].join(',');",
        );
        assert_eq!(out, "true,f");

        let out = run_js(
            "function f() {}\nlet e; try { Reflect.defineProperty(f, 'name', { set: 42 }); } catch (err) { e = err; } [e instanceof TypeError, f.name].join(',');",
        );
        assert_eq!(out, "true,f");
    }

    #[test]
    fn function_length_property() {
        let out = run_js(
            "function f(a, b) {}\n[delete f.length, f.hasOwnProperty('length'), f.length, Reflect.ownKeys(f).join('|')].join(',');",
        );
        assert_eq!(out, "true,false,0,name|prototype");

        let out = run_js(
            "const m = Math.max;\n[delete m.length, m.hasOwnProperty('length'), m.length].join(',');",
        );
        assert_eq!(out, "true,false,0");

        let out = run_js(
            "function f(a) {}\nObject.defineProperty(f, 'length', { value: 5 }); const d = Object.getOwnPropertyDescriptor(f, 'length'); [f.length, d.writable, d.enumerable, d.configurable, Reflect.ownKeys(f).join('|')].join(',');",
        );
        assert_eq!(out, "5,false,false,true,length|name|prototype");

        let out = run_js(
            "class C { static length = 7; }\n[C.length, Reflect.ownKeys(C).join('|')].join(',');",
        );
        assert_eq!(out, "7,length|name|prototype");

        let out = run_js("function f(a, b) {}\nf.length = 9; f.length;");
        assert_eq!(out, "2");

        let out = run_js("function f(a, b = 1, c) {}\nf.length;");
        assert_eq!(out, "1");

        let out = run_js("((a, b, ...c) => 0).length;");
        assert_eq!(out, "2");

        let out = run_js("(async function (a = 1, b) {}).length;");
        assert_eq!(out, "0");

        let out = run_js("({ set s(v = 1) {} }).__lookupSetter__('s').length;");
        assert_eq!(out, "0");
    }

    #[test]
    fn function_to_string() {
        let result = run_js("Function.prototype.toString()");
        assert_eq!(result, "function () { [native code] }");

        let result = run_js("String(Function.prototype)");
        assert_eq!(result, "function () { [native code] }");

        let result = run_js_err_name("Function.prototype.toString.call({})");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("Function.prototype.toString.call(1)");
        assert_eq!(result, "TypeError");

        let result = run_js("typeof Function.prototype.toString.call(new Proxy(() => {}, {}))");
        assert_eq!(result, "string");

        let result = run_js("typeof Math.abs.toString()");
        assert_eq!(result, "string");

        let result =
            run_js("class C { #f() {} static g() { return new C().#f.toString(); } }\nC.g()");
        assert_eq!(result, "#f() {}");

        let result = run_js("({ get a() {} }).__lookupGetter__('a').toString()");
        assert_eq!(result, "get a() {}");
    }

    #[test]
    fn function_source_text() {
        let result = run_js("String(function foo(a) { return 1 })");
        assert_eq!(result, "function foo(a) { return 1 }");

        let result = run_js("String((x)=>x+1)");
        assert_eq!(result, "(x)=>x+1");

        let result = run_js("String(async function  af(a) { await a; })");
        assert_eq!(result, "async function  af(a) { await a; }");

        let result = run_js("String(function* gen(a) { yield a; })");
        assert_eq!(result, "function* gen(a) { yield a; }");

        let result = run_js("String(class A { m(){} })");
        assert_eq!(result, "class A { m(){} }");

        let result = run_js("String(class extends Object {})");
        assert_eq!(result, "class extends Object {}");

        let result = run_js("/^class\\s/.test(String(class K {}))");
        assert_eq!(result, "true");

        let result = run_js("String(({ m(a) { return a; } }).m)");
        assert_eq!(result, "m(a) { return a; }");

        let result = run_js("String(({ async *['g' + 1]() {} }).g1)");
        assert_eq!(result, "async *['g' + 1]() {}");

        let result = run_js("String(Object.getOwnPropertyDescriptor({ set s(v) {} }, 's').set)");
        assert_eq!(result, "set s(v) {}");

        let result = run_js("class A { static /* c */ async m() {} }\nString(A.m)");
        assert_eq!(result, "async m() {}");

        let result = run_js(
            "class A { get g() { return 1; } }\nString(Object.getOwnPropertyDescriptor(A.prototype, 'g').get)",
        );
        assert_eq!(result, "get g() { return 1; }");

        let result = run_js("function f() { return (a) => a; }\nString(f())");
        assert_eq!(result, "(a) => a");

        let result = run_js("String(function é(ü) { return 'ä'; })");
        assert_eq!(result, "function é(ü) { return 'ä'; }");
    }

    #[test]
    fn function_source_text_of_dynamic_code() {
        let result = run_js("String(eval('(function ev(a) { return a; })'))");
        assert_eq!(result, "function ev(a) { return a; }");

        let result = run_js("String(eval('\\'use strict\\'; (function ev(a) { return a; })'))");
        assert_eq!(result, "function ev(a) { return a; }");

        let result = run_js(
            "eval('(function e1() {})'); const f = eval('(class E2 {})'); String(f) + String(function after() {})",
        );
        assert_eq!(result, "class E2 {}function after() {}");

        let result =
            run_js("(0, eval)('(' + String(function add(a, b) { return a + b; }) + ')')(1, 2)");
        assert_eq!(result, "3");
    }

    #[test]
    fn function_source_text_keeps_native_code_text() {
        let result = run_js("String(Math.max)");
        assert_eq!(result, "function max() { [native code] }");

        let result = run_js("String(function f() {}.bind())");
        assert_eq!(result, "function () { [native code] }");

        let result = run_js("String(new Proxy(function f() {}, {}))");
        assert_eq!(result, "function () { [native code] }");
    }

    #[test]
    fn function_source_text_after_decode() {
        let module = compile_source("String(function f(a) { return a; })", "test.js").unwrap();
        let module = sje_compiler::decode_module(&sje_compiler::encode_module(&module)).unwrap();
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        let val = vm.run(&mut heap).unwrap();
        assert_eq!(heap.value_to_string(val), "function f(a) { return a; }");
    }

    #[test]
    fn function_apply_argument_lists() {
        let result = run_js("Math.max.apply(null, { length: 2, 0: 3, 1: 7 })");
        assert_eq!(result, "7");

        let result = run_js(
            "(function () { return (function (a, b) { return a + b; }).apply(null, arguments); })(1, 2)",
        );
        assert_eq!(result, "3");

        let result =
            run_js("(function () { return arguments.length; }).apply(null, { length: -1 })");
        assert_eq!(result, "0");

        let result = run_js("(function (a) { return a; }).apply(null, null)");
        assert_eq!(result, "undefined");

        let result = run_js_err_name("(function () {}).apply(null, 1)");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("Function.prototype.apply.call({}, null, [])");
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn function_constructor_arguments() {
        let result = run_js(
            "let i = 0; const p = { toString() { return 'a' + ++i; } };\nFunction(p, p, 'return a1 + a2;')(1, 2)",
        );
        assert_eq!(result, "3");

        let result = run_js_err_name("Function({ toString() { throw new RangeError(); } }, '')");
        assert_eq!(result, "RangeError");
    }

    #[test]
    fn function_restricted_properties() {
        let result = run_js(
            "const d = Object.getOwnPropertyDescriptor(Function.prototype, 'caller');\n[d.get === d.set, d.get === Object.getOwnPropertyDescriptor(Function.prototype, 'arguments').get, d.enumerable, d.configurable].join()",
        );
        assert_eq!(result, "true,true,false,true");

        let result =
            run_js("function f() {}\n[f.caller, f.arguments, f.hasOwnProperty('caller')].join()");
        assert_eq!(result, ",,false");

        let result = run_js_err_name("(function () { 'use strict'; }).caller");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("(() => {}).arguments = 1");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("(function () {}).bind().caller");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("Function.prototype.caller");
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn function_has_instance() {
        let result = run_js(
            "function F() {}\nconst o = new F(); [o instanceof F, F[Symbol.hasInstance](o), F.bind()[Symbol.hasInstance](o)].join()",
        );
        assert_eq!(result, "true,true,true");

        let result = run_js("Function.prototype[Symbol.hasInstance].call({}, {})");
        assert_eq!(result, "false");

        let result = run_js_err_name("({}) instanceof ({})");
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn arguments_objects() {
        let result = run_js("(function (a) { a = 2; return arguments[0]; })(1)");
        assert_eq!(result, "2");

        let result = run_js("(function (a) { arguments[0] = 2; return a; })(1)");
        assert_eq!(result, "2");

        let result =
            run_js("(function (a, b) { b = 2; return arguments.length + ',' + arguments[1]; })(1)");
        assert_eq!(result, "1,undefined");

        let result =
            run_js("(function (a) { delete arguments[0]; a = 2; return arguments[0]; })(1)");
        assert_eq!(result, "undefined");

        let result = run_js(
            "(function (a) { Object.defineProperty(arguments, '0', { writable: false }); a = 2; return arguments[0]; })(1)",
        );
        assert_eq!(result, "1");

        let result = run_js(
            "(function (a) { Object.defineProperty(arguments, '0', { configurable: false }); a = 2; return Object.getOwnPropertyDescriptor(arguments, '0').value; })(1)",
        );
        assert_eq!(result, "2");

        let result =
            run_js("(function (a) { Object.freeze(arguments); a = 2; return arguments[0]; })(1)");
        assert_eq!(result, "1");

        let result = run_js("(function (a) { Reflect.set(arguments, '0', 2); return a; })(1)");
        assert_eq!(result, "2");

        let result = run_js(
            "(function (a) { Object.defineProperty(arguments, '0', { get() { return 3; } }); return a; })(1)",
        );
        assert_eq!(result, "1");

        let result = run_js("(function (a) { 'use strict'; a = 2; return arguments[0]; })(1)");
        assert_eq!(result, "1");

        let result = run_js("(function (a = 0) { a = 2; return arguments[0]; })(1)");
        assert_eq!(result, "1");

        let result = run_js(
            "function f(a) { a = 2; return [...arguments].join() + ',' + (arguments.callee === f); }\nf(1, 3)",
        );
        assert_eq!(result, "2,3,true");

        let result = run_js_err_name("(function () { 'use strict'; return arguments.callee; })()");
        assert_eq!(result, "TypeError");

        let result = run_js(
            "const d = Object.getOwnPropertyDescriptor((function () { 'use strict'; return arguments; })(), 'callee');\n[d.get === Object.getOwnPropertyDescriptor(Function.prototype, 'caller').get, d.enumerable, d.configurable].join()",
        );
        assert_eq!(result, "true,false,false");

        let result = run_js(
            "Object.getOwnPropertyDescriptor((function () { return arguments; })(), Symbol.iterator).enumerable",
        );
        assert_eq!(result, "false");

        let result = run_js("(function () { return (() => arguments[0])(); })(1)");
        assert_eq!(result, "1");

        let result = run_js("(function () { return () => typeof arguments; })()()");
        assert_eq!(result, "object");

        let result =
            run_js("(function (a) { const g = () => arguments; a = 2; return g()[0]; })(1)");
        assert_eq!(result, "2");

        let result = run_js(
            "(function (g = () => arguments) { var arguments = []; return g().length; })(undefined, 1)",
        );
        assert_eq!(result, "2");

        let result = run_js("(function () { var arguments; return arguments.length; })(1, 2)");
        assert_eq!(result, "2");

        let result =
            run_js("(function () { var arguments = arguments; return arguments.length; })(1, 2)");
        assert_eq!(result, "2");

        let result = run_js("(function () { var arguments = []; return arguments.length; })(1, 2)");
        assert_eq!(result, "0");

        let result =
            run_js("(function () { var arguments; return () => arguments; })(1, 2, 3)().length");
        assert_eq!(result, "3");

        let result =
            run_js("(function (a, b) { var arguments; arguments[0] = 99; return a; })(1, 2)");
        assert_eq!(result, "99");

        let result =
            run_js("(function (a, ...r) { var arguments; arguments[0] = 99; return a; })(1, 2)");
        assert_eq!(result, "1");

        let result = run_js("(function (a = 0) { var arguments; return arguments.length; })(1, 2)");
        assert_eq!(result, "2");

        let result = run_js("(function (arguments) { var arguments; return arguments; })(7)");
        assert_eq!(result, "7");

        let result = run_js("(function (arguments = 7) { var arguments; return arguments; })()");
        assert_eq!(result, "7");

        let result = run_js(
            "(function (arguments = 7, a = () => 0) { var arguments; return arguments; })()",
        );
        assert_eq!(result, "7");

        let result = run_js(
            "(function () { return (() => { var arguments = 3; return arguments; })(); })(1)",
        );
        assert_eq!(result, "3");

        let result = run_js("(function () { arguments = 5; return arguments; })(1, 2)");
        assert_eq!(result, "5");

        let result =
            run_js("(function () { arguments = 5; return typeof globalThis.arguments; })(1, 2)");
        assert_eq!(result, "undefined");

        let result = run_js("(function () { arguments++; return arguments; })(1, 2)");
        assert_eq!(result, "NaN");

        let result = run_js("(function () { arguments += 2; return arguments; })(1, 2)");
        assert_eq!(result, "[object Arguments]2");

        let result = run_js("(function (a) { a = 9; arguments = 5; return arguments; })(1, 2)");
        assert_eq!(result, "5");

        let result = run_js("(function () { { arguments = 5; } return arguments; })(1, 2)");
        assert_eq!(result, "5");

        let result = run_js("(function () { arguments = 5; return () => arguments; })(1, 2)()");
        assert_eq!(result, "5");
    }

    #[test]
    fn function_prototype_property() {
        let result = run_js("Object.getPrototypeOf(Function.prototype) === Object.prototype");
        assert_eq!(result, "true");

        let result = run_js("Function.prototype()");
        assert_eq!(result, "undefined");

        let result = run_js_err_name("new Function.prototype()");
        assert_eq!(result, "TypeError");

        let out = run_js(
            "function f() {}\nconst d = Object.getOwnPropertyDescriptor(f, 'prototype'); [f.hasOwnProperty('prototype'), d.value === f.prototype, d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "true,true,true,false,false");

        let out = run_js(
            "const a = () => {};\n[a.hasOwnProperty('prototype'), Object.getOwnPropertyDescriptor(a, 'prototype'), 'prototype' in a, a.prototype, Reflect.ownKeys(a).join('|')].join(',');",
        );
        assert_eq!(out, "false,,false,,length|name");

        let out = run_js(
            "const a = () => {};\na.prototype = 1; const d = Object.getOwnPropertyDescriptor(a, 'prototype'); [a.prototype, d.writable, d.enumerable, d.configurable, delete a.prototype, a.hasOwnProperty('prototype')].join(',');",
        );
        assert_eq!(out, "1,true,true,true,true,false");

        let out = run_js(
            "const a = () => {};\nObject.defineProperty(a, 'prototype', { value: 2, configurable: true }); [a.prototype, Reflect.ownKeys(a).join('|')].join(',');",
        );
        assert_eq!(out, "2,length|name|prototype");

        let out = run_js(
            "function f() {}\nconst d = Object.getOwnPropertyDescriptor(f.prototype, 'constructor'); [d.value === f, d.writable, d.enumerable, d.configurable, Object.keys(f.prototype).length].join(',');",
        );
        assert_eq!(out, "true,true,false,true,0");

        let out = run_js(
            "function F() {}\nF.prototype = 1; [F.prototype, Object.getOwnPropertyDescriptor(F, 'prototype').value].join(',');",
        );
        assert_eq!(out, "1,1");

        let out = run_js(
            "function F() {}\nF.prototype = 's'; Object.getPrototypeOf(new F()) === Object.prototype;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "function F() {}\nObject.defineProperty(F, 'prototype', { value: null }); [F.prototype === null, Object.getPrototypeOf(new F()) === Object.prototype].join(',');",
        );
        assert_eq!(out, "true,true");

        let out = run_js("function F() {}\nF.prototype = 1; F.prototype = { a: 2 }; new F().a;");
        assert_eq!(out, "2");

        let out = run_js_err_name("function F() {}\nF.prototype = 1; ({}) instanceof F;");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "function F() {}\nF.prototype = function P() {}; function g() {} Object.setPrototypeOf(g, F.prototype); [g instanceof F, (() => {}) instanceof F].join();",
        );
        assert_eq!(out, "true,false");

        let out = run_js(
            "const o = { m() {}, get g() { return 1; }, f: function () {} };\n[o.m.hasOwnProperty('prototype'), Object.getOwnPropertyDescriptor(o, 'g').get.hasOwnProperty('prototype'), o.f.hasOwnProperty('prototype')].join();",
        );
        assert_eq!(out, "false,false,true");

        let out = run_js(
            "class C { m() {} static s() {} }\n[C.prototype.m.hasOwnProperty('prototype'), C.s.hasOwnProperty('prototype'), C.hasOwnProperty('prototype')].join();",
        );
        assert_eq!(out, "false,false,true");

        let out = run_js_err_name("const o = { m() {} };\nnew o.m();");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const o = { m() {} };\no.m.prototype = {}; [Object.create(o.m.prototype) instanceof o.m, ({}) instanceof o.m].join();",
        );
        assert_eq!(out, "true,false");

        let out = run_js_err_name("new (() => {})();");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const o = { *g() {}, async a() {} };\n[o.g.hasOwnProperty('prototype'), o.a.hasOwnProperty('prototype')].join();",
        );
        assert_eq!(out, "true,false");

        let out = run_js(
            "function* g() {}\nconst G = Object.getPrototypeOf((function* () {}).prototype); [Object.getPrototypeOf(g.prototype) === G, g.prototype.hasOwnProperty('constructor'), Object.getPrototypeOf(g()) === g.prototype].join();",
        );
        assert_eq!(out, "true,false,true");

        let out = run_js("function* g() {}\ng.prototype = { tag: 1 }; g().tag;");
        assert_eq!(out, "1");

        let out = run_js(
            "function* g() {}\nconst G = Object.getPrototypeOf((function* () {}).prototype); g.prototype = 5; Object.getPrototypeOf(g()) === G;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "async function* ag() {}\nag.prototype.foo = 1; [ag().foo, Object.getPrototypeOf(ag()) === ag.prototype].join();",
        );
        assert_eq!(out, "1,true");

        let out = run_js("async function* ag() {}\nObject.prototype.toString.call(ag());");
        assert_eq!(out, "[object AsyncGenerator]");

        let out = run_js("async function* ag() {}\nag.prototype[Symbol.toStringTag];");
        assert_eq!(out, "AsyncGenerator");

        let out = run_js("async function f() {}\nf.hasOwnProperty('prototype');");
        assert_eq!(out, "false");
    }

    #[test]
    fn objects_with_function_prototypes() {
        let out = run_js(
            "function F() {} F.x = 1; const o = Object.create(F); F.x = 2; [Object.getPrototypeOf(o) === F, o.x, 'x' in o].join()",
        );
        assert_eq!(out, "true,2,true");

        let out = run_js(
            "class F { static get x() { return this.y; } } const o = Object.create(F, {y: {value: 3}}); o.x",
        );
        assert_eq!(out, "3");

        let out = run_js(
            "class F { static set x(v) { this.y = v; } } const o = Object.create(F); o.x = 4; [o.y, F.y, Object.hasOwn(o, 'x')].join()",
        );
        assert_eq!(out, "4,,false");

        let out = run_js(
            "const o = {}; Object.setPrototypeOf(o, Math.max); [o.name, Reflect.getPrototypeOf(o) === Math.max].join()",
        );
        assert_eq!(out, "max,true");

        let out =
            run_js("function F() {} const o = { __proto__: F }; Reflect.setPrototypeOf(F, o)");
        assert_eq!(out, "false");

        let out = run_js(
            "function F() {} const s = Symbol(); F[s] = 5; const o = Object.create(Object.create(F)); [s in o, o[s]].join()",
        );
        assert_eq!(out, "true,5");

        let out = run_js(
            "function F() {} F.x = 1; const keys = []; for (const k in Object.create(F)) keys.push(k); keys.join()",
        );
        assert_eq!(out, "x");

        let out = run_js_with_gc(
            "const o = Object.create(function F() {}); for (let i = 0; i < 500; i++) ({ i }); o.name",
        );
        assert_eq!(out, "F");
    }

    #[test]
    fn constructor_prototype_that_is_not_an_ordinary_object() {
        let out = run_js(
            "function F() {} F.prototype = new Array(1, 2, 3); const f = new F(); [Object.getPrototypeOf(f) === F.prototype, f instanceof F, typeof f.every, f.length].join()",
        );
        assert_eq!(out, "true,true,function,3");

        let out = run_js(
            "function C() {} C.prototype = new Array(); const c = new C(); c.push(1, 2); [c.length, c instanceof C, Array.isArray(c)].join()",
        );
        assert_eq!(out, "2,true,false");

        let out = run_js(
            "function M() {} M.prototype = new Map(); const m = new M(); [Object.getPrototypeOf(m) === M.prototype, typeof m.get, m instanceof M].join()",
        );
        assert_eq!(out, "true,function,true");

        let out = run_js(
            "function S() {} S.prototype = new Set(); const s = new S(); [Object.getPrototypeOf(s) === S.prototype, typeof s.add, s instanceof S].join()",
        );
        assert_eq!(out, "true,function,true");

        let out = run_js(
            "function G() {} G.prototype = function () {}; G.prototype.zz = 9; const g = new G(); [Object.getPrototypeOf(g) === G.prototype, g.zz, typeof g.call].join()",
        );
        assert_eq!(out, "true,9,function");

        let out = run_js(
            "function H() {} H.prototype = () => {}; const h = new H(); [Object.getPrototypeOf(h) === H.prototype, typeof h.call].join()",
        );
        assert_eq!(out, "true,function");

        let out = run_js(
            "function K() {} K.prototype = class {}; const k = new K(); [Object.getPrototypeOf(k) === K.prototype, typeof k.call].join()",
        );
        assert_eq!(out, "true,function");

        let out = run_js(
            "function N() {} N.prototype = Math.max; const n = new N(); [Object.getPrototypeOf(n) === N.prototype, typeof n.call].join()",
        );
        assert_eq!(out, "true,function");

        let out = run_js(
            "function F(a) { this.a = a; } new F(1); F.prototype = [5]; const f = new F(1); [Object.getPrototypeOf(f) === F.prototype, f.a, f.length].join()",
        );
        assert_eq!(out, "true,1,1");

        let out = run_js(
            "function F(a) { this.a = a; } F.prototype = Object.prototype; new F(1); F.prototype = [5]; Object.getPrototypeOf(new F(1)) === F.prototype",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "function G() {} G.prototype = [1, 2]; const o = Reflect.construct(function () {}, [], G); [Object.getPrototypeOf(o) === G.prototype, o.length].join()",
        );
        assert_eq!(out, "true,2");

        let out = run_js(
            "function G() {} G.prototype = [1, 2]; const o = Reflect.construct(class {}, [], G); [Object.getPrototypeOf(o) === G.prototype, o.length].join()",
        );
        assert_eq!(out, "true,2");

        let out = run_js(
            "function G() {} G.prototype = [1, 2]; const o = Reflect.construct(class extends Object {}, [], G); [Object.getPrototypeOf(o) === G.prototype, o.length].join()",
        );
        assert_eq!(out, "true,2");

        let out = run_js(
            "function G() {} G.prototype = [1, 2]; const o = Reflect.construct(Object, [], G); [Object.getPrototypeOf(o) === G.prototype, o.length].join()",
        );
        assert_eq!(out, "true,2");

        let out = run_js(
            "function P() {} P.prototype = 5; Object.getPrototypeOf(new P()) === Object.prototype",
        );
        assert_eq!(out, "true");

        let out = run_js("function Q() {} Q.prototype = { z: 1 }; new Q().z");
        assert_eq!(out, "1");

        let out = run_js(
            "function G() {} G.prototype = [1, 2]; const o = Reflect.construct(Date, [0], G); [Object.getPrototypeOf(o) === G.prototype, o.length].join()",
        );
        assert_eq!(out, "true,2");
    }

    #[test]
    fn function_object_prototypes() {
        let out = run_js(
            "class A { static m() { return this.name; } }\nclass B extends A {}\n[Object.getPrototypeOf(B) === A, B.m(), 'm' in B, Object.prototype.hasOwnProperty.call(B, 'm')].join();",
        );
        assert_eq!(out, "true,B,true,false");

        let out = run_js(
            "class A { static m() { return 'A'; } }\nclass B extends A { static m() { return super.m() + 'B'; } }\nB.m();",
        );
        assert_eq!(out, "AB");

        let out = run_js(
            "class A { static set v(x) { this.got = x; } }\nclass B extends A {}\nB.v = 1; [B.got, Object.prototype.hasOwnProperty.call(B, 'v')].join();",
        );
        assert_eq!(out, "1,false");

        let out = run_js(
            "class B extends Uint8Array {}\n[Object.getPrototypeOf(B) === Uint8Array, B.BYTES_PER_ELEMENT].join();",
        );
        assert_eq!(out, "true,1");

        let out = run_js(
            "class C extends null {}\n[Object.getPrototypeOf(C) === Function.prototype, Object.getPrototypeOf(C.prototype)].join();",
        );
        assert_eq!(out, "true,");

        let out = run_js_err_name("class C extends null {}\nnew C();");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "class A { constructor() { this.v = 'A'; } }\nclass A2 { constructor() { this.v = 'A2'; } }\nclass B extends A {}\nObject.setPrototypeOf(B, A2); new B().v;",
        );
        assert_eq!(out, "A2");

        let out = run_js(
            "const p = { x: 1 };\nfunction f() {}\nObject.setPrototypeOf(f, p); [Object.getPrototypeOf(f) === p, f.x, 'call' in f, p.isPrototypeOf(f)].join();",
        );
        assert_eq!(out, "true,1,false,true");

        let out = run_js(
            "function f() {}\nf.__proto__ = null; [Object.getPrototypeOf(f), f.call, 'name' in f].join();",
        );
        assert_eq!(out, ",,true");

        let out = run_js(
            "function f() {}\nObject.setPrototypeOf(f, null); f.__proto__ = 1; [Object.getPrototypeOf(f), f.__proto__].join();",
        );
        assert_eq!(out, ",1");

        let out = run_js(
            "Object.setPrototypeOf(Math.min, null);\nMath.min.__proto__ = 1; [Object.getPrototypeOf(Math.min), Math.min.__proto__].join();",
        );
        assert_eq!(out, ",1");

        let out = run_js("const p = { x: 2 };\nObject.setPrototypeOf(Math.max, p); Math.max.x;");
        assert_eq!(out, "2");

        let out = run_js(
            "function f() {}\nfunction g() {}\nObject.setPrototypeOf(f, g); [Reflect.setPrototypeOf(g, f), f instanceof Function, Function.prototype.isPrototypeOf(f)].join();",
        );
        assert_eq!(out, "false,true,true");

        let out =
            run_js("function f() {}\nObject.preventExtensions(f); Reflect.setPrototypeOf(f, {});");
        assert_eq!(out, "false");

        let out = run_js(
            "const p = {};\nfunction f() {}\nObject.setPrototypeOf(f, p); Object.getPrototypeOf(Function.prototype.bind.call(f)) === p;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "class A { static hi() { return 1; } }\nclass B extends A {}\n[Object.getPrototypeOf(B.bind(null)) === A, B.bind(null).hi()].join();",
        );
        assert_eq!(out, "true,1");

        let out = run_js(
            "function P() {}\nP.k = 1;\nfunction f() {}\nObject.setPrototypeOf(f, P); f.bind(null).k;",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "function f() {}\nconst a = [7];\nObject.setPrototypeOf(f, a); Object.getPrototypeOf(Function.prototype.bind.call(f, null)) === a;",
        );
        assert_eq!(out, "true");

        let out =
            run_js("function f() {}\nObject.getPrototypeOf(f.bind(null)) === Function.prototype;");
        assert_eq!(out, "true");

        let out = run_js(
            "class A {}\nclass B extends new Proxy(A, {}) {}\n['call' in B, 'x' in B].join();",
        );
        assert_eq!(out, "true,false");

        let out = run_js(
            "function f() {}\nObject.setPrototypeOf(f, new Proxy({}, { has(t, k) { return k === 'x'; } })); ['x' in f, 'y' in f].join();",
        );
        assert_eq!(out, "true,false");

        let out = run_js(
            "class A {}\nclass B extends new Proxy(A, {}) {}\n[B instanceof Function, B instanceof Object].join();",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "const p = new Proxy({}, { getPrototypeOf() { return Array.prototype; } });\np instanceof Array;",
        );
        assert_eq!(out, "true");
    }

    #[test]
    fn builtin_property_enumerability() {
        let desc = |target: &str, key: &str| {
            run_js(&format!(
                "const d = Object.getOwnPropertyDescriptor({target}, '{key}'); [d.writable, d.enumerable, d.configurable].join();"
            ))
        };

        assert_eq!(desc("Array.prototype", "sort"), "true,false,true");

        assert_eq!(desc("Array", "from"), "true,false,true");

        assert_eq!(desc("globalThis", "parseInt"), "true,false,true");

        assert_eq!(desc("globalThis", "Array"), "true,false,true");

        let out = run_js("Object.keys(Date.prototype).length;");
        assert_eq!(out, "0");

        let out = run_js("globalThis.answer = 42; Object.keys(globalThis).join();");
        assert_eq!(out, "answer");
    }

    #[test]
    fn enumerable_own_keys_of_functions_and_collections() {
        let out = run_js("function f() {} f.x = 1; Object.keys(f).join();");
        assert_eq!(out, "x");

        let out = run_js("class C { static a = 1; static get = 2; } Object.keys(C).join();");
        assert_eq!(out, "a,get");

        let out = run_js(
            "class C { static a = 1; } JSON.stringify([Object.values(C), Object.entries(C)]);",
        );
        assert_eq!(out, "[[1],[[\"a\",1]]]");

        let out = run_js(
            "function f() {} Object.defineProperty(f, 'h', { value: 1 }); f.v = 2; Object.keys(f).join();",
        );
        assert_eq!(out, "v");

        let out = run_js("function f() {} f.x = 1; let s = ''; for (const k in f) s += k; s;");
        assert_eq!(out, "x");

        let out = run_js("const m = new Map(); m.q = 1; Object.keys(m).join();");
        assert_eq!(out, "q");

        let out =
            run_js("const m = new Map(); m.x = 0; m[2] = 2; m[1] = 1; Object.keys(m).join();");
        assert_eq!(out, "1,2,x");

        let out = run_js(
            "function f() {}\nObject.defineProperty(f, 'a', { enumerable: true, get() { delete f.b; return 1; } });\nf.b = 2;\nJSON.stringify([Object.values(f), Object.entries(f)]);",
        );
        assert_eq!(out, "[[1],[[\"a\",1]]]");

        let out = run_js("JSON.stringify(Object.keys(/(a)/.exec('xa')));");
        assert_eq!(out, "[\"0\",\"1\",\"index\",\"input\",\"groups\"]");

        let out = run_js("const a = [1]; a.x = 2; JSON.stringify(Object.keys(a));");
        assert_eq!(out, "[\"0\",\"x\"]");

        let out = run_js("const a = [1]; a.x = 2; JSON.stringify(Object.values(a));");
        assert_eq!(out, "[1,2]");

        let out = run_js("const a = [1]; a.x = 2; JSON.stringify(Object.entries(a));");
        assert_eq!(out, "[[\"0\",1],[\"x\",2]]");

        let out = run_js(
            "const a = [1, 2]; a.x = 3; Object.defineProperty(a, 'y', { value: 4 }); JSON.stringify([Object.keys(a), Object.values(a)]);",
        );
        assert_eq!(out, "[[\"0\",\"1\",\"x\"],[1,2,3]]");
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

        let out = run_js(
            "var v = 'bad';\nconst k = { toString() { v = 'ok'; return 'p'; } };\nconst o = { [k]: v };\no.p;",
        );
        assert_eq!(out, "ok");
    }

    #[test]
    fn math_round() {
        let result = run_js("Object.is(Math.round(-0.1), -0)");
        assert_eq!(result, "true");

        let result = run_js("Object.is(Math.round(-0.5), -0)");
        assert_eq!(result, "true");

        let result = run_js("Math.round(-1.5)");
        assert_eq!(result, "-1");

        let result = run_js("Math.round(0.49999999999999994)");
        assert_eq!(result, "0");

        let result = run_js("Math.round(4503599627370497)");
        assert_eq!(result, "4503599627370497");
    }

    #[test]
    fn member_assignment_evaluation_order() {
        let log = "var log = [], obj = {}; function o() { log.push('o'); return obj; } function k() { log.push('k'); return 'p'; } function v() { log.push('v'); return 1; }";

        let out = run_js(&format!("{log}\no()[k()] = v(); log.join();"));
        assert_eq!(out, "o,k,v");

        let out = run_js(&format!("{log}\no().p = v(); log.join();"));
        assert_eq!(out, "o,v");

        let out = run_js(&format!("{log}\no()[k()] += v(); log.join();"));
        assert_eq!(out, "o,k,v");

        let out = run_js(&format!(
            "{log}\ntry {{ var u; u[k()] = v(); }} catch (e) {{}}\nlog.join();"
        ));
        assert_eq!(out, "k,v");

        let out = run_js("var a = [], i = 0; a[i++] = i; a[0];");
        assert_eq!(out, "1");

        let out = run_js("var a = { n: 1 }, b = { n: 2 }; a.x = (a = b, 1); [a.x, b.x].join();");
        assert_eq!(out, ",");

        let out =
            run_js("function f() { var a = [0, 0], j = 0; a[j] = j = 1; return a.join(); }\nf();");
        assert_eq!(out, "1,0");

        let out = run_js(
            "function f() { var q = {}, key = 'a'; q[key] = (key = 'b', 5); return JSON.stringify(q); }\nf();",
        );
        assert_eq!(out, r#"{"a":5}"#);

        let out = run_js(
            "class C { #x = 1; m() { this.#x = (this, 2); return this.#x; } }\nnew C().m();",
        );
        assert_eq!(out, "2");

        let out = run_js("var p = {}; var r = p.a = p.b = 3; [r, p.a, p.b].join();");
        assert_eq!(out, "3,3,3");
    }

    #[test]
    fn postfix_update_expressions() {
        assert_eq!(
            run_js("var x = '1'; var y = x++; typeof y + y + x;"),
            "number12"
        );

        assert_eq!(
            run_js("let n = null; const m = n--; typeof m + m + n;"),
            "number0-1"
        );

        assert_eq!(
            run_js("let t = true; const u = t++; typeof u + u + t;"),
            "number12"
        );

        assert_eq!(
            run_js(
                "let calls = 0; let o = { valueOf() { calls++; return 2; } }; const r = o--; r + ':' + o + ':' + calls;"
            ),
            "2:1:1"
        );

        assert_eq!(
            run_js("let b = 1n; const r = b++; typeof r + r + b;"),
            "bigint12"
        );

        assert_eq!(
            run_js("const o = { p: '5' }; const r = o.p--; typeof r + r + o.p;"),
            "number54"
        );

        assert_eq!(
            run_js("let i = 0; const a = []; a[i++] = 'v'; i + a[0];"),
            "1v"
        );

        let r = run_js("function f() { let x = Object(1n); void x++; return x === 2n; } f();");
        assert_eq!(r, "true");

        let r = run_js("function f() { let x = Object(1n); void x--; return x === 0n; } f();");
        assert_eq!(r, "true");

        let r = run_js(
            "function f() { let x = Object(1n); const y = (x++, 0); return y + ':' + (x === 2n); } f();",
        );
        assert_eq!(r, "0:true");

        let r = run_js(
            "function f() { let x = Object(1n); for (x++; false; ) {} return x === 2n; } f();",
        );
        assert_eq!(r, "true");

        let r = run_js(
            "function f() { let x = Object(0n); for (; x < 3n; x++) {} return x === 3n; } f();",
        );
        assert_eq!(r, "true");

        let r = run_js(
            "function f() { let x = Object(1n); return (++x === 2n) + ':' + (--x === 1n); } f();",
        );
        assert_eq!(r, "true:true");

        let r = run_js(
            "function f() { let h = ''; let x = { [Symbol.toPrimitive](hint) { h = hint; return 1n; } }; void x++; return h + ':' + (x === 2n); } f();",
        );
        assert_eq!(r, "number:true");

        let r = run_js(
            "function f() { let x = { [Symbol.toPrimitive]() { return 1n; } }; void x--; return x === 0n; } f();",
        );
        assert_eq!(r, "true");

        let r = run_js_err_name("function f() { let x = Symbol(); void x++; } f();");
        assert_eq!(r, "TypeError");

        let r = run_js_err_name(
            "function f() { let x = { valueOf() { throw new RangeError('x'); } }; void x++; } f();",
        );
        assert_eq!(r, "RangeError");
    }

    #[test]
    fn number_radix_formatting() {
        let result = run_js("(10.5).toString(2)");
        assert_eq!(result, "1010.1");

        let result = run_js("(-0.125).toString(16)");
        assert_eq!(result, "-0.2");

        let result = run_js("(0.5).toString(3)");
        assert_eq!(result, "0.1111111111111111111111111111111112");

        let result = run_js("(2 ** 80).toString(16)");
        assert_eq!(result, "100000000000000000000");

        let result = run_js("Number.MIN_VALUE.toString(2).length");
        assert_eq!(result, "1076");

        let result = run_js("Infinity.toString(2)");
        assert_eq!(result, "Infinity");
    }

    #[test]
    fn primitive_wrapper_objects() {
        assert_eq!(
            run_js("[typeof new Number(1), typeof new String('a'), typeof new Boolean(0)].join();"),
            "object,object,object"
        );

        assert_eq!(
            run_js("[typeof Object('a'), typeof Object(1n), typeof Object(Symbol())].join();"),
            "object,object,object"
        );

        assert_eq!(run_js("const n = new Number(5); n + 1;"), "6");

        assert_eq!(run_js("new Boolean(false) ? 'truthy' : 'falsy';"), "truthy");

        assert_eq!(
            run_js("Number.prototype.toString.call(new Number(255), 16);"),
            "ff"
        );

        assert_eq!(
            run_js_err_name("Number.prototype.valueOf.call(new String('1'));"),
            "TypeError"
        );

        assert_eq!(
            run_js("Object.prototype.toString.call(new Boolean(true));"),
            "[object Boolean]"
        );

        assert_eq!(
            run_js("JSON.stringify([new Number(1), new String('s'), new Boolean(true)]);"),
            "[1,\"s\",true]"
        );

        assert_eq!(
            run_js(
                "const keys = [new String('a'), 'b']; keys[0].toString = () => { keys[1] = 'c'; return 'a'; }; JSON.stringify({ a: 1, b: 2, c: 3 }, keys);"
            ),
            "{\"a\":1,\"c\":3}"
        );

        assert_eq!(
            run_js(
                "class S extends String {} const s = new S('ab'); (s instanceof S) + ':' + s.length + s[1];"
            ),
            "true:2b"
        );

        assert_eq!(
            run_js("Object.getPrototypeOf(new Boolean(true)) === Boolean.prototype;"),
            "true"
        );

        assert_eq!(
            run_js("new Number(1) == 1 && new String('a') < 'b';"),
            "true"
        );
    }

    #[test]
    fn primitive_method_overrides() {
        let out = run_js(
            "Number.prototype.toString = function () { return 'n' + this; };\n(5).toString();",
        );
        assert_eq!(out, "n5");

        let out = run_js(
            "Number.prototype.toLocaleString = function () { return 'l'; };\n[1, 2].toLocaleString();",
        );
        assert_eq!(out, "l,l");

        let out = run_js("String.prototype.trim = function () { return 't'; };\n' a '.trim();");
        assert_eq!(out, "t");

        let out =
            run_js("Boolean.prototype.toString = function () { return 'b'; };\ntrue.toString();");
        assert_eq!(out, "b");

        let out = run_js(
            "Symbol.prototype.toString = function () { return 's'; };\nSymbol().toString();",
        );
        assert_eq!(out, "s");

        let out = run_js(
            "Function.prototype.call = function () { return 'c'; };\n(function () {}).call();",
        );
        assert_eq!(out, "c");

        let out = run_js("delete Number.prototype.toFixed;\ntypeof (1).toFixed;");
        assert_eq!(out, "undefined");
    }

    #[test]
    fn collection_method_overrides() {
        let out =
            run_js("Map.prototype.get = function () { return 'g'; };\nnew Map([[1, 2]]).get(1);");
        assert_eq!(out, "g");

        let out = run_js("Set.prototype.has = function () { return 'h'; };\nnew Set([1]).has(1);");
        assert_eq!(out, "h");

        let out =
            run_js("delete Map.prototype.has;\n[typeof new Map().has, 'has' in new Map()].join();");
        assert_eq!(out, "undefined,false");

        let out = run_js("delete Set.prototype.add;\n'add' in new Set();");
        assert_eq!(out, "false");

        let out = run_js("Set.prototype.foo = function () { return 1; };\nnew Set().foo();");
        assert_eq!(out, "1");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Map.prototype, 'size');\n[typeof d.get, typeof d.set].join();",
        );
        assert_eq!(out, "function,undefined");

        let out = run_js(
            "Object.defineProperty(Set.prototype, 'size', { get() { return 7; } });\nnew Set([1]).size;",
        );
        assert_eq!(out, "7");

        let out = run_js(
            "const m = new Map([[1, 1]]); m.size = 5; [m.size, Object.keys(m).length].join();",
        );
        assert_eq!(out, "1,0");

        let out = run_js("const s = new Set([1]); s.size = 5; s.size;");
        assert_eq!(out, "1");

        let out = run_js("const m = new Map(); m.tag = 5; m.tag;");
        assert_eq!(out, "5");
    }

    #[test]
    fn array_push_override() {
        let out = run_js(
            "let n = 0; const push = Array.prototype.push;\nArray.prototype.push = function (x) { n++; return push.call(this, x); };\nconst a = []; a.push(1); a.push(2); [n, a.length].join();",
        );
        assert_eq!(out, "2,2");

        let out = run_js(
            "const push = Array.prototype.push;\nconst a = []; a.push(1);\nArray.prototype.push = function () { return 'p'; };\na.push(2);",
        );
        assert_eq!(out, "p");
    }

    #[test]
    fn string_exotic_objects() {
        assert_eq!(
            run_js(
                "const s = new String('ab'); s.x = 1; s[5] = 2; Object.getOwnPropertyNames(s).join();"
            ),
            "0,1,5,length,x"
        );

        assert_eq!(
            run_js("const s = new String('ab'); s[0] + s[1] + s[2];"),
            "abundefined"
        );

        assert_eq!(
            run_js("JSON.stringify(Object.getOwnPropertyDescriptor(new String('ab'), '1'));"),
            "{\"value\":\"b\",\"writable\":false,\"enumerable\":true,\"configurable\":false}"
        );

        assert_eq!(
            run_js("const s = new String('ab'); s[0] = 'z'; delete s[1]; s[0] + s[1] + s.length;"),
            "ab2"
        );

        assert_eq!(
            run_js(
                "const s = new String('ab'); Object.defineProperty(s, '0', { value: 'a' }); s[0];"
            ),
            "a"
        );

        assert_eq!(
            run_js_err_name("Object.defineProperty(new String('ab'), '0', { value: 'z' });"),
            "TypeError"
        );

        assert_eq!(
            run_js("const s = new String('ab'); ('1' in s) + ':' + ('2' in s);"),
            "true:false"
        );

        assert_eq!(
            run_js("Object.keys(Object('xy')).join() + ':' + Object.create(new String('q'))[0];"),
            "0,1:q"
        );

        assert_eq!(
            run_js("new Proxy(new String('ab'), { get: (t, k) => t[k] })[1];"),
            "b"
        );

        assert_eq!(
            run_js_err_name("new Proxy(new String('ab'), { get: () => 'z' })[0];"),
            "TypeError"
        );
    }

    #[test]
    fn define_property_on_any_object() {
        let out =
            run_js("let a = [1]; Object.defineProperty(a, '0', { get() { return 2; } }); a[0];");
        assert_eq!(out, "2");

        let out = run_js("let m = new Map(); Object.defineProperty(m, 'x', { value: 1 }); m.x;");
        assert_eq!(out, "1");

        let out =
            run_js("let f = function () {}; Object.defineProperties(f, { x: { value: 1 } }); f.x;");
        assert_eq!(out, "1");

        let out = run_js(
            "let a = []; Object.defineProperties(a, [{ value: 1, enumerable: true }]); [a.length, a[0]].join()",
        );
        assert_eq!(out, "1,1");

        let out = run_js(
            "let log = []; let desc = new Proxy({}, { has(t, k) { log.push(k); return false; } }); Object.defineProperty({}, 'x', desc); log.join();",
        );
        assert_eq!(out, "enumerable,configurable,value,writable,get,set");

        let out = run_js_err_name("Object.defineProperties({}, 'a');");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Object.defineProperty([], 'length', { get() {} });");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn non_decimal_number_strings() {
        let result = run_js("Number('0xFFFFFFFFFFFFFFFF') === 2 ** 64");
        assert_eq!(result, "true");

        let result = run_js("Number('0b1' + '0'.repeat(100)) === 2 ** 100");
        assert_eq!(result, "true");

        let result = run_js("Number('0o1' + '0'.repeat(30)) === 2 ** 90");
        assert_eq!(result, "true");

        let result = run_js("Number('0x1_0')");
        assert_eq!(result, "NaN");

        let result = run_js("Number('0x+1')");
        assert_eq!(result, "NaN");

        let result = run_js("Number('0x')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn parse_int_conversions() {
        assert_eq!(
            run_js("parseInt({ toString() { return '12'; } }, 10)"),
            "12"
        );

        assert_eq!(run_js("parseInt('10', { valueOf() { return 2; } })"), "2");

        assert_eq!(run_js("parseInt('12', 10)"), "12");

        assert_eq!(
            run_js("try { parseInt({ toString() { throw 42; } }); } catch (e) { e; }"),
            "42"
        );

        assert_eq!(
            run_js("try { parseInt('1', { valueOf() { throw 42; } }); } catch (e) { e; }"),
            "42"
        );

        assert_eq!(
            run_js("try { parseInt(Symbol()); } catch (e) { e.name; }"),
            "TypeError"
        );

        assert_eq!(run_js("parseInt('\\uFEFF\\u3000 12')"), "12");
    }

    #[test]
    fn parse_int_gc_during_radix() {
        assert_eq!(
            run_js(
                "parseInt(123, { valueOf() { for (let i = 0; i < 200000; i++) { let a = []; } return 10; } })"
            ),
            "123"
        );
    }

    #[test]
    fn parse_int_rounding() {
        assert_eq!(
            run_js("parseInt('1234567890123456789')"),
            "1234567890123456800"
        );

        assert_eq!(
            run_js("parseInt('99999999999999999')"),
            "100000000000000000"
        );

        assert_eq!(run_js("parseInt('9'.repeat(20)) === 1e20"), "true");

        assert_eq!(run_js("parseInt('1' + '0'.repeat(25))"), "1e+25");

        assert_eq!(run_js("parseInt('1234567890123456')"), "1234567890123456");

        assert_eq!(run_js("parseInt('9007199254740993')"), "9007199254740992");

        assert_eq!(run_js("parseInt('1' + '0'.repeat(400))"), "Infinity");

        assert_eq!(
            run_js("parseInt('1' + '0'.repeat(53) + '1', 2) === 2 ** 54"),
            "true"
        );

        assert_eq!(
            run_js("parseInt('1' + '0'.repeat(52) + '11', 2) === 2 ** 54 + 4"),
            "true"
        );

        assert_eq!(
            run_js("parseInt('ffffffffffffffffff', 16) === 2 ** 72"),
            "true"
        );
    }

    #[test]
    fn decimal_number_strings() {
        assert_eq!(run_js("isNaN({ valueOf() { return 5; } })"), "false");

        assert_eq!(run_js("isFinite(new Date(0))"), "true");

        assert_eq!(
            run_js("parseFloat({ toString() { return '1.5x'; } })"),
            "1.5"
        );

        assert_eq!(
            run_js("try { isNaN(Symbol()); } catch (e) { e.name; }"),
            "TypeError"
        );

        assert_eq!(
            run_js("try { isFinite(1n); } catch (e) { e.name; }"),
            "TypeError"
        );

        let out =
            run_js("try { Number.parseFloat({ toString() { throw 42; } }); } catch (e) { e; }");
        assert_eq!(out, "42");

        assert_eq!(run_js("Number('\\uFEFF1\\u3000')"), "1");

        assert_eq!(run_js("Number('\\u{85}1')"), "NaN");

        assert_eq!(run_js("Number('inf')"), "NaN");

        assert_eq!(run_js("Number('-infinity')"), "NaN");

        assert_eq!(run_js("Number('nan')"), "NaN");

        assert_eq!(run_js("Number(' +.5e1 ')"), "5");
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

        assert_eq!(run_js("[1n].includes(1n + 0n);"), "true");

        assert_eq!(run_js("[1n].includes(2n + 0n);"), "false");

        let out = run_js("BigInt(2 ** 128) === 340282366920938463463374607431768211456n;");
        assert_eq!(out, "true");

        let out = run_js("BigInt(-(2 ** 128)) === -340282366920938463463374607431768211456n;");
        assert_eq!(out, "true");

        assert_eq!(run_js("BigInt.asUintN(NaN, 1n);"), "0");

        assert_eq!(run_js("BigInt.asIntN(-0.5, 1n);"), "0");

        assert_eq!(run_js("BigInt.asIntN(undefined, 1n);"), "0");

        assert_eq!(run_js("BigInt.asIntN(2 ** 53 - 1, -1n);"), "-1");

        assert_eq!(run_js("BigInt.asUintN(2 ** 53 - 1, 1n);"), "1");

        assert_eq!(run_js_err_name("BigInt.asIntN(-1, 1n);"), "RangeError");

        assert_eq!(run_js_err_name("BigInt.asIntN(2 ** 53, 1n);"), "RangeError");

        let out = run_js_err_name("BigInt.asIntN(Infinity, 1n);");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("BigInt.asUintN(2 ** 53, 1n);");
        assert_eq!(out, "RangeError");

        assert_eq!(run_js("0n < true;"), "true");

        assert_eq!(run_js("1n <= true;"), "true");

        assert_eq!(run_js("0n <= null;"), "true");

        assert_eq!(run_js("1n > false;"), "true");

        assert_eq!(run_js("0n >= null;"), "true");

        assert_eq!(run_js("false < 1n;"), "true");

        assert_eq!(run_js("null <= 0n;"), "true");

        assert_eq!(run_js("0n < undefined;"), "false");

        assert_eq!(run_js("undefined <= 0n;"), "false");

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

        let run_tag = |obj: &str| {
            run_js(&format!(
                "let c = ''; try {{ c = Object.prototype.toString.call({obj}); }} catch (e) {{ c = e; }}\nc;"
            ))
        };

        let out = run_tag("{ get [Symbol.toStringTag]() { throw 7; } }");
        assert_eq!(out, "7");

        let out = run_tag("{ [Symbol.toStringTag]: 42 }");
        assert_eq!(out, "[object Object]");

        assert_eq!(
            run_js(
                "const obj = { _v: 1, get v() { return this._v * 2; }, set v(x) { this._v = x + 1; } }; obj.v = 10; obj.v;"
            ),
            "22"
        );

        let proto_get = |ctor: &str, key: &str, getter: &str, expr: &str| {
            run_js(&format!(
                "const k = {key}; Object.defineProperty({ctor}.prototype, k, {{ get() {{ return {getter}; }} }}); {expr};"
            ))
        };

        let out = proto_get("Array", "'first'", "this[0]", "[7].first");
        assert_eq!(out, "7");

        let out = proto_get("String", "'first'", "this[0]", "'hi'.first");
        assert_eq!(out, "h");

        let out = proto_get("Array", "Symbol('k')", "this.length", "[1, 2, 3][k]");
        assert_eq!(out, "3");

        assert_eq!(
            run_js(
                "let hits = 0; const k = 'y'; const o = { get x() { return 1; }, set x(v) { hits++; }, x: 2, set y(v) { hits++; }, [k]: 3 }; [o.x, o.y, hits, Object.getOwnPropertyDescriptor(o, 'x').value].join(',');"
            ),
            "2,3,0,2"
        );

        assert_eq!(
            run_js(
                "const o = {}; Object.defineProperty(o, 'a', { value: 7, writable: false, enumerable: false, configurable: false }); o.a = 99; [o.a, Object.keys(o).length, Object.getOwnPropertyNames(o).join(','), Object.getOwnPropertyDescriptor(o, 'a').writable].join(',');"
            ),
            "7,0,a,false"
        );

        let run_def_fail = |props: &str| {
            run_js(&format!(
                "const s = Symbol('s'); const o = {{}}; try {{ Object.defineProperties(o, {props}); }} catch (e) {{}}\nObject.hasOwn(o, 'a');"
            ))
        };

        let out = run_def_fail("{ a: { value: 1 }, b: { get: 0 } }");
        assert_eq!(out, "false");

        let out = run_def_fail("{ a: { value: 1 }, b: { value: 2, get() { return 3; } } }");
        assert_eq!(out, "false");

        let out = run_def_fail("{ a: { value: 1 }, [s]: { get: 0 } }");
        assert_eq!(out, "false");

        let def_ok = |props: &str| {
            run_js(&format!(
                "const s = Symbol('s'); const o = {{}}; Object.defineProperties(o, {{ {props} }}); [o.a, o[s]].join(',');"
            ))
        };

        let out = def_ok("a: { value: 1, enumerable: true }, [s]: { value: 2, enumerable: true }");
        assert_eq!(out, "1,2");

        let def_gc = |a: &str, tail: &str| {
            run_js_with_temp_root_gc(&format!(
                "const o = {{ x: 42 }}; Object.defineProperties(o, {{ a: {{ {a} }}, b: {{ get value() {{ for (let i = 0; i < 64; i++) ({{ junk: i }}); return 2; }} }} }}); {tail};"
            ))
        };

        let out = def_gc("get value() { return { tag: 'alive' }; }", "o.a.tag");
        assert_eq!(out, "alive");

        let out = def_gc("get get() { return function(){ return this.x; }; }", "o.a");
        assert_eq!(out, "42");

        let def_gc_throw = |a: &str| {
            run_js_with_temp_root_gc(&format!(
                "const o = {{}}; try {{ Object.defineProperties(o, {{ a: {{ {a} }}, b: {{ get value() {{ for (let i = 0; i < 64; i++) ({{ junk: i }}); throw 1; }} }} }}); }} catch (e) {{}}\nObject.hasOwn(o, 'a');"
            ))
        };

        let out = def_gc_throw("get value() { return { tag: 'x' }; }");
        assert_eq!(out, "false");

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

        let group_arr = |init: &str, fn_call: &str, body: &str, tail: &str| {
            run_js(&format!(
                "const a = {init}; {fn_call}(a, x => {{ if (x === 1) {{ {body} }} return 'k'; }}){tail}.join(',');"
            ))
        };

        let out = group_arr("[1]", "Object.groupBy", "a.push(2);", ".k");
        assert_eq!(out, "1,2");

        let out = group_arr("[1, 2, 3]", "Object.groupBy", "a.pop(); a[1] = 20;", ".k");
        assert_eq!(out, "1,20");

        let group_close = |expr: &str| {
            run_js(&format!(
                "let closed = false; const it = {{ [Symbol.iterator]() {{ let i = 0; return {{ next() {{ return i++ < 3 ? {{ value: i, done: false }} : {{ value: undefined, done: true }}; }}, return() {{ closed = true; return {{ value: undefined, done: true }}; }} }}; }} }}; try {{ {expr}; }} catch (e) {{}}\nclosed;"
            ))
        };

        let out = group_close("Object.groupBy(it, () => { throw 1; })");
        assert_eq!(out, "true");

        let out = group_arr("[1]", "Map.groupBy", "a.push(2);", ".get('k')");
        assert_eq!(out, "1,2");

        let run_mut_next = |expr: &str| {
            run_js(&format!(
                "let it; const cb = () => {{ it.next = () => ({{ value: undefined, done: true }}); return 'k'; }}; const src = {{ [Symbol.iterator]() {{ let i = 0; it = {{ next() {{ return i < 2 ? {{ value: ++i, done: false }} : {{ value: undefined, done: true }}; }} }}; return it; }} }}; {expr}"
            ))
        };

        let out = run_mut_next("Map.groupBy(src, cb).get('k').join(',');");
        assert_eq!(out, "1,2");

        let out = run_mut_next("Object.groupBy(src, cb).k.join(',');");
        assert_eq!(out, "1,2");

        let run_next_reads = |expr: &str| {
            run_js(&format!(
                "let reads = 0; const src = {{ [Symbol.iterator]() {{ let i = 0; const fn = () => (i < 2 ? {{ value: ++i, done: false }} : {{ value: undefined, done: true }}); return {{ get next() {{ reads++; return fn; }} }}; }} }}; {expr}; reads;"
            ))
        };

        let out = run_next_reads("Object.groupBy(src, () => 'k')");
        assert_eq!(out, "1");

        let obj_group_gc = |cb: &str| {
            run_js_with_temp_root_gc(&format!(
                "function gc() {{ const k = []; for (let j = 0; j < 64; j++) k.push({{ j }}); }}\n\
                 const it = {{ [Symbol.iterator]() {{ let i = 0; return {{ next() {{ return i < 2 ? {{ value: {{ id: ++i }}, done: false }} : {{ value: undefined, done: true }}; }} }}; }} }}; Object.groupBy(it, {cb}).k.map(o => o.id).join(',');"
            ))
        };

        let out = obj_group_gc("() => ({ toString() { gc(); return 'k'; } })");
        assert_eq!(out, "1,2");

        let out = obj_group_gc("() => ({ [Symbol.toPrimitive]() { gc(); return 'k'; } })");
        assert_eq!(out, "1,2");

        let map_group_gc = |cb: &str| {
            run_js_with_temp_root_gc(&format!(
                "function gc() {{ const k = []; for (let j = 0; j < 64; j++) k.push({{ j }}); }}\n\
                 const it = {{ [Symbol.iterator]() {{ let i = 0; return {{ next() {{ return i < 2 ? {{ value: {{ id: ++i }}, done: false }} : {{ value: undefined, done: true }}; }} }}; }} }}; Map.groupBy(it, {cb}).get('k').map(o => o.id).join(',');"
            ))
        };

        let out = map_group_gc("() => { gc(); return 'k'; }");
        assert_eq!(out, "1,2");

        let close_gc = |fn_name: &str, cb: &str| {
            run_js_with_temp_root_gc(&format!(
                "let closed = false; let got = ''; function gc() {{ const k = []; for (let j = 0; j < 64; j++) k.push({{ tag: 'junk-' + j }}); }}\n\
                 const it = {{ [Symbol.iterator]() {{ let i = 0; return {{ next() {{ return i++ < 2 ? {{ value: {{ id: i }}, done: false }} : {{ value: undefined, done: true }}; }}, return() {{ closed = true; gc(); return {{ value: undefined, done: true }}; }} }}; }} }}; try {{ {fn_name}(it, {cb}); }} catch (e) {{ got = e.tag ?? String(e); }}\nclosed + ':' + got;"
            ))
        };

        let obj_close_gc = |cb: &str| close_gc("Object.groupBy", cb);
        let map_close_gc = |cb: &str| close_gc("Map.groupBy", cb);

        let out = obj_close_gc("() => ({ toString() { gc(); throw 1; } })");
        assert_eq!(out, "true:1");

        let out = obj_close_gc("() => { throw { tag: 'cb-err' }; }");
        assert_eq!(out, "true:cb-err");

        let out = obj_close_gc("() => ({ toString() { throw { tag: 'key-err' }; } })");
        assert_eq!(out, "true:key-err");

        let out = map_close_gc("() => { throw { tag: 'map-err' }; }");
        assert_eq!(out, "true:map-err");
    }

    #[test]
    fn relational_operands() {
        let result = run_js("({valueOf() { return 1 }}) < 2");
        assert_eq!(result, "true");

        let result = run_js("({toString() { return '20' }}) <= '3'");
        assert_eq!(result, "true");

        let result = run_js(
            "let log = ''; const n = x => ({valueOf() { log += x; return x }}); n(2) > n(1); log",
        );
        assert_eq!(result, "21");

        let result = run_js("({[Symbol.toPrimitive](hint) { return hint }}) >= 'number'");
        assert_eq!(result, "true");

        let result = run_js_err_name("if (({valueOf() { throw new TypeError() }}) > 0) {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("Symbol() < 2");
        assert_eq!(result, "TypeError");
    }

    #[test]
    fn for_in_enumeration() {
        let keys = |src: &str| run_js(&format!("const ks = []; {src}\nks.join();"));

        let out = keys(
            "function F() { this.a = 1; } F.prototype.b = 2; for (const k in new F()) ks.push(k);",
        );
        assert_eq!(out, "a,b");

        let out = keys(
            "const o = Object.create({ a: 1, b: 2 }); Object.defineProperty(o, 'a', { value: 3 }); for (const k in o) ks.push(k);",
        );
        assert_eq!(out, "b");

        let out =
            keys("const o = Object.create({ a: 1 }); o.a = 2; for (const k in o) ks.push(k);");
        assert_eq!(out, "a");

        let out = keys("const o = { b: 1 }; o[1] = 1; o[0] = 1; for (const k in o) ks.push(k);");
        assert_eq!(out, "0,1,b");

        let out = keys(
            "const o = Object.create({ [Symbol()]: 1, s: 1 }); for (const k in o) ks.push(k);",
        );
        assert_eq!(out, "s");

        let out = keys("const a = [1, 2]; a.x = 1; for (const k in a) ks.push(k);");
        assert_eq!(out, "0,1,x");

        let out = keys(
            "Array.prototype.x = 1; for (const k in [1]) ks.push(k); delete Array.prototype.x;",
        );
        assert_eq!(out, "0,x");

        let out = keys("for (const k in Object.setPrototypeOf([1], {x: 1})) ks.push(k);");
        assert_eq!(out, "0,x");

        let out = keys("for (const k in 'ab') ks.push(k);");
        assert_eq!(out, "0,1");

        let out = keys("function f() {} f.x = 1; for (const k in f) ks.push(k);");
        assert_eq!(out, "x");

        let out = keys(
            "const p = new Proxy({ a: 1 }, { ownKeys: () => ['a', 'b'], getOwnPropertyDescriptor: (t, k) => ({ value: 1, enumerable: k === 'b', configurable: true }) }); for (const k in Object.create(p)) ks.push(k);",
        );
        assert_eq!(out, "b");

        let out = keys("for (const k in null) ks.push(k); for (const k in 1) ks.push(k);");
        assert_eq!(out, "");
    }

    #[test]
    fn for_in_properties_hidden_during_loop() {
        let keys = |src: &str| run_js(&format!("const ks = []; {src}\nks.join();"));

        let out = keys(
            "const o = { a: 1, b: 2 }; for (const k in o) { ks.push(k); Object.defineProperty(o, 'b', { enumerable: false }); }",
        );
        assert_eq!(out, "a");

        let out = keys(
            "const p = { p: 1 }; const o = Object.create(p); o.a = 1; for (const k in o) { ks.push(k); Object.defineProperty(p, 'p', { enumerable: false }); }",
        );
        assert_eq!(out, "a");

        let out = keys(
            "const a = [1, 2]; for (const k in a) { ks.push(k); Object.defineProperty(a, '1', { enumerable: false }); }",
        );
        assert_eq!(out, "0");

        let out = keys(
            "const a = [1, , 3]; for (const k in a) { ks.push(k); Object.defineProperty(a, '2', { enumerable: false }); }",
        );
        assert_eq!(out, "0");

        let out = keys(
            "const a = [1, 2]; a.z = 3; for (const k in a) { ks.push(k); Object.defineProperty(a, 'z', { enumerable: false }); }",
        );
        assert_eq!(out, "0,1");

        let out = keys(
            "const f = function () {}; f.a = 1; f.b = 2; for (const k in f) { ks.push(k); Object.defineProperty(f, 'b', { enumerable: false }); }",
        );
        assert_eq!(out, "a");

        let out = keys(
            "const w = new String('x'); w.a = 1; w.b = 2; for (const k in w) { ks.push(k); Object.defineProperty(w, 'b', { enumerable: false }); }",
        );
        assert_eq!(out, "0,a");

        let out = keys(
            "const p = { p2: 2 }; const o = Object.create(p, { p1: { value: 1, enumerable: true }, p2: { value: 2, enumerable: false } }); for (const k in o) ks.push(k);",
        );
        assert_eq!(out, "p1");
    }

    #[test]
    fn for_in_deleted_properties() {
        let keys = |src: &str| run_js(&format!("const ks = []; {src}\nks.join();"));

        let out =
            keys("const o = { a: 1, b: 2, c: 3 }; for (const k in o) { delete o.b; ks.push(k); }");
        assert_eq!(out, "a,c");

        let out = keys(
            "const o = Object.create({ b: 1 }); o.a = 1; for (const k in o) { delete Object.getPrototypeOf(o).b; ks.push(k); }",
        );
        assert_eq!(out, "a");

        let out = keys(
            "const o = Object.create({ a: 1 }); o.a = 2; for (const k in o) { delete o.a; ks.push(k); }",
        );
        assert_eq!(out, "a");

        let out = keys("const a = [1, 2, 3]; for (const k in a) { a.length = 1; ks.push(k); }");
        assert_eq!(out, "0");

        let out = keys("const a = [1, 2]; a.x = 1; for (const k in a) { delete a.x; ks.push(k); }");
        assert_eq!(out, "0,1");

        let out = keys("const o = { a: 1, b: 2 }; for (const k in o) { o.c = 3; ks.push(k); }");
        assert_eq!(out, "a,b");

        let out = keys(
            "const t = { a: 1, b: 2 }; for (const k in new Proxy(t, {})) { delete t.b; ks.push(k); }",
        );
        assert_eq!(out, "a");

        let out = keys(
            "const p = new Proxy({ a: 1, b: 2 }, { getOwnPropertyDescriptor(t, k) { ks.push('gopd:' + k); return Reflect.getOwnPropertyDescriptor(t, k); } }); for (const k in p) { ks.push(k); break; }",
        );
        assert_eq!(out, "gopd:a,a");

        let out = keys(
            "const p = new Proxy({}, { ownKeys: () => ['a', 'b'], getOwnPropertyDescriptor: (t, k) => k === 'a' ? undefined : { value: 1, enumerable: false, configurable: true } }); for (const k in p) ks.push(k);",
        );
        assert_eq!(out, "");

        let out = keys(
            "function f() {} Object.setPrototypeOf(f, new Proxy({ a: 1 }, { getOwnPropertyDescriptor: () => ({ value: 1, enumerable: false, configurable: true }) })); for (const k in f) ks.push(k);",
        );
        assert_eq!(out, "");

        let out = keys(
            "const t = { a: 1, b: 2 }; function f() {} Object.setPrototypeOf(f, new Proxy(t, {})); for (const k in f) { delete t.b; ks.push(k); }",
        );
        assert_eq!(out, "a");
    }

    #[test]
    fn unlabeled_break_skips_labeled_statements() {
        let out = run_js(
            "function f() { var n = 0; while (n < 3) { n++; L: { break; } n += 100; } return n; }\nf();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "function f() { var n = 0; for (var i = 0; i < 3; i++) { n++; L: if (i == 0) { break; } n += 100; } return n; }\nf();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "function f() { var n = 0; for (var i = 0; i < 3; i++) { n++; L: try { break; } finally { n += 1000; } n += 100; } return n; }\nf();",
        );
        assert_eq!(out, "1001");

        let out = run_js(
            "function f() { var n = 0; for (var i = 0; i < 3; i++) { switch (i) { case 0: L: { break; } n += 100; } n++; } return n; }\nf();",
        );
        assert_eq!(out, "3");

        let out = run_js(
            "function f() { var n = 0; for (var i = 0; i < 3; i++) { n++; L: { break L; } n += 100; } return n; }\nf();",
        );
        assert_eq!(out, "303");

        let out = run_js(
            "function f() { var n = 0; for (var i = 0; i < 3; i++) { n++; L: { continue; } n += 100; } return n; }\nf();",
        );
        assert_eq!(out, "3");

        let out = run_js(
            "function f() { var n = 0; for (var i = 0; i < 3; i++) { n++; L: for (;;) { break; } n += 100; } return n; }\nf();",
        );
        assert_eq!(out, "303");

        let out = run_js_err_name("eval('L: { break; }');");
        assert_eq!(out, "SyntaxError");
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

        let out = run_js(
            "const o = { valueOf() { return 1; } }; [o == 1, 1 != o, o == true, o == null, [1] == 1].join(',');",
        );
        assert_eq!(out, "true,false,true,false,true");

        let out = run_js(
            "let log = ''; const a = { valueOf() { log += 'a'; return 1; } }; const b = { valueOf() { log += 'b'; return 2; } }; [a < b, a > b, a <= b, a >= b, log].join(',');",
        );
        assert_eq!(out, "true,false,true,false,abababab");

        let out = run_js(
            "function f(o) { let n = 0; for (let i = 0; i < o; i++) n++; for (let i = 9; i > o; i--) n++; return n; }\nf({ valueOf() { return 4; } });",
        );
        assert_eq!(out, "9");

        let out = run_js("try { ({ valueOf() { throw 'boom'; } }) < 1; } catch (e) { e; }");
        assert_eq!(out, "boom");

        let out = run_js("try { Symbol() < 1; 'no error'; } catch (e) { e instanceof TypeError; }");
        assert_eq!(out, "true");

        let out = run_js(
            "let t = ''; try { ({ valueOf() { t += 'a'; return Symbol(); } }) - ({ valueOf() { t += 'b'; return 1; } }); } catch (e) { t += e instanceof TypeError; } t;",
        );
        assert_eq!(out, "atrue");

        let out = run_js(
            "let t = ''; try { ({ valueOf() { t += 'a'; return Symbol(); } }) + ({ valueOf() { t += 'b'; return 1; } }); } catch (e) { t += e instanceof TypeError; } t;",
        );
        assert_eq!(out, "abtrue");

        let out = run_js(
            "const k = { toString() { return 'x'; } }; const o = { x: 1 }; [o[k], (o[k] = 2, o.x), k in o, delete o[k], 'x' in o].join(',');",
        );
        assert_eq!(out, "1,2,true,true,false");

        let out = run_js(
            "let n = 0; const k = { toString() { n++; return 'x'; } }; const o = { x: 1 }; o[k] += 2; o[k]++; o[k] ??= 0; [n, o.x].join(',');",
        );
        assert_eq!(out, "3,4");

        let out = run_js(
            "let r = 'none'; try { ({})[{ toString() { throw 'key'; } }] += (r = 'rhs'); } catch (e) { r + ':' + e; }",
        );
        assert_eq!(out, "none:key");

        let out = run_js(
            "try { null[{ toString() { throw 'key'; } }] += 1; } catch (e) { e instanceof TypeError; }",
        );
        assert_eq!(out, "true");

        let out = run_js("{ var x = 1; }\nx;");
        assert_eq!(out, "1");

        let out = run_js("for (var i = 0; i < 2; i++) {}\ni;");
        assert_eq!(out, "2");

        let out = run_js("function f() { return x; }\nif (true) { var x = 1; }\nf();");
        assert_eq!(out, "1");

        let out = run_js("var x = 1;\n{ var x; }\nx;");
        assert_eq!(out, "1");

        let out = run_js("function f() { for (var a = 0 in {}); return a; }\nf();");
        assert_eq!(out, "0");

        let out = run_js("function f() { var s; for (var a = 1 in s = a, {}); return s; }\nf();");
        assert_eq!(out, "1");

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

        let out = run_js(
            "const fns = []; for (let i of [0, 1, 2]) { fns.push(() => i); }\nfns.map(f => f()).join(',');",
        );
        assert_eq!(out, "0,1,2");

        let out = run_js(
            "const fns = []; for (const k in { a: 1, b: 2 }) { fns.push(() => k); }\nfns.map(f => f()).join(',');",
        );
        assert_eq!(out, "a,b");

        let out = run_js(
            "const fns = []; for (var i = 0; i < 3; i++) { let x = i; fns.push(() => x); }\nfns.map(f => f()).join(',');",
        );
        assert_eq!(out, "0,1,2");

        let out = run_js(
            "const fns = []; let i = 0; while (i < 2) { const x = i++; function g() { return x; } fns.push(g); }\nfns.map(f => f()).join(',');",
        );
        assert_eq!(out, "0,1");

        let out = run_js("function f(x) { const get = () => x; 99; var x; return get(); }\nf(1);");
        assert_eq!(out, "1");

        let out = run_js(
            "const log = []; function f(flag) { try { try { return 1; } finally { log.push('inner'); if (flag) return 2; } } finally { log.push('outer'); } }\n[f(true), f(false), log.join(',')].join('|');",
        );
        assert_eq!(out, "2|1|inner,outer,inner,outer");

        let out = run_js(
            "let n = 0; function f() { try { return 1; } catch (e) { n += 100; } finally { n++; throw 'boom'; } }\nlet caught = ''; try { f(); } catch (e) { caught = e; }\n[n, caught].join(',');",
        );
        assert_eq!(out, "1,boom");

        let out = run_js(
            "const log = []; function f() { try { try { return 1; } catch (e) { log.push('inner-catch'); } } finally { log.push('outer-fin'); throw 'err'; } }\ntry { f(); } catch (e) { log.push('caught:' + e); }\nlog.join(',');",
        );
        assert_eq!(out, "outer-fin,caught:err");

        let out = run_js(
            "function f() { let x = 1; try { let x = 2; return x; } finally { log = x; } }\nvar log; f(); log;",
        );
        assert_eq!(out, "1");
    }

    #[test]
    fn statement_completion_values() {
        assert_eq!(run_js("'a'; 'b';"), "b");

        assert_eq!(run_js("'a'; var x;"), "a");

        assert_eq!(run_js("1; if (true) {}"), "undefined");

        assert_eq!(run_js("1; if (false) 2;"), "undefined");

        assert_eq!(run_js("1; while (false) 2;"), "undefined");

        assert_eq!(
            run_js("1; do { 2; if (true) break; } while (false);"),
            "undefined"
        );

        assert_eq!(run_js("1; do { 2; break; } while (false);"), "2");

        assert_eq!(
            run_js("1; for (var i = 0; i < 2; i++) { if (i) continue; 3; }"),
            "undefined"
        );

        assert_eq!(run_js("1; for (var k in {}) 2;"), "undefined");

        assert_eq!(run_js("1; for (var v of [2, 3]) v;"), "3");

        assert_eq!(run_js("1; switch (0) { case 0: }"), "undefined");

        assert_eq!(run_js("1; l: { 2; break l; }"), "2");

        assert_eq!(run_js("1; try { 2; } finally { 3; }"), "2");

        assert_eq!(run_js("1; try { 2; throw 0; } catch (e) {}"), "undefined");

        assert_eq!(
            run_js("1; do { try { 2; } finally { 3; break; } } while (false);"),
            "3"
        );

        assert_eq!(
            run_js("1; do { try { 2; } finally { break; } } while (false);"),
            "undefined"
        );

        assert_eq!(
            run_js("1; do { try { 2; break; } finally { 3; } } while (false);"),
            "2"
        );

        assert_eq!(run_js("'use strict'; eval('');"), "undefined");

        assert_eq!(run_js("'use strict'; eval(\"'a'\");"), "a");
    }

    #[test]
    fn default_parameter_values() {
        let out = run_js("function f(a, b = 23) { return b; }\nf(1);");
        assert_eq!(out, "23");

        let out = run_js("function f(a, b = 23) { return () => b; }\nf(1)() + f(1, 2)();");
        assert_eq!(out, "25");

        let out = run_js("function f(a = 1, b = () => a) { a = 5; return b(); }\nf();");
        assert_eq!(out, "5");

        let out = run_js("const f = (a, b = a) => { return b; };\nf(3);");
        assert_eq!(out, "3");

        let out = run_js("const o = { m(a, b = 6) { return b; } };\no.m(1);");
        assert_eq!(out, "6");

        let out = run_js("class C { constructor(a, b = 7) { this.b = b; } }\nnew C(1).b;");
        assert_eq!(out, "7");

        let out = run_js("function* g(a, b = 9) { yield () => b; }\ng(1).next().value();");
        assert_eq!(out, "9");

        let out = run_js("let v; (async function (a, b = 8) { v = b; })(1);\nv;");
        assert_eq!(out, "8");

        let out = run_js("function f(a, b = 0) { return a + a++; }\nf(1);");
        assert_eq!(out, "2");

        let out = run_js("function f(a) { return a * (a += 2); }\nf(1);");
        assert_eq!(out, "3");

        let out = run_js("function f() { let a = 1; return a + (a = 5); }\nf();");
        assert_eq!(out, "6");

        let out = run_js("function f(a, b = 0) { return a += (a = 2); }\nf(1);");
        assert_eq!(out, "3");

        let out = run_js("function f() { let a = 1; a *= (a = 5); return a; }\nf();");
        assert_eq!(out, "5");

        let out = run_js("function f(a, b = 0) { return a.concat(a = [2]).join(); }\nf([1]);");
        assert_eq!(out, "1,2");

        let out = run_js("function f(a, b = 0) { return a[(a = [9], 0)]; }\nf([1]);");
        assert_eq!(out, "1");

        let out = run_js("function f() { let a = [1]; return a[(a = [9], 0)]; }\nf();");
        assert_eq!(out, "1");

        let out = run_js(
            "function f(a, b = 0) { var o = a; a[(a = {}, \"k\")] = 5; return o.k; }\nf({});",
        );
        assert_eq!(out, "5");

        let out = run_js(
            "function f(a, b = 0) { var o = a; [a[(a = {}, \"k\")]] = [9]; return o.k; }\nf({});",
        );
        assert_eq!(out, "9");

        let out = run_js(
            "function f(a, b = 0) { var o = a; for (a[(a = {}, \"k\")] of [9]); return o.k; }\nf({});",
        );
        assert_eq!(out, "9");

        let out =
            run_js("function f(a, b = 0) { if (a) { with ({ a: 2 }) { return a + 0; } } }\nf(1);");
        assert_eq!(out, "2");

        let out =
            run_js("function f() { var a = 1; with ({ a: [2] }) { return a.join(); } }\nf();");
        assert_eq!(out, "2");

        let out = run_js("function f(a, b = () => a) { var a = 2; return b(); }\nf(1);");
        assert_eq!(out, "1");

        let out = run_js("function f(a, b = () => a) { var a; return [a, b()].join(); }\nf(1);");
        assert_eq!(out, "1,1");

        let out =
            run_js("function f(a, b = () => a) { var a; a = 5; return [a, b()].join(); }\nf(1);");
        assert_eq!(out, "5,1");

        let out = run_js("function f(a, b = () => (a = 4)) { var a; b(); return a; }\nf(1);");
        assert_eq!(out, "1");

        let out = run_js(
            "function f({ a }, b = () => a) { var a = 9; return [a, b()].join(); }\nf({ a: 1 });",
        );
        assert_eq!(out, "9,1");

        let out =
            run_js("function f(a, b = () => a) { function a() {} return typeof b(); }\nf(1);");
        assert_eq!(out, "number");

        let out = run_js("function f(a, b = () => a) { { var a = 7; } return b(); }\nf(1);");
        assert_eq!(out, "1");

        let out = run_js(
            "function f(a, b = () => a) { for (var a = 0; a < 3; a++); return b(); }\nf(1);",
        );
        assert_eq!(out, "1");

        let out = run_js("function f(a, b) { var a = 2; return [a, (() => a)()].join(); }\nf(1);");
        assert_eq!(out, "2,2");

        let out = run_js("function f(a = () => b, b = 2) { return a(); }\nf();");
        assert_eq!(out, "2");

        let out = run_js("function f(a = () => b, b) { return a(); }\nf(undefined, 9);");
        assert_eq!(out, "9");

        let out = run_js("function f(a = () => b, b = 4) { b = 7; return a(); }\nf();");
        assert_eq!(out, "7");

        let out = run_js("const f = (a = () => b, b = 3) => a();\nf();");
        assert_eq!(out, "3");

        let out = run_js("function f({ x } = { x: () => y }, y = 8) { return x(); }\nf();");
        assert_eq!(out, "8");

        let out =
            run_js("function f(a = () => b, ...b) { return a().join(); }\nf(undefined, 1, 2);");
        assert_eq!(out, "1,2");

        let out =
            run_js("globalThis.b = 'G'; function f(a = () => b, b = 2) { return a(); }\nf();");
        assert_eq!(out, "2");

        let out = run_js_err("function f(a = (() => b)(), b = 2) { return a; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f(a = (() => b)(), b) { return a; }\nf(undefined, 1)");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f(a = (() => b)(), { b } = { b: 2 }) { return a; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f(a = (() => a)()) { return a; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js("function f(a = () => b, { b } = { b: 2 }) { return a(); }\nf();");
        assert_eq!(out, "2");

        let out = run_js_err("function f(a = () => c, b = 2) { var c = 1; return a(); }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f(a = b, b) {}\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js("function f(q = 5) { var q; return () => q; }\nf()();");
        assert_eq!(out, "5");

        let out = run_js("function f(q = 5) { var q = 9; return () => q; }\nf()();");
        assert_eq!(out, "9");

        let out = run_js("function f(p, q = 5) { var q = 2; return () => q; }\nf(0, 5)();");
        assert_eq!(out, "2");

        let out = run_js("function f(p = 1, q) { function q() {} return () => q; }\ntypeof f()();");
        assert_eq!(out, "function");

        let out = run_js("function f({ q } = { q: 5 }) { var q; return () => q; }\nf()();");
        assert_eq!(out, "5");

        let out =
            run_js("function f(q = 5) { var q; const a = () => q++; a(); return a(); }\nf();");
        assert_eq!(out, "6");

        let out = run_js_err("var x = 0; function f(x = x) {}\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var y = 0; function f(x = y, y) {}\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var x = 0; class C { m(x = x) {} }\nC.prototype.m()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var y = 0; function f({ a = typeof y }, y) {}\nf({})");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var y = 0; function f(x = (y = 1), y) {}\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js("var x = 0; function f(x = x) { return x; }\nf(3);");
        assert_eq!(out, "3");

        let out = run_js("function f(a, b = a + 1, c = () => b) { return c(); }\nf(1);");
        assert_eq!(out, "2");

        let out = run_js("function f({ a = 1, b = a } = {}) { return b; }\nf();");
        assert_eq!(out, "1");

        let out = run_js("function f([a, b = a]) { return b; }\nf([3]);");
        assert_eq!(out, "3");

        let out = run_js("function f([[a = 1, b = a] = []]) { return b; }\nf([]);");
        assert_eq!(out, "1");

        let out = run_js_err("var a = 0; function f([[a] = [a]]) {}\nf([])");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var a = 0; function f({ a } = { a }) {}\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var b = 0; function f({ [b]: a, b }) {}\nf({})");
        assert_eq!(out, "ReferenceError");
    }

    #[test]
    fn temporal_dead_zone() {
        let out = run_js_err("function f() { let x = x; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { const x = [x]; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("{ typeof x; let x; }");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { function g() { x = 1; }\ng(); let x; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { [x] = [1]; let x; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { x++; let x = 1; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { x = 2; const x = 1; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { let [a = b, b] = []; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { class C extends C {} }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { class C { [C]() {} } }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f(v) { switch (v) { case 0: let y; case 1: y; } }\nf(1)");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { for (let x of [x]); }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { for (const k in { x: k }); }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f() { for (let i = i; ;) break; }\nf()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var a = 42; try { throw {}; } catch ({ a = a }) { a; }");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("var b = 42; try { throw []; } catch ([a = b, b = 1]) { a; }");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err(
            "function f() { let a = 42; try { throw {}; } catch ({ a = a }) { return a; } }\nf()",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js("let a = 42; try { throw { a: 7 }; } catch ({ a = a }) { a; }");
        assert_eq!(out, "7");

        let out = run_js("var x = 10; try { throw {}; } catch ({ p = x }) { p; }");
        assert_eq!(out, "10");

        let out = run_js("try { throw [1]; } catch ([a, b = a]) { b; }");
        assert_eq!(out, "1");

        let out = run_js("try { throw {}; } catch ({ f = () => g, g = 2 }) { f(); }");
        assert_eq!(out, "2");

        let out =
            run_js("function f() { function g() { return x; } let x = 5; return g(); }\nf();");
        assert_eq!(out, "5");

        let out = run_js("let x = 'outer'; let get; { get = () => x; let x = 'inner'; }\nget();");
        assert_eq!(out, "inner");

        let out = run_js("function f(v) { switch (v) { case 0: let y = 1; return y; } }\nf(0);");
        assert_eq!(out, "1");

        let out = run_js("class C { static m() { return C; } }\nC.m() === C;");
        assert_eq!(out, "true");

        let out = run_js(
            "const fns = []; for (let [a, f = () => a] of [[1], [2]]) { fns.push(f); }\nfns.map(f => f()).join(',');",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "const fns = []; for (let i = 0; i < 2; i++) { fns.push(g); function g() { return y; } let y = i; }\nfns.map(f => f()).join(',');",
        );
        assert_eq!(out, "0,1");
    }

    /// Runs `src`, which has no `try` statement and so can use the fast compile path, and
    /// returns the kind of the uncaught error, or `none`.
    fn run_js_uncaught(src: &str) -> String {
        let module = compile_source(src, "test.js").unwrap();
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        match vm.run(&mut heap) {
            Err(JsError::Runtime { kind, .. }) => kind.to_string(),
            Err(_) => "other".to_string(),
            Ok(_) => "none".to_string(),
        }
    }

    #[test]
    fn temporal_dead_zone_fast_path() {
        let out = run_js_uncaught("function f() { let x = x + 1; return x; }\nf();");
        assert_eq!(out, "ReferenceError");

        let out = run_js_uncaught(
            "let c = 10; function f() { const t = c + 1; let c = 5; return t; }\nf();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js_uncaught("function g() { x = 1; let x = 2; return x; }\ng();");
        assert_eq!(out, "ReferenceError");

        let out = run_js_uncaught(
            "globalThis.z = 41; function h() { let a = z; let z = 1; return a; }\nh();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js_uncaught("function f() { let a = 1; if (a) { let y = y; } }\nf();");
        assert_eq!(out, "ReferenceError");

        let out = run_js_uncaught("function f() { let a = b; let b = 2; return a; }\nf();");
        assert_eq!(out, "ReferenceError");

        let out = run_js_uncaught(
            "function ok() { let a = 1; let b = a + 1; { let c = b + 1; return c; } }\nok();",
        );
        assert_eq!(out, "none");
    }

    #[test]
    fn hoisted_closure_bindings() {
        let out = run_js("let x=1;function f(){function g(){return x}const x=42;return g()}f()");
        assert_eq!(out, "42");

        let out = run_js("function f(){function g(){return x} let x=1; x=42; return g()} f()");
        assert_eq!(out, "42");

        let out = run_js_err("let x=1; function f(){function g(){return x} g(); let x} f()");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err("function f(){g(); let x; function g(){return x}} f()");
        assert_eq!(out, "ReferenceError");

        let out = run_js("function f(){function g(){return x} let x; return g()} f()");
        assert_eq!(out, "undefined");
    }

    #[test]
    fn var_initializers() {
        let out = run_js("function f(x) { var x = {...x, b: 2}; return x.a; } f({a: 1})");
        assert_eq!(out, "1");

        let out = run_js("function f(s) { var s = `${s}b`; return s; } f('a')");
        assert_eq!(out, "ab");

        let out = run_js("function f(x) { var x = {a: x}; return x.a; } f(5)");
        assert_eq!(out, "5");

        let out = run_js("function f(x) { var x = [...x, 2]; return x.join(); } f([1])");
        assert_eq!(out, "1,2");
    }

    #[test]
    fn block_function_declarations() {
        let out = run_js("let r;\n{ r = typeof f; function f() {} }\nr;");
        assert_eq!(out, "function");

        let out =
            run_js("function g() { { let x = 1; function h() { return x; } return h(); } }\ng();");
        assert_eq!(out, "1");

        let out =
            run_js("function g() { let x = 1; function h() { return x; } return h(); }\ng();");
        assert_eq!(out, "1");

        let out = run_js(
            "function g() { const r = [f]; { function f() { return 1; } } r.push(f()); return r.join(','); }\ng();",
        );
        assert_eq!(out, ",1");

        let out = run_js("function g() { if (true) function f() { return 2; } return f(); }\ng();");
        assert_eq!(out, "2");

        let out = run_js(
            "function g() { switch (1) { case 1: function f() { return 3; } } return f(); }\ng();",
        );
        assert_eq!(out, "3");

        let out = run_js("function g() { let f = 1; { function f() {} } return f; }\ng();");
        assert_eq!(out, "1");

        let out = run_js("function g(f) { { function f() {} } return f; }\ng(1);");
        assert_eq!(out, "1");

        let out = run_js(
            "function g() { { using r = null; function h() { return r; } return h(); } }\ng();",
        );
        assert_eq!(out, "null");

        let out = run_js(
            "class C { static { var x = 1; function f() { return x; } this.x = f(); } }\nC.x;",
        );
        assert_eq!(out, "1");

        let out = run_js("(function () { 'use strict'; { function f() {} } return typeof f; })();");
        assert_eq!(out, "undefined");

        let out = run_js("const r = typeof f;\n{ function f() {} }\n[r, typeof f].join(',');");
        assert_eq!(out, "undefined,function");

        let out =
            run_js("{ function f() { return 'inner'; } }\nfunction f() { return 'outer'; }\nf();");
        assert_eq!(out, "inner");

        let out = run_js(
            "(function () { 'use strict'; eval('{ function f() {} }'); return typeof f; })();",
        );
        assert_eq!(out, "undefined");
    }

    #[test]
    fn class_declaration_inner_binding() {
        let out = run_js(
            "class A { static f() { return A; } m() { return A; } } var B = A; A = null; [B.f() === B, new B().m() === B].join();",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "(() => { class D { static f() { return D; } } var E = D; D = 1; return E.f() === E; })()",
        );
        assert_eq!(out, "true");

        let out = run_js_err("class K { static f() { K = 1; } } K.f()");
        assert_eq!(out, "TypeError");

        let out = run_js_err(
            "function d(c) { return class extends c {}; } @d class K { static f() { K = 1; } } K.f()",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "function d(c) { return c; } @d class A { static f() { return A; } } var B = A; A = null; B.f() === B",
        );
        assert_eq!(out, "true");

        let out = run_js("class K { static f() { try { K = 1; } catch (e) {} } } K.f(); typeof K");
        assert_eq!(out, "function");

        let out = run_js_err("class E { m() { E++; } } new E().m()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("class G { m() { ({ G } = { G: 1 }); } } new G().m()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("class H { m() { for (H of [1]); } } new H().m()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { class C { m() { C = 2; } } new C().m(); })()");
        assert_eq!(out, "TypeError");

        let out =
            run_js("class A { static m() { return A; } } A = 5; [typeof A, typeof A.m].join();");
        assert_eq!(out, "number,undefined");

        let out = run_js("(() => { class A {} A = 5; return typeof A; })()");
        assert_eq!(out, "number");

        let out = run_js_err("class A extends (() => A)() {}");
        assert_eq!(out, "ReferenceError");

        let out =
            run_js("class A { static x = A; static { A.y = A; } } [A.x === A, A.y === A].join();");
        assert_eq!(out, "true,true");
    }

    #[test]
    fn const_pattern_bindings() {
        let out = run_js_err("(() => { const { a } = { a: 1 }; a = 2; })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { const [a] = [1]; a = 2; })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { const [...a] = [1]; a = 2; })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { const { a: { b } } = { a: { b: 1 } }; b = 2; })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { const { a = 5 } = {}; a = 2; })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { const { a } = { a: 1 }; (() => { a = 2; })(); })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { const { a } = { a: 1 }; a++; })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("const { a } = { a: 1 }; a = 2");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { for (const x of [1]) { x = 2; } })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { for (const x of [1]) { x++; } })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { for (const x in { a: 1 }) { x = 2; } })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("(() => { for (const { length } in { ab: 1 }) { length = 1; } })()");
        assert_eq!(out, "TypeError");

        let out = run_js_err("for (const x of [1]) { x = 2; }");
        assert_eq!(out, "TypeError");

        let out = run_js("(() => { const { a, b } = { a: 1, b: 2 }; return a + b; })()");
        assert_eq!(out, "3");

        let out = run_js(
            "(() => { const r = []; for (const x of [1, 2]) { r.push(() => x); } return r.map((f) => f()).join(); })()",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "(() => { let { a } = { a: 1 }; a = 2; for (let x of [1]) { x = 2; } for (var y of [1]) { y = 3; } return a + y; })()",
        );
        assert_eq!(out, "5");
    }

    #[test]
    fn array_destructuring_closes_iterator_on_throw() {
        let close_count = |pattern: &str| {
            run_js(&format!(
                "var closed = 0; function boom() {{ throw new Error('x'); }}\nvar it = {{ [Symbol.iterator]() {{ return {{ next() {{ return {{ value: undefined, done: false }}; }}, return() {{ closed++; return {{}}; }} }}; }} }};\ntry {{ {pattern} }} catch (e) {{}}\nclosed;"
            ))
        };

        let out = close_count("var [a = boom()] = it;");
        assert_eq!(out, "1");

        let out = close_count("let [a = boom()] = it;");
        assert_eq!(out, "1");

        let out = close_count("var [[b]] = it;");
        assert_eq!(out, "1");

        let out = close_count("(function ([x = boom()]) {})(it);");
        assert_eq!(out, "1");

        let out = close_count("var o = {}; [o.p = boom()] = it;");
        assert_eq!(out, "1");

        let out = close_count("var o = {}; [boom().p] = it;");
        assert_eq!(out, "1");

        let out = close_count("var [a] = it;");
        assert_eq!(out, "1");

        let out = close_count("var [a, b = boom()] = it;");
        assert_eq!(out, "1");

        let out = run_js(
            "var closed = 0; var it = { [Symbol.iterator]() { return { next() { throw 1; }, return() { closed++; return {}; } }; } };\ntry { var [a] = it; } catch (e) {}\nclosed;",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "var closed = 0; var it = { [Symbol.iterator]() { return { next() { return { done: true }; }, return() { closed++; return {}; } }; } };\ntry { var [p = (() => { throw 1; })()] = it; } catch (e) {}\nclosed;",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "var it = { [Symbol.iterator]() { return { next() { return { value: undefined, done: false }; }, return() { throw 'RT'; } }; } };\nvar caught; try { var [a = (() => { throw 'body'; })()] = it; } catch (e) { caught = e; }\ncaught;",
        );
        assert_eq!(out, "body");

        let out = run_js(
            "var it = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { throw 'RT'; } }; } };\nvar caught; try { var [a] = it; } catch (e) { caught = e; }\ncaught;",
        );
        assert_eq!(out, "RT");

        let out = run_js(
            "var log = []; function* gen() { try { yield undefined; yield 2; } finally { log.push('finally'); } }\ntry { var [c = (() => { throw new Error('g'); })()] = gen(); } catch (e) { log.push('caught'); }\nlog.join();",
        );
        assert_eq!(out, "finally,caught");
    }

    #[test]
    fn for_of_body_throw_keeps_original_exception() {
        let caught = |it: &str, body: &str| {
            run_js(&format!(
                "var n = 0; var it = {it};\nvar caught; try {{ for (var x of it) {{ {body} }} }} catch (e) {{ caught = e; }}\ncaught + ':' + n;"
            ))
        };
        let iter = |ret: &str| {
            format!(
                "{{ [Symbol.iterator]() {{ return this; }}, next() {{ return {{ value: 1, done: false }}; }}, {ret} }}"
            )
        };

        let out = caught(&iter("return() { n++; throw 'RT'; }"), "throw 'body';");
        assert_eq!(out, "body:1");

        let out = caught(&iter("get return() { throw 'GETRET'; }"), "throw 'body';");
        assert_eq!(out, "body:0");

        let out = caught(&iter("return: 5"), "throw 'body';");
        assert_eq!(out, "body:0");

        let out = caught(&iter("return() { n++; return 1; }"), "throw 'body';");
        assert_eq!(out, "body:1");

        let out = caught(&iter("return() { n++; return {}; }"), "throw 'body';");
        assert_eq!(out, "body:1");

        let out = caught(&iter("return() { n++; throw 'RT'; }"), "null.x;");
        assert!(out.starts_with("TypeError"));

        let out = caught(&iter("return() { n++; throw 'RT'; }"), "break;");
        assert_eq!(out, "RT:1");

        let out = run_js(
            "function* g() { try { yield 1; yield 2; } finally { throw 'RT'; } }\nvar caught; try { for (var x of g()) { throw 'body'; } } catch (e) { caught = e; }\ncaught;",
        );
        assert_eq!(out, "body");

        let out = run_js(
            "var n = 0; var it = { [Symbol.iterator]() { return this; }, next() { throw 'NX'; }, return() { n++; return {}; } };\nvar caught; try { for (var x of it) {} } catch (e) { caught = e; }\ncaught + ':' + n;",
        );
        assert_eq!(out, "NX:0");
    }

    #[test]
    fn destructuring_binding_patterns() {
        let out = run_js("function f([...{ length }]) { return length; }\nf([1, 2, 3]);");
        assert_eq!(out, "3");

        let out = run_js("function f({ a, b }) { return [a, b].join(','); }\nf({ a: 1, b: 2 });");
        assert_eq!(out, "1,2");

        let out = run_js(
            "function f({ w: { x, z } }) { return [x, z].join(','); }\nf({ w: { x: 1, z: 7 } });",
        );
        assert_eq!(out, "1,7");

        let out = run_js("function f([a = 1, b = 2]) { return [a, b].join(','); }\nf([]);");
        assert_eq!(out, "1,2");

        let out = run_js("let [fn = function () {}] = [];\nfn.name;");
        assert_eq!(out, "fn");

        let out = run_js_err_name("function f({}) {}\nf(null);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("let {} = undefined;");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("({} = null);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "function f({ a, ...rest }) { return JSON.stringify(rest); }\nf({ a: 1, b: 2, c: 3 });",
        );
        assert_eq!(out, r#"{"b":2,"c":3}"#);

        let out =
            run_js("var rest; ({ x: rest, ...rest } = { x: 1, y: 2 });\nJSON.stringify(rest);");
        assert_eq!(out, r#"{"y":2}"#);

        let out = run_js(
            "let k = 'b'; let { [k]: b, ...rest } = { a: 1, b: 2 };\n[b, JSON.stringify(rest)].join(',');",
        );
        assert_eq!(out, r#"2,{"a":1}"#);

        let out = run_js(
            "let { 1: one, ...rest } = { 1: 'x', 2: 'y' };\n[one, JSON.stringify(rest)].join(',');",
        );
        assert_eq!(out, r#"x,{"2":"y"}"#);

        let out = run_js(
            "let n = 0; let { a, ...rest } = { get a() { n++; }, b: 1 };\n[n, rest.b].join(',');",
        );
        assert_eq!(out, "1,1");

        let out = run_js(
            "let o = {}; Object.defineProperty(o, 'h', { value: 1 }); let { ...rest } = o;\n'h' in rest;",
        );
        assert_eq!(out, "false");

        let out = run_js("let s = Symbol(); let { ...rest } = { [s]: 1 };\nrest[s];");
        assert_eq!(out, "1");

        let out = run_js("let { ...rest } = 'ab';\nJSON.stringify(rest);");
        assert_eq!(out, r#"{"0":"a","1":"b"}"#);

        let out = run_js("let { 0: a, ...rest } = [5, 6];\nJSON.stringify(rest);");
        assert_eq!(out, r#"{"1":6}"#);

        let out =
            run_js("let { x, ...rest } = new Proxy({ x: 1, y: 2 }, {});\nJSON.stringify(rest);");
        assert_eq!(out, r#"{"y":2}"#);

        let out = run_js_err_name("let { ...rest } = null;");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "let src = { a: 1 }; let dst = {}; ({ ...dst[(src.b = 2, 'rest')] } = src);\nJSON.stringify(dst.rest);",
        );
        assert_eq!(out, r#"{"a":1,"b":2}"#);

        let out = run_js(
            "let log = []; let src = { get a() { log.push('get'); return 1; } }; let dst = {}; ({ ...dst[(log.push('key'), 'r')] } = src);\n[log.join(','), dst.r.a].join(';');",
        );
        assert_eq!(out, "key,get;1");

        let out = run_js(
            "let src = { a: 1 }; let dst = {}; let d2 = dst; ({ ...dst.r } = { get g() { dst = {}; return 0; } });\n[typeof d2.r, typeof dst.r].join(',');",
        );
        assert_eq!(out, "object,undefined");

        let out = run_js(
            "class C { #r; m(src) { ({ ...this.#r } = src); return JSON.stringify(this.#r); } }\nnew C().m({ a: 1 });",
        );
        assert_eq!(out, r#"{"a":1}"#);

        let out = run_js(
            "let out; for (let { a, b } = { a: 1, b: 2 }; ; ) { out = [String(a), String(b)].join(','); break; }\nout;",
        );
        assert_eq!(out, "1,2");

        let out = run_js("let i = 0, a = []; [a[i++] = i] = [];\na[0];");
        assert_eq!(out, "1");

        let out = run_js("let i = 0, a = []; ({ x: a[i++] = i } = {});\na[0];");
        assert_eq!(out, "1");

        let out = run_js("let i = 0, a = []; [...a[i++]] = [i];\nJSON.stringify(a);");
        assert_eq!(out, "[[0]]");

        let out = run_js(
            "let log = []; let it = { [Symbol.iterator]() { return { next() { log.push('next'); return { done: true }; } }; } };\n[(log.push('obj'), {})[(log.push('key'), 'k')] = log.push('init')] = it; log.join();",
        );
        assert_eq!(out, "obj,key,next,init");

        let out = run_js(
            "let log = []; let src = { get k() { log.push('get'); } };\n({ [(log.push('name'), 'k')]: (log.push('obj'), {}).k = log.push('init') } = src); log.join();",
        );
        assert_eq!(out, "name,obj,get,init");

        let out = run_js(
            "function f() { let b = [], c = b; [b[0] = (b = {}, 5)] = []; return c[0]; }\nf();",
        );
        assert_eq!(out, "5");

        let out = run_js(
            "class C { #x; m() { let j = 0; [this.#x = j++] = []; return this.#x + j; } }\nnew C().m();",
        );
        assert_eq!(out, "1");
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
            "let hits = 0; class A { set x(v) { hits++; } set y(v) { hits++; } }\nclass B extends A { x = 1; ['y'] = 2; static z = 3; }\nconst b = new B(); [hits, b.x, b.y, B.z, Object.keys(b).join(',')].join('|');",
        );
        assert_eq!(out, "0|1|2|3|x,y");

        let out = run_js(
            "const target = {}; class A { constructor() { return new Proxy(target, {}); } }\nclass B extends A { x = 1; ['y'] = 2; }\nconst b = new B(); [b.x, b.y, target.x, target.y].join(',');",
        );
        assert_eq!(out, "1,2,1,2");

        let out = run_js(
            "const log = []; class A { constructor() { return new Proxy({}, { defineProperty(t, k, d) { log.push(k + ':' + d.value + ':' + d.writable + ':' + d.enumerable + ':' + d.configurable); return Reflect.defineProperty(t, k, d); } }); } }\nclass B extends A { x = 10; ['y'] = 20; }\nconst b = new B(); [b.x, b.y, log.join('|')].join(';');",
        );
        assert_eq!(out, "10;20;x:10:true:true:true|y:20:true:true:true");

        let out = run_js(
            "class A { constructor() { return new Proxy({}, { defineProperty() { return false; } }); } }\nclass B extends A { x = 1; }\nlet err = ''; try { new B(); } catch (e) { err = e.name; }\nerr;",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "class A { constructor() { return new Uint8Array(2); } }\nclass B extends A { 0 = 263; [1] = { valueOf() { return 9; } }; tag = 'ok'; '01' = 5; }\nconst b = new B(); [b[0], b[1], b.tag, Object.getOwnPropertyDescriptor(b, '01').value].join(',');",
        );
        assert_eq!(out, "7,9,ok,5");

        let out = run_js(
            "class A { constructor() { return new BigInt64Array(1); } }\nclass B extends A { 0 = 42n; }\nclass C extends A { 0 = 1; }\nlet err = ''; try { new C(); } catch (e) { err = e.name; }\n[new B()[0].toString(), err].join(',');",
        );
        assert_eq!(out, "42,TypeError");

        let out = run_js(
            "class A { constructor() { return new Uint8Array(1); } }\nfunction tryKey(k) { class B extends A { [k] = 1; } try { new B(); return 'ok'; } catch (e) { return e.name; } }\n[tryKey(1), tryKey('-0'), tryKey(-1), tryKey(1.5), tryKey('NaN')].join(',');",
        );
        assert_eq!(out, "TypeError,TypeError,TypeError,TypeError,TypeError");

        let out = run_js(
            "const sym = Symbol('tag');\nclass AM { constructor() { return new Map(); } }\nclass BM extends AM { x = 1; [sym] = 'ok'; }\nconst m = new BM();\nclass AS { constructor() { return new Set([10]); } }\nclass BS extends AS { x = 3; }\nconst s = new BS();\nclass AE { constructor() { return new Error('boom'); } }\nclass BE extends AE { code = 500; }\nconst e = new BE();\n[m.size, m.x, m[sym], 'x' in m, sym in m, s.size, s.x, e.message, e.code].join(',');",
        );
        assert_eq!(out, "0,1,ok,true,true,1,3,boom,500");

        let out = run_js(
            "let n = 0; class C { [++n] = 1; } const a = new C(); const b = new C(); [n, Object.keys(a)[0], Object.keys(b)[0]].join(',');",
        );
        assert_eq!(out, "1,1,1");

        let out = run_js(
            "const log = []; const kObj = { toString() { log.push('toStr'); return 'p'; } };\nclass C { [kObj] = (log.push('inst'), 10); static [(log.push('sk'), 's')] = (log.push('sv'), 20); }\nconst c1 = new C(); const c2 = new C(); [c1.p, c2.p, C.s, log.join(',')].join('|');",
        );
        assert_eq!(out, "10|10|20|toStr,sk,sv,inst,inst");

        let out = run_js(
            "const classes = []; for (let i = 0; i < 3; i++) { classes.push(class { ['k' + i] = i * 10; }); }\nclasses.map((K, i) => new K()['k' + i]).join(',');",
        );
        assert_eq!(out, "0,10,20");

        let out = run_js(
            "function A() {} const p = A.prototype; class B extends A { [(A.prototype = {}, 'm')]() { return 1; } }\nObject.getPrototypeOf(B.prototype) === p;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "const log = []; function Base() {} const P = new Proxy(Base, { get(t, k) { if (k === 'prototype') log.push('proto'); return Reflect.get(t, k); } });\nclass B extends P { [(log.push('key'), 'm')]() {} }\n[Object.getPrototypeOf(B.prototype) === Base.prototype, log.join(',')].join('|');",
        );
        assert_eq!(out, "true|proto,key");

        let out = run_js(
            "let caught = ''; try { class C { [{ toString() { throw 'method-key'; } }]() {} } } catch (e) { caught = e; }\ncaught;",
        );
        assert_eq!(out, "method-key");

        let out = run_js(
            "let caught = ''; try { class C { [{ toString() { throw 'field-key'; } }] = 1; } } catch (e) { caught = e; }\ncaught;",
        );
        assert_eq!(out, "field-key");

        let out = run_js(
            "let caught = ''; try { const o = { [{ toString() { throw 'obj-key'; } }]: 1 }; } catch (e) { caught = e; }\ncaught;",
        );
        assert_eq!(out, "obj-key");

        let out = run_js(
            "function make() { return class { #x = 1; static has(o) { return #x in o; } static read(o) { return o.#x; } }; }\nconst A = make(); const B = make(); const a = new A(); let err = ''; try { B.read(a); } catch (e) { err = e.name; }\n[A.has(a), B.has(a), A.read(a), err].join(',');",
        );
        assert_eq!(out, "true,false,1,TypeError");

        let out = run_js(
            "const cs = []; for (let i = 0; i < 2; i++) { cs.push(class { #v = i; static has(o) { return #v in o; } }); }\nconst a = new cs[0](); const b = new cs[1](); [cs[0].has(a), cs[0].has(b), cs[1].has(a), cs[1].has(b)].join(',');",
        );
        assert_eq!(out, "true,false,false,true");

        let out = run_js(
            "let __priv_brand_0 = 42; class C { #x = __priv_brand_0; read() { return this.#x; } }\nnew C().read();",
        );
        assert_eq!(out, "42");

        let out = run_js("let __cls_key_0 = 99; class C { ['k'] = __cls_key_0; }\nnew C().k;");
        assert_eq!(out, "99");

        let out = run_js(
            "let __priv_brand_0 = 10; let __cls_key_1 = 20; class C { #x = __priv_brand_0; ['y'] = __cls_key_1; read() { return this.#x + this.y; } }\nnew C().read();",
        );
        assert_eq!(out, "30");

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
            "function tag(s, v) { return [s, v]; }\nfunction f(v) { return tag`x${v}`; }\nconst a = f(1); const b = f(2); const c = tag`x${3}`;\n[a[0] === b[0], a[0].raw === b[0].raw, a[0] === c[0], a[1], b[1], eval('tag`y${4}`')[0][0]].join(',');",
        );
        assert_eq!(out, "true,true,false,1,2,y");

        let out = run_js(
            "function tag(s) { const old = s[0]; const oldRaw = s.raw[0]; s[0] = 'bad'; s.raw[0] = 'badRaw'; s.length = 0; s.raw.length = 0; delete s[0]; let pushed = false; try { s.push('x'); } catch { pushed = true; } return [old, oldRaw, s.length, s.raw.length, Object.isFrozen(s), Object.isFrozen(s.raw), pushed].join(':'); }\nfunction f() { return tag`a\\nb`; }\n[f(), f()].join(',');",
        );
        assert_eq!(
            out,
            "a\nb:a\\nb:1:1:true:true:true,a\nb:a\\nb:1:1:true:true:true"
        );

        let out = run_js(
            "const obj = { a: 10, b: 20, [Symbol.unscopables]: { b: true } }; let b = 99; let out = 0; with (obj) { out = a + b; }\nout;",
        );
        assert_eq!(out, "109");

        let out = run_js(
            "const o = { x: 1 }; let out = 0; with (o) { let x = 2; x = 5; out = x; }\n[out, o.x].join(',');",
        );
        assert_eq!(out, "5,1");

        let out = run_js(
            "const o1 = { x: 1 }; const o2 = { y: 9 }; let r1 = 0; let r2 = 0; with (o1) { let x = 2; with (o2) { r1 = x + y; x = 7; } r2 = x; }\n[r1, r2, o1.x].join(',');",
        );
        assert_eq!(out, "11,7,1");

        let out = run_js(
            "const f = new Function('a', 'b', 'return a * b + 1'); [eval('2 + 3 * 4'), f(6, 7)].join(',');",
        );
        assert_eq!(out, "14,43");

        let out = run_js_err_name("(function () { 'use strict'; eval('with ({}) {}'); })();");
        assert_eq!(out, "SyntaxError");

        let out = run_js("(function () { eval('with ({}) {}'); return 'ok'; })();");
        assert_eq!(out, "ok");

        let out = run_js("(function () { 'use strict'; return eval('1 + 1'); })();");
        assert_eq!(out, "2");

        let out = run_js("(function () { 'use strict'; return eval('#!\\n1'); })();");
        assert_eq!(out, "1");

        let out = run_js("(function () { 'use strict'; return eval(5); })();");
        assert_eq!(out, "5");

        let out =
            run_js("eval = x => x;\n(function () { 'use strict'; return eval('hello'); })();");
        assert_eq!(out, "hello");

        let out = run_js(
            "const log = []; { using a = { [Symbol.dispose]() { log.push('a'); } }; using b = { [Symbol.dispose]() { log.push('b'); } }; log.push('body'); }\nlog.join(',');",
        );
        assert_eq!(out, "body,b,a");

        let out = run_js(
            "const log = []; try { using a = { [Symbol.dispose]() { log.push('a'); } }; using b = { [Symbol.dispose]() { log.push('b'); } }; throw 'err'; } catch (e) { log.push('catch:' + e); }\nlog.join(',');",
        );
        assert_eq!(out, "b,a,catch:err");

        let out = run_js(
            "const log = []; function fail() { throw 'init'; } try { using a = { [Symbol.dispose]() { log.push('a'); } }; using b = fail(); } catch (e) { log.push('catch:' + e); }\nlog.join(',');",
        );
        assert_eq!(out, "a,catch:init");

        let out = run_js(
            "const log = []; function f() { using r = { [Symbol.dispose]() { log.push('fn'); } }; throw 'boom'; } try { f(); } catch (e) { log.push('caught:' + e); }\nlog.join(',');",
        );
        assert_eq!(out, "fn,caught:boom");

        let out = run_js(
            "const log = []; function f() { try { using r = { [Symbol.dispose]() { log.push('r'); } }; return 1; } finally { log.push('fin'); throw 'finErr'; } } try { f(); } catch (e) { log.push('caught:' + e); }\nlog.join(',');",
        );
        assert_eq!(out, "r,fin,caught:finErr");

        let out = run_js(
            "const log = []; function f() { for (const x of [1]) { try { using r = { [Symbol.dispose]() { log.push('dispose'); } }; return; } finally { log.push('finally'); } } }\nf(); log.join(',');",
        );
        assert_eq!(out, "dispose,finally");

        let out = run_js(
            "const log = []; const it = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { log.push('close'); return {}; } }; } };\nfunction f() { using o = { [Symbol.dispose]() { log.push('outer'); } }; for (const x of it) { using r = { [Symbol.dispose]() { log.push('inner'); } }; try { return; } finally { log.push('fin'); } } }\nf(); log.join(',');",
        );
        assert_eq!(out, "fin,inner,close,outer");

        let out = run_js(
            "const log = []; function f() { using o = { [Symbol.dispose]() { log.push('dispose'); throw 'd'; } }; try { return; } finally { log.push('fin'); } }\ntry { f(); } catch (e) { log.push('caught:' + e); }\nlog.join(',');",
        );
        assert_eq!(out, "fin,dispose,caught:d");

        let out = run_js(
            "try { using r = { [Symbol.dispose]() { throw 'dispose'; } }; throw 'body'; } catch (e) { [e.name, e.error, e.suppressed].join(','); }",
        );
        assert_eq!(out, "SuppressedError,dispose,body");

        let out = run_js(
            "try { using a = { [Symbol.dispose]() { throw 'd1'; } }; using b = { [Symbol.dispose]() { throw 'd2'; } }; throw 'body'; } catch (e) { [e.name, e.error, e.suppressed.name, e.suppressed.error, e.suppressed.suppressed].join(','); }",
        );
        assert_eq!(out, "SuppressedError,d1,SuppressedError,d2,body");

        let out = run_js(
            "const log = []; try { using a = { [Symbol.dispose]() { log.push('a'); } }; using b = { [Symbol.dispose]() { throw 'd2'; } }; throw 'body'; } catch (e) { log.push([e.name, e.error, e.suppressed].join(':')); }\nlog.join(',');",
        );
        assert_eq!(out, "a,SuppressedError:d2:body");

        let out = run_js(
            "try { using a = { [Symbol.dispose]() { throw 'd1'; } }; using b = { [Symbol.dispose]() { throw 'd2'; } }; } catch (e) { [e.name, e.error, e.suppressed].join(','); }",
        );
        assert_eq!(out, "SuppressedError,d1,d2");

        let out = run_js(
            "function f() { using a = { [Symbol.dispose]() { throw 'd1'; } }; using b = { [Symbol.dispose]() { throw 'd2'; } }; return 1; } try { f(); } catch (e) { [e.name, e.error, e.suppressed].join(','); }",
        );
        assert_eq!(out, "SuppressedError,d1,d2");

        let out = run_js(
            "try { using outer = { [Symbol.dispose]() { throw 'out'; } }; { using inner = { [Symbol.dispose]() { throw 'in'; } }; throw 'body'; } } catch (e) { [e.name, e.error, e.suppressed.name, e.suppressed.error, e.suppressed.suppressed].join(','); }",
        );
        assert_eq!(out, "SuppressedError,out,SuppressedError,in,body");

        let out = run_js(
            "const log = []; const ds = new DisposableStack(); ds.defer(() => log.push('first')); ds.defer(() => log.push('second')); ds.dispose(); [log.join(','), ds.disposed].join('|');",
        );
        assert_eq!(out, "second,first|true");

        let out = run_js(
            "const ds = new DisposableStack(); [Object.keys(ds).length, typeof Object.getOwnPropertyDescriptor(DisposableStack.prototype, 'disposed').get].join();",
        );
        assert_eq!(out, "0,function");

        let out = run_js_err_name("DisposableStack();");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("DisposableStack.prototype.use.call({}, null);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("new DisposableStack().use(1);");
        assert_eq!(out, "TypeError");

        let out =
            run_js_err_name("const ds = new DisposableStack(); ds.dispose(); ds.defer(() => {});");
        assert_eq!(out, "ReferenceError");

        let out = run_js(
            "const ds = new DisposableStack(); ds.defer(() => { throw 'a'; }); ds.defer(() => { throw 'b'; }); try { ds.dispose(); } catch (e) { [e.name, e.error, e.suppressed].join(); }",
        );
        assert_eq!(out, "SuppressedError,a,b");

        let out = run_js(
            "const log = []; const ds = new DisposableStack(); ds.adopt(1, v => log.push(v)); const moved = ds.move(); ds.dispose(); moved.dispose(); [ds.disposed, log.join()].join();",
        );
        assert_eq!(out, "true,1");

        let out = run_js_err_name(
            "AsyncDisposableStack.prototype.use.call(new DisposableStack(), null);",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; const s = new AsyncDisposableStack(); s.use({ [Symbol.dispose]() { log.push('sync'); return Promise.reject(); } }); s.defer(async () => { log.push('async'); }); s.disposeAsync().then(() => console.log(log.join())); log.push('started');",
        );
        assert_eq!(out, "async,started,sync");

        let out = run_js(
            "AsyncDisposableStack.prototype.disposeAsync.call({}).catch(e => console.log(e.name));",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const s = new AsyncDisposableStack(); s.defer(() => { throw 'x'; }); s.disposeAsync().catch(e => console.log(e));",
        );
        assert_eq!(out, "x");

        let out = run_js_with_gc(
            "const log = []; const s = new DisposableStack(); for (let i = 0; i < 4; i++) s.adopt({ i }, v => { for (let j = 0; j < 64; j++) [{ j }]; log.push(v.i); }); for (let j = 0; j < 64; j++) [{ j }]; s.dispose(); log.join();",
        );
        assert_eq!(out, "3,2,1,0");

        let out = run_js_with_gc(
            "const log = []; const s = new AsyncDisposableStack(); for (let i = 0; i < 4; i++) s.use({ i, async [Symbol.asyncDispose]() { for (let j = 0; j < 64; j++) [{ j }]; log.push(this.i); } }); s.disposeAsync().then(() => console.log(log.join()));",
        );
        assert_eq!(out, "3,2,1,0");

        let out = run_js(
            "const Custom = { [Symbol.hasInstance](x) { return x && x.magic === 7; } }; [{ magic: 7 } instanceof Custom, { magic: 1 } instanceof Custom].join(',');",
        );
        assert_eq!(out, "true,false");
    }

    #[test]
    fn class_constructor_requires_new() {
        let result = run_js_err_name("class A {} A()");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class A {} A.call({})");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class A {} Reflect.apply(A, undefined, [])");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class A {} [1].map(A)");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class A {} A.bind(null)()");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("(class {})()");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class A {} class B extends A {} B()");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class A { x = 1 } A()");
        assert_eq!(result, "TypeError");

        let result = run_js(
            "let n = 0; class D extends Object { constructor() { n++; super(); } } try { D(); } catch (e) {} n",
        );
        assert_eq!(result, "0");

        let result = run_js(
            "class A { constructor() { this.x = 1; } } class B extends A { constructor() { super(); } } new B().x",
        );
        assert_eq!(result, "1");

        let result = run_js("class A {} Reflect.construct(A, []) instanceof A");
        assert_eq!(result, "true");

        let result = run_js("function F() { return 7; } F()");
        assert_eq!(result, "7");
    }

    #[test]
    fn class_heritage_requires_constructor() {
        let result = run_js_err_name("class X extends ({ m() {} }).m {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class X extends (() => {}) {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class X extends (function* () {}) {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class X extends (async function () {}) {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class X extends Math.max {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class X extends 5 {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class X extends {} {}");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("class X extends (() => {}).bind() {}");
        assert_eq!(result, "TypeError");

        let result = run_js("class X extends function () { this.a = 1; } {} new X().a");
        assert_eq!(result, "1");

        let result = run_js("class X extends new Proxy(function () {}, {}) {} typeof new X()");
        assert_eq!(result, "object");
    }

    #[test]
    fn private_members_on_collections_and_native_functions() {
        let result =
            run_js("class M extends Map { #x = 1; get x() { return this.#x; } } new M().x");
        assert_eq!(result, "1");

        let result = run_js(
            "class S extends Set { #m() { return 3; } get x() { return this.#m(); } } new S().x",
        );
        assert_eq!(result, "3");

        let result = run_js(
            "class B { constructor(o) { return o; } } class T extends B { #y = 1; static get(o) { return o.#y; } } new T(Math.max); T.get(Math.max)",
        );
        assert_eq!(result, "1");

        let result = run_js(
            "class M extends Map { #x = 1; static has(o) { return #x in o; } } [M.has(new Map), M.has(new M)].join()",
        );
        assert_eq!(result, "false,true");

        let result = run_js_err_name(
            "class M extends Map { #x = 1; static get(o) { return o.#x; } } M.get(new Map)",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "class M extends Set { #x = 1; static set(o) { o.#x = 2; } } M.set(new Set)",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "class B { constructor(o) { return o; } } class T extends B { #y = 1; } const m = new Map(); Object.preventExtensions(m); new T(m)",
        );
        assert_eq!(result, "TypeError");

        let result =
            run_js("class M extends Map { static #c = 3; static c() { return M.#c; } } M.c()");
        assert_eq!(result, "3");
    }

    #[test]
    fn using_scope_exit_by_break_and_continue() {
        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (const x of [1]) { using r = mk('d'); log.push('body'); break; }
log.join(',');",
        );
        assert_eq!(out, "body,d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (let i = 0; i < 2; i++) { using r = mk('d' + i); if (i === 0) continue; log.push('body' + i); }
log.join(',');",
        );
        assert_eq!(out, "d0,body1,d1");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (const x of [1]) { { using r = mk('d'); log.push('body'); break; } }
log.join(',');",
        );
        assert_eq!(out, "body,d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); switch (1) { case 1: { using r = mk('d'); log.push('case'); break; } }
log.join(',');",
        );
        assert_eq!(out, "case,d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); blk: { using r = mk('d'); log.push('body'); break blk; }
log.join(',');",
        );
        assert_eq!(out, "body,d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); outer: for (const x of [1]) { for (const y of [1]) { using r = mk('d'); break outer; } }
log.join(',');",
        );
        assert_eq!(out, "d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); outer: for (const x of [1, 2]) { using a = mk('a' + x); for (const y of [1]) { using b = mk('b' + x); continue outer; } }
log.join(',');",
        );
        assert_eq!(out, "b1,a1,b2,a2");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (const x of [1]) { using r = mk('d'); try { log.push('try'); break; } finally { log.push('fin'); } }
log.join(',');",
        );
        assert_eq!(out, "try,fin,d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); const it = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { log.push('close'); return {}; } }; } };
for (const x of it) { using r = mk('d'); break; }
log.join(',');",
        );
        assert_eq!(out, "d,close");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (using h = mk('head'); ;) { using r = mk('body'); break; }
log.join(',');",
        );
        assert_eq!(out, "body,head");

        let out = run_js(
            "try { for (;;) { using a = { [Symbol.dispose]() { throw 'd1'; } }; using b = { [Symbol.dispose]() { throw 'd2'; } }; break; } } catch (e) { [e.name, e.error, e.suppressed].join(','); }",
        );
        assert_eq!(out, "SuppressedError,d1,d2");

        let out = run_js(
            "const log = []; (async () => { for (const x of [1]) { await using r = { [Symbol.asyncDispose]() { log.push('d'); } }; log.push('body'); break; } console.log(log.join(',')); })();",
        );
        assert_eq!(out, "body,d");

        let out = run_js(
            "const log = []; function f() { while (true) { try { using r = { [Symbol.dispose]() { log.push('d'); } }; break; } finally { return; } } } f();
log.join(',');",
        );
        assert_eq!(out, "d");

        let out = run_js(
            "const log = []; function f() { for (const x of [1, 2]) { try { using r = { [Symbol.dispose]() { log.push('d'); } }; continue; } finally { return; } } } f();
log.join(',');",
        );
        assert_eq!(out, "d");

        let out = run_js(
            "const log = []; while (true) { try { using r = { [Symbol.dispose]() { log.push('d'); } }; break; } finally { using q = { [Symbol.dispose]() { log.push('q'); } }; break; } }
log.join(',');",
        );
        assert_eq!(out, "d,q");
    }

    #[test]
    fn using_scope_exit_in_top_level_bodies() {
        let out = run_esm(
            "import './m.mjs'; export default globalThis.log.join(',');",
            &[(
                "m.mjs",
                "globalThis.log = []; using r = { [Symbol.dispose]() { log.push('d'); } }; log.push('body');",
            )],
        );
        assert_eq!(out, "body,d");

        let out = run_esm(
            "try { await import('./m.mjs'); } catch {} export default globalThis.log.join(',');",
            &[(
                "m.mjs",
                "globalThis.log = []; using r = { [Symbol.dispose]() { log.push('d'); } }; log.push('body'); throw 1;",
            )],
        );
        assert_eq!(out, "body,d");

        let out = run_esm(
            "import './m.mjs'; export default globalThis.log.join(',');",
            &[(
                "m.mjs",
                "globalThis.log = []; using a = { [Symbol.dispose]() { log.push('a'); } }; using b = { [Symbol.dispose]() { log.push('b'); } };",
            )],
        );
        assert_eq!(out, "b,a");

        let out = run_esm(
            "import './m.mjs'; export default globalThis.log.join(',');",
            &[(
                "m.mjs",
                "globalThis.log = []; await using r = { async [Symbol.asyncDispose]() { log.push('d'); } }; log.push('body');",
            )],
        );
        assert_eq!(out, "body,d");

        let out = run_js(
            "const log = []; class C { static { using r = { [Symbol.dispose]() { log.push('d'); } }; log.push('body'); } }\nlog.push('after'); log.join(',');",
        );
        assert_eq!(out, "body,d,after");

        let out = run_js(
            "const log = []; try { class C { static { using r = { [Symbol.dispose]() { log.push('d'); } }; throw 'e'; } } } catch (e) { log.push('caught:' + e); }\nlog.join(',');",
        );
        assert_eq!(out, "d,caught:e");
    }

    #[test]
    fn using_resources_of_for_of_heads() {
        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (using a of [mk('d1'), mk('d2')]) log.push('body');
log.join(',');",
        );
        assert_eq!(out, "body,d1,body,d2");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (using a of [null, undefined]) log.push('body');
log.join(',');",
        );
        assert_eq!(out, "body,body");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); try { for (using a of [mk('d')]) { throw 'e'; } } catch (e) { log.push('caught:' + e); }
log.join(',');",
        );
        assert_eq!(out, "d,caught:e");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function f() { for (using a of [mk('d')]) { return 1; } }
f(); log.join(',');",
        );
        assert_eq!(out, "d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); for (using a of [mk('d1'), mk('d2')]) { if (1) continue; log.push('body'); }
log.join(',');",
        );
        assert_eq!(out, "d1,d2");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); const it = { [Symbol.iterator]() { return { next() { return { value: mk('d'), done: false }; }, return() { log.push('close'); return {}; } }; } };
for (using a of it) break;
log.join(',');",
        );
        assert_eq!(out, "d,close");

        let out = run_js(
            "const log = []; (async () => { for (await using a of [{ [Symbol.asyncDispose]() { log.push('d1'); } }, { [Symbol.asyncDispose]() { log.push('d2'); } }]) log.push('body'); console.log(log.join(',')); })();",
        );
        assert_eq!(out, "body,d1,body,d2");

        let out = run_js_err_name("for (using a of [5]) {}");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("for (using a of [{ [Symbol.dispose]: 1 }]) {}");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; try { for (using a of [{ [Symbol.dispose]() { log.push('d'); } }, {}]) log.push('body'); } catch (e) { log.push(e.name); }
log.join(',');",
        );
        assert_eq!(out, "body,d,TypeError");

        let out = run_js(
            "const log = []; (async () => { try { for (await using a of [{}]) log.push('body'); } catch (e) { log.push(e.name); } console.log(log.join(',')); })();",
        );
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn using_resources_of_suspended_generators() {
        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function* g() { using r = mk('d'); yield 1; log.push('after'); }
const it = g(); it.next(); log.push(JSON.stringify(it.return(7)));
log.join(',');",
        );
        assert_eq!(out, "d,{\"value\":7,\"done\":true}");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function* g() { using r = mk('d'); yield 1; }
for (const x of g()) break;
log.join(',');",
        );
        assert_eq!(out, "d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function* g() { using a = mk('a'); using b = mk('b'); yield 1; }
const it = g(); it.next(); it.return(1);
log.join(',');",
        );
        assert_eq!(out, "b,a");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function* g() { { using r = mk('d'); yield 1; } }
const it = g(); it.next(); it.return(1);
log.join(',');",
        );
        assert_eq!(out, "d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function* g() { yield 1; using r = mk('d'); yield 2; }
const it = g(); it.next(); it.return(1);
log.join(',');",
        );
        assert_eq!(out, "");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function* g() { using r = mk('d'); try { yield 1; } finally { log.push('fin'); } }
const it = g(); it.next(); it.return(1);
log.join(',');",
        );
        assert_eq!(out, "fin,d");

        let out = run_js(
            "const log = []; const mk = n => ({ [Symbol.dispose]() { log.push(n); } }); function* g() { using r = mk('d'); yield 1; }
const it = g(); it.next(); try { it.throw(new Error('x')); } catch (e) { log.push('caught'); }
log.join(',');",
        );
        assert_eq!(out, "d,caught");

        let out = run_js(
            "function* g() { using r = { [Symbol.dispose]() { throw new RangeError('d'); } }; yield 1; }
const it = g(); it.next(); try { it.return(1); } catch (e) { e.name; }",
        );
        assert_eq!(out, "RangeError");

        let out = run_js(
            "function* g() { using a = { [Symbol.dispose]() { throw 'd1'; } }; using b = { [Symbol.dispose]() { throw 'd2'; } }; yield 1; }
const it = g(); it.next(); try { it.return(1); } catch (e) { [e.name, e.error, e.suppressed].join(','); }",
        );
        assert_eq!(out, "SuppressedError,d1,d2");

        let out = run_js(
            "const log = []; async function* g() { using r = { [Symbol.dispose]() { log.push('d'); } }; yield 1; }
(async () => { const it = g(); await it.next(); log.push(JSON.stringify(await it.return(7))); console.log(log.join(',')); })();",
        );
        assert_eq!(out, "d,{\"value\":7,\"done\":true}");

        let out = run_js(
            "const log = []; async function* g() { await using r = { [Symbol.asyncDispose]() { log.push('d'); } }; yield 1; }
(async () => { for await (const x of g()) break; console.log(log.join(',')); })();",
        );
        assert_eq!(out, "d");
    }

    #[test]
    fn using_declaration_validation() {
        let out = run_js_err_name("{ using a = {}; }");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("{ using a = 5; }");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("{ using a = { [Symbol.dispose]: 1 }; }");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; try { { using a = {}; log.push('body'); } } catch (e) { log.push(e.name); }\nlog.join();",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; try { { using a = {}; using b = { [Symbol.dispose]() { log.push('b'); } }; } } catch (e) { log.push(e.name); }\nlog.join();",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; try { { using a = { [Symbol.dispose]() { log.push('a'); } }; using b = {}; log.push('body'); } } catch (e) { log.push(e.name); }\nlog.join();",
        );
        assert_eq!(out, "a,TypeError");

        let out = run_js(
            "const log = []; try { { using a = {}; throw new RangeError('body'); } } catch (e) { log.push(e.name); }\nlog.join();",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; const o = { [Symbol.dispose]() { log.push('orig'); } }; { using a = o; o[Symbol.dispose] = () => log.push('new'); }\nlog.join();",
        );
        assert_eq!(out, "orig");

        let out = run_js(
            "const log = []; const o = { get [Symbol.dispose]() { log.push('get'); return () => log.push('call'); } }; { using a = o; log.push('body'); }\nlog.join();",
        );
        assert_eq!(out, "get,body,call");

        let out = run_js(
            "const log = []; { using a = null; using b = undefined; log.push('ok'); }\nlog.join();",
        );
        assert_eq!(out, "ok");

        let out = run_js(
            "const log = []; function f() { using a = {}; log.push('body'); } try { f(); } catch (e) { log.push(e.name); }\nlog.join();",
        );
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn await_using_declarations() {
        let out = run_js(
            "const log = []; (async () => { { await using x = { async [Symbol.asyncDispose]() { await null; log.push('disposed'); } }; log.push('body'); } log.push('after'); console.log(log.join()); })();",
        );
        assert_eq!(out, "body,disposed,after");

        let out = run_js(
            "const log = []; (async () => { try { await using y = { async [Symbol.asyncDispose]() { await null; throw new Error('d'); } }; } catch (e) { log.push('caught ' + e.message); } console.log(log.join()); })();",
        );
        assert_eq!(out, "caught d");

        let out = run_js(
            "const log = []; const d = n => ({ async [Symbol.asyncDispose]() { await null; log.push(n); } }); (async () => { await using a = d('a'); await using b = d('b'); log.push('body'); })().then(() => console.log(log.join()));",
        );
        assert_eq!(out, "body,b,a");

        let out = run_js(
            "const log = []; (async () => { try { await using a = { async [Symbol.asyncDispose]() { await null; throw 'd'; } }; throw 'body'; } catch (e) { console.log([e.name, e.error, e.suppressed].join()); } })();",
        );
        assert_eq!(out, "SuppressedError,d,body");

        let out = run_js(
            "const log = []; async function f() { await using a = { async [Symbol.asyncDispose]() { await null; log.push('d'); } }; return 'ret'; } f().then(v => console.log(log.join() + v));",
        );
        assert_eq!(out, "dret");

        let out = run_js(
            "const log = []; (async () => { { await using a = { [Symbol.dispose]() { log.push('sync'); } }; log.push('body'); } console.log(log.join()); })();",
        );
        assert_eq!(out, "body,sync");

        let out = run_js(
            "const log = []; (async () => { { await using a = null; log.push('body'); } console.log(log.join()); })();",
        );
        assert_eq!(out, "body");

        let out = run_js(
            "const log = []; (async () => { for (let i = 0; i < 2; i++) { await using a = { async [Symbol.asyncDispose]() { await null; log.push('d' + i); } }; log.push('it' + i); } console.log(log.join()); })();",
        );
        assert_eq!(out, "it0,d0,it1,d1");

        let out = run_js(
            "const log = []; (async () => { try { { await using a = {}; log.push('body'); } } catch (e) { log.push(e.name); } try { { await using a = 5; log.push('body5'); } } catch (e) { log.push(e.name); } console.log(log.join()); })();",
        );
        assert_eq!(out, "TypeError,TypeError");

        let out = run_js(
            "const log = []; const o = { async [Symbol.asyncDispose]() { log.push('orig'); } }; (async () => { { await using a = o; o[Symbol.asyncDispose] = () => log.push('new'); } console.log(log.join()); })();",
        );
        assert_eq!(out, "orig");

        let out = run_js(
            "const log = []; const o = { get [Symbol.asyncDispose]() { log.push('get'); return () => log.push('call'); } }; (async () => { { await using a = o; log.push('body'); } console.log(log.join()); })();",
        );
        assert_eq!(out, "get,body,call");

        let out = run_js_with_gc(
            "const log = []; (async () => { await using a = { i: 1, async [Symbol.asyncDispose]() { for (let j = 0; j < 64; j++) [{ j }]; await null; log.push(this.i); } }; for (let j = 0; j < 64; j++) [{ j }]; })().then(() => console.log(log.join()));",
        );
        assert_eq!(out, "1");
    }

    #[test]
    fn async_iterator_dispose() {
        let out = run_js(
            "async function* ag() {} const proto = Object.getPrototypeOf(Object.getPrototypeOf(ag.prototype)); console.log(typeof proto[Symbol.asyncDispose]);",
        );
        assert_eq!(out, "function");

        let out = run_js(
            "const log = []; async function* ag() { try { yield 1; yield 2; } finally { log.push('fin'); } } (async () => { { await using g = ag(); await g.next(); } log.push('after'); console.log(log.join()); })();",
        );
        assert_eq!(out, "fin,after");

        let out = run_js(
            "const log = []; async function* ag() { try { yield 1; } finally { log.push('fin'); } } (async () => { { await using g = ag(); } console.log(log.length); })();",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "async function* ag() { yield 1; } (async () => { const g = ag(); await g.next(); await g.next(); await g[Symbol.asyncDispose](); console.log('done'); })();",
        );
        assert_eq!(out, "done");

        let out = run_js(
            "async function* ag() {} const proto = Object.getPrototypeOf(Object.getPrototypeOf(ag.prototype)); const it = { __proto__: proto, return() { return Promise.reject(new Error('r')); } }; it[Symbol.asyncDispose]().catch(e => console.log(e.message));",
        );
        assert_eq!(out, "r");

        let out = run_js(
            "async function* ag() {} const proto = Object.getPrototypeOf(Object.getPrototypeOf(ag.prototype)); const it = { __proto__: proto, return(v) { return Promise.resolve(5); } }; it[Symbol.asyncDispose]().then(v => console.log(String(v)));",
        );
        assert_eq!(out, "undefined");

        let out = run_js(
            "const log = []; function* sg() { try { yield 1; } finally { log.push('fin'); } } { using g = sg(); g.next(); } log.push('after'); log.join();",
        );
        assert_eq!(out, "fin,after");
    }

    #[test]
    fn with_statement_object_environments() {
        let out = run_js(
            "var o = { x: 1 }; var f; with (o) { f = function () { return x; }; }\no.x = 2; f();",
        );
        assert_eq!(out, "2");

        let out = run_js(
            "var x = 'outer'; var o = { x: 1 }; var f; with (o) { f = () => x; }\ndelete o.x; f();",
        );
        assert_eq!(out, "outer");

        let out = run_js(
            "var fs = []; for (var i = 0; i < 2; i++) with ({ i }) { fs.push(() => i); }\nfs[0]() + ',' + fs[1]();",
        );
        assert_eq!(out, "0,1");

        let out =
            run_js("var o = { f() { return this; } }; var r; with (o) { r = f(); }\nr === o;");
        assert_eq!(out, "true");

        let out = run_js(
            "var o = { f() { return this; } }; var r; with (o) { r = (() => f())(); }\nr === o;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "var x = 0; var s = { get x() { delete this.x; return 2; } }; with (s) { x *= 3; }\n[s.x, x].join(',');",
        );
        assert_eq!(out, "6,0");

        let out = run_js(
            "var x = 0; var s = { get x() { delete this.x; return 2; } }; with (s) { x = (delete s.x, 5); }\n[s.x, x].join(',');",
        );
        assert_eq!(out, "5,0");

        let out = run_js(
            "var s = { get y() { delete this.y; return 1; } }; var r; with (s) { r = (function () { 'use strict'; try { y += 1; } catch (e) { return e.name; } })(); }\nr;",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js(
            "function f() { try { with ({}) { x = 1; } } catch (e) { return e.name; } let x; }\nf();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js("var o = { n: 1 }; with (o) { n++; ++n; }\no.n;");
        assert_eq!(out, "3");

        let out = run_js("var o = { v: 1 }; with (o) { var v = 2; }\n[o.v, v].join(',');");
        assert_eq!(out, "2,");

        let out =
            run_js("var o = { d: 1 }; var r; with (o) { r = delete d; }\n[r, 'd' in o].join(',');");
        assert_eq!(out, "true,false");

        let out = run_js("var r; with ({}) { r = typeof undeclared; }\nr;");
        assert_eq!(out, "undefined");

        let out = run_js("var r; with ('abc') { r = length; }\nr;");
        assert_eq!(out, "3");

        let out = run_js(
            "var log = []; var p = new Proxy({ x: 1 }, { has(t, k) { log.push('has:' + String(k)); return k in t; } }); with (p) { x; }\nlog.join(',');",
        );
        assert_eq!(out, "has:x,has:x");

        let out = run_js_err_name(
            "var p = new Proxy({}, { has() { throw new RangeError(); } }); with (p) { x; }",
        );
        assert_eq!(out, "RangeError");

        let out =
            run_js("var g; with ({ v: 7 }) { g = function* () { yield v; }; }\ng().next().value;");
        assert_eq!(out, "7");

        let out = run_js(
            "var x = 1, f; function g() { try { with ({ x: 2 }) { return; } } finally { f = () => x; } }\ng(); f();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "var x = 1, r; L: { try { with ({ x: 2 }) { break L; } } finally { r = x; } }\nr;",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "var x = 1, r; function g() { with ({ x: 2 }) { try { return; } finally { r = x; } } }\ng(); r;",
        );
        assert_eq!(out, "2");

        let out =
            run_js("var o = { f() { return this; } }; var r; with (o) { r = f?.(); }\nr === o;");
        assert_eq!(out, "true");

        let out = run_js_err_name("with ({}) { (function (a = (b = 1), b) {})(); }");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name("with ({}) { (function (a = b(), b) {})(); }");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name("with ({}) { (function (a = b``, b) {})(); }");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name("function f() { const k = 1; with ({}) { k = 2; } }\nf();");
        assert_eq!(out, "TypeError");

        let out =
            run_js_err_name("with ({}) { (function () { 'use strict'; undeclared = 1; })(); }");
        assert_eq!(out, "ReferenceError");
    }

    #[test]
    fn derived_constructor_this_binding() {
        let out = run_js_err_name(
            "class B {}\nclass C extends B { constructor() { this.x = 1; super(); } }\nnew C();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name(
            "class B {}\nclass C extends B { constructor() { super(this); } }\nnew C();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name(
            "class B { m() {} }\nclass C extends B { constructor() { super.m(); super(); } }\nnew C();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name(
            "class B {}\nclass C extends B { constructor() { super[super()]; } }\nnew C();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name(
            "class B {}\nclass C extends B { constructor(a = this) { super(); } }\nnew C();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js(
            "let n = 0; class B { constructor() { n++; } }\nclass C extends B { f = n; constructor() { super(); try { super(); } catch (e) { this.e = e.name; } } }\nconst c = new C(); [n, c.f, c.e].join();",
        );
        assert_eq!(out, "2,1,ReferenceError");

        let out = run_js(
            "class B { constructor() { this.b = 1; } }\nclass C extends B { constructor() { if (this === undefined) {} } }\nlet e = ''; try { new C(); } catch (x) { e = x.name; } e;",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js(
            "class B { constructor() { this.b = 1; } }\nclass C extends B { constructor() { const f = () => this; super(); this.same = f() === this; } }\nnew C().same;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "class B { constructor() { this.b = 2; } }\nclass C extends B { constructor() { (() => super())(); this.c = this.b; } }\nnew C().c;",
        );
        assert_eq!(out, "2");

        let out = run_js(
            "class B { constructor() { this.b = 3; } }\nclass C extends B { constructor() { return (() => { super(); return this; })(); } }\nnew C().b;",
        );
        assert_eq!(out, "3");

        let out = run_js_err_name(
            "class B {}\nclass C extends B { constructor() { (() => this)(); } }\nnew C();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name(
            "class B {}\nclass C extends B { constructor() { const f = () => super(); f(); f(); } }\nnew C();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js(
            "const cs = []; for (let i = 0; i < 2; i++) { class B { constructor() { this.i = i; } } cs.push(class extends B { constructor() { (() => super())(); } }); }\n[new cs[0]().i, new cs[1]().i].join();",
        );
        assert_eq!(out, "0,1");

        let out = run_js(
            "class A {}\nclass B extends A { x = (() => { throw 0; })(); constructor() { const f = () => this; try { super(); } catch {} this.f = f; } }\nconst b = new B(); b.f() === b;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "var probe; class A {}\nclass B extends A { field = probe(); constructor() { probe = () => this; super(); } }\nconst b = new B(); b.field === b;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "class A { m() { return 1; } }\nclass B extends A { constructor() { const f = () => super.m(); super(); this.x = f(); } }\nnew B().x;",
        );
        assert_eq!(out, "1");

        let out = run_js_err_name(
            "class A { m() {} }\nclass B extends A { constructor() { const f = () => super.m(); f(); super(); } }\nnew B();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js(
            "class A {}\nclass B extends A { constructor() { const f = () => { super(); return this; }; return { f }; } }\nnew B().f() instanceof B;",
        );
        assert_eq!(out, "true");

        let out = run_js_err_name(
            "class A {}\nclass B extends A { constructor() { const f = () => super(); f(); return { f }; } }\nnew B().f();",
        );
        assert_eq!(out, "ReferenceError");
    }

    #[test]
    fn private_methods_and_accessors() {
        let out = run_js(
            "class C { #m() {} get() { return this.#m; } }\nnew C().get() === new C().get();",
        );
        assert_eq!(out, "true");

        let out =
            run_js("class C { get #a() { return 1; } get() { return this.#a; } }\nnew C().get();");
        assert_eq!(out, "1");

        let out = run_js(
            "class A { m() { return 'A'; } }\nclass C extends A { #m() { return super.m(); } run(o) { return this.#m.call(o); } }\nnew C().run({});",
        );
        assert_eq!(out, "A");

        let out = run_js(
            "class A { get x() { return 'A'; } }\nclass C extends A { get #g() { return super.x; } run() { return this.#g; } }\nnew C().run();",
        );
        assert_eq!(out, "A");

        let out = run_js(
            "const cs = []; for (let i = 0; i < 2; i++) { cs.push(class { #m() { return i; } run() { return this.#m(); } }); }\n[new cs[0]().run(), new cs[1]().run()].join(',');",
        );
        assert_eq!(out, "0,1");

        let out = run_js_err_name(
            "class B { constructor(o) { return o; } }\nclass C extends B { #m() {} }\nconst o = {}; new C(o); new C(o);",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "class B { constructor(o) { return o; } }\nclass C extends B { get #a() {} set #a(v) {} }\nconst o = {}; new C(o); new C(o);",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "class B { constructor(o) { return o; } }\nclass C extends B { #f = 1; }\nnew C(Object.preventExtensions({}));",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "class B { constructor(o) { return o; } }\nclass C extends B { #m() {} }\nnew C(Object.freeze({}));",
        );
        assert_eq!(out, "TypeError");

        let out =
            run_js_err_name("class C { #f = (Object.preventExtensions(this), 1); }\nnew C();");
        assert_eq!(out, "TypeError");
    }

    /// Runs `src` after a `class` declaration `C` built from `body`, and returns the
    /// attributes of the own property `key` of `target` as
    /// `"<writable>,<enumerable>,<configurable>,<accessor parts>"`.
    fn class_element_attrs(body: &str, target: &str, key: &str) -> String {
        run_js(&format!(
            "class C {{ {body} }}\nconst d = Object.getOwnPropertyDescriptor({target}, {key});\n[d.writable, d.enumerable, d.configurable, typeof d.get, typeof d.set].join(',');"
        ))
    }

    #[test]
    fn object_method_super_properties() {
        let out = run_js(
            "const p = { m() { return 'p' + this.v; } };\nconst o = { v: 1, m() { return super.m(); } };\nObject.setPrototypeOf(o, p);\no.m();",
        );
        assert_eq!(out, "p1");

        let out = run_js(
            "const p = { get g() { return this.v; } };\nconst o = { v: 2, get g() { return super.g; } };\nObject.setPrototypeOf(o, p);\no.g;",
        );
        assert_eq!(out, "2");

        let out = run_js(
            "const p = { x: 3 };\nconst o = { m() { return () => super['x']; } };\nObject.setPrototypeOf(o, p);\no.m()();",
        );
        assert_eq!(out, "3");

        let out = run_js(
            "const p = { x: 4 };\nconst o = { *g() { yield super.x; } };\nObject.setPrototypeOf(o, p);\no.g().next().value;",
        );
        assert_eq!(out, "4");

        let out = run_js_err_name(
            "const o = { m() { return super.x; } };\nObject.setPrototypeOf(o, null);\no.m();",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "class A { static s() { return super.call === Function.prototype.call; } }\nA.s();",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "const o = { __proto__: { a: 5 }, m() { return super[{ toString() { return 'a'; } }]; } };\no.m();",
        );
        assert_eq!(out, "5");

        let out = run_js(
            "const o = { __proto__: { x: 1 }, m() { return super[{ toString() { Object.setPrototypeOf(o, { x: 2 }); return 'x'; } }]; } };\no.m();",
        );
        assert_eq!(out, "1");

        let out = run_js_with_temp_root_gc(
            "const o = { __proto__: { x: 1 }, m() { return super[{ toString() { Object.setPrototypeOf(o, { x: 2 }); for (let i = 0; i < 64; i++) [{}, {}]; return 'x'; } }]; } };\no.m();",
        );
        assert_eq!(out, "1");
    }

    #[test]
    fn super_method_call_forms() {
        let out = run_js(
            "const o = { __proto__: { f(...a) { return a.length + this.k; } }, k: 10, m(...a) { return super.f(...a); } };\no.m(1, 2);",
        );
        assert_eq!(out, "12");

        let out = run_js(
            "const o = { __proto__: { f(a, b) { return a + b; } }, m(r) { return super['f'](1, ...r); } };\no.m([2]);",
        );
        assert_eq!(out, "3");

        let out = run_js(
            "const o = { __proto__: { f() { return this.k; } }, k: 4, m() { return super.f?.(); } };\no.m();",
        );
        assert_eq!(out, "4");

        let out = run_js("const o = { m() { return String(super.g?.()); } };\no.m();");
        assert_eq!(out, "undefined");

        let out = run_js(
            "const o = { __proto__: { a: 'xy' }, m() { return super.a?.length; } };\no.m();",
        );
        assert_eq!(out, "2");

        let out = run_js(
            "const o = { __proto__: { t(s, x) { return s[0] + x + this.k; } }, k: 'k', m() { return super.t`a${1}`; } };\no.m();",
        );
        assert_eq!(out, "a1k");

        let out = run_js(
            "class A {}\nclass B extends A { constructor() { super()?.x; } }\nnew B() instanceof A;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "class C { #p(...a) { return a.length; } m(a) { return this.#p(...a); } }\nnew C().m([1, 2, 3]);",
        );
        assert_eq!(out, "3");
    }

    #[test]
    fn super_property_assignment() {
        let out = run_js(
            "const p = { set x(v) { this.y = v * 2; } };\nconst o = { __proto__: p, m() { super.x = 2; super.z = 3; return [this.y, this.z, p.z].join(); } };\no.m();",
        );
        assert_eq!(out, "4,3,");

        let out = run_js("class A { static s() { super.k = 1; return A.k; } }\nA.s();");
        assert_eq!(out, "1");

        let out = run_js(
            "const o = { __proto__: { a: 1 }, m() { super.a += 2; return this.a; } };\no.m();",
        );
        assert_eq!(out, "3");

        let out = run_js(
            "const o = { __proto__: { a: 1 }, m() { return [super['a']++, ++super.a, this.a].join(); } };\no.m();",
        );
        assert_eq!(out, "1,2,2");

        let out = run_js(
            "const o = { __proto__: { a: 0 }, m() { return [super.a ||= 5, super.b ??= 6, this.a, this.b].join(); } };\no.m();",
        );
        assert_eq!(out, "5,6,5,6");

        let out = run_js(
            "const o = { m() { [super.a, { b: super.b }] = [1, { b: 2 }]; return this.a + this.b; } };\no.m();",
        );
        assert_eq!(out, "3");

        let out =
            run_js("const o = { m() { (() => { super.k = 4; })(); return this.k; } };\no.m();");
        assert_eq!(out, "4");

        let out = run_js(
            "const p1 = { p: 1 };\nconst p2 = { p: -1 };\nconst key = { toString() { Object.setPrototypeOf(o, p2); return 'p'; } };\nconst o = { __proto__: p1, m() { return super[key] += 1; } };\no.m();",
        );
        assert_eq!(out, "2");

        let out = run_js_err_name(
            "class C { m() { Object.freeze(C.prototype); super.x = 1; } }\nC.prototype.m();",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const o = { m() { Object.freeze(o); super.x = 1; return this.x; } };\nString(o.m());",
        );
        assert_eq!(out, "undefined");

        let out = run_js_err_name(
            "const o = { m() { super.x = 1; } };\nObject.setPrototypeOf(o, null);\no.m();",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("const o = { m() { delete super.x; } };\no.m();");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name(
            "const o = { __proto__: null, m(k) { super[k]++; } };\no.m({ toString() { throw 0; } });",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "const o = { __proto__: null, m(k) { super[k] += 1; } };\no.m({ toString() { throw 0; } });",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "let n = 0; const k = { toString() { n++; return 'a'; } };\nconst o = { __proto__: { a: 1 }, m() { super[k]++; super[k] += 2; return [n, this.a].join(); } }; o.m();",
        );
        assert_eq!(out, "2,3");

        let out = run_js(
            "const o = { m() { let i = 0; [super[i++] = i] = []; return this[0]; } };\no.m();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "const o = { m() { let i = 0; ({ x: super[i++] = i } = {}); return this[0]; } };\no.m();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "const p1 = { set s(v) { this.r = v; } };\nconst o = { __proto__: p1, m() { [super.s = (Object.setPrototypeOf(o, {}), 1)] = []; return this.r; } };\no.m();",
        );
        assert_eq!(out, "1");

        let out =
            run_js("const o = { m() { ({ ...super.r } = { z: 1 }); return this.r.z; } };\no.m();");
        assert_eq!(out, "1");
    }

    #[test]
    fn class_element_descriptors() {
        let out = class_element_attrs("m() {}", "C.prototype", "'m'");
        assert_eq!(out, "true,false,true,undefined,undefined");

        let out = class_element_attrs("static m() {}", "C", "'m'");
        assert_eq!(out, "true,false,true,undefined,undefined");

        let out = class_element_attrs("*g() {}", "C.prototype", "'g'");
        assert_eq!(out, "true,false,true,undefined,undefined");

        let out = class_element_attrs("async a() {}", "C.prototype", "'a'");
        assert_eq!(out, "true,false,true,undefined,undefined");

        let out = class_element_attrs("['c' + 1]() {}", "C.prototype", "'c1'");
        assert_eq!(out, "true,false,true,undefined,undefined");

        let out = class_element_attrs("static [Symbol.iterator]() {}", "C", "Symbol.iterator");
        assert_eq!(out, "true,false,true,undefined,undefined");

        let out = class_element_attrs("get x() { return 1; } set x(v) {}", "C.prototype", "'x'");
        assert_eq!(out, ",false,true,function,function");

        let out = class_element_attrs("static set x(v) {}", "C", "'x'");
        assert_eq!(out, ",false,true,undefined,function");

        let out = class_element_attrs("get m() { return 1; } m() {}", "C.prototype", "'m'");
        assert_eq!(out, "true,false,true,undefined,undefined");

        let out = run_js(
            "class C { m() {} static s() {} }\nconst keys = []; for (const k in new C()) keys.push(k);\n[keys.length, C.propertyIsEnumerable('s')].join(',');",
        );
        assert_eq!(out, "0,false");

        let out = run_js_err_name("class C { static ['prototype']() {} }");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("class C { static get ['prototype']() {} }");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn iterator_wrapper_return() {
        let out = run_js(
            "let n = 0; const it = Iterator.from({ next() { return { done: true }; }, return() { n++; return {}; } }); it.next(); it.return(); n",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "let n = 0; const it = Iterator.from({ return() { return { value: ++n }; } }); it.return(); it.return().value",
        );
        assert_eq!(out, "2");

        let out = run_js_err_name(
            "const src = {}; const it = Iterator.from(src); it.return(); src.return = () => { throw new RangeError(); }; it.return()",
        );
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn flat_map_completion() {
        fn retains_inner(mapper: &str, finish: &str) -> bool {
            let src =
                format!("const it = Iterator.from([1]).flatMap({mapper}); it.next(); {finish}; it");
            let (value, heap) = eval_source(&src, "test.js").unwrap();
            let Some(sje_runtime::ExoticObject::IteratorHelper(helper)) =
                heap.get_object(value.as_obj_id().unwrap()).exotic()
            else {
                panic!()
            };
            let sje_runtime::IteratorHelperState::FlatMap { current_inner, .. } = helper.as_ref()
            else {
                panic!()
            };
            current_inner.is_some()
        }

        let retained = retains_inner("x => [x]", "");
        assert!(retained);

        let retained = retains_inner("x => [x]", "it.return()");
        assert!(!retained);

        let retained = retains_inner("x => [x]", "it.next()");
        assert!(!retained);

        let mapper = "function* () { try { yield 1; } finally { throw 1; } }";
        let retained = retains_inner(mapper, "try { it.return(); } catch {}");
        assert!(!retained);
    }

    #[test]
    fn iterator_helper_lifecycle() {
        let out = run_js(
            "let n = 0; const it = Iterator.prototype.take.call({ return() { n++; return it.return(); } }, 1); it.return(); n",
        );
        assert_eq!(out, "1");

        let out = run_js_err_name("const it = Iterator.from([1]).map(() => it.next()); it.next()");
        assert_eq!(out, "TypeError");

        let out =
            run_js_err_name("const it = Iterator.from([1]).filter(() => it.return()); it.next()");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const it = Iterator.from([1, 2]).map(() => { throw 1; }); try { it.next(); } catch {} it.next().done",
        );
        assert_eq!(out, "true");

        let out = run_js_err_name(
            "const it = Iterator.prototype.drop.call({ next() { return {value: 1}; }, return() { return it.next(); } }, 0); it.next(); it.return()",
        );
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn iterator_constructor_and_prototypes() {
        let out = run_js("class Sub extends Iterator {}\nnew Sub() instanceof Iterator");
        assert_eq!(out, "true");

        let out = run_js_err_name("new Iterator()");
        assert_eq!(out, "TypeError");

        let out = run_js("Object.prototype.toString.call([].values())");
        assert_eq!(out, "[object Array Iterator]");

        let out =
            run_js("Object.getPrototypeOf(Iterator.from({ next() {} })) === Iterator.prototype");
        assert_eq!(out, "false");

        let out = run_js("Iterator.prototype[Symbol.toStringTag]");
        assert_eq!(out, "Iterator");

        let out = run_js("Object.hasOwn(Iterator.prototype, 'next')");
        assert_eq!(out, "false");
    }

    #[test]
    fn iterator_helper_receivers() {
        let out = run_js(
            "Iterator.prototype.toArray.call({ get next() { let c = 2; return () => ({ done: --c < 0, value: c }); } }).join()",
        );
        assert_eq!(out, "1,0");

        let out = run_js(
            "let closed = false; try { Iterator.prototype.map.call({ return() { closed = true; return {}; } }); } catch {} closed",
        );
        assert_eq!(out, "true");

        let out = run_js_err_name("Iterator.prototype.take.call({ next() {} }, NaN)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Iterator.prototype.forEach.call(1, () => {})");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn iterator_chunking() {
        let out = run_js("Iterator.from([1, 2, 3, 4, 5]).chunks(2).toArray().join('|')");
        assert_eq!(out, "1,2|3,4|5");

        let out = run_js("Iterator.from([1, 2, 3]).windows(2).toArray().join('|')");
        assert_eq!(out, "1,2|2,3");

        let out = run_js("Iterator.from([1]).windows(2).toArray().length");
        assert_eq!(out, "0");

        let out = run_js("Iterator.from([1]).windows(2, 'allow-partial').toArray().join('|')");
        assert_eq!(out, "1");

        let out = run_js_err_name("Iterator.from([1]).chunks('2')");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Iterator.from([1]).windows(0)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Iterator.from([1]).windows(1, 'partial')");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "let closed = 0; const src = { i: 0, next() { return this.i < 3 ? { value: this.i++, done: false } : { done: true }; }, return() { closed++; return {}; } }; const it = Iterator.prototype.chunks.call(src, 2); it.next(); it.next(); it.return(); closed",
        );
        assert_eq!(out, "0");
    }

    #[test]
    fn iterator_concat() {
        let out =
            run_js("Iterator.concat([1, 2], new Set([3]), [], 'ab'.split('')).toArray().join()");
        assert_eq!(out, "1,2,3,a,b");

        let out = run_js_err_name("Iterator.concat([1], 'ab')");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "let opened = 0; const src = { [Symbol.iterator]() { opened++; return [1].values(); } }; const it = Iterator.concat(src, src); const before = opened; it.next(); [before, opened].join()",
        );
        assert_eq!(out, "0,1");

        let out = run_js(
            "let closed = 0; const src = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { closed++; return {}; } }; } }; const it = Iterator.concat(src); it.return(); const early = closed; it.next(); it.return(); [early, closed].join()",
        );
        assert_eq!(out, "0,0");

        let out = run_js(
            "let closed = 0; const src = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { closed++; return {}; } }; } }; const it = Iterator.concat(src); it.next(); it.return(); it.return(); closed",
        );
        assert_eq!(out, "1");
    }

    /// Runs `expr` with `src` bound to an endless iterator of `1` and `closed` to the
    /// number of calls to its `return` method.
    fn run_closing_iter(expr: &str) -> String {
        run_js(&format!(
            "let closed = 0; const src = {{ next() {{ return {{ value: 1, done: false }}; }}, return() {{ closed++; return {{}}; }} }}; {expr}"
        ))
    }

    #[test]
    fn iterator_includes() {
        let out = run_js("Iterator.from([1, NaN, -0]).includes(NaN)");
        assert_eq!(out, "true");

        let out = run_js("[1].values().includes(2)");
        assert_eq!(out, "false");

        let out = run_js("[1, 2, 1].values().includes(1, 1)");
        assert_eq!(out, "true");

        let out = run_js("[1, 2].values().includes(1, Infinity)");
        assert_eq!(out, "false");

        let out = run_js_err_name("[1].values().includes(1, '1')");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("[1].values().includes(1, -1)");
        assert_eq!(out, "RangeError");

        let out = run_closing_iter("[Iterator.prototype.includes.call(src, 1), closed].join()");
        assert_eq!(out, "true,1");
    }

    #[test]
    fn iterator_join() {
        let out = run_js("[1, null, 'a', undefined].values().join()");
        assert_eq!(out, "1,,a,");

        let out = run_js("[1, 2].values().join(' - ')");
        assert_eq!(out, "1 - 2");

        let out = run_js("JSON.stringify([].values().join())");
        assert_eq!(out, "\"\"");

        let out = run_js(
            "let closed = 0; const src = { next() { return { value: Symbol(), done: false }; }, return() { closed++; return {}; } }; try { Iterator.prototype.join.call(src); } catch {} closed",
        );
        assert_eq!(out, "1");

        let out = run_js_err_name("Iterator.prototype.join.call(1)");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn iterator_zip() {
        let out = run_js("Iterator.zip([[1, 2, 3], 'ab'.split('')]).toArray().join('|')");
        assert_eq!(out, "1,a|2,b");

        let out = run_js(
            "Iterator.zip([[1, 2], [3]], { mode: 'longest', padding: [8, 9] }).toArray().join('|')",
        );
        assert_eq!(out, "1,3|2,9");

        let out = run_js_err_name("Iterator.zip([[1, 2], [3]], { mode: 'strict' }).toArray()");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Iterator.zip([], { mode: 'short' })");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Iterator.zip(['ab'])");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; const iter = (name) => ({ next() { return { value: name, done: false }; }, return() { log.push(name); return {}; } }); const it = Iterator.zip([iter('a'), iter('b')]); it.next(); it.return(); log.join()",
        );
        assert_eq!(out, "b,a");

        let out = run_js(
            "const log = []; const iter = { next() { return { done: false }; }, return() { log.push('closed'); return {}; } }; Iterator.zip([iter, [1]]).toArray(); log.join()",
        );
        assert_eq!(out, "closed");
    }

    #[test]
    fn iterator_zip_keyed() {
        let out = run_js(
            "const r = Iterator.zipKeyed({ a: [1, 2], b: [3, 4], c: undefined }).toArray(); [Object.getPrototypeOf(r[0]), Object.keys(r[1]).join(), r[1].a, r[1].b].join()",
        );
        assert_eq!(out, ",a,b,2,4");

        let out = run_js(
            "const r = Iterator.zipKeyed({ a: [1], b: [] }, { mode: 'longest', padding: { b: 0 } }).toArray(); r.map(o => o.a + ':' + o.b).join()",
        );
        assert_eq!(out, "1:0");
    }

    #[test]
    fn iterators_and_iterator_helpers() {
        let out = run_js(
            "let closed = false; const range = { [Symbol.iterator]() { let i = 1; return { next() { return i <= 5 ? { value: i++, done: false } : { value: undefined, done: true }; }, return() { closed = true; return { value: undefined, done: true }; } }; } }; let out = []; for (const x of range) { out.push(x); if (x === 3) break; }\n[out.join(','), closed].join('|');",
        );
        assert_eq!(out, "1,2,3|true");

        let out = run_js(
            "const [a, b, ...rest] = new Set([10, 20, 30, 40]); [a, b, rest.join('-')].join('|');",
        );
        assert_eq!(out, "10|20|30-40");

        let out = run_js(
            "const res = Iterator.from([1, 2, 3, 4, 5, 6]).filter(x => x % 2 === 0).map(x => x * 10).drop(1).take(2).toArray(); res.join(',');",
        );
        assert_eq!(out, "40,60");

        let out = run_js(
            "const fm = Iterator.from([1, 2, 3]).flatMap(x => [x, x * 10]).reduce((a, b) => a + b, 0); const found = Iterator.from([5, 12, 8]).find(x => x > 10); const someOk = Iterator.from([1, 2, 3]).some(x => x === 2); const everyOk = Iterator.from([2, 4, 6]).every(x => x % 2 === 0); [fm, found, someOk, everyOk].join(',');",
        );
        assert_eq!(out, "66,12,true,true");

        let out = run_js(
            "const m = new Map([['a', 1], ['b', 2]]); const pairs = []; for (const [k, v] of m) pairs.push(k + '=' + v); pairs.join(',');",
        );
        assert_eq!(out, "a=1,b=2");

        let out = run_js("function* g() { return 7; }\nconst [x = 9] = g(); x;");
        assert_eq!(out, "9");

        let out = run_js("function* g() { return 7; }\nconst [y] = g(); String(y);");
        assert_eq!(out, "undefined");

        let out = run_js(
            "function* g() { yield 1; return 7; }\nlet a, b, c; [a, b = 9, c] = g(); [a, b, String(c)].join(',');",
        );
        assert_eq!(out, "1,9,undefined");

        let out = run_js(
            "Array.prototype[Symbol.iterator] = function* () { yield 9; }; const a = []; for (const x of [1]) a.push(x); [a.join(','), [...[1]].join(',')].join('|');",
        );
        assert_eq!(out, "9|9");

        let out = run_js(
            "Object.defineProperty(Array.prototype, Symbol.iterator, { configurable: true, get() { return function* () { yield 42; }; } }); [...[1, 2]].join(',');",
        );
        assert_eq!(out, "42");

        let out = run_js(
            "String.prototype[Symbol.iterator] = function* () { yield 'X'; }; [...'ab'].join(',');",
        );
        assert_eq!(out, "X");

        let out = run_js(
            "Map.prototype[Symbol.iterator] = function* () { yield 'm'; }; [...new Map([['a', 1]])].join(',');",
        );
        assert_eq!(out, "m");

        let out = run_js(
            "Set.prototype[Symbol.iterator] = function* () { yield 's'; }; [...new Set([1, 2])].join(',');",
        );
        assert_eq!(out, "s");

        let out = run_js(
            "const proto = Object.getPrototypeOf([][Symbol.iterator]()); const orig = proto.next; proto.next = function() { const r = orig.call(this); return r.done ? r : { value: r.value * 10, done: false }; }; [...[1, 2]].join(',');",
        );
        assert_eq!(out, "10,20");

        let out = run_js("Iterator.from({ next: () => ({ value: 7, done: true }) }).next().value;");
        assert_eq!(out, "7");

        let out = run_js("Iterator.from({ next: () => ({ value: 42, done: true }) }).next().done;");
        assert_eq!(out, "true");

        let run_done_val = |expr: &str| {
            run_js(&format!(
                "let v = 0; const it = {{ next: () => ({{ done: true, get value() {{ v++; return 42; }} }}) }}; {expr}; v;"
            ))
        };

        let out = run_done_val("Iterator.from(it).next().value");
        assert_eq!(out, "1");

        let out = run_done_val("Object.groupBy(Iterator.from(it), () => 'k')");
        assert_eq!(out, "0");

        let out = run_done_val("Object.groupBy({ [Symbol.iterator]: () => it }, () => 'k')");
        assert_eq!(out, "0");
    }

    #[test]
    fn generators_promises_and_async_await() {
        let out = run_js(
            "function* count(n) { for (let i = 1; i <= n; i++) yield i; }\n[...count(4)].join(',');",
        );
        assert_eq!(out, "1,2,3,4");

        let out = run_js(
            "function* echo() { const a = yield 1; const b = yield a + 10; return b * 2; }\nconst g = echo(); [g.next().value, g.next(5).value, g.next(7).value, g.next().done].join(',');",
        );
        assert_eq!(out, "1,15,14,true");

        let out = run_js(
            "function* inner() { yield 'a'; yield 'b'; return 'end'; }\nfunction* outer() { const r = yield* inner(); yield r; }\n[...outer()].join(',');",
        );
        assert_eq!(out, "a,b,end");

        let out = run_js(
            "function* inner() { try { yield 1; } catch (e) { yield 'caught:' + e; } }\nfunction* outer() { yield* inner(); }\nconst g = outer(); g.next(); g.throw('x').value;",
        );
        assert_eq!(out, "caught:x");

        let out = run_js(
            "const log = []; function* inner() { try { yield 1; } finally { log.push('inner'); } }\nfunction* outer() { yield* inner(); }\nconst g = outer(); g.next(); const r = g.return(5); [r.value, r.done, log.join(',')].join(':');",
        );
        assert_eq!(out, "5:true:inner");

        let out = run_js(
            "const log = []; function mk(name) { return { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { log.push(name); return {}; } }; } }; }\nfunction f() { for (const a of mk('A')) { try { for (const b of mk('B')) { try { return; } finally { log.push('f1'); } } } finally { log.push('f2'); } } }\nf(); log.join(',');",
        );
        assert_eq!(out, "f1,B,f2,A");

        let out = run_js(
            "function* catcher() { try { yield 1; } catch (e) { yield 'caught:' + e; } }\nconst g = catcher(); [g.next().value, g.throw('err').value, g.next().done].join(',');",
        );
        assert_eq!(out, "1,caught:err,true");

        let out = run_js(
            "const log = []; Promise.resolve(1).then(x => x + 2).then(x => { log.push(x); }).finally(() => { log.push('fin'); }); log.push('sync'); queueMicrotask(() => log.push('qm'));\nPromise.resolve().then(() => Promise.resolve()).then(() => Promise.resolve()).then(() => console.log(log.join(',')));",
        );
        assert_eq!(out, "sync,qm,3,fin");

        let out = run_js(
            "const { promise, resolve } = Promise.withResolvers(); resolve(42); Promise.all([promise, Promise.try((a, b) => a + b, 3, 4)]).then(v => console.log(v.join(',')));",
        );
        assert_eq!(out, "42,7");

        let out = run_js(
            "Promise.allSettled([Promise.resolve(1), Promise.reject('no')]).then(r => console.log(r.map(x => x.status + ':' + (x.value ?? x.reason)).join(',')));",
        );
        assert_eq!(out, "fulfilled:1,rejected:no");

        let out = run_js(
            "Promise.any([Promise.reject('e1'), Promise.reject('e2')]).catch(e => console.log(e.name + ':' + e.errors.join(',')));",
        );
        assert_eq!(out, "AggregateError:e1,e2");

        let out = run_js(
            "let n = 0; function C(ex) { n++; return new Promise(ex); } const p = Promise.resolve(1); p.constructor = { [Symbol.species]: C }; p.then(v => console.log(n + ':' + v));",
        );
        assert_eq!(out, "1:1");

        let out = run_js(
            "const log = []; const it = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { log.push('close'); return {}; } }; } }; function C(ex) { return new Promise(ex); } C.resolve = () => { throw 'x'; }; Promise.all.call(C, it).catch(e => console.log(e + ':' + log.join(',')));",
        );
        assert_eq!(out, "x:close");

        let out = run_js(
            "const log = []; const p = Promise.resolve(1); Object.defineProperty(p, 'constructor', { get() { log.push('ctor'); return Promise; } }); new Promise(r => r(p)); log.push('sync'); Promise.resolve().then(() => console.log(log.join(',')));",
        );
        assert_eq!(out, "sync,ctor");

        let out = run_js(
            "Promise.allKeyed({ a: 1, b: Promise.resolve(2) }).then(r => console.log((Object.getPrototypeOf(r) === null) + ':' + r.a + ',' + r.b));",
        );
        assert_eq!(out, "true:1,2");

        let out = run_js(
            "Promise.allSettledKeyed({ x: Promise.reject('no') }).then(r => console.log(r.x.status + ':' + r.x.reason));",
        );
        assert_eq!(out, "rejected:no");

        let out = run_js(
            "const o = { a: 1 }; Object.defineProperty(o, 'h', { value: 2 }); Promise.allKeyed(o).then(r => console.log(Object.keys(r).join()));",
        );
        assert_eq!(out, "a");

        let out = run_js(
            "async function compute(x) { const a = await Promise.resolve(x + 1); const b = await Promise.resolve(a * 2); return b; }\ncompute(10).then(v => console.log(v));",
        );
        assert_eq!(out, "22");

        let out = run_js(
            "async function failTest() { try { await Promise.reject('bad'); return 'nope'; } catch (e) { return 'ok:' + e; } }\nfailTest().then(v => console.log(v));",
        );
        assert_eq!(out, "ok:bad");

        let out = run_js(
            "async function* agen() { yield await Promise.resolve(10); yield await Promise.resolve(20); yield await Promise.resolve(30); }\n(async () => { let s = 0; for await (const x of agen()) s += x; console.log(s); })();",
        );
        assert_eq!(out, "60");

        let (out, gcs) = run_js_gc(
            "async function f() { for (let i = 0; i < 500; i++) { const x = { i }; } return 42; }\nf().then(v => console.log(v));",
            100,
        );
        assert_eq!(out, "42");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc(
            "async function f() { for (let i = 0; i < 300; i++) { const x = { i }; } const a = await Promise.resolve(20); for (let i = 0; i < 300; i++) { const y = { i }; } return a + 22; }\nf().then(v => console.log(v));",
            100,
        );
        assert_eq!(out, "42");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc(
            "async function* g() { for (let i = 0; i < 300; i++) { const x = { i }; } yield 7; for (let i = 0; i < 300; i++) { const y = { i }; } return 9; }\nconst it = g(); it.next().then(a => it.next().then(b => console.log(a.value + ',' + b.value + ',' + b.done)));",
            100,
        );
        assert_eq!(out, "7,9,true");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc(
            "function C(ex) { for (let i = 0; i < 64; i++) { const junk = { i }; } return new Promise(ex); }\nconst p = Promise.resolve(1); p.constructor = { [Symbol.species]: C }; p.finally(() => ({ then(r) { console.log('then'); r(); } }));",
            8,
        );
        assert_eq!(out, "then");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc(
            "function C(ex) { const q = new Promise(ex); Object.defineProperty(q, 'then', { get() { for (let i = 0; i < 64; i++) { const junk = { i }; } return Promise.prototype.then; } }); return q; }\nconst p = Promise.resolve(1); p.constructor = { [Symbol.species]: C }; p.finally(() => {}).then(v => console.log(v));",
            8,
        );
        assert_eq!(out, "1");
        assert!(gcs > 0);

        let out = run_js(
            "async function* g() { await 0; yield 1; yield 2; }\nconst i = g(); Promise.all([i.next(), i.next()]).then(r => console.log(r[0].value + ',' + r[1].value));",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "async function* g() { await 0; yield 1; await 0; yield 2; }\nconst i = g(); Promise.all([i.next(), i.next(), i.next()]).then(r => console.log(r.map(x => String(x.value) + ':' + x.done).join(',')));",
        );
        assert_eq!(out, "1:false,2:false,undefined:true");

        let out = run_js(
            "async function* g() { await 0; yield 1; yield 2; }\nconst i = g(); Promise.all([i.next(), i.return(99)]).then(r => console.log(r.map(x => x.value + ':' + x.done).join(',')));",
        );
        assert_eq!(out, "1:false,99:true");

        let out = run_js(
            "async function* g() { yield Promise.resolve(7); }\ng().next().then(r => console.log(r.value === 7));",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "async function* g() { yield Promise.reject('boom'); }\ng().next().catch(e => console.log('rej:' + e));",
        );
        assert_eq!(out, "rej:boom");

        let out = run_js(
            "async function* g() { try { yield Promise.reject('bad'); } catch (e) { yield 'caught:' + e; } }\ng().next().then(r => console.log(r.value));",
        );
        assert_eq!(out, "caught:bad");

        let out = run_js(
            "async function* g() { return Promise.resolve(42); }\ng().next().then(r => console.log(r.value + ':' + r.done));",
        );
        assert_eq!(out, "42:true");

        let out = run_js(
            "async function* g() { yield* [Promise.resolve(1), Promise.resolve(2)]; }\n(async () => { const a = []; for await (const x of g()) a.push(x); console.log(a.join(',')); })();",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "const p = Promise.resolve(1); const it = { [Symbol.asyncIterator]() { return { next() { return { value: p, done: false }; } }; } };\nasync function* g() { yield* it; }\ng().next().then(r => console.log(r.value === p));",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "const log = []; const it = { [Symbol.iterator]() { return { next() { return { value: Promise.reject('bad'), done: false }; }, return() { log.push('close'); return {}; } }; } };\n(async () => { try { for await (const x of it) {} } catch (e) { console.log(e + ':' + log.join(',')); } })();",
        );
        assert_eq!(out, "bad:close");

        let out = run_js(
            "const log = []; const it = { [Symbol.asyncIterator]() { return { next() { return { value: 1, done: false }; }, return() { log.push('return'); return {}; } }; } };\n(async () => { for await (const x of it) break; console.log(log.join(',')); })();",
        );
        assert_eq!(out, "return");

        let out = run_js(
            "let n = 0; const it = { [Symbol.asyncIterator]() { return { next() { return { value: 1, done: false }; }, return() { n++; throw new Error('x'); } }; } };\n(async () => { try { for await (const x of it) break; } catch (e) { console.log('caught:' + n); } })();",
        );
        assert_eq!(out, "caught:1");

        let out = run_js(
            "let n = 0; const it = { [Symbol.asyncIterator]() { return { next() { return { value: 1, done: false }; }, return() { n++; throw new Error('x'); } }; } };\n(async () => { try { for await (const x of it) { try { break; } catch (e) { console.log('inner'); } } } catch (e) { console.log('caught:' + n); } })();",
        );
        assert_eq!(out, "caught:1");

        let out = run_js(
            "const log = []; const it = { [Symbol.asyncIterator]() { return { next() { return { value: 1, done: false }; }, return() { log.push('close'); return {}; } }; } };\n(async () => { for await (const x of it) { try { break; } finally { log.push('finally'); } } console.log(log.join(',')); })();",
        );
        assert_eq!(out, "finally,close");

        let out = run_js(
            "const log = []; let i = 0; const it = { [Symbol.asyncIterator]() { return { next() { return { value: 1, done: i++ > 1 }; }, return() { log.push('close'); return {}; } }; } };\n(async () => { for await (const x of it) { try { break; } finally { log.push('finally'); continue; } } console.log(log.join(',')); })();",
        );
        assert_eq!(out, "finally,finally");

        let out = run_js(
            "const log = []; const it = { [Symbol.asyncIterator]() { return { next() { return { value: 1, done: false }; }, return() { log.push('close'); return {}; } }; } };\n(async () => { try { for await (const x of it) { try { return; } finally { log.push('inner'); } } } finally { log.push('outer'); } })().then(() => console.log(log.join(',')));",
        );
        assert_eq!(out, "inner,close,outer");

        let out = run_js(
            "async function* g() { yield 1; }\nconst i = g(); i.return(Promise.resolve(88)).then(r => console.log(r.value + ':' + r.done));",
        );
        assert_eq!(out, "88:true");

        let out = run_js(
            "async function* g() { yield 1; }\nconst i = g(); i.return(Promise.reject('ret-err')).catch(e => console.log('rej:' + e));",
        );
        assert_eq!(out, "rej:ret-err");

        let out = run_js(
            "let cleaned = false; function* g() { try { yield 1; } finally { cleaned = true; } }\nconst i = g(); const a = i.next(); const b = i.return(42); [a.value, b.value, b.done, cleaned].join(',');",
        );
        assert_eq!(out, "1,42,true,true");

        let out = run_js(
            "function* g() { try { yield 1; } finally { yield 2; } }\nconst i = g(); [i.next(), i.return(42), i.next()].map(r => r.value + ':' + r.done).join(',');",
        );
        assert_eq!(out, "1:false,2:false,42:true");

        let out = run_js(
            "function* g() { try { yield 1; } finally { return 99; } }\nconst i = g(); i.next(); const r = i.return(42); r.value + ':' + r.done;",
        );
        assert_eq!(out, "99:true");

        let out = run_js(
            "function* g() { try { yield 1; } finally { throw 'fin-err'; } }\nconst i = g(); i.next(); try { i.return(42); 'no'; } catch (e) { 'caught:' + e; }",
        );
        assert_eq!(out, "caught:fin-err");

        let out = run_js(
            "let cleaned = false; function* g() { try { yield 1; yield 2; } finally { cleaned = true; } }\nfor (const x of g()) { if (x === 1) break; }\ncleaned;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "const log = []; function* inner() { try { yield 1; yield 2; } finally { log.push('inner'); } }\nfunction* outer() { try { for (const x of inner()) { yield x; } } finally { log.push('outer'); } }\nconst i = outer(); i.next(); const r = i.return(7); [r.value, r.done, log.join('-')].join(',');",
        );
        assert_eq!(out, "7,true,inner-outer");

        let out = run_js(
            "let cleaned = false; async function* g() { try { yield 1; } finally { await 0; cleaned = true; } }\n(async () => { const i = g(); const a = await i.next(); const b = await i.return(Promise.resolve(42)); console.log([a.value, b.value, b.done, cleaned].join(',')); })();",
        );
        assert_eq!(out, "1,42,true,true");

        let out = run_js(
            "async function* g() { try { yield 1; } finally { yield 2; } }\n(async () => { const i = g(); const r = [await i.next(), await i.return(42), await i.next()]; console.log(r.map(x => x.value + ':' + x.done).join(',')); })();",
        );
        assert_eq!(out, "1:false,2:false,42:true");

        let out = run_js(
            "async function* g() { try { yield 1; } finally { return Promise.resolve(99); } }\n(async () => { const i = g(); await i.next(); const r = await i.return(42); console.log(r.value + ':' + r.done); })();",
        );
        assert_eq!(out, "99:true");

        let out = run_js(
            "const log = []; function* g() { try { try { yield 1; } finally { log.push('inner'); } } finally { log.push('outer'); throw 'boom'; } }\nconst i = g(); i.next(); let err = ''; try { i.return(10); } catch (e) { err = e; }\nlog.join(',') + ':' + err;",
        );
        assert_eq!(out, "inner,outer:boom");

        let out = run_js(
            "const log = []; function* g() { try { try { yield 1; } finally { log.push('inner'); } } catch (e) { log.push('catch:' + e); } finally { log.push('outer'); throw 'boom'; } }\nconst i = g(); i.next(); let err = ''; try { i.return(10); } catch (e) { err = e; }\nlog.join(',') + ':' + err;",
        );
        assert_eq!(out, "inner,outer:boom");

        let out = run_js(
            "const log = []; function* g() { try { try { yield 1; } finally { log.push('inner'); throw 'inner-boom'; } } catch (e) { log.push('catch:' + e); } finally { log.push('outer'); } }\nconst i = g(); i.next(); const r = i.return(10); [String(r.value), r.done, log.join(',')].join(':');",
        );
        assert_eq!(out, "undefined:true:inner,catch:inner-boom,outer");

        let out = run_js(
            "const log = []; function* inner() { try { yield 1; yield 2; } finally { log.push('inner'); } }\nfunction* outer() { try { for (const x of inner()) { yield x; } } finally { log.push('outer'); throw 'boom'; } }\nconst i = outer(); i.next(); let err = ''; try { i.return(7); } catch (e) { err = e; }\nlog.join(',') + ':' + err;",
        );
        assert_eq!(out, "inner,outer:boom");

        let out = run_js(
            "const log = []; function* g() { try { try { yield 1; } finally { log.push('inner'); } } finally { log.push('outer'); yield 2; } }\nconst i = g(); i.next(); const a = i.return(10); const b = i.return(20); [a.value, a.done, b.value, b.done, log.join(',')].join(':');",
        );
        assert_eq!(out, "2:false:20:true:inner,outer");

        let out = run_js(
            "const log = []; function* g() { try { try { yield 1; } finally { log.push('inner'); return 99; } } finally { log.push('outer'); throw 'boom'; } }\nconst i = g(); i.next(); let err = ''; try { i.return(10); } catch (e) { err = e; }\nlog.join(',') + ':' + err;",
        );
        assert_eq!(out, "inner,outer:boom");

        let out = run_js(
            "const log = []; async function* g() { try { try { yield 1; } finally { log.push('inner'); } } finally { log.push('outer'); throw 'boom'; } }\n(async () => { const i = g(); await i.next(); let err = ''; try { await i.return(10); } catch (e) { err = e; } console.log(log.join(',') + ':' + err); })();",
        );
        assert_eq!(out, "inner,outer:boom");

        let out = run_js(
            "let n = 0; function* g() { while (true) { try { break; } finally { n++; return 1; } } }\nconst r = g().next(); [r.value, r.done, n].join(',');",
        );
        assert_eq!(out, "1,true,1");

        let out = run_js(
            "let n = 0; function* g() { for (let i = 0; i < 2; i++) { try { continue; } finally { n++; return 2; } } }\nconst r = g().next(); [r.value, r.done, n].join(',');",
        );
        assert_eq!(out, "2,true,1");

        let out = run_js(
            "const log = []; function* g() { while (true) { try { try { break; } finally { log.push('inner'); return 3; } } finally { log.push('outer'); } } }\nconst r = g().next(); [r.value, r.done, log.join(',')].join(':');",
        );
        assert_eq!(out, "3:true:inner,outer");

        let out = run_js(
            "const log = []; function* inner() { try { yield 1; yield 2; } finally { log.push('close'); } }\nfunction* g() { outer: while (true) { try { for (const x of inner()) { break outer; } } finally { log.push('fin'); return 4; } } }\nconst r = g().next(); [r.value, r.done, log.join(',')].join(':');",
        );
        assert_eq!(out, "4:true:close,fin");

        let out = run_js(
            "const log = []; function* inner() { try { yield 1; yield 2; } finally { log.push('close'); } }\nfunction* g() { for (const x of inner()) { try { continue; } finally { log.push('fin'); return 5; } } }\nconst r = g().next(); [r.value, r.done, log.join(',')].join(':');",
        );
        assert_eq!(out, "5:true:fin,close");

        let (out, gcs) = run_js_gc(
            "let it; async function* g() { it.return({ get then() { for (let j = 0; j < 500; j++) { const x = { j }; } } }); }\nit = g(); it.next().then(r => console.log(r.done));",
            100,
        );
        assert_eq!(out, "true");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc(
            "let it; async function* g() { it.return({ get then() { for (let j = 0; j < 500; j++) { const x = { j }; } } }); yield 7; }\nit = g(); it.next().then(r => console.log(r.value + ':' + r.done));",
            100,
        );
        assert_eq!(out, "7:false");
        assert!(gcs > 0);
    }

    #[test]
    fn generator_parameter_binding() {
        let out = run_js_err("function* g({ x }) {}\ng(null)");
        assert_eq!(out, "TypeError");

        let out = run_js_err("async function* g([a]) {}\ng(1)");
        assert_eq!(out, "TypeError");

        let out = run_js_err("const o = { *m({ x }) {} };\no.m(null)");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = []; const src = { [Symbol.iterator]() { log.push('bind'); return [1][Symbol.iterator](); } };\nfunction* g([a]) { log.push('body'); yield a; }\nconst it = g(src); log.push('call'); const v = it.next().value; [log.join(','), v].join(':');",
        );
        assert_eq!(out, "bind,call,body:1");

        let out = run_js(
            "function* g([a]) { yield a; }\nconst it = g([1]); const r = it.return(2); [r.value, r.done, it.next().done].join(',');",
        );
        assert_eq!(out, "2,true,true");

        let out = run_js(
            "async function* g({ a }) { yield a; }\ng({ a: 4 }).next().then(r => console.log(r.value));",
        );
        assert_eq!(out, "4");

        let (out, gcs) = run_js_gc(
            "const src = { *[Symbol.iterator]() { for (let j = 0; j < 500; j++) { const x = { j }; } yield 1; yield 2; } };\nfunction* g([a, b]) { yield a + b; }\nconsole.log(g(src).next().value);",
            100,
        );
        assert_eq!(out, "3");
        assert!(gcs > 0);
    }

    #[test]
    fn map_entries_from_iterable() {
        let out = run_js(
            "let closed = 0; let it = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { closed++; return {}; } }; } }; try { new Map(it); } catch (e) {} closed;",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "let closed = 0; let entry = { get 0() { throw 1; } }; let it = { [Symbol.iterator]() { return { next() { return { value: entry, done: false }; }, return() { closed++; return {}; } }; } }; try { new WeakMap(it); } catch (e) {} closed;",
        );
        assert_eq!(out, "1");

        let out = run_js("[...new Map([[1, 'a'], [1, 'b'], [2, 'c']])].join();");
        assert_eq!(out, "1,b,2,c");
    }

    #[test]
    fn map_and_set_builtin_properties() {
        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Set.prototype, 'size'); [typeof d.get, d.get.name, d.get.call(new Set([1, 2]))].join();",
        );
        assert_eq!(out, "function,get size,2");

        let out = run_js_err_name(
            "Object.getOwnPropertyDescriptor(Map.prototype, 'size').get.call(new Set());",
        );
        assert_eq!(out, "TypeError");

        let out = run_js("[Map[Symbol.species] === Map, Set[Symbol.species] === Set].join();");
        assert_eq!(out, "true,true");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(WeakMap.prototype, Symbol.toStringTag); [Set.prototype[Symbol.toStringTag], d.value, d.writable].join();",
        );
        assert_eq!(out, "Set,WeakMap,false");
    }

    #[test]
    fn map_and_set_constructors() {
        let out = run_js(r"new Map([['\ud83d',1],['\ude00',2]]).get('😀'.charAt(0))");
        assert_eq!(out, "1");

        let out = run_js(r"new Set([...'😀'.match(/./g), '\ud83d', '�']).size");
        assert_eq!(out, "3");

        let out = run_js_err_name("Map();");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("WeakSet();");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "let n = 0; const add = Set.prototype.add; Set.prototype.add = function (v) { n++; return add.call(this, v); }; new Set([1, 2]).size + ',' + n;",
        );
        assert_eq!(out, "2,2");

        let out = run_js_err_name("Map.prototype.set = 1; new Map([]);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "let closed = 0; Set.prototype.add = function () { throw 1; }; const it = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return() { closed++; return {}; } }; } }; try { new Set(it); } catch (e) {} closed;",
        );
        assert_eq!(out, "1");
    }

    #[test]
    fn map_and_set_for_each() {
        let out = run_js(
            "const m = new Map(); for(let i=0;i<64;i++) m.set(i,i); const it=m.keys(); it.next(); for(let i=0;i<48;i++) m.delete(i); m.set(1,2); [it.next().value, m.get(50), m.size].join()",
        );
        assert_eq!(out, "48,50,17");

        let out = run_js(
            "const s = new Set([1,2]); const it = s.values(); it.next(); s.clear(); s.add(3); it.next().value",
        );
        assert_eq!(out, "3");

        let out = run_js(
            "const s = new Set(); for(let i=0;i<64;i++) s.add(i); const it=s.values(); it.next(); for(let i=1;i<56;i++) s.delete(i); s.add(1); [...it].join()",
        );
        assert_eq!(out, "56,57,58,59,60,61,62,63,1");

        let out = run_js(
            "const s = new Set([1, 2]); const seen = []; s.forEach((v) => { seen.push(v); if (v === 1) { s.delete(2); s.add(3); s.add(2); } }); seen.join();",
        );
        assert_eq!(out, "1,3,2");

        let out = run_js(
            "const s = new Set([1]); const seen = []; s.forEach((v) => { seen.push(v); if (v === 1) { s.clear(); s.add(5); } }); seen.join();",
        );
        assert_eq!(out, "1,5");

        let out = run_js(
            "const m = new Map([[1, 'a'], [2, 'b']]); const seen = []; m.forEach((v, k) => { seen.push(k); if (k === 1) { m.delete(2); m.set(3, 'c'); } }); seen.join();",
        );
        assert_eq!(out, "1,3");

        let out = run_js(
            "const m = new Map([[1, 1], [2, 2]]); const seen = []; m.forEach((v, k) => { seen.push(k); if (k === 1) { m.clear(); m.set(2, 2); } }); seen.join();",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "const t = {}; let ok = false; new Map([[1, 1]]).forEach(function () { ok = this === t; }, t); ok;",
        );
        assert_eq!(out, "true");

        let out = run_js_err_name("new Set([1]).forEach(1);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const s = new Set([1]); const it = s.values(); it.next(); it.next(); s.add(2); String(it.next().done);",
        );
        assert_eq!(out, "true");
    }

    #[test]
    fn regexp_proxy_reflect_and_weak_collections() {
        let out = run_js(
            "const re = /(?<year>\\d{4})-(?<month>\\d{2})/d; const m = re.exec('date: 2026-12!'); [m[0], m.groups.year, m.groups.month, m.index, m.indices[1].join('-')].join(',');",
        );
        assert_eq!(out, "2026-12,2026,12,6,6-10");

        let out = run_js(
            "const r1 = /(?<=\\$)\\d+/g; const r2 = /(?i:abc)/; const r3 = /(\\w+)\\s+\\1/; ['price $12 and $34'.match(r1).join(','), r2.test('ABC'), r3.test('hi hi'), r3.test('hi yo')].join('|');",
        );
        assert_eq!(out, "12,34|true|true|false");

        let out = run_js(
            "const dup = /(?<v>\\d+)|(?<v>[a-z]+)/; [dup.exec('123').groups.v, dup.exec('abc').groups.v].join(',');",
        );
        assert_eq!(out, "123,abc");

        let out = run_js("const esc = RegExp.escape('a+b(c)?'); new RegExp(esc).test('a+b(c)?');");
        assert_eq!(out, "true");

        let out = run_js(
            "['foo bar baz'.replace(/(\\w+)/g, (m) => m.toUpperCase()), 'a1b2c'.split(/\\d/).join('-'), [...'a1b2'.matchAll(/([a-z])(\\d)/g)].map(m => m[1] + ':' + m[2]).join(','), 'hello world'.search(/world/)].join('|');",
        );
        assert_eq!(out, "FOO BAR BAZ|a-b-c|a:1,b:2|6");

        let out = run_js(
            "const log = []; const target = { a: 1 }; const p = new Proxy(target, { get(t, k, r) { log.push('get:' + k); return Reflect.get(t, k, r) * 10; }, set(t, k, v, r) { log.push('set:' + k); return Reflect.set(t, k, v + 1, r); }, has(t, k) { return k === 'ghost' || Reflect.has(t, k); }, deleteProperty(t, k) { log.push('del:' + k); return Reflect.deleteProperty(t, k); } }); p.b = 4; const res = [p.a, p.b, 'ghost' in p, delete p.b, 'b' in target, log.join(',')].join('|'); res;",
        );
        assert_eq!(out, "10|50|true|true|false|set:b,get:a,get:b,del:b");

        let out = run_js(
            "const fn = new Proxy(function(x) { return x + 1; }, { apply(t, thisArg, args) { return Reflect.apply(t, thisArg, [args[0] * 2]); }, construct(t, args) { return { made: args[0] }; } }); [fn(5), new fn(9).made].join(',');",
        );
        assert_eq!(out, "11,9");

        let out = run_js(
            "const { proxy, revoke } = Proxy.revocable({ x: 1 }, {}); const before = proxy.x; revoke(); let err = ''; try { proxy.x; } catch (e) { err = e.name; }\n[before, err].join(',');",
        );
        assert_eq!(out, "1,TypeError");

        let out = run_js(
            "const wm = new WeakMap(); const ws = new WeakSet(); const k1 = {}; const sym = Symbol('local'); wm.set(k1, 100); wm.set(sym, 200); ws.add(k1); ws.add(sym); const wr = new WeakRef(k1); let regErr = ''; try { wm.set(Symbol.for('global'), 1); } catch (e) { regErr = e.name; }\n[wm.get(k1), wm.get(sym), ws.has(k1), ws.has(sym), wr.deref() === k1, regErr].join(',');",
        );
        assert_eq!(out, "100,200,true,true,true,TypeError");

        let out = run_js(
            "const fr = new FinalizationRegistry(() => {}); const tok = {}; const obj = {}; fr.register(obj, 'held', tok); [fr.unregister(tok), fr.unregister(tok)].join(',');",
        );
        assert_eq!(out, "true,false");
    }

    fn run_detached_u8_err(expr: &str) -> String {
        run_js_err(&format!(
            "const b = new ArrayBuffer(4); const a = new Uint8Array(b, 2); b.transfer(); {expr}"
        ))
    }

    #[test]
    fn regexp_prototype_accessors() {
        assert_eq!(run_js("Object.keys(/a/gimsuy).length"), "0");

        assert_eq!(
            run_js("Object.getOwnPropertyNames(/a/g).join()"),
            "lastIndex"
        );

        assert_eq!(
            run_js("typeof Object.getOwnPropertyDescriptor(RegExp.prototype, 'global').get"),
            "function"
        );

        assert_eq!(run_js("/a/dgimsuy.flags"), "dgimsuy");

        assert_eq!(
            run_js(
                "Object.getOwnPropertyDescriptor(RegExp.prototype, 'flags').get.call({ global: 1, sticky: 'x' })"
            ),
            "gy"
        );

        assert_eq!(
            run_js(
                "const a = []; a.global = true; Object.getOwnPropertyDescriptor(RegExp.prototype, 'flags').get.call(a)"
            ),
            "g"
        );

        assert_eq!(
            run_js(
                "function f() {} f.sticky = true; Object.getOwnPropertyDescriptor(RegExp.prototype, 'flags').get.call(f)"
            ),
            "y"
        );

        assert_eq!(run_js("String(RegExp.prototype.global)"), "undefined");

        assert_eq!(run_js("RegExp.prototype.source"), "(?:)");

        assert_eq!(run_js("new RegExp('').source"), "(?:)");

        assert_eq!(run_js("new RegExp('a/b[/]').source"), "a\\/b[/]");

        assert_eq!(run_js("new RegExp('\\n').source"), "\\n");

        assert_eq!(
            run_js_err("Object.getOwnPropertyDescriptor(RegExp.prototype, 'global').get.call({})"),
            "TypeError"
        );

        assert_eq!(run_js("RegExp[Symbol.species] === RegExp"), "true");

        assert_eq!(
            run_js("Object.prototype.toString.call(/a/)"),
            "[object RegExp]"
        );

        assert_eq!(
            run_js("Object.prototype.toString.call(RegExp.prototype)"),
            "[object Object]"
        );

        assert_eq!(
            run_js(
                "const d = Object.getOwnPropertyDescriptor(/a/, 'lastIndex'); [d.writable, d.enumerable, d.configurable].join()"
            ),
            "true,false,false"
        );
    }

    #[test]
    fn regexp_symbol_methods_generic_protocol() {
        assert_eq!(
            run_js(
                "const re = /a/; re.exec = () => ({ 0: 'x', length: 1, index: 1 }); 'abc'.replace(re, '-')"
            ),
            "a-c"
        );

        assert_eq!(
            run_js(
                "const re = /a/; re.exec = () => ({ 0: 'a', length: 1, index: 0, groups: { n: 'N' } }); 'ab'.replace(re, '[$<n>]')"
            ),
            "[N]b"
        );

        assert_eq!(
            run_js(
                "String(RegExp.prototype[Symbol.match].call({ flags: '', exec: () => null }, 'a'))"
            ),
            "null"
        );

        assert_eq!(
            run_js(
                "let seen = ''; const re = /b/; re.constructor = { [Symbol.species]: function (src, flags) { seen = flags; return new RegExp(src.source, flags); } }; 'abc'.split(re).join() + ':' + seen"
            ),
            "a,c:y"
        );

        assert_eq!(
            run_js(
                "const re = /b/g; re.exec = function (s) { return RegExp.prototype.exec.call(this, s); }; re.lastIndex = 2; [re[Symbol.search]('abc'), re.lastIndex].join()"
            ),
            "1,2"
        );

        assert_eq!(
            run_js(
                "const re = /a/g; Object.defineProperty(re, 'flags', { value: '' }); 'aa'.replace(re, 'b')"
            ),
            "ba"
        );

        assert_eq!(
            run_js(
                "const it = 'ab'.matchAll(/./g); let n = 0; const exec = RegExp.prototype.exec; RegExp.prototype.exec = function (s) { n++; return exec.call(this, s); }; [...it].length + ':' + n"
            ),
            "2:3"
        );

        assert_eq!(
            run_js(
                "const re = /(?:)/g; Object.defineProperty(re, 'lastIndex', { writable: false }); let err = ''; try { 'a'.match(re); } catch (e) { err = e.name; }\nerr"
            ),
            "TypeError"
        );

        assert_eq!(
            run_js(
                "'a,b'.split(/,/, { valueOf() { RegExp.prototype.exec = () => null; return 10; } }).length"
            ),
            "1"
        );

        assert_eq!(
            run_js(
                "const it = 'a'.matchAll(/a/g); const exec = RegExp.prototype.exec; RegExp.prototype.exec = () => { throw new Error('x'); }; try { it.next(); } catch (e) {}\nRegExp.prototype.exec = exec; const r = it.next(); [r.value[0], r.done].join()"
            ),
            "a,false"
        );
    }

    #[test]
    fn regexp_legacy_static_properties() {
        assert_eq!(
            run_js("[RegExp.$1, RegExp.input, RegExp.lastMatch].join('|')"),
            "||"
        );

        assert_eq!(
            run_js(
                "/(b)(\\d)?c/.exec('abcd'); [RegExp.$1, RegExp.$2, RegExp.lastMatch, RegExp.lastParen].join('|')"
            ),
            "b||bc|"
        );

        assert_eq!(
            run_js(
                "/b/.test('abcd'); [RegExp.input, RegExp.leftContext, RegExp.rightContext].join('|')"
            ),
            "abcd|a|cd"
        );

        assert_eq!(
            run_js(
                "/(x)/.exec('x'); [RegExp['$_'], RegExp['$&'], RegExp['$+'], RegExp['$`'], RegExp[\"$'\"]].join('|')"
            ),
            "x|x|x||"
        );

        assert_eq!(run_js("'a-b-c'.split(/-/); RegExp.leftContext"), "a-b");

        assert_eq!(run_js("'abc'.search(/b/); RegExp.rightContext"), "c");

        assert_eq!(
            run_js("'aXbX'.replace(/(X)/g, ''); RegExp.leftContext"),
            "aXb"
        );

        assert_eq!(
            run_js("/a/.exec('a'); /z/.exec('a'); RegExp.lastMatch"),
            "a"
        );

        assert_eq!(
            run_js("/a/.exec('ab'); RegExp.input = 1; [RegExp.input, RegExp.lastMatch].join('|')"),
            "1|a"
        );

        assert_eq!(
            run_js_err("Object.getOwnPropertyDescriptor(RegExp, '$1').get.call({})"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("class R extends RegExp {} R.lastMatch"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("class R extends RegExp {} new R('a').exec('a'); RegExp.$1"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("class R extends RegExp {} new R('a').compile('b')"),
            "TypeError"
        );

        assert_eq!(
            run_js(
                "const d = Object.getOwnPropertyDescriptor(RegExp, 'lastMatch'); [typeof d.get, d.set, d.enumerable, d.configurable].join()"
            ),
            "function,,false,true"
        );

        assert_eq!(
            run_js_with_temp_root_gc(
                "/b+/.exec('a' + 'bb' + 'c'); for (let i = 0; i < 200; i++) ({ i }); RegExp.leftContext + RegExp.lastMatch"
            ),
            "abb"
        );
    }

    #[test]
    fn regexp_constructor_pattern() {
        let out = run_js(r"new RegExp('😀'.charAt(0)).test('\ud83d')");
        assert_eq!(out, "true");

        let out = run_js(r"new RegExp(RegExp('\ud83d'), 'u').test('�')");
        assert_eq!(out, "false");

        let out = run_js(r"new RegExp('/\ud83d\n').source === '\\/\ud83d\\n'");
        assert_eq!(out, "true");

        let out = run_js(r"String(new RegExp('\ud83d')) === '/\ud83d/'");
        assert_eq!(out, "true");

        let out = run_js(r"/x/.compile('\ude00').test('\ude00')");
        assert_eq!(out, "true");

        let out = run_js(r"'😀'.search('\ude00')");
        assert_eq!(out, "1");

        assert_eq!(run_js("const re = /a/; RegExp(re) === re"), "true");

        assert_eq!(run_js("const re = /a/; new RegExp(re) === re"), "false");

        assert_eq!(run_js("const re = /a/; RegExp(re, 'g') === re"), "false");

        assert_eq!(
            run_js("const o = { constructor: RegExp, [Symbol.match]: true }; RegExp(o) === o"),
            "true"
        );

        assert_eq!(
            run_js("String(new RegExp({ [Symbol.match]: true, source: 'b', flags: 'i' }))"),
            "/b/i"
        );

        assert_eq!(
            run_js("String(new RegExp({ [Symbol.match]: true, source: 'b', flags: 'i' }, 'g'))"),
            "/b/g"
        );

        assert_eq!(
            run_js_err(
                "RegExp({ [Symbol.match]: true, get constructor() { throw new TypeError(); } })"
            ),
            "TypeError"
        );

        assert_eq!(
            run_js(
                "const re = /a/; Object.defineProperty(re, Symbol.match, { get() { re.compile('b'); } }); new RegExp(re).source"
            ),
            "b"
        );

        assert_eq!(
            run_js(
                "const re = /a/; Object.defineProperty(re, Symbol.match, { get() { re.compile('b'); } }); 'abba'.split(re).join()"
            ),
            "a,,a"
        );
    }

    #[test]
    fn regexp_exec_last_index() {
        assert_eq!(
            run_js(
                "const re = /a/y; Object.defineProperty(re, 'lastIndex', { writable: false, value: 0 }); let err = ''; try { re.exec('b'); } catch (e) { err = e.name; }\nerr"
            ),
            "TypeError"
        );

        assert_eq!(
            run_js(
                "const re = /./gu; re.lastIndex = 1; const m = re.exec('\\u{1F600}'); [m.index, re.lastIndex].join()"
            ),
            "0,2"
        );

        assert_eq!(
            run_js(
                "let reads = 0; const re = /a/; re.lastIndex = { valueOf() { reads++; return 0; } }; re.exec('a'); reads"
            ),
            "1"
        );

        assert_eq!(
            run_js(
                "const re = /a/; Object.defineProperty(re, 'lastIndex', { writable: false, value: 1 }); let err = ''; try { re[Symbol.search]('a'); } catch (e) { err = e.name; }\nerr"
            ),
            "TypeError"
        );

        assert_eq!(
            run_js("const re = /a/; re.exec({ toString() { re.compile('b'); return 'ab'; } })[0]"),
            "b"
        );
    }

    #[test]
    fn regexp_input_cache_with_nested_matches() {
        let out = run_js(
            "const u = 'h\\u00e9 w\\u00f6 '.repeat(30000); const re = /\\S+/g; let c = 0, m; while ((m = re.exec(u))) { if (/\\u00f6|\\u00e9/.test(m[0])) c++; }\nc + ',' + re.lastIndex",
        );
        assert_eq!(out, "60000,0");

        let out = run_js(
            "const u = 'h\\u00e9 w\\u00f6 '.repeat(30000); let c = 0; const r = u.replace(/\\S+/g, (w) => { if (/\\u00e9/.test(w)) c++; return '0'; });\nc + ',' + r.length",
        );
        assert_eq!(out, "30000,120000");

        let out = run_js(
            "const u1 = 'h\\u00e9 '.repeat(20000), u2 = u1 + 'x'; const re1 = /\\w+/g, re2 = /\\w+/g; for (let i = 0; i < 10000; i++) { re1.exec(u1); re2.exec(u2); }\nre1.lastIndex + ',' + re2.lastIndex",
        );
        assert_eq!(out, "29998,29998");

        let out = run_js(
            "const u = '\\u{1F600}\\u00e9 '.repeat(20000); const re = /\\S+/gu; let c = 0, m; while ((m = re.exec(u))) { if (/\\u{1F600}/u.test(m[0] + '\\u00f6')) c++; }\nc",
        );
        assert_eq!(out, "20000");
    }

    #[test]
    fn regexp_matching_and_string_methods() {
        let out = run_js(r"(0,eval)('/' + '\udc00' + '/').source === '\udc00'");
        assert_eq!(out, "true");

        let out = run_js(r"eval('/' + '\ud800' + '/').source === '\ud800'");
        assert_eq!(out, "true");

        let out = run_js(r"eval('/a\\' + '\ud800' + '/').test('a\ud800')");
        assert_eq!(out, "true");

        let out = run_js(r"'use strict'; eval('/�' + '\ud800' + '/u').test('�\ud800')");
        assert_eq!(out, "true");

        let out = run_js(r"'😀'.match(/./)[0] === '\ud83d'");
        assert_eq!(out, "true");

        let out = run_js(r#"eval("'a\\ude00'").charCodeAt(1)"#);
        assert_eq!(out, "56832");

        let out = run_js(r"/\uD83D/u.test('😀'.match(/./)[0])");
        assert_eq!(out, "true");

        let out = run_js(r"/\uFFFD/u.test('😀'.match(/./)[0])");
        assert_eq!(out, "false");

        let out = run_js(r"/😀\uD83D/v.test('😀' + '😀'.match(/./)[0])");
        assert_eq!(out, "true");

        let out = run_js("'x'.replace(/x/, '$&' + '😀'.match(/./)[0]).charCodeAt(1)");
        assert_eq!(out, "55357");

        let out =
            run_js("let r=/x/; r.exec=r.exec; 'x'.replace(r,'😀'.match(/./)[0]).charCodeAt()");
        assert_eq!(out, "55357");

        let out = run_js(r"'😀'.replace(/[\s\S]/g, c => c) === '😀'");
        assert_eq!(out, "true");

        let out = run_js("'😀'.match(/./g).map(c => c.charCodeAt(0)).join()");
        assert_eq!(out, "55357,56832");

        let out = run_js("'😀'.split(/(?:)/).map(c => c.charCodeAt(0)).join()");
        assert_eq!(out, "55357,56832");

        let out = run_js("[...'😀'.matchAll(/(.)/g)].map(m => m[1].charCodeAt(0)).join()");
        assert_eq!(out, "55357,56832");

        let out = run_js("String.fromCharCode(0xd83d) + String.fromCharCode(0xde00) === '😀'");
        assert_eq!(out, "true");

        let out = run_js(
            "const c = /./.exec('😀')[0]; [c.isWellFormed(), c === c.toWellFormed()].join()",
        );
        assert_eq!(out, "false,false");

        let out = run_js("'😀'.match(/./gu)[0] === '😀'");
        assert_eq!(out, "true");

        assert_eq!(run_js("/(?i:a(?s:b.c))/.test('aB\\nC')"), "true");

        assert_eq!(run_js("/(?i:a(?-i:b)c)/.test('AbC')"), "true");

        assert_eq!(run_js("/(?i:a(?-i:b)c)/.test('ABC')"), "false");

        assert_eq!(run_js("/(?i:a(?s:b))c/.test('aBC')"), "false");

        assert_eq!(
            run_js("const re = /a/g; re[Symbol.replace] = () => 'custom'; 'a'.replaceAll(re, 'b')"),
            "custom"
        );

        assert_eq!(
            run_js("const re = /a/g; re[Symbol.matchAll] = () => ['ok']; 'a'.matchAll(re)[0]"),
            "ok"
        );

        assert_eq!(
            run_js(
                "const re = /a/; let err = ''; try { 'a'.replaceAll(re, 'b'); } catch (e) { err = e.name; }\nerr"
            ),
            "TypeError"
        );

        assert_eq!(
            run_js(
                "const re = /a/g; re[Symbol.replace] = 123; let err = ''; try { 'a'.replaceAll(re, 'b'); } catch (e) { err = e.name; }\nerr"
            ),
            "TypeError"
        );

        assert_eq!(
            run_js(
                "const re = /a/g; re[Symbol.matchAll] = 123; let err = ''; try { 'a'.matchAll(re); } catch (e) { err = e.name; }\nerr"
            ),
            "TypeError"
        );

        assert_eq!(
            run_js("const m = /\\1*?(?=(a))ab/.exec('aab'); [m[0], m[1], m.index].join(',')"),
            "ab,a,1"
        );

        assert_eq!(
            run_js("const m = /(a*)a/.exec('a'); [m[0], m[1]].join(',')"),
            "a,"
        );

        assert_eq!(
            run_js("const m = /(a*)a/.exec('aa'); [m[0], m[1]].join(',')"),
            "aa,a"
        );

        assert_eq!(
            run_js("const m = /(a+)a/.exec('aa'); [m[0], m[1]].join(',')"),
            "aa,a"
        );

        assert_eq!(run_js("/(?:a*|b)a/.exec('aa')[0]"), "aa");

        assert_eq!(
            run_js("const m = /(a|ab)+c/.exec('abc'); [m[0], m[1]].join(',')"),
            "abc,ab"
        );

        assert_eq!(
            run_js("const m = /((a*)a)b/.exec('aab'); [m[0], m[1], m[2]].join(',')"),
            "aab,aa,a"
        );

        assert_eq!(
            run_js("const m = /(?<=a(a+))c/.exec('aaac'); [m[0], m[1]].join(',')"),
            "c,aa"
        );

        assert_eq!(run_js("/^..$/.test('😀')"), "true");

        assert_eq!(run_js("/^.$/.test('😀')"), "false");

        assert_eq!(run_js("/^.$/u.test('😀')"), "true");

        assert_eq!(run_js("/^..$/u.test('😀')"), "false");

        assert_eq!(run_js("/😀/.test('😀')"), "true");

        assert_eq!(run_js("/^😀$/.test('😀')"), "true");

        assert_eq!(
            run_js("const m = /(..)/d.exec('a😀b'); [m.index, m.indices[1].join('-')].join(',')"),
            "0,0-2"
        );

        assert_eq!(
            run_js(
                "const m = /a(..)(b)/d.exec('a😀b'); [m[1], m[2], m.indices[1].join('-'), m.indices[2].join('-')].join(',')"
            ),
            "😀,b,1-3,3-4"
        );

        assert_eq!(run_js("'a😀b'.replace(/😀/, 'X')"), "aXb");

        assert_eq!(
            run_js(
                "const re = /./g; const idx = []; let m; while ((m = re.exec('😀')) !== null) idx.push(m.index); idx.join(',')"
            ),
            "0,1"
        );

        assert_eq!(
            run_js(
                "const re = /./gu; const idx = []; let m; while ((m = re.exec('😀')) !== null) idx.push(m.index); idx.join(',')"
            ),
            "0"
        );

        assert_eq!(run_js("JSON.stringify('ab'.split(/(?:)/))"), r#"["a","b"]"#);

        assert_eq!(run_js("JSON.stringify('ab'.split(/$/))"), r#"["ab"]"#);

        assert_eq!(run_js("JSON.stringify(''.split(/(?:)/))"), "[]");

        assert_eq!(run_js("JSON.stringify(''.split(/a/))"), r#"[""]"#);

        assert_eq!(run_js("JSON.stringify('ab'.split(/b/))"), r#"["a",""]"#);

        assert_eq!(run_js("JSON.stringify('ab'.split(/b?/))"), r#"["a",""]"#);

        assert_eq!(
            run_js("JSON.stringify('aba'.split(/a*/))"),
            r#"["","b",""]"#
        );

        assert_eq!(run_js("JSON.stringify('😀'.split(/(?:)/u))"), r#"["😀"]"#);

        assert_eq!(run_js("/^(?:a|b)+$/.test('a'.repeat(50000))"), "true");

        assert_eq!(
            run_js("/^(?:a|b)+c$/.test('ab'.repeat(25000) + 'c')"),
            "true"
        );

        assert_eq!(run_js("/^(?:a|b)+c$/.test('a'.repeat(50000))"), "false");

        assert_eq!(run_js("/^(?:a+|b)+$/.test('a'.repeat(50000))"), "true");

        assert_eq!(
            run_js("const m = /(a|)*b/.exec('ab'); [m[0], m[1]].join(',')"),
            "ab,a"
        );

        assert_eq!(
            run_js("const m = /(?:a|b)+?c/.exec('ababc'); m[0]"),
            "ababc"
        );

        assert_eq!(
            run_js("const m = /(?<=(?:a|b)+)c/.exec('aaabac'); [m[0], m.index].join(',')"),
            "c,5"
        );

        assert_eq!(run_js("'😀'.replace(/./g, '$&')"), "😀");

        assert_eq!(run_js("'a😀b'.replace(/./g, '$&')"), "a😀b");

        assert_eq!(run_js("'😀'.replace(/./, '$&')"), "😀");

        assert_eq!(run_js("'😀'.replace(/(.)(.)/, '$1$2')"), "😀");

        assert_eq!(run_js("'😀'.replace(/(?<a>.)(?<b>.)/, '$<a>$<b>')"), "😀");

        assert_eq!(run_js("'😀'.replace(/(?=.)/g, '')"), "😀");

        assert_eq!(
            run_js(
                "const re = /$/g; re.lastIndex = 1.5; const m = re.exec('a'); [m[0], m.index, re.lastIndex].join(',')"
            ),
            ",1,1"
        );

        assert_eq!(
            run_js(
                "const re = /a/y; re.lastIndex = 0.9; const m = re.exec('a'); [m[0], m.index, re.lastIndex].join(',')"
            ),
            "a,0,1"
        );

        assert_eq!(
            run_js(
                "const re = /a/g; re.lastIndex = -3.7; const m = re.exec('a'); [m[0], m.index, re.lastIndex].join(',')"
            ),
            "a,0,1"
        );

        assert_eq!(
            run_js(
                "const re = /a/g; re.lastIndex = NaN; const m = re.exec('a'); [m[0], m.index, re.lastIndex].join(',')"
            ),
            "a,0,1"
        );

        assert_eq!(
            run_js(
                "const re = /$/g; re.lastIndex = Infinity; const m = re.exec('a'); [m === null, re.lastIndex].join(',')"
            ),
            "true,0"
        );

        assert_eq!(
            run_js("('é' + 'ab'.repeat(1000)).replace(/b/gu, 'c') === 'é' + 'ac'.repeat(1000)"),
            "true"
        );

        assert_eq!(
            run_js("('é' + 'ab'.repeat(1000)).match(/b/gu).length"),
            "1000"
        );

        assert_eq!(
            run_js("[...('é' + 'ab'.repeat(1000)).matchAll(/b/gu)].length"),
            "1000"
        );

        assert_eq!(
            run_js("('é' + 'ab'.repeat(1000)).split(/b/u).length"),
            "1001"
        );

        assert_eq!(
            run_js(
                "('éab😀ab').replace(/b/gu, (m, off) => (/x/u.exec('😀x') ? `${m}${off}` : ''))"
            ),
            "éab2😀ab6"
        );

        let (gc_out, gc_count) = run_js_gc(
            "const re = /b/g; re.lastIndex = { valueOf() { let s = ''; for (let i = 0; i < 8; i++) s = 'é' + i; return 2; } }; re.exec('é' + 'ab'.repeat(10)).index",
            1,
        );
        assert_eq!(gc_out, "2");
        assert!(gc_count > 0);
    }

    #[test]
    fn date_parsing() {
        let result = run_js("Date.parse('2020-01-01T12:34:60Z')");
        assert_eq!(result, "NaN");

        let result = run_js("new Date('2020-01-01T12:34:60.001Z').getTime()");
        assert_eq!(result, "NaN");

        let result = run_js("new Date('2020-01-01T12:34:59.1Z').toISOString()");
        assert_eq!(result, "2020-01-01T12:34:59.100Z");

        let result = run_js("const d = new Date(1e12); Date.parse(d.toString()) === 1e12");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('Sun, 09 Sep 2001 01:46:40 GMT')");
        assert_eq!(result, "1000000000000");

        let result = run_js("Date.parse('-000000-03-31T00:45Z')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn date_parsing_legacy_layouts() {
        let result = run_js("Date.parse('Jun 15 2021') === new Date(2021, 5, 15).getTime()");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('June 15, 2021') === new Date(2021, 5, 15).getTime()");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('6/15/2021') === new Date(2021, 5, 15).getTime()");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('2021/06/15') === new Date(2021, 5, 15).getTime()");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('2021-6-15') === new Date(2021, 5, 15).getTime()");
        assert_eq!(result, "true");

        let result = run_js(
            "new Date('Jun 15 2021 10:00:00').getTime() === new Date(2021, 5, 15, 10).getTime()",
        );
        assert_eq!(result, "true");

        let result = run_js(
            "Date.parse('December 17, 1995 03:24:00') === new Date(1995, 11, 17, 3, 24).getTime()",
        );
        assert_eq!(result, "true");

        let result =
            run_js("Date.parse('Jun 15 2021 10:00 PM') === new Date(2021, 5, 15, 22).getTime()");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('15 Jun 2021 12:00 UTC')");
        assert_eq!(result, "1623758400000");

        let result = run_js("Date.parse('Tue, 15 Jun 2021 12:00:00 +0200')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('Tue Jun 15 2021 12:00:00 GMT-0500 (CDT)')");
        assert_eq!(result, "1623776400000");

        let result = run_js("Date.parse('Fri, 01 Jan -0001 00:00:00 GMT')");
        assert_eq!(result, "-62198755200000");

        let result = run_js("Date.parse('2021-06-15T10:00:00Z')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('not a date')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun 2021')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun 15 2021 25:00')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun 15 2021 12:00 EST')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun 15 2021 (comment')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn date_parsing_space_before_zone() {
        let result = run_js("Date.parse('2021-06-15 10:00:00 +0900')");
        assert_eq!(result, "1623718800000");

        let result = run_js("Date.parse('2021-06-15 10:00:00 Z')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('2021-06-15 10:00 +0900')");
        assert_eq!(result, "1623718800000");

        let result = run_js("new Date('2021-06-15 10:00:00 +0900').getTime()");
        assert_eq!(result, "1623718800000");

        let result = run_js("Date.parse('2021-06-15 10:00:00+09:00')");
        assert_eq!(result, "1623718800000");

        let result = run_js("Date.parse('2021-06-15 10:00:00 foo')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn date_parsing_iso_date_with_zone_name() {
        let result = run_js("Date.parse('2021-06-15 10:00:00 UTC')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('2021-06-15 10:00 GMT')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('2021-06-15 10:00:00.000 ut')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('2021-06-15 UTC')");
        assert_eq!(result, "1623715200000");

        let result = run_js("Date.parse('2021-06-15 24:00 UTC')");
        assert_eq!(result, "1623801600000");

        let result = run_js("Date.parse('2021-06-15 10:00:00 GMT+0900')");
        assert_eq!(result, "1623718800000");

        let result = run_js("Date.parse('2021-06-15 10:00:00 GMT-05:00')");
        assert_eq!(result, "1623769200000");

        let result = run_js("Date.parse('2021-06-15 10:00:00 +0000 UTC')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('2021-06-15 10:00:00 +0900 UTC')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('2021-06-15T10:00:00 UTC')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('2021-13-15 10:00:00 UTC')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('2021-06-15 10:00:00 UTC foo')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('2021-06-15 +0900')");
        assert_eq!(result, "NaN");

        let result = run_js("new Date('2021-06-15 10:00:00 UTC').toISOString()");
        assert_eq!(result, "2021-06-15T10:00:00.000Z");
    }

    #[test]
    fn date_parsing_hyphenated_layouts() {
        let result = run_js("Date.parse('15-Jun-2021') === new Date(2021, 5, 15).getTime()");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('Jun-15-2021') === new Date(2021, 5, 15).getTime()");
        assert_eq!(result, "true");

        let result = run_js("Date.parse('15-Jun-2021 10:00:00 GMT')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('Sunday, 06-Nov-1994 08:49:37 GMT')");
        assert_eq!(result, "784111777000");

        let result = run_js("Date.parse('Sunday, 06-Nov-94 08:49:37 GMT')");
        assert_eq!(result, "784111777000");

        let result = run_js("Date.parse('15-06-2021')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('15-Jun-Jul')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn date_parsing_month_abbreviations() {
        let result = run_js("Date.parse('Sept 15 2021 GMT')");
        assert_eq!(result, "1631664000000");

        let result = run_js("Date.parse('15 Sept. 2021 GMT')");
        assert_eq!(result, "1631664000000");

        let result = run_js("Date.parse('Sep. 15, 2021 GMT')");
        assert_eq!(result, "1631664000000");

        let result = run_js("Date.parse('Jun. 15 2021 GMT')");
        assert_eq!(result, "1623715200000");

        let result = run_js("Date.parse('Tuesday, Sept 14, 2021 GMT')");
        assert_eq!(result, "1631577600000");

        let result = run_js("Date.parse('Sept 15, 2021 10:00:00 GMT')");
        assert_eq!(result, "1631700000000");

        let result = run_js("Date.parse('Septx 15 2021')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun.. 15 2021')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn date_parsing_non_ascii_offset() {
        let result = run_js("Date.parse('2020-01-01T10:00+aéb')");
        assert_eq!(result, "NaN");

        let result = run_js("new Date('2020-01-01T10:00+aéb').getTime()");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('2020-01-01T10:00:00.000+aéb')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('2020-01-01T10:00+日1')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('2020-01-01T10:00:00+1日')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('2020-01-01T10:00+0530')");
        assert_eq!(result, "1577853000000");

        let result = run_js("Date.parse('2020-01-01T10:00+05:30')");
        assert_eq!(result, "1577853000000");

        let result = run_js("Date.parse('2020-01-01T10:00+abcd')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn date_parsing_legacy_non_ascii_offset() {
        let result = run_js("Date.parse('Jun 15 2021 12:00 GMT+日1')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun 15 2021 12:00 +日1')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun 15 2021 12:00 GMT+0200')");
        assert_eq!(result, "1623751200000");
    }

    #[test]
    fn date_parsing_legacy_colon_offset() {
        let result = run_js("Date.parse('Jun 15 2021 12:00 +02:00')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('Jun 15 2021 12:00 GMT+02:00')");
        assert_eq!(result, "1623751200000");

        let result = run_js("Date.parse('Jun 15 2021 12:00 UTC-05:00')");
        assert_eq!(result, "1623776400000");

        let result = run_js("Date.parse('Jun 15 2021 12:00 -02:00')");
        assert_eq!(result, "1623765600000");

        let result = run_js("Date.parse('Jun 15 2021 12:00 +02:00 +03:00')");
        assert_eq!(result, "NaN");

        let result = run_js("Date.parse('Jun 15 2021 12:00 EST:00')");
        assert_eq!(result, "NaN");
    }

    #[test]
    fn date_formatting() {
        let result = run_js("Date.parse(new Date(0).toString())");
        assert_eq!(result, "0");

        let result = run_js("new Date(-62198755200000).toUTCString()");
        assert_eq!(result, "Fri, 01 Jan -0001 00:00:00 GMT");

        let result =
            run_js("/^Thu Jan 01 1970$|^Wed Dec 31 1969$/.test(new Date(0).toDateString())");
        assert_eq!(result, "true");

        let result = run_js(
            "/^\\d\\d:\\d\\d:\\d\\d GMT[+-]\\d{4} \\([^)]+\\)$/.test(new Date(0).toTimeString())",
        );
        assert_eq!(result, "true");

        let result = run_js("new Date(NaN).toString()");
        assert_eq!(result, "Invalid Date");
    }

    #[test]
    fn date_conversions() {
        let result = run_js(
            "Date.prototype.toJSON.call({ valueOf() { return 1; }, toISOString() { return 'iso'; } })",
        );
        assert_eq!(result, "iso");

        let result = run_js("new Date(0).toTemporalInstant().epochMilliseconds");
        assert_eq!(result, "0");
    }

    #[test]
    fn date_setters() {
        let result = run_js(
            "const log = []; const arg = (n) => ({ valueOf() { log.push(n); return 0; } });\nconst r = new Date(NaN).setHours(arg('h'), arg('m'), arg('s'), arg('ms'));\n[r, log.join()].join('|')",
        );
        assert_eq!(result, "NaN|h,m,s,ms");

        let result = run_js(
            "const d = new Date(0); d.setUTCMinutes(5, 6); [d.getUTCMinutes(), d.getUTCSeconds()].join()",
        );
        assert_eq!(result, "5,6");

        let result = run_js("const d = new Date(NaN); d.setUTCFullYear(2000); d.getUTCMonth()");
        assert_eq!(result, "0");
    }

    #[test]
    fn annex_b_builtins() {
        let out = run_js("escape('a b+@*_-./\\u00e4\\u0100')");
        assert_eq!(out, "a%20b+@*_-./%E4%u0100");

        let out = run_js("escape('\\u{10401}')");
        assert_eq!(out, "%uD801%uDC01");

        let out = run_js("unescape('%41%u0042%zz%u+123%4') === 'AB%zz%u+123%4'");
        assert_eq!(out, "true");

        let out = run_js("unescape('%uD801%uDC01') === '\\u{10401}'");
        assert_eq!(out, "true");

        let out = run_js("'abcdef'.substr(-3, 2)");
        assert_eq!(out, "de");

        let out = run_js("'abc'.substr(NaN, Infinity)");
        assert_eq!(out, "abc");

        let out = run_js("'\\u{1D306}x'.substr(2)");
        assert_eq!(out, "x");

        let out = run_js_err_name("String.prototype.substr.call(undefined)");
        assert_eq!(out, "TypeError");

        let out = run_js("'x'.anchor('a\"b')");
        assert_eq!(out, "<a name=\"a&quot;b\">x</a>");

        let out = run_js("'x'.fontsize(3)");
        assert_eq!(out, "<font size=\"3\">x</font>");

        let out = run_js("'x'.bold()");
        assert_eq!(out, "<b>x</b>");

        let out = run_js_err_name("String.prototype.big.call(null)");
        assert_eq!(out, "TypeError");

        let out = run_js("String.prototype.trimLeft === String.prototype.trimStart");
        assert_eq!(out, "true");

        let out = run_js("String.prototype.trimRight === String.prototype.trimEnd");
        assert_eq!(out, "true");

        let out = run_js("String.prototype.trimLeft.call({ toString() { return ' x '; } })");
        assert_eq!(out, "x ");

        let out = run_js("String.prototype.trimRight.call({ toString() { return ' x '; } })");
        assert_eq!(out, " x");

        let out = run_js("String.prototype.trim.call({ toString() { return ' x '; } })");
        assert_eq!(out, "x");

        let out = run_js_err_name("String.prototype.trimStart.call(Symbol())");
        assert_eq!(out, "TypeError");

        let out = run_js("Object.getOwnPropertyDescriptor(String.prototype, 'anchor').enumerable");
        assert_eq!(out, "false");

        let out = run_js("new Date(2000, 0, 1).getYear()");
        assert_eq!(out, "100");

        let out = run_js(
            "const d = new Date(2000, 0, 1);\n[d.setYear(99) === new Date(1999, 0, 1).getTime(), d.getFullYear()].join(',');",
        );
        assert_eq!(out, "true,1999");

        let out = run_js("const d = new Date(NaN);\nd.setYear(2000);\nd.getFullYear();");
        assert_eq!(out, "2000");

        let out = run_js("Date.prototype.toGMTString === Date.prototype.toUTCString");
        assert_eq!(out, "true");

        let out = run_js(
            "const re = /a/g;\nre.lastIndex = 3;\n[re.compile('b+', 'i') === re, re.source, re.flags, re.lastIndex].join(',');",
        );
        assert_eq!(out, "true,b+,i,0");

        let out = run_js("const re = /a/g;\nre.compile('b+', 'i');\nre.test('xBB');");
        assert_eq!(out, "true");

        let out = run_js("const re = /x/;\nre.compile(/y/m);\nre.source + re.flags;");
        assert_eq!(out, "ym");

        let out = run_js_err_name("/x/.compile(/y/, 'g');");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("RegExp.prototype.compile.call({});");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn annex_b_object_prototype_accessors() {
        let out = run_js(
            "const p = { a: 1 };\nconst o = {};\no.__proto__ = p;\n[Object.getPrototypeOf(o) === p, o.a, Object.hasOwn(o, '__proto__')].join(',');",
        );
        assert_eq!(out, "true,1,false");

        let out = run_js("(1).__proto__ === Number.prototype");
        assert_eq!(out, "true");

        let out = run_js(
            "const o = {};\no.__proto__ = 1;\nObject.getPrototypeOf(o) === Object.prototype;",
        );
        assert_eq!(out, "true");

        let out = run_js_err_name("const a = {};\nconst b = Object.create(a);\na.__proto__ = b;");
        assert_eq!(out, "TypeError");

        let out = run_js("const a = [];\na.__defineGetter__('x', () => 42);\na.x;");
        assert_eq!(out, "42");

        let out = run_js(
            "const a = [];\na.__defineSetter__('y', function (v) { this.z = v; });\na.y = 5;\na.z;",
        );
        assert_eq!(out, "5");

        let out =
            run_js_err_name("const o = Object.freeze({});\no.__defineGetter__('x', () => 1);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Object.prototype.__proto__ = {};");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Object.setPrototypeOf(Object.prototype, {});");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Object.prototype, '__proto__');\n[d.get.name, d.set.name, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "get __proto__,set __proto__,false,true");

        let out =
            run_js("const keys = [];\nfor (const k in { a: 1 }) keys.push(k);\nkeys.join(',');");
        assert_eq!(out, "a");

        let out = run_js(
            "const o = {};\no.__defineGetter__('x', () => 42);\nconst d = Object.getOwnPropertyDescriptor(o, 'x');\n[o.x, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "42,true,true");

        let out = run_js(
            "let v;\nconst o = {};\no.__defineSetter__('x', (n) => { v = n; });\no.x = 5;\nv;",
        );
        assert_eq!(out, "5");

        let out = run_js_err_name("({}).__defineGetter__('x', 1);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const g = () => 1;\nconst o = Object.create(Object.defineProperty({}, 'x', { get: g }));\no.__lookupGetter__('x') === g;",
        );
        assert_eq!(out, "true");

        let out = run_js("({ x: 1 }).__lookupGetter__('x')");
        assert_eq!(out, "undefined");

        let out = run_js("({ __proto__: Array.prototype }) instanceof Array");
        assert_eq!(out, "true");

        let out = run_js("Object.getPrototypeOf({ '__proto__': null }) === null");
        assert_eq!(out, "true");

        let out = run_js(
            "const o = { __proto__: 1 };\n[Object.getPrototypeOf(o) === Object.prototype, Object.hasOwn(o, '__proto__')].join(',');",
        );
        assert_eq!(out, "true,false");

        let out = run_js(
            "const __proto__ = 1;\nconst o = { __proto__ };\n[o.__proto__, Object.hasOwn(o, '__proto__')].join(',');",
        );
        assert_eq!(out, "1,true");

        let out = run_js(
            "const o = { ['__proto__']: 1 };\n[o.__proto__, Object.hasOwn(o, '__proto__')].join(',');",
        );
        assert_eq!(out, "1,true");
    }

    #[test]
    fn annex_b_regexp_syntax() {
        let out = run_js("/\u{1F600}(a)\\1/.test('\u{1F600}aa')");
        assert_eq!(out, "true");

        let out = run_js("/\u{1F600}(?<n>a)\\k<n>/.test('\u{1F600}aa')");
        assert_eq!(out, "true");

        let out = run_js("/\\b(\\w+) \\2\\b/.test('the the')");
        assert_eq!(out, "false");

        let out = run_js("/\\1(b)/.test('b')");
        assert_eq!(out, "true");

        let out = run_js("/[\\12-\\14]/.test('\\x0b')");
        assert_eq!(out, "true");

        let out = run_js("/\\101\\8/.test('A8')");
        assert_eq!(out, "true");

        let out = run_js("/\\c1/.test('\\\\c1')");
        assert_eq!(out, "true");

        let out = run_js("/[\\c1]/.test('\\x11')");
        assert_eq!(out, "true");

        let out = run_js("/[\\c*]/.test('c')");
        assert_eq!(out, "true");

        let out = run_js("/\\cJ/.test('\\n')");
        assert_eq!(out, "true");

        let out = run_js("/\\k<a>/.test('k<a>')");
        assert_eq!(out, "true");

        let out = run_js("/(?<a>x)\\k<a>/.test('xx')");
        assert_eq!(out, "true");

        let out = run_js_err_name("new RegExp('\\\\c1', 'u');");
        assert_eq!(out, "SyntaxError");
    }

    #[test]
    fn buffer_view_construction() {
        let result = run_js_err_name(
            "const b = new ArrayBuffer(8, {maxByteLength: 8}); new DataView(b, {valueOf() { b.resize(4); return 0 }}, 6)",
        );
        assert_eq!(result, "RangeError");

        let result = run_js_err_name(
            "const b = new ArrayBuffer(8, {maxByteLength: 8}); new Uint16Array(b, {valueOf() { b.resize(4); return 0 }}, 3)",
        );
        assert_eq!(result, "RangeError");

        let result = run_js_err_name(
            "const b = new ArrayBuffer(8); new DataView(b, 0, {valueOf() { b.transfer(); return 1 }})",
        );
        assert_eq!(result, "TypeError");

        let result = run_js(
            "const b = new ArrayBuffer(4, {maxByteLength: 8}); new Uint8Array(b, 0, {valueOf() { b.resize(8); return 8 }}).length",
        );
        assert_eq!(result, "8");

        let result = run_js(
            "let reads = 0; const it = { [Symbol.iterator]() { return { get next() { reads++; let i = 0; return () => ({ done: i++ > 1, value: i }); } }; } }; [new Uint8Array(it).join(), reads].join('|')",
        );
        assert_eq!(result, "1,2|1");

        let result = run_js(
            "let reads = 0; const it = { [Symbol.iterator]() { return { get next() { reads++; let i = 0; return () => ({ done: i++ > 1, value: i }); } }; } }; [Uint8Array.from(it).join(), reads].join('|')",
        );
        assert_eq!(result, "1,2|1");
    }

    #[test]
    fn array_buffer_allocation() {
        let out = run_js_err_name("new ArrayBuffer(Number.MAX_SAFE_INTEGER)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name(
            "new ArrayBuffer(1, { maxByteLength: Number.MAX_SAFE_INTEGER }).resize(Number.MAX_SAFE_INTEGER)",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_err_name(
            "new SharedArrayBuffer(1, { maxByteLength: Number.MAX_SAFE_INTEGER }).grow(Number.MAX_SAFE_INTEGER)",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("new SharedArrayBuffer(Number.MAX_SAFE_INTEGER)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("new Uint8Array({ length: Infinity })");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("new Uint8Array(1).set({ length: Infinity })");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("new Float64Array({ length: Number.MAX_SAFE_INTEGER })");
        assert_eq!(out, "RangeError");

        let out = run_js(
            "let b = new ArrayBuffer(2); try { b.transfer(Number.MAX_SAFE_INTEGER); } catch (e) { e.name + ':' + b.byteLength; }",
        );
        assert_eq!(out, "RangeError:2");

        let out = run_js(
            "let n = 0; const C = function() {}.bind(null); Object.defineProperty(C, 'prototype', { get() { n++; return {}; } }); Reflect.construct(ArrayBuffer, [1], C); n",
        );
        assert_eq!(out, "1");

        let out = run_js_err_name(
            "const C = function() {}.bind(null); Object.defineProperty(C, 'prototype', { get() { throw 1; } }); Reflect.construct(ArrayBuffer, [2, { maxByteLength: 1 }], C)",
        );
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn binary_data_prototype_accessors() {
        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength'); [d.get.name, d.set, d.enumerable, d.configurable].join()",
        );
        assert_eq!(out, "get byteLength,,false,true");

        let out = run_js(
            "const b = new ArrayBuffer(2, { maxByteLength: 4 }); [Object.hasOwn(b, 'byteLength'), b.byteLength, b.maxByteLength, b.resizable, b.detached].join()",
        );
        assert_eq!(out, "false,2,4,true,false");

        let out = run_js_err("ArrayBuffer.prototype.byteLength");
        assert_eq!(out, "TypeError");

        let out = run_js_err(
            "Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength').get.call(new SharedArrayBuffer(1))",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const b = new SharedArrayBuffer(2, { maxByteLength: 4 }); [b.byteLength, b.maxByteLength, b.growable, 'detached' in b].join()",
        );
        assert_eq!(out, "2,4,true,false");

        let out = run_js_err(
            "Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'growable').get.call(new ArrayBuffer(1))",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); const dv = new DataView(b, 1); const r = [dv.buffer === b, dv.byteLength, dv.byteOffset]; b.resize(1); r.push(dv.byteLength, dv.byteOffset); r.join()",
        );
        assert_eq!(out, "true,3,1,0,1");

        let out = run_js_err(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); const dv = new DataView(b, 1); b.resize(0); dv.byteLength",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); const dv = new DataView(b, 1); b.resize(0); dv.byteOffset",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err(
            "const b = new ArrayBuffer(8, { maxByteLength: 16 }); const dv = new DataView(b, 2, 4); b.resize(4); dv.byteLength",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err(
            "const b = new ArrayBuffer(8); const dv = new DataView(b, 4); b.transfer(); dv.byteLength",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err(
            "const b = new ArrayBuffer(8); const dv = new DataView(b, 4); b.transfer(); dv.byteOffset",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const dv = new DataView(new ArrayBuffer(8), 2, 4); [dv.byteLength, dv.byteOffset].join()",
        );
        assert_eq!(out, "4,2");

        let out = run_js_err("DataView.prototype.byteOffset");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "Object.defineProperty(ArrayBuffer.prototype, 'byteLength', { get() { return 7; } }); new ArrayBuffer(1).byteLength",
        );
        assert_eq!(out, "7");

        let out = run_js(
            "[ArrayBuffer, SharedArrayBuffer].map(C => C[Symbol.species] === C && Object.getOwnPropertyDescriptor(C, Symbol.species).get.name).join()",
        );
        assert_eq!(out, "get [Symbol.species],get [Symbol.species]");

        let out = run_js(
            "[ArrayBuffer.prototype, SharedArrayBuffer.prototype, DataView.prototype, Atomics].map(o => { const d = Object.getOwnPropertyDescriptor(o, Symbol.toStringTag); return [d.value, d.writable, d.configurable].join(':'); }).join()",
        );
        assert_eq!(
            out,
            "ArrayBuffer:false:true,SharedArrayBuffer:false:true,DataView:false:true,Atomics:false:true"
        );
    }

    #[test]
    fn binary_data_typed_arrays_and_atomics() {
        let out = run_js(
            "const ab = new ArrayBuffer(4, { maxByteLength: 8 }); const u8 = new Uint8Array(ab); u8[0] = 10; u8[3] = 40; ab.resize(6); u8[5] = 60; const ab2 = ab.transfer(8); [ab.detached, ab.byteLength, ab2.byteLength, new Uint8Array(ab2)[5], ArrayBuffer.isView(u8)].join(',');",
        );
        assert_eq!(out, "true,0,8,60,true");

        let out = run_js(
            "const sab = new SharedArrayBuffer(4, { maxByteLength: 16 }); sab.grow(8); [sab.growable, sab.byteLength, sab.maxByteLength].join(',');",
        );
        assert_eq!(out, "true,8,16");

        let out = run_js(
            "const dv = new DataView(new ArrayBuffer(16)); dv.setInt16(0, 0x1234, false); dv.setFloat16(2, 1.5, true); dv.setFloat32(4, 2.25, true); dv.setBigInt64(8, -1234567890123n, true); [dv.getUint8(0), dv.getUint8(1), dv.getFloat16(2, true), dv.getFloat32(4, true), dv.getBigInt64(8, true)].join(',');",
        );
        assert_eq!(out, "18,52,1.5,2.25,-1234567890123");

        let out = run_js(
            "const c = new Uint8ClampedArray([-5, 100.6, 300]); const f16 = Float16Array.of(0.5, 1.5, 2.5); const b64 = BigInt64Array.from([1n, -2n, 3n]); [c.join(','), f16.reduce((a, b) => a + b, 0), b64.toReversed().join(','), f16.with(1, 4).join(',')].join('|');",
        );
        assert_eq!(out, "0,101,255|4.5|3,-2,1|0.5,4,2.5");

        let out = run_js(
            "const raw = Uint8Array.fromBase64('SGVsbG8='); const hex = raw.toHex(); const back = Uint8Array.fromHex(hex); const target = new Uint8Array(3); const r = target.setFromHex('deadbeef'); [raw.toBase64(), hex, back.toBase64({ omitPadding: true }), r.read, r.written, target[0]].join(',');",
        );
        assert_eq!(out, "SGVsbG8=,48656c6c6f,SGVsbG8,6,3,222");

        let out = run_js(
            "const ia = new Int32Array(new SharedArrayBuffer(16)); Atomics.store(ia, 0, 10); const prev = Atomics.add(ia, 0, 5); const cas = Atomics.compareExchange(ia, 0, 15, 99); const w = Atomics.wait(ia, 0, 1); const wa = Atomics.waitAsync(ia, 0, 1); Atomics.pause(); [prev, cas, Atomics.load(ia, 0), Atomics.isLockFree(4), w, wa.value].join(',');",
        );
        assert_eq!(out, "10,15,99,true,not-equal,not-equal");

        assert_eq!(run_js_err("new ArrayBuffer(-1)"), "RangeError");

        assert_eq!(run_js_err("new ArrayBuffer(2 ** 53)"), "RangeError");

        assert_eq!(run_js("new ArrayBuffer(-0.5).byteLength"), "0");

        assert_eq!(run_js("new Uint8Array(-0.9).length"), "0");

        let out = run_js(
            "const b = new ArrayBuffer(4, { maxByteLength: 4 }); new Uint8Array(b).set([1, 2, 3, 4]); new Uint8Array(b.slice({ valueOf() { b.resize(2); return 0; } })).join(',');",
        );
        assert_eq!(out, "1,2,0,0");

        let out = run_js_err(
            "const b = new ArrayBuffer(4); b.slice({ valueOf() { b.transfer(); return 0; } })",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); let err = ''; try { b.transfer(9); } catch (e) { err = e.name; } [err, b.detached].join(',');",
        );
        assert_eq!(out, "RangeError,false");

        let out = run_js(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); const t = b.transfer(6); [b.detached, t.byteLength, t.maxByteLength, t.resizable].join(',');",
        );
        assert_eq!(out, "true,6,8,true");

        let out = run_js(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); const t = b.transferToFixedLength(10); [b.detached, t.byteLength, t.maxByteLength, t.resizable].join(',');",
        );
        assert_eq!(out, "true,10,10,false");

        let out = run_js(
            "const dv = new DataView(new ArrayBuffer(2)); dv.setFloat16(0, 1.0004883110523224, true); dv.getFloat16(0, true);",
        );
        assert_eq!(out, "1.0009765625");

        assert_eq!(
            run_js("new Float16Array([1.0004883110523224])[0]"),
            "1.0009765625"
        );

        assert_eq!(run_js("Math.f16round(1.0004883110523224)"), "1.0009765625");

        assert_eq!(run_js("Math.f16round(2 ** -25)"), "0");

        assert_eq!(
            run_js("Math.f16round(2 ** -25 + 2 ** -77)"),
            "5.960464477539063e-8"
        );

        assert_eq!(run_js("Math.f16round(65519)"), "65504");

        assert_eq!(run_js("Math.f16round(65520)"), "Infinity");

        assert_eq!(run_js("Object.is(Math.f16round(-0), -0)"), "true");

        let out = run_js(
            "let n = 0; const d = new DataView(new ArrayBuffer(8)); d.setUint8({ valueOf() { n = 9; return 0; } }, { valueOf() { return n; } }); d.getUint8(0);",
        );
        assert_eq!(out, "9");

        let out = run_js(
            "let m = 0n; const d = new DataView(new ArrayBuffer(8)); d.setBigInt64({ valueOf() { m = 42n; return 0; } }, { valueOf() { return m; } }, true); d.getBigInt64(0, true);",
        );
        assert_eq!(out, "42");

        let out = run_js_err(
            "const b = new ArrayBuffer(8); new DataView(b).setUint8(0, { valueOf() { b.transfer(); return 1; } })",
        );
        assert_eq!(out, "TypeError");

        assert_eq!(run_detached_u8_err("a.slice()"), "TypeError");

        assert_eq!(run_detached_u8_err("a.toHex()"), "TypeError");

        assert_eq!(run_detached_u8_err("a.toBase64()"), "TypeError");

        assert_eq!(run_detached_u8_err("a.setFromHex('aa')"), "TypeError");

        assert_eq!(run_detached_u8_err("a.setFromBase64('AA==')"), "TypeError");

        assert_eq!(run_detached_u8_err("new Uint8Array(a)"), "TypeError");

        assert_eq!(run_detached_u8_err("new Uint8Array(2).set(a)"), "TypeError");

        let out = run_js_err(
            "const b = new ArrayBuffer(4, { maxByteLength: 4 }); const a = new Uint8Array(b, 2, 2); b.resize(3); a.slice()",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err(
            "const b = new ArrayBuffer(4); const a = new Uint8Array(b, 2); b.transfer(); a.subarray(0)",
        );
        assert_eq!(out, "TypeError");

        assert_eq!(run_js("new Uint8Array(0).slice().length"), "0");

        assert_eq!(run_js("new Uint8Array(0).toHex()"), "");

        let out = run_js(
            "try { new Uint8Array({ length: 1, 0: 7, [Symbol.iterator]() { throw new Error('stop'); } }); 'ok'; } catch (e) { e.message; }",
        );
        assert_eq!(out, "stop");

        let out = run_js(
            "try { new Uint8Array({ length: 1, 0: 7, get [Symbol.iterator]() { throw new Error('getter'); } }); 'ok'; } catch (e) { e.message; }",
        );
        assert_eq!(out, "getter");

        let out = run_js_err("new Uint8Array({ length: 1, 0: 7, [Symbol.iterator]: 42 })");
        assert_eq!(out, "TypeError");

        assert_eq!(
            run_js("new Uint8Array({ length: 2, 0: 7, 1: 9 }).join(',')"),
            "7,9"
        );

        assert_eq!(
            run_js("Uint8Array.from({ length: 1, 0: 7 }).join(',')"),
            "7"
        );

        let out = run_js(
            "Uint8Array.from({ length: 2, 0: 7, 1: 4 }, function(v, i) { return v * this.mul + i; }, { mul: 3 }).join(',');",
        );
        assert_eq!(out, "21,13");

        assert_eq!(run_js_err("Uint8Array.from([], 123)"), "TypeError");

        assert_eq!(run_js_err("Uint8Array.from(null)"), "TypeError");

        let out = run_js(
            "const src = { length: 2, 0: 1, 1: 2 }; Uint8Array.from(src, (v, i) => { if (i === 0) src[1] = 9; return v; }).join(',');",
        );
        assert_eq!(out, "1,9");

        let out = run_js(
            "const src = [1, 2]; Uint8Array.from(src, (v, i) => { if (i === 0) src[1] = 9; return v; }).join(',');",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); const u = new Uint8Array(b); const s1 = u.subarray(1); const s2 = u.subarray(1, undefined); const s3 = u.subarray(1, 3); b.resize(6); [s1.length, s2.length, s3.length].join(',');",
        );
        assert_eq!(out, "5,5,2");

        let out = run_js(
            "let n = 0; const a = new Uint8Array(3).fill({ valueOf() { return ++n; } }); [a.join(','), n].join('|');",
        );
        assert_eq!(out, "1,1,1|1");

        let out = run_js("let m = 0; new Uint8Array(0).fill({ valueOf() { return ++m; } }); m;");
        assert_eq!(out, "1");

        let out = run_js_err(
            "const b = new ArrayBuffer(4); new Uint8Array(b).fill(1, { valueOf() { b.transfer(); return 0; } })",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const a = new Uint8Array(2); a.set({ length: 2, 0: 7, get 1() { return a[0]; } }); a.join(',');",
        );
        assert_eq!(out, "7,7");

        let out = run_js(
            "let err = '', read0 = false; try { new Uint8Array(2).set({ length: 3, get 0() { read0 = true; return 1; } }); } catch (e) { err = e.name; } [err, read0].join('|');",
        );
        assert_eq!(out, "RangeError|false");

        let out = run_js(
            "const ov = new Uint8Array([1, 2, 3, 4]); ov.set(ov.subarray(0, 3), 1); ov.join(',');",
        );
        assert_eq!(out, "1,1,2,3");

        assert_eq!(
            run_js_err("Uint8Array.fromBase64('AA==junk')"),
            "SyntaxError"
        );

        assert_eq!(run_js_err("Uint8Array.fromBase64('AA=')"), "SyntaxError");

        assert_eq!(run_js_err("Uint8Array.fromBase64('AA===')"), "SyntaxError");

        assert_eq!(run_js_err("Uint8Array.fromBase64('AAA==')"), "SyntaxError");

        assert_eq!(run_js_err("Uint8Array.fromBase64('=')"), "SyntaxError");

        assert_eq!(run_js_err("Uint8Array.fromBase64('A=')"), "SyntaxError");

        assert_eq!(run_js("Uint8Array.fromBase64('AA= =  ').join(',')"), "0");

        let out = run_js(
            "const dst = new Uint8Array(3); const r = dst.setFromBase64('SGVsbG8='); [r.read, r.written, dst.join(',')].join('|');",
        );
        assert_eq!(out, "4|3|72,101,108");

        let out = run_js(
            "const a = new Uint8Array([1]); a['01'] = 7; a['+0'] = 8; ['0' in a, '01' in a, '+0' in a, a[0], a['01'], a['+0']].join(',');",
        );
        assert_eq!(out, "true,true,true,1,7,8");

        let out = run_js(
            "const a = new Uint8Array([1]); let side = 0; a['-1'] = { valueOf() { side++; return 9; } }; a['1.5'] = 2; a['-0'] = 3; a['NaN'] = 4; ['-1' in a, '1.5' in a, '-0' in a, 'NaN' in a, a['-1'], a['1.5'], side].join(',');",
        );
        assert_eq!(out, "false,false,false,false,,,1");

        let run_ta_enum = |expr: &str| {
            run_js(&format!(
                "const a = new Uint8Array([7, 8]); a.x = 9;\n{expr}"
            ))
        };

        assert_eq!(run_ta_enum("Object.keys(a).join(',')"), "0,1,x");

        assert_eq!(run_ta_enum("Object.values(a).join(',')"), "7,8,9");

        let out = run_ta_enum("Object.entries(a).map(e => e.join(':')).join(',')");
        assert_eq!(out, "0:7,1:8,x:9");

        assert_eq!(run_ta_enum("Reflect.ownKeys(a).join(',')"), "0,1,x");

        let out = run_ta_enum("Object.getOwnPropertyNames(a).join(',')");
        assert_eq!(out, "0,1,x");

        let out = run_ta_enum("const o = Object.assign({}, a); [o[0], o[1], o.x].join(',');");
        assert_eq!(out, "7,8,9");

        let out = run_ta_enum("const o = { ...a }; [o[0], o[1], o.x].join(',');");
        assert_eq!(out, "7,8,9");

        let out = run_ta_enum("const ks = []; for (const k in a) ks.push(k); ks.join(',');");
        assert_eq!(out, "0,1,x");

        let out = run_ta_enum("Object.getOwnPropertyDescriptors(a)[0].value");
        assert_eq!(out, "7");

        assert_eq!(
            run_ta_enum("JSON.stringify(a)"),
            "{\"0\":7,\"1\":8,\"x\":9}"
        );

        assert_eq!(run_ta_enum("Object.hasOwn(a, '0')"), "true");

        let out = run_js(
            "const a = new Uint8Array(1); Object.defineProperty(a, '0', { value: 7, enumerable: true, writable: true, configurable: true }); [a[0], Object.keys(a).join(','), Reflect.ownKeys(a).join(','), Object.getOwnPropertyNames(a).join(',')].join('|');",
        );
        assert_eq!(out, "7|0|0|0");

        let out = run_js(
            "const a = new Uint8Array(1); [Reflect.defineProperty(a, '0', { value: 9 }), a[0], Object.keys(a).join(',')].join('|');",
        );
        assert_eq!(out, "true|9|0");

        assert_eq!(
            run_js("Reflect.defineProperty(new Uint8Array(1), '0', { configurable: false })"),
            "false"
        );

        assert_eq!(
            run_js("Reflect.defineProperty(new Uint8Array(1), '1', { value: 1 })"),
            "false"
        );

        assert_eq!(
            run_js_err("Object.defineProperty(new Uint8Array(1), '0', { writable: false })"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("Object.defineProperty(new Uint8Array(1), '0', { get() { return 1; } })"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("Object.defineProperty(new Uint8Array(1), '1', { value: 7 })"),
            "TypeError"
        );

        assert_eq!(
            run_js_err(
                "Object.defineProperty(new Uint8Array(1), '0', { value: { valueOf() { throw new RangeError('bad'); } } })"
            ),
            "RangeError"
        );

        let out = run_js(
            "const a = new Uint8Array([1]); const iv = a.values(); a[0] = 9; iv.next().value;",
        );
        assert_eq!(out, "9");

        let out = run_js(
            "const b = new ArrayBuffer(1, { maxByteLength: 4 }); const u = new Uint8Array(b); const ie = u.entries(); const e0 = ie.next().value.join(':'); b.resize(2); u[1] = 7; const e1 = ie.next().value.join(':'); const d1 = ie.next().done; b.resize(3); [e0, e1, d1, ie.next().done].join('|');",
        );
        assert_eq!(out, "0:0|1:7|true|true");

        let out = run_js_err(
            "const b = new ArrayBuffer(2); const ik = new Uint8Array(b).keys(); ik.next(); b.transfer(); ik.next()",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const a = new Int32Array([1]); const old = Atomics.add(a, 0, { valueOf() { a[0] = 10; return 2; } }); [old, a[0]].join(',');",
        );
        assert_eq!(out, "10,12");

        let out = run_js(
            "const bi = new BigInt64Array([1n]); const old = Atomics.add(bi, 0, { valueOf() { bi[0] = 10n; return 2n; } }); [old, bi[0]].join(',');",
        );
        assert_eq!(out, "10,12");

        let out = run_js(
            "const u8 = new Uint8Array([1]); [Atomics.compareExchange(u8, 0, 257, 9), u8[0]].join(',');",
        );
        assert_eq!(out, "1,9");

        let out = run_js(
            "const i16 = new Int16Array([-1]); [Atomics.compareExchange(i16, 0, 65535, 42), i16[0]].join(',');",
        );
        assert_eq!(out, "-1,42");

        let out = run_js(
            "const u8 = new Uint8Array([9]); let calls = 0; [Atomics.compareExchange(u8, 0, 2, { valueOf() { calls++; return 5; } }), calls].join(',');",
        );
        assert_eq!(out, "9,1");

        assert_eq!(
            run_js_err("Atomics.waitAsync(new Int32Array(new ArrayBuffer(4)), 0, 0)"),
            "TypeError"
        );

        assert_eq!(
            run_js("Atomics.notify(new Int32Array(new ArrayBuffer(4)), 0)"),
            "0"
        );

        let out = run_js(
            "const t = Date.now(); const r = Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 100); r + ',' + (Date.now() - t >= 90);",
        );
        assert_eq!(out, "timed-out,true");

        let out = run_js(
            "const t = Date.now(); const r = Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 1, 1000); r + ',' + (Date.now() - t < 500);",
        );
        assert_eq!(out, "not-equal,true");

        let out = run_js(
            "const t = Date.now(); const r = Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 0); r + ',' + (Date.now() - t < 500);",
        );
        assert_eq!(out, "timed-out,true");

        let out = run_js(
            "const r = Atomics.waitAsync(new Int32Array(new SharedArrayBuffer(4)), 0, 1); [r.async, r.value].join(',');",
        );
        assert_eq!(out, "false,not-equal");

        let out = run_js(
            "const r = Atomics.waitAsync(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 0); [r.async, r.value].join(',');",
        );
        assert_eq!(out, "false,timed-out");

        let out = run_js(
            "const r = Atomics.waitAsync(new Int32Array(new SharedArrayBuffer(4)), 0, 0, -5); [r.async, r.value].join(',');",
        );
        assert_eq!(out, "false,timed-out");

        let out = run_js(
            "const ia = new Int32Array(new SharedArrayBuffer(8)); const r1 = Atomics.waitAsync(ia, 0, 0, 1000); const r2 = Atomics.waitAsync(ia, 0, 0); const n1 = Atomics.notify(ia, 0, 1); const n2 = Atomics.notify(ia, 0); Promise.all([r1.value, r2.value]).then(vals => console.log([r1.async, r2.async, n1, n2, vals.join(':')].join(',')));",
        );
        assert_eq!(out, "true,true,1,1,ok:ok");

        let out = run_js(
            "const sab = new SharedArrayBuffer(8); const ia = new Int32Array(sab); const ia2 = new Int32Array(sab, 4); const order = []; const w1 = Atomics.waitAsync(ia, 0, 0); const w2 = Atomics.waitAsync(ia, 0, 0); const w3 = Atomics.waitAsync(ia, 1, 0); w1.value.then(v => order.push('1:' + v)); w2.value.then(v => order.push('2:' + v)); w3.value.then(v => order.push('3:' + v)); Atomics.notify(ia, 0, 1); Atomics.notify(ia2, 0, 1); Atomics.notify(ia, 0, 1); Promise.all([w1.value, w2.value, w3.value]).then(() => console.log(order.join(',')));",
        );
        assert_eq!(out, "1:ok,3:ok,2:ok");

        let out = run_js(
            "const a = new Int32Array(new SharedArrayBuffer(4)); Atomics.waitAsync(a, 0, 0, 1).value.then(v => console.log(v)); const end = Date.now() + 10; while (Date.now() < end) {}",
        );
        assert_eq!(out, "timed-out");

        let out = run_esm(
            "const a = new Int32Array(new SharedArrayBuffer(4)); Atomics.waitAsync(a, 0, 0, 1).value.then(v => console.log(v)); const end = Date.now() + 10; while (Date.now() < end) {}",
            &[],
        );
        assert_eq!(out, "timed-out");

        let (out, gc_runs) = run_js_gc(
            "Uint8Array.from([{ valueOf() { return 1; } }, { valueOf() { return 2; } }], (v, i) => { for (let j = 0; j < 200; j++) ({}); return +v + i; }).join(',');",
            64,
        );
        assert!(gc_runs > 0);
        assert_eq!(out, "1,3");

        let (out, gc_runs) = run_js_gc(
            "Uint8Array.from({ length: 2, get 0() { for (let j = 0; j < 200; j++) ({}); return 4; }, get 1() { for (let j = 0; j < 200; j++) ({}); return 5; } }, v => { for (let j = 0; j < 200; j++) ({}); return v * 2; }).join(',');",
            64,
        );
        assert!(gc_runs > 0);
        assert_eq!(out, "8,10");

        let (out, gc_runs) = run_js_gc(
            "new Uint8Array({ length: 2, get 0() { for (let j = 0; j < 200; j++) ({}); return 6; }, get 1() { for (let j = 0; j < 200; j++) ({}); return 7; } }).join(',');",
            64,
        );
        assert!(gc_runs > 0);
        assert_eq!(out, "6,7");
    }

    /// Runs `expr` with `TA` bound to `%TypedArray%` and `TAP` to `%TypedArray.prototype%`.
    fn run_typed_array_intrinsic(expr: &str) -> String {
        run_js(&format!(
            "const TA = Object.getPrototypeOf(Int8Array); const TAP = TA.prototype; {expr}"
        ))
    }

    #[test]
    fn typed_array_callbacks() {
        let result = run_js_err_name("new Uint8Array(0).map(1)");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("new Float32Array().every()");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("new Int16Array().reduce(null, 0)");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("new Uint8Array([1]).reduceRight(0)");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("new Uint8Array().findLastIndex({})");
        assert_eq!(result, "TypeError");

        let result = run_js("new Uint8Array().map(x => x).length");
        assert_eq!(result, "0");
    }

    #[test]
    fn typed_array_intrinsic() {
        let out = run_typed_array_intrinsic(
            "[TA.name, TA.length, TAP.constructor === TA, Object.getPrototypeOf(Uint8Array.prototype) === TAP, TAP[Symbol.iterator] === TAP.values].join(',')",
        );
        assert_eq!(out, "TypedArray,0,true,true,true");

        assert_eq!(
            run_js_err("Object.getPrototypeOf(Int8Array)()"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("new (Object.getPrototypeOf(Int8Array))()"),
            "TypeError"
        );

        let out = run_typed_array_intrinsic(
            "['buffer', 'byteLength', 'byteOffset', 'length'].map(k => { const d = Object.getOwnPropertyDescriptor(TAP, k); return [typeof d.get, d.set, d.enumerable, d.configurable, d.get.name].join(':'); }).join(',')",
        );
        assert_eq!(
            out,
            "function::false:true:get buffer,function::false:true:get byteLength,function::false:true:get byteOffset,function::false:true:get length"
        );

        let out = run_js_err(
            "Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Int8Array.prototype), 'byteLength').get.call({})",
        );
        assert_eq!(out, "TypeError");

        let out = run_typed_array_intrinsic(
            "const tag = Object.getOwnPropertyDescriptor(TAP, Symbol.toStringTag).get; [tag.call(new Float32Array(1)), tag.call({}), tag.call(1), Object.prototype.toString.call(new BigInt64Array(1))].join(',')",
        );
        assert_eq!(out, "Float32Array,,,[object BigInt64Array]");

        let out = run_js(
            "const b = new ArrayBuffer(8); const a = new Uint16Array(b, 2, 2); b.transfer(); [a.byteLength, a.byteOffset, a.length, a.buffer === b].join(',')",
        );
        assert_eq!(out, "0,0,0,true");

        let out = run_js(
            "[Object.getOwnPropertyNames(Uint8ClampedArray.prototype).join(), Object.getOwnPropertySymbols(Uint8ClampedArray.prototype).length, Object.getPrototypeOf(Uint8ClampedArray) === Object.getPrototypeOf(Int8Array)].join('|')",
        );
        assert_eq!(out, "BYTES_PER_ELEMENT,constructor|0|true");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Int32Array, 'BYTES_PER_ELEMENT'); [Int32Array.name, Int32Array.length, d.value, d.writable, d.enumerable, d.configurable].join(',')",
        );
        assert_eq!(out, "Int32Array,3,4,false,false,false");

        let out = run_typed_array_intrinsic(
            "[TA.from === Int8Array.from, Int16Array.of(1, 2) instanceof Int16Array, Uint8Array.from([3, 4]).join(), TA[Symbol.species] === TA].join(',')",
        );
        assert_eq!(out, "true,true,3,4,true");

        assert_eq!(
            run_js_err("Object.getPrototypeOf(Int8Array).of(1)"),
            "TypeError"
        );

        let out = run_js(
            "class U8 extends Uint8Array {} const r = Uint8Array.of.call(U8, 5, 6); [r instanceof U8, r.join()].join(',')",
        );
        assert_eq!(out, "true,5,6");

        let out = run_js("let k = ''; for (const p in new Int8Array(1)) k += p + ';'; k");
        assert_eq!(out, "0;");

        let out = run_typed_array_intrinsic(
            "[TAP.toString === Array.prototype.toString, new Uint8Array([1, 2]).toString()].join('|')",
        );
        assert_eq!(out, "true|1,2");

        assert_eq!(run_js("new Uint8Array([1, 2]).toLocaleString()"), "1,2");

        assert_eq!(
            run_js("new BigInt64Array([1n, -2n]).toLocaleString()"),
            "1,-2"
        );

        assert_eq!(run_js("new BigUint64Array([3n]).toLocaleString()"), "3");

        assert_eq!(
            run_js(
                "BigInt.prototype.toLocaleString = function () { return 'x' + this; }; new BigInt64Array([1n, 2n]).toLocaleString()"
            ),
            "x1,x2"
        );

        assert_eq!(
            run_js_err("BigInt.prototype.toLocaleString.call(1)"),
            "TypeError"
        );

        assert_eq!(run_detached_u8_err("a.toLocaleString()"), "TypeError");
    }

    /// Runs `expr` with `a` bound to `Uint8Array [1, 2, 3, 4]` and `detach` to an
    /// object whose `valueOf` and `toString` detach the buffer of `a` and return `v`.
    fn run_typed_array_coercion(v: &str, expr: &str) -> String {
        run_js(&format!(
            "const a = new Uint8Array([1, 2, 3, 4]); const detach = {{ valueOf() {{ a.buffer.transfer(); return {v}; }}, toString() {{ a.buffer.transfer(); return {v}; }} }}; {expr}"
        ))
    }

    #[test]
    fn typed_array_argument_coercion_order() {
        assert_eq!(
            run_typed_array_coercion("0", "a.indexOf(undefined, detach)"),
            "-1"
        );

        assert_eq!(
            run_typed_array_coercion("0", "a.lastIndexOf(undefined, detach)"),
            "-1"
        );

        assert_eq!(
            run_typed_array_coercion("0", "a.includes(undefined, detach)"),
            "true"
        );

        assert_eq!(run_typed_array_coercion("','", "a.join(detach)"), ",,,");

        assert_eq!(
            run_typed_array_coercion(
                "0",
                "try { a.copyWithin(detach, 1); } catch (e) { e.name; }"
            ),
            "TypeError"
        );

        assert_eq!(
            run_typed_array_coercion("0", "try { a.with(0, detach); } catch (e) { e.name; }"),
            "RangeError"
        );

        assert_eq!(
            run_js("new Uint8Array(0).indexOf(0, { valueOf() { throw 1; } })"),
            "-1"
        );

        assert_eq!(
            run_js("new Uint8Array(0).includes(0, { valueOf() { throw 1; } })"),
            "false"
        );

        assert_eq!(
            run_js("new Uint8Array([1, 2, 3]).with(undefined, 9).join()"),
            "9,2,3"
        );

        assert_eq!(
            run_js(
                "let i = 0; const r = new Uint8Array([1, 2]).with({ valueOf() { i = 1; return 1; } }, { valueOf() { return i + 6; } }); r.join()"
            ),
            "1,7"
        );

        assert_eq!(
            run_js("new Uint8Array([1, 2, 3, 4, 5]).copyWithin(1, 0, 3).join()"),
            "1,1,2,3,5"
        );

        let out = run_js(
            "const b = new ArrayBuffer(8, { maxByteLength: 8 }); const a = new Uint8Array(b); a.copyWithin(0, { valueOf() { b.resize(2); return 4; } }).length",
        );
        assert_eq!(out, "2");

        assert_eq!(
            run_js(
                "const f = new Float64Array([NaN, 0]); new Uint8Array(f.buffer)[0] = 1; const b = new Uint8Array(f.copyWithin(1, 0).buffer); b[8]"
            ),
            "1"
        );
    }

    #[test]
    fn binary_data_constructors_require_new() {
        assert_eq!(run_js_err("Uint8Array(1)"), "TypeError");

        assert_eq!(run_js_err("BigInt64Array()"), "TypeError");

        assert_eq!(run_js_err("ArrayBuffer(1)"), "TypeError");

        assert_eq!(run_js_err("SharedArrayBuffer(1)"), "TypeError");

        assert_eq!(run_js_err("DataView(new ArrayBuffer(1))"), "TypeError");

        let out = run_js(
            "[Float32Array.name, Float32Array.length, Object.getPrototypeOf(Float32Array) === Object.getPrototypeOf(Int8Array), new Float32Array(2).length].join()",
        );
        assert_eq!(out, "Float32Array,3,true,2");

        let out = run_js(
            "function F() {} F.prototype = Object.create(Int16Array.prototype); const a = Reflect.construct(Int16Array, [3], F); [Object.getPrototypeOf(a) === F.prototype, a.length].join()",
        );
        assert_eq!(out, "true,3");

        let out = run_js("Int8Array.from.call(Int16Array, [300]).join()");
        assert_eq!(out, "300");
    }

    /// Runs `expr` with `b` bound to an 8-byte `ArrayBuffer` whose `constructor` has
    /// `species` as its `Symbol.species`.
    fn run_array_buffer_species(species: &str, expr: &str) -> String {
        run_js(&format!(
            "const b = new ArrayBuffer(8); b.constructor = {{ [Symbol.species]: {species} }}; {expr}"
        ))
    }

    #[test]
    fn array_buffer_transfer_length() {
        let out = run_js(
            "const p = ArrayBuffer.prototype; [p.transfer.length, p.transferToFixedLength.length].join()",
        );
        assert_eq!(out, "0,0");
    }

    #[test]
    fn array_buffer_slice_species() {
        let out = run_array_buffer_species(
            "function (n) { return new ArrayBuffer(n + 2); }",
            "b.slice(2, 6).byteLength",
        );
        assert_eq!(out, "6");

        let out = run_array_buffer_species(
            "function () { return b; }",
            "try { b.slice(); } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        let out = run_array_buffer_species(
            "function () { return new ArrayBuffer(2); }",
            "try { b.slice(); } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        let out = run_array_buffer_species(
            "function () { return {}; }",
            "try { b.slice(); } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        let out = run_array_buffer_species("Object", "try { b.slice(); } catch (e) { e.name; }");
        assert_eq!(out, "TypeError");

        assert_eq!(
            run_js_err("ArrayBuffer.prototype.slice.call(new SharedArrayBuffer(1))"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("SharedArrayBuffer.prototype.slice.call(new ArrayBuffer(1))"),
            "TypeError"
        );

        assert_eq!(
            run_js("new SharedArrayBuffer(4).slice(1) instanceof SharedArrayBuffer"),
            "true"
        );
    }

    /// Runs `expr` with `u` bound to a `Uint8Array` `[1, 2]` on an immutable buffer.
    fn run_immutable_u8(expr: &str) -> String {
        run_js(&format!(
            "const u = new Uint8Array(new Uint8Array([1, 2]).buffer.transferToImmutable()); {expr}"
        ))
    }

    #[test]
    fn immutable_array_buffers() {
        let out = run_js(
            "const b = new ArrayBuffer(2); const i = b.transferToImmutable(4); [b.detached, i.immutable, i.byteLength, i.resizable].join()",
        );
        assert_eq!(out, "true,true,4,false");

        let out = run_js(
            "const b = new ArrayBuffer(8); const i = b.sliceToImmutable(2, 5); [b.detached, i.immutable, i.byteLength].join()",
        );
        assert_eq!(out, "false,true,3");

        let out = run_js(
            "const b = new ArrayBuffer(8, { maxByteLength: 8 }); const i = b.sliceToImmutable(6, { valueOf() { b.resize(2); return 1; } }); [i.immutable, i.byteLength].join()",
        );
        assert_eq!(out, "true,0");

        assert_eq!(run_js("new ArrayBuffer(1).immutable"), "false");

        assert_eq!(
            run_js_err("new ArrayBuffer(1).transferToImmutable().transfer()"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("new ArrayBuffer(1).transferToImmutable().resize(0)"),
            "TypeError"
        );

        let out = run_js(
            "let n = 0; try { new ArrayBuffer(1).transferToImmutable().resize({ valueOf() { n++; return 0; } }); } catch (e) {} n",
        );
        assert_eq!(out, "0");

        assert_eq!(
            run_js_err("new DataView(new ArrayBuffer(1).transferToImmutable()).setUint8(0, 1)"),
            "TypeError"
        );

        assert_eq!(run_immutable_u8("u[0] = 9; u[0]"), "1");

        assert_eq!(
            run_strict_err(
                "const u = new Uint8Array(new ArrayBuffer(1).transferToImmutable()); u[0] = 9"
            ),
            "TypeError"
        );

        let out = run_immutable_u8(
            "let n = 0; [Reflect.set(u, 0, { valueOf() { n++; return 3; } }), n].join()",
        );
        assert_eq!(out, "false,0");

        let out = run_immutable_u8(
            "const d = Object.getOwnPropertyDescriptor(u, 0); [d.value, d.writable, d.configurable].join()",
        );
        assert_eq!(out, "1,false,false");

        let out = run_immutable_u8(
            "[Reflect.defineProperty(u, 0, { value: 1 }), Reflect.defineProperty(u, 0, { value: 2 })].join()",
        );
        assert_eq!(out, "true,false");

        assert_eq!(
            run_immutable_u8("Object.isFrozen(Object.freeze(u))"),
            "true"
        );

        assert_eq!(
            run_immutable_u8("Object.isFrozen(Object.preventExtensions(u))"),
            "true"
        );

        let out = run_immutable_u8(
            "try { new Proxy(u, { get() { return 7; } })[0]; } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        assert_eq!(
            run_immutable_u8("new Proxy(u, { get() { return 1; } })[0]"),
            "1"
        );

        let out = run_immutable_u8(
            "try { Reflect.set(new Proxy(u, { set() { return true; } }), 0, 5); } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        let out = run_immutable_u8(
            "try { Reflect.deleteProperty(new Proxy(u, { deleteProperty() { return true; } }), 0); } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        assert_eq!(
            run_immutable_u8("try { u.fill(0); } catch (e) { e.name; }"),
            "TypeError"
        );

        assert_eq!(
            run_immutable_u8("try { u.set([0]); } catch (e) { e.name; }"),
            "TypeError"
        );

        assert_eq!(run_immutable_u8("u.slice().join()"), "1,2");

        let out = run_immutable_u8(
            "try { Uint8Array.from.call(function () { return u; }, [0]); } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        let out = run_immutable_u8("try { Atomics.store(u, 0, 0); } catch (e) { e.name; }");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn typed_array_inherited_set() {
        let out = run_js(
            "const t = new Uint8Array([5]); const r = Object.create(t); r[0] = 7; [t[0], r[0], Object.hasOwn(r, '0')].join()",
        );
        assert_eq!(out, "5,7,true");

        let out = run_js(
            "Object.defineProperty(Uint8Array.prototype, 0, { set() { throw 1; }, configurable: true }); const r = Object.create(new Uint8Array(1)); r[0] = 2; r[0]",
        );
        assert_eq!(out, "2");

        let out =
            run_js("const r = Object.create(new Uint8Array(1)); r[5] = 2; Object.hasOwn(r, '5')");
        assert_eq!(out, "false");

        let out = run_strict_err(
            "const r = Object.create(new Uint8Array(new ArrayBuffer(1).transferToImmutable())); r[0] = 2",
        );
        assert_eq!(out, "TypeError");
    }

    /// Runs `expr` and returns the name of the error it throws, or `none`.
    fn run_error_name(expr: &str) -> String {
        run_js(&format!(
            "try {{ {expr}; 'none'; }} catch (e) {{ e.name; }}"
        ))
    }

    #[test]
    fn data_view_constructor_order() {
        let out = run_error_name(
            "const b = new ArrayBuffer(4, { maxByteLength: 8 }); new DataView(b, 0, { valueOf() { b.resize(8); return 8; } })",
        );
        assert_eq!(out, "RangeError");

        let out = run_js(
            "let n = 0; const b = new ArrayBuffer(4); b.transfer(); try { new DataView(b, { valueOf() { n++; return 0; } }); } catch (e) { [e.name, n].join(); }",
        );
        assert_eq!(out, "TypeError,1");

        let out = run_error_name(
            "const b = new ArrayBuffer(8); const nt = function () {}.bind(); Object.defineProperty(nt, 'prototype', { get() { b.transfer(); return DataView.prototype; } }); Reflect.construct(DataView, [b, 0], nt)",
        );
        assert_eq!(out, "TypeError");

        let out = run_error_name(
            "const b = new ArrayBuffer(4, { maxByteLength: 4 }); const nt = function () {}.bind(); Object.defineProperty(nt, 'prototype', { get() { b.resize(2); return DataView.prototype; } }); Reflect.construct(DataView, [b, 1, 2], nt)",
        );
        assert_eq!(out, "RangeError");

        let out = run_js(
            "function F() {} F.prototype = Object.create(DataView.prototype); const d = Reflect.construct(DataView, [new ArrayBuffer(4), 1], F); [Object.getPrototypeOf(d) === F.prototype, d.byteLength].join()",
        );
        assert_eq!(out, "true,3");
    }

    #[test]
    fn atomics_argument_validation() {
        let poison = "{ valueOf() { throw new Error('coerced'); } }";
        assert_eq!(
            run_error_name(&format!(
                "Atomics.wait(new Float64Array(new SharedArrayBuffer(8)), {poison}, 0, 0)"
            )),
            "TypeError"
        );

        assert_eq!(
            run_error_name(&format!(
                "Atomics.notify(new Int16Array(new SharedArrayBuffer(8)), {poison})"
            )),
            "TypeError"
        );

        assert_eq!(
            run_error_name(&format!("Atomics.wait(new Int32Array(4), {poison}, 0, 0)")),
            "TypeError"
        );

        assert_eq!(
            run_error_name(&format!(
                "Atomics.waitAsync(new Int32Array(4), {poison}, 0, 0)"
            )),
            "TypeError"
        );

        let out = run_js(
            "const a = new Int32Array(1); [Atomics.store(a, 0, NaN), Object.is(Atomics.store(a, 0, -0), 0), Atomics.store(a, 0, 3.7)].join()",
        );
        assert_eq!(out, "0,true,3");

        let out = run_error_name(
            "const b = new ArrayBuffer(8, { maxByteLength: 8 }); Atomics.store(new Int32Array(b, 4, 1), 0, { valueOf() { b.resize(4); return 1; } })",
        );
        assert_eq!(out, "TypeError");

        let out = run_error_name(
            "const b = new ArrayBuffer(8, { maxByteLength: 8 }); Atomics.load(new Int32Array(b), { valueOf() { b.resize(4); return 1; } })",
        );
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn typed_array_compare_fn() {
        assert_eq!(run_js_err("new Uint8Array(0).toSorted(null)"), "TypeError");

        assert_eq!(
            run_js("new Uint8Array([2, 1]).sort(undefined).join()"),
            "1,2"
        );

        let out = run_js(
            "let n = 0; const r = new Uint8Array([1, 2]).sort(() => ({ valueOf() { n++; return 1; } })); [r.join(), n].join('|')",
        );
        assert_eq!(out, "2,1|1");

        let out = run_error_name(
            "new Uint8Array([1, 2]).sort(() => ({ valueOf() { throw new RangeError(); } }))",
        );
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn typed_array_sort_comparator() {
        let out = run_js(
            "var a = new Float64Array(2000), c = 0; for (var i = 0; i < 2000; i++) a[i] = (i * 7919) % 10007; a.sort((x, y) => { c++; return x - y; }); [a[0], a[1999], c < 40000].join()",
        );
        assert_eq!(out, "0,10006,true");

        let out = run_js(
            "var a = new Uint8Array(500), c = 0; for (var i = 0; i < 500; i++) a[i] = i * 7 % 256; const s = a.toSorted((x, y) => { c++; return x - y; }); [s[0], s[499], c < 10000].join()",
        );
        assert_eq!(out, "0,255,true");

        let out = run_js(
            "const a = new Uint8Array([1, 3, 5, 2, 4, 6]); a.sort((x, y) => (x & 1) - (y & 1)).join()",
        );
        assert_eq!(out, "2,4,6,1,3,5");

        let out = run_js(
            "var a = new BigInt64Array(2000); for (var i = 0; i < 2000; i++) a[i] = BigInt((i * 7919) % 10007); a.sort((x, y) => Number(x - y)); [a[0], a[1999]].join()",
        );
        assert_eq!(out, "0,10006");

        let out = run_js(
            "var a = new BigUint64Array(2000); for (var i = 0; i < 2000; i++) a[i] = BigInt((i * 7919) % 10007); const s = a.toSorted((x, y) => Number(x - y)); [s[0], s[1999]].join()",
        );
        assert_eq!(out, "0,10006");
    }

    #[test]
    fn typed_array_base64_options() {
        let out = run_js("Uint8Array.fromBase64('QQ', { lastChunkHandling: 'loose' }).join()");
        assert_eq!(out, "65");

        assert_eq!(
            run_js_err("Uint8Array.fromBase64('QQ', { lastChunkHandling: 'strict' })"),
            "SyntaxError"
        );

        assert_eq!(
            run_js_err("Uint8Array.fromBase64('QR==', { lastChunkHandling: 'strict' })"),
            "SyntaxError"
        );

        assert_eq!(
            run_js("Uint8Array.fromBase64('QQ==', { lastChunkHandling: 'strict' }).join()"),
            "65"
        );

        assert_eq!(
            run_js(
                "Uint8Array.fromBase64('QQ', { lastChunkHandling: 'stop-before-partial' }).length"
            ),
            "0"
        );

        assert_eq!(
            run_js(
                "Uint8Array.fromBase64('QUJDRA', { lastChunkHandling: 'stop-before-partial' }).join()"
            ),
            "65,66,67"
        );

        let out = run_js(
            "const u = new Uint8Array(8); const r = u.setFromBase64('QUJDRA', { lastChunkHandling: 'stop-before-partial' }); [r.read, r.written].join()",
        );
        assert_eq!(out, "4,3");

        assert_eq!(
            run_js_err(
                "new Uint8Array(8).setFromBase64('QUJDRA', { lastChunkHandling: 'strict' })"
            ),
            "SyntaxError"
        );

        assert_eq!(
            run_js(
                "const r = new Uint8Array(3).setFromBase64('QUJDRA='); [r.read, r.written].join()"
            ),
            "4,3"
        );

        assert_eq!(
            run_js(
                "const r = new Uint8Array(3).setFromBase64('QUJD!'); [r.read, r.written].join()"
            ),
            "4,3"
        );

        assert_eq!(
            run_js(
                "const r = new Uint8Array(3).setFromBase64('QUJD    '); [r.read, r.written].join()"
            ),
            "4,3"
        );

        assert_eq!(
            run_js(
                "const u = new Uint8Array(4); const r = u.setFromBase64('QUJDQUJ', { lastChunkHandling: 'strict' }); [r.read, r.written, u.join()].join('|')"
            ),
            "4|3|65,66,67,0"
        );

        assert_eq!(
            run_js(
                "const u = new Uint8Array(5); const r = u.setFromBase64('QUJDQUJD'); [r.read, r.written, u.join()].join('|')"
            ),
            "4|3|65,66,67,0,0"
        );

        assert_eq!(
            run_js_err("Uint8Array.fromBase64('QQ==', { lastChunkHandling: 'bogus' })"),
            "TypeError"
        );

        assert_eq!(
            run_js_err("Uint8Array.fromBase64('QQ==', null)"),
            "TypeError"
        );

        assert_eq!(run_js_err("Uint8Array.fromBase64('QQ==', 5)"), "TypeError");

        assert_eq!(
            run_js_err("Uint8Array.fromBase64('QQ==', { alphabet: 5 })"),
            "TypeError"
        );

        assert_eq!(run_js_err("new Uint8Array(1).toBase64(null)"), "TypeError");

        assert_eq!(
            run_js_err("new Uint8Array(1).toBase64({ alphabet: 5 })"),
            "TypeError"
        );

        assert_eq!(
            run_js("new Uint8Array(1).toBase64({ alphabet: 'base64url', omitPadding: true })"),
            "AA"
        );

        assert_eq!(
            run_js("Uint8Array.fromBase64('QQ==', undefined).join()"),
            "65"
        );
    }

    /// Runs `expr` with `a` bound to `Uint8Array [1, 2, 3]` whose `constructor` has
    /// `species` as its `Symbol.species`.
    fn run_typed_array_species(species: &str, expr: &str) -> String {
        run_js(&format!(
            "const a = new Uint8Array([1, 2, 3]); a.constructor = {{ [Symbol.species]: {species} }}; {expr}"
        ))
    }

    #[test]
    fn typed_array_species_create() {
        let out = run_typed_array_species(
            "Int16Array",
            "const r = a.map(x => x * 200); [r instanceof Int16Array, r.join()].join('|')",
        );
        assert_eq!(out, "true|200,400,600");

        let out = run_typed_array_species(
            "Int16Array",
            "const r = a.filter(x => x > 1); [r instanceof Int16Array, r.join()].join('|')",
        );
        assert_eq!(out, "true|2,3");

        let out = run_typed_array_species(
            "Float64Array",
            "const r = a.slice(1); [r instanceof Float64Array, r.join()].join('|')",
        );
        assert_eq!(out, "true|2,3");

        let out = run_typed_array_species(
            "function (b, o, n) { return new Uint8Array(b, o, n); }",
            "const r = a.subarray(1, 2); [r.buffer === a.buffer, r.byteOffset, r.length, r[0]].join()",
        );
        assert_eq!(out, "true,1,1,2");

        let out = run_js(
            "const a = new Uint8Array([10, 20, 30, 40, 50, 60]); a.constructor = { [Symbol.species]: function () { return new Uint8Array(a.buffer, 2); } }; a.slice(1, 4).join()",
        );
        assert_eq!(out, "20,20,20,60");

        assert_eq!(
            run_typed_array_species(
                "BigInt64Array",
                "try { a.map(x => x); } catch (e) { e.name; }"
            ),
            "TypeError"
        );

        assert_eq!(
            run_typed_array_species(
                "function () { return new Uint8Array(1); }",
                "try { a.slice(); } catch (e) { e.name; }"
            ),
            "TypeError"
        );

        assert_eq!(
            run_typed_array_species("Uint8Array", "try { a.map(1); } catch (e) { e.name; }"),
            "TypeError"
        );
    }

    #[test]
    fn json_numbers() {
        let result = run_js_err_name("JSON.parse('01')");
        assert_eq!(result, "SyntaxError");

        let result = run_js_err_name("JSON.parse('[-01]')");
        assert_eq!(result, "SyntaxError");

        let result = run_js_err_name("JSON.parse('1.')");
        assert_eq!(result, "SyntaxError");

        let result = run_js_err_name("JSON.parse('-.5')");
        assert_eq!(result, "SyntaxError");

        let result = run_js_err_name("JSON.parse('1.e2')");
        assert_eq!(result, "SyntaxError");

        let result = run_js_err_name("JSON.parse('1e+')");
        assert_eq!(result, "SyntaxError");

        let result = run_js("JSON.parse('-0.1e+2')");
        assert_eq!(result, "-10");

        let result = run_js("Object.is(JSON.parse('-0'), -0)");
        assert_eq!(result, "true");
    }

    #[test]
    fn complete_es2025_and_es2026_builtins() {
        let out = run_js(
            "const d = new Date('2026-12-18T03:04:05.678Z'); [d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), d.getUTCHours(), d.getUTCMinutes(), d.getUTCSeconds(), d.getUTCMilliseconds(), d.toISOString(), Date.UTC(2026, 0, 1)].join('|');",
        );
        assert_eq!(
            out,
            "2026|11|18|3|4|5|678|2026-12-18T03:04:05.678Z|1767225600000"
        );

        let out = run_js("typeof Date(0);");
        assert_eq!(out, "string");

        let out = run_js("Date(0).length > 0;");
        assert_eq!(out, "true");

        let out = run_js("new Date(0).getTime();");
        assert_eq!(out, "0");

        let out = run_js(
            "const d = new Date(0); [d + 1 === d.toString() + 1, d - 1, `${d}` === d.toString(), d == d.toString()].join(',');",
        );
        assert_eq!(out, "true,-1,true,true");

        let out = run_js(
            "const d = new Date(0); try { d[Symbol.toPrimitive]('bad'); } catch (e) { e instanceof TypeError; }",
        );
        assert_eq!(out, "true");

        let out = run_js("Reflect.construct(Date, [0]).getTime();");
        assert_eq!(out, "0");

        let out =
            run_js("class D extends Date { constructor() { super(0); } }\nnew D().getTime();");
        assert_eq!(out, "0");

        let out = run_js(
            "const sp = Math.sumPrecise([1e20, 0.1, -1e20]); [sp, Math.f16round(1.337), Math.cosh(0), Math.sinh(0), Math.expm1(0), Math.log1p(0)].join(',');",
        );
        assert_eq!(out, "0.1,1.3369140625,1,0,0,0");

        let out = run_js(
            "Math.sumPrecise([Number.MAX_VALUE, Number.MAX_VALUE, -Number.MAX_VALUE]) === Number.MAX_VALUE;",
        );
        assert_eq!(out, "true");

        let out = run_js("Object.is(Math.sumPrecise([]), -0);");
        assert_eq!(out, "true");

        let out = run_js("Object.is(Math.sumPrecise([-0, -0]), -0);");
        assert_eq!(out, "true");

        let out = run_js("Object.is(Math.sumPrecise([-0, 0]), 0);");
        assert_eq!(out, "true");

        let out = run_js("Object.is(Math.sumPrecise([1, -1]), 0);");
        assert_eq!(out, "true");

        let out = run_js("Math.sumPrecise([Number.MAX_VALUE, Number.MAX_VALUE]);");
        assert_eq!(out, "Infinity");

        let out = run_js("Number.isNaN(Math.sumPrecise([Infinity, -Infinity]));");
        assert_eq!(out, "true");

        let out = run_js(
            "const a = [1, 2, 3, 4]; [a.toReversed().join(','), a.toSpliced(1, 2, 9).join(','), a.with(-1, 99).join(','), a.findLast(x => x < 4), a.findLastIndex(x => x < 4), a.flatMap(x => [x, x * 2]).length, a.join(',')].join('|');",
        );
        assert_eq!(out, "4,3,2,1|1,9,4|1,2,3,99|3|2|8|1,2,3,4");

        let out =
            run_js("[1, 2].findLast((v, i, a) => { if (i === 1) a[0] = 9; return v === 9; });");
        assert_eq!(out, "9");

        let out = run_js(
            "[1, 2].findLastIndex((v, i, a) => { if (i === 1) a[0] = 9; return v === 9; });",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "[1, 2].flatMap((v, i, a) => { if (i === 0) a[1] = 8; return [v]; }).join(',');",
        );
        assert_eq!(out, "1,8");

        let out =
            run_js("[1, 2].flatMap((v, i, a) => { if (i === 0) a.pop(); return [v]; }).join(',');");
        assert_eq!(out, "1");

        let out = run_js(
            "Array.prototype[1] = 99; [1, 2].flatMap((v, i, a) => { if (i === 0) a.pop(); return [v]; }).join(',');",
        );
        assert_eq!(out, "1,99");

        let run_len_getter = |expr: &str| {
            run_js(&format!(
                "Object.defineProperty(Array.prototype, '1', {{ get() {{ return this.length; }}, configurable: true }}); {expr}"
            ))
        };
        let run_tag_getter = |expr: &str| {
            run_js(&format!(
                "Object.defineProperty(Array.prototype, '0', {{ get() {{ return this.tag; }}, configurable: true }}); const a = [1, 2]; a.tag = 'arr'; {expr}"
            ))
        };

        let out = run_len_getter("[1, 2].flatMap((v, i, a) => (i || a.pop(), [v])).join(',');");
        assert_eq!(out, "1,1");

        let out = run_tag_getter("a.findLast((_, i) => (i && (a.pop(), a.pop()), !i));");
        assert_eq!(out, "arr");

        let out = run_len_getter("[1][1];");
        assert_eq!(out, "1");

        let out = run_len_getter("[1]['1'];");
        assert_eq!(out, "1");

        let out = run_js(
            "[{toString(){return 'b'}},{toString(){return 'a'}}].toSorted().map(x => x.toString()).join(',');",
        );
        assert_eq!(out, "a,b");

        let out = run_js("[undefined, 'b', 'a'].toSorted().map(x => String(x)).join(',');");
        assert_eq!(out, "a,b,undefined");

        let out = run_js(
            "let err = ''; try { [Symbol('x'), 'a'].toSorted(); } catch (e) { err = e.name; } err;",
        );
        assert_eq!(out, "TypeError");

        let out = run_js("[Symbol('x')].toSorted().length;");
        assert_eq!(out, "1");

        let out = run_js("[undefined, Symbol('x')].toSorted().map(v => typeof v).join(',');");
        assert_eq!(out, "symbol,undefined");

        let out = run_js("[{ toString() { throw new Error('boom'); } }].toSorted().length;");
        assert_eq!(out, "1");

        let out = run_js_with_gc(
            "let arr; function mk() { arr = [{ toString() { arr.length = 0; for (let i = 0; i < 64; i++) { const junk = { i }; } return 'b'; } }, { tag: 'keep', toString() { return 'a'; } }]; } mk(); arr.toSorted().map(x => x.tag || 'first').join(',');",
        );
        assert_eq!(out, "keep,first");

        let out = run_js_with_gc(
            "let arr; function mk() { arr = [{ toString() { arr.length = 0; for (let i = 0; i < 64; i++) { const junk = { i }; } throw new Error('stop'); } }, { toString() { return 'a'; } }]; } mk(); let err = ''; try { arr.toSorted(); } catch (e) { err = e.name; } err;",
        );
        assert_eq!(out, "Error");

        let out = run_js(
            "Array.fromAsync([Promise.resolve(1), Promise.resolve(2)], x => x * 10).then(r => console.log(r.join(',')));",
        );
        assert_eq!(out, "10,20");

        let out = run_js(
            "Array.fromAsync([1, 2], async x => x * 2).then(a => console.log(typeof a[0] + ':' + a.join(',')));",
        );
        assert_eq!(out, "number:2,4");

        let out = run_js(
            "let resA, resB; const pA = new Promise(r => { resA = r; }); const pB = new Promise(r => { resB = r; }); Array.fromAsync([pA, pB], async (x, i) => x + ':' + i).then(a => console.log(a.join('|'))); resB('second'); resA('first');",
        );
        assert_eq!(out, "first:0|second:1");

        let out = run_js(
            "let rej; const p = new Promise((_, r) => { rej = r; }); Array.fromAsync([p], x => x).catch(e => console.log('in:' + e)); rej('boom');",
        );
        assert_eq!(out, "in:boom");

        let out = run_js(
            "Array.fromAsync([1], async () => { throw 'async-err'; }).catch(e => console.log('map:' + e));",
        );
        assert_eq!(out, "map:async-err");

        let out = run_js(
            "Array.fromAsync([1], () => { throw 'sync-err'; }).catch(e => console.log('sync:' + e));",
        );
        assert_eq!(out, "sync:sync-err");

        let out = run_js_with_gc(
            "Array.fromAsync([1, 2, 3], x => { for (let i = 0; i < 64; i++) { const junk = { a: i }; } return x * 10; }).then(r => console.log(r.join(',')));",
        );
        assert_eq!(out, "10,20,30");

        let out = run_js_with_gc(
            "const mk = v => ({ get then() { for (let i = 0; i < 64; i++) { const junk = { i }; } return resolve => { for (let i = 0; i < 64; i++) { const junk = { i }; } resolve(v); }; } }); Array.fromAsync([mk(1), mk(2)], x => mk(x + 10)).then(r => console.log(r.join(',')));",
        );
        assert_eq!(out, "11,12");

        let out = run_js(
            "Array.fromAsync({ length: 2, 0: 'a', 1: Promise.resolve('b') }).then(a => console.log(a.join(',')));",
        );
        assert_eq!(out, "a,b");

        let out = run_js(
            "Array.fromAsync({ async *[Symbol.asyncIterator]() { yield 1; yield 2; } }).then(a => console.log(a.join(',')));",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "function C() { this.made = true; } Array.fromAsync.call(C, [1]).then(a => console.log(a.made + ':' + a.length + ':' + a[0]));",
        );
        assert_eq!(out, "true:1:1");

        let out = run_js(
            "const log = []; const it = { [Symbol.asyncIterator]() { return { next() { return Promise.resolve({ value: 1, done: false }); }, return() { log.push('close'); return Promise.resolve({}); } }; } }; Array.fromAsync(it, () => { throw 'm'; }).catch(e => console.log(e + ':' + log.join(',')));",
        );
        assert_eq!(out, "m:close");

        let out = run_js(
            "const raw = String.raw`a\\nb${42}`; ['hi'.isWellFormed(), 'hi'.toWellFormed(), 'a'.localeCompare('b'), 'abcdef'.substr(2, 3), raw, (123.456).toPrecision(4), (123).toExponential(2), true.toString()].join('|');",
        );
        assert_eq!(out, "true|hi|-1|cde|a\\nb42|123.5|1.23e+2|true");

        let out = run_js("'e\\u0301'.normalize() === '\\u00e9';");
        assert_eq!(out, "true");

        let out = run_js("'\\u00e9'.normalize('NFD') === 'e\\u0301';");
        assert_eq!(out, "true");

        let out = run_js("'\\ufb01'.normalize('NFKC');");
        assert_eq!(out, "fi");

        let out = run_js("'\\u212b'.normalize('NFKD') === 'A\\u030a';");
        assert_eq!(out, "true");

        let out = run_js_with_gc(
            "String.prototype.normalize.call({ toString() { return 'x'.repeat(32); } }, { toString() { for (let i = 0; i < 64; i++) { const junk = 'y'.repeat(32) + i; } return 'NFC'; } });",
        );
        assert_eq!(out, "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx");

        let out = run_js_with_gc(
            "String.prototype.normalize.call({ toString() { return 'e\\u0301'.repeat(16); } }, { toString() { for (let i = 0; i < 64; i++) { const junk = 'z'.repeat(32) + i; } return 'NFC'; } }) === '\\u00e9'.repeat(16);",
        );
        assert_eq!(out, "true");

        let out = run_js("(9.99).toPrecision(2);");
        assert_eq!(out, "10");

        let out = run_js("(99.9).toPrecision(2);");
        assert_eq!(out, "1.0e+2");

        let out = run_js("(0.000000999).toPrecision(2);");
        assert_eq!(out, "0.0000010");

        let out = run_js("(-9.99).toPrecision(2);");
        assert_eq!(out, "-10");

        let out = run_js("(5).toPrecision(1);");
        assert_eq!(out, "5");

        let out = run_js(
            "const m = Map.groupBy([1, 2, 3, 4], x => x % 2); const v1 = m.getOrInsert(9, 'def'); const v2 = m.getOrInsertComputed(10, k => k * 3); [m.get(0).join(','), v1, v2].join('|');",
        );
        assert_eq!(out, "2,4|def|30");

        let out = run_js(
            "const m = new Map(); const k = m.getOrInsertComputed(-0, k => Object.is(k, -0)); [k, Object.is([...m.keys()][0], -0), m.getOrInsert(-0, 1)].join();",
        );
        assert_eq!(out, "false,false,false");

        let out = run_js(
            "const w = new WeakMap(); const k = {}; [w.getOrInsert(k, 1), w.getOrInsert(k, 2), w.get(k)].join();",
        );
        assert_eq!(out, "1,1,1");

        let out = run_js(
            "const w = new WeakMap(); const k = {}; [w.getOrInsertComputed(k, () => { w.set(k, 'inner'); return 'outer'; }), w.get(k), w.getOrInsertComputed(k, () => 'unused')].join();",
        );
        assert_eq!(out, "outer,outer,outer");

        let out = run_js_err_name("new WeakMap().getOrInsert(1, 1);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("new WeakMap().getOrInsertComputed({}, 1);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("WeakMap.prototype.getOrInsert.call(new Map(), {}, 1);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const a = new Set([1, 2, 3]); const b = new Set([2, 3, 4]); [[...a.union(b)].join(','), [...a.intersection(b)].join(','), [...a.difference(b)].join(','), [...a.symmetricDifference(b)].join(','), new Set([1, 2]).isSubsetOf(a), a.isSupersetOf(new Set([2, 3])), a.isDisjointFrom(new Set([5, 6]))].join('|');",
        );
        assert_eq!(out, "1,2,3,4|2,3|1|1,4|true|true|true");

        let out = run_js("[...new Set([1, 2]).intersection(new Set([2, 1, 3]))].join(',');");
        assert_eq!(out, "1,2");

        let out = run_js("[...new Set([1, 2, 3]).intersection(new Set([3, 1]))].join(',');");
        assert_eq!(out, "3,1");

        let out = run_js(
            "[...new Set([1, 2]).intersection({ size: 3, has(v) { return v === 1 || v === 2; }, keys() { return [2, 1, 3][Symbol.iterator](); } })].join(',');",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "new Set([1, 2]).isDisjointFrom({ size: 3, has(v) { return v === 2; }, keys() { throw new Error('keys'); } });",
        );
        assert_eq!(out, "false");

        let out = run_js(
            "new Set([1, 2, 3]).isDisjointFrom({ size: 1, has() { throw new Error('has'); }, keys() { return [4][Symbol.iterator](); } });",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "new Set([1]).isSupersetOf({ size: 2, has() { return true; }, keys() { throw new Error('keys'); } });",
        );
        assert_eq!(out, "false");

        let out = run_js(
            "const s = new Set([1, 3]); s.isDisjointFrom({ size: 2, has(v) { if (v === 1) { s.clear(); s.add(2); } return v === 2; }, keys() { throw new Error('keys'); } });",
        );
        assert_eq!(out, "false");

        let out = run_js(
            "const s = new Set([1]); [...s.intersection({ size: 1, has(v) { s.delete(v); return true; }, keys() { return [1][Symbol.iterator](); } })].join(',');",
        );
        assert_eq!(out, "1");

        let out = run_js_with_gc(
            "[...new Set([1, 2]).intersection({ size: 2, has(v) { for (let i = 0; i < 64; i++) { const junk = { i }; } return v === 1; }, keys() { return [1][Symbol.iterator](); } })].join(',');",
        );
        assert_eq!(out, "1");

        let out = run_js_with_gc(
            "[...new Set([1, 2, 3]).intersection({ size: 2, has() { return true; }, keys() { let i = 0; const items = [3, 1]; return { next() { for (let j = 0; j < 64; j++) { const junk = { j }; } return i < items.length ? { value: items[i++], done: false } : { value: undefined, done: true }; } }; } })].join(',');",
        );
        assert_eq!(out, "3,1");

        let out = run_js_with_gc(
            "let caught = ''; try { new Set([1]).intersection({ size: 1, has() { for (let i = 0; i < 64; i++) { const junk = { i }; } throw new Error('stop'); }, keys() { return [1][Symbol.iterator](); } }); } catch (e) { caught = e.name; } caught;",
        );
        assert_eq!(out, "Error");

        let out = run_js_err_name("new Set([1]).union({ size: undefined, has() {}, keys() {} });");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("new Set([1]).difference({ size: 1, keys() {} });");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("new Set([1]).isSubsetOf([1]);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "new Set([1]).isSubsetOf({ size: 1, has: v => v === 1, keys() { throw new Error('keys'); } });",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "[...new Set([1, 2]).difference({ size: 2, has: v => v === 1, keys() { throw new Error('keys'); } })].join(',');",
        );
        assert_eq!(out, "2");

        let out = run_js("const s = new Set(Array(32).keys()); s.difference(s).size");
        assert_eq!(out, "0");

        let out = run_js(
            "[...new Set(Array(64).keys()).difference({ size: 64, has: v => v % 31 !== 0, keys() {} })].join()",
        );
        assert_eq!(out, "0,31,62");

        let out = run_js(
            "[...new Set([1, 2, 3]).symmetricDifference({ size: 1, has() {}, keys: () => [-0, 4, 4][Symbol.iterator]() })].map(v => Object.is(v, -0) ? '-0' : v).join(',');",
        );
        assert_eq!(out, "1,2,3,0,4");

        let out = run_js(
            "[...new Set([1]).union({ size: 1, has() {}, keys: () => [-0][Symbol.iterator]() })].map(v => Object.is(v, -0) ? '-0' : v).join(',');",
        );
        assert_eq!(out, "1,0");

        let out = run_js(
            "let n = 0; new Set([1, 2]).isSupersetOf({ size: 0, has() {}, keys() { return { next() { return { value: 3, done: false }; }, return() { n++; return {}; } }; } }) + ',' + n;",
        );
        assert_eq!(out, "false,1");

        let out = run_js(
            "const s = new Set(['a', 'b']); [...s.difference({ size: 1, get has() { s.add('q'); return () => {}; }, keys: () => ['b'][Symbol.iterator]() })].join(',');",
        );
        assert_eq!(out, "a,q");

        let out = run_js(
            "const e = new URIError('bad', { cause: 'root' }); [e.name, e.message, e.cause, Error.isError(e), Error.isError({})].join(',');",
        );
        assert_eq!(out, "URIError,bad,root,true,false");

        let out = run_js("String(new Error('boom'));");
        assert_eq!(out, "Error: boom");

        let out = run_js("new Error('boom').toString();");
        assert_eq!(out, "Error: boom");

        let out = run_js("new TypeError().toString();");
        assert_eq!(out, "TypeError");

        let out = run_js("Object.prototype.toString.call(new Error('boom'));");
        assert_eq!(out, "[object Error]");

        let out = run_js("String(Symbol('x'));");
        assert_eq!(out, "Symbol(x)");

        let out = run_js("Object.prototype.toString.call(Object.create(Error.prototype));");
        assert_eq!(out, "[object Object]");

        let out = run_js("Object.prototype.toString.call(Object.create(new Error('boom')));");
        assert_eq!(out, "[object Object]");

        let out = run_js("Object.prototype.toString.call({ __is_error__: true });");
        assert_eq!(out, "[object Object]");

        let out = run_js("Object.prototype.toString.call(new AggregateError([], 'x'));");
        assert_eq!(out, "[object Error]");

        let out = run_js("Object.prototype.toString.call(new SuppressedError(1, 2));");
        assert_eq!(out, "[object Error]");

        let out = run_js("Object.prototype.toString.call(AggregateError);");
        assert_eq!(out, "[object Function]");

        let out = run_js("Object.prototype.toString.call(SuppressedError);");
        assert_eq!(out, "[object Function]");

        let run_err_gc = |to_str: &str| {
            run_js_with_gc(&format!(
                "function mk() {{ const a = [{{ toString() {{ a.length = 0; for (let i = 0; i < 64; i++) {{ const j = {{ i }}; }} {to_str} }} }}, {{ cause: 42 }}]; return a; }}\ntry {{ const e = Reflect.apply(Error, undefined, mk()); e.message + ':' + e.cause; }} catch (e) {{ e.name; }}"
            ))
        };

        let out = run_err_gc("return 'boom';");
        assert_eq!(out, "boom:42");

        let out = run_err_gc("throw new TypeError('bad');");
        assert_eq!(out, "TypeError");

        let run_err_cause_gc = |ret: &str| {
            run_js_with_gc(&format!(
                "const e = new Error('boom', {{ get cause() {{ for (let i = 0; i < 64; i++) {{ const j = {{ i }}; }} {ret} }} }}); e.message + ':' + e.cause;"
            ))
        };

        let out = run_err_cause_gc("return 99;");
        assert_eq!(out, "boom:99");

        let run_cyclic_err = |body: &str| run_js(&format!("const e = new Error(); {body}"));

        let out = run_cyclic_err("e.message = e; e.toString = () => 'safe'; [e].join();");
        assert_eq!(out, "safe");

        let out = run_cyclic_err("e.message = e; try { String(e); } catch (err) { err.name; }");
        assert_eq!(out, "RangeError");

        let out = run_cyclic_err("e.name = e; try { String(e); } catch (err) { err.name; }");
        assert_eq!(out, "RangeError");

        let out = run_cyclic_err("e.message = e; try { [e].join(); } catch (err) { err.name; }");
        assert_eq!(out, "RangeError");

        let out = run_cyclic_err("e.message = e; e;");
        assert_eq!(out, "Error: [object Error]");

        let out = run_js("const a = []; a[0] = a; a.join();");
        assert_eq!(out, "");

        let run_join_sep = |body: &str| {
            run_js(&format!(
                "const a = [1, 2]; a.join({{ toString() {{ {body} }} }});"
            ))
        };

        let out = run_join_sep("a.pop(); return ',';");
        assert_eq!(out, "1,");

        let out = run_join_sep("a.push(3); return ',';");
        assert_eq!(out, "1,2");

        let out = run_join_sep("a[1] = 9; return '|';");
        assert_eq!(out, "1|9");

        let out = run_js(
            "const enc = encodeURIComponent('a b&c=한'); const dec = decodeURIComponent(enc); const uri = encodeURI('https://ex.com/a b?x=1'); [enc, dec, decodeURI(uri)].join('|');",
        );
        assert_eq!(out, "a%20b%26c%3D%ED%95%9C|a b&c=한|https://ex.com/a b?x=1");

        let out = run_js("decodeURI(String.fromCharCode(0xd800)).charCodeAt(0)");
        assert_eq!(out, "55296");

        let out = run_js("decodeURIComponent('%2F' + String.fromCharCode(0xdc00)).charCodeAt(1)");
        assert_eq!(out, "56320");

        let out = run_js("decodeURI('%C3%A9%2F');");
        assert_eq!(out, "é%2F");

        let out = run_js("decodeURIComponent('%C3%A9%2F');");
        assert_eq!(out, "é/");

        let out =
            run_js("let err = ''; try { decodeURI('%C0%AF'); } catch (e) { err = e.name; } err;");
        assert_eq!(out, "URIError");

        let out = run_js(
            "function add(a, b) { return this.base + a + b; }\nconst bound = add.bind({ base: 100 }, 20); bound(5);",
        );
        assert_eq!(out, "125");

        let run_pair_bound = |expr: &str| {
            run_js(&format!(
                "function Pair(a, b) {{ this.a = a; this.b = b; }}\nconst B = Pair.bind({{ a: 99 }}, 7); {expr}"
            ))
        };

        let out = run_pair_bound("const inst = new B(3); [inst.a, inst.b].join('|');");
        assert_eq!(out, "7|3");

        let out = run_pair_bound("new B(3) instanceof Pair;");
        assert_eq!(out, "true");

        let out = run_pair_bound("new B(3) instanceof B;");
        assert_eq!(out, "true");

        let out = run_pair_bound("B.name;");
        assert_eq!(out, "bound Pair");

        let out = run_pair_bound("B.length;");
        assert_eq!(out, "1");

        let run_triple_bound = |expr: &str| {
            run_js(&format!(
                "function Triple(a, b, c) {{ this.sum = a + b + c; }}\nconst B = Triple.bind(null, 1).bind(null, 20); {expr}"
            ))
        };

        let out = run_triple_bound("new B(300).sum;");
        assert_eq!(out, "321");

        let out = run_triple_bound("new B(300) instanceof Triple;");
        assert_eq!(out, "true");

        let out = run_js("new (Function.prototype.bind.call(Date, null, 0))().getTime();");
        assert_eq!(out, "0");

        let out = run_js(
            "function F() {}\nObject.defineProperty(F, Symbol.hasInstance, { value: () => false }); const B = F.bind(null); new F() instanceof B;",
        );
        assert_eq!(out, "false");

        let out = run_js(
            "function F() {}\nlet recv = null; Object.defineProperty(F, Symbol.hasInstance, { value: function(v) { recv = this; return v === 42; } }); const B = F.bind(null).bind(null); [42 instanceof B, recv === F].join(',');",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "function F() {}\nF[Symbol.hasInstance] = () => false; const B = F.bind(null); Object.defineProperty(B, Symbol.hasInstance, { value: () => true }); ({}) instanceof B;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "const B = (function(a, b) {}).bind(null); delete B.length; Object.setPrototypeOf(B, { get length() { throw 42; } }); Function.prototype.bind.call(B, null).length;",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "const p = new Proxy(function() {}, { getOwnPropertyDescriptor() { return undefined; }, get(t, k) { if (k === 'length') throw 42; return Reflect.get(t, k); } }); Function.prototype.bind.call(p, null).length;",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "const p = new Proxy(function(a, b) {}, {}); Function.prototype.bind.call(p, null, 1).length;",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "const p = new Proxy(function() {}, { getOwnPropertyDescriptor() { return { value: 5, configurable: true }; }, get(t, k) { if (k === 'length') return 5; return Reflect.get(t, k); } }); Function.prototype.bind.call(p, null, 1).length;",
        );
        assert_eq!(out, "4");

        let err = run_js_err(
            "const p = new Proxy(function() {}, { getOwnPropertyDescriptor() { return 123; } }); Function.prototype.bind.call(p, null);",
        );
        assert_eq!(err, "TypeError");

        let out = run_js_with_gc(
            "function makeArgs() { return [{ tag: 'this-' + 'ok' }, { tag: 'arg-' + 'ok' }]; }\nconst input = makeArgs(); const p = new Proxy(function(a) { return this.tag + '|' + a.tag; }, { get(t, k) { if (k === 'length') { input.length = 0; for (let i = 0; i < 64; i++) { const junk = { tag: 'junk-' + i }; } } return Reflect.get(t, k); } }); Reflect.apply(Function.prototype.bind, p, input)();",
        );
        assert_eq!(out, "this-ok|arg-ok");

        let out = run_js_with_gc(
            "function makeArgs() { return [{ tag: 'this-' + 'err' }, { tag: 'arg-' + 'err' }]; }\nconst input = makeArgs(); const p = new Proxy(function() {}, { get(t, k) { if (k === 'name') { input.length = 0; for (let i = 0; i < 64; i++) { const junk = { i }; } throw new Error('stop'); } return Reflect.get(t, k); } }); let caught = ''; try { Reflect.apply(Function.prototype.bind, p, input); } catch (e) { caught = e.name; } caught;",
        );
        assert_eq!(out, "Error");

        let out = run_js("Object.keys((function(a) {}).bind(null)).join(',');");
        assert_eq!(out, "");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor((function f(a) {}).bind(null), 'length'); [d.value, d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "1,false,false,true");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor((function f(a) {}).bind(null), 'name'); [d.value, d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "bound f,false,false,true");

        let out = run_js(
            "const raw = JSON.rawJSON('12345678901234567890'); const s = JSON.stringify({ big: raw, skip: 1, keep: 2 }, ['big', 'keep']); const parsed = JSON.parse('{\"a\":1,\"b\":2}', (k, v) => typeof v === 'number' ? v * 10 : v); [JSON.isRawJSON(raw), s, parsed.a, parsed.b].join('|');",
        );
        assert_eq!(out, "true|{\"big\":12345678901234567890,\"keep\":2}|10|20");

        let out = run_js(
            "JSON.stringify([1, 2], function(k, v) { if (k === '0') this.pop(); return v; });",
        );
        assert_eq!(out, "[1,null]");

        let out = run_js(
            "let caught = null; try { JSON.stringify({ get toJSON() { throw 42; } }, []); } catch (e) { caught = e; } caught;",
        );
        assert_eq!(out, "42");

        let out = run_js("JSON.parse('9007199254740993', (k, v, ctx) => ctx.source);");
        assert_eq!(out, "9007199254740993");

        let out = run_js(r#"JSON.parse('"\\u0061"', (k, v, ctx) => ctx.source);"#);
        assert_eq!(out, r#""\u0061""#);

        let out = run_js(
            "const seen = []; JSON.parse('{\"a\":1,\"b\":2}', function(k, v, ctx) { if (k === 'a') this.b = 99; seen.push(k + ':' + ('source' in ctx) + ':' + ctx.source); return v; }); seen.join('|');",
        );
        assert_eq!(out, "a:true:1|b:false:undefined|:false:undefined");

        let out = run_js_with_gc(
            "const seen = []; JSON.parse('{\"a\":0,\"b\":\"abcdefghijklmnopq\"}', function(k, v, ctx) { if (k === 'a') { this.b = 'replacement'; for (let i = 0; i < 64; i++) { const junk = 'z'.repeat(24) + i; } } seen.push(k + ':' + ('source' in ctx) + ':' + v); return v; }); seen.join('|');",
        );
        assert_eq!(out, "a:true:0|b:false:replacement|:false:[object Object]");

        let out = run_js_with_gc(
            "let caught = ''; try { JSON.parse('{\"a\":0,\"b\":\"abcdefghijklmnopq\"}', function(k, v) { if (k === 'a') { this.b = 'replacement'; for (let i = 0; i < 64; i++) { const junk = 'z'.repeat(24) + i; } throw new Error('stop'); } return v; }); } catch (e) { caught = e.name; } caught;",
        );
        assert_eq!(out, "Error");
    }

    #[test]
    fn json_reviver_and_proxies() {
        let out = run_js(
            "JSON.stringify(JSON.parse('[1, 2]', function (k, v) { if (k === '0') Object.defineProperty(this, '1', { configurable: false }); return v === 2 ? 22 : v; }));",
        );
        assert_eq!(out, "[1,2]");

        let out = run_js_err_name(
            "JSON.parse('[0, [1]]', function (k, v) { if (k === '0') this[1] = new Proxy([], { get(t, p) { if (p === 'length') throw new SyntaxError(); return t[p]; } }); return v; });",
        );
        assert_eq!(out, "SyntaxError");

        let out = run_js(
            "JSON.stringify(JSON.parse('{\"a\": 1, \"b\": 2}', function (k, v) { return k === 'a' ? undefined : v; }));",
        );
        assert_eq!(out, "{\"b\":2}");

        let out = run_js("JSON.stringify(new Proxy([0, 1], {}));");
        assert_eq!(out, "[0,1]");

        let out = run_js("JSON.stringify({ a: 1, b: 2 }, new Proxy(['b'], {}));");
        assert_eq!(out, "{\"b\":2}");

        let out = run_js(
            "JSON.stringify(new Proxy(Object.defineProperty({ a: 1 }, 'h', { value: 2 }), {}));",
        );
        assert_eq!(out, "{\"a\":1}");
    }

    #[test]
    fn json_raw_json_objects() {
        let out = run_js("JSON.stringify({ a: JSON.rawJSON('42') });");
        assert_eq!(out, "{\"a\":42}");

        let out = run_js("JSON.stringify({ a: { __is_raw_json__: true, rawJSON: '42' } });");
        assert_eq!(out, "{\"a\":{\"__is_raw_json__\":true,\"rawJSON\":\"42\"}}");

        let out = run_js(
            "JSON.stringify({ u: JSON.parse('{\"__is_raw_json__\":true,\"rawJSON\":\"1,2\"}') });",
        );
        assert_eq!(
            out,
            "{\"u\":{\"__is_raw_json__\":true,\"rawJSON\":\"1,2\"}}"
        );

        let out = run_js("JSON.isRawJSON({ __is_raw_json__: true, rawJSON: '1' });");
        assert_eq!(out, "false");

        let out = run_js("JSON.isRawJSON(Object.create(JSON.rawJSON('1')));");
        assert_eq!(out, "false");

        let out = run_js("JSON.stringify({ c: Object.create(JSON.rawJSON('1')) });");
        assert_eq!(out, "{\"c\":{}}");

        let out = run_js("Reflect.ownKeys(JSON.rawJSON('1')).join();");
        assert_eq!(out, "rawJSON");
    }

    #[test]
    fn json_stringify_map_and_set_properties() {
        let out = run_js("JSON.stringify(new Map([[1, 2]]));");
        assert_eq!(out, "{}");

        let out = run_js("JSON.stringify(Object.assign(new Set([1]), { y: 2 }));");
        assert_eq!(out, "{\"y\":2}");

        let out = run_js("class M extends Map { x = 1; } JSON.stringify(new M());");
        assert_eq!(out, "{\"x\":1}");

        let out =
            run_js("JSON.stringify({ m: Object.assign(new Map(), { y: 2, z: 3 }) }, ['m', 'y']);");
        assert_eq!(out, "{\"m\":{\"y\":2}}");

        let out = run_js(
            "JSON.stringify(Object.assign(new Map(), { y: 2 }), (k, v) => k === 'y' ? 9 : v);",
        );
        assert_eq!(out, "{\"y\":9}");

        let out = run_js("JSON.stringify(Object.assign(new Map(), { q: 1 }), null, 2);");
        assert_eq!(out, "{\n  \"q\": 1\n}");

        let out = run_js(
            "const s = new Set(); Object.defineProperty(s, 'g', { get() { return 7; }, enumerable: true }); JSON.stringify(s);",
        );
        assert_eq!(out, "{\"g\":7}");

        let out = run_js_err_name("const m = new Map(); m.self = m; JSON.stringify(m);");
        assert_eq!(out, "TypeError");

        let out = run_js("const m = new Map(); m.toJSON = () => 5; JSON.stringify(m);");
        assert_eq!(out, "5");
    }

    #[test]
    fn json_unicode_escapes() {
        let result = run_js(r"JSON.stringify('😀'.charAt(0))");
        assert_eq!(result, r#""\ud83d""#);

        let result =
            run_js(r"JSON.parse(JSON.stringify({'\ud800':'\udc00'}))['\ud800'] === '\udc00'");
        assert_eq!(result, "true");

        let result = run_js(r"JSON.stringify({'\ud800':1,'\udc00':2}, ['\udc00'])");
        assert_eq!(result, r#"{"\udc00":2}"#);

        let result = run_js(r#"JSON.parse('"\ud800"', (k,v,c) => c.source.charCodeAt(1))"#);
        assert_eq!(result, "55296");

        let result = run_js("JSON.parse('\"\\\\uD83D\\\\uDE00\"') === '😀'");
        assert_eq!(result, "true");

        let result = run_js("JSON.parse('{\"\\\\uD800\\\\uDC00\":1}')['𐀀']");
        assert_eq!(result, "1");

        let result = run_js("JSON.parse('\"\\\\uD800\\\\u0041\"').endsWith('A')");
        assert_eq!(result, "true");

        let result = run_js_err_name("JSON.parse('\"\\\\uD800\\\\u+001\"')");
        assert_eq!(result, "SyntaxError");
    }

    #[test]
    fn native_error_constructors_and_prototypes() {
        let desc = |target: &str, key: &str| {
            run_js(&format!(
                "const d = Object.getOwnPropertyDescriptor({target}, '{key}'); [d.writable, d.enumerable, d.configurable].join();"
            ))
        };

        let out = run_js("RangeError.prototype !== Error.prototype;");
        assert_eq!(out, "true");

        let out = run_js("Object.getPrototypeOf(RangeError.prototype) === Error.prototype;");
        assert_eq!(out, "true");

        let out = run_js("Object.getPrototypeOf(EvalError) === Error;");
        assert_eq!(out, "true");

        let out = run_js("Error.prototype.constructor === Error;");
        assert_eq!(out, "true");

        let out = run_js("ReferenceError.prototype.constructor === ReferenceError;");
        assert_eq!(out, "true");

        let out = run_js("ReferenceError.prototype.name;");
        assert_eq!(out, "ReferenceError");

        let out = run_js("ReferenceError.prototype.message === '';");
        assert_eq!(out, "true");

        let out = run_js("Error.isError(TypeError.prototype);");
        assert_eq!(out, "false");

        let out = run_js("Error.isError(Object.create(RangeError.prototype));");
        assert_eq!(out, "false");

        let out = run_js("class E extends SyntaxError {}\nError.isError(new E());");
        assert_eq!(out, "true");

        let out = run_js(
            "[Error.length, SyntaxError.length, AggregateError.length, SuppressedError.length].join();",
        );
        assert_eq!(out, "1,1,2,3");

        let out = run_js("URIError.name;");
        assert_eq!(out, "URIError");

        assert_eq!(desc("TypeError", "prototype"), "false,false,false");

        assert_eq!(desc("TypeError", "length"), "false,false,true");

        assert_eq!(desc("TypeError.prototype", "message"), "true,false,true");

        assert_eq!(desc("Error.prototype", "toString"), "true,false,true");

        assert_eq!(desc("globalThis", "TypeError"), "true,false,true");

        let out = run_js("new TypeError('x').constructor === TypeError;");
        assert_eq!(out, "true");

        let out = run_js("Object.getPrototypeOf(SyntaxError('x')) === SyntaxError.prototype;");
        assert_eq!(out, "true");

        let out = run_js(
            "const e = new RangeError('m'); [Object.keys(e).length, e.hasOwnProperty('name'), e.hasOwnProperty('message')].join();",
        );
        assert_eq!(out, "0,false,true");

        let out = run_js("new TypeError().hasOwnProperty('message');");
        assert_eq!(out, "false");

        let out = run_js(
            "const e = new EvalError('m', { cause: 1 }); [e.cause, Object.keys(e).length].join();",
        );
        assert_eq!(out, "1,0");

        let out = run_js(
            "class E extends TypeError {}\nconst e = new E('x'); [Object.getPrototypeOf(e) === E.prototype, e instanceof TypeError, e.name].join();",
        );
        assert_eq!(out, "true,true,TypeError");
    }

    #[test]
    fn error_stack_accessor() {
        let out = run_js(
            "const e = new RangeError('m'); [typeof e.stack, e.hasOwnProperty('stack')].join();",
        );
        assert_eq!(out, "string,false");

        let out = run_js("Object.getOwnPropertyDescriptor(Error.prototype, 'stack').get.call({});");
        assert_eq!(out, "undefined");

        let out = run_js(
            "const e = new Error(); e.stack = 's'; [e.stack, Object.keys(e).join()].join();",
        );
        assert_eq!(out, "s,stack");

        let out = run_error_name("Error.prototype.stack = 's';");
        assert_eq!(out, "TypeError");

        let out = run_error_name(
            "Object.getOwnPropertyDescriptor(Error.prototype, 'stack').set.call(new Error(), 1);",
        );
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn native_errors_thrown_by_engine() {
        let out = run_js(
            "try { null.x; } catch (e) { Object.getPrototypeOf(e) === TypeError.prototype; }",
        );
        assert_eq!(out, "true");

        let out = run_js("try { null.x; } catch (e) { e.constructor.name; }");
        assert_eq!(out, "TypeError");

        let out = run_js("try { decodeURI('%'); } catch (e) { e.constructor === URIError; }");
        assert_eq!(out, "true");

        let out = run_js("try { undefinedBinding; } catch (e) { e instanceof ReferenceError; }");
        assert_eq!(out, "true");

        let out = run_js("try { null.x; } catch (e) { Object.keys(e).length; }");
        assert_eq!(out, "0");

        let out = run_js("try { null.x; } catch (e) { typeof e.stack; }");
        assert_eq!(out, "string");

        let out =
            run_js("Promise.any([]).catch((e) => console.log(e.constructor === AggregateError));");
        assert_eq!(out, "true");

        let out = run_js(
            "const log = []; new AggregateError({ [Symbol.iterator]() { log.push('errors'); return [][Symbol.iterator](); } }, { toString() { log.push('message'); return ''; } }); log.join();",
        );
        assert_eq!(out, "message,errors");

        let out = run_js("console.log(new TypeError('boom'));");
        assert_eq!(out, "TypeError: boom");
    }

    /// Runs `scripts` one after another in one realm and returns the result of the last
    /// script, or the name of the error that the first failing script throws.
    fn run_scripts(scripts: &[&str]) -> String {
        let mut heap = Heap::new();
        let mut vm = Vm::new(compile_source("", "test.js").unwrap(), &mut heap);
        vm.run(&mut heap).unwrap();
        let mut out = String::new();
        for src in scripts {
            match sje_runtime::JsInvoker::eval_source(&mut vm, &mut heap, src) {
                Ok(val) => out = heap.value_to_string(val),
                Err(JsError::Runtime { kind, .. }) => return kind.to_owned(),
                Err(JsError::Thrown(val)) => {
                    let text = heap.value_to_string(val);
                    return text.split(':').next().unwrap_or_default().to_owned();
                }
            }
        }
        out
    }

    #[test]
    fn global_declarations() {
        assert_eq!(run_scripts(&["var x = 1;", "let x = 2;"]), "SyntaxError");

        assert_eq!(run_scripts(&["let x = 1;", "var x;"]), "SyntaxError");

        assert_eq!(
            run_scripts(&["let x = 1;", "function x() {}"]),
            "SyntaxError"
        );

        assert_eq!(run_scripts(&["eval('var x = 1');", "let x = 2; x"]), "2");

        assert_eq!(run_scripts(&["function NaN() {}"]), "TypeError");

        assert_eq!(
            run_scripts(&["Object.preventExtensions(globalThis);", "var x;"]),
            "TypeError"
        );

        assert_eq!(
            run_scripts(&["function f() { return x; }", "f(); let x = 1;"]),
            "ReferenceError"
        );

        assert_eq!(run_scripts(&["const x = 1;", "x = 2;"]), "TypeError");

        assert_eq!(
            run_scripts(&["let [...x] = [1, 2];", "var x;"]),
            "SyntaxError"
        );

        assert_eq!(
            run_js("var x; Object.getOwnPropertyDescriptor(globalThis, 'x').configurable"),
            "false"
        );

        assert_eq!(
            run_js("function f() {} Object.getOwnPropertyDescriptor(globalThis, 'f').configurable"),
            "false"
        );

        assert_eq!(run_js("var x; delete x"), "false");

        assert_eq!(run_js("eval('var x = 1'); delete x"), "true");
    }

    #[test]
    fn global_lexical_assignment_before_declaration() {
        let out =
            run_js("try { y = 5; } catch (e) { console.log(e.name); }\nlet y; console.log(y);");
        assert_eq!(out, "ReferenceError\nundefined");

        let out = run_js(
            "try { c = 5; } catch (e) { console.log(e.name); }\nconst c = 1; console.log(c);",
        );
        assert_eq!(out, "ReferenceError\n1");

        let out = run_js(
            "try { K = 5; } catch (e) { console.log(e.name); }\nclass K {} console.log(typeof K);",
        );
        assert_eq!(out, "ReferenceError\nfunction");

        let out = run_js(
            "function set() { l = 7; }\ntry { set(); } catch (e) { console.log(e.name); }\nlet l = 1; console.log(l);",
        );
        assert_eq!(out, "ReferenceError\n1");

        let out = run_js(
            "try { [a] = [1]; } catch (e) { console.log(e.name); }\nlet a = 2; console.log(a);",
        );
        assert_eq!(out, "ReferenceError\n2");

        let out = run_js("let a = 1; a = 2; a;");
        assert_eq!(out, "2");

        let out = run_js("const b = 1; try { b = 2; } catch (e) { console.log(e.name); }");
        assert_eq!(out, "TypeError");

        let out = run_js("let { p, q = 3 } = { p: 1 }; console.log(p, q);");
        assert_eq!(out, "1 3");
    }

    #[test]
    fn global_object_bindings() {
        fn strict_err(src: &str) -> String {
            run_js(&format!(
                "'use strict'; try {{ {src}; 'ok'; }} catch (e) {{ e.name; }}"
            ))
        }

        assert_eq!(run_js("globalThis.x = 1; x"), "1");

        assert_eq!(
            run_js("Object.defineProperty(globalThis, 'x', { get() { return 2; } }); x"),
            "2"
        );

        assert_eq!(run_js("let x = 1; String(globalThis.x)"), "undefined");

        assert_eq!(run_js("x = 1; globalThis.x"), "1");

        assert_eq!(run_js("NaN = 1; String(NaN)"), "NaN");

        assert_eq!(strict_err("NaN = 1"), "TypeError");

        assert_eq!(strict_err("undefined = 1"), "TypeError");

        assert_eq!(
            strict_err("Object.defineProperty(globalThis, 'x', { get() { return 1; } }); x = 2"),
            "TypeError"
        );

        assert_eq!(strict_err("notDeclared = 1"), "ReferenceError");

        assert_eq!(run_js_err("notDeclared = 1"), "ok");

        assert_eq!(
            run_js(
                "const d = Object.getOwnPropertyDescriptor(globalThis, 'NaN'); `${d.writable},${d.enumerable},${d.configurable}`"
            ),
            "false,false,false"
        );
    }

    #[test]
    fn global_function_rebinding() {
        let out = run_js("function g() { return 1; }\nvar g = function () { return 2; };\ng();");
        assert_eq!(out, "2");

        let out =
            run_js("function h() { return 1; }\nfor (var h of [function () { return 2; }]);\nh();");
        assert_eq!(out, "2");

        let out = run_js(
            "function f() { return 1; }\nconst a = f();\n(function () { globalThis.f = function () { return 2; }; })();\n[a, f(), globalThis.f()].join();",
        );
        assert_eq!(out, "1,2,2");

        let out = run_js("function m() { return 1; }\nthis.m = function () { return 2; };\nm();");
        assert_eq!(out, "2");

        let out =
            run_js("function h() { return 1; }\n(0, eval)('h = function () { return 2; }');\nh();");
        assert_eq!(out, "2");

        let out = run_js(
            "function k() { return 1; }\nObject.defineProperty(globalThis, 'k', { value: function () { return 2; } });\nk();",
        );
        assert_eq!(out, "2");

        let out = run_js(
            "function log(x) { return 'real:' + x; }\nfunction work() { return log('a'); }\nglobalThis.log = function (x) { return 'mock:' + x; };\nwork();",
        );
        assert_eq!(out, "mock:a");

        let out = run_js(
            "function r() { return 'r1'; }\nfunction s() { return r(); }\nvar r = function () { return 'r2'; };\ns();",
        );
        assert_eq!(out, "r2");

        let out = run_js("function g() { return 1; }\ng = function () { return 2; };\ng();");
        assert_eq!(out, "2");

        let out = run_js(
            "function f() { return 1; }\nfunction g() { globalThis.f = function () { return 2; }; }\n[f(g()), f()].join();",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "function f() { return 1; }\nfunction g() { globalThis.f = function () { return 2; }; }\nfunction w() { return f(g()); }\n[w(), w()].join();",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nvar old = fib;\nglobalThis.fib = function () { return 1; };\nold(5);",
        );
        assert_eq!(out, "2");

        let out = run_js(
            "function f(n) { if (n == 0) return 0; globalThis.f = function () { return 100; }; return f(n - 1); }\nf(3);",
        );
        assert_eq!(out, "100");

        let out = run_js("function add(a, b) { return a + b; }\nadd(1, 2) + ',' + add(3, 4);");
        assert_eq!(out, "3,7");

        let out = run_js(
            "function add(a, b) { return a + b; }\nfunction twice(x) { return add(x, x); }\ntwice(21);",
        );
        assert_eq!(out, "42");
    }

    #[test]
    fn eval_declarations() {
        assert_eq!(run_js("eval('let x = 1; eval(\"x\")')"), "1");

        assert_eq!(
            run_js("function f() { return eval('const x = 2; eval(\"x\")'); } f()"),
            "2"
        );

        assert_eq!(run_js("eval('let x = 1'); typeof x"), "undefined");

        assert_eq!(
            run_js("eval('let x = 1; function f() { return x; } f()')"),
            "1"
        );

        assert_eq!(run_js("eval('const x = 1; (() => x)()')"), "1");

        assert_eq!(
            run_js("eval('function f() { return x; } let x = 1; f()')"),
            "1"
        );

        assert_eq!(
            run_js_err("eval('function f() { return x; } f(); let x = 1;')"),
            "ReferenceError"
        );

        assert_eq!(
            run_js("(0, eval)('\"use strict\"; var x = 1'); typeof x"),
            "undefined"
        );

        assert_eq!(
            run_js("eval('\"use strict\"; function f() {}'); typeof f"),
            "undefined"
        );

        assert_eq!(
            run_js("function g() { eval('var x = 1'); return x; } g() + ',' + ('x' in globalThis)"),
            "1,false"
        );
    }

    /// Runs `src` with a small collection threshold and returns the output and the number of
    /// function prototypes that the VM keeps afterwards.
    fn run_js_gc_functions(src: &str) -> (String, usize) {
        let module = compile_source(src, "test.js").unwrap();
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        heap.set_gc_threshold(1000);
        vm.run(&mut heap).unwrap();
        let functions = vm.prepared().module().functions.len();
        (heap.captured_output().join("\n"), functions)
    }

    #[test]
    fn eval_code_release() {
        let (out, functions) = run_js_gc_functions(
            "var s = 0; for (let i = 0; i < 4000; i++) s += eval('1+1'); console.log(s);",
        );
        assert_eq!(out, "8000");
        assert!(functions < 500);

        let (out, functions) = run_js_gc_functions(
            "var e = eval, s = 0; for (let i = 0; i < 4000; i++) s += e('1+1'); console.log(s);",
        );
        assert_eq!(out, "8000");
        assert!(functions < 500);

        let (out, functions) = run_js_gc_functions(
            "var s = 0; for (let i = 0; i < 4000; i++) s += new Function('a', 'return a+1')(i); console.log(s);",
        );
        assert_eq!(out, "8002000");
        assert!(functions < 500);

        let (out, functions) = run_js_gc_functions(
            "var s = 0; for (let i = 0; i < 2000; i++) s += eval('(function(){})();(function(){})();1+1'); console.log(s);",
        );
        assert_eq!(out, "4000");
        assert!(functions < 500);
    }

    #[test]
    fn eval_code_reachable_functions() {
        let (out, _) = run_js_gc_functions(
            "var fs = []; for (let i = 0; i < 200; i++) fs.push(new Function('a', 'return a+' + i)); for (let i = 0; i < 4000; i++) ({a: [i]}); var ok = true; for (let k = 0; k < 200; k++) if (fs[k](1) !== 1 + k) ok = false; console.log(ok);",
        );
        assert_eq!(out, "true");

        let (out, _) = run_js_gc_functions(
            "var fs = []; for (let i = 0; i < 200; i++) fs.push(new Function('a', 'return a+' + i)); for (let i = 0; i < 4000; i++) ({a: [i]}); console.log(String(fs[7]));",
        );
        assert_eq!(out, "function anonymous(a\n) {\nreturn a+7\n}");

        let (out, _) = run_js_gc_functions(
            "var t = []; for (let i = 0; i < 3; i++) t.push(eval('(function(){ return ((s) => s)`x${1}y` })')()); for (let i = 0; i < 4000; i++) ({a: [i]}); console.log(t.map(x => x[0] + x[1]).join());",
        );
        assert_eq!(out, "xy,xy,xy");

        let (out, _) = run_js_gc_functions(
            "var f = eval('function g() { return h() } function h() { return 7 } g'); for (let i = 0; i < 4000; i++) eval('1'); console.log(f());",
        );
        assert_eq!(out, "7");
    }

    #[test]
    fn eval_code_release_after_tables_shrink() {
        let (out, _) = run_js_gc_functions(
            "var keep = [], s = 0; for (let i = 0; i < 3000; i++) { keep.push(new Function('x', i % 3 ? 'return x' : 'return x * ' + (i + 0.5))); if (keep.length > 50) keep.shift(); s += keep[keep.length - 1](1) > 0; } console.log(s);",
        );
        assert_eq!(out, "3000");

        let (out, _) = run_js_gc_functions(
            "var keep = [], s = 0; for (let i = 0; i < 3000; i++) { keep.push(eval(i % 3 ? '(x) => x' : '((t) => (x) => t`a${x}b`.length)((q) => q)')); if (keep.length > 50) keep.shift(); s += keep[keep.length - 1](1) > 0; } console.log(s);",
        );
        assert_eq!(out, "3000");
    }

    #[test]
    fn eval_code_reuse_between_reachable_functions() {
        let (out, functions) = run_js_gc_functions(
            "var keep = []; var s = 0; for (let i = 0; i < 3000; i++) { s += eval('(function(){ return 1 })()'); if (i % 100 === 0) keep.push(eval('(function(x){ return x + ' + i + ' })')); } var q = 0; for (let i = 0; i < keep.length; i++) q += keep[i](1) - 1 - i * 100; console.log(s + ',' + q + ',' + String(keep[3]));",
        );
        assert_eq!(out, "3000,0,function(x){ return x + 300 }");
        assert!(functions < 1000);
    }

    #[test]
    fn eval_local_bindings() {
        assert_eq!(
            run_js("function f() { var v = 5; return eval('v + 1'); } f()"),
            "6"
        );

        assert_eq!(run_js("function f(a) { return eval('a * 2'); } f(4)"), "8");

        assert_eq!(
            run_js("function f() { var x = 1; eval('x = 2'); return x; } f()"),
            "2"
        );

        assert_eq!(
            run_js("function f() { let l = 5; return eval('l'); } f()"),
            "5"
        );

        assert_eq!(
            run_js_err("function f() { const c = 1; eval('c = 2'); } f()"),
            "TypeError"
        );

        assert_eq!(
            run_js("function f() { return eval('arguments.length'); } f(1, 2, 3)"),
            "3"
        );

        assert_eq!(
            run_js("var o = 5; function f() { return () => eval('o + 1'); } f()()"),
            "6"
        );

        assert_eq!(
            run_js("function f() { var l = 1; return eval('eval(\\'l\\')'); } f()"),
            "1"
        );

        assert_eq!(
            run_js("function f(i) { return (0, eval)('typeof i'); } f(1)"),
            "undefined"
        );

        assert_eq!(run_js("var g = 10; eval('g + 1')"), "11");

        assert_eq!(run_js("{ let b = 3; eval('b'); }"), "3");

        assert_eq!(
            run_js("(function f() { eval('f = 1'); return typeof f; })()"),
            "function"
        );

        assert_eq!(
            run_js_err("function f() { let x = eval('x'); return x; } f()"),
            "ReferenceError"
        );

        assert_eq!(
            run_js_err("function f() { eval('x = 2'); let x = 1; } f()"),
            "ReferenceError"
        );

        assert_eq!(
            run_js("function f() { let h = () => eval('w'); let w = 3; return h(); } f()"),
            "3"
        );
    }

    #[test]
    fn eval_function_variables() {
        assert_eq!(
            run_js("function f() { eval('var y = 3'); } f(); typeof y"),
            "undefined"
        );

        assert_eq!(
            run_js("function f() { eval('var y = 3'); return y; } f()"),
            "3"
        );

        assert_eq!(
            run_js("function f() { eval('function h() { return 7; }'); return h(); } f()"),
            "7"
        );

        assert_eq!(
            run_js("var a = 1; function f() { eval('var a = 2'); return a; } f() + ',' + a"),
            "2,1"
        );

        assert_eq!(
            run_js("function f(a) { eval('var a = 2'); return a; } f(1)"),
            "2"
        );

        assert_eq!(
            run_js("function f() { eval('var y = 1'); return () => y; } f()()"),
            "1"
        );

        assert_eq!(
            run_js("function f() { 'use strict'; eval('var y = 1'); return typeof y; } f()"),
            "undefined"
        );

        assert_eq!(
            run_js(
                "function f() { var v = 3; return eval('\"use strict\"; var v = 5; v') + ',' + v; } f()"
            ),
            "5,3"
        );

        assert_eq!(
            run_js(
                "function f() { eval('var h = function () { return this; }'); return h() === globalThis; } f()"
            ),
            "true"
        );

        assert_eq!(
            run_js("function f() { eval('{ function b() {} }'); return typeof b; } f()"),
            "function"
        );

        assert_eq!(
            run_js(
                "function f() { return eval(\"var y = 7; function g() { return eval('y'); } g()\"); } f()"
            ),
            "7"
        );

        assert_eq!(
            run_js(
                "function f() { var x = 1; return eval(\"function g() { eval('var x = 2'); return x; } g()\") + ',' + x; } f()"
            ),
            "2,1"
        );

        assert_eq!(
            run_js(
                "function f() { eval(\"var g = function () { 'use strict'; return this; }\"); with ({}) { return g() === undefined; } } f()"
            ),
            "true"
        );

        assert_eq!(
            run_js(
                "function f() { eval('var g = function () { return this.k; }'); with ({ g, k: 5 }) { return g(); } } f()"
            ),
            "5"
        );

        assert_eq!(
            run_js(
                "function f(a = 1, g = () => a) { eval('var a = 2'); return [a, g()].join(); } f()"
            ),
            "2,1"
        );

        assert_eq!(
            run_js("function f(a = 1) { eval('a = 3'); return a; } f()"),
            "3"
        );

        assert_eq!(
            run_js("function f(a = 1) { eval('var a = 2'); return eval('a'); } f()"),
            "2"
        );

        assert_eq!(
            run_js("function f(a = eval('var b = 1'), c = b) { return c; } f()"),
            "1"
        );

        assert_eq!(
            run_js("function f(a = eval('var b = 1'), c = () => b) { return c(); } f()"),
            "1"
        );

        assert_eq!(
            run_js("function f(a = eval('var b = 1')) { return b; } f()"),
            "1"
        );

        assert_eq!(
            run_js(
                "function f(a = eval('var b = 1'), c = b) { var b = 2; return [b, c].join(); } f()"
            ),
            "2,1"
        );

        assert_eq!(
            run_js("function f(a = 1, g = () => typeof b) { eval('var b = 1'); return g(); } f()"),
            "undefined"
        );
    }

    #[test]
    fn eval_module_exports() {
        let out = run_esm(
            "import { x, update } from './m.mjs'; update(); export default x;",
            &[(
                "m.mjs",
                "export let x = 1; export function update() { eval('x = 2'); return x; }",
            )],
        );
        assert_eq!(out, "2");

        let out = run_esm(
            "import { y, update } from './m.mjs'; update(); export default y;",
            &[(
                "m.mjs",
                "let x = 1; export { x as y }; export function update() { eval('eval(\\'x = 3\\')'); }",
            )],
        );
        assert_eq!(out, "3");
    }

    #[test]
    fn direct_eval_early_errors() {
        fn error_name(src: &str) -> String {
            run_js(&format!("try {{ {src} 'none'; }} catch (e) {{ e.name; }}"))
        }

        assert_eq!(
            error_name("function f(p = eval('var arguments')) {} f();"),
            "SyntaxError"
        );

        assert_eq!(
            error_name("function f(p = eval('var p')) {} f();"),
            "SyntaxError"
        );

        assert_eq!(
            error_name("function f() { let x; { eval('var x'); } } f();"),
            "SyntaxError"
        );

        assert_eq!(
            error_name("function f() { let x; eval('let x;'); } f();"),
            "none"
        );

        assert_eq!(
            error_name("try { null.x; } catch (e) { eval('var e'); }"),
            "none"
        );

        assert_eq!(
            error_name("(function () { 'use strict'; eval('var public;'); })();"),
            "SyntaxError"
        );

        assert_eq!(
            error_name("(function () { eval('var public;'); })();"),
            "none"
        );

        assert_eq!(
            error_name("class C { x = eval('arguments'); } new C();"),
            "SyntaxError"
        );

        assert_eq!(
            error_name("const e = eval; (function () { let x; e('var x'); })();"),
            "none"
        );

        let out =
            run_js("function f(a) { return eval('1 + 2'); } [f(1), eval(3), eval()].join(',');");
        assert_eq!(out, "3,3,");
    }

    fn run_esm_with_gc(
        entry_src: &str,
        modules: &[(&str, &str)],
        gc_threshold: Option<usize>,
    ) -> String {
        let compiled = sje_compiler::compile_module_source(entry_src, "entry.mjs").unwrap();
        let mut heap = Heap::new();
        if let Some(threshold) = gc_threshold {
            heap.set_gc_threshold(threshold);
        }
        heap.enable_output_capture();
        let mut vm = Vm::new(compiled, &mut heap);
        for &(spec, src) in modules {
            vm.register_virtual_module(spec, src);
        }
        let ns = vm.run_module(&mut heap, "entry.mjs").unwrap();
        if !heap.captured_output().is_empty() {
            heap.captured_output().join("\n")
        } else {
            let def_key = heap.intern("default");
            let val = heap.get_object_prop(ns, def_key);
            heap.value_to_string(val)
        }
    }

    fn run_esm(entry_src: &str, modules: &[(&str, &str)]) -> String {
        run_esm_with_gc(entry_src, modules, None)
    }

    fn loaded_entry(src: &str, loader: impl ModuleLoader + 'static) -> (Vm, Heap) {
        let entry = sje_compiler::compile_module_source(src, "app/main.js").unwrap();
        let mut heap = Heap::new();
        heap.set_gc_threshold(1);
        let vm = Vm::with_module_loader(entry, &mut heap, loader);
        (vm, heap)
    }

    fn run_loaded(src: &str, loader: impl ModuleLoader + 'static) -> JsResult<String> {
        let (mut vm, mut heap) = loaded_entry(src, loader);
        let ns = vm.run_module(&mut heap, "app/main.js")?;
        let key = heap.intern("default");
        let value = heap.get_object_prop(ns, key);
        Ok(heap.value_to_string(value))
    }

    #[test]
    fn this_binding() {
        let out = run_js("function f() { return this; }\nf() === globalThis;");
        assert_eq!(out, "true");

        let out = run_js("function f() { return this; }\nf.call(null) === globalThis;");
        assert_eq!(out, "true");

        let out = run_js("Function('return this')() === globalThis;");
        assert_eq!(out, "true");

        let out = run_js("function f() { return () => this; }\nf()() === globalThis;");
        assert_eq!(out, "true");

        let out = run_js(
            "function* g() { yield this; yield this; }\nconst it = g();\n[it.next().value === globalThis, it.next().value === globalThis].join();",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "const o = { f() { return this; } };\nconst f = o.f;\n[o.f() === o, f() === globalThis].join();",
        );
        assert_eq!(out, "true,true");

        let out = run_js("const o = { m() { return eval('this'); } };\no.m() === o;");
        assert_eq!(out, "true");

        let out = run_js("function f() { return eval('this'); }\nf() === globalThis;");
        assert_eq!(out, "true");

        let out = run_js("function f() { 'use strict'; return eval('this'); }\nf() === undefined;");
        assert_eq!(out, "true");

        let out = run_js("function f() { 'use strict'; return this; }\ntypeof f();");
        assert_eq!(out, "undefined");

        let out = run_js(
            "function f() { return this; }\nconst n = f.call(1);\n[typeof n, n instanceof Number, n + 1].join();",
        );
        assert_eq!(out, "object,true,2");

        let out = run_js(
            "function f() { return this; }\nconst s = f.call('ab');\n[typeof s, s.length, s[1]].join();",
        );
        assert_eq!(out, "object,2,b");

        let out = run_js(
            "function f() { return typeof this; }\n[f.call(true), f.call(Symbol()), f.call(1n)].join();",
        );
        assert_eq!(out, "object,object,object");

        let out = run_js("function f() { 'use strict'; return this; }\ntypeof f.call(1);");
        assert_eq!(out, "number");

        let out = run_js("Function('\"use strict\"; return this')() === undefined;");
        assert_eq!(out, "true");

        let out = run_js("'use strict';\nfunction f() { return this; }\nf() === undefined;");
        assert_eq!(out, "true");

        let out = run_js(
            "function f() { 'use strict'; return function () { return this; }; }\nf()() === undefined;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "class C { static m() { return function () { return this; }; } }\nC.m()() === undefined;",
        );
        assert_eq!(out, "true");
    }

    #[test]
    fn builtin_function_constructors() {
        let out = run_js(
            "const f = async () => 1; [f.constructor.name, f.constructor === Function, f[Symbol.toStringTag]].join()",
        );
        assert_eq!(out, "AsyncFunction,false,AsyncFunction");

        let out = run_js("Object.prototype.toString.call(function*(){})");
        assert_eq!(out, "[object GeneratorFunction]");

        let out = run_js("Object.prototype.toString.call({async *m(){}}.m)");
        assert_eq!(out, "[object AsyncGeneratorFunction]");

        let out = run_js("const G = (function*(){}).constructor; new G('yield 42')().next().value");
        assert_eq!(out, "42");

        let out = run_js(
            "const f = async function(){}; Object.getPrototypeOf(f) === f.constructor.prototype",
        );
        assert_eq!(out, "true");

        let out = run_js("try { new Math.max(); } catch (e) { e instanceof TypeError; }");
        assert_eq!(out, "true");

        let out = run_js("try { new Date.prototype.getYear(); } catch (e) { e.name; }");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "try { Reflect.construct(function() {}, [], Array.prototype.map); } catch (e) { e.name; }",
        );
        assert_eq!(out, "TypeError");

        let out = run_js("typeof Reflect.construct(function() {}, [], Boolean);");
        assert_eq!(out, "object");

        let out =
            run_js("[new Error('x').message, new Uint8Array(2).length, new Map().size].join();");
        assert_eq!(out, "x,2,0");

        let out = run_js("[Array.length, Array.name, Date.length, Map.name, Proxy.length].join();");
        assert_eq!(out, "1,Array,7,Map,2");

        let out = run_js("Reflect.ownKeys(Map).map(String).join();");
        assert_eq!(out, "length,name,prototype,groupBy,Symbol(Symbol.species)");

        let out = run_js("Object.getOwnPropertyNames(Proxy).join();");
        assert_eq!(out, "length,name,revocable");

        let out = run_js("let keys = []; for (const k in Date) keys.push(k); keys.length;");
        assert_eq!(out, "0");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Promise, 'prototype'); [d.writable, d.enumerable, d.configurable].join();",
        );
        assert_eq!(out, "false,false,false");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Set, 'name'); [d.writable, d.enumerable, d.configurable].join();",
        );
        assert_eq!(out, "false,false,true");

        let out = run_js(
            "[WeakMap.prototype.constructor === WeakMap, Object.getPrototypeOf(RegExp) === Function.prototype].join();",
        );
        assert_eq!(out, "true,true");

        let out = run_js("Function.prototype.toString.call(Array);");
        assert_eq!(out, "function Array() { [native code] }");

        let out = run_js_err("new Symbol()");
        assert_eq!(out, "TypeError");

        let out = run_js("typeof Reflect.construct(function() {}, [], Symbol);");
        assert_eq!(out, "object");

        let out = run_js("Object.getOwnPropertyNames(Promise.withResolvers().resolve).join();");
        assert_eq!(out, "length,name");
    }

    #[test]
    fn module_sources() {
        let mut modules = MemoryLoader::default();
        let src = "import {answer} from 'host'; export default answer();";
        let compiled = sje_compiler::compile_module_source(src, "app/lib.js").unwrap();
        let bytes = sje_compiler::encode_module(&compiled);
        let decoded = sje_compiler::decode_module(&bytes).unwrap();
        modules.insert("app/lib.js", ModuleSource::Compiled(Box::new(decoded)));
        modules.insert(
            "host",
            ModuleSource::Host(|heap| {
                let id =
                    heap.register_native_fn("answer", 0, |_, _, _, _| Ok(JsValue::from_i32(42)));
                Ok(vec![("answer".into(), JsValue::from_native_fn_id(id))])
            }),
        );
        let out = run_loaded("import n from './lib'; export default n;", modules).unwrap();
        assert_eq!(out, "42");

        let mut modules = MemoryLoader::default();
        modules.insert("app/data", ModuleSource::Source(r#"{"x":7}"#.into()));
        let src = "import data from './data' with { type: 'json' }; export default data.x;";
        let out = run_loaded(src, modules).unwrap();
        assert_eq!(out, "7");

        let mut modules = MemoryLoader::default();
        modules.insert("cfg", ModuleSource::Json(r#"{"x":8}"#.into()));
        let out = run_loaded("export default (await import('cfg')).default.x;", modules).unwrap();
        assert_eq!(out, "8");

        let mut modules = MemoryLoader::default();
        let src = "import {f} from '../main.js'; export default f();";
        modules.insert("app/lib/dep.mjs", ModuleSource::Source(src.into()));
        let src = "export function f() { return 9; } export {default} from './lib/dep';";
        let out = run_loaded(src, modules).unwrap();
        assert_eq!(out, "9");
    }

    #[test]
    fn module_cycles() {
        let src = "export function f() { return 9; } export {default} from './dep';";
        let dep = "import {f} from './main'; export default f();";

        let mut modules = MemoryLoader::default();
        modules.insert("app/dep.js", ModuleSource::Source(dep.into()));
        let out = run_loaded(src, modules).unwrap();
        assert_eq!(out, "9");

        let dep = "import {f} from './entry'; export default f();";
        let out = run_esm(src, &[("dep.js", dep)]);
        assert_eq!(out, "9");
    }

    #[test]
    fn module_identity() {
        use std::sync::{Arc, Mutex};

        #[derive(Default, Clone)]
        struct Loader(Arc<Mutex<Vec<String>>>);

        impl ModuleLoader for Loader {
            fn resolve(&self, spec: &str, from: Option<&str>) -> JsResult<String> {
                self.0
                    .lock()
                    .unwrap()
                    .push(format!("{} -> {spec}", from.unwrap_or("root")));
                let key = match (from, spec) {
                    (None, "app/main.js") => "mem:main",
                    (Some("mem:main"), "lib") => "mem:lib",
                    (Some("mem:lib"), "./data" | "alias") => "mem:data",
                    _ => return Err(JsError::type_error("Denied")),
                };
                Ok(key.into())
            }

            fn load(&self, key: &str) -> JsResult<ModuleSource> {
                self.0.lock().unwrap().push(key.to_owned());
                let src = match key {
                    "mem:lib" => {
                        "import * as ns from './data'; export async function check() { return ns === await import('alias') && ns.url; }"
                    }
                    "mem:data" => "export const url = import.meta.url;",
                    _ => return Err(JsError::error("Unexpected key")),
                };
                Ok(ModuleSource::Source(src.into()))
            }
        }

        let loader = Loader::default();
        let src = "import {check} from 'lib'; export default await check();";
        let out = run_loaded(src, loader.clone()).unwrap();
        assert_eq!(out, "mem:data");
        assert_eq!(
            *loader.0.lock().unwrap(),
            [
                "root -> app/main.js",
                "mem:main -> lib",
                "mem:lib",
                "mem:lib -> ./data",
                "mem:data",
                "mem:lib -> alias",
            ]
        );

        let err = run_loaded("import 'blocked';", Loader::default()).unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));

        let src = "export default await import('blocked').catch(e => e.name);";
        let out = run_loaded(src, Loader::default()).unwrap();
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn module_load_errors() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Default)]
        struct RetryLoader(AtomicBool);

        impl ModuleLoader for RetryLoader {
            fn resolve(&self, spec: &str, _: Option<&str>) -> JsResult<String> {
                Ok(spec.to_owned())
            }

            fn load(&self, key: &str) -> JsResult<ModuleSource> {
                let src = match key {
                    "outer" => "export {default} from 'inner';",
                    "inner" if self.0.swap(true, Ordering::Relaxed) => "export default 12;",
                    _ => return Err(JsError::type_error("Unavailable")),
                };
                Ok(ModuleSource::Source(src.into()))
            }
        }

        let src = "import value from 'outer'; export default value;";
        let (mut vm, mut heap) = loaded_entry(src, RetryLoader::default());
        let err = vm.run_module(&mut heap, "app/main.js").unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));

        let ns = vm.run_module(&mut heap, "app/main.js").unwrap();
        let key = heap.intern("default");
        assert_eq!(heap.get_object_prop(ns, key).as_i32(), Some(12));

        let src = "export default await import('outer').catch(e => e.name);";
        let out = run_loaded(src, RetryLoader::default()).unwrap();
        assert_eq!(out, "TypeError");

        let mut modules = MemoryLoader::default();
        modules.insert("bad", ModuleSource::Json("{".into()));
        let err = run_loaded("import 'bad';", modules).unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "SyntaxError",
                ..
            }
        ));
    }

    fn run_linked(src: &str, modules: &[(&str, &str)]) -> JsResult<String> {
        let mut loader = MemoryLoader::default();
        for &(key, source) in modules {
            loader.insert(key, ModuleSource::Source(source.into()));
        }
        run_loaded(src, loader)
    }

    fn is_syntax_error(result: JsResult<String>) -> bool {
        matches!(
            result,
            Err(JsError::Runtime {
                kind: "SyntaxError",
                ..
            })
        )
    }

    #[test]
    fn module_link_errors() {
        let dep = ("dep", "globalThis.ran = true; export const a = 1;");
        let result = run_linked("import { b } from 'dep';", &[dep]);
        assert!(is_syntax_error(result));

        let result = run_linked("export { b } from 'dep';", &[dep]);
        assert!(is_syntax_error(result));

        let result = run_linked("import d from 'dep';", &[dep]);
        assert!(is_syntax_error(result));

        let result = run_linked(
            "import { a } from 'star';",
            &[dep, ("star", "export * from 'dep';")],
        );
        assert_eq!(result.unwrap(), "undefined");

        let result = run_linked(
            "import { default as d } from 'star';",
            &[
                ("star", "export * from 'json';"),
                ("json", "export default 1;"),
            ],
        );
        assert!(is_syntax_error(result));

        let result = run_linked(
            "export { x } from 'cycle';",
            &[("cycle", "export { x } from 'app/main.js';")],
        );
        assert!(is_syntax_error(result));

        let modules = [
            ("star", "export * from 'a'; export * from 'b';"),
            ("a", "export const x = 1;"),
            ("b", "export const x = 2;"),
        ];
        let result = run_linked("import { x } from 'star';", &modules);
        assert!(is_syntax_error(result));

        let modules = [
            ("star", "export * from 'a'; export * from 'b';"),
            ("a", "export { x } from 'c';"),
            ("b", "export * from 'c';"),
            ("c", "export const x = 3;"),
        ];
        let result = run_linked("import { x } from 'star'; export default x;", &modules);
        assert_eq!(result.unwrap(), "3");

        let src = "export default await import('bad').catch(e => e.name + ',' + globalThis.ran);";
        let result = run_linked(src, &[dep, ("bad", "import { b } from 'dep';")]);
        assert_eq!(result.unwrap(), "SyntaxError,undefined");
    }

    fn run_esm_star_barrel(count: usize, entry_src: &str) -> String {
        let mut owned: Vec<(String, String)> = (0..count)
            .map(|i| (format!("m{i}.mjs"), format!("export const v{i} = {i};")))
            .collect();
        let barrel: String = (0..count)
            .map(|i| format!("export * from './m{i}.mjs';"))
            .collect::<Vec<_>>()
            .join("\n");
        owned.push(("barrel.mjs".to_string(), barrel));
        let refs: Vec<(&str, &str)> = owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        run_esm(entry_src, &refs)
    }

    #[test]
    fn script_imports() {
        let source = "import('../dep').then(m => console.log(m.x));";
        let module = compile_source(source, "main.js").unwrap();
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        vm.set_script_referrer("main.js");
        vm.register_virtual_module("../dep.mjs", "export const x = 42;");
        vm.register_virtual_module("dep.mjs", "export const x = 0;");
        vm.run(&mut heap).unwrap();
        assert_eq!(heap.captured_output(), &["42"]);
    }

    #[test]
    fn module_namespaces() {
        let m = (
            "m.mjs",
            "export const b = 1; export const a = 2; export * from './n.mjs';",
        );
        let n = ("n.mjs", "export const c = 3;");

        let out = run_esm(
            "import * as ns from './m.mjs'; export default Reflect.ownKeys(ns).map(String).join();",
            &[m, n],
        );
        assert_eq!(out, "a,b,c,Symbol(Symbol.toStringTag)");

        let out = run_esm(
            "import * as ns from './m.mjs'; export default [Reflect.set(ns, 'a', 5), ns.a].join();",
            &[m, n],
        );
        assert_eq!(out, "false,2");

        let out = run_esm(
            "import * as ns from './m.mjs'; export default [Reflect.deleteProperty(ns, 'a'), Reflect.deleteProperty(ns, 'z')].join();",
            &[m, n],
        );
        assert_eq!(out, "false,true");

        let out = run_esm(
            "import * as ns from './m.mjs'; const d = Object.getOwnPropertyDescriptor(ns, 'a'); export default [d.writable, d.enumerable, d.configurable].join();",
            &[m, n],
        );
        assert_eq!(out, "true,true,false");

        let out = run_esm(
            "import * as ns from './m.mjs'; const d = Object.getOwnPropertyDescriptor(ns, Symbol.toStringTag); export default [d.writable, d.enumerable, d.configurable].join();",
            &[m, n],
        );
        assert_eq!(out, "false,false,false");

        let out = run_esm(
            "import * as ns from './m.mjs'; export default [Reflect.defineProperty(ns, 'a', { value: 2 }), Reflect.defineProperty(ns, 'a', { value: 3 })].join();",
            &[m, n],
        );
        assert_eq!(out, "true,false");

        let out = run_esm(
            "import * as ns from './m.mjs'; export default [Object.isExtensible(ns), Reflect.setPrototypeOf(ns, {}), Object.getPrototypeOf(ns)].join();",
            &[m, n],
        );
        assert_eq!(out, "false,false,");

        let out = run_esm(
            "import * as ns from './r.mjs'; export default ns.inner.c;",
            &[("r.mjs", "export * as inner from './n.mjs';"), n],
        );
        assert_eq!(out, "3");

        let star = (
            "star.mjs",
            "export * from './a.mjs'; export * from './b.mjs';",
        );
        let out = run_esm(
            "import * as ns from './star.mjs'; export default 'x' in ns;",
            &[
                star,
                ("a.mjs", "export const x = 1;"),
                ("b.mjs", "export const x = 2;"),
            ],
        );
        assert_eq!(out, "false");

        let out = run_esm(
            "import * as ns from './entry.mjs'; let r; try { ns.x; } catch (e) { r = e.name; } export let x = 1; export default r;",
            &[],
        );
        assert_eq!(out, "ReferenceError");

        let out = run_esm(
            "import * as ns from './entry.mjs'; let r; try { Object.keys(ns); } catch (e) { r = e.name; } export let x = 1; export default r;",
            &[],
        );
        assert_eq!(out, "ReferenceError");
    }

    #[test]
    fn deferred_namespaces() {
        let d = (
            "d.mjs",
            "globalThis.log = (globalThis.log || '') + 'd'; export const x = 1; export function then() {}",
        );
        let thrower = ("t.mjs", "throw new Error('boom'); export const x = 1;");
        let tla = ("tla.mjs", "globalThis.log = 'a'; await 0;");
        let d2 = (
            "d2.mjs",
            "import './tla.mjs'; globalThis.log += 'b'; export const x = 1;",
        );

        let out = run_esm(
            "import defer * as ns from './d.mjs'; const before = String(globalThis.log); const x = ns.x; export default [before, x, globalThis.log].join();",
            &[d],
        );
        assert_eq!(out, "undefined,1,d");

        let out = run_esm(
            "import defer * as ns from './d.mjs'; const tag = ns[Symbol.toStringTag]; const then = ns.then; export default [tag, then, String(globalThis.log)].join();",
            &[d],
        );
        assert_eq!(out, "Deferred Module,,undefined");

        let out = run_esm(
            "import defer * as ns from './d.mjs'; const keys = Reflect.ownKeys(ns).map(String); export default [keys, globalThis.log].join();",
            &[d],
        );
        assert_eq!(out, "then,x,Symbol(Symbol.toStringTag),d");

        let out = run_esm(
            "import defer * as ns from './d.mjs'; for (const k in ns) {} export default globalThis.log;",
            &[d],
        );
        assert_eq!(out, "d");

        let out = run_esm(
            "import defer * as ns from './d.mjs'; const r = 'x' in Object.create(ns); export default [r, globalThis.log].join();",
            &[d],
        );
        assert_eq!(out, "true,d");

        let out = run_esm(
            "import defer * as ns from './d.mjs'; export default Object.keys(ns).join();",
            &[d],
        );
        assert_eq!(out, "x");

        let out = run_esm(
            "import defer * as ns from './e.mjs'; ({ ...ns }); export default globalThis.log;",
            &[("e.mjs", "globalThis.log = 'e';")],
        );
        assert_eq!(out, "e");

        let out = run_esm(
            "import defer * as ns from './e.mjs'; Object.defineProperties({}, ns); export default globalThis.log;",
            &[("e.mjs", "globalThis.log = 'e';")],
        );
        assert_eq!(out, "e");

        let out = run_esm(
            "import defer * as ns from './e.mjs'; Object.create(null, ns); export default globalThis.log;",
            &[("e.mjs", "globalThis.log = 'e';")],
        );
        assert_eq!(out, "e");

        let out = run_esm(
            "import defer * as ns from './d.mjs'; Reflect.ownKeys(new Proxy(ns, {})); export default globalThis.log;",
            &[d],
        );
        assert_eq!(out, "d");

        let out = run_esm(
            "import defer * as ns from './u.mjs'; export default String(globalThis.log);",
            &[(
                "u.mjs",
                "{ await using r = { [Symbol.asyncDispose]() {} }; } globalThis.log = 'u';",
            )],
        );
        assert_eq!(out, "u");

        let out = run_esm(
            "let r; try { await import.defer('./t2.mjs'); } catch (e) { r = e.message; } export default r;",
            &[("t2.mjs", "throw new Error('unavailable'); await 0;")],
        );
        assert_eq!(out, "unavailable");

        let out = run_esm(
            "import defer * as ns from './u2.mjs'; export default String(globalThis.log);",
            &[(
                "u2.mjs",
                "await using r = { [Symbol.asyncDispose]() {} }; globalThis.log = 'u';",
            )],
        );
        assert_eq!(out, "u");

        let out = run_esm(
            "import defer * as ns from './d.mjs'; new Proxy(ns, { get() { return 1; } }).x; export default globalThis.log;",
            &[d],
        );
        assert_eq!(out, "d");

        let out = run_esm(
            "try { await import('./bad.mjs'); } catch {} let r; try { await import.defer('./bad.mjs'); } catch (e) { r = e.message; } export default r;",
            &[("bad.mjs", "await 0; throw new Error('boom');")],
        );
        assert_eq!(out, "boom");

        let out = run_esm(
            "import './b.mjs'; import defer * as c from './c.mjs'; let r; try { c.x; } catch (e) { r = e.name; } export default [r, String(globalThis.log)].join();",
            &[
                ("b.mjs", "import './entry.mjs'; export const b = 1;"),
                (
                    "c.mjs",
                    "import { b } from './b.mjs'; globalThis.log = 'c'; export const x = b;",
                ),
            ],
        );
        assert_eq!(out, "TypeError,undefined");

        let out = run_esm(
            "import './b.mjs'; import defer * as c from './c.mjs'; let r; try { c.x; } catch (e) { r = e.name; } export default r;",
            &[
                ("b.mjs", "import './c.mjs'; import './entry.mjs';"),
                ("c.mjs", "import './b.mjs'; export const x = 1;"),
            ],
        );
        assert_eq!(out, "TypeError");

        let out = run_esm(
            "import './b.mjs'; import defer * as c from './c.mjs'; let r; try { c.x; } catch (e) { r = e.name; } export default [r, String(globalThis.log)].join();",
            &[
                (
                    "b.mjs",
                    "import defer * as a from './entry.mjs'; export const b = 1;",
                ),
                (
                    "c.mjs",
                    "import { b } from './b.mjs'; globalThis.log = 'c'; export const x = b;",
                ),
            ],
        );
        assert_eq!(out, "TypeError,undefined");

        let out = run_esm(
            "import defer * as a from './d.mjs'; import defer * as b from './d.mjs'; import * as c from './d.mjs'; export default [a === b, a === c].join();",
            &[d],
        );
        assert_eq!(out, "true,false");

        let out = run_esm(
            "import defer * as ns from './entry.mjs'; let r; try { ns.x; } catch (e) { r = e.name; } export let x = 1; export default r;",
            &[],
        );
        assert_eq!(out, "TypeError");

        let out = run_esm(
            "import defer * as ns from './t.mjs'; const r = []; for (const i of [0, 1]) { try { ns.x; } catch (e) { r.push(e.message); } } export default r.join();",
            &[thrower],
        );
        assert_eq!(out, "boom,boom");

        let out = run_esm(
            "import defer * as ns from './d2.mjs'; const before = globalThis.log; ns.x; export default [before, globalThis.log].join();",
            &[d2, tla],
        );
        assert_eq!(out, "a,ab");

        let out = run_esm(
            "const ns = await import.defer('./d.mjs'); const before = String(globalThis.log); ns.x; export default [before, globalThis.log].join();",
            &[d],
        );
        assert_eq!(out, "undefined,d");

        let out = run_esm(
            "import { ns } from './re.mjs'; const before = String(globalThis.log); export default [before, ns[Symbol.toStringTag], ns.x, globalThis.log].join();",
            &[
                (
                    "re.mjs",
                    "import defer * as ns from './d.mjs'; export { ns };",
                ),
                d,
            ],
        );
        assert_eq!(out, "undefined,Deferred Module,1,d");
    }

    fn run_esm_failed(entry_src: &str, modules: &[(&str, &str)]) -> (bool, String) {
        let compiled = sje_compiler::compile_module_source(entry_src, "entry.mjs").unwrap();
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(compiled, &mut heap);
        for &(spec, src) in modules {
            vm.register_virtual_module(spec, src);
        }
        let failed = vm.run_module(&mut heap, "entry.mjs").is_err();
        (failed, heap.captured_output().join(","))
    }

    #[rustfmt::skip]
    #[test]
    fn async_modules() {
        let a = ("a.mjs", "globalThis.log ||= []; log.push('a1'); await null; log.push('a2');");
        let b = ("b.mjs", "globalThis.log ||= []; log.push('b1'); await null; log.push('b2');");
        let s = ("s.mjs", "import './a.mjs'; log.push('s');");

        let out = run_esm("import './a.mjs'; import './b.mjs'; log.push('main'); console.log(log.join());", &[a, b]);
        assert_eq!(out, "a1,b1,a2,b2,main");

        let out = run_esm("import './a.mjs'; import './s.mjs'; log.push('main'); console.log(log.join());", &[a, s]);
        assert_eq!(out, "a1,a2,s,main");

        let out = run_esm("import './s.mjs'; log.push('main'); console.log(log.join());", &[a, s]);
        assert_eq!(out, "a1,a2,s,main");

        let out = run_esm("import './a.mjs'; export default globalThis.v;", &[("a.mjs", "await null; globalThis.v = 'set';")]);
        assert_eq!(out, "set");

        let slow = ("a.mjs", "globalThis.log ||= []; log.push('a1'); await null; await null; log.push('a2');");
        let out = run_esm("import './a.mjs'; import './b.mjs'; log.push('main'); console.log(log.join());", &[slow, b]);
        assert_eq!(out, "a1,b1,b2,a2,main");

        let out = run_esm_with_gc("import './a.mjs'; import './b.mjs'; log.push('main'); console.log(log.join());", &[a, b], Some(1));
        assert_eq!(out, "a1,b1,a2,b2,main");
    }

    #[rustfmt::skip]
    #[test]
    fn async_module_pending() {
        let out = run_esm("Promise.resolve().then(() => console.log('micro')); await new Promise(() => {}); console.log('after');", &[]);
        assert_eq!(out, "micro");

        let (failed, output) = run_esm_failed("const r = await new Promise(() => {}); console.log('after', r);", &[]);
        assert!(!failed);
        assert_eq!(output, "");

        let out = run_esm("import './a.mjs'; console.log('done');", &[("a.mjs", "await null; new Promise(() => {});")]);
        assert_eq!(out, "done");

        let out = run_esm("import './a.mjs'; console.log('done');", &[("a.mjs", "await null; Promise.resolve().then(() => {});")]);
        assert_eq!(out, "done");
    }

    #[rustfmt::skip]
    #[test]
    fn async_module_errors() {
        let (failed, output) = run_esm_failed("import './rej.mjs'; console.log('importer');", &[("rej.mjs", "await Promise.reject(new Error('x'));")]);
        assert!(failed);
        assert_eq!(output, "");

        let rej = ("rej.mjs", "await null; throw new Error('x');");
        let (failed, output) = run_esm_failed("import './s.mjs'; console.log('importer');", &[("s.mjs", "import './rej.mjs'; console.log('s');"), rej]);
        assert!(failed);
        assert_eq!(output, "");

        let (failed, output) = run_esm_failed("try { await Promise.reject(1); } catch { console.log('caught'); }", &[]);
        assert!(!failed);
        assert_eq!(output, "caught");

        let (failed, output) = run_esm_failed("import './a.mjs'; import './b.mjs';", &[("a.mjs", "await null; console.log('a');"), ("b.mjs", "throw new Error('x');")]);
        assert!(failed);
        assert_eq!(output, "a");
    }

    #[rustfmt::skip]
    #[test]
    fn async_module_cycles() {
        let out = run_esm("import './a.mjs'; import './c.mjs';", &[("a.mjs", "import './b.mjs'; await null; export const x = 1;"), ("b.mjs", "import './a.mjs'; export { x } from './a.mjs';"), ("c.mjs", "import { x } from './b.mjs'; console.log(x);")]);
        assert_eq!(out, "1");

        // A module that a cycle member imports does not wait for the cycle while it evaluates.
        let out = run_esm("import './a.mjs';", &[("a.mjs", "import './b.mjs'; import './d.mjs';"), ("b.mjs", "import './a.mjs'; import './c.mjs'; await null; console.log('b');"), ("c.mjs", "import './b.mjs';"), ("d.mjs", "import './c.mjs'; console.log('d');")]);
        assert_eq!(out, "d\nb");

        // A failure of the cycle root stops the importers of its members.
        let src = "try { await import('./a.mjs'); } catch (e) { console.log('fail', e.message); }";
        let out = run_esm(src, &[("a.mjs", "import './b.mjs'; import './d.mjs'; console.log('a');"), ("b.mjs", "import './e.mjs'; throw new Error('x');"), ("d.mjs", "import './f.mjs'; console.log('d');"), ("f.mjs", "import './a.mjs'; await null; console.log('f');"), ("e.mjs", "await null;")]);
        assert_eq!(out, "f\nfail x");

        // A later import of a member of a failed cycle fails too.
        let src = "try { await import('./a.mjs'); } catch { console.log('first'); } try { await import('./c.mjs'); console.log('ok'); } catch { console.log('second'); }";
        let out = run_esm(src, &[("a.mjs", "import './b.mjs'; throw new Error('x');"), ("b.mjs", "import './f.mjs';"), ("f.mjs", "import './a.mjs'; await null;"), ("c.mjs", "import './f.mjs';")]);
        assert_eq!(out, "first\nsecond");
    }

    #[rustfmt::skip]
    #[test]
    fn dynamic_import_async() {
        let out = run_esm("import('./t.mjs').then(() => console.log('resolved', globalThis.v));", &[("t.mjs", "await null; await null; globalThis.v = 1;")]);
        assert_eq!(out, "resolved 1");

        let out = run_esm("import('./t.mjs').catch(e => console.log(e.message));", &[("t.mjs", "await null; throw new Error('x');")]);
        assert_eq!(out, "x");

        // The promise of the import rejects after the evaluation of the module fails.
        let out = run_esm("import('./a.mjs').catch(() => console.log('fail'));", &[("a.mjs", "import './b.mjs'; import './c.mjs';"), ("b.mjs", "throw new Error('x'); await 0;"), ("c.mjs", "await null; await null; console.log('c');")]);
        assert_eq!(out, "c\nfail");
    }

    #[rustfmt::skip]
    #[test]
    fn dynamic_import_of_async_cycle_member() {
        let modules = [("a.mjs", "import './b.mjs'; await import('./c.mjs'); export const x = 1;"), ("b.mjs", "export { x } from './a.mjs';"), ("c.mjs", "console.log('c');")];
        let out = run_esm("import('./a.mjs'); import('./b.mjs').then(ns => console.log(ns.x));", &modules);
        assert_eq!(out, "c\n1");

        let out = run_esm("import('./a.mjs'); import.defer('./b.mjs').then(() => console.log('resolved'));", &modules);
        assert_eq!(out, "c\nresolved");
    }

    #[rustfmt::skip]
    #[test]
    fn dynamic_import_timing() {
        let a = ("a.mjs", "console.log('a body');");

        let out = run_esm("console.log('start'); const p = import('./a.mjs'); console.log('after'); Promise.resolve().then(() => console.log('microtask')); p.then(() => console.log('resolved')); console.log('end');", &[a]);
        assert_eq!(out, "start\nafter\nend\nmicrotask\na body\nresolved");

        let out = run_esm("import('./b.mjs'); globalThis.flag = 'set'; console.log('end');", &[("b.mjs", "console.log('b sees', globalThis.flag);")]);
        assert_eq!(out, "end\nb sees set");

        let out = run_esm("console.log('start'); import('./t.mjs').catch(e => console.log('caught', e.message)); console.log('end');", &[("t.mjs", "console.log('body'); throw new Error('boom');")]);
        assert_eq!(out, "start\nend\nbody\ncaught boom");

        let out = run_esm("import('./missing.mjs').catch(() => console.log('rejected')); console.log('sync');", &[]);
        assert_eq!(out, "sync\nrejected");

        let d = ("d.mjs", "console.log('d'); export const x = 1;");
        let out = run_esm("import './d.mjs'; import('./d.mjs').then(ns => console.log(ns.x));", &[d]);
        assert_eq!(out, "d\n1");

        let out = run_esm("const p = import.defer('./d.mjs'); console.log('sync'); p.then(ns => console.log(ns.x));", &[d]);
        assert_eq!(out, "sync\nd\n1");
    }

    #[rustfmt::skip]
    #[test]
    fn dynamic_import_options() {
        let x = ("x.mjs", "console.log('x body'); export default 1;");

        let out = run_esm("import('./x.mjs', 1).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("import('./x.mjs', null).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("import('./x.mjs', { with: 1 }).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("import('./x.mjs', { with: { type: 1 } }).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("import('./x.mjs', { with: { foo: 'bar' } }).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("import('./x.mjs', { with: { type: 'css' } }).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("let p; try { p = import('./x.mjs', 1); } catch { console.log('thrown'); } console.log(p instanceof Promise);", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("import('./x.mjs', { get with() { console.log('getter'); return {}; } }).then(ns => console.log(ns.default));", &[x]);
        assert_eq!(out, "getter\nx body\n1");

        let out = run_esm("import('./x.mjs', { get with() { throw new RangeError('boom'); } }).catch(e => console.log(e.name));", &[x]);
        assert_eq!(out, "RangeError");

        let out = run_esm("import('./x.mjs', { with: { type: 'css', get extra() { throw new RangeError('boom'); } } }).catch(e => console.log(e.name));", &[x]);
        assert_eq!(out, "RangeError");

        let out = run_esm("import('./x.mjs', { with: { foo: 'bar', get extra() { console.log('getter'); return 1; } } }).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "getter\ntrue");

        let out = run_esm("import('./x.mjs').then(ns => console.log(ns.default));", &[x]);
        assert_eq!(out, "x body\n1");

        let out = run_esm("import('./x.mjs', undefined).then(ns => console.log(ns.default));", &[x]);
        assert_eq!(out, "x body\n1");

        let out = run_esm("import('./x.mjs', { foo: 1 }).then(ns => console.log(ns.default));", &[x]);
        assert_eq!(out, "x body\n1");

        let out = run_esm("import('./x.mjs', { with: {} }).then(ns => console.log(ns.default));", &[x]);
        assert_eq!(out, "x body\n1");

        let out = run_esm("import.defer('./x.mjs', { with: { foo: 'bar' } }).catch(e => console.log(e instanceof TypeError));", &[x]);
        assert_eq!(out, "true");

        let out = run_esm("import('./d.json', { with: { type: 'json' } }).then(m => console.log(m.default.a));", &[("d.json", "{\"a\":1}")]);
        assert_eq!(out, "1");
    }

    #[rustfmt::skip]
    #[test]
    fn dynamic_import_from_script() {
        let src = "console.log('start'); const p = import('./a.mjs'); console.log('after'); Promise.resolve().then(() => console.log('microtask')); p.then(() => console.log('resolved'));";
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(compile_source(src, "script.js").unwrap(), &mut heap);
        vm.register_virtual_module("./a.mjs", "console.log('a body');");
        vm.run(&mut heap).unwrap();
        assert_eq!(heap.captured_output().join("\n"), "start\nafter\nmicrotask\na body\nresolved");
    }

    #[test]
    fn es_modules() {
        let out = run_esm(
            "import def, { a, b as renamed } from './math.mjs'; import * as ns from './math.mjs'; export default [def, a, renamed, ns.a, Object.prototype.toString.call(ns)].join(',');",
            &[(
                "math.mjs",
                "export const a = 10; export const b = 20; export default 42;",
            )],
        );
        assert_eq!(out, "42,10,20,10,[object Module]");

        let out = run_esm(
            "import { a } from './math.mjs'; export default typeof a;",
            &[("math.mjs", "export const a = 10;")],
        );
        assert_eq!(out, "number");

        let out = run_esm(
            "import f from './f.mjs'; import c from './c.mjs'; import a from './a.mjs'; export default [f.name, c.name, a.name].join(',');",
            &[
                ("f.mjs", "export default function () {}"),
                ("c.mjs", "export default class {}"),
                ("a.mjs", "export default (() => {});"),
            ],
        );
        assert_eq!(out, "default,default,default");

        let out = run_esm(
            "let r; try { r = typeof C; } catch (e) { r = e.name; }\nconsole.log(r);\nexport default class C {}",
            &[],
        );
        assert_eq!(out, "ReferenceError");

        let out = run_esm(
            "let r; try { r = typeof C; } catch (e) { r = e.name; }\nconsole.log(r);\nexport default function C() {}",
            &[],
        );
        assert_eq!(out, "function");

        let out = run_esm(
            "import C from './c.mjs'; export default [typeof C, new C().m() === C].join();",
            &[("c.mjs", "export default class C { m() { return C; } }")],
        );
        assert_eq!(out, "function,true");

        let out = run_esm(
            "import f from './f.mjs'; f(); export default f;",
            &[("f.mjs", "export default function fn() { fn = 2; }")],
        );
        assert_eq!(out, "2");

        let out = run_esm(
            "import c from './c.mjs'; export default [typeof c, c];",
            &[("c.mjs", "export default class C {}\nC = 5;")],
        );
        assert_eq!(out, "number,5");

        let out = run_esm(
            "import c from './c.mjs'; export default [typeof c, c.name].join();",
            &[("c.mjs", "export default class C {}")],
        );
        assert_eq!(out, "function,C");

        let out = run_esm(
            "import c from './c.mjs'; export default [typeof c, c.x].join();",
            &[("c.mjs", "export default class C { static x = 1; }")],
        );
        assert_eq!(out, "function,1");

        let out = run_esm(
            "import A from './a.mjs'; export default A.x;",
            &[(
                "a.mjs",
                "import C from './a.mjs'; export default class A { static x = (() => { try { return typeof C; } catch (e) { return e.name; } })(); }",
            )],
        );
        assert_eq!(out, "ReferenceError");

        let out = run_esm(
            "import f from './f.mjs'; export default f();",
            &[(
                "f.mjs",
                "import g from './f.mjs'; export const v = g(); export default function () { return 4; }",
            )],
        );
        assert_eq!(out, "4");

        let out = run_esm(
            "import * as ns from './entry.mjs'; const r = 'v' in ns; export var v = 1; export default r;",
            &[],
        );
        assert_eq!(out, "true");

        let out = run_esm(
            "import { count, inc } from './counter.mjs'; const before = count; inc(); inc(); export default before + '->' + count;",
            &[(
                "counter.mjs",
                "export let count = 1; export function inc() { count += 1; }",
            )],
        );
        assert_eq!(out, "1->3");

        let out = run_esm(
            "import { x, y, renamed } from './barrel.mjs'; export default [x, y, renamed].join(',');",
            &[
                (
                    "leaf.mjs",
                    "export const x = 7; export const y = 8; export default 99;",
                ),
                (
                    "barrel.mjs",
                    "export * from './leaf.mjs'; export { x as renamed } from './leaf.mjs';",
                ),
            ],
        );
        assert_eq!(out, "7,8,7");

        let out = run_esm(
            "import { aVal } from './a.mjs'; export default aVal();",
            &[
                (
                    "a.mjs",
                    "import { bVal } from './b.mjs'; export const a = 1; export function aVal() { return a + bVal(); }",
                ),
                (
                    "b.mjs",
                    "import { a } from './a.mjs'; export function bVal() { return a + 10; }",
                ),
            ],
        );
        assert_eq!(out, "12");

        let out = run_esm(
            "import data from './cfg.json' with { type: 'json' }; const same = import.meta === import.meta; export default [data.name, data.ver, same, import.meta.url].join('|');",
            &[("cfg.json", "{\"name\":\"sje\",\"ver\":2}")],
        );
        assert_eq!(out, "sje|2|true|entry.mjs");

        let out = run_esm(
            "const m = await import('./dyn.mjs'); const j = await import('./cfg.json', { with: { type: 'json' } }); export default m.val + ':' + j.default.ok;",
            &[
                ("dyn.mjs", "export const val = await Promise.resolve(77);"),
                ("cfg.json", "{\"ok\":true}"),
            ],
        );
        assert_eq!(out, "77:true");

        let out = run_esm(
            "export default await import.source('./dep.mjs').catch(e => e.name);",
            &[("dep.mjs", "globalThis.ran = true;")],
        );
        assert_eq!(out, "SyntaxError");

        let out = run_esm(
            "await import.source('./dep.mjs').catch(() => {}); export default typeof ran;",
            &[("dep.mjs", "globalThis.ran = true;")],
        );
        assert_eq!(out, "undefined");

        let out = run_esm(
            "export default await import.source('./missing.mjs').catch(e => e.name);",
            &[],
        );
        assert_eq!(out, "Error");

        let out = run_esm_with_gc(
            "const m = await import('./dep.mjs'); export default m.x;",
            &[("dep.mjs", "export const x = 1;")],
            Some(1),
        );
        assert_eq!(out, "1");

        let out = run_esm(
            "import { load, loadEval, metaUrl } from './lib/helper.mjs'; const a = await load(); const b = await loadEval(); export default [a.from, b.from, metaUrl()].join('|');",
            &[
                ("dep.mjs", "export const from = 'root';"),
                ("lib/dep.mjs", "export const from = 'lib';"),
                (
                    "lib/helper.mjs",
                    "export function load() { return import('./dep.mjs'); } export function loadEval() { return eval(\"import('./dep.mjs')\"); } export function metaUrl() { return import.meta.url; }",
                ),
            ],
        );
        assert_eq!(out, "lib|lib|lib/helper.mjs");

        let out = run_esm(
            "import { later } from './lib/helper.mjs'; Promise.resolve().then(() => later().then(v => console.log(v)));",
            &[
                ("dep.mjs", "export const from = 'root';"),
                ("lib/dep.mjs", "export const from = 'lib';"),
                (
                    "lib/helper.mjs",
                    "export async function later() { const m = await import('./dep.mjs'); return m.from + ':' + import.meta.url; }",
                ),
            ],
        );
        assert_eq!(out, "lib:lib/helper.mjs");

        let out = run_esm(
            "import { n, renamed, viaImport, inc } from './barrel.mjs'; import * as ns from './barrel.mjs'; const before = [n, renamed, viaImport, ns.n, Object.hasOwn(ns, 'n'), Object.hasOwn(ns, 'default')].join(','); inc(); const after = [n, renamed, viaImport, ns.n, Object.keys(ns).sort().join('+')].join(','); export default before + '|' + after;",
            &[
                (
                    "leaf.mjs",
                    "export let n = 0; export function inc() { n += 1; } export default 99;",
                ),
                (
                    "barrel.mjs",
                    "import { n as impN } from './leaf.mjs'; export * from './leaf.mjs'; export { n as renamed } from './leaf.mjs'; export { impN as viaImport };",
                ),
            ],
        );
        assert_eq!(out, "0,0,0,0,true,false|1,1,1,1,inc+n+renamed+viaImport");

        let out = run_esm(
            "import { x, a, b, C, v, w, u, leaf } from './decl_after.mjs'; export default [x, a, b, C.id, v, w, String(u), leaf.val].join(',');",
            &[
                ("leaf.mjs", "export const val = 8;"),
                (
                    "decl_after.mjs",
                    "export { x, a, b, C, v, w, u, leaf }; import * as leaf from './leaf.mjs'; const x = 1; const { a, b } = { a: 2, b: 3 }; class C { static id = 4; } { var v = 5; } var w = 7; var w; var u;",
                ),
            ],
        );
        assert_eq!(out, "1,2,3,4,5,7,undefined,8");

        let out = run_esm(
            "import { x, C } from './shadow.mjs'; export default x + ':' + C.id;",
            &[(
                "shadow.mjs",
                "export { x, C }; let x = 1; class C { static id = 10; } { let x = 2; x = 3; (() => { x = 4; })(); class C { static id = 99; } }",
            )],
        );
        assert_eq!(out, "1:10");

        let out = run_esm(
            "import { y } from './a.mjs'; export default y;",
            &[
                (
                    "a.mjs",
                    "import { x } from './b.mjs'; export function f() { return 1; } export const y = x + 10;",
                ),
                (
                    "b.mjs",
                    "import { f } from './a.mjs'; export const x = f();",
                ),
            ],
        );
        assert_eq!(out, "11");

        let out = run_esm_with_gc(
            "import { aVal } from './a.mjs'; export default aVal;",
            &[
                (
                    "a.mjs",
                    "import { cVal } from './b.mjs'; export function fnA() { return 7; } export const aVal = cVal + 1;",
                ),
                (
                    "b.mjs",
                    "export { cVal } from './c.mjs'; export function fnB() { return 20; }",
                ),
                (
                    "c.mjs",
                    "import { fnA } from './a.mjs'; import { fnB } from './b.mjs'; export const cVal = fnA() + fnB();",
                ),
            ],
            Some(1),
        );
        assert_eq!(out, "28");

        let out = run_esm(
            "import * as ns from './barrel.mjs'; const before = [Object.getOwnPropertyDescriptor(ns, 'x').value, Reflect.getOwnPropertyDescriptor(ns, 'starVal').value, Object.getOwnPropertyDescriptors(ns).x.value].join(','); ns.inc(); const after = [Object.getOwnPropertyDescriptor(ns, 'x').value, Object.getOwnPropertyDescriptors(ns).starVal.value].join(','); export default before + '|' + after;",
            &[
                (
                    "leaf.mjs",
                    "export let x = 1; export let starVal = 10; export function inc() { x += 1; starVal += 10; }",
                ),
                (
                    "barrel.mjs",
                    "export { x } from './leaf.mjs'; export * from './leaf.mjs';",
                ),
            ],
        );
        assert_eq!(out, "1,10,1|2,20");

        let out = run_esm_star_barrel(
            70,
            "import * as ns from './barrel.mjs'; export default [ns.v0, ns.v63, ns.v69, Object.keys(ns).length].join(',');",
        );
        assert_eq!(out, "0,63,69,70");

        let out = run_esm(
            "import * as ns from './a.mjs'; export default [ns.a, ns.b, String(ns.missing), Object.keys(ns).sort().join(',')].join('|');",
            &[
                ("a.mjs", "export * from './b.mjs'; export const a = 1;"),
                ("b.mjs", "export * from './a.mjs'; export const b = 2;"),
            ],
        );
        assert_eq!(out, "1|2|undefined|a,b");

        let out = run_esm(
            "import './a.mjs'; import './b.mjs'; console.log('entry');",
            &[
                ("a.mjs", "import './c.mjs'; console.log('a');"),
                ("b.mjs", "import './c.mjs'; console.log('b');"),
                ("c.mjs", "console.log('c');"),
            ],
        );
        assert_eq!(out, "c\na\nb\nentry");

        let out = run_esm(
            "import './a.mjs'; import './b.mjs'; console.log('entry');",
            &[
                (
                    "a.mjs",
                    "const b = await import('./b.mjs'); console.log('a:' + b.x);",
                ),
                ("b.mjs", "console.log('b'); export const x = 1;"),
            ],
        );
        assert_eq!(out, "b\na:1\nentry");

        let out = run_esm_with_gc(
            "import './a.mjs'; import './b.mjs'; console.log('entry');",
            &[
                (
                    "a.mjs",
                    "const b = await import('./b.mjs'); console.log('a:' + b.x);",
                ),
                (
                    "b.mjs",
                    "import { c } from './c.mjs'; console.log('b'); export const x = c + 1;",
                ),
                ("c.mjs", "console.log('c'); export const c = 10;"),
            ],
            Some(1),
        );
        assert_eq!(out, "c\nb\na:11\nentry");

        let out = run_esm(
            "import './a.mjs'; import './b.mjs'; console.log('entry');",
            &[
                (
                    "a.mjs",
                    "const x = await import('./x.mjs'); console.log('a:' + x.val);",
                ),
                (
                    "x.mjs",
                    "import { b } from './b.mjs'; export const val = b + 1;",
                ),
                ("b.mjs", "console.log('b'); export const b = 41;"),
            ],
        );
        assert_eq!(out, "b\na:42\nentry");

        let out = run_esm(
            "import './a.mjs'; console.log('entry');",
            &[(
                "a.mjs",
                "export const first = 1; import('./a.mjs').then(selfNs => import('./entry.mjs').then(entryNs => console.log(selfNs.first + ':' + typeof entryNs)));",
            )],
        );
        assert_eq!(out, "entry\n1:object");
    }

    #[test]
    fn object_own_property_reflection() {
        let out = run_js("let [a,b]='😀'.match(/./g); Object.keys({[a]:1,[b]:2,'�':3}).length");
        assert_eq!(out, "3");

        let out = run_js("let a='😀'.match(/./)[0]; ({[a]:1})['😀'.match(/./)[0]]");
        assert_eq!(out, "1");

        let out =
            run_js("const o = { z: 1, a: 2, 1: 3 }; o[0] = 4; o['-1'] = 5; Object.keys(o).join();");
        assert_eq!(out, "0,1,z,a,-1");

        let out = run_js("JSON.stringify({ b: 1, 4294967295: 2, 7: 3 });");
        assert_eq!(out, "{\"7\":3,\"b\":1,\"4294967295\":2}");

        let out = run_js(
            "const o = {}; for (let i = 0; i < 80; i++) o['k' + i] = i; o[5] = 0; delete o.k0; Reflect.ownKeys(o)[0];",
        );
        assert_eq!(out, "5");

        let out = run_js(
            "const o = Object.assign('ab', { x: 1 }); [typeof o, o.valueOf(), o.x].join(',');",
        );
        assert_eq!(out, "object,ab,1");

        let out =
            run_js("JSON.stringify(Object.assign({}, 'ab', null, [7], new Proxy({ y: 2 }, {})));");
        assert_eq!(out, "{\"0\":7,\"1\":\"b\",\"y\":2}");

        let out = run_js_err_name("Object.assign('a', [1]);");
        assert_eq!(out, "TypeError");

        let out = run_js("Object.keys('ab').join(',') + '|' + Object.values('ab').join(',');");
        assert_eq!(out, "0,1|a,b");

        let out = run_js_err_name("Object.entries(null);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Object.getPrototypeOf();");
        assert_eq!(out, "TypeError");

        let out = run_js("Object.getOwnPropertyDescriptor('ab', '0').value;");
        assert_eq!(out, "a");

        let out = run_js("Object.keys(Object.getOwnPropertyDescriptors('a')).join(',');");
        assert_eq!(out, "0,length");

        let out = run_js(
            "const o = { get a() { delete this.b; return 1; }, b: 2 }; Object.values(o).join(',');",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "Object.hasOwn(Object.defineProperty({}, { toString() { return 'k'; } }, { value: 1 }), 'k');",
        );
        assert_eq!(out, "true");

        let out = run_js("Object.create.length;");
        assert_eq!(out, "2");

        let out = run_js(
            "const a = [1];\n[a.hasOwnProperty('0'), a.hasOwnProperty('1'), Object.prototype.hasOwnProperty.call(a, 'length')].join(',');",
        );
        assert_eq!(out, "true,false,true");

        let out = run_js(
            "const a = [1];\n[a.propertyIsEnumerable('0'), a.propertyIsEnumerable('length')].join(',');",
        );
        assert_eq!(out, "true,false");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor([7], '0');\n[d.value, d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "7,true,true,true");

        let out = run_js(
            "const m = new Map(); m.k = 1;\n[m.hasOwnProperty('k'), Object.hasOwn(function () {}, 'length')].join(',');",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "const p = new Proxy({}, { getOwnPropertyDescriptor() { return { value: 1, configurable: true }; } });\n[p.hasOwnProperty('x'), p.propertyIsEnumerable('x'), Object.hasOwn(p, 'x'), Object.getOwnPropertyDescriptor(p, 'x').value].join(',');",
        );
        assert_eq!(out, "true,false,true,1");

        let out = run_js(
            "const r = { value: 1, configurable: true };\nconst d = Object.getOwnPropertyDescriptor(new Proxy({}, { getOwnPropertyDescriptor() { return r; } }), 'x');\n[d === r, d.writable, d.enumerable].join(',');",
        );
        assert_eq!(out, "false,false,false");

        let out = run_js_err_name(
            "const t = Object.defineProperty({}, 'y', { value: 1 });\nObject.getOwnPropertyDescriptor(new Proxy(t, { getOwnPropertyDescriptor() {} }), 'y');",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "Object.getOwnPropertyDescriptor(new Proxy({}, { getOwnPropertyDescriptor() { return { value: 1 }; } }), 'z');",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Object.hasOwn(undefined, 'x');");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn proxy_invariants() {
        fn sparse_proxy(expr: &str) -> String {
            run_js(&format!(
                "const a = Array.prototype.map.call({{length:1}}, x => x);\n{expr}"
            ))
        }

        let result = run_js_err_name(
            "Reflect.getPrototypeOf(new Proxy(Object.freeze({}), {getPrototypeOf() { return null }}))",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "Reflect.setPrototypeOf(new Proxy(Object.freeze({}), {setPrototypeOf() { return true }}), null)",
        );
        assert_eq!(result, "TypeError");

        let result = run_js(
            "Reflect.setPrototypeOf(new Proxy(Object.freeze({}), {setPrototypeOf() { return true }}), Object.prototype)",
        );
        assert_eq!(result, "true");

        let result =
            run_js_err_name("'x' in new Proxy(Object.freeze({x:1}), {has() { return false }})");
        assert_eq!(result, "TypeError");

        let result =
            sparse_proxy("'0' in new Proxy(Object.preventExtensions(a), {has() { return false }})");
        assert_eq!(result, "false");

        let result = sparse_proxy(
            "Reflect.deleteProperty(new Proxy(Object.freeze(a), {deleteProperty() { return true }}), '0')",
        );
        assert_eq!(result, "true");

        let result = sparse_proxy(
            "Reflect.getOwnPropertyDescriptor(new Proxy(Object.freeze(a), {getOwnPropertyDescriptor() {}}), '0')",
        );
        assert_eq!(result, "undefined");

        let result = run_js_err_name(
            "'0' in new Proxy(Object.freeze([undefined]), {has() { return false }})",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "'0' in new Proxy(Object.defineProperty([], '0', {get() {}}), {has() { return false }})",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "delete new Proxy(Object.preventExtensions({x:1}), {deleteProperty() { return true }}).x",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "Reflect.set(new Proxy(Object.freeze({x:1}), {set() { return true }}), 'x', 2)",
        );
        assert_eq!(result, "TypeError");

        let result = run_js(
            "Reflect.set(new Proxy(Object.freeze({x:NaN}), {set() { return true }}), 'x', NaN)",
        );
        assert_eq!(result, "true");

        let result =
            run_js_err_name("Reflect.ownKeys(new Proxy({}, {ownKeys() { return ['x', 'x'] }}))");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "Reflect.ownKeys(new Proxy(Object.freeze({x:1}), {ownKeys() { return [] }}))",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "Reflect.ownKeys(new Proxy(Object.preventExtensions({}), {ownKeys() { return ['x'] }}))",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "Reflect.getOwnPropertyDescriptor(new Proxy(Object.freeze({x:1}), {getOwnPropertyDescriptor() {}}), 'x')",
        );
        assert_eq!(result, "TypeError");

        let result = run_js_err_name(
            "Reflect.defineProperty(new Proxy(Object.freeze({x:1}), {defineProperty() { return true }}), 'x', {value:2})",
        );
        assert_eq!(result, "TypeError");

        let result = run_js(
            "Reflect.defineProperty(new Proxy(Object.freeze({x:1}), {defineProperty() { return true }}), 'x', {value:1})",
        );
        assert_eq!(result, "true");
    }

    fn proxy_prototype(trap: &str, body: &str) -> String {
        run_js(&format!(
            "var log = []; var px = new Proxy({{}}, {{ {trap} }}); var o = Object.create(px);\n{body}"
        ))
    }

    #[test]
    fn proxy_in_prototype_chain() {
        let out = proxy_prototype(
            "get(t, k, r) { log.push(String(k) + (r === o)); return 'pg'; }",
            "[o.zz, o['yy'], Reflect.get(o, 'xx'), log.join()].join();",
        );
        assert_eq!(out, "pg,pg,pg,zztrue,yytrue,xxtrue");

        let out = proxy_prototype(
            "set(t, k, v, r) { log.push(k + (r === o)); return true; }",
            "o.a = 1; o['b'] = 2; [Object.keys(o).length, log.join()].join();",
        );
        assert_eq!(out, "0,atrue,btrue");

        let out = proxy_prototype(
            "has(t, k) { log.push(k); return true; }",
            "['q' in o, 2 in o, log.join()].join();",
        );
        assert_eq!(out, "true,true,q,2");

        let out = proxy_prototype(
            "set(t, k, v, r) { log.push(k); return true; }",
            "const oo = Object.create(o); oo.a = 1; [Object.keys(oo).length, log.join()].join();",
        );
        assert_eq!(out, "0,a");

        let out = proxy_prototype(
            "set(t, k, v, r) { log.push(k); return true; }",
            "function C() {}\nObject.setPrototypeOf(C.prototype, px); const c = new C(); c.m = 1; [Object.keys(c).length, log.join()].join();",
        );
        assert_eq!(out, "0,m");

        let out = proxy_prototype(
            "get(t, k, r) { log.push(k); return 'pg'; }",
            "o.own = 1; log.length = 0; [o.own, log.length].join();",
        );
        assert_eq!(out, "1,0");
    }

    #[test]
    fn proxy_prototype_without_traps() {
        let out = run_js(
            "const o = Object.create(new Proxy({ inherited: 5 }, {})); [o.inherited, 'inherited' in o].join();",
        );
        assert_eq!(out, "5,true");

        let out = run_js(
            "const o = Object.create(new Proxy({ set w(v) { this._w = v; } }, {})); o.w = 5; [o._w, Object.keys(o).join()].join();",
        );
        assert_eq!(out, "5,_w");

        let out =
            run_js("const o = Object.create(new Proxy({}, {})); o.y = 2; Object.keys(o).join();");
        assert_eq!(out, "y");

        let out = run_js(
            "const o = Object.create({ x: 1 }); [o.x, 'x' in o, (o.y = 2, Object.keys(o).join())].join();",
        );
        assert_eq!(out, "1,true,y");
    }

    #[test]
    fn proxy_own_keys() {
        fn keys(result: &str) -> String {
            run_js(&format!(
                "Reflect.ownKeys(new Proxy({{}}, {{ownKeys() {{ return {result} }} }})).join(',')"
            ))
        }

        fn error(result: &str) -> String {
            run_js_err_name(&format!(
                "Reflect.ownKeys(new Proxy({{}}, {{ownKeys() {{ return {result} }} }}))"
            ))
        }

        let result = keys("{0:'x', length:{valueOf() { return 1.9 }}}");
        assert_eq!(result, "x");

        let result = error("{length:{valueOf() { throw new RangeError() }}}");
        assert_eq!(result, "RangeError");

        let result = keys("{length:-1}");
        assert_eq!(result, "");

        let result = error("{length:4294967296, get 0() { throw new RangeError() }}");
        assert_eq!(result, "RangeError");

        let result = error("{length:Infinity}");
        assert_eq!(result, "TypeError");

        let result = error("{length:2, 0:42, get 1() { throw new RangeError() }}");
        assert_eq!(result, "TypeError");

        let result = error("{length:3, 0:'x', 1:'x', get 2() { throw new RangeError() }}");
        assert_eq!(result, "RangeError");
    }

    #[test]
    fn proxy_and_reflect() {
        let out = run_js("const k = { toString() { return 'a'; } }; Reflect.get({ a: 1 }, k)");
        assert_eq!(out, "1");

        let out = run_js(
            "const k = { toString() { return 'a'; } }; const o = {}; [Reflect.set(o, k, 2), o.a].join()",
        );
        assert_eq!(out, "true,2");

        let out = run_js(
            "const k = { toString() { return 'a'; } }; const o = {}; [Reflect.defineProperty(o, k, { value: 3 }), o.a].join()",
        );
        assert_eq!(out, "true,3");

        let out = run_js(
            "const k = { toString() { return 'a'; } }; Reflect.getOwnPropertyDescriptor({ a: 4 }, k).value",
        );
        assert_eq!(out, "4");

        let out = run_js("Reflect.getOwnPropertyDescriptor(Reflect, Symbol.toStringTag).writable;");
        assert_eq!(out, "false");

        let out =
            run_js("Reflect.ownKeys(new Proxy(new Proxy({ a: 1, b: 2 }, {}), {})).join(',');");
        assert_eq!(out, "a,b");

        let out = run_js("Object.getOwnPropertyNames(new Proxy({ a: 1 }, {})).join(',');");
        assert_eq!(out, "a");

        let out =
            run_js("Object.getOwnPropertySymbols(new Proxy({ [Symbol.iterator]: 1 }, {})).length;");
        assert_eq!(out, "1");

        let out = run_js("Object.getOwnPropertyNames('ab').join(',');");
        assert_eq!(out, "0,1,length");

        let out = run_js_err_name("Object.getOwnPropertyNames(null);");
        assert_eq!(out, "TypeError");

        let out = run_js("JSON.stringify({ ...new Proxy({ a: 1 }, {}) });");
        assert_eq!(out, "{\"a\":1}");

        let out = run_js("JSON.stringify({ ...[1, 2] });");
        assert_eq!(out, "{\"0\":1,\"1\":2}");

        let out = run_js_err_name("Proxy({}, {});");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const r = Proxy.revocable({}, {}); r.revoke(); typeof new Proxy(r.proxy, r.proxy);",
        );
        assert_eq!(out, "object");

        let out = run_js(
            "const { revoke } = Proxy.revocable({}, {}); [revoke.length, JSON.stringify(revoke.name), Object.getOwnPropertyNames(revoke).join(',')].join('|');",
        );
        assert_eq!(out, "0|\"\"|length,name");

        let out = run_js(
            "Object.keys(new Proxy(Object.defineProperty({ a: 1 }, 'hidden', { value: 2 }), {})).join(',');",
        );
        assert_eq!(out, "a");

        let out = run_js("Object.keys(new Proxy([10, 20], {})).join(',');");
        assert_eq!(out, "0,1");

        let out = run_js("Object.values(new Proxy([10, 20], {})).join(',');");
        assert_eq!(out, "10,20");

        let out =
            run_js("Object.entries(new Proxy([10, 20], {})).map(e => e.join(':')).join(',');");
        assert_eq!(out, "0:10,1:20");

        let out = run_js(
            "const d = Reflect.getOwnPropertyDescriptor(new Proxy([10, 20], {}), 'length');\n[d.value, d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "2,true,false,false");

        let out = run_js(
            "const p = new Proxy({ a: 1, b: 2, c: 3 }, { ownKeys() { return ['a', 'b', 'c']; }, getOwnPropertyDescriptor(t, k) { if (k === 'a') return { enumerable: true, configurable: true }; if (k === 'b') return { enumerable: false, configurable: true }; return undefined; } });\n[Object.keys(p).join(','), Object.values(p).join(','), Object.entries(p).map(e => e.join(':')).join(',')].join('|');",
        );
        assert_eq!(out, "a|1|a:1");

        let out = run_js(
            "const target = { x: 1 }; const receiver = {};\n[Reflect.set(target, 'x', 2, receiver), target.x, receiver.x].join(',');",
        );
        assert_eq!(out, "true,1,2");

        let out = run_js(
            "const target = { x: 1 }; const receiver = Object.preventExtensions({});\n[Reflect.set(target, 'x', 2, receiver), target.x, 'x' in receiver].join(',');",
        );
        assert_eq!(out, "false,1,false");

        let out = run_js(
            "const target = { x: 1 }; const receiver = Object.defineProperty({}, 'x', { value: 9, writable: false });\n[Reflect.set(target, 'x', 2, receiver), target.x, receiver.x].join(',');",
        );
        assert_eq!(out, "false,1,9");

        let out = run_js(
            "let called = false; const target = { x: 1 }; const receiver = { set x(v) { called = true; } };\n[Reflect.set(target, 'x', 2, receiver), called, target.x].join(',');",
        );
        assert_eq!(out, "false,false,1");

        let out = run_js(
            "let got = ''; const proto = { set x(v) { got = this.tag + ':' + v; } }; const target = Object.create(proto); const receiver = { tag: 'r' };\n[Reflect.set(target, 'x', 7, receiver), got].join(',');",
        );
        assert_eq!(out, "true,r:7");

        let out = run_js(
            "const proto = Object.defineProperty({}, 'x', { value: 1, writable: false }); const target = Object.create(proto); const receiver = {};\n[Reflect.set(target, 'x', 2, receiver), 'x' in receiver].join(',');",
        );
        assert_eq!(out, "false,false");

        let out = run_js(
            "let seen = ''; const protoProxy = new Proxy({}, { set(t, k, v, r) { seen = k + '=' + v + ':' + r.tag; return true; } }); const target = Object.create(protoProxy);\n[Reflect.set(target, 'k', 5, { tag: 'ok' }), seen].join(',');",
        );
        assert_eq!(out, "true,k=5:ok");

        let out = run_js(
            "const log = []; const rTarget = {}; const receiver = new Proxy(rTarget, { getOwnPropertyDescriptor(t, k) { log.push('gopd:' + k); return Reflect.getOwnPropertyDescriptor(t, k); }, defineProperty(t, k, d) { log.push('def:' + k + '=' + d.value); return Reflect.defineProperty(t, k, d); } });\n[Reflect.set({ x: 1 }, 'x', 8, receiver), rTarget.x, log.join(',')].join('|');",
        );
        assert_eq!(out, "true|8|gopd:x,def:x=8");

        let out = run_js("Reflect.set({ x: 1 }, 'x', 2, 42);");
        assert_eq!(out, "false");

        let out = run_js(
            "const target = { x: 1 }; const p = new Proxy(target, {}); const receiver = {};\n[Reflect.set(p, 'x', 3, receiver), target.x, receiver.x].join(',');",
        );
        assert_eq!(out, "true,1,3");

        let out =
            run_js("const arr = [1, 2]; const p = new Proxy(arr, {}); p[1] = 9;\narr.join(',');");
        assert_eq!(out, "1,9");

        let out = run_js(
            "let err = ''; try { new Proxy(Object.freeze({ x: 1 }), { get() { return 2; } }).x; } catch (e) { err = e.name; }\nerr;",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "new Proxy(Object.freeze({ x: 1 }), { get() { return 1; } }).x + ':' + Number.isNaN(new Proxy(Object.freeze({ n: NaN }), { get() { return NaN; } }).n);",
        );
        assert_eq!(out, "1:true");

        let out = run_js(
            "let err = ''; try { new Proxy(Object.freeze({ z: -0 }), { get() { return 0; } }).z; } catch (e) { err = e.name; }\nerr;",
        );
        assert_eq!(out, "TypeError");

        let out = run_js("new Proxy(Object.seal({ x: 1 }), { get() { return 2; } }).x;");
        assert_eq!(out, "2");

        let out = run_js(
            "const target = Object.defineProperty({}, 'a', { set() {}, configurable: false }); let err = ''; try { new Proxy(target, { get() { return 1; } }).a; } catch (e) { err = e.name; }\n[err, new Proxy(target, { get() { return undefined; } }).a === undefined].join(',');",
        );
        assert_eq!(out, "TypeError,true");

        let out = run_js(
            "const inner = new Proxy(Object.freeze({ x: 1 }), {}); let err = ''; try { new Proxy(inner, { get() { return 2; } }).x; } catch (e) { err = e.name; }\nerr;",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const result = {}; function F() { return result; } function N() {} const o = Reflect.construct(F, [], N);\n[o === result, Object.getPrototypeOf(result) === Object.prototype, Object.getPrototypeOf(result) === N.prototype].join(',');",
        );
        assert_eq!(out, "true,true,false");

        let out = run_js(
            "function F(x) { this.x = x; this.isN = new.target === N; this.protoOk = Object.getPrototypeOf(this) === N.prototype; } function N() {} const o = Reflect.construct(F, [7], N);\n[o.x, o.isN, o.protoOk, o instanceof N, o instanceof F].join(',');",
        );
        assert_eq!(out, "7,true,true,true,false");

        let out = run_js(
            "class A { constructor() { this.aNt = new.target === N; } } class B extends A { constructor() { super(); this.bNt = new.target === N; } } function N() {} const o = Reflect.construct(B, [], N);\n[o.aNt, o.bNt, Object.getPrototypeOf(o) === N.prototype].join(',');",
        );
        assert_eq!(out, "true,true,true");

        let out = run_js(
            "let seen = false; function F() {} function N() {} const p = new Proxy(F, { construct(t, args, nt) { seen = nt === N; return Reflect.construct(t, args, nt); } }); const o = Reflect.construct(p, [], N);\n[seen, Object.getPrototypeOf(o) === N.prototype].join(',');",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "function F() { this.ok = new.target === N; } function N() {} const o = Reflect.construct(new Proxy(F, {}), [], N);\n[o.ok, Object.getPrototypeOf(o) === N.prototype].join(',');",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "const errs = []; for (const fn of [() => Reflect.construct(() => {}, []), () => Reflect.construct(function() {}, [], () => {}), () => Reflect.construct(function() {}, [], Math.max), () => Reflect.construct({}, [])]) { try { fn(); errs.push('ok'); } catch (e) { errs.push(e.name); } }\nerrs.join(',');",
        );
        assert_eq!(out, "TypeError,TypeError,TypeError,TypeError");

        let out =
            run_js("function F() { return { x: 1 }; }\nReflect.construct(F.bind(null), []).x;");
        assert_eq!(out, "1");

        let out = run_js(
            "function F(a, b) { this.sum = a + b; this.isN = new.target === N; } function N() {} const o = Reflect.construct(F.bind({ tag: 'ignored' }, 10), [5], N);\n[o.sum, o.isN, Object.getPrototypeOf(o) === N.prototype].join(',');",
        );
        assert_eq!(out, "15,true,true");

        let out = run_js(
            "function F(a) { this.a = a; this.isF = new.target === F; } const o = new (F.bind(null, 7))();\n[o.a, o.isF, o instanceof F].join(',');",
        );
        assert_eq!(out, "7,true,true");

        let out = run_js(
            "const rev = Proxy.revocable({}, {}).revoke; const errs = []; for (const fn of [() => Reflect.construct((() => {}).bind(null), []), () => Reflect.construct(rev, []), () => Reflect.construct(Uint8Array.from, [[]])]) { try { fn(); errs.push('ok'); } catch (e) { errs.push(e.name); } }\n[errs.join(','), Reflect.construct(Error, ['boom']).message, Reflect.construct(Uint8Array, [3]).length].join('|');",
        );
        assert_eq!(out, "TypeError,TypeError,TypeError|boom|3");

        let out = run_js(
            "function N() {}\nObject.getPrototypeOf(Reflect.construct(Object, [], N)) === N.prototype;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "const existing = {}; function N() {} const o = Reflect.construct(Object, [existing], N);\n[o !== existing, Object.getPrototypeOf(o) === N.prototype, Object.getPrototypeOf(existing) === Object.prototype, Reflect.construct(Object, [existing]) === existing].join(',');",
        );
        assert_eq!(out, "true,true,true,true");

        let out = run_js(
            "const N = new Proxy(function () {}, { get() { return 42; } });\nObject.getPrototypeOf(Reflect.construct(Object, [], N)) === Object.prototype;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "function N() {} const e = Reflect.construct(Error, ['boom'], N); const ta = Reflect.construct(Uint8Array, [2], N);\n[Object.getPrototypeOf(e) === N.prototype, e.message, Object.getPrototypeOf(ta) === N.prototype, ta.length].join(',');",
        );
        assert_eq!(out, "true,boom,true,2");

        let out = run_js(
            "const a = new Uint8Array(1); const p = new Proxy(a, {}); p[0] = 7;\n[a[0], p[0], Reflect.getOwnPropertyDescriptor(p, '0').value].join(',');",
        );
        assert_eq!(out, "7,7,7");

        let out = run_js(
            "const a = new Uint8Array(1); const p = new Proxy(a, {}); p[5] = 7;\n[a[0], a[5] === undefined, Reflect.getOwnPropertyDescriptor(a, '5') === undefined].join(',');",
        );
        assert_eq!(out, "0,true,true");

        let out = run_js(
            "const a = new Uint8Array(1); const r = {};\n[Reflect.set(a, '0', 7, r), a[0], r[0]].join(',');",
        );
        assert_eq!(out, "true,0,7");

        let out = run_js(
            "const a = new Uint8Array(1);\n[Reflect.defineProperty(a, '0', { value: 9, writable: false }), a[0], Reflect.defineProperty(a, '0', { value: 9 }), a[0]].join(',');",
        );
        assert_eq!(out, "false,0,true,9");

        let out = run_js(
            "const a = [1]; const ok = Reflect.defineProperty(a, '0', { value: 2, writable: false }); const d = Reflect.getOwnPropertyDescriptor(a, '0'); const setOk = Reflect.set(a, '0', 3); a[0] = 4;\n[ok, d.value, d.writable, d.enumerable, d.configurable, setOk, a[0], Reflect.ownKeys(a).join('|')].join(',');",
        );
        assert_eq!(out, "true,2,false,true,true,false,2,0|length");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { value: 10, enumerable: false, configurable: false });\n[Object.keys(a).join('|'), Object.keys(new Proxy(a, {})).join('|'), Reflect.deleteProperty(a, '0'), Reflect.defineProperty(a, '0', { configurable: true }), Reflect.defineProperty(a, 'length', { value: 0 }), a.length].join(',');",
        );
        assert_eq!(out, "1,1,false,false,false,1");

        let out = run_js(
            "const a = [1]; const ok = Reflect.defineProperty(a, '1', { value: 9 }); const d = Reflect.getOwnPropertyDescriptor(a, '1');\n[ok, a.length, d.value, d.writable, d.enumerable, d.configurable, Reflect.set(a, '1', 10), a[1]].join(',');",
        );
        assert_eq!(out, "true,2,9,false,false,false,false,9");

        let out = run_js(
            "let box = 3; const a = [1]; const ok = Reflect.defineProperty(a, '0', { get() { return box; }, set(v) { box = v * 2; }, enumerable: true, configurable: true }); const before = a[0]; const setOk = Reflect.set(a, '0', 5);\n[ok, before, setOk, a[0]].join(',');",
        );
        assert_eq!(out, "true,3,true,10");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { a.length = 0; return 1; }, enumerable: true, configurable: true });\nObject.values(a).join(',');",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { a.length = 0; return 1; }, enumerable: true, configurable: true });\nObject.entries(a).map((e) => e.join(':')).join(',');",
        );
        assert_eq!(out, "0:1");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { value: 2, configurable: false }); Reflect.defineProperty(a, '1', { value: 3, configurable: true });\n[Reflect.set(a, 'length', 0), a.length, a[0], a[1] === undefined, Reflect.getOwnPropertyDescriptor(a, '1') === undefined].join(',');",
        );
        assert_eq!(out, "false,1,2,true,true");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { value: 2, configurable: false }); Reflect.defineProperty(a, '1', { value: 3, configurable: true }); a.length = 0;\n[a.length, a[0], a[1] === undefined, Reflect.getOwnPropertyDescriptor(a, '1') === undefined].join(',');",
        );
        assert_eq!(out, "1,2,true,true");

        let out = run_js(
            "const a = [1, 20]; Reflect.defineProperty(a, '0', { get() { return [this === a, this.length, this[1]].join(':'); }, enumerable: true, configurable: true });\na[0];",
        );
        assert_eq!(out, "true:2:20");

        let out = run_js(
            "const a = [1]; const r = { tag: 'recv' }; Reflect.defineProperty(a, '0', { get() { return this; }, enumerable: true, configurable: true }); const p = new Proxy(a, {});\n[Reflect.get(a, '0', r) === r, p[0] === p].join(',');",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "function F() {} const p = new Proxy(F, {}); const proto = { tag: 'ok' };\n[Reflect.set(p, 'prototype', proto), F.prototype === proto, Reflect.getOwnPropertyDescriptor(F, 'prototype').configurable].join(',');",
        );
        assert_eq!(out, "true,true,false");

        let out = run_js(
            "function F(a, b) {} Reflect.defineProperty(F, 'tag', { value: 1, writable: true, enumerable: false, configurable: false }); const p = new Proxy(F, {}); const ok = Reflect.set(p, 'tag', 2); const d = Reflect.getOwnPropertyDescriptor(F, 'tag');\n[ok, F.tag, d.enumerable, d.configurable, Reflect.getOwnPropertyDescriptor(F, 'name').value, Reflect.getOwnPropertyDescriptor(F, 'length').value].join(',');",
        );
        assert_eq!(out, "true,2,false,false,F,2");

        let out = run_js(
            "const a = [1]; const defOk = Reflect.defineProperty(a, 'length', { writable: false }); const d = Reflect.getOwnPropertyDescriptor(a, 'length'); a.length = 0; a[1] = 2;\n[defOk, d.writable, Reflect.set(a, 'length', 0), Reflect.defineProperty(a, 'length', { writable: true }), Reflect.defineProperty(a, 'length', { value: 1 }), Reflect.defineProperty(a, '1', { value: 2 }), Reflect.set(a, '1', 2), a.length].join(',');",
        );
        assert_eq!(out, "true,false,false,false,true,false,false,1");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { value: 1, configurable: false }); const ok = Reflect.defineProperty(a, 'length', { value: 0, writable: false });\n[ok, a.length, Reflect.getOwnPropertyDescriptor(a, 'length').writable].join(',');",
        );
        assert_eq!(out, "false,1,false");

        let out = run_js(
            "const a = [1]; Reflect.defineProperty(a, '0', { value: 2, configurable: true }); const popped = a.pop();\n[popped, a.length, a[0] === undefined, Reflect.getOwnPropertyDescriptor(a, '0') === undefined].join(',');",
        );
        assert_eq!(out, "2,0,true,true");

        let out = run_js(
            "const a = [1]; Reflect.defineProperty(a, '0', { get() { return 42; }, configurable: true }); const popped = a.pop();\n[popped, a.length, a[0] === undefined].join(',');",
        );
        assert_eq!(out, "42,0,true");

        let out = run_js(
            "const a = [1, 2, 3]; Reflect.defineProperty(a, '2', { value: 30, configurable: true }); const removed = a.splice(1, 1);\n[removed.join(','), a.length, a[1], a[2] === undefined, Reflect.getOwnPropertyDescriptor(a, '2') === undefined].join(',');",
        );
        assert_eq!(out, "2,2,30,true,true");

        let out = run_js(
            "let setVal = 0; const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 10; }, set(v) { setVal = v; }, configurable: true }); a.reverse();\n[setVal, a[1]].join(',');",
        );
        assert_eq!(out, "2,10");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { value: 10, writable: false, configurable: true }); let err = ''; try { a.fill(9); } catch (e) { err = e.name; }\n[err, a[0]].join(',');",
        );
        assert_eq!(out, "TypeError,10");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 9; }, configurable: true }); a.copyWithin(1, 0, 1);\na[1];",
        );
        assert_eq!(out, "9");

        let out = run_js(
            "let box = 3; const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return box; }, set(v) { box = v; }, configurable: true }); a.sort((x, y) => x - y);\n[box, a[0], a[1]].join(',');",
        );
        assert_eq!(out, "2,2,3");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 10; }, set() {}, configurable: true }); Reflect.defineProperty(a, '1', { value: 20, configurable: true }); const first = a.shift();\n[first, a.length, a[1] === undefined, Reflect.getOwnPropertyDescriptor(a, '1') === undefined].join(',');",
        );
        assert_eq!(out, "10,1,true,true");

        let out = run_js_with_gc(
            "const inner = new Proxy({}, { getOwnPropertyDescriptor() { for (let i = 0; i < 64; i++) { const junk = { label: 'overwritten-' + i }; } return { value: 1, writable: true, enumerable: true, configurable: true }; } }); const outer = new Proxy(inner, { get() { return { label: 'fresh-get-trap-result' }; } });\nouter.x.label;",
        );
        assert_eq!(out, "fresh-get-trap-result");

        let out = run_js_with_gc(
            "const inner = new Proxy({}, { getOwnPropertyDescriptor() { for (let i = 0; i < 64; i++) { const junk = { label: 'overwritten-' + i }; } return { value: 1, writable: false, enumerable: true, configurable: false }; } }); const outer = new Proxy(inner, { get() { return { label: 'mismatch' }; } }); let err = ''; try { outer.x; } catch (e) { err = e.name; }\nerr;",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const a = [1, 2]; let err = ''; try { Reflect.defineProperty(a, 'length', { value: 1.5 }); } catch (e) { err = e.name; }\n[err, a.length, a[0], a[1]].join(',');",
        );
        assert_eq!(out, "RangeError,2,1,2");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, 'length', { writable: false }); let err = ''; try { Reflect.defineProperty(a, 'length', { value: -1 }); } catch (e) { err = e.name; }\n[err, a.length, a[1]].join(',');",
        );
        assert_eq!(out, "RangeError,2,2");

        let out = run_js(
            "const a = [1, 2]; const errs = []; for (const v of [NaN, Infinity, 4294967296, 'bad']) { try { Reflect.defineProperty(a, 'length', { value: v }); } catch (e) { errs.push(e.name); } }\n[errs.join('|'), a.length].join(',');",
        );
        assert_eq!(out, "RangeError|RangeError|RangeError|RangeError,2");

        let out = run_js(
            "const a = [1, 2]; let e1 = '', e2 = ''; try { Reflect.set(a, 'length', 1.5); } catch (e) { e1 = e.name; } try { a.length = -1; } catch (e) { e2 = e.name; }\n[e1, e2, a.length, a[1]].join(',');",
        );
        assert_eq!(out, "RangeError,RangeError,2,2");

        let out = run_js(
            "const a = [1, 2, 3]; const ok1 = Reflect.defineProperty(a, 'length', { value: '1' }); const len1 = a.length; const ok2 = Reflect.defineProperty(a, 'length', { value: -0 });\n[ok1, len1, ok2, a.length].join(',');",
        );
        assert_eq!(out, "true,1,true,0");

        let out = run_js(
            "function F() {} const orig = F.prototype; const defOk = Reflect.defineProperty(F, 'prototype', { writable: false }); const d = Reflect.getOwnPropertyDescriptor(F, 'prototype'); F.prototype = {};\n[defOk, d.writable, Reflect.set(F, 'prototype', {}), Reflect.defineProperty(F, 'prototype', { writable: true }), Reflect.defineProperty(F, 'prototype', { value: {} }), Reflect.defineProperty(F, 'prototype', { value: orig }), F.prototype === orig].join(',');",
        );
        assert_eq!(out, "true,false,false,false,false,true,true");

        let out = run_js(
            "function F() {} const custom = { tag: 1 }; const defOk = Reflect.defineProperty(F, 'prototype', { value: custom, writable: false }); const d = Reflect.getOwnPropertyDescriptor(F, 'prototype');\n[defOk, d.value === custom, d.writable, Reflect.set(F, 'prototype', {}), F.prototype === custom].join(',');",
        );
        assert_eq!(out, "true,true,false,false,true");

        let out = run_js(
            "function F() {} Reflect.defineProperty(F, 'prototype', { writable: false }); const p = new Proxy(F, { get() { return {}; } }); let err = ''; try { p.prototype; } catch (e) { err = e.name; }\nerr;",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 7; }, configurable: true });\n[a.map((x) => x)[0], a.slice()[0], a.join(','), a.at(0), a.concat([3])[0]].join('|');",
        );
        assert_eq!(out, "7|7|7,2|7|7");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 7; }, configurable: true }); const seen = []; a.forEach((x) => seen.push(x));\n[seen.join(','), a.filter((x) => x > 5).join(','), a.reduce((s, x) => s + x), a.reduceRight((s, x) => s - x)].join('|');",
        );
        assert_eq!(out, "7,2|7|9|-5");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 7; }, configurable: true });\n[a.indexOf(7), a.lastIndexOf(7), a.includes(7), a.some((x) => x === 7), a.every((x) => x >= 2), a.find((x) => x > 5), a.findIndex((x) => x > 5)].join(',');",
        );
        assert_eq!(out, "0,0,true,true,true,7,0");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 7; }, configurable: true });\n[a.findLast((x) => x > 5), a.findLastIndex((x) => x > 5), a.toReversed().join(','), a.toSorted((x, y) => x - y).join(','), a.toSpliced(1, 0, 9).join(','), a.with(1, 8).join(',')].join('|');",
        );
        assert_eq!(out, "7|0|2,7|2,7|7,9,2|7,8");

        let out = run_js(
            "const a = [[1], 2]; Reflect.defineProperty(a[0], '0', { get() { return 7; }, configurable: true }); const b = [1]; Reflect.defineProperty(b, '0', { get() { return [5, 6]; }, configurable: true });\n[a.flat().join(','), b.flatMap((x) => x).join(','), [...b[0]].join(','), JSON.stringify(a)].join('|');",
        );
        assert_eq!(out, "7,2|5,6|5,6|[[7],2]");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { get() { return 7; }, configurable: true }); const vals = []; for (const v of a) vals.push(v); const sum = Reflect.apply((x, y) => x + y, null, a);\n[vals.join(','), sum].join('|');",
        );
        assert_eq!(out, "7,2|9");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-slice-getter' }; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 0; }, configurable: true });\na.slice()[0].x;",
        );
        assert_eq!(out, "kept-from-slice-getter");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-concat-getter' }; }, configurable: true }); const b = [0]; Reflect.defineProperty(b, '0', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 2; }, configurable: true });\na.concat(b)[0].x;",
        );
        assert_eq!(out, "kept-from-concat-getter");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '1', { get() { return { x: 'kept-from-to-reversed' }; }, configurable: true }); Reflect.defineProperty(a, '0', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 0; }, configurable: true });\na.toReversed()[0].x;",
        );
        assert_eq!(out, "kept-from-to-reversed");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '0', { get() { const o = { x: 'released-on-error' }; wr = new WeakRef(o); return o; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { throw new Error('boom'); }, configurable: true }); let err = ''; try { a.slice(); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { x: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "boom,true");

        let out = run_js(
            "const a = Object.freeze([1]); const ok = Reflect.set(a, '0', 2); const d = Reflect.getOwnPropertyDescriptor(a, '0');\n[ok, a[0], d.value, d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "false,1,1,false,true,false");

        let out = run_js(
            "const a = Object.freeze([1]); const ok0 = Reflect.set({}, '0', 2, a); const ok1 = Reflect.set({}, '1', 3, a); const okFoo = Reflect.set({}, 'foo', 4, a);\n[ok0, ok1, okFoo, a[0], a.length, 'foo' in a].join(',');",
        );
        assert_eq!(out, "false,false,false,1,1,false");

        let out = run_js(
            "const a = Object.freeze([1]); const r = {}; const ok = Reflect.set(a, '0', 2, r);\n[ok, a[0], '0' in r].join(',');",
        );
        assert_eq!(out, "false,1,false");

        let out = run_js(
            "const a = [0]; Reflect.defineProperty(a, '0', { get() { a.push(2); return 1; }, configurable: true });\n[...a].join(',');",
        );
        assert_eq!(out, "1,2");

        let out = run_js(
            "const a = [0, 99]; let secondRead = false; Reflect.defineProperty(a, '0', { get() { a.length = 1; return 1; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { secondRead = true; return 2; }, configurable: true });\n[[...a].join(','), secondRead].join('|');",
        );
        assert_eq!(out, "1|false");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { a.push(3); return { x: 'kept-from-spread-getter' }; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 2; }, configurable: true }); const res = [...a];\n[res[0].x, res[1], res[2]].join(',');",
        );
        assert_eq!(out, "kept-from-spread-getter,2,3");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-values-getter' }; }, enumerable: true, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 0; }, enumerable: true, configurable: true });\nObject.values(a)[0].x;",
        );
        assert_eq!(out, "kept-from-values-getter");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-entries-getter' }; }, enumerable: true, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 0; }, enumerable: true, configurable: true }); const e = Object.entries(a);\n[e[0][0], e[0][1].x].join(':');",
        );
        assert_eq!(out, "0:kept-from-entries-getter");

        let out = run_js_with_gc(
            "const o = {}; Reflect.defineProperty(o, 'a', { get() { return { x: 'kept-obj-entry' }; }, enumerable: true }); Reflect.defineProperty(o, 'b', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 2; }, enumerable: true });\n[Object.values(o)[0].x, Object.entries(o)[0][1].x].join('|');",
        );
        assert_eq!(out, "kept-obj-entry|kept-obj-entry");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '0', { get() { const o = { x: 'released-on-values-error' }; wr = new WeakRef(o); return o; }, enumerable: true, configurable: true }); Reflect.defineProperty(a, '1', { get() { throw new Error('boom'); }, enumerable: true, configurable: true }); let err = ''; try { Object.entries(a); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { x: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "boom,true");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-shift-getter' }; }, set() {}, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 0; }, configurable: true });\na.shift().x;",
        );
        assert_eq!(out, "kept-from-shift-getter");

        let out = run_js_with_gc(
            "let stored; const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-reverse-lower' }; }, set() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } }, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'upper-' + i }; } return 9; }, set(v) { stored = v; }, configurable: true }); a.reverse();\nstored.x;",
        );
        assert_eq!(out, "kept-from-reverse-lower");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '0', { get() { const o = { x: 'released-on-shift-error' }; wr = new WeakRef(o); return o; }, set() {}, configurable: true }); Reflect.defineProperty(a, '1', { get() { throw new Error('boom'); }, configurable: true }); let err = ''; try { a.shift(); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { x: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "boom,true");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '0', { get() { const o = { x: 'released-on-reverse-error' }; wr = new WeakRef(o); return o; }, set() {}, configurable: true }); Reflect.defineProperty(a, '1', { get() { throw new Error('boom'); }, configurable: true }); let err = ''; try { a.reverse(); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { x: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "boom,true");

        let out = run_js(
            "const a = [1]; Reflect.defineProperty(a, 'length', { writable: false }); let err = ''; try { a.splice(0, 1, 2); } catch (e) { err = e.name; }\n[err, a[0], a.length].join(',');",
        );
        assert_eq!(out, "TypeError,2,1");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, 'length', { writable: false }); let err = ''; try { a.pop(); } catch (e) { err = e.name; }\n[err, a[0], a[1] === undefined, a.length].join(',');",
        );
        assert_eq!(out, "TypeError,1,true,2");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, 'length', { writable: false }); let err = ''; try { a.shift(); } catch (e) { err = e.name; }\n[err, a[0], a[1] === undefined, a.length].join(',');",
        );
        assert_eq!(out, "TypeError,2,true,2");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, 'length', { writable: false }); let err = ''; try { a.splice(0, 1); } catch (e) { err = e.name; }\n[err, a[0], a[1] === undefined, a.length].join(',');",
        );
        assert_eq!(out, "TypeError,2,true,2");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, 'length', { writable: false }); let e1 = '', e2 = ''; try { a.push(3); } catch (e) { e1 = e.name; } try { a.unshift(0); } catch (e) { e2 = e.name; }\n[e1, e2, a[0], a[1], a.length].join(',');",
        );
        assert_eq!(out, "TypeError,TypeError,1,2,2");

        let out = run_js(
            "const a = [[1], 2]; Reflect.defineProperty(a[0], '0', { get() { a[1] = 9; return 1; }, configurable: true });\na.flat().join(',');",
        );
        assert_eq!(out, "1,9");

        let out = run_js(
            "const log = []; const inner = [0]; Reflect.defineProperty(inner, '0', { get() { log.push('inner0'); return 'i'; }, configurable: true }); const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { log.push('outer0'); return inner; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { log.push('outer1'); return 'o'; }, configurable: true });\n[a.flat().join(','), log.join(',')].join('|');",
        );
        assert_eq!(out, "i,o|outer0,inner0,outer1");

        let out = run_js(
            "const a = [[1], 2]; Reflect.defineProperty(a[0], '0', { get() { a.length = 1; return 1; }, configurable: true }); const b = [[1], 2]; Reflect.defineProperty(b[0], '0', { get() { b.push(3); return 1; }, configurable: true });\n[a.flat().join(','), a.flat().length, b.flat().join(',')].join('|');",
        );
        assert_eq!(out, "1|1|1,2");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { const sub = [0, 0]; Reflect.defineProperty(sub, '0', { get() { return { x: 'kept-from-flat-nested' }; }, configurable: true }); Reflect.defineProperty(sub, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'nested-' + i }; } return 2; }, configurable: true }); return sub; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'outer-' + i }; } return 3; }, configurable: true }); const res = a.flat();\n[res[0].x, res[1], res[2]].join(',');",
        );
        assert_eq!(out, "kept-from-flat-nested,2,3");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '0', { get() { const o = { x: 'released-on-flat-error' }; wr = new WeakRef(o); return [o]; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { throw new Error('boom'); }, configurable: true }); let err = ''; try { a.flat(); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { x: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "boom,true");

        let out = run_js_with_gc(
            "const nt = new Proxy(function () {}, { get() { for (let i = 0; i < 64; i++) { const junk = { v: 'overwritten-' + i }; } return Object.prototype; } });\nReflect.construct(function (x) { this.x = x; }, { length: 1, get 0() { return { v: 'kept-construct-arg' }; } }, nt).x.v;",
        );
        assert_eq!(out, "kept-construct-arg");

        let out = run_js_with_gc(
            "let wr; const nt = new Proxy(function () {}, { get() { throw new Error('nt-boom'); } }); let err = ''; try { Reflect.construct(function () {}, { length: 1, get 0() { const o = { v: 'released-construct-arg' }; wr = new WeakRef(o); return o; } }, nt); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { v: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "nt-boom,true");

        let out = run_js_with_gc(
            "const target = new Proxy((x) => x.v, { get apply() { for (let i = 0; i < 64; i++) { const junk = { v: 'overwritten-' + i }; } return undefined; } });\nReflect.apply(target, null, { length: 1, get 0() { return { v: 'kept-apply-arg' }; } });",
        );
        assert_eq!(out, "kept-apply-arg");

        let out = run_js_with_gc(
            "const trap = new Proxy((t, thisArg, argList) => argList[0].v, { get apply() { for (let i = 0; i < 64; i++) { const junk = { v: 'overwritten-' + i }; } return undefined; } }); const p = new Proxy(() => {}, { apply: trap });\np({ v: 'kept-proxy-trap-args' });",
        );
        assert_eq!(out, "kept-proxy-trap-args");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { v: 'overwritten-' + i }; } return 0; }, configurable: true });\na.reduce((acc, x, i) => (i === 0 ? { v: 'kept-reduce-acc' } : acc), null).v;",
        );
        assert_eq!(out, "kept-reduce-acc");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { for (let i = 0; i < 64; i++) { const junk = { v: 'overwritten-' + i }; } return 0; }, configurable: true });\na.reduceRight((acc, x, i) => (i === 1 ? { v: 'kept-reduce-right-acc' } : acc), null).v;",
        );
        assert_eq!(out, "kept-reduce-right-acc");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '1', { get() { throw new Error('reduce-boom'); }, configurable: true }); let err = ''; try { a.reduce((acc, x, i) => { const o = { v: 'released-reduce-acc' }; wr = new WeakRef(o); return o; }, null); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { v: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "reduce-boom,true");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '0', { get() { throw new Error('reduce-right-boom'); }, configurable: true }); let err = ''; try { a.reduceRight((acc, x, i) => { const o = { v: 'released-reduce-right-acc' }; wr = new WeakRef(o); return o; }, null); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { v: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "reduce-right-boom,true");

        let out = run_js(
            "let box = 0; let recvOk = false; const a = [0]; Reflect.defineProperty(a, '0', { set(v) { box = v; recvOk = this === a; }, configurable: true }); Object.freeze(a); a[0] = 7;\n[box, recvOk, Reflect.getOwnPropertyDescriptor(a, '0').configurable, Reflect.set(a, '0', 11), box].join(',');",
        );
        assert_eq!(out, "7,true,false,true,11");

        let out = run_js(
            "let box = 0; let recvOk = false; const a = [0]; Reflect.defineProperty(a, 'foo', { set(v) { box = v; recvOk = this === a; }, configurable: true }); Object.freeze(a); a.foo = 9;\n[box, recvOk].join(',');",
        );
        assert_eq!(out, "9,true");

        let out = run_js(
            "const a = [1, 2]; Reflect.defineProperty(a, '0', { value: 3, writable: true, configurable: true }); Object.freeze(a); a[0] = 99; a[1] = 88; a[2] = 77; a.foo = 66; a.length = -1;\n[a[0], a[1], a.length, 'foo' in a].join(',');",
        );
        assert_eq!(out, "3,2,2,false");

        let out = run_js(
            "const sym = Symbol('k'); const m = new Map(); const p = new Proxy(m, {}); const ok1 = Reflect.set(p, 'tag', 1); const v1 = m.tag; p.tag = 2; p[sym] = 42; const okSym = Reflect.set(p, sym, 99);\n[ok1, v1, m.tag, p.tag, okSym, m[sym], Object.keys(p).join('|')].join(':');",
        );
        assert_eq!(out, "true:1:2:2:true:99:tag");

        let out = run_js(
            "const m = new Map(); const defOk = Reflect.defineProperty(m, 'ro', { value: 9, writable: false, enumerable: false, configurable: false }); const p = new Proxy(m, {}); const pGet = new Proxy(m, { get() { return 10; } }); let err = ''; try { pGet.ro; } catch (e) { err = e.name; }\n[defOk, Reflect.set(p, 'ro', 10), Reflect.set({}, 'ro', 10, m), m.ro, Reflect.getOwnPropertyDescriptor(m, 'ro').writable, err].join(',');",
        );
        assert_eq!(out, "true,false,false,9,false,TypeError");

        let out = run_js(
            "const s = new Set([1]); const p = new Proxy(s, {}); p.tag = 'ok'; const ok2 = Reflect.set(p, 'tag', 'next');\n[s.tag, p.tag, ok2, Reflect.getOwnPropertyDescriptor(s, 'tag').value, Object.keys(p).join('|')].join(':');",
        );
        assert_eq!(out, "next:next:true:next:tag");

        let out = run_js(
            "let e; try { null.x; } catch (err) { e = err; } const p = new Proxy(e, {}); p.code = 500; const r1 = Reflect.set(p, 'message', 'changed'); const d = Reflect.getOwnPropertyDescriptor(e, 'message'); const r2 = Reflect.set(p, 'message', 'again');\n[e.code, p.code, r1, d.value, d.writable, d.enumerable, d.configurable, r2, e.message].join(':');",
        );
        assert_eq!(out, "500:500:true:changed:true:false:true:true:again");

        let out = run_js(
            "const nf = Object.keys; const p = new Proxy(nf, {}); const ok1 = Reflect.set(p, 'tag', 7); p.tag = 8; const okName = Reflect.set(p, 'name', 'x');\n[ok1, nf.tag, p.tag, Reflect.getOwnPropertyDescriptor(nf, 'tag').value, okName, nf.name].join(':');",
        );
        assert_eq!(out, "true:8:8:8:false:keys");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-filter-getter' }; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 0; }, configurable: true });\na.filter(() => true)[0].x;",
        );
        assert_eq!(out, "kept-from-filter-getter");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '0', { get() { const o = { x: 'released-from-filter-error' }; wr = new WeakRef(o); return o; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { throw new Error('filter-boom'); }, configurable: true }); let err = ''; try { a.filter(() => true); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { x: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "filter-boom,true");

        let out = run_js_with_gc(
            "const a = [0, 0]; Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 0; }, configurable: true });\na.map((_, i) => (i === 0 ? { x: 'kept-from-map' } : 0))[0].x;",
        );
        assert_eq!(out, "kept-from-map");

        let out = run_js_with_gc(
            "const a = [0, 0]; let wr; Reflect.defineProperty(a, '1', { get() { throw new Error('map-boom'); }, configurable: true }); let err = ''; try { a.map(() => { const o = { x: 'released-from-map-error' }; wr = new WeakRef(o); return o; }); } catch (e) { err = e.message; } for (let i = 0; i < 64; i++) { const junk = { x: 'fill-' + i }; }\n[err, wr.deref() === undefined].join(',');",
        );
        assert_eq!(out, "map-boom,true");

        let out = run_js_with_gc(
            "const a = [0]; Reflect.defineProperty(a, '0', { get() { return { x: 'kept-from-find' }; }, configurable: true });\n[a.find(() => { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return true; }).x, a.findLast(() => { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return true; }).x].join('|');",
        );
        assert_eq!(out, "kept-from-find|kept-from-find");

        let out = run_js_with_gc(
            "const a = [0];\na.flatMap(() => { const sub = [0, 0]; Reflect.defineProperty(sub, '0', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return { x: 'kept-from-flat-map' }; }, configurable: true }); Reflect.defineProperty(sub, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 2; }, configurable: true }); return sub; })[0].x;",
        );
        assert_eq!(out, "kept-from-flat-map");

        let out = run_js(
            "const sym = Symbol('s'); function check(t) { let sOk = false, gOk = false, symOk = false; Reflect.defineProperty(t, 'x', { get() { gOk = this === t; return 7; }, set(v) { sOk = this === t && v === 1; }, configurable: true }); Reflect.defineProperty(t, sym, { set(v) { symOk = this === t && v === 2; }, configurable: true }); t.x = 1; const v = t.x; t[sym] = 2; return [sOk, gOk, v, symOk].join(':'); }\n[check(new Map()), check(new Set()), check(new Error('e')), check(Object.keys), check(() => {})].join('|');",
        );
        assert_eq!(
            out,
            "true:true:7:true|true:true:7:true|true:true:7:true|true:true:7:true|true:true:7:true"
        );

        let out = run_js(
            "const r = Proxy.revocable(function () {}, {}); const P = new Proxy(r.proxy, { construct() { return { x: 1 }; }, apply() { return 42; } }); const Q = new Proxy(r.proxy, {}); r.revoke(); let e1 = '', e2 = '', e3 = '', e4 = ''; try { new r.proxy(); } catch (e) { e1 = e.name; } try { r.proxy(); } catch (e) { e2 = e.name; } try { new Q(); } catch (e) { e3 = e.name; } try { Q(); } catch (e) { e4 = e.name; }\n[typeof r.proxy, typeof P, new P().x, P(), Reflect.construct(P, []).x, e1, e2, e3, e4].join(',');",
        );
        assert_eq!(
            out,
            "function,function,1,42,1,TypeError,TypeError,TypeError,TypeError"
        );

        let out = run_js(
            "const ra = Proxy.revocable(() => {}, {}); const Pa = new Proxy(ra.proxy, { apply() { return 99; }, construct() { return {}; } }); const ro = Proxy.revocable({}, {}); ra.revoke(); ro.revoke(); let err = ''; try { new Pa(); } catch (e) { err = e.name; }\n[typeof ra.proxy, typeof ro.proxy, Pa(), err].join(',');",
        );
        assert_eq!(out, "function,object,99,TypeError");

        let out = run_js(
            "const a = [1, 2]; const r = a.with({ valueOf() { a.length = 0; return 1; } }, 7);\n[r.length, r[0] === undefined, r[1]].join(',');",
        );
        assert_eq!(out, "2,true,7");

        let out = run_js(
            "const a = [1, 2, 3]; const r = a.with({ valueOf() { a.push(4); a[0] = 99; return 1; } }, 7);\n[r.length, r.join(',')].join('|');",
        );
        assert_eq!(out, "3|99,7,3");

        let out = run_js(
            "const a = [1, 2, 3]; const r = a.with({ valueOf() { Reflect.defineProperty(a, '0', { get() { return 42; }, configurable: true }); return 1; } }, 7);\n[r.length, r.join(',')].join('|');",
        );
        assert_eq!(out, "3|42,7,3");

        let out = run_js(
            "const a = [1, 2, 3, 4]; const r = a.toSpliced({ valueOf() { a.length = 1; return 2; } }, 1, 9);\n[r.length, r[0], r[1] === undefined, r[2], r[3] === undefined].join(',');",
        );
        assert_eq!(out, "4,1,true,9,true");

        let out = run_js(
            "const a = [1, 2, 3]; const r = a.toSpliced({ valueOf() { a.push(4, 5); return 1; } }, 1, 9);\n[r.length, r.join(',')].join('|');",
        );
        assert_eq!(out, "3|1,9,3");

        let out = run_js(
            "const a = [1, 2, 3]; a.copyWithin({ valueOf() { a.length = 0; return 1; } }, 0);\na.length;",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "const a = [1, 2, 3]; a.copyWithin(0, { valueOf() { a.length = 1; return 1; } }, 3);\n[a.length, a[0] === undefined].join(',');",
        );
        assert_eq!(out, "1,true");

        let out = run_js_with_gc(
            "const a = [0, 0]; const rep = { x: 'kept-with-rep' }; const r = a.with({ valueOf() { Reflect.defineProperty(a, '0', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return { x: 'kept-with-elem' }; }, configurable: true }); return 1; } }, rep);\n[r[0].x, r[1].x].join(',');",
        );
        assert_eq!(out, "kept-with-elem,kept-with-rep");

        let out = run_js_with_gc(
            "const a = [0, 0]; const r = a.toSpliced({ valueOf() { Reflect.defineProperty(a, '0', { get() { return { x: 'kept-spliced-0' }; }, configurable: true }); Reflect.defineProperty(a, '1', { get() { for (let i = 0; i < 64; i++) { const junk = { x: 'overwritten-' + i }; } return 2; }, configurable: true }); return 1; } }, 0, { x: 'kept-spliced-ins' });\n[r[0].x, r[1].x, r[2]].join(',');",
        );
        assert_eq!(out, "kept-spliced-0,kept-spliced-ins,2");

        let out = run_js(
            "const v = Array.prototype.values.call({ length: -1, 0: 7 }).next(); const k = Array.prototype.keys.call({ length: -1, 0: 7 }).next(); const e = Array.prototype.entries.call({ length: -1, 0: 7 }).next();\n[v.done, k.done, e.done].join(',');",
        );
        assert_eq!(out, "true,true,true");

        let out = run_js(
            "const v = Array.prototype.values.call({ length: 4294967296, 0: 7 }).next(); const k = Array.prototype.keys.call({ length: 4294967296, 0: 7 }).next(); const e = Array.prototype.entries.call({ length: 4294967296, 0: 7 }).next();\n[v.value, v.done, k.value, k.done, e.value.join(':'), e.done].join(',');",
        );
        assert_eq!(out, "7,false,0,false,0:7,false");

        let out = run_js(
            "const a = Array.prototype.values.call({ length: NaN, 0: 7 }).next(); const b = Array.prototype.values.call({ length: -Infinity, 0: 7 }).next(); const c = Array.prototype.values.call({ length: Infinity, 0: 7 }).next(); const d = Array.prototype.values.call({ length: { valueOf() { return 1; } }, 0: 42 }).next();\n[a.done, b.done, c.value, c.done, d.value, d.done].join(',');",
        );
        assert_eq!(out, "true,true,7,false,42,false");

        let out = run_js(
            "let e1 = '', e2 = ''; try { Array.prototype.values.call({ length: { valueOf() { throw new RangeError('boom'); } }, 0: 7 }).next(); } catch (e) { e1 = e.name + ':' + e.message; } try { Array.prototype.values.call({ length: Symbol('s'), 0: 7 }).next(); } catch (e) { e2 = e.name; }\n[e1, e2].join('|');",
        );
        assert_eq!(out, "RangeError:boom|TypeError");

        let out = run_js_with_temp_root_gc(
            "const p = new Proxy({}, { get defineProperty() { for (let i = 0; i < 64; i++) { const junk = {}; } return Reflect.defineProperty; } }); Reflect.set(p, 'x', 1);\np.x;",
        );
        assert_eq!(out, "1");

        let out = run_js_with_temp_root_gc(
            "const p = new Proxy({ x: 0 }, { get defineProperty() { for (let i = 0; i < 64; i++) { const junk = {}; } return Reflect.defineProperty; } }); Reflect.set(p, 'x', 2);\np.x;",
        );
        assert_eq!(out, "2");

        let out = run_js_with_temp_root_gc(
            "const t = { x: 0 }; const p = new Proxy(t, { getOwnPropertyDescriptor() { return { value: 0, configurable: true, get writable() { for (let i = 0; i < 64; i++) { const junk = {}; } return true; } }; } }); Reflect.set(p, 'x', 3);\nt.x;",
        );
        assert_eq!(out, "3");

        let out = run_js_with_temp_root_gc(
            "const p = new Proxy({}, { get defineProperty() { for (let i = 0; i < 64; i++) { const junk = {}; } throw new Error('boom'); } }); let err = ''; try { Reflect.set(p, 'x', 1); } catch (e) { err = e.message; }\nerr;",
        );
        assert_eq!(out, "boom");

        let out = run_js_with_temp_root_gc(
            "const p = new Proxy({}, { ownKeys() { return { get length() { for (let i = 0; i < 64; i++) { const junk = {}; } return 2; }, 0: 'a', 1: 'b' }; } });\nReflect.ownKeys(p).join(',');",
        );
        assert_eq!(out, "a,b");

        let out = run_js(
            "let log = ''; class B {} class D extends B { constructor() { log += 'D'; super(); } } function Base() {} const N = new Proxy(Base, { get(t, k) { log += 'P'; return t[k]; } }); const r = Reflect.construct(D, [], N); const order = log;\n[order, r instanceof Base, Object.getPrototypeOf(r) === Base.prototype, Object.getPrototypeOf(r) === N.prototype].join(',');",
        );
        assert_eq!(out, "DP,true,true,true");

        let out = run_js(
            "class B {} class D extends B { constructor() { super(); } } function N() {} const r = Reflect.construct(D, [], N);\n[r instanceof N, r instanceof D, Object.getPrototypeOf(r) === N.prototype].join(',');",
        );
        assert_eq!(out, "true,false,true");

        let out = run_js(
            "let log = ''; class A { constructor() { log += 'A'; } } class B extends A { constructor() { log += 'B'; super(); } } class C extends B { constructor() { log += 'C'; super(); } } const N = new Proxy(function () {}, { get(t, k) { log += 'P'; return t[k]; } }); const r = Reflect.construct(C, [], N); const order = log;\n[order, Object.getPrototypeOf(r) === N.prototype].join(',');",
        );
        assert_eq!(out, "CBPA,true");

        let out = run_js(
            "let log = ''; class B {} class D extends B { constructor() { log += 'D'; return { ok: 1 }; } } const N = new Proxy(function () {}, { get(t, k) { log += 'P'; return t[k]; } }); const r = Reflect.construct(D, [], N);\n[log, r.ok].join(',');",
        );
        assert_eq!(out, "D,1");

        let out = run_js(
            "let log = ''; class D extends Error { constructor() { log += 'D'; super('boom'); } } const N = new Proxy(function () {}, { get(t, k) { log += 'P'; return t[k]; } }); const r = Reflect.construct(D, [], N); const order = log;\n[order, r.message, Object.getPrototypeOf(r) === N.prototype].join(',');",
        );
        assert_eq!(out, "DP,boom,true");

        let out = run_js(
            "const log = []; class B { bx = (log.push('bx'), 1); constructor() { log.push('B'); } } class D extends B { dx = (log.push('dx'), 2); constructor() { log.push('D1'); super(); log.push('D2'); } } const N = new Proxy(function () {}, { get(t, k) { if (k === 'prototype') log.push('P'); return t[k]; } }); const r = Reflect.construct(D, [], N); const order = log.join(',');\n[order, r.bx, r.dx, Object.getPrototypeOf(r) === N.prototype].join('|');",
        );
        assert_eq!(out, "D1,P,bx,B,dx,D2|1|2|true");

        let out = run_js_err_name("class B {} class D extends B { constructor() {} } new D();");
        assert_eq!(out, "ReferenceError");

        let out = run_js_err_name(
            "class B {} class D extends B { constructor() { super(); return 42; } } new D();",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "class A { constructor() { return new Map([['k', 7]]); } } class B extends A { constructor() { super(); } } const m = new B();\nm.get('k');",
        );
        assert_eq!(out, "7");

        let out = run_js(
            "class B {} class D extends B { constructor() { super(); } } const N = new Proxy(function () {}, { get() { return 42; } });\nObject.getPrototypeOf(Reflect.construct(D, [], N)) === Object.prototype;",
        );
        assert_eq!(out, "true");
    }

    fn run_js_with_gc(src: &str) -> String {
        let module = compile_source(src, "test.js").unwrap();
        let mut heap = Heap::new();
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        heap.alloc_since_gc = 0;
        heap.set_gc_threshold(24);
        let val = vm.run(&mut heap).unwrap();
        assert!(heap.gc_collections >= 2);
        if !heap.captured_output().is_empty() {
            heap.captured_output().join("\n")
        } else {
            heap.value_to_string(val)
        }
    }

    #[test]
    fn weak_collection_constructors() {
        let result =
            run_js("WeakSet.prototype.add = function(x) { this.item = x }; new WeakSet([3]).item");
        assert_eq!(result, "3");

        let result = run_js(
            "WeakMap.prototype.set = function(k, v) { this.sum = k + v }; new WeakMap([[2, 3]]).sum",
        );
        assert_eq!(result, "5");

        let result = run_js_err_name("WeakSet.prototype.add = null; new WeakSet([])");
        assert_eq!(result, "TypeError");

        let result = run_js(
            "let closed = false; function* items() { try { yield 1 } finally { closed = true } } try { new WeakSet(items()) } catch {} closed",
        );
        assert_eq!(result, "true");
    }

    #[test]
    fn collection_constructor_adders() {
        let result = run_js(
            "class M extends Map { set(k, v) { return super.set(k, v * 2); } }\nnew M([[1, 5]]).get(1);",
        );
        assert_eq!(result, "10");

        let result = run_js(
            "let n = 0; class S extends Set { add(v) { n++; return super.add(v); } }\nnew S([1, 2, 2]); n;",
        );
        assert_eq!(result, "3");

        let result = run_js(
            "let n = 0; class WS extends WeakSet { add(v) { n++; return super.add(v); } }\nnew WS([{}, {}]); n;",
        );
        assert_eq!(result, "2");

        let result = run_js(
            "let n = 0; class WM extends WeakMap { set(k, v) { n++; return super.set(k, v); } }\nnew WM([[{}, 1], [{}, 2]]); n;",
        );
        assert_eq!(result, "2");

        let result = run_js(
            "let n = 0; function F() {}\nF.prototype = { set(k, v) { n++; return this; }, __proto__: Map.prototype };\nconst m = Reflect.construct(Map, [[[1, 2]]], F); [n, m.size].join();",
        );
        assert_eq!(result, "1,0");

        let result =
            run_js_err_name("class N extends Map {}\nN.prototype.set = 1;\nnew N([[1, 2]]);");
        assert_eq!(result, "TypeError");

        let result = run_js(
            "let n = 0; Map.prototype.set = function (k, v) { n++; return this; };\nnew Map([[1, 2]]); n;",
        );
        assert_eq!(result, "1");

        let result = run_js("new Map([[1, 2]]).get(1);");
        assert_eq!(result, "2");

        let result =
            run_js("Object.getPrototypeOf(Reflect.construct(Set, [], Array)) === Array.prototype;");
        assert_eq!(result, "true");
    }

    #[test]
    fn weak_map_ephemeron_gc() {
        let out = run_js_with_gc(
            "const wm = new WeakMap(); const k = {}; (function () { wm.set(k, 'non-interned-prefix-' + 'weakmap-value'); })(); for (let i = 0; i < 64; i++) { const junk = 'reused-string-slot-padding-' + i; }\nwm.get(k);",
        );
        assert_eq!(out, "non-interned-prefix-weakmap-value");

        let out = run_js_with_gc(
            "const wm = new WeakMap(); const k = {}; (function () { wm.set(k, 9007199254740993n + 100n); })(); for (let i = 0; i < 64; i++) { const junk = 10000000000000000n + BigInt(i); }\nwm.get(k).toString();",
        );
        assert_eq!(out, "9007199254741093");

        let out = run_js_with_gc(
            "const wm = new WeakMap(); const k = {}; (function () { let x = 10; wm.set(k, { get v() { return x; }, set v(n) { x = n; } }); })(); for (let i = 0; i < 64; i++) { const junk = { a: i }; }\nwm.get(k).v = 42; wm.get(k).v;",
        );
        assert_eq!(out, "42");

        let out = run_js_with_gc(
            "class Box { #secret; constructor(v) { this.#secret = v; } read() { return this.#secret; } }\nconst wm = new WeakMap(); const k = {}; (function () { wm.set(k, new Box('ephemeron-private-field-payload')); })(); for (let i = 0; i < 64; i++) { const junk = 'junk-string-slot-fill-' + i; }\nwm.get(k).read();",
        );
        assert_eq!(out, "ephemeron-private-field-payload");

        let out = run_js_with_gc(
            "const wm = new WeakMap(); const k = {}; const sym = Symbol('s'); (function () { const o = {}; o[sym] = 'ephemeron-symbol-prop-payload'; wm.set(k, o); })(); for (let i = 0; i < 64; i++) { const junk = 'junk-string-slot-fill-' + i; }\nwm.get(k)[sym];",
        );
        assert_eq!(out, "ephemeron-symbol-prop-payload");

        let out = run_js_with_gc(
            "const wm = new WeakMap(); const k = {}; (function () { let n = 5; const tag = { label: 'ephemeron-upvalue-object' }; wm.set(k, () => tag.label + ':' + (++n)); })(); for (let i = 0; i < 64; i++) { const junk = { label: 'overwritten-' + i }; }\nwm.get(k)();",
        );
        assert_eq!(out, "ephemeron-upvalue-object:6");

        let out = run_js_with_gc(
            "const wm = new WeakMap(); const k = {}; (function () { const m = new Map(); m.set('a', { v: 'ephemeron-map-entry-payload' }); wm.set(k, m); })(); for (let i = 0; i < 64; i++) { const junk = { v: 'overwritten-' + i }; }\nwm.get(k).get('a').v;",
        );
        assert_eq!(out, "ephemeron-map-entry-payload");

        let out = run_js_with_gc(
            "const wm = new WeakMap(); const k = {}; (function () { const s = new Set(); s.add('ephemeron-set-entry-payload'); wm.set(k, s); })(); for (let i = 0; i < 64; i++) { const junk = 'junk-string-slot-fill-' + i; }\n[...wm.get(k)][0];",
        );
        assert_eq!(out, "ephemeron-set-entry-payload");

        let out = run_js_with_gc(
            "const wm1 = new WeakMap(); const wm2 = new WeakMap(); const k1 = {}; (function () { const k2 = {}; wm1.set(k1, k2); wm2.set(k2, { msg: 'ephemeron-chain-payload-ok' }); })(); for (let i = 0; i < 64; i++) { const junk = { msg: 'overwritten-' + i }; }\nwm2.get(wm1.get(k1)).msg;",
        );
        assert_eq!(out, "ephemeron-chain-payload-ok");

        let out = run_js_with_gc(
            "const wm1 = new WeakMap(); const k1 = {}; (function () { const inner = new WeakMap(); inner.set(k1, { msg: 'ephemeron-nested-wm-payload' }); wm1.set(k1, inner); })(); for (let i = 0; i < 64; i++) { const junk = { msg: 'overwritten-' + i }; }\nwm1.get(k1).get(k1).msg;",
        );
        assert_eq!(out, "ephemeron-nested-wm-payload");

        let out = run_js_with_gc(
            "const wm = new WeakMap(); let wr; (function () { const deadKey = {}; const deadVal = { tag: 'should-collect' }; wm.set(deadKey, deadVal); wr = new WeakRef(deadVal); })(); for (let i = 0; i < 64; i++) { const junk = { tag: 'fill-' + i }; }\nwr.deref() === undefined;",
        );
        assert_eq!(out, "true");
    }

    /// Runs `src` with frequent collections and returns the result and the number of
    /// shapes that the collections left.
    fn run_js_live_shapes(src: &str) -> (String, usize) {
        let module = compile_source(src, "test_shapes.js").unwrap();
        let mut heap = Heap::new();
        heap.set_gc_threshold(64);
        let mut vm = Vm::new(module, &mut heap);
        let val = vm.run(&mut heap).unwrap();
        assert!(heap.gc_collections > 0);
        (heap.value_to_string(val), heap.shapes.live_len())
    }

    #[test]
    fn computed_key_shape_gc() {
        let (out, shapes) = run_js_live_shapes(
            "for (let i = 0; i < 3000; i++) { const o = {}; o['k' + i] = i; } 'done';",
        );
        assert_eq!(out, "done");
        assert!(shapes < 1000);

        let (out, shapes) = run_js_live_shapes(
            "let sum = 0; for (let i = 0; i < 3000; i++) sum += JSON.parse('{\"u' + i + '\":' + i + '}')['u' + i]; sum;",
        );
        assert_eq!(out, "4498500");
        assert!(shapes < 1000);

        let (out, _) = run_js_live_shapes(
            "const live = {}; for (let i = 0; i < 300; i++) live['key' + i] = i; for (let j = 0; j < 2000; j++) { const o = {}; o['t' + j] = j; } Object.keys(live).length + live.key299 + live['key' + 7];",
        );
        assert_eq!(out, "606");

        let (out, _) = run_js_live_shapes(
            "const o = { a: 1, b: 2 }; let seen = ''; for (const k in o) { delete o[k]; for (let j = 0; j < 500; j++) ({})['x' + j] = j; seen += k; } seen;",
        );
        assert_eq!(out, "ab");

        let (out, _) = run_js_live_shapes(
            "const keys = Object.keys(JSON.parse('{\"p1\":1,\"p2\":2}')); for (let j = 0; j < 2000; j++) ({})['y' + j] = j; keys.join();",
        );
        assert_eq!(out, "p1,p2");
    }

    #[test]
    fn native_host_keeps_computed_keys() {
        let src = "for (let i = 0; i < 3000; i++) { const o = {}; o['k' + i] = i; } 'done';";
        let module = compile_source(src, "native_host.js").unwrap();
        let mut heap = Heap::new();
        heap.set_gc_threshold(64);
        let mut vm = Vm::new(module, &mut heap);
        vm.enter_native_host();
        vm.run(&mut heap).unwrap();
        vm.leave_native_host();
        assert!(heap.gc_collections > 0);
        assert!(heap.shapes.live_len() > 3000);
    }

    #[test]
    fn host_called_builtin_keeps_computed_keys() {
        use sje_runtime::JsInvoker;

        let src = "globalThis.each = Array.prototype.forEach; globalThis.arr = [1]; globalThis.cb = function () { for (let i = 0; i < 3000; i++) { const o = {}; o['k' + i] = i; } };";
        let module = compile_source(src, "host_builtin.js").unwrap();
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        vm.run(&mut heap).unwrap();
        let global = JsValue::from_obj_id(heap.global_obj);
        let global_get = |heap: &mut Heap, name: &str| {
            let key = heap.intern(name);
            heap.get_property(global, key).unwrap()
        };
        let (each, arr, cb) = (
            global_get(&mut heap, "each"),
            global_get(&mut heap, "arr"),
            global_get(&mut heap, "cb"),
        );
        heap.set_gc_threshold(64);
        vm.invoke(&mut heap, each, arr, &[cb]).unwrap();
        assert!(heap.gc_collections > 0);
        assert!(heap.shapes.live_len() > 3000);
    }

    #[test]
    fn coerced_short_string_gc_rooting() {
        let out = run_js_with_gc(
            "({ valueOf() { return 'x'.repeat(2); } }) + ({ valueOf() { for (let i = 0; i < 64; i++) String(i); return 1; } });",
        );
        assert_eq!(out, "xx1");

        let out = run_js_with_gc(
            "({ valueOf() { return '1' + '2'; } }) - ({ valueOf() { for (let i = 0; i < 64; i++) String(i); return 2; } });",
        );
        assert_eq!(out, "10");

        let out = run_js_with_gc(
            "({ valueOf() { return '1' + '2'; } }) | ({ valueOf() { for (let i = 0; i < 64; i++) String(i); return 3; } });",
        );
        assert_eq!(out, "15");

        let out = run_js_with_gc(
            "String.prototype.localeCompare.call({ toString() { return 'a' + 'b'; } }, { toString() { for (let i = 0; i < 64; i++) String(i); return 'ab'; } });",
        );
        assert_eq!(out, "0");

        let out = run_js_with_gc(
            "('a' + 'b' + 'a').replaceAll('a', (m, i, s) => { for (let j = 0; j < 64; j++) String(j); return s; });",
        );
        assert_eq!(out, "abababa");

        let out = run_js_with_gc(
            "/a/g[Symbol.replace]({ toString() { return 'a' + 'b' + 'a'; } }, (m, i, s) => { for (let j = 0; j < 64; j++) String(j); return s; });",
        );
        assert_eq!(out, "abababa");

        let out = run_js_with_gc(
            "/z/[Symbol.replace]({ toString() { return 'a' + 'b'; } }, { toString() { for (let i = 0; i < 64; i++) String(i); return 'q'; } });",
        );
        assert_eq!(out, "ab");

        let out = run_js_with_gc(
            "const r = /a/g; r.lastIndex = { valueOf() { for (let i = 0; i < 64; i++) String(i); return 0; } }; r.exec({ toString() { return 'a' + 'b'; } }).input;",
        );
        assert_eq!(out, "ab");

        let out = run_js_with_gc(
            "RegExp.prototype.toString.call({ get source() { return 'x'.repeat(2); }, get flags() { for (let i = 0; i < 64; i++) String(i); return 'g'; } });",
        );
        assert_eq!(out, "/xx/g");

        let out = run_js_with_gc(
            "Object.values({ get a() { return 'x'.repeat(2); }, get b() { for (let i = 0; i < 64; i++) String(i); return 'y'; } }).join(',');",
        );
        assert_eq!(out, "xx,y");

        let out = run_js_with_gc(
            "Object.entries({ get a() { return 'x'.repeat(2); }, get b() { for (let i = 0; i < 64; i++) String(i); return 'y'; } }).map(e => e.join(':')).join(',');",
        );
        assert_eq!(out, "a:xx,b:y");

        let out = run_js_with_gc(
            "new Map([{ get 0() { return 'x'.repeat(2); }, get 1() { for (let i = 0; i < 64; i++) String(i); return 42; } }]).get('xx');",
        );
        assert_eq!(out, "42");

        let out = run_js_with_gc(
            "const o = {}; Reflect.defineProperty(o, 'p', { get value() { return 'x'.repeat(2); }, get writable() { for (let i = 0; i < 64; i++) String(i); return true; } }); o.p;",
        );
        assert_eq!(out, "xx");

        let out = run_js_with_gc(
            "Reflect.apply((a, b) => a + b, null, { length: 2, get 0() { return 'x'.repeat(2); }, get 1() { for (let i = 0; i < 64; i++) String(i); return 'y'; } });",
        );
        assert_eq!(out, "xxy");

        let out = run_js_with_gc(
            "String.raw({ get raw() { return 'a' + 'b'; } }, { toString() { for (let i = 0; i < 64; i++) String(i); return '-'; } });",
        );
        assert_eq!(out, "a-b");

        let out = run_js_with_gc(
            "const s = Symbol(123456789); for (let i = 0; i < 64; i++) String(i); s.description;",
        );
        assert_eq!(out, "123456789");

        let out = run_js_with_gc(
            "const s = Symbol('x'.repeat(2)); for (let i = 0; i < 64; i++) String(i); String(s);",
        );
        assert_eq!(out, "Symbol(xx)");

        let out = run_js_with_gc(
            "let wr; (function () { wr = new WeakRef(Symbol('a' + 'b')); })(); for (let i = 0; i < 64; i++) String(i); wr.deref().description;",
        );
        assert_eq!(out, "ab");

        let out = run_js_with_gc(
            "Array.from([0, 1], v => { if (v) { for (let j = 0; j < 64; j++) String(j); } return 'x'.repeat(2); }).join(',');",
        );
        assert_eq!(out, "xx,xx");

        let out = run_js_with_gc(
            "[0, 1].map(v => { if (v) { for (let j = 0; j < 64; j++) String(j); } return 'x'.repeat(2); }).join(',');",
        );
        assert_eq!(out, "xx,xx");

        let out = run_js_with_gc(
            "[0, 1].flatMap(v => { if (v) { for (let j = 0; j < 64; j++) String(j); } return ['x'.repeat(2)]; }).join(',');",
        );
        assert_eq!(out, "xx,xx");

        let out = run_js_with_gc(
            "const a = ['x'.repeat(2), 'y'.repeat(2)]; a.filter((v, i) => { a[i] = null; for (let j = 0; j < 64; j++) String(j); return true; }).join(',');",
        );
        assert_eq!(out, "xx,yy");

        let out = run_js_with_gc(
            "const a = ['b'.repeat(2), 'a'.repeat(2)]; a.sort((x, y) => { a.length = 0; for (let j = 0; j < 64; j++) String(j); return x < y ? -1 : 1; }).join(',');",
        );
        assert_eq!(out, "aa,bb");

        let out = run_js_with_gc(
            "function* gen() { yield 'x'.repeat(2); for (let j = 0; j < 64; j++) String(j); yield 'y'.repeat(2); }\nArray.from(gen()).join(',');",
        );
        assert_eq!(out, "xx,yy");

        let out = run_js_with_gc(
            "[0, 1].values().map(v => { if (v) { for (let j = 0; j < 64; j++) String(j); } return 'x'.repeat(2); }).toArray().join(',');",
        );
        assert_eq!(out, "xx,xx");

        let out = run_js_with_gc(
            "JSON.stringify({ toJSON() { return { a: 'x'.repeat(2), get b() { for (let j = 0; j < 64; j++) String(j); return 'y'.repeat(2); } }; } });",
        );
        assert_eq!(out, "{\"a\":\"xx\",\"b\":\"yy\"}");

        let out = run_js_with_gc(
            "function* gen() { yield 'x'.repeat(2); for (let j = 0; j < 64; j++) String(j); yield 'y'.repeat(2); }\nArray.from(new Set(gen())).join(',');",
        );
        assert_eq!(out, "xx,yy");
    }

    #[test]
    fn array_push_length_and_native_dispatch() {
        let out = run_js(
            "const a = []; let r = 0; for (let i = 0; i < 64; i++) { r = a.push(i * 2); }\n`${r}:${a.length}:${a[0]}:${a[63]}`;",
        );
        assert_eq!(out, "64:64:0:126");

        let out = run_js("const a = [1]; `${a.push()}:${a.push(2, 3, 4)}:${a.join(',')}`;");
        assert_eq!(out, "1:4:1,2,3,4");

        let out = run_js_err("const a = Object.freeze([1, 2]); a.push(3)");
        assert_eq!(out, "TypeError");

        let out = run_js("`${[].length}:${[10, 20, 30].length}`;");
        assert_eq!(out, "0:3");

        let out = run_js(
            "`${''.length}:${'hello'.length}:${'한글'.length}:${'😀'.length}:${'a😀b'.length}`;",
        );
        assert_eq!(out, "0:5:2:2:4");

        let out = run_js("const a = [10, 20]; `${a.pop()}:${Math.max()}`;");
        assert_eq!(out, "20:-Infinity");

        let out = run_js("`${Math.abs(-42)}:${Number('123')}`;");
        assert_eq!(out, "42:123");

        let out = run_js("`${Math.max(3, 9)}:${'hello'.indexOf('l', 3)}`;");
        assert_eq!(out, "9:3");

        let out = run_js("`${Math.max(1, 5, 3)}:${Math.max(1, 5, 3, 9, 2)}`;");
        assert_eq!(out, "5:9");
    }

    #[test]
    fn array_extensibility() {
        let out = run_js(
            "let a = [1]; Object.preventExtensions(a); a[1] = 2; a.x = 3; a[0] = 4; [Object.isExtensible(a), a.length, a[0], a.x].join()",
        );
        assert_eq!(out, "false,1,4,");

        let out = run_js(
            "let a = [1]; Reflect.preventExtensions(a); [Reflect.isExtensible(a), Reflect.defineProperty(a, '1', { value: 2 }), Reflect.defineProperty(a, 'x', { value: 3 })].join()",
        );
        assert_eq!(out, "false,false,false");

        let out =
            run_js_err_name("'use strict'; let a = []; Object.preventExtensions(a); a.push(1);");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn failed_assignment() {
        let out = run_strict_err("const o = Object.freeze({ x: 1 }); o.x = 2");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const o = Object.preventExtensions({}); o.y = 1");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const o = { get x() { return 1; } }; o.x = 2");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const o = Object.freeze({ x: 1 }); o['x'] = 2");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const a = Object.freeze([1]); a[0] = 2");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const a = Object.preventExtensions([1]); a[1] = 2");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const o = Object.freeze({ x: 1 }); o.x += 1");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("'abc'.length = 1");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("Symbol().x = 1");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("(1).x = 1");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const s = new String('ab'); s.x = 1; if (s.x !== 1) throw 0");
        assert_eq!(out, "ok");

        let out = run_strict_err("new String('ab')[0] = 'c'");
        assert_eq!(out, "TypeError");

        let out =
            run_js_err("const o = Object.freeze({ x: 1 }); o.x = 2; o.y = 3; 'abc'.length = 1");
        assert_eq!(out, "ok");

        let out = run_js_err(
            "const o = Object.freeze({ x: 1 }); (function () { 'use strict'; o.x = 2; })()",
        );
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const a = [1, 2]; Object.freeze(a); a.length = -1");
        assert_eq!(out, "TypeError");

        let out = run_strict_err(
            "const a = [1]; a.length = { valueOf() { Object.defineProperty(a, 'length', { writable: false }); return 1; } }",
        );
        assert_eq!(out, "ok");

        let out = run_strict_err(
            "const a = [1]; a.length = { valueOf() { Object.defineProperty(a, 'length', { writable: false }); return 0; } }",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err("Object.assign(Object.freeze({ x: 1 }), { x: 2 })");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("Math.PI = 1");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Number, 'MAX_VALUE');\n[d.writable, d.enumerable, d.configurable].join()",
        );
        assert_eq!(out, "false,false,false");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Symbol, 'iterator');\n[d.writable, d.enumerable, d.configurable].join()",
        );
        assert_eq!(out, "false,false,false");

        let out = run_js(
            "'use strict'; let v; Object.defineProperty(Number.prototype, 'x', { set(n) { v = typeof this; } }); (1).x = 2; v",
        );
        assert_eq!(out, "number");
    }

    #[test]
    fn delete_keeps_property_order() {
        let out = run_js(
            "const o = {}; for (let i = 0; i < 40; i++) o['k' + i] = i; for (let i = 0; i < 40; i += 2) delete o['k' + i]; Object.keys(o).join();",
        );
        let odd: Vec<String> = (0..40)
            .filter(|i| i % 2 == 1)
            .map(|i| format!("k{i}"))
            .collect();
        assert_eq!(out, odd.join(","));

        let out = run_js(
            "const o = {}; for (let i = 0; i < 40; i++) o['k' + i] = i; for (let i = 0; i < 40; i += 2) delete o['k' + i]; o.k0 = 1; o.k4 = 1; Object.keys(o).slice(-3).join();",
        );
        assert_eq!(out, "k39,k0,k4");

        let out = run_js(
            "const o = {}; for (let i = 0; i < 40; i++) o['k' + i] = i; for (let i = 0; i < 40; i += 2) delete o['k' + i]; o.k0 = 1; let s = ''; for (const k in o) s = k; s;",
        );
        assert_eq!(out, "k0");

        let out =
            run_js("const o = { a: 1, b: 2, c: 3 }; delete o.c; o.c = 4; Object.keys(o).join();");
        assert_eq!(out, "a,b,c");

        let out =
            run_js("const o = { a: 1, b: 2, c: 3 }; delete o.a; o.a = 4; Object.keys(o).join();");
        assert_eq!(out, "b,c,a");
    }

    #[test]
    fn delete_many_properties() {
        let out = run_js(
            "const o = {}; const n = 200000; for (let i = 0; i < n; i++) o['k' + i] = i; for (let i = 0; i < n; i++) delete o['k' + i]; Object.keys(o).length;",
        );
        assert_eq!(out, "0");

        let out = run_js(
            "const o = {}; const n = 200000; for (let i = 0; i < n; i++) o['k' + i] = i; for (let i = n - 1; i >= 0; i--) delete o['k' + i]; Object.keys(o).length;",
        );
        assert_eq!(out, "0");
    }

    #[test]
    fn delete_operator() {
        let out = run_js("const o = {x: 1}; [delete o?.x, 'x' in o].join()");
        assert_eq!(out, "true,false");

        let out = run_js("let i = 0; [delete (null)?.[i++], i].join()");
        assert_eq!(out, "true,0");

        let out = run_js("const o = {a: {x: 1}}; delete o?.a.x; 'x' in o.a");
        assert_eq!(out, "false");

        let out = run_js("delete (null)?.a.x");
        assert_eq!(out, "true");

        let out = run_js("delete Object.freeze({x: 1})?.x");
        assert_eq!(out, "false");

        let out =
            run_js("[delete Object.prototype, delete 'abc'.length, delete [].length].join();");
        assert_eq!(out, "false,false,false");

        let out = run_js(
            "function f() {}\n[delete f.prototype, delete 'abc'[1], delete 'abc'[5]].join();",
        );
        assert_eq!(out, "false,false,true");

        let out = run_js_err_name("delete null.x");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("async function f() {}\ndelete f.prototype");
        assert_eq!(out, "ok");

        let out = run_strict_err("function* g() {}\ndelete g.prototype");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("async function* g() {}\ndelete g.prototype");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("class C {}\ndelete C.prototype");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const o = { m() {} };\nif (!delete o.m.prototype) throw 0");
        assert_eq!(out, "ok");

        let out = run_js(
            "const o = { m() {} };\no.m.prototype = 1; [delete o.m.prototype, o.m.hasOwnProperty('prototype')].join();",
        );
        assert_eq!(out, "true,false");

        let out = run_strict_err("const a = () => {};\nif (!delete a.prototype) throw 0");
        assert_eq!(out, "ok");

        let out = run_js("let n = 0; [delete (n++, n), n].join();");
        assert_eq!(out, "true,1");

        let out = run_js("const o = { x: 1 }; [delete (o.x), 'x' in o].join();");
        assert_eq!(out, "true,false");

        let out = run_strict_err("delete Object.prototype");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("delete [].length");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const k = 'length'; delete [][k]");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("delete 'abc'[1]");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("function f() {}\ndelete f.prototype");
        assert_eq!(out, "TypeError");

        let out = run_strict_err("const o = { x: 1 }; if (!delete o.x || 'x' in o) throw 0");
        assert_eq!(out, "ok");

        let out = run_strict_err("if (!delete 'abc'[5]) throw 0");
        assert_eq!(out, "ok");
    }

    #[test]
    fn object_spread() {
        let out = run_js("({ get x() { throw 1; }, ...{ x: 2 } }).x;");
        assert_eq!(out, "2");

        let out = run_js(
            "const obj = { set x(value) { throw 1; }, ...{ x: 2 } };\nconst desc = Object.getOwnPropertyDescriptor(obj, 'x');\n[desc.value, desc.writable, desc.enumerable, desc.configurable].join();",
        );
        assert_eq!(out, "2,true,true,true");

        let out = run_js("const key = Symbol();\n({ get [key]() {}, ...{ [key]: 2 } })[key];");
        assert_eq!(out, "2");

        let out = run_js("({ get 0() { return 1; }, ...[2] })[0];");
        assert_eq!(out, "2");

        let out = run_js("({ get 0() { return 1; }, ...'abc' })[0];");
        assert_eq!(out, "a");

        let out = run_js("({ get x() { return 1; }, ...new Proxy({ x: 2 }, {}) }).x;");
        assert_eq!(out, "2");
    }

    #[test]
    fn spread_arguments() {
        let out = run_js("function C(...a) { this.a = a; }\nnew C(...[1, 2]).a.join();");
        assert_eq!(out, "1,2");

        let out = run_js("function C(...a) { this.a = a; }\nnew C(0, ...'ab', 3).a.join();");
        assert_eq!(out, "0,a,b,3");

        let out = run_js(
            "class B { constructor(...a) { this.a = a; } }\nclass D extends B {}\nconst d = new D(...[4, 5]); [d.a.join(), d instanceof D].join();",
        );
        assert_eq!(out, "4,5,true");

        let out = run_js("new Date(...[2020, 0, 2]).getDate();");
        assert_eq!(out, "2");

        let out = run_js_err_name("new (() => {})(...[]);");
        assert_eq!(out, "TypeError");

        let out = run_js("let n = 0; try { new 1(...[n++]); } catch {}\nn;");
        assert_eq!(out, "1");
    }

    #[test]
    fn integrity_levels() {
        let out = run_js(
            "const f = function () {}; [Object.isExtensible(f), Object.isExtensible(Math.max), Object.isSealed(f), Object.isFrozen(f)].join()",
        );
        assert_eq!(out, "true,true,false,false");

        let out = run_js(
            "const f = function (a) {}; Object.preventExtensions(f); f.x = 1; Object.defineProperty(f, 'length', { value: 5 }); [Object.isExtensible(f), f.x, f.length, f.name].join()",
        );
        assert_eq!(out, "false,,5,f");

        let out = run_js(
            "const f = function () {}; const p = f.prototype; Object.freeze(f); f.prototype = {}; f.name = 'g'; [Object.isFrozen(f), f.prototype === p, f.name, Object.getOwnPropertyDescriptor(f, 'length').configurable].join()",
        );
        assert_eq!(out, "true,true,f,false");

        let out = run_js(
            "class C { static m() {} } Object.seal(C); [Object.isSealed(C), Object.isFrozen(C), delete C.m, Reflect.set(C, 'm', 1), C.m].join()",
        );
        assert_eq!(out, "true,false,false,true,1");

        let out = run_js(
            "const a = [1, 2]; Object.seal(a); a.x = 1; a[0] = 5; [Object.isSealed(a), Object.isFrozen(a), delete a[1], a[0], a.x, Reflect.getOwnPropertyDescriptor(a, '0').configurable].join()",
        );
        assert_eq!(out, "true,false,false,5,,false");

        let out = run_js(
            "const a = Array.prototype.map.call({ length: 2, 0: 'a' }, (x) => x); Object.seal(a); [Object.isSealed(a), 1 in a, Reflect.ownKeys(a).join(' ')].join()",
        );
        assert_eq!(out, "true,false,0 length");

        let out = run_js(
            "const a = Object.freeze([1]); [Object.seal(a) === a, Object.isFrozen(a), a[0]].join()",
        );
        assert_eq!(out, "true,true,1");

        let out = run_js(
            "const p = new Proxy(Object.freeze([1]), {}); [Object.freeze(p) === p, Object.seal(p) === p, Object.isFrozen(p)].join()",
        );
        assert_eq!(out, "true,true,true");

        let out = run_js(
            "const a = [1]; a.x = 2; Object.defineProperty(a, '0', { get() { return 3; } }); const p = new Proxy(Object.freeze(a), {}); [Object.freeze(p) === p, Object.isFrozen(p), a[0]].join()",
        );
        assert_eq!(out, "true,true,3");

        let out = run_js(
            "const a = [1]; a.x = 2; Object.freeze(a); [Reflect.defineProperty(a, '0', { value: 1, writable: false }), Reflect.defineProperty(a, 'x', { value: 2, configurable: false }), Reflect.defineProperty(a, '0', {})].join()",
        );
        assert_eq!(out, "true,true,true");

        let out = run_js(
            "const a = [1]; a.x = 2; Object.freeze(a); [Reflect.defineProperty(a, '0', { value: 5 }), Reflect.defineProperty(a, '0', { writable: true }), Reflect.defineProperty(a, '0', { enumerable: false }), Reflect.defineProperty(a, 'x', { value: 5 }), Reflect.defineProperty(a, '1', { value: 1 }), Reflect.defineProperty(a, 'y', { value: 1 }), a[0], a.x, a.length].join()",
        );
        assert_eq!(out, "false,false,false,false,false,false,1,2,1");

        let out = run_js(
            "const m = new Map(); m.a = 1; Object.seal(m); [Object.isExtensible(m), Object.isSealed(m), Object.isFrozen(m), delete m.a, Reflect.set(m, 'b', 1)].join()",
        );
        assert_eq!(out, "false,true,false,false,false");

        let out = run_js(
            "let e; try { null.x; } catch (err) { e = err; } Object.freeze(e); [Object.isFrozen(e), Reflect.set(e, 'message', 'x'), Reflect.ownKeys(e).length > 0].join()",
        );
        assert_eq!(out, "true,false,true");

        let out = run_esm(
            "import * as ns from './m.mjs'; Object.preventExtensions(ns); export default [Object.isExtensible(ns), Reflect.defineProperty(ns, 'extra', { value: 1 }), 'extra' in ns].join();",
            &[("m.mjs", "export const a = 1;")],
        );
        assert_eq!(out, "false,false,false");

        let out = run_js_err_name("Object.freeze(new Uint8Array(1));");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const ta = new Uint8Array(1); Object.preventExtensions(ta); [Object.isExtensible(ta), Object.isSealed(ta), Object.isFrozen(Object.freeze(new Uint8Array(0)))].join()",
        );
        assert_eq!(out, "false,false,true");

        let out = run_js(
            "const ta = new Uint8Array(new ArrayBuffer(4, { maxByteLength: 8 })); [Reflect.preventExtensions(ta), Object.isExtensible(ta)].join()",
        );
        assert_eq!(out, "false,true");

        let out = run_js(
            "const p = new Proxy(function () {}, {}); Object.freeze(p); [Object.isFrozen(p), Object.isExtensible(p)].join()",
        );
        assert_eq!(out, "true,false");

        let out = run_js_err_name(
            "Object.isExtensible(new Proxy({}, { isExtensible() { return false; } }));",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "Reflect.preventExtensions(new Proxy({}, { preventExtensions() { return true; } }));",
        );
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn array_property_keys() {
        let out = run_js("let a = [1, 2]; a['01'] = 3; [a[1], a['01'], a.length].join()");
        assert_eq!(out, "2,3,2");

        let out = run_js("let a = [1, 2]; a['1'] = 3; a[1]");
        assert_eq!(out, "3");

        let out = run_js(
            "let a = [1, 2]; delete a['01']; [a[1], '01' in a, Object.hasOwn(a, '01')].join()",
        );
        assert_eq!(out, "2,false,false");

        let out = run_js(
            "let a = []; a['4294967295'] = 4; [a.length, a[4294967295], Object.hasOwn(a, '4294967295')].join()",
        );
        assert_eq!(out, "0,4,true");

        let out = run_js(
            "let a = []; a['9007199254740990'] = 7; [a.length, a['9007199254740990']].join()",
        );
        assert_eq!(out, "0,7");

        let out = run_js_err_name("let a = []; a[2 ** 31] = 1;");
        assert_eq!(out, "RangeError");

        let out = run_js(
            "const a = [1]; a.x = 2; [a.hasOwnProperty('0'), a.hasOwnProperty(0), a.hasOwnProperty('length'), a.hasOwnProperty('x')].join()",
        );
        assert_eq!(out, "true,true,true,true");

        let out = run_js("const a = [1]; [a.hasOwnProperty('1'), a.hasOwnProperty('push')].join()");
        assert_eq!(out, "false,false");

        let out = run_js(
            "const s = Symbol('s'); const a = []; a[s] = 1; Object.prototype.hasOwnProperty.call(a, s)",
        );
        assert_eq!(out, "true");
    }

    #[test]
    fn array_holes() {
        let out = run_js("const a = [0, , 2];\n[a.length, 1 in a, a.hasOwnProperty(1)].join(',');");
        assert_eq!(out, "3,false,false");

        let out = run_js("const a = [0, ...[1], , 3];\n[a.length, 2 in a, a[3]].join(',');");
        assert_eq!(out, "4,false,3");

        let out = run_js("const a = [0];\na.length = 3;\n[a.length, 1 in a].join(',');");
        assert_eq!(out, "3,false");

        let out = run_js("const a = [];\na[2] = 'x';\n[0 in a, 2 in a].join(',');");
        assert_eq!(out, "false,true");

        let out = run_js("const a = [1, 2, 3];\ndelete a[1];\n[a.length, 1 in a].join(',');");
        assert_eq!(out, "3,false");

        let out =
            run_js("const a = new Array(2);\n[a.length, 0 in a, a.hasOwnProperty('1')].join(',');");
        assert_eq!(out, "2,false,false");

        let out = run_js("const a = [0, , 2].slice();\n[a.length, 1 in a, a[2]].join(',');");
        assert_eq!(out, "3,false,2");

        let out = run_js(
            "const a = [];\na.length = 1;\nObject.defineProperty(a, '0', {});\n[Object.hasOwn(a, '0'), a[0]].join(',');",
        );
        assert_eq!(out, "true,");

        let out = run_js(
            "const a = [0, , 2];\nObject.defineProperty(a, '1', { value: 5 });\nconst d = Object.getOwnPropertyDescriptor(a, '1');\n[d.value, d.writable, d.enumerable, d.configurable].join(',');",
        );
        assert_eq!(out, "5,false,false,false");

        let out = run_js(
            "const a = [0, , 2];\nObject.preventExtensions(a);\n[Reflect.defineProperty(a, '1', { value: 5 }), 1 in a].join(',');",
        );
        assert_eq!(out, "false,false");

        let out =
            run_js("const keys = [];\nfor (const k in [1, , 3]) keys.push(k);\nkeys.join(',');");
        assert_eq!(out, "0,2");

        let out = run_js("const [x = 23] = [,];\nx;");
        assert_eq!(out, "23");

        let out = run_js(
            "function f(a) { return a === undefined; }\n[f(...[,]), Reflect.apply(f, null, [,])].join(',');",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "Array.prototype[0] = 'p';\nconst r = [[, 1].shift(), [, 1].indexOf('p'), [...[, 1]][0]].join(',');\ndelete Array.prototype[0];\nr;",
        );
        assert_eq!(out, "p,0,p");

        let out = run_js(
            "Array.prototype[1] = 'p';\nconst a = [0, , 2].slice();\ndelete Array.prototype[1];\n[a[1], a.hasOwnProperty(1)].join(',');",
        );
        assert_eq!(out, "p,true");

        let out = run_js("[Number(Array(1)), Number([,]), Number(Array(2))].join(',');");
        assert_eq!(out, "0,0,NaN");

        let out = run_js(
            "const a = [1, , 3];\n[Object.keys(a), Object.getOwnPropertyNames(a)].join(';');",
        );
        assert_eq!(out, "0,2;0,2,length");

        let out = run_js("JSON.stringify([Object.values([1, , 3]), Object.entries([1, , 3])]);");
        assert_eq!(out, "[[1,3],[[\"0\",1],[\"2\",3]]]");

        let out =
            run_js("const e = ['x', 1];\ndelete e[1];\nObject.fromEntries([e]).x === undefined;");
        assert_eq!(out, "true");

        let out = run_js(
            "Array.prototype[1] = 'p';\nconst o = Object.fromEntries([['x', , 2]]);\ndelete Array.prototype[1];\no.x;",
        );
        assert_eq!(out, "p");

        let out = run_js("JSON.stringify(Object.fromEntries(new Map([['a', 1]])));");
        assert_eq!(out, "{\"a\":1}");

        let out = run_js_err_name("Object.fromEntries(undefined);");
        assert_eq!(out, "TypeError");

        let out = run_js_with_temp_root_gc(
            "const input = [['a', 1], ['b', 2], ['c', 3]];\nObject.defineProperty(input[0], '1', { get() { input.length = 1; for (let i = 0; i < 64; i++) { const junk = {}; } return 1; } });\nObject.keys(Object.fromEntries(input)).join(',');",
        );
        assert_eq!(out, "a");
    }

    #[test]
    fn array_from() {
        let result = run_js_err_name("Array.from(null)");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("Array.from()");
        assert_eq!(result, "TypeError");

        let result = run_js_err_name("Array.from([], 1)");
        assert_eq!(result, "TypeError");

        let result =
            run_js("Array.from([1], function(x) { return x + this.offset }, {offset:2})[0]");
        assert_eq!(result, "3");

        let result = run_js("Array.from({length:1}, function() { return this.x }, {x:4})[0]");
        assert_eq!(result, "4");
    }

    #[test]
    fn array_prototype_generic_receivers() {
        let out = run_js("Array.prototype.map.call('ab', (_, i, o) => typeof o).join();");
        assert_eq!(out, "object,object");

        let out = run_js("Array.prototype.concat.call('x')[0] instanceof String;");
        assert_eq!(out, "true");

        let out = run_js("Array.prototype.reverse.call(3) instanceof Number;");
        assert_eq!(out, "true");

        let out = run_js_with_temp_root_gc("Array.prototype.map.call('ab', (x,i,o)=>o)[1][0]");
        assert_eq!(out, "a");

        let out = run_js("Array.prototype.reduce.call('ab', (a,v,i,o)=>i?a===o:o, null)");
        assert_eq!(out, "true");

        let out = run_js_err_name("Array.prototype.reverse.call('ab');");
        assert_eq!(out, "TypeError");

        let out = run_js("Array.prototype.join.call({ length: 2, 0: 'a', 1: 'b' });");
        assert_eq!(out, "a,b");

        let out = run_js("Array.prototype.map.call('ab', (c) => c + c).join('|');");
        assert_eq!(out, "aa|bb");

        let out = run_js(
            "const o = { length: 2, 0: 'x' }; const n = Array.prototype.push.call(o, 'y'); `${n}:${o.length}:${o[2]}`;",
        );
        assert_eq!(out, "3:3:y");

        let out = run_js(
            "const o = { length: 3, 0: 3, 1: 1, 2: 2 }; Array.prototype.sort.call(o); `${o[0]}${o[1]}${o[2]}`;",
        );
        assert_eq!(out, "123");

        let out = run_js(
            "const o = { length: 3, 0: 'a', 2: 'c' }; Array.prototype.reverse.call(o); `${o[0]}:${1 in o}:${o[2]}`;",
        );
        assert_eq!(out, "c:false:a");

        let out = run_js("Array.prototype.slice.call(new Proxy([1, 2, 3], {}), 1).join();");
        assert_eq!(out, "2,3");

        let out = run_js(
            "const s = { length: 1, 0: 'x', [Symbol.isConcatSpreadable]: true }; [1].concat(s, [2], 3).join();",
        );
        assert_eq!(out, "1,x,2,3");

        let out = run_js("[...Array.prototype.values.call({ length: 2, 0: 'p', 1: 'q' })].join();");
        assert_eq!(out, "p,q");

        let out = run_js(
            "const r = Array.prototype.map.call({ length: 2, 0: 'a' }, (x) => x); `${r.length}:${0 in r}:${1 in r}:${r.hasOwnProperty(1)}`;",
        );
        assert_eq!(out, "2:true:false:false");

        let out = run_js(
            "const a = Array.prototype.map.call({ length: 2, 1: 'own' }, (x) => x); Array.prototype[0] = 'inherited'; a.copyWithin(1, 0); delete Array.prototype[0]; a[1];",
        );
        assert_eq!(out, "inherited");

        let out = run_js(
            "const r = Array.prototype.slice.call({ length: 2, 1: 'b' }); `${r.length}:${0 in r}:${r[1]}`;",
        );
        assert_eq!(out, "2:false:b");

        let out = run_js(
            "const r = Array.prototype.splice.call({ length: 2, 1: 'b' }, 0, 2); `${r.length}:${0 in r}:${r[1]}`;",
        );
        assert_eq!(out, "2:false:b");

        let out = run_js_err_name("Array.prototype.forEach.call({ length: 1 }, 1);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Array.prototype.push.call({ length: 2 ** 53 - 1 }, 1);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Array.prototype.join.call(null);");
        assert_eq!(out, "TypeError");

        let out = run_js_with_temp_root_gc(
            "const o = { length: 2, get 0() { for (let j = 0; j < 64; j++) String(j); return 'x'.repeat(2); }, 1: 'y' }; Array.prototype.map.call(o, (v) => v + '!').join();",
        );
        assert_eq!(out, "xx!,y!");
    }

    #[test]
    fn collection_prototypes() {
        let out = run_js(
            "class K extends Array { first(){return this[0]} } const k = new K(1,2); [k instanceof K, k.first(), k.map(x=>x) instanceof K].join()",
        );
        assert_eq!(out, "true,1,true");

        let out = run_js("class S extends Set { get n(){return this.size} } new S([1]).n");
        assert_eq!(out, "1");

        let out = run_js("class M extends Map { get(){return 42} } new M().get()");
        assert_eq!(out, "42");

        let out = run_js("class F extends Function {} new F() instanceof F");
        assert_eq!(out, "true");

        let out = run_js("class A extends Array { *[Symbol.iterator](){yield 7} } [...new A()][0]");
        assert_eq!(out, "7");

        let out = run_js("class M extends Map { *[Symbol.iterator](){yield 8} } [...new M()][0]");
        assert_eq!(out, "8");

        let out = run_js("class S extends Set { *[Symbol.iterator](){yield 9} } [...new S()][0]");
        assert_eq!(out, "9");

        let out = run_js_err("[...Object.setPrototypeOf([], null)]");
        assert_eq!(out, "TypeError");

        let out = run_js("class K extends Array {} Reflect.construct(Array, [], K) instanceof K");
        assert_eq!(out, "true");

        let out = run_js("const a = []; a.__proto__ = {foo: 1}; a.foo");
        assert_eq!(out, "1");

        let out = run_js("const a = []; Object.setPrototypeOf(a, null); 'map' in a");
        assert_eq!(out, "false");
    }

    #[test]
    fn array_prototype_species_sort_and_to_string() {
        let out = run_js("[].constructor === Array && Array[Symbol.species] === Array;");
        assert_eq!(out, "true");

        let out = run_js(
            "const a = [1, 2]; a.constructor = { [Symbol.species]: function (n) { this.n = n; } }; a.map((x) => x).n;",
        );
        assert_eq!(out, "2");

        let out = run_js("[3, undefined, 10, 1].sort().join();");
        assert_eq!(out, "1,10,3,");

        let out = run_js(
            "let n = 0; const a = [3, 1, 2].map(x => ({ toString() { n++; if (n === 4) throw Error('fourth'); return String(x); } })); let r; try { a.sort(); r = n; } catch (e) { r = e.message; } r;",
        );
        assert_eq!(out, "fourth");

        let out =
            run_js("let n = 0; const a = [{ toString() { n++; return 'b'; } }]; a.sort(); n;");
        assert_eq!(out, "0");

        let out = run_js(
            "const o = n => ({ toString() { return n; } }); ['b', o('a'), 'c', o('0')].sort().join();",
        );
        assert_eq!(out, "0,a,b,c");

        let out = run_js("const a = [1, 2]; `${a.splice().length}:${a.length}`;");
        assert_eq!(out, "0:2");

        let out = run_js("Array.prototype.toString.call({ join: () => 'J' });");
        assert_eq!(out, "J");

        let out = run_js("const a = [1]; a.join = null; a.toString();");
        assert_eq!(out, "[object Array]");

        let out = run_js("['a', true, {}, 1, null].toLocaleString();");
        assert_eq!(out, "a,true,[object Object],1,");

        let out = run_js("Object.prototype.toLocaleString.call({ toString: () => 'T' });");
        assert_eq!(out, "T");

        let out = run_js_err_name("[{ toLocaleString: 1 }].toLocaleString();");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Object.prototype.toLocaleString.call(undefined);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const a = [1]; const p = new Proxy(a, {}); a.push(p); `${p.join()}|${a.join()}`;",
        );
        assert_eq!(out, "1,|1,1,");

        let out = run_js(
            "const o = { length: 2, 0: 'x' }; o[1] = o; o.toString = Array.prototype.toString; o.join = Array.prototype.join; Array.prototype.join.call(o);",
        );
        assert_eq!(out, "x,");

        let out = run_js("const a = [1]; a.push(a); a.toLocaleString();");
        assert_eq!(out, "1,");

        let out = run_js(
            "let t = true; const o = { length: 1, get 0() { if (t) { t = false; throw 1; } return 'x'; } }; try { Array.prototype.join.call(o); } catch {} Array.prototype.join.call(o);",
        );
        assert_eq!(out, "x");
    }

    #[test]
    fn array_prototype_properties() {
        let out = run_js("delete Array.prototype.every; [typeof [].every, 'every' in []].join();");
        assert_eq!(out, "undefined,false");

        let out = run_js(
            "Object.defineProperty(Array.prototype, 'map', { get() { return () => 'g'; } }); [1].map();",
        );
        assert_eq!(out, "g");

        let out = run_js(
            "const u = Array.prototype[Symbol.unscopables]; [Object.getPrototypeOf(u), Object.keys(u).length, u.flat, u.toSorted].join();",
        );
        assert_eq!(out, ",16,true,true");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Array.prototype, Symbol.unscopables); [d.writable, d.enumerable, d.configurable].join();",
        );
        assert_eq!(out, "false,false,true");
    }

    #[test]
    fn array_from_and_of() {
        let out = run_js(
            "function C() { this.c = 1; } const r = Array.from.call(C, [1, 2]); [r instanceof C, r.length, r[1]].join();",
        );
        assert_eq!(out, "true,2,2");

        let out = run_js(
            "function C(n) { this.n = n; } const r = Array.from.call(C, { length: 2, 0: 'a' }); [r.n, r.length, r[0]].join();",
        );
        assert_eq!(out, "2,2,a");

        let out = run_js(
            "function C(n) { this.n = n; } const r = Array.of.call(C, 'x'); [r instanceof C, r.n, r.length, r[0]].join();",
        );
        assert_eq!(out, "true,1,1,x");

        let out = run_js(
            "const r = Array.from({ length: 2 }); [r.length, 0 in r, Array.isArray(Array.of.call(undefined, 1))].join();",
        );
        assert_eq!(out, "2,true,true");

        let out = run_js(
            "const log = []; function* g() { log.push('next'); yield 1; log.push('next'); yield 2; } Array.from(g(), (v) => log.push('map')); log.join();",
        );
        assert_eq!(out, "next,map,next,map");

        let out = run_js(
            "let closed = false; const it = { [Symbol.iterator]() { return { next: () => ({ value: 1, done: false }), return() { closed = true; return {}; } }; } }; try { Array.from(it, () => { throw 1; }); } catch {} closed;",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "[Array.of.call(async function () {}, 1).length, Array.isArray(Array.from.call(function* () {}, [1]))].join();",
        );
        assert_eq!(out, "1,true");

        let out = run_js(
            "let called = false; function C() { called = true; } let name = ''; try { Array.from.call(C, { [Symbol.iterator]: 1 }); } catch (e) { name = e.name; } [name, called].join();",
        );
        assert_eq!(out, "TypeError,false");

        let out = run_js_with_temp_root_gc(
            "const g = (v) => { for (let j = 0; j < 64; j++) String(j); return 'x'.repeat(2) + v; }; [Array.from([1, , 3], g), Array.from({ length: 2, 0: 'a' }, g), Array.from(new Set(['s']), g)].join('|');",
        );
        assert_eq!(out, "xx1,xxundefined,xx3|xxa,xxundefined|xxs");

        let out = run_js_err_name("Array.from([], null);");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Array.from(null);");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn object_has_own_property() {
        let out = run_js(
            "function f() {}\nf.x = 1;\n[Object.hasOwn(f, 'x'), Object.hasOwn(f, 'length'), Object.hasOwn(f, 'y')].join();",
        );
        assert_eq!(out, "true,true,false");

        let out = run_js(
            "const a = Array.prototype.map.call({ length: 2, 1: 1 }, (x) => x);\n[Object.hasOwn(a, '0'), a.hasOwnProperty(1)].join();",
        );
        assert_eq!(out, "false,true");

        let out = run_js("Object.hasOwn('ab', '1');");
        assert_eq!(out, "true");

        let out = run_js("Object.prototype.hasOwnProperty.call('ab', 'length');");
        assert_eq!(out, "true");

        let out = run_js(
            "const m = new Map();\nm.x = 1;\n[Object.hasOwn(m, 'x'), m.hasOwnProperty('x')].join();",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "const p = new Proxy({}, { getOwnPropertyDescriptor: () => ({ value: 1, configurable: true }) });\n[Object.hasOwn(p, 'a'), Object.prototype.hasOwnProperty.call(p, 'a')].join();",
        );
        assert_eq!(out, "true,true");

        let out = run_js(
            "const s = Symbol();\nObject.hasOwn({ [s]: 1 }, { [Symbol.toPrimitive]: () => s });",
        );
        assert_eq!(out, "true");

        let out = run_js_err_name("Object.hasOwn(null, { toString() { throw new Error(); } });");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "Object.prototype.hasOwnProperty.call(null, { toString() { throw new RangeError(); } });",
        );
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn number_fixed_and_exponential_format() {
        assert_eq!(run_js("(25).toPrecision(1)"), "3e+1");

        assert_eq!(run_js("(-1.25).toPrecision(2)"), "-1.3");

        assert_eq!(run_js("(9.99).toPrecision(2)"), "10");

        assert_eq!(run_js("(1.005).toPrecision(3)"), "1.00");

        let out = run_js("(0.5).toFixed(0);");
        assert_eq!(out, "1");

        let out = run_js("(2.5).toFixed(0);");
        assert_eq!(out, "3");

        let out = run_js("(1.25).toFixed(1);");
        assert_eq!(out, "1.3");

        let out = run_js("(1.005).toFixed(2);");
        assert_eq!(out, "1.00");

        let out = run_js("(-0).toFixed(1);");
        assert_eq!(out, "0.0");

        let out = run_js("(-1.5).toFixed(0);");
        assert_eq!(out, "-2");

        let out = run_js("(1e21).toFixed(2);");
        assert_eq!(out, "1e+21");

        let out = run_js("NaN.toFixed(1);");
        assert_eq!(out, "NaN");

        let out = run_js_err_name("NaN.toFixed(Infinity);");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("(1).toFixed(Symbol());");
        assert_eq!(out, "TypeError");

        let out = run_js("(25).toExponential(0);");
        assert_eq!(out, "3e+1");

        let out = run_js("(-0).toExponential();");
        assert_eq!(out, "0e+0");

        let out = run_js("(-0).toExponential(1);");
        assert_eq!(out, "0.0e+0");

        let out = run_js("(0.00015).toExponential(1);");
        assert_eq!(out, "1.5e-4");

        let out = run_js_err_name("NaN.toExponential({ valueOf() { throw new SyntaxError(); } });");
        assert_eq!(out, "SyntaxError");
    }

    #[test]
    fn object_to_string_builtin_tags() {
        let out = run_js("typeof Object.prototype.valueOf.call(1);");
        assert_eq!(out, "object");

        let out = run_js_err_name("Object.prototype.valueOf.call(undefined);");
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const s = Symbol(); ({ [s]: 1 }).propertyIsEnumerable({ [Symbol.toPrimitive]() { return s; } });",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "delete Map.prototype[Symbol.toStringTag]; Object.prototype.toString.call(new Map());",
        );
        assert_eq!(out, "[object Object]");

        let out = run_js(
            "const r = Proxy.revocable([], { get() { r.revoke(); } }); Object.prototype.toString.call(r.proxy);",
        );
        assert_eq!(out, "[object Array]");

        let out = run_js("Object.prototype.toString.call(Math);");
        assert_eq!(out, "[object Math]");

        let out = run_js("Object.prototype.toString.call(JSON);");
        assert_eq!(out, "[object JSON]");

        let out = run_js(
            "const d = Object.getOwnPropertyDescriptor(Math, Symbol.toStringTag); [d.writable, d.enumerable, d.configurable].join();",
        );
        assert_eq!(out, "false,false,true");

        let out = run_js("Object.prototype.toString.call((function () { return arguments; })(1));");
        assert_eq!(out, "[object Arguments]");

        let out = run_js("Object.prototype.toString.call({ length: 0 });");
        assert_eq!(out, "[object Object]");
    }

    #[test]
    fn vm_proto_transition_and_global_ic_invalidation() {
        let out = run_js(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction step(p, d) { return p.add(d); }\nconst d = new Point(1, 2);\nlet p = new Point(0, 0);\nfor (let i = 0; i < 5; i++) p = step(p, d);\nPoint.prototype.add = function(o) { return new Point(this.x + o.x * 10, this.y + o.y * 10); };\np = step(p, d);\np.add = function(o) { return new Point(this.x - o.x, this.y - o.y); };\nconst q = step(p, d);\n[p.x, p.y, q.x, q.y].join(',');",
        );
        assert_eq!(out, "15,30,14,28");

        let out = run_js(
            "function Box(v) { this.v = v; }\nBox.prototype.read = function() { return this.v; };\nfunction callRead(b) { return b.read(); }\nfunction getRead(b) { return b.read; }\nconst b = new Box(3);\nconst r1 = callRead(b) + callRead(b);\nconst alt = { read() { return this.v * 10; } };\nObject.setPrototypeOf(b, alt);\nconst r2 = callRead(b);\nlet gets = 0;\nObject.defineProperty(alt, 'read', { get() { gets++; return function() { return this.v * 100; }; } });\nconst r3 = callRead(b);\nconst fn = getRead(b);\n[r1, r2, r3, gets, typeof fn].join(',');",
        );
        assert_eq!(out, "6,30,300,2,function");

        let out = run_js(
            "function Pair(x, y) { this.x = x; this.y = y; }\nconst a = new Pair(1, 2);\nconst b = new Pair(3, 4);\nlet setterHits = 0;\nObject.defineProperty(Pair.prototype, 'x', { set(v) { setterHits += v; }, get() { return -1; } });\nconst c = new Pair(5, 6);\n[a.x, b.x, c.x, c.y, setterHits, c.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(out, "1,3,-1,6,5,false");

        let out = run_js(
            "function Item(a, b) { this.a = a; this.b = b; }\nconst x1 = new Item(1, 2);\nconst x2 = new Item(3, 4);\nObject.defineProperty(Item.prototype, 'b', { value: 99, writable: false, configurable: true });\nconst x3 = new Item(5, 6);\n[x1.b, x2.b, x3.a, x3.b, x3.hasOwnProperty('b')].join(',');",
        );
        assert_eq!(out, "2,4,5,99,false");

        let out = run_js(
            "function Node(k) { this.k = k; }\nconst n1 = new Node(1);\nconst n2 = new Node(2);\nlet objSetter = 0;\nObject.defineProperty(Object.prototype, 'k', { set(v) { objSetter += v; }, get() { return 77; }, configurable: true });\nconst n3 = new Node(9);\ndelete Object.prototype.k;\nconst n4 = new Node(10);\n[n1.k, n2.k, typeof n3.k, n4.k, objSetter, n3.hasOwnProperty('k'), n4.hasOwnProperty('k')].join(',');",
        );
        assert_eq!(out, "1,2,undefined,10,9,false,true");

        let out = run_js(
            "function Bag(k) { this.k = k; }\nconst b1 = new Bag(1);\nconst b2 = new Bag(2);\nObject.defineProperty(Object.prototype, 'k', { value: 55, writable: false, configurable: true });\nconst b3 = new Bag(3);\ndelete Object.prototype.k;\n[b1.k, b2.k, b3.hasOwnProperty('k')].join(',');",
        );
        assert_eq!(out, "1,2,false");

        let out = run_js(
            "function Deep(x) { this.x = x; }\nconst d1 = new Deep(1);\nconst d2 = new Deep(2);\nlet deepHits = 0;\nconst mid = {};\nObject.defineProperty(mid, 'x', { set(v) { deepHits += v; } });\nObject.setPrototypeOf(Deep.prototype, mid);\nconst d3 = new Deep(7);\n[d1.x, d2.x, deepHits, d3.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(out, "1,2,7,false");

        let out = run_js(
            "function ProtoDel() {}\nProtoDel.prototype.m = function() { return 1; };\nfunction callM(o) { return typeof o.m === 'function' ? o.m() : -1; }\nconst p = new ProtoDel();\nconst a = callM(p) + callM(p);\ndelete ProtoDel.prototype.m;\nconst b = callM(p);\n[a, b].join(',');",
        );
        assert_eq!(out, "2,-1");

        let out = run_js(
            "function makeNull(v) { const o = Object.create(null); o.a = v; o.b = v + 1; return o; }\nconst o1 = makeNull(1);\nconst o2 = makeNull(10);\n[o1.a, o1.b, o2.a, o2.b].join(',');",
        );
        assert_eq!(out, "1,2,10,11");

        let out = run_js(
            "const ns = {}; Object.defineProperty(ns, 'v', { value: 1, writable: true, enumerable: false, configurable: true });\nfunction readV() { return ns.v; }\nconst a = readV() + readV();\nns.v = 5;\nconst b = readV();\nObject.defineProperty(ns, 'v', { get() { return 9; } });\n[a, b, readV()].join(',');",
        );
        assert_eq!(out, "2,5,9");

        let out = run_js(
            "function readFloor() { return Math.floor; }\nconst f = readFloor();\nMath.floor = 1;\nconst a = readFloor();\ndelete Math.floor;\n[f === readFloor(), a, readFloor()].join(',');",
        );
        assert_eq!(out, "false,1,");

        let out = run_js(
            "const a = { v: 1 }, b = { get v() { return 9; } };\nObject.defineProperty(a, 'v', { enumerable: false });\nfunction readV(o) { return o.v; }\n[readV(a), readV(b)].join(',');",
        );
        assert_eq!(out, "1,9");

        let out = run_js(
            "var G = 10;\nfunction readG() { return G; }\nconst r1 = readG() + readG();\nG = 25;\nconst r2 = readG() + readG();\nconst t1 = typeof missingGlobalVar;\nlet refErr = 0;\nfunction readMissing() { try { return missingGlobalVar; } catch (e) { refErr++; return -1; } }\nconst m1 = readMissing();\nconst m2 = readMissing();\neval('var missingGlobalVar = 42;');\nconst m3 = readMissing();\nconst t2 = typeof missingGlobalVar;\n[r1, r2, t1, refErr, m1, m2, m3, t2].join(',');",
        );
        assert_eq!(out, "20,50,undefined,2,-1,-1,42,number");

        let (out, gcs) = run_js_gc(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction readProp(o) { return o.tag; }\nfunction run(n) { let p = new Point(0, 0); const d = new Point(1, 2); for (let i = 0; i < n; i++) p = p.add(d); return p.x + p.y; }\nlet total = run(40);\nfor (let i = 0; i < 20; i++) { let proto = { tag: i }; let inst = Object.create(proto); total += readProp(inst); proto = null; inst = null; }\ntotal;",
            1,
        );
        assert_eq!(out, "310");
        assert!(gcs > 0);
    }

    #[test]
    fn packed_bytecode_lowering_and_specialization() {
        use crate::packed::{
            OP_ADD_LE_BACK, OP_BIT_OR_INT_IMM, OP_CALL_PUSH_1, OP_GE_JUMP_FALSE_FWD, OP_GET_LENGTH,
            OP_GT_INT_IMM_JUMP_FALSE_FWD, OP_GT_JUMP_FALSE_FWD, OP_INC_LE_BACK, OP_INC_LT_BACK,
            OP_INC_LT_INT_IMM_BACK, OP_JUMP_BACK, OP_JUMP_FWD, OP_MUL_INT_IMM, OP_ORIG,
            OP_REM_INT_IMM, OP_SHR_INT_IMM, PackedInstr,
        };

        assert_eq!(std::mem::size_of::<PackedInstr>(), 8);

        let prepare_ops = |src: &str| -> (Vec<Vec<u8>>, bool) {
            let module = compile_source(src, "packed_test.js").unwrap();
            let mut heap = Heap::new();
            let vm = Vm::new(module, &mut heap);
            let aligned = vm.prepared.packed_code.len() == vm.prepared.module.functions.len()
                && vm
                    .prepared
                    .packed_code
                    .iter()
                    .zip(&vm.prepared.module.functions)
                    .all(|(p, f)| {
                        p.len() == f.code.len() + 1 && p.last().is_some_and(|i| i.op() == OP_ORIG)
                    });
            let ops = vm
                .prepared
                .packed_code
                .iter()
                .map(|code| code[..code.len() - 1].iter().map(|i| i.op()).collect())
                .collect();
            (ops, aligned)
        };

        let has_op = |ops: &[Vec<u8>], target: u8| ops.iter().any(|f| f.contains(&target));

        let (ops, aligned) = prepare_ops(
            "function f(x) { let s = 0; for (let i = 0; i < 10; i++) { if (x > 4) s += 1; } return s; }\nf(5);",
        );
        assert!(aligned);
        assert!(has_op(&ops, OP_GT_INT_IMM_JUMP_FALSE_FWD));
        assert!(has_op(&ops, OP_INC_LT_INT_IMM_BACK));

        let (ops, aligned) = prepare_ops(
            "function f(x) { let s = 0; while (x > 0) { s += x; x -= 2; } return s; }\nf(6);",
        );
        assert!(aligned);
        assert!(has_op(&ops, OP_JUMP_BACK));

        let (ops, aligned) = prepare_ops(
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }\nf(10);",
        );
        assert!(aligned);
        assert!(has_op(&ops, OP_MUL_INT_IMM));
        assert!(has_op(&ops, OP_SHR_INT_IMM));
        assert!(has_op(&ops, OP_BIT_OR_INT_IMM));
        assert!(has_op(&ops, OP_INC_LT_BACK));

        let (ops, aligned) = prepare_ops(
            "function f(n) { let c = 0; for (let i = 0; i <= n; i++) c += i % 97; return c; }\nf(10);",
        );
        assert!(aligned);
        assert!(has_op(&ops, OP_REM_INT_IMM));
        assert!(has_op(&ops, OP_INC_LE_BACK));

        let (ops, aligned) = prepare_ops(
            "function f(n, step) { let s = 0; for (let j = 2; j <= n; j += step) s += j; return s; }\nf(10, 2);",
        );
        assert!(aligned);
        assert!(has_op(&ops, OP_ADD_LE_BACK));

        let (ops, aligned) = prepare_ops(
            "function f(a, b) { let r = 0; if (a > b) r = 1; else r = 2; return r; }\nf(3, 2);",
        );
        assert!(aligned);
        assert!(has_op(&ops, OP_GT_JUMP_FALSE_FWD));
        assert!(has_op(&ops, OP_JUMP_FWD));

        let (ops, aligned) =
            prepare_ops("function f(a, b) { if (a >= b) return 1; return 0; }\nf(2, 2);");
        assert!(aligned);
        assert!(has_op(&ops, OP_GE_JUMP_FALSE_FWD));

        let (ops, aligned) = prepare_ops(
            "function f(a, b) { const gt = a > b; if (gt) { return gt; } return gt; }\n[f(5, 2), f(1, 2)].join(',');",
        );
        assert!(aligned);
        assert!(!has_op(&ops, OP_GT_JUMP_FALSE_FWD));
        assert!(!has_op(&ops, OP_GT_INT_IMM_JUMP_FALSE_FWD));

        let run_live_gt = |call: &str| {
            run_js(&format!(
                "function f(a, b) {{ const gt = a > b; if (gt) return 'T:' + gt; return 'F:' + gt; }}\n{call}"
            ))
        };

        let out = run_live_gt("f(5, 2)");
        assert_eq!(out, "T:true");

        let out = run_live_gt("f(1, 2)");
        assert_eq!(out, "F:false");

        let out = run_live_gt("f(NaN, 2)");
        assert_eq!(out, "F:false");

        let run_live_imm = |call: &str| {
            run_js(&format!(
                "function f(x) {{ const gt = x > 4; if (gt) return 'T:' + gt; return 'F:' + gt; }}\n{call}"
            ))
        };

        let out = run_live_imm("f(5)");
        assert_eq!(out, "T:true");

        let out = run_live_imm("f(4)");
        assert_eq!(out, "F:false");

        let out = run_live_imm("f(NaN)");
        assert_eq!(out, "F:false");

        let run_try_gt = |call: &str| {
            run_js(&format!(
                "function f(a, b) {{ let gt = false; try {{ gt = a > b; if (gt) throw 'hit'; }} catch (e) {{ return e + ':' + gt; }} return 'ok:' + gt; }}\n{call}"
            ))
        };

        let out = run_try_gt("f(5, 2)");
        assert_eq!(out, "hit:true");

        let out = run_try_gt("f(1, 2)");
        assert_eq!(out, "ok:false");

        let run_gt_imm = |arg: &str| {
            run_js(&format!(
                "function gtImm(x) {{ if (x > 4) return 1; return 0; }}\ngtImm({arg})"
            ))
        };

        let out = run_gt_imm("5");
        assert_eq!(out, "1");

        let out = run_gt_imm("4.5");
        assert_eq!(out, "1");

        let out = run_gt_imm("4");
        assert_eq!(out, "0");

        let out = run_gt_imm("NaN");
        assert_eq!(out, "0");

        let out = run_gt_imm("Infinity");
        assert_eq!(out, "1");

        let out = run_gt_imm("-Infinity");
        assert_eq!(out, "0");

        let out = run_gt_imm("'5'");
        assert_eq!(out, "1");

        let out = run_gt_imm("5n");
        assert_eq!(out, "1");

        let run_gt = |args: &str| {
            run_js(&format!(
                "function gtReg(a, b) {{ if (a > b) return 1; return 0; }}\ngtReg({args})"
            ))
        };

        let out = run_gt("NaN, 1");
        assert_eq!(out, "0");

        let out = run_gt("1, NaN");
        assert_eq!(out, "0");

        let out = run_gt("NaN, NaN");
        assert_eq!(out, "0");

        let out = run_gt("3, 2");
        assert_eq!(out, "1");

        let run_ge = |args: &str| {
            run_js(&format!(
                "function geReg(a, b) {{ if (a >= b) return 1; return 0; }}\ngeReg({args})"
            ))
        };

        let out = run_ge("NaN, 0");
        assert_eq!(out, "0");

        let out = run_ge("0, NaN");
        assert_eq!(out, "0");

        let out = run_ge("0, 0");
        assert_eq!(out, "1");

        let out = run_ge("-1, 0");
        assert_eq!(out, "0");

        let (ops, aligned) =
            prepare_ops("function f(t, x) { return t.push(x); }\nconst a = []; f(a, 1);");
        assert!(aligned);
        assert!(has_op(&ops, OP_CALL_PUSH_1));

        let run_push = |body: &str| {
            run_js(&format!(
                "function doPush(target, x) {{ return target.push(x); }}\n{body}"
            ))
        };

        let out = run_push("const a = [];\nconst r = doPush(a, 3);\n`${r},${a[0]}`");
        assert_eq!(out, "1,3");

        let out = run_push(
            "const o = { items: [], push(x) { this.items.push(x * 10); return 100 + x; } };\nconst r = doPush(o, 4);\n`${r},${o.items[0]}`",
        );
        assert_eq!(out, "104,40");

        let out = run_push(
            "Array.prototype.push = function(x) { this.last = x; return 200 + x; };\nconst o = Object.create(Array.prototype);\nconst r = doPush(o, 5);\n`${r},${o.last}`",
        );
        assert_eq!(out, "205,5");

        let out = run_push(
            "Array.prototype.push = function(x) { return 42; };\nconst a = [];\n`${doPush(a, 1)},${a.length}`",
        );
        assert_eq!(out, "42,0");

        let out = run_push(
            "delete Array.prototype.push;\nconst a = [];\nlet err = '';\ntry { doPush(a, 1); } catch (e) { err = e.name; }\n`${err},${a.length}`",
        );
        assert_eq!(out, "TypeError,0");

        let out = run_push(
            "const a = [];\nArray.prototype.extra = 1;\ndoPush(a, 1);\nArray.prototype.push = function(x) { return 42; };\n`${doPush(a, 2)},${a.length}`",
        );
        assert_eq!(out, "42,1");

        let out = run_push(
            "let err = '';\ntry { doPush(Object.freeze([1]), 2); } catch (e) { err = e.name; }\nerr",
        );
        assert_eq!(out, "TypeError");

        let (ops, aligned) = prepare_ops("function len(x) { return x.length; }\nlen([1, 2]);");
        assert!(aligned);
        assert!(has_op(&ops, OP_GET_LENGTH));

        let run_len =
            |expr: &str| run_js(&format!("function len(x) {{ return x.length; }}\n{expr}"));

        let out = run_len("len([])");
        assert_eq!(out, "0");

        let out = run_len("len([1, 2, 3])");
        assert_eq!(out, "3");

        let out = run_len("len('')");
        assert_eq!(out, "0");

        let out = run_len("len('hello')");
        assert_eq!(out, "5");

        let out = run_len("len('😀')");
        assert_eq!(out, "2");

        let out = run_len("len({ length: 42 })");
        assert_eq!(out, "42");

        let out = run_len("len({ get length() { return 77; } })");
        assert_eq!(out, "77");

        let out = run_len("len(Object.create({ length: 88 }))");
        assert_eq!(out, "88");

        let out = run_len("len(new Uint8Array(5))");
        assert_eq!(out, "5");

        let out = run_len("function f() { return len(arguments); }\nf(1, 2, 3, 4)");
        assert_eq!(out, "4");

        let out = run_len("let err = '';\ntry { len(null); } catch (e) { err = e.name; }\nerr");
        assert_eq!(out, "TypeError");

        let (ops, aligned) = prepare_ops("const r = /ab+/g;\nr.test('abb');");
        assert!(aligned);
        assert!(has_op(&ops, OP_ORIG));

        let out = run_js("const r = /ab+/g;\ntypeof r");
        assert_eq!(out, "object");

        let out = run_js("const r = /ab+/g;\nr.test('abb')");
        assert_eq!(out, "true");

        let out = run_js("2 ** 5");
        assert_eq!(out, "32");

        let out = run_js("'a' in { a: 1 }");
        assert_eq!(out, "true");

        let wide_src = {
            let mut decls =
                String::from("function add1(x) { return x + 1; }\nfunction wide(seed) {\n");
            for i in 0..270 {
                decls.push_str(&format!("let v{i} = seed + {i};\n"));
            }
            decls.push_str("let sum = 0;\nfor (let i = 0; i < 3; i++) {\nif (v265 > 260) { sum += v0 + v255 + v269; }\n}\nconst obj = { x: v268 };\nconst called = add1(v267);\nconst arr = [];\narr.push(v266);\nreturn [sum, obj.x, v260 - v259, v261 * 2, called, arr[0]].join(',');\n}\nwide(10);");
            decls
        };
        let (ops, aligned) = prepare_ops(&wide_src);
        assert!(aligned);
        assert!(has_op(&ops, OP_ORIG));
        let out = run_js(&wide_src);
        assert_eq!(out, "1662,278,1,542,278,276");

        let run_gen = |driver: &str| {
            run_js(&format!(
                "function* gen(limit) {{ const log = []; try {{ for (let i = 0; i < limit; i++) {{ if (i > 1) log.push('gt:' + i); const sent = yield i * 10; log.push('s:' + sent); }} }} catch (e) {{ log.push('catch:' + e); yield -1; }} finally {{ log.push('fin'); }} return log.join('|'); }}\n{driver}"
            ))
        };

        let out = run_gen(
            "const g = gen(4);\n[g.next().value, g.next('a').value, g.next('b').value, g.next('c').value, g.next('d').value].join(',')",
        );
        assert_eq!(out, "0,10,20,30,s:a|s:b|gt:2|s:c|gt:3|s:d|fin");

        let out = run_gen(
            "const g = gen(4);\n[g.next().value, g.return('stop').value, g.next().done].join(',')",
        );
        assert_eq!(out, "0,stop,true");

        let out = run_gen(
            "const g = gen(4);\n[g.next().value, g.throw('boom').value, g.next().value].join(',')",
        );
        assert_eq!(out, "0,-1,catch:boom|fin");

        let run_aligned = |src: &str| -> (String, bool) {
            let module = compile_source(src, "eval_packed.js").unwrap();
            let mut heap = Heap::new();
            let mut vm = Vm::new(module, &mut heap);
            let val = vm.run(&mut heap).unwrap();
            let aligned = vm.prepared.packed_code.len() == vm.prepared.module.functions.len()
                && vm
                    .prepared
                    .packed_code
                    .iter()
                    .zip(&vm.prepared.module.functions)
                    .all(|(p, f)| {
                        p.len() == f.code.len() + 1
                            && p.last().is_some_and(|i| i.op() == crate::packed::OP_ORIG)
                    });
            (heap.value_to_string(val), aligned)
        };

        let (out, aligned) = run_aligned(
            "eval('const a = []; for (let i = 0; i < 6; i++) { if (i > 2) a.push(i); } a.length + \":\" + a.join(\"-\")')",
        );
        assert!(aligned);
        assert_eq!(out, "3:3-4-5");

        let (out, aligned) =
            run_aligned("new Function('x', 'if (x > 4) return x * 2; return x;')(5)");
        assert!(aligned);
        assert_eq!(out, "10");

        let (out, aligned) =
            run_aligned("new Function('x', 'if (x > 4) return x * 2; return x;')(3)");
        assert!(aligned);
        assert_eq!(out, "3");
    }

    #[test]
    fn vm_transition_store_proto_set_version_invalidation() {
        let run_js_inspect = |src: &str| -> (String, Vm, Heap) {
            let module = compile_source(src, "test.js").unwrap();
            let mut heap = Heap::new();
            let mut vm = Vm::new(module, &mut heap);
            let val = vm.run(&mut heap).unwrap();
            let out = heap.value_to_string(val);
            (out, vm, heap)
        };

        let out = run_js(
            "function setX(o, v) { o.x = v; }\nconst proto = {};\nconst a = Object.create(proto);\nconst b = Object.create(proto);\nsetX(a, 1);\nsetX(b, 2);\nlet hits = 0;\nObject.defineProperty(proto, 'x', { set(v) { hits += v; }, get() { return -1; } });\nconst c = Object.create(proto);\nsetX(c, 7);\n[a.x, b.x, c.x, hits, c.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(out, "1,2,-1,7,false");

        let out = run_js(
            "function setX(o, v) { o.x = v; }\nconst proto = {};\nconst a = Object.create(proto);\nconst b = Object.create(proto);\nsetX(a, 1);\nsetX(b, 2);\nObject.defineProperty(proto, 'x', { value: 42, writable: false, configurable: true });\nconst c = Object.create(proto);\nsetX(c, 9);\n[a.x, b.x, c.x, c.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(out, "1,2,42,false");

        let out = run_js(
            "function setX(o, v) { o.x = v; }\nconst proto = { x: 10 };\nconst a = Object.create(proto);\nconst b = Object.create(proto);\nsetX(a, 1);\nsetX(b, 2);\nObject.freeze(proto);\nconst c = Object.create(proto);\nsetX(c, 3);\n[a.x, b.x, c.x, a.hasOwnProperty('x'), b.hasOwnProperty('x'), c.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(out, "1,2,10,true,true,false");

        let out = run_js(
            "function setX(o, v) { o.x = v; }\nconst p1 = {};\nconst p2 = {};\nlet hits = 0;\nObject.defineProperty(p2, 'x', { set(v) { hits += v; } });\nconst a = Object.create(p1);\nconst b = Object.create(p1);\nsetX(a, 1);\nsetX(b, 2);\nconst c = Object.create(p1);\nObject.setPrototypeOf(c, p2);\nsetX(c, 5);\nconst d = Object.create(p1);\nReflect.setPrototypeOf(d, p2);\nsetX(d, 6);\n[a.x, b.x, hits, c.hasOwnProperty('x'), d.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(out, "1,2,11,false,false");

        let (out, vm, heap) = run_js_inspect(
            "function Holder(v) { this.x = v + 0; }\nconst h1 = new Holder(1);\nconst h2 = new Holder(2);\n[h1.x, h2.x].join(',');",
        );
        assert_eq!(out, "1,2");
        let has_active_transition = vm.prepared.vm_ics.iter().flatten().any(|ic| {
            matches!(
                *ic,
                VmIc::TransitionStore {
                    proto_set_version,
                    ..
                } if proto_set_version == heap.proto_set_version
            )
        });
        assert!(has_active_transition);

        let (out, vm, heap) = run_js_inspect(
            "function Holder(v) { this.x = v + 0; }\nconst h1 = new Holder(1);\nconst h2 = new Holder(2);\nconst proxy = new Proxy({}, {});\nObject.setPrototypeOf(Holder.prototype, proxy);\nconst h3 = new Holder(9);\n[h1.x, h2.x, h3.x].join(',');",
        );
        assert_eq!(out, "1,2,9");
        let has_active_transition = vm.prepared.vm_ics.iter().flatten().any(|ic| {
            matches!(
                *ic,
                VmIc::TransitionStore {
                    proto_set_version,
                    ..
                } if proto_set_version == heap.proto_set_version
            )
        });
        assert!(!has_active_transition);

        let (out, vm, heap) = run_js_inspect(
            "function Holder(v) { this.x = v + 0; }\nObject.defineProperty(Holder.prototype, 'y', { get() { return 0; } });\nconst h1 = new Holder(1);\nconst h2 = new Holder(2);\n[h1.x, h2.x].join(',');",
        );
        assert_eq!(out, "1,2");
        let has_active_transition = vm.prepared.vm_ics.iter().flatten().any(|ic| {
            matches!(
                *ic,
                VmIc::TransitionStore {
                    proto_set_version,
                    ..
                } if proto_set_version == heap.proto_set_version
            )
        });
        assert!(has_active_transition);

        let (out, vm, heap) = run_js_inspect(
            "function getM(o) { return o.m; }\nconst proto = { m: 1 };\nObject.defineProperty(proto, 'y', { get() { return 0; } });\nconst a = Object.create(proto);\n[getM(a), getM(a)].join(',');",
        );
        assert_eq!(out, "1,1");
        let has_attrs_proto_read = vm.prepared.vm_ics.iter().flatten().any(|ic| {
            matches!(
                *ic,
                VmIc::ProtoRead { attrs_version, .. } if attrs_version == heap.proto_set_version
            )
        });
        assert!(has_attrs_proto_read);

        let out = run_js(
            "function getM(o) { return o.m; }\nconst proto = { m: 1 };\nObject.defineProperty(proto, 'y', { get() { return 0; } });\nconst a = Object.create(proto);\nconst before = [getM(a), getM(a)];\nObject.defineProperty(proto, 'm', { get() { return 7; } });\n[...before, getM(a)].join(',');",
        );
        assert_eq!(out, "1,1,7");

        let (out, gcs) = run_js_gc(
            "function init(o, v) { o.x = v; }\nlet sum = 0;\nfor (let i = 0; i < 20; i++) {\n  let p = {};\n  let a = Object.create(p);\n  let b = Object.create(p);\n  init(a, i);\n  init(b, i + 1);\n  sum += a.x + b.x;\n  p = null;\n  a = null;\n  b = null;\n}\nlet intercepted = 0;\nfor (let i = 0; i < 20; i++) {\n  const fp = { x: 100 };\n  Object.freeze(fp);\n  const inst = Object.create(fp);\n  init(inst, i);\n  if (!inst.hasOwnProperty('x') && inst.x === 100) intercepted++;\n}\n[sum, intercepted].join(',');",
            1,
        );
        assert_eq!(out, "400,20");
        assert!(gcs > 0);
    }

    #[test]
    fn vm_pure_ctor_fast_path() {
        let run_inspect = |src: &str, ctor_name: &str| -> (String, bool, bool, bool) {
            let module = compile_source(src, "pure_ctor.js").unwrap();
            let mut heap = Heap::new();
            let mut vm = Vm::new(module, &mut heap);
            let val = vm.run(&mut heap).unwrap();
            let out = heap.value_to_string(val);
            let initialized = vm.prepared.pure_ctors_initialized;
            let fn_idx = vm
                .prepared
                .module
                .functions
                .iter()
                .position(|proto| vm.prepared.module.strings[proto.name_str as usize] == ctor_name)
                .unwrap();
            let ctor_idx = vm.prepared.pure_ctor_idx(fn_idx);
            let recognized = ctor_idx != NO_PURE_CTOR;
            let cached = recognized
                && vm.prepared.pure_ctors()[ctor_idx as usize].proto_set_version
                    == heap.proto_set_version;
            (out, initialized, recognized, cached)
        };

        let (out, initialized, recognized, cached) = run_inspect(
            "function Point(x, y) { this.x = x; this.y = y; }\n1 + 2;",
            "Point",
        );
        assert_eq!(out, "3");
        assert!(!initialized);
        assert!(!recognized);
        assert!(!cached);

        let (out, initialized, recognized, cached) = run_inspect(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nlet p = new Point(1, 2); const d = new Point(3, 4); for (let i = 0; i < 10; i++) p = p.add(d); [p.x, p.y, p instanceof Point, Object.keys(p).join(':')].join(',');",
            "Point",
        );
        assert_eq!(out, "31,42,true,x:y");
        assert!(initialized);
        assert!(recognized);
        assert!(cached);

        let out = run_js(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst a = new Point(5); const b = new Point(1, 2, 3, 4); const c = new Point();\n[a.x, String(a.y), b.x, b.y, String(c.x), String(c.y), Object.keys(a).join(':')].join(',');",
        );
        assert_eq!(out, "5,undefined,1,2,undefined,undefined,x:y");

        let out = run_js(
            "function Swap(a, b) { this.first = b; this.second = a; this.tag = 'ok'; this.flag = false; return this; }\nconst s = new Swap(10, 20); const t = new Swap(7); const z = new Swap();\n[s.first, s.second, s.tag, s.flag, String(t.first), t.second, String(z.first), String(z.second), Object.keys(s).join(':')].join(',');",
        );
        assert_eq!(
            out,
            "20,10,ok,false,undefined,7,undefined,undefined,first:second:tag:flag"
        );

        let (out, _, recognized, cached) = run_inspect(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst a = new Point(1, 2);\nlet hits = 0;\nObject.defineProperty(Point.prototype, 'x', { set(v) { hits += v; }, get() { return -1; } });\nconst b = new Point(7, 8);\n[a.x, a.y, b.x, b.y, hits, b.hasOwnProperty('x')].join(',');",
            "Point",
        );
        assert_eq!(out, "1,2,-1,8,7,false");
        assert!(recognized);
        assert!(!cached);

        let (out, _, recognized, cached) = run_inspect(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst a = new Point(1, 2);\nPoint.prototype = { tag: 99 };\nconst b = new Point(3, 4);\n[a.x, String(a.tag), b.x, b.y, b.tag, b instanceof Point].join(',');",
            "Point",
        );
        assert_eq!(out, "1,undefined,3,4,99,true");
        assert!(recognized);
        assert!(cached);

        let out = run_js(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst a = new Point(1, 2);\nPoint.prototype = 123;\nconst b = new Point(3, 4);\n[a.x, b.x, b.y, Object.getPrototypeOf(b) === Object.prototype].join(',');",
        );
        assert_eq!(out, "1,3,4,true");

        let out = run_js(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst a = new Point(1, 2);\nlet hits = 0;\nObject.defineProperty(Object.prototype, 'x', { set(v) { hits += v; }, get() { return -5; }, configurable: true });\nconst b = new Point(9, 10);\nPoint.prototype = null;\nconst c = new Point(4, 5);\nconst res = [a.x, b.x, b.y, c.x, c.y, hits, b.hasOwnProperty('x'), c.hasOwnProperty('x')].join(',');\ndelete Object.prototype.x;\nres;",
        );
        assert_eq!(out, "1,-5,10,-5,5,13,false,false");

        let out = run_js(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst a = new Point(1, 2);\nconst proxy = new Proxy({}, { set(t, k, v, r) { t[k] = v; return true; } });\nObject.setPrototypeOf(Point.prototype, proxy);\nconst b = new Point(3, 4);\n[a.x, b.x, b.y].join(',');",
        );
        assert_eq!(out, "1,3,4");

        let out = run_js(
            "class Base { constructor(x) { this.x = x; } }\nclass Sub extends Base { constructor(x, y) { super(x); this.y = y; } }\nclass WithField { k = 10; constructor(x) { this.x = x; } }\nfunction Point(x, y) { this.x = x; this.y = y; }\nconst Bound = Point.bind(null, 5);\nlet extra = 10;\nfunction WithUpval(x) { this.x = x + extra; }\nconst s = new Sub(1, 2); const f = new WithField(3); const b = new Bound(6); const u = new WithUpval(4);\n[s.x, s.y, f.k, f.x, b.x, b.y, u.x].join(',');",
        );
        assert_eq!(out, "1,2,10,3,5,6,14");

        let (out, initialized, recognized, cached) = run_inspect(
            "const target = { x: 0 };\nfunction make() { return (x) => { this.x = x; }; }\nconst Arrow = make.call(target);\nlet err = '';\ntry { new Arrow(42); } catch (e) { err = e.name; }\n[err, target.x].join(',');",
            "make",
        );
        assert_eq!(out, "TypeError,0");
        assert!(!initialized);
        assert!(!recognized);
        assert!(!cached);

        let (out, gcs) = run_js_gc(
            "function Point(x, y) { this.x = x; this.y = y; }\nlet sum = 0; const keep = [];\nfor (let i = 0; i < 40; i++) { const p = new Point(i, i + 1); sum += p.x + p.y; if (i % 5 === 0) keep.push(p); }\n[sum, keep.length, keep[0].x, keep[7].y].join(',');",
            4,
        );
        assert_eq!(out, "1600,8,0,36");
        assert!(gcs > 0);

        let limits = ExecutionLimits {
            call_depth: Some(1),
            ..Default::default()
        };
        let (mut vm, mut heap) = limited_vm(
            "function Point(x, y) { this.x = x; this.y = y; }\nnew Point(1, 2);",
            limits,
        );
        assert!(vm.run(&mut heap).is_err());
        assert_eq!(
            heap.termination_reason(),
            Some(TerminationReason::CallDepth)
        );
        assert!(!vm.prepared.pure_ctors_initialized);

        let limits = ExecutionLimits {
            instructions: Some(1000),
            ..Default::default()
        };
        let (mut vm, mut heap) = limited_vm(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst p = new Point(3, 4); p.x + p.y;",
            limits,
        );
        assert_eq!(vm.run(&mut heap).unwrap().as_i32(), Some(7));
        assert!(!vm.prepared.pure_ctors_initialized);
    }

    #[test]
    fn upvalue_fusion_reload_forwarding_and_set_elem() {
        use sje_compiler::{CompiledModule, FunctionProto, Instr, UpvalueDesc};
        use sje_runtime::{FnNameSlot, JsClosure, JsInvoker};
        use sje_value::StrId;

        use crate::packed::{
            OP_ADD_UPVAL_INT_IMM, OP_GET_UPVAL, OP_MOVE, OP_NOP, OP_RETURN, OP_SET_UPVAL,
            lower_function,
        };

        let prepare_ops = |src: &str| -> (Vec<Vec<u8>>, bool) {
            let module = compile_source(src, "upval_packed.js").unwrap();
            let mut heap = Heap::new();
            let vm = Vm::new(module, &mut heap);
            let aligned = vm.prepared.packed_code.len() == vm.prepared.module.functions.len()
                && vm
                    .prepared
                    .packed_code
                    .iter()
                    .zip(&vm.prepared.module.functions)
                    .all(|(p, f)| {
                        p.len() == f.code.len() + 1
                            && p.last().is_some_and(|i| i.op() == crate::packed::OP_ORIG)
                    });
            let ops = vm
                .prepared
                .packed_code
                .iter()
                .map(|code| code[..code.len() - 1].iter().map(|i| i.op()).collect())
                .collect();
            (ops, aligned)
        };

        let run_counter = |init: &str, delta: &str, calls: &str| {
            run_js(&format!(
                "function make() {{ let count = {init}; return function () {{ count += {delta}; return count; }}; }}\nconst next = make();\n{calls}"
            ))
        };

        let lower_ops = |code: Vec<Instr>, num_regs: u16| -> Vec<u8> {
            let func = FunctionProto {
                name_str: 0,
                arity: 0,
                length: 0,
                has_rest: false,
                is_arrow: false,
                is_generator: false,
                is_async: false,
                is_method: false,
                is_class_constructor: false,
                uses_arguments: false,
                mapped_arguments: false,
                strict: false,
                num_regs,
                num_local_cells: 0,
                captured_params: Vec::new(),
                upvalues: vec![UpvalueDesc {
                    is_local: true,
                    index: 0,
                }],
                ic_count: 0,
                handlers: Vec::new(),
                return_handlers: Vec::new(),
                source: Default::default(),
                code,
            };
            lower_function(&func, 0, false, num_regs, 1, &[], 0, StrId(0), StrId(1))
                .into_iter()
                .map(|i| i.op())
                .collect()
        };

        let run_empty_upval_fused = || -> (Vec<u8>, JsValue, JsValue) {
            let closure_proto = FunctionProto {
                name_str: 0,
                arity: 0,
                length: 0,
                has_rest: false,
                is_arrow: false,
                is_generator: false,
                is_async: false,
                is_method: false,
                is_class_constructor: false,
                uses_arguments: false,
                mapped_arguments: false,
                strict: false,
                num_regs: 3,
                num_local_cells: 0,
                captured_params: Vec::new(),
                upvalues: vec![UpvalueDesc {
                    is_local: true,
                    index: 0,
                }],
                ic_count: 0,
                handlers: Vec::new(),
                return_handlers: Vec::new(),
                source: Default::default(),
                code: vec![
                    Instr::GetUpval { dst: 0, idx: 0 },
                    Instr::AddIntImm {
                        dst: 1,
                        lhs: 0,
                        imm: 1,
                    },
                    Instr::SetUpval { idx: 0, src: 1 },
                    Instr::GetUpval { dst: 2, idx: 0 },
                    Instr::Return { val: 2 },
                ],
            };
            let entry_proto = FunctionProto {
                name_str: 0,
                arity: 0,
                length: 0,
                has_rest: false,
                is_arrow: false,
                is_generator: false,
                is_async: false,
                is_method: false,
                is_class_constructor: false,
                uses_arguments: false,
                mapped_arguments: false,
                strict: false,
                num_regs: 1,
                num_local_cells: 0,
                captured_params: Vec::new(),
                upvalues: Vec::new(),
                ic_count: 0,
                handlers: Vec::new(),
                return_handlers: Vec::new(),
                source: Default::default(),
                code: vec![Instr::LoadUndef { dst: 0 }, Instr::Return { val: 0 }],
            };
            let module = CompiledModule {
                source: Default::default(),
                module_record: Default::default(),
                strings: vec![String::from("f")],
                constants: Vec::new(),
                functions: vec![entry_proto, closure_proto],
                template_sites: Vec::new(),
                module_deps: Vec::new(),
            };
            let mut heap = Heap::new();
            let mut vm = Vm::new(module, &mut heap);
            let ops = vm.prepared.packed_code[1]
                .iter()
                .map(|i| i.op())
                .collect::<Vec<_>>();
            let uid = heap.alloc_upvalue(JsValue::EMPTY);
            let name = heap.intern("f");
            let fid = heap.alloc_closure(JsClosure {
                proto_id: 1,
                upvalues: smallvec::smallvec![uid],
                name,
                name_slot: FnNameSlot::Builtin,
                length_slot: FnNameSlot::Builtin,
                arity: 0,
                prototype: None,
                prototype_value: None,
                prototype_writable: true,
                bound_this: None,
                is_arrow: false,
                is_constructor: true,
                is_class_constructor: false,
                has_prototype: true,
                generator: sje_runtime::GeneratorKind::None,
                extra_props: None,
                home_object: None,
                proto_override: None,
                is_derived: false,
                field_init: None,
                module_exports: None,
            });
            let ret = vm
                .invoke(
                    &mut heap,
                    JsValue::from_func_id(fid),
                    JsValue::UNDEFINED,
                    &[],
                )
                .unwrap();
            (ops, ret, heap.get_upvalue(uid))
        };

        let (ops, aligned) = prepare_ops(
            "function counter() { let count = 0; return function () { count += 1; return count; }; }\nconst next = counter();\nnext();",
        );
        assert!(aligned);
        assert!(ops.iter().any(|f| f.contains(&OP_ADD_UPVAL_INT_IMM)));
        assert!(
            ops.iter()
                .find(|f| f.contains(&OP_ADD_UPVAL_INT_IMM))
                .is_some_and(|f| !f.contains(&OP_GET_UPVAL) && f.contains(&OP_RETURN))
        );

        let (ops, aligned) = prepare_ops(
            "function make() { let count = 0; return function (v) { count = v; return count + 10; }; }\nmake()(5);",
        );
        assert!(aligned);
        assert!(
            ops.iter()
                .find(|f| f.contains(&OP_SET_UPVAL))
                .is_some_and(|f| !f.contains(&OP_GET_UPVAL))
        );

        let out = run_counter("0", "1", "[next(), next(), next()].join(',')");
        assert_eq!(out, "1,2,3");

        let out = run_counter("10", "-3", "[next(), next()].join(',')");
        assert_eq!(out, "7,4");

        let out = run_counter("2147483647", "1", "[next(), next()].join(',')");
        assert_eq!(out, "2147483648,2147483649");

        let out = run_counter("-2147483648", "-1", "[next(), next()].join(',')");
        assert_eq!(out, "-2147483649,-2147483650");

        let out = run_counter("1.5", "1", "[next(), next()].join(',')");
        assert_eq!(out, "2.5,3.5");

        let out = run_counter("'a'", "1", "[next(), next()].join(',')");
        assert_eq!(out, "a1,a11");

        let out = run_counter(
            "{ valueOf() { return 41; } }",
            "1",
            "[next(), next()].join(',')",
        );
        assert_eq!(out, "42,43");

        let out = run_js(
            "function make() { let count = { valueOf() { count = 100; return 5; } }; return function () { count += 1; return count; }; }\nconst next = make();\n[next(), next()].join(',');",
        );
        assert_eq!(out, "6,7");

        let out = run_js(
            "function make() { let count = { valueOf() { throw new Error('boom'); } }; return { inc() { count += 1; return count; }, read() { return typeof count; } }; }\nconst c = make(); let err = ''; try { c.inc(); } catch (e) { err = e.name; }\n[err, c.read()].join(',');",
        );
        assert_eq!(out, "Error,object");

        let out = run_js(
            "function make() { let count = 1n; return { inc() { count += 1; return count; }, read() { return count.toString(); } }; }\nconst c = make(); let err = ''; try { c.inc(); } catch (e) { err = e.name; }\n[err, c.read()].join(',');",
        );
        assert_eq!(out, "TypeError,1");

        let out = run_js_err_name(
            "function make() { const inc = () => { x += 1; return x; }; inc(); let x = 10; }\nmake();",
        );
        assert_eq!(out, "ReferenceError");

        let out = run_js(
            "function make() { let x; const inc = () => { x += 1; return x; }; return String(inc()); }\nmake();",
        );
        assert_eq!(out, "NaN");

        let out = run_js_err_name(
            "function make() { const count = 1; return () => { count += 1; return count; }; }\nmake()();",
        );
        assert_eq!(out, "TypeError");

        let (ops, ret, upval_after) = run_empty_upval_fused();
        assert_eq!(ops[0], OP_ADD_UPVAL_INT_IMM);
        assert!(ret.as_number().is_some_and(f64::is_nan));
        assert!(upval_after.as_number().is_some_and(f64::is_nan));

        let out = run_js(
            "function make() { let count = 10; return function () { const old = count; count += 1; return [old, count].join(':'); }; }\nconst next = make();\n[next(), next()].join(',');",
        );
        assert_eq!(out, "10:11,11:12");

        let out = run_js(
            "function make() { let count = 0; return function (v) { count = v; return count + 10; }; }\nconst f = make();\n[f(5), f('x')].join(',');",
        );
        assert_eq!(out, "15,x10");

        let ops = lower_ops(
            vec![
                Instr::GetUpval { dst: 0, idx: 0 },
                Instr::AddIntImm {
                    dst: 1,
                    lhs: 0,
                    imm: 1,
                },
                Instr::SetUpval { idx: 0, src: 1 },
                Instr::Return { val: 0 },
            ],
            2,
        );
        assert!(!ops.contains(&OP_ADD_UPVAL_INT_IMM));

        let ops = lower_ops(
            vec![
                Instr::JumpIfFalse { cond: 2, target: 2 },
                Instr::GetUpval { dst: 0, idx: 0 },
                Instr::AddIntImm {
                    dst: 1,
                    lhs: 0,
                    imm: 1,
                },
                Instr::SetUpval { idx: 0, src: 1 },
                Instr::Return { val: 1 },
            ],
            3,
        );
        assert!(!ops.contains(&OP_ADD_UPVAL_INT_IMM));

        let ops = lower_ops(
            vec![
                Instr::JumpIfFalse { cond: 2, target: 3 },
                Instr::GetUpval { dst: 0, idx: 0 },
                Instr::AddIntImm {
                    dst: 1,
                    lhs: 0,
                    imm: 1,
                },
                Instr::SetUpval { idx: 0, src: 1 },
                Instr::Return { val: 1 },
            ],
            3,
        );
        assert!(!ops.contains(&OP_ADD_UPVAL_INT_IMM));

        let ops = lower_ops(
            vec![
                Instr::JumpIfFalse { cond: 2, target: 2 },
                Instr::SetUpval { idx: 0, src: 0 },
                Instr::GetUpval { dst: 1, idx: 0 },
                Instr::Return { val: 1 },
            ],
            3,
        );
        assert_eq!(ops[2], OP_GET_UPVAL);

        let ops = lower_ops(
            vec![
                Instr::JumpIfFalse { cond: 2, target: 3 },
                Instr::SetUpval { idx: 0, src: 0 },
                Instr::GetUpval { dst: 1, idx: 0 },
                Instr::Return { val: 1 },
            ],
            3,
        );
        assert_eq!(ops[2], OP_MOVE);
        assert_eq!(ops[3], OP_RETURN);

        let ops = lower_ops(
            vec![
                Instr::SetUpval { idx: 0, src: 0 },
                Instr::GetUpval { dst: 0, idx: 0 },
                Instr::AddIntImm {
                    dst: 1,
                    lhs: 0,
                    imm: 2,
                },
                Instr::Return { val: 1 },
            ],
            2,
        );
        assert_eq!(ops[1], OP_NOP);

        let out = run_js(
            "const a = [1, 2, 3]; a[1] = 20; a[5] = 50; [a.length, a[1], a[5], String(a[4])].join(',');",
        );
        assert_eq!(out, "6,20,50,undefined");

        let out = run_js(
            "const a = Object.freeze([1, 2]); a[0] = 9; a[3] = 4; [a.length, a[0]].join(',');",
        );
        assert_eq!(out, "2,1");

        let out = run_js(
            "const a = [1, 2]; a.extra = 7; a[0] = 9; a[-1] = 3; [a[0], a.extra, a[-1]].join(',');",
        );
        assert_eq!(out, "9,7,3");
    }

    #[test]
    fn packed_loop_tail_and_int_imm_superinstructions() {
        let out = run_js(
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; }\n[f(-3), f(0), f(1), f(5), f(3.5), f('4')].join(',');",
        );
        assert_eq!(out, "0,0,0,10,6,6");

        let out = run_js(
            "function f(n) { let s = 0; for (let i = 0; i < n; ++i) { if (i === 2) continue; if (i === 5) break; s += i; } return s; }\nf(10);",
        );
        assert_eq!(out, "8");

        let out = run_js(
            "function f(start, lim) { let c = 0; for (let i = start; i < lim; i++) c++; return c; }\n[f(2147483645, 2147483647), f(2147483646, 2147483649), f(-3, 2)].join(',');",
        );
        assert_eq!(out, "2,3,5");

        let out = run_js(
            "function f(start, lim) { let c = 0; for (let i = start; i <= lim; i++) c++; return c; }\n[f(5, 4), f(5, 5), f(2147483646, 2147483647), f(2147483646, 2147483648), f(0.5, 2.5)].join(',');",
        );
        assert_eq!(out, "0,1,2,3,3");

        let out = run_js(
            "function f(start) { let c = 0; for (let i = start; i < 5; i++) c++; return c; }\n[f(5), f(4), f(0), f(2.5), f('3')].join(',');",
        );
        assert_eq!(out, "0,1,5,3,2");

        let out = run_js(
            "function f(start, lim, step) { let s = 0; for (let j = start; j <= lim; j += step) s += j; return s; }\n[f(10, 5, 2), f(2, 10, 3), f(2147483640, 2147483647, 5), f(0.5, 2.5, 1), f(0, 4, 1.5)].join(',');",
        );
        assert_eq!(out, "0,15,4294967285,4.5,4.5");

        let out = run_js(
            "function f(start, lim, step) { let s = 0; for (let j = start; j <= lim; j = step + j) s += j; return s; }\nf(1, 7, 2);",
        );
        assert_eq!(out, "16");

        let out = run_js(
            "function f(x) { return [x * 3, 2 * x, x * -1, x * 0]; }\nconst a = f(0); const b = f(2147483647); const c = f(1.5); const d = f('4');\n[Object.is(a[2], -0), Object.is(f(-2)[3], -0), b[1], c[0], c[1], d[0], d[1]].join(',');",
        );
        assert_eq!(out, "true,true,4294967294,4.5,3,12,8");

        let out = run_js(
            "function f(x) { return [x % 2, x % 97]; }\n[Object.is(f(-4)[0], -0), f(-5)[0], f(100)[1], f(5.5)[0], f('10')[1], f(NaN)[0]].join(',');",
        );
        assert_eq!(out, "true,-1,3,1.5,10,NaN");

        let out = run_js(
            "function f(x) { return [x >> 1, x >> 33, x >> -1]; }\n[f(10)[0], f(-8)[0], f(10)[1], f(-1)[2], f(10.9)[0], f('16')[0]].join(',');",
        );
        assert_eq!(out, "5,-4,5,-1,5,8");

        let out = run_js(
            "function f(x) { let r = x | 0; return [r, x | 3, 4 | x]; }\n[f(5)[0], f(2147483648)[0], f(3.9)[0], f(NaN)[0], f('7')[1], f(1)[2]].join(',');",
        );
        assert_eq!(out, "5,-2147483648,3,0,7,5");

        let out = run_js(
            "function f(x) { try { return x * 3; } catch (e) { return 'caught:' + e; } }\nconst bad = { valueOf() { throw 'boom'; } };\n[f(bad), f(Symbol('s'))].join(',');",
        );
        assert_eq!(
            out,
            "caught:boom,caught:TypeError: Cannot convert a Symbol value to a number"
        );

        let out = run_js(
            "function f(n) { try { let c = 0; for (let i = 0; i < n; i++) { if (i === 1) i = { valueOf() { throw 'inc'; } }; c++; } return c; } catch (e) { return 'caught:' + e; } }\nf(5);",
        );
        assert_eq!(out, "caught:inc");

        let out = run_js(
            "function f(n) { let i = 0; for (; i <= i; i++) { if (i > 2) break; } return i; }\nf(0);",
        );
        assert_eq!(out, "3");

        let (out, gcs) = run_js_gc(
            "function run(n) { let arr = []; for (let i = 0; i < n; i++) arr.push({ v: i * 3, r: i % 7 }); let s = 0; for (let j = 0; j <= n - 1; j += 2) s = (s + arr[j].v + (j >> 1)) | 0; return s; }\nrun(40);",
            2,
        );
        assert_eq!(out, "1330");
        assert!(gcs > 0);
    }

    #[test]
    fn assignment_and_return_move_elimination_edge_cases() {
        let out = run_js(
            "function boom() { throw 'err'; }\nfunction f() { let x = 1; try { x = (x && boom()); } catch {} return x; }\nf();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "function boom() { throw 'err'; }\nfunction f() { let x = 1; try { x = [boom()]; } catch {} return x; }\nf();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "function boom() { throw 'err'; }\nfunction f() { let x = 1; try { x = -(x && boom()); } catch {} return x; }\nf();",
        );
        assert_eq!(out, "1");

        let out = run_js(
            "function f() { let x = 1; try { x = y; } catch {} let y = 2; return x; }\nf();",
        );
        assert_eq!(out, "1");

        let out = run_js("function f() { let x = 1; try { return x; } finally { x = 2; } }\nf();");
        assert_eq!(out, "1");

        let out = run_js("function f() { let a = 1; a += (a = 2); return a; }\nf();");
        assert_eq!(out, "3");

        let out = run_js(
            "function f(g) { let x = 1; x = g?.(x); return x; }\n[f(v => v + 10), String(f(null))].join(',');",
        );
        assert_eq!(out, "11,undefined");

        let out = run_js(
            "function f() { let o = {}; let k = 'a'; let v = 42; o[k] = v; o.b = v; return [o.a, o.b].join(','); }\nf();",
        );
        assert_eq!(out, "42,42");

        let out = run_js(
            "function f() { let o = {}; let v = 10; (v = 20, o).k = v; o[v = 30] = v; return [o.k, o[30]].join(','); }\nf();",
        );
        assert_eq!(out, "20,30");

        let out = run_js(
            "function f() { let a = [0, 0, 0]; let i = 1; a[i] = i; a[2] = -i; return a.join(','); }\nf();",
        );
        assert_eq!(out, "0,1,-1");

        let out = run_js(
            "class A {}\nclass B extends A { constructor() { let x = 1; try { x = this; } catch {} super(); this.x = x; } }\nnew B().x;",
        );
        assert_eq!(out, "1");
    }

    #[test]
    fn vm_register_window_top_frame_and_call_self() {
        use crate::packed::{OP_CALL_SELF, OP_ORIG};

        let run_with_ops = |src: &str| -> (String, Vec<u8>, u16) {
            let module = compile_source(src, "test_reg_win.js").unwrap();
            let mut heap = Heap::new();
            let mut vm = Vm::new(module, &mut heap);
            let val = vm.run(&mut heap).unwrap();
            let ops = vm
                .prepared
                .packed_code
                .iter()
                .flat_map(|c| c[..c.len() - 1].iter().map(|i| i.op()))
                .collect();
            let max_regs = vm
                .prepared
                .module
                .functions
                .iter()
                .map(|f| f.num_regs)
                .max()
                .unwrap_or(0);
            (heap.value_to_string(val), ops, max_regs)
        };

        let make_wide_fn = |body: &str| -> String {
            let mut s = String::from("function wide(n) {\n");
            for i in 0..270 {
                s.push_str(&format!("  let v{i} = n + {i};\n"));
            }
            s.push_str(body);
            s.push_str("\n}\n");
            s
        };

        let (out, ops, _) = run_with_ops(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(15);",
        );
        assert_eq!(out, "610");
        assert!(ops.contains(&OP_CALL_SELF));

        let (out, ops, _) = run_with_ops(
            "function gcd(a, b) { if (b === 0) return a; return gcd(b, a % b); }\ngcd(1071, 462);",
        );
        assert_eq!(out, "21");
        assert!(ops.contains(&OP_CALL_SELF));

        let (out, ops, _) = run_with_ops(
            "function sum3(n, a, b) { if (n === 0) return a + b; return sum3(n - 1, a + n, b + 1); }\nsum3(10, 0, 0);",
        );
        assert_eq!(out, "65");
        assert!(ops.contains(&OP_CALL_SELF));

        let (out, ops, _) = run_with_ops(
            "function opt(n, extra) { if (n <= 0) return extra === undefined ? 1 : 0; return 1 + opt(n - 1); }\nopt(5, 99);",
        );
        assert_eq!(out, "6");
        assert!(ops.contains(&OP_CALL_SELF));

        let (out, ops, _) = run_with_ops(
            "let left = 5;\nfunction zero() { if (left <= 0) return 0; left -= 1; return 1 + zero(1, 2); }\nzero();",
        );
        assert_eq!(out, "5");
        assert!(ops.contains(&OP_CALL_SELF));

        let (out, ops, _) = run_with_ops(
            "eval('function fact(n) { if (n <= 1) return 1; return n * fact(n - 1); } fact(10)')",
        );
        assert_eq!(out, "3628800");
        assert!(ops.contains(&OP_CALL_SELF));

        let out = run_js(
            "function sumDown(n) { if (n <= 0) return 0; return n + sumDown(n - 1); }\nsumDown(2000);",
        );
        assert_eq!(out, "2001000");

        let err = eval_source(
            "function inf(n) { return inf(n + 1); }\ninf(0);",
            "overflow.js",
        );
        assert!(matches!(
            err,
            Err(JsError::Runtime {
                kind: "RangeError",
                ..
            })
        ));

        let out = run_js(
            "function inf(n) { return inf(n + 1); }\nlet caught = '';\ntry { inf(0); } catch (e) { caught = e.name; }\nfunction ok(n) { if (n <= 0) return 0; return n + ok(n - 1); }\ncaught + ':' + ok(20);",
        );
        assert_eq!(out, "RangeError:210");

        let wide_src = format!(
            "{}wide(10);",
            make_wide_fn(
                "  let arr = [v250, v251, v252, v253, v254, v255, v256, v257, v258, v259];\n  let acc = v0 + v269 + arr.length + arr[0] + arr[9];\n  if (n > 0) return acc + wide(n - 1);\n  return acc;"
            )
        );
        let (out, ops, max_regs) = run_with_ops(&wide_src);
        assert_eq!(out, "8888");
        assert!(max_regs > 256);
        assert!(ops.contains(&OP_ORIG));

        let (out, gcs) = run_js_gc(
            "function build(n) { const node = { n, tag: 'k' + n }; if (n <= 0) return node; const child = build(n - 1); return { n: node.n + child.n, tag: node.tag + ':' + child.tag }; }\nconst res = build(40);\nres.n + ',' + res.tag.startsWith('k40:k39');",
            4,
        );
        assert_eq!(out, "820,true");
        assert!(gcs > 0);

        let (out, gcs) = run_js_gc(
            "let wr;\nfunction makeTemp() { const o = { x: 42 }; wr = new WeakRef(o); return o.x; }\nconst v = makeTemp();\nfor (let i = 0; i < 64; i++) ({ a: i });\nv + ':' + (wr.deref() === undefined);",
            4,
        );
        assert_eq!(out, "42:true");
        assert!(gcs > 0);

        let out = run_js(
            "function boom(n) { if (n === 0) throw new Error('deep'); return 1 + boom(n - 1); }\nlet msg = '';\ntry { boom(50); } catch (e) { msg = e.message; }\nfunction after(n) { return n <= 0 ? 0 : n + after(n - 1); }\nmsg + ':' + after(10);",
        );
        assert_eq!(out, "deep:55");

        let out = run_js(
            "class Base {}\nclass BadRet extends Base { constructor() { super(); return 42; } }\nclass NoSuper extends Base { constructor() {} }\nlet a = '';\ntry { new BadRet(); } catch (e) { a = e.name; }\nlet b = '';\ntry { new NoSuper(); } catch (e) { b = e.name; }\na + ',' + b;",
        );
        assert_eq!(out, "TypeError,ReferenceError");

        let out = run_js(
            "function helper(n) { return n <= 0 ? 0 : n + helper(n - 1); }\nfunction* gen(k) { const a = helper(k); yield a; const b = helper(k + 5); yield a + b; }\nconst g = gen(10);\nconst x = g.next().value;\nhelper(30);\nconst y = g.next().value;\nx + ',' + y + ',' + g.next().done;",
        );
        assert_eq!(out, "55,175,true");
    }

    #[test]
    fn define_own_prop_inline_and_fallbacks() {
        let has_define_own_prop = |src: &str| -> (String, bool) {
            let module = compile_source(src, "define_own_prop.js").unwrap();
            let mut heap = Heap::new();
            let mut vm = Vm::new(module, &mut heap);
            let lowered = vm
                .prepared
                .packed_code
                .iter()
                .flatten()
                .any(|instr| instr.op() == crate::packed::OP_DEFINE_OWN_PROP);
            let val = vm.run(&mut heap).unwrap();
            (heap.value_to_string(val), lowered)
        };

        let (out, lowered) = has_define_own_prop(
            "const o = { id: 1, name: 'a', score: 9 };\n[o.id, o.name, o.score].join(',');",
        );
        assert!(lowered);
        assert_eq!(out, "1,a,9");

        let out = run_js(
            "const o = { a: 1, b: 2, a: 3 };\n[o.a, o.b, Object.keys(o).join('-')].join(',');",
        );
        assert_eq!(out, "3,2,a-b");

        let out = run_js(
            "const o = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6 };\n[o.a, o.d, o.e, o.f, Object.keys(o).length].join(',');",
        );
        assert_eq!(out, "1,4,5,6,6");

        let out = run_js(
            "const o = { get x() { return 1; }, x: 2 };\n[o.x, Object.getOwnPropertyDescriptor(o, 'x').value].join(',');",
        );
        assert_eq!(out, "2,2");

        let out = run_js_err_name(
            "class Base { constructor(x) { return x; } }\nclass Sub extends Base { f = 1; }\nnew Sub(Object.freeze({}));",
        );
        assert_eq!(out, "TypeError");

        let out = run_js_err_name(
            "class Base { constructor(x) { return x; } }\nclass Sub extends Base { f = 1; }\nnew Sub(Object.preventExtensions({}));",
        );
        assert_eq!(out, "TypeError");

        let out = run_js(
            "const log = [];\nclass Base { constructor(x) { return x; } }\nclass Sub extends Base { f = 7; }\nconst p = new Proxy({}, { defineProperty(t, k, d) { log.push(k); return Reflect.defineProperty(t, k, d); } });\nnew Sub(p);\n[p.f, log.join(',')].join(':');",
        );
        assert_eq!(out, "7:f");

        let out = run_js(
            "class C { __proto__ = 42; }\nconst c = new C();\n[Object.hasOwn(c, '__proto__'), Object.getOwnPropertyDescriptor(c, '__proto__').value, Object.getPrototypeOf(c) === C.prototype].join(',');",
        );
        assert_eq!(out, "true,42,true");

        let out = run_js(
            "class Base { constructor(x) { return x; } }\nclass Sub extends Base { f = 7; }\nconst arr = new Sub([1, 2]);\n[arr.f, arr.length, arr[0]].join(',');",
        );
        assert_eq!(out, "7,2,1");

        let out = run_js(
            "class Base { constructor(x) { return x; } }\nclass Sub extends Base { f = 7; }\nconst o = {};\nfor (let i = 0; i < 80; i++) o['p' + i] = i;\nnew Sub(o);\n[o.f, o.p0, o.p79].join(',');",
        );
        assert_eq!(out, "7,0,79");

        let (out, gcs) = run_js_gc(
            "const list = [];\nfor (let i = 0; i < 64; i++) list.push({ id: i, name: 'k' + i, a: i + 1, b: i + 2, c: i + 3 });\n[list.length, list[0].name, list[63].name, list[63].c].join(',');",
            4,
        );
        assert_eq!(out, "64,k0,k63,66");
        assert!(gcs > 0);
    }

    #[test]
    fn add_string_fast_path_and_gc_rooting() {
        let out = run_js(
            "const a = 'hel';\nconst b = 'lo';\n[a + b, '' + b, a + '', '' + ''].join(',');",
        );
        assert_eq!(out, "hello,lo,hel,");

        let out = run_js(
            "const a = 'café';\nconst b = '😀';\nconst s = a + b;\n[s, s.length].join(',');",
        );
        assert_eq!(out, "café😀,6");

        let out = run_js(
            "const p = 'item-';\nconst i = 42;\nconst neg = -7;\nconst min = -2147483648;\n[p + i, p + 0, p + neg, p + min].join(',');",
        );
        assert_eq!(out, "item-42,item-0,item--7,item--2147483648");

        let out = run_js(
            "const s = '-end';\nconst i = 42;\nconst neg = -7;\n[i + s, 0 + s, neg + s].join(',');",
        );
        assert_eq!(out, "42-end,0-end,-7-end");

        let out = run_js(
            "const s = 'v:';\nconst f = 1.5;\n[s + f, f + s, s + (-0), s + NaN, s + Infinity].join(',');",
        );
        assert_eq!(out, "v:1.5,1.5v:,v:0,v:NaN,v:Infinity");

        let out = run_js(
            "const o = { toString() { return 'ok'; } };\nconst p = { [Symbol.toPrimitive]() { return 'prim'; } };\n['x:' + o, o + ':y', p + '!', 'n:' + { valueOf() { return 7; } }].join(',');",
        );
        assert_eq!(out, "x:ok,ok:y,prim!,n:7");

        let out = run_js_err_name("const s = 'x';\ns + Symbol('s');");
        assert_eq!(out, "TypeError");

        let (out, gcs) = run_js_gc(
            "let acc = '';\nconst out = [];\nfor (let i = 0; i < 64; i++) {\n  const s = 'item-' + i;\n  const t = i + '-tail';\n  acc = acc + 'a';\n  if (i === 0 || i === 63) out.push(s + '|' + t);\n}\n[out.join(','), acc.length].join(';');",
            1,
        );
        assert_eq!(out, "item-0|0-tail,item-63|63-tail;64");
        assert!(gcs > 0);
    }

    #[test]
    fn gc_large_allocation_trigger() {
        fn run_default_gc(src: &str) -> (String, usize) {
            let module = compile_source(src, "test_default_gc.js").unwrap();
            let mut heap = Heap::new();
            heap.enable_output_capture();
            let mut vm = Vm::new(module, &mut heap);
            let val = vm.run(&mut heap).unwrap();
            let out = if !heap.captured_output().is_empty() {
                heap.captured_output().join("\n")
            } else {
                heap.value_to_string(val)
            };
            (out, heap.gc_collections)
        }

        let (out, gcs) = run_default_gc(
            "const s = 'x'.repeat(100000); let n = 0; for (let i = 0; i < 2000; i++) { const t = s + String.fromCharCode(97 + (i % 26)); n += t.length & 1; }\nn;",
        );
        assert_eq!(out, "2000");
        assert!(gcs > 0);

        let (out, gcs) = run_default_gc(
            "let n = 0; for (let i = 0; i < 200; i++) { const b = new ArrayBuffer(512 * 1024); n += b.byteLength; }\nn;",
        );
        assert_eq!(out, "104857600");
        assert!(gcs > 0);

        let (out, gcs) = run_default_gc(
            "let n = 0; for (let i = 0; i < 500; i++) { const o = { a: i }; n += o.a & 1; }\nn;",
        );
        assert_eq!(out, "250");
        assert_eq!(gcs, 0);
    }

    #[test]
    fn temporal_duration() {
        let out = run_js("new Temporal.Duration(1, 2, 3, 4, 5, 6, 7, 8, 9, 10).toString()");
        assert_eq!(out, "P1Y2M3W4DT5H6M7.00800901S");

        let out = run_js("Temporal.Duration.from('-PT1.5H').toString()");
        assert_eq!(out, "-PT1H30M");

        let out = run_js(
            "Temporal.Duration.from({ hours: 90 }).round({ largestUnit: 'day' }).toString()",
        );
        assert_eq!(out, "P3DT18H");

        let out = run_js(
            "Temporal.Duration.from('P1M').round({ largestUnit: 'day', relativeTo: '2020-01-31' }).days",
        );
        assert_eq!(out, "29");

        let out = run_js(
            "Temporal.Duration.from('P1M').total({ unit: 'hour', relativeTo: '2020-02-01T00:00+05:30[+05:30]' })",
        );
        assert_eq!(out, "696");

        let out = run_js("Temporal.Duration.from('PT1H').add({ minutes: 90 }).toString()");
        assert_eq!(out, "PT2H30M");

        let out = run_js("Temporal.Duration.compare('P1D', 'PT25H')");
        assert_eq!(out, "-1");

        let out = run_js(
            "Temporal.Duration.from('PT1.987654321S').toString({ fractionalSecondDigits: 2, roundingMode: 'halfExpand' })",
        );
        assert_eq!(out, "PT1.99S");

        let out = run_js("Temporal.Duration.from('PT1M30S').total('seconds')");
        assert_eq!(out, "90");

        let out = run_js("Temporal.Duration.from('PT0S').negated().blank");
        assert_eq!(out, "true");

        let out = run_js("Object.prototype.toString.call(Temporal.Duration.prototype)");
        assert_eq!(out, "[object Temporal.Duration]");

        let out = run_js(
            "Object.getOwnPropertyDescriptor(Temporal.Duration.prototype, 'years').get.name",
        );
        assert_eq!(out, "get years");

        let out = run_js(
            "Object.keys(Temporal).length + Object.keys(Temporal.Duration.prototype).length",
        );
        assert_eq!(out, "0");

        let out = run_js_err_name("Temporal.Duration(1)");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("new Temporal.Duration(1, -1)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("new Temporal.Duration(0.5)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Temporal.Duration.prototype.years");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("Temporal.Duration.from('P1Y').round('day')");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("+Temporal.Duration.from('P1Y')");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn string_search_positions() {
        let result = run_js("'😀x'.indexOf('x')");
        assert_eq!(result, "2");

        let result = run_js("'😀x'.indexOf('x', 2)");
        assert_eq!(result, "2");

        let result = run_js("'😀x'.indexOf('', 20)");
        assert_eq!(result, "3");

        let result = run_js("'😀x😀'.lastIndexOf('😀', 2)");
        assert_eq!(result, "0");

        let result = run_js("'😀x😀'.lastIndexOf('😀')");
        assert_eq!(result, "3");

        let result = run_js("'abcabc'.lastIndexOf('bc', 1)");
        assert_eq!(result, "1");
    }

    #[test]
    fn string_append_in_loop() {
        let out = run_js(
            "var s = ''; for (var i = 0; i < 200000; i++) s += 'ab'; s === 'ab'.repeat(200000)",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "var s = ''; for (var i = 0; i < 200000; i++) s += i; s.length + ',' + s.slice(-6)",
        );
        assert_eq!(out, "1088890,199999");

        let out = run_js("var s = ''; for (var i = 0; i < 200000; i++) s = s + 'ab' + i; s.length");
        assert_eq!(out, "1488890");

        let out = run_js(
            "var s = ''; for (var i = 0; i < 200000; i++) s += 'é'; s.length + ',' + s.charCodeAt(199999)",
        );
        assert_eq!(out, "200000,233");
    }

    #[test]
    fn string_append_aliasing() {
        let out = run_js("var a = 'x'.repeat(300); var b = a + 'y'; a.length + ',' + b.length");
        assert_eq!(out, "300,301");

        let out = run_js(
            "var a = ''; for (var i = 0; i < 1000; i++) a += 'ab'; var b = a; a += 'c'; b += 'd'; a.slice(-3) + b.slice(-3)",
        );
        assert_eq!(out, "abcabd");

        let out = run_js(
            "var a = 'x'.repeat(300); var b = a + 'y'; var c = a + 'z'; var d = b + 'w'; var e = b + 'v'; [b, c, d, e].map(s => s.slice(-2)).join()",
        );
        assert_eq!(out, "xy,xz,yw,yv");

        let out = run_js(
            "var s = 'xy'.repeat(200); for (var i = 0; i < 4; i++) s += s; s === 'xy'.repeat(3200)",
        );
        assert_eq!(out, "true");

        let out = run_js("('x'.repeat(255) + 'y').length + ',' + ('x'.repeat(256) + 'y').length");
        assert_eq!(out, "256,257");

        let out = run_js(
            "var s = ''; for (var i = 0; i < 500; i++) s += 'ab'; var o = {}; o[s] = 1; s += 'c'; s.length + ',' + Object.keys(o)[0].length",
        );
        assert_eq!(out, "1001,1000");
    }

    #[test]
    fn string_append_with_gc() {
        let (out, collections) = run_js_gc(
            "var s = ''; var kept = []; for (var i = 0; i < 20000; i++) { s += 'ab'; if (i % 1000 === 0) kept.push(s); } kept[3] === 'ab'.repeat(3001) && s === 'ab'.repeat(20000)",
            64,
        );
        assert_eq!(out, "true");
        assert!(collections > 0);
    }

    #[test]
    fn string_constructor_function_coercion() {
        let out = run_js("String.fromCharCode({ valueOf() { return 65; } })");
        assert_eq!(out, "A");

        let out = run_js_err_name("String.fromCharCode(1n)");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("String.fromCodePoint(Symbol())");
        assert_eq!(out, "TypeError");

        let out = run_js("String.fromCodePoint({ valueOf() { return 66; } })");
        assert_eq!(out, "B");

        let out = run_js("String.raw({ raw: { length: -1 } }).length");
        assert_eq!(out, "0");

        let out = run_js_err_name("String.raw({ raw: { length: Symbol() } })");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn string_from_code_point_surrogates() {
        let out = run_js(
            "var s = String.fromCodePoint(0xD83D, 0xDE00); s.length + ' ' + (s === String.fromCodePoint(0x1F600))",
        );
        assert_eq!(out, "2 true");

        let out = run_js("var s = String.fromCodePoint(0xD800); s.length + ' ' + s.charCodeAt(0)");
        assert_eq!(out, "1 55296");

        let out = run_js(
            "var s = String.fromCodePoint(0x41, 0xDC00, 0x42); s.length + ' ' + s.charCodeAt(1)",
        );
        assert_eq!(out, "3 56320");

        let out = run_js("String.fromCodePoint(0xDBFF, 0xDFFF) === '\\u{10FFFF}'");
        assert_eq!(out, "true");

        let out = run_js(
            "var e = 'a\\u{1F600}b'; var u = []; for (var i = 0; i < e.length; i++) u.push(e.charCodeAt(i)); String.fromCodePoint.apply(null, u) === e",
        );
        assert_eq!(out, "true");

        let out = run_js_err_name("String.fromCodePoint(0x110000)");
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn string_split_empty_separator_code_units() {
        let out = run_js("'aé😀'.split('').length");
        assert_eq!(out, "4");

        let out = run_js("'aé😀'.split('', 3).length");
        assert_eq!(out, "3");

        let out = run_js("'😀'.split('').map(c => c.charCodeAt(0)).join()");
        assert_eq!(out, "55357,56832");

        let out = run_js("'a\\uD800b'.split('').map(c => c.charCodeAt(0)).join()");
        assert_eq!(out, "97,55296,98");

        let out = run_js("'abc'.split('').length");
        assert_eq!(out, "3");
    }

    #[test]
    fn string_split_join_round_trip() {
        let out = run_js("'\\u{1F600}'.split('').join('') === '\\u{1F600}'");
        assert_eq!(out, "true");

        let out = run_js("'a\\uD800b'.split('').join('') === 'a\\uD800b'");
        assert_eq!(out, "true");

        let out = run_js("'a\\uD800b'.split('').join('-').length");
        assert_eq!(out, "5");

        let out = run_js("['\\uD800', 'x'].join('\\uDC00').charCodeAt(1)");
        assert_eq!(out, "56320");

        let out = run_js("['a', 'b'].join('\\uD800').charCodeAt(1)");
        assert_eq!(out, "55296");

        let out = run_js("var a = '\\uD83D\\uDE00'.split(''); a.push(1); a.join('').length");
        assert_eq!(out, "3");

        let out = run_js(
            "Array.prototype.join.call({ length: 2, 0: '\\uD83D', 1: '\\uDE00' }, '') === '\\u{1F600}'",
        );
        assert_eq!(out, "true");
    }

    #[test]
    fn string_length_limit() {
        let setup = "var s = 'x'.repeat(2 ** 29); var n = s.length; function name(f) { try { f(); return 'ok'; } catch (e) { return e.name; } }";

        let out = run_js(&format!("{setup} name(() => s + s)"));
        assert_eq!(out, "RangeError");

        let out = run_js(&format!(
            "{setup} name(() => {{ s += s; }}) + ' ' + (s.length === n)"
        ));
        assert_eq!(out, "RangeError true");

        let out = run_js(&format!("{setup} name(() => `${{s}}${{s}}`)"));
        assert_eq!(out, "RangeError");

        let out = run_js(&format!("{setup} name(() => [s, s].join(''))"));
        assert_eq!(out, "RangeError");

        let out = run_js(&format!("{setup} name(() => [s, {{}}, s].join(''))"));
        assert_eq!(out, "RangeError");

        let out =
            run_js("var s = 'x'.repeat(2 ** 30 - 35); [s, 0.5].join('').length === s.length + 3");
        assert_eq!(out, "true");

        let out = run_js("'ab' + 'cd' + 1 + ['x', 'y'].join('-')");
        assert_eq!(out, "abcd1x-y");
    }

    #[test]
    fn string_prototype_coercion() {
        let out = run_js("'lego'.charAt({ valueOf() { return 1; } })");
        assert_eq!(out, "e");

        let out = run_js("String.prototype.toUpperCase.call({ toString() { return 'ab'; } })");
        assert_eq!(out, "AB");

        let out = run_js("''.concat({ toString() { return 'x'; } }, 1)");
        assert_eq!(out, "x1");

        let out = run_js(
            "let log = ''; String.prototype.slice.call({ toString() { log += 't'; return 'abc'; } }, { valueOf() { log += 's'; return 1; } }); log",
        );
        assert_eq!(out, "ts");

        let out = run_js_err_name("String.prototype.trim.call(null)");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("'a'.charAt(Symbol())");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("'a'.indexOf('a', 1n)");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("'abc'.includes(/b/)");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("'abc'.repeat(-1)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("'abc'.repeat(Infinity)");
        assert_eq!(out, "RangeError");

        let (out, gcs) = run_js_gc(
            "String.prototype.slice.call({ toString() { return ['ab', 'cd'].join(''); } }, { valueOf() { const a = []; for (let i = 0; i < 500; i++) a.push({}); return 1; } })",
            64,
        );
        assert_eq!(out, "bcd");
        assert!(gcs > 0);
    }

    #[test]
    fn string_prototype_utf16_indices() {
        let out = run_js("'a\\u{1F600}b'.charAt(3)");
        assert_eq!(out, "b");

        let out = run_js("'a\\u{1F600}b'.slice(3)");
        assert_eq!(out, "b");

        let out = run_js("'a\\u{1F600}b'.substring(1, 3) === '\\u{1F600}'");
        assert_eq!(out, "true");

        let out = run_js("'a\\u{1F600}b'.codePointAt(1)");
        assert_eq!(out, "128512");

        let out = run_js("'a\\u{1F600}b'.at(-1)");
        assert_eq!(out, "b");

        let out = run_js("'\\u{1F600}'.lastIndexOf('', 1)");
        assert_eq!(out, "1");

        let out = run_js("'\\u{1F600}'.indexOf('', 1)");
        assert_eq!(out, "1");

        let out = run_js("'\\u{1F600}'.startsWith('', 1)");
        assert_eq!(out, "true");

        let out = run_js("'\\u{1F600}'.endsWith('', 1)");
        assert_eq!(out, "true");

        let out = run_js("'a\\u{1F600}b'.startsWith('b', 3)");
        assert_eq!(out, "true");

        let out = run_js("'word'.endsWith('r', 3)");
        assert_eq!(out, "true");

        let out = run_js("'abc'.padEnd(6, '12')");
        assert_eq!(out, "abc121");

        let out = run_js("'abc'.padStart(6, '\\u{1F600}').length");
        assert_eq!(out, "6");

        let out = run_js("'abc'.padStart(8, '\\u{1F600}x') === '\\u{1F600}x\\u{1F600}abc'");
        assert_eq!(out, "true");

        let out = run_js("'x'.padEnd(5, '\\u00e9') === 'x\\u00e9\\u00e9\\u00e9\\u00e9'");
        assert_eq!(out, "true");
    }

    #[test]
    fn string_non_ascii_index_loops() {
        let out = run_js(
            "var s = 'é' + 'a'.repeat(100000); var x = 0; for (var i = 0; i < s.length; i++) x += s.charCodeAt(i); x",
        );
        assert_eq!(out, "9700233");

        let out = run_js(
            "var s = '한국어 '.repeat(50000); var c = 0; for (var i = 0; i < s.length; i++) if (s[i] === ' ') c++; c + ',' + s.length",
        );
        assert_eq!(out, "50000,200000");

        let out = run_js(
            "var s = '😀a'.repeat(20000); var x = 0; for (var i = 0; i < s.length; i++) x += s.charCodeAt(i) + s.codePointAt(i); x",
        );
        assert_eq!(out, "5954540000");

        let out = run_js(
            "var s = 'é' + 'abcdefghij'.repeat(10000); var x = 0; for (var i = 0; i < s.length; i++) x += s.slice(i, i + 1).length + s.substring(i, i + 1).length + s.charAt(i).length + s.at(i).length; x",
        );
        assert_eq!(out, "400004");

        let out = run_js(
            "var s = 'é' + 'abcdefghij'.repeat(10000); var x = 0; for (var i = 0; i < s.length; i++) x += s.indexOf('a', i); x",
        );
        assert_eq!(out, "4999599983");

        let out = run_js(
            "var s = 'é' + 'abcdefghij'.repeat(10000); var x = 0; for (var i = 0; i < s.length; i++) if (s.startsWith('a', i)) x++; x",
        );
        assert_eq!(out, "10000");
    }

    #[test]
    fn string_non_ascii_index_positions() {
        let out = run_js(
            "var s = 'é' + 'a'.repeat(1000) + '😀' + 'b'.repeat(1000); s.length + ',' + s.indexOf('😀') + ',' + s.lastIndexOf('b') + ',' + s.indexOf('b', 1002)",
        );
        assert_eq!(out, "2003,1001,2002,1003");

        let out = run_js(
            "var s = 'é' + 'a'.repeat(1000) + '😀' + 'b'.repeat(1000); s.charCodeAt(1001) + ',' + s.charCodeAt(1002) + ',' + s.codePointAt(1001) + ',' + s.codePointAt(1002)",
        );
        assert_eq!(out, "55357,56832,128512,56832");

        let out = run_js(
            "var s = 'é' + 'a'.repeat(1000) + '😀' + 'b'.repeat(1000); s.slice(1001, 1003) === '😀' && s.slice(1002, 1004).length === 2 && s.slice(1000, 1002).length === 2",
        );
        assert_eq!(out, "true");

        let out = run_js(
            "var s = 'é' + 'a'.repeat(1000) + '😀' + 'b'.repeat(1000); s.startsWith('😀', 1001) + ',' + s.startsWith('b', 1003) + ',' + s.endsWith('😀', 1003) + ',' + s.includes('😀b')",
        );
        assert_eq!(out, "true,true,true,true");

        let out = run_js(
            "var s = 'é' + 'a'.repeat(1000); s.charCodeAt(1001) + ',' + s[1001] + ',' + s.at(-1)",
        );
        assert_eq!(out, "NaN,undefined,a");

        let out = run_js(
            "var s = '한'.repeat(5000); var t = s + 'x'; s.length + ',' + t.length + ',' + s.charCodeAt(4999) + ',' + t.charAt(5000)",
        );
        assert_eq!(out, "5000,5001,54620,x");
    }

    #[test]
    fn string_prototype_whitespace_and_locale() {
        let out = run_js("'\\uFEFF a \\u3000'.trim()");
        assert_eq!(out, "a");

        let out = run_js("'\\u0085a'.trim().length");
        assert_eq!(out, "2");

        assert_eq!(run_js("parseFloat('\\uFEFF1.5')"), "1.5");

        assert_eq!(run_js("parseFloat('\\u00851.5')"), "NaN");

        assert_eq!(run_js("BigInt('\\uFEFF12\\u3000')"), "12");

        assert_eq!(run_js("BigInt.asIntN(64, '\\uFEFF12')"), "12");

        assert_eq!(run_js("12n == '\\uFEFF12'"), "true");

        assert_eq!(
            run_js("try { BigInt('\\u008512'); } catch (e) { e.name; }"),
            "SyntaxError"
        );

        assert_eq!(run_js("/^\\s+x/.test('\\uFEFFx')"), "true");

        assert_eq!(run_js("/[\\S]/.test('\\uFEFF')"), "false");

        assert_eq!(run_js("/\\s/.test('\\u0085')"), "false");

        assert_eq!(run_js("/\\S/.test('\\u0085')"), "true");

        let out = run_js("'ABC'.toLocaleLowerCase()");
        assert_eq!(out, "abc");

        let out = run_js("'a\\u0308'.localeCompare('\\u00e4')");
        assert_eq!(out, "0");

        let out = run_js(
            "[String.prototype.indexOf.length, String.prototype.padEnd.length, String.prototype.normalize.length].join()",
        );
        assert_eq!(out, "1,1,0");
    }

    #[test]
    fn string_builtins_fast_paths_and_edge_cases() {
        let out = run_js(
            "const a = []; a.push('x', a, null, undefined, { toString() { return 'obj'; } }); a.join('-');",
        );
        assert_eq!(out, "x----obj");

        let out = run_js("['a', , 'b', 'café'].join('—');");
        assert_eq!(out, "a——b—café");

        let out = run_js("'a,b,,c'.split(',').join('|');");
        assert_eq!(out, "a|b||c");

        let out = run_js("'a,b,,c'.split(',', 2).join('|');");
        assert_eq!(out, "a|b");

        let out = run_js("'a,b,,c'.split(',', 0).length;");
        assert_eq!(out, "0");

        let out = run_js("'a,b,,c'.split(/,+/).join('|');");
        assert_eq!(out, "a|b|c");

        let out = run_js("'café'.split('').join('-');");
        assert_eq!(out, "c-a-f-é");

        let out = run_js("'token-0,token-1,token-2'.indexOf('token-1');");
        assert_eq!(out, "8");

        let out = run_js("'token-0,token-1,token-2'.indexOf('token-1', 9);");
        assert_eq!(out, "-1");

        let out = run_js("'token-0,token-1,token-2'.indexOf('token-1', -5);");
        assert_eq!(out, "8");

        let out = run_js("'token-0,token-1,token-2'.indexOf('token-1', NaN);");
        assert_eq!(out, "8");

        let out = run_js("'token-0,token-1,token-2'.indexOf('', 100);");
        assert_eq!(out, "23");

        let out = run_js("'héllo café'.indexOf('café');");
        assert_eq!(out, "6");

        let out = run_js("'AbC'.toUpperCase();");
        assert_eq!(out, "ABC");

        let out = run_js("'AbC'.toLowerCase();");
        assert_eq!(out, "abc");

        let out = run_js("'café'.toUpperCase();");
        assert_eq!(out, "CAFÉ");

        let out = run_js("'CAFÉ'.toLowerCase();");
        assert_eq!(out, "café");

        let out = run_js("'abc'.replace('b', \"[$&$'$`$$]\");");
        assert_eq!(out, "a[bca$]c");

        let out = run_js("'\u{e9}\u{1F600}x\u{1F600}'.replaceAll('\u{1F600}', (m, p) => p);");
        assert_eq!(out, "\u{e9}1x4");

        let out = run_js("Number.prototype[Symbol.split] = () => 'custom'; 'a1b'.split(1).join();");
        assert_eq!(out, "a,b");

        let out = run_js(
            "let log = ''; 'ab'.split({ toString() { log += 's'; return 'b'; } }, { valueOf() { log += 'l'; return 5; } }); log;",
        );
        assert_eq!(out, "ls");

        let (out, gcs) = run_js_gc(
            "const parts = []; for (let i = 0; i < 400; i++) parts.push('token-' + i);\nconst text = parts.join(',');\nconst upper = text.toUpperCase();\nlet found = 0;\nfor (let i = 0; i < 40; i++) if (text.indexOf('token-' + (i * 7)) >= 0) found++;\n[found, upper.toLowerCase().length, text.split(',').length].join(',');",
            64,
        );
        assert_eq!(out, "40,3889,400");
        assert!(gcs > 0);
    }

    #[test]
    fn vm_skip_reg_init_and_sentinel_fetch() {
        use sje_compiler::{CompiledModule, ExceptionHandler, FunctionProto, Instr};

        let prepare_meta = |src: &str| -> Vec<PreparedFuncMeta> {
            let module = compile_source(src, "test_reg_init.js").unwrap();
            let mut heap = Heap::new();
            let vm = Vm::new(module, &mut heap);
            vm.prepared.func_meta.clone()
        };

        let make_proto = |arity: u16,
                          num_regs: u16,
                          handlers: Vec<ExceptionHandler>,
                          code: Vec<Instr>|
         -> FunctionProto {
            FunctionProto {
                name_str: 0,
                arity,
                length: arity,
                has_rest: false,
                is_arrow: false,
                is_generator: false,
                is_async: false,
                is_method: false,
                is_class_constructor: false,
                uses_arguments: false,
                mapped_arguments: false,
                strict: false,
                num_regs,
                num_local_cells: 0,
                captured_params: Vec::new(),
                upvalues: Vec::new(),
                ic_count: 0,
                handlers,
                return_handlers: Vec::new(),
                source: Default::default(),
                code,
            }
        };

        let run_proto_with_poison =
            |callee: FunctionProto, arg: JsValue| -> (PreparedFuncMeta, JsValue) {
                let mut poison = make_proto(
                    0,
                    6,
                    Vec::new(),
                    vec![
                        Instr::LoadInt { dst: 0, imm: 111 },
                        Instr::LoadInt { dst: 1, imm: 222 },
                        Instr::LoadInt { dst: 2, imm: 333 },
                        Instr::LoadInt { dst: 3, imm: 444 },
                        Instr::LoadInt { dst: 4, imm: 555 },
                        Instr::LoadInt { dst: 5, imm: 666 },
                        Instr::Return { val: 0 },
                    ],
                );
                poison.name_str = 1;
                // A call of a known function runs it only while its global binding holds it.
                let entry = make_proto(
                    0,
                    5,
                    Vec::new(),
                    vec![
                        Instr::MakeClosure {
                            dst: 3,
                            proto_id: 1,
                        },
                        Instr::SetGlobal { name: 1, src: 3 },
                        Instr::MakeClosure {
                            dst: 4,
                            proto_id: 2,
                        },
                        Instr::SetGlobal { name: 0, src: 4 },
                        Instr::CallKnown {
                            dst: 0,
                            proto_id: 1,
                            args_start: 0,
                            argc: 0,
                        },
                        Instr::LoadConst { dst: 1, idx: 0 },
                        Instr::CallKnown {
                            dst: 2,
                            proto_id: 2,
                            args_start: 1,
                            argc: 1,
                        },
                        Instr::Return { val: 2 },
                    ],
                );
                let c = match arg.as_i32() {
                    Some(n) => sje_compiler::ConstValue::Int(n),
                    None => sje_compiler::ConstValue::Bool(arg == JsValue::TRUE),
                };
                let module = CompiledModule {
                    source: Default::default(),
                    module_record: Default::default(),
                    strings: vec![String::from("f"), String::from("p")],
                    constants: vec![c],
                    functions: vec![entry, poison, callee],
                    template_sites: Vec::new(),
                    module_deps: Vec::new(),
                };
                let mut heap = Heap::new();
                let mut vm = Vm::new(module, &mut heap);
                let meta = vm.prepared.func_meta[2];
                let res = vm.run(&mut heap).unwrap();
                (meta, res)
            };

        let meta = prepare_meta(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(15);",
        );
        assert!(!meta[1].needs_reg_init);
        assert_eq!(meta[1].init_regs, meta[1].arity);

        let out = run_js(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(20);",
        );
        assert_eq!(out, "6765");

        let out = run_js(
            "function poison() { let a = 1, b = 2, c = 3, d = 4, e = 5; return a + b + c + d + e; }\nfunction opt(a, b, c) { return [a, b, c].map(v => v === undefined ? 'U' : v).join(':'); }\npoison();\nconst f = opt;\n[opt(1), opt(1, 2), opt(), f(9)].join(',');",
        );
        assert_eq!(out, "1:U:U,1:2:U,U:U:U,9:U:U");

        let out = run_js(
            "function poison() { let a = 10, b = 20, c = 30, d = 40; return a + b + c + d; }\nfunction uninit() { let x; return x === undefined; }\nfunction condUninit(flag) { let x; if (flag) { x = 7; } return x === undefined ? 'U' : x; }\nfunction condInit(flag) { let x; if (flag) { x = 7; } else { x = 8; } return x; }\npoison();\n[uninit(), condUninit(false), condUninit(true), condInit(false), condInit(true)].join(',');",
        );
        assert_eq!(out, "true,U,7,8,7");

        let (meta, res) = run_proto_with_poison(
            make_proto(
                1,
                3,
                Vec::new(),
                vec![
                    Instr::JumpIfFalse { cond: 0, target: 2 },
                    Instr::LoadInt { dst: 1, imm: 99 },
                    Instr::Return { val: 1 },
                ],
            ),
            JsValue::FALSE,
        );
        assert!(meta.needs_reg_init);
        assert_eq!(res, JsValue::UNDEFINED);

        let (meta, res) = run_proto_with_poison(
            make_proto(
                1,
                3,
                Vec::new(),
                vec![
                    Instr::JumpIfFalse { cond: 0, target: 3 },
                    Instr::LoadInt { dst: 1, imm: 99 },
                    Instr::Jump { target: 4 },
                    Instr::LoadInt { dst: 1, imm: 42 },
                    Instr::Return { val: 1 },
                ],
            ),
            JsValue::FALSE,
        );
        assert!(!meta.needs_reg_init);
        assert_eq!(res, JsValue::from_i32(42));

        let (meta, res) = run_proto_with_poison(
            make_proto(
                1,
                3,
                vec![ExceptionHandler {
                    try_start: 0,
                    try_end: 2,
                    catch_pc: 2,
                    catch_reg: 2,
                }],
                vec![
                    Instr::LoadInt { dst: 1, imm: 5 },
                    Instr::Return { val: 1 },
                    Instr::Return { val: 1 },
                ],
            ),
            JsValue::TRUE,
        );
        assert!(meta.needs_reg_init);
        assert_eq!(res, JsValue::from_i32(5));

        let (out, gcs) = run_js_gc(
            "function deepAlloc(n) { const o = { v: n, s: 'n' + n }; if (n <= 0) return o.v; return o.v + deepAlloc(n - 1); }\nfunction shallowNoAlloc(n) { if (n < 2) return n; return shallowNoAlloc(n - 1) + shallowNoAlloc(n - 2); }\nfunction mix(n) { const a = { k: n }; const r = n > 0 ? mix(n - 1) : 0; const b = { m: n + 1 }; return a.k + b.m + r; }\nconst s1 = deepAlloc(45);\nconst s2 = shallowNoAlloc(14);\nconst s3 = mix(35);\nconst s4 = deepAlloc(30);\n[s1, s2, s3, s4].join(',');",
            2,
        );
        assert_eq!(out, "1035,377,1296,465");
        assert!(gcs > 0);

        let external_gc_out = {
            let module = compile_source(
                "function leaveObjects(n) { const a = { x: n }; const b = { y: n + 1 }; return n <= 0 ? a.x + b.y : leaveObjects(n - 1) + a.x; }\nfunction reuseFrames(n) { if (n <= 0) return { v: 1 }.v; const t = reuseFrames(n - 1); return t + ({ v: n }.v); }\nleaveObjects(20) + reuseFrames(20);",
                "test_external_gc.js",
            )
            .unwrap();
            let mut heap = Heap::new();
            heap.set_gc_threshold(2);
            let mut vm = Vm::new(module, &mut heap);
            let first = vm.run(&mut heap).unwrap();
            heap.collect_garbage(&[]);
            let second = vm.run(&mut heap).unwrap();
            format!(
                "{},{}",
                heap.value_to_string(first),
                heap.value_to_string(second)
            )
        };
        assert_eq!(external_gc_out, "422,422");
    }

    #[test]
    fn temporal_instant_and_now() {
        let out = run_js("Temporal.Instant.from('2020-01-01T00:00:00.5+01:00').toString()");
        assert_eq!(out, "2019-12-31T23:00:00.5Z");

        let out = run_js("new Temporal.Instant(-1n).epochMilliseconds");
        assert_eq!(out, "-1");

        let out =
            run_js("Temporal.Instant.fromEpochMilliseconds(1e12).epochNanoseconds === 10n ** 18n");
        assert_eq!(out, "true");

        let out = run_js(
            "Temporal.Instant.from('1970-01-01T00:00Z').add({ hours: 25 }).toString({ timeZone: '-02:30' })",
        );
        assert_eq!(out, "1970-01-01T22:30:00-02:30");

        let out = run_js(
            "Temporal.Instant.from('2020-01-01T00:00Z').until('2020-01-02T01:30:00.000000001Z', { largestUnit: 'hour', smallestUnit: 'minute', roundingMode: 'ceil' }).toString()",
        );
        assert_eq!(out, "PT25H31M");

        let out = run_js(
            "Temporal.Instant.from('2020-01-01T00:00:29.5Z').round({ smallestUnit: 'minute', roundingIncrement: 30 }).toString()",
        );
        assert_eq!(out, "2020-01-01T00:00:00Z");

        let out = run_js("Temporal.Instant.compare('2020-01-01T00:00Z', '2020-01-01T01:00+01:00')");
        assert_eq!(out, "0");

        let out =
            run_js("Temporal.Now.timeZoneId() + typeof Temporal.Now.instant().epochNanoseconds");
        assert_eq!(out, "UTCbigint");

        let out = run_js("Object.prototype.toString.call(Temporal.Now)");
        assert_eq!(out, "[object Temporal.Now]");

        let out = run_js_err_name("new Temporal.Instant(8640000000000000000001n)");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Temporal.Instant.from('2020-01-01T00:00')");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Temporal.Instant.from('1970-01-01T00:00Z').add({ days: 1 })");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name(
            "Temporal.Instant.prototype.toString.call(Temporal.Duration.from('PT1S'))",
        );
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn temporal_plain_date_and_time() {
        let out = run_js("new Temporal.PlainTime(13, 5, 9, 1).toString()");
        assert_eq!(out, "13:05:09.001");

        let out = run_js("Temporal.PlainTime.from('T23:59:60').add({ minutes: 1 }).toString()");
        assert_eq!(out, "00:00:59");

        let out = run_js(
            "Temporal.PlainTime.from({ hour: 25, minute: 3 }).toString({ smallestUnit: 'minute' })",
        );
        assert_eq!(out, "23:03");

        let out = run_js(
            "Temporal.PlainTime.from('12:34:56.789').round({ smallestUnit: 'second', roundingIncrement: 15 }).toString()",
        );
        assert_eq!(out, "12:35:00");

        let out = run_js(
            "Temporal.PlainTime.from('10:00').until('12:30', { largestUnit: 'minute' }).toString()",
        );
        assert_eq!(out, "PT150M");

        let out = run_js("Temporal.PlainDate.from('2024-01-31').add({ months: 1 }).toString()");
        assert_eq!(out, "2024-02-29");

        let out = run_js(
            "Temporal.PlainDate.from({ year: 2021, monthCode: 'M02', day: 31 }).toString({ calendarName: 'always' })",
        );
        assert_eq!(out, "2021-02-28[u-ca=iso8601]");

        let out = run_js(
            "const d = Temporal.PlainDate.from('2020-12-31'); [d.dayOfWeek, d.dayOfYear, d.weekOfYear, d.yearOfWeek, d.inLeapYear, d.monthCode].join()",
        );
        assert_eq!(out, "4,366,53,2020,true,M12");

        let out = run_js(
            "Temporal.PlainDate.from('2019-01-08').until('2021-09-07', { largestUnit: 'year' }).toString()",
        );
        assert_eq!(out, "P2Y7M30D");

        let out = run_js(
            "Temporal.PlainDate.from('2012-01-01').until('2012-02-01', { largestUnit: 'month', smallestUnit: 'week', roundingMode: 'ceil' }).toString()",
        );
        assert_eq!(out, "P1M");

        let out =
            run_js("Temporal.PlainDate.from('2020-03-15').with({ month: 2, day: 30 }).toString()");
        assert_eq!(out, "2020-02-29");

        let out = run_js(
            "Temporal.PlainDateTime.from('2020-01-01T23:30').add({ hours: 1, days: 1 }).toString()",
        );
        assert_eq!(out, "2020-01-03T00:30:00");

        let out = run_js("Temporal.PlainDateTime.from('2020-01-01T12:00').round('day').toString()");
        assert_eq!(out, "2020-01-02T00:00:00");

        let out = run_js(
            "Temporal.PlainDateTime.from('2020-02-29T12:00').since('2019-02-28T13:00', { largestUnit: 'year' }).toString()",
        );
        assert_eq!(out, "P11M28DT23H");

        let out = run_js(
            "Temporal.PlainDateTime.from('+275760-09-13T00:00').toPlainDate().equals('+275760-09-13')",
        );
        assert_eq!(out, "true");

        let out = run_js("Temporal.Now.plainDateISO('+01:00') instanceof Temporal.PlainDate");
        assert_eq!(out, "true");

        let out = run_js_err_name("Temporal.PlainDate.from('2020-01-01T00:00Z')");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name(
            "Temporal.PlainDate.from({ year: 2020, month: 13, day: 1 }, { overflow: 'reject' })",
        );
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Temporal.PlainDate.from({ year: 2020, day: 1 })");
        assert_eq!(out, "TypeError");

        let out = run_js_err_name("new Temporal.PlainDate(2020, 1, 1, 'gregory')");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name("Temporal.PlainTime.from('1214')");
        assert_eq!(out, "RangeError");

        let out = run_js_err_name(
            "Temporal.PlainDateTime.prototype.toString.call(Temporal.PlainDate.from('2020-01-01'))",
        );
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn temporal_year_month_and_month_day() {
        const ALIASES: &str = "const YM = Temporal.PlainYearMonth, MD = Temporal.PlainMonthDay;";
        let run = |src: &str| run_js(&format!("{ALIASES} {src}"));
        let run_err = |src: &str| run_js_err_name(&format!("{ALIASES} {src}"));

        let out = run("YM.from('2019-12-15').toString({ calendarName: 'always' })");
        assert_eq!(out, "2019-12-01[u-ca=iso8601]");

        let out = run("YM.from({ year: 2020, monthCode: 'M02' }).daysInMonth");
        assert_eq!(out, "29");

        let out = run("YM.from('2019-11').add({ months: 3 }).toString()");
        assert_eq!(out, "2020-02");

        let out = run("YM.from('2019-11').until('2021-02', { largestUnit: 'year' }).toString()");
        assert_eq!(out, "P1Y3M");

        let out = run("YM.from('2020-02').toPlainDate({ day: 31 }).toString()");
        assert_eq!(out, "2020-02-29");

        let out = run_js("Temporal.PlainDate.from('2021-07-04').toPlainYearMonth().toJSON()");
        assert_eq!(out, "2021-07");

        let out = run("MD.from('--02-29').toPlainDate({ year: 2021 }).toString()");
        assert_eq!(out, "2021-02-28");

        let out = run("MD.from({ year: 2021, month: 2, day: 30 }).toString()");
        assert_eq!(out, "02-28");

        let out = run("MD.from({ monthCode: 'M02', day: 29 }).with({ day: 1 }).toString()");
        assert_eq!(out, "02-01");

        let out = run("MD.from('--02-01').toString({ calendarName: 'critical' })");
        assert_eq!(out, "1972-02-01[!u-ca=iso8601]");

        let out = run_js("Temporal.PlainDate.from('2021-07-04').toPlainMonthDay().equals('07-04')");
        assert_eq!(out, "true");

        let out = run_err("YM.from('2019-11').add({ days: 1 })");
        assert_eq!(out, "RangeError");

        let out = run_err("YM.from('2019-11[u-ca=gregory]')");
        assert_eq!(out, "RangeError");

        let out = run_err("MD.from({ month: 2, day: 30 }, { overflow: 'reject' })");
        assert_eq!(out, "RangeError");

        let out = run_err("MD.prototype.toString.call(YM.from('2019-11'))");
        assert_eq!(out, "TypeError");
    }

    #[test]
    fn temporal_zoned_date_time() {
        const FIXTURES: &str = "const Z = Temporal.ZonedDateTime, u = Z.from('2020-01-01T00:00[UTC]'), \
                                d = Temporal.PlainDate.from('2020-01-01');";
        let run = |src: &str| run_js(&format!("{FIXTURES} {src}"));
        let run_err = |src: &str| run_js_err_name(&format!("{FIXTURES} {src}"));

        let out = run("Z.from('2020-01-01T12:00:00.5+05:30[+05:30]').toString()");
        assert_eq!(out, "2020-01-01T12:00:00.5+05:30[+05:30]");

        let out = run("new Z(0n, 'etc/utc').toString({ timeZoneName: 'critical' })");
        assert_eq!(out, "1970-01-01T00:00:00+00:00[!Etc/UTC]");

        let out = run("new Z(0n, 'UTC').toString({ calendarName: 'always' })");
        assert_eq!(out, "1970-01-01T00:00:00+00:00[UTC][u-ca=iso8601]");

        let out = run("Z.from({ year: 2020, month: 1, day: 1, timeZone: 'Etc/GMT+5' }).toString()");
        assert_eq!(out, "2020-01-01T00:00:00-05:00[Etc/GMT+5]");

        let out = run("Z.from('2020-01-31T10:00[UTC]').add({ months: 1 }).toString()");
        assert_eq!(out, "2020-02-29T10:00:00+00:00[UTC]");

        let out = run("Z.from('2020-01-31T10:00[UTC]').hoursInDay");
        assert_eq!(out, "24");

        let out = run("Z.from('2020-01-31T10:00[-03:30]').offset");
        assert_eq!(out, "-03:30");

        let out = run("u.until('2021-03-01T12:00[UTC]', { largestUnit: 'year' }).toString()");
        assert_eq!(out, "P1Y2MT12H");

        let out = run("Z.from('2020-01-01T13:00[-02:00]').round('day').toString()");
        assert_eq!(out, "2020-01-02T00:00:00-02:00[-02:00]");

        let out = run("u.with({ hour: 1, offset: '+01:00' }, { offset: 'use' }).epochMilliseconds");
        assert_eq!(out, "1577836800000");

        let out = run("u.getTimeZoneTransition('next')");
        assert_eq!(out, "null");

        let out = run("new Temporal.Instant(0n).toZonedDateTimeISO('-08:00').toString()");
        assert_eq!(out, "1969-12-31T16:00:00-08:00[-08:00]");

        let out = run("d.toZonedDateTime({ timeZone: 'UTC', plainTime: '12:00' }).toString()");
        assert_eq!(out, "2020-01-01T12:00:00+00:00[UTC]");

        let out = run("Temporal.Duration.from('P1D').total({ unit: 'hour', relativeTo: u })");
        assert_eq!(out, "24");

        let out = run("u.equals('2020-01-01T00:00+00:00[GMT]')");
        assert_eq!(out, "true");

        let out = run_err("Z.from('2020-01-01T00:00[America/New_York]')");
        assert_eq!(out, "RangeError");

        let out = run_err("Z.from('2020-01-01T00:00+01:00[UTC]')");
        assert_eq!(out, "RangeError");

        let out = run_err("Z.from({ year: 2020, month: 1, day: 1 })");
        assert_eq!(out, "TypeError");

        let out = run_err("u.until('2020-01-02T00:00[+01:00]', { largestUnit: 'day' })");
        assert_eq!(out, "RangeError");
    }

    #[test]
    fn direct_fused_emission_and_coerce_this_semantics() {
        let out = run_js("function f(a) { if (a < (a = 2)) return a; return -1; } f(1);");
        assert_eq!(out, "2");

        let out = run_js("function f(a) { if (a < (a = 1)) return a; return -1; } f(2);");
        assert_eq!(out, "-1");

        let out = run_js("function f(a) { if (a <= (a = 0)) return a; return -1; } f(0);");
        assert_eq!(out, "0");

        let out =
            run_js("function f(a) { let n = 0; while (a < (a = 2)) { n++; } return n; } f(1);");
        assert_eq!(out, "1");

        let out =
            run_js("function f(a) { let n = 0; for (; a < (a = 2); ) { n++; } return n; } f(1);");
        assert_eq!(out, "1");

        let out = run_js("function f(a) { return a < (a = 2) ? a : -1; } f(1);");
        assert_eq!(out, "2");

        let out = run_js("function f(x) { return Object.is(x + -0.0, -0.0); } f(-0.0);");
        assert_eq!(out, "true");

        let out = run_js("function f(x) { x += -0.0; return Object.is(x, -0.0); } f(-0.0);");
        assert_eq!(out, "true");

        let out = run_js("function f(x) { return Object.is(x - 0, -0.0); } f(-0.0);");
        assert_eq!(out, "true");

        let out =
            run_js("function f(x) { return (x + 32767) + (x + 32768) + (x - -32768); } f(1);");
        assert_eq!(out, "98306");

        let out = run_js(
            "let log = ''; function f() { using r = { [Symbol.dispose]() { log += 'd'; } }; return 7; } f() + ':' + log;",
        );
        assert_eq!(out, "7:d");

        let out = run_js(
            "let log = ''; function f() { using r = { [Symbol.dispose]() { log += 'd'; } }; throw 9; } try { f(); } catch (e) { log += e; } log;",
        );
        assert_eq!(out, "d9");

        let out = run_js(
            "function f() { try { return typeof this; } catch (e) { return 'err'; } } f.call(42);",
        );
        assert_eq!(out, "object");

        let out = run_js(
            "let log = ''; function* g() { try { yield typeof this; } finally { log = typeof this; } } const it = g.call(1); const a = it.next().value; it.return(); a + ':' + log;",
        );
        assert_eq!(out, "object:object");
    }
}
