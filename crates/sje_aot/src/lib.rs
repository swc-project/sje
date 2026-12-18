//! Cranelift native AOT compiler and in-memory execution engine for SJE.

pub mod codegen;
mod liveness;
pub mod rt_helpers;

use cranelift_jit::{JITBuilder, JITModule};
use cranelift_object::{ObjectBuilder, ObjectModule};
use sje_compiler::{CompiledModule, compile_source};
use sje_runtime::{Heap, JsError, JsResult};
use sje_value::JsValue;
use sje_vm::Vm;

use crate::{
    codegen::{build_host_isa, compile_to_cranelift},
    rt_helpers::{AotContext, EXCEPTION_SENTINEL, lookup_runtime_symbol},
};

/// Native execution engine backed by Cranelift-compiled machine code with
/// seamless fallback to [`Vm`] for non-native functions.
pub struct AotEngine {
    _jit: JITModule,
    entry_ptr: Option<*const u8>,
    pub compiled_count: usize,
    pub total_count: usize,
}

impl AotEngine {
    /// Ahead-of-time compiles all eligible functions in `module` to host machine code.
    pub fn compile(module: &CompiledModule) -> Result<Self, String> {
        let isa = build_host_isa(cfg!(target_arch = "x86_64"))?;
        let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        builder.symbol_lookup_fn(Box::new(lookup_runtime_symbol));
        let mut jit = JITModule::new(builder);
        let fn_ids = compile_to_cranelift(module, &mut jit)?;
        jit.finalize_definitions().map_err(|e| e.to_string())?;

        let compiled_count = fn_ids.iter().filter(|f| f.is_some()).count();
        let entry_ptr = fn_ids[0].map(|id| jit.get_finalized_function(id));

        Ok(Self {
            _jit: jit,
            entry_ptr,
            compiled_count,
            total_count: module.functions.len(),
        })
    }

    /// Executes the module entry using native Cranelift code if eligible,
    /// falling back to the register VM otherwise.
    pub fn execute(&self, vm: &mut Vm, heap: &mut Heap) -> JsResult<JsValue> {
        let Some(entry) = self.entry_ptr else {
            return vm.run(heap);
        };

        let consts_ptr = vm.prepared.consts.as_ptr() as *const u64;
        let str_ids_ptr = vm.prepared.str_ids.as_ptr() as *const u32;
        let ics_ptrs_vec: Vec<*mut sje_runtime::ShapeIc> =
            vm.prepared.ics.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let fast_arrays_ptr = heap.fast_arrays.as_ptr();
        let fast_objects_ptr = heap.fast_objects.as_ptr();
        let global_this = JsValue::from_obj_id(heap.global_obj).raw_bits();
        let native_roots_head = heap.native_roots_head();

        let mut ctx = AotContext {
            heap: heap as *mut Heap,
            vm: vm as *mut Vm,
            consts_ptr,
            str_ids_ptr,
            fast_arrays_ptr,
            fast_objects_ptr,
            ics_ptrs: ics_ptrs_vec.as_ptr(),
            native_roots_head,
            last_error: None,
        };

        let entry_fn: extern "C" fn(*mut AotContext, u64) -> u64 =
            unsafe { std::mem::transmute(entry) };
        let raw = entry_fn(&mut ctx as *mut AotContext, global_this);
        if raw == EXCEPTION_SENTINEL {
            Err(ctx
                .last_error
                .unwrap_or_else(|| JsError::error("Unknown native exception")))
        } else {
            if heap.has_pending_microtask_work() {
                heap.drain_microtasks(vm)?;
            }
            Ok(JsValue::from_raw_bits(raw))
        }
    }
}

/// Emits a native platform object file (`.o` / `.obj`) containing Cranelift-compiled
/// machine code for all eligible functions in `module`.
pub fn emit_object_bytes(module: &CompiledModule, name: &str) -> Result<Vec<u8>, String> {
    let isa = build_host_isa(true)?;
    let obj_builder = ObjectBuilder::new(isa, name, cranelift_module::default_libcall_names())
        .map_err(|e| e.to_string())?;
    let mut obj_module = ObjectModule::new(obj_builder);
    compile_to_cranelift(module, &mut obj_module)?;
    let product = obj_module.finish();
    product.emit().map_err(|e| e.to_string())
}

/// Convenience helper compiling and executing JS source via Cranelift AOT.
pub fn eval_aot_source(source: &str, filename: &str) -> JsResult<(JsValue, Heap)> {
    let module = compile_source(source, filename).map_err(|e| JsError::syntax_error(e.message))?;
    let engine = AotEngine::compile(&module).map_err(JsError::error)?;
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    let val = engine.execute(&mut vm, &mut heap)?;
    Ok((val, heap))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_both_with(
        src: &str,
        check_aot: impl FnOnce(&CompiledModule, &AotEngine),
    ) -> (String, String) {
        let m1 = compile_source(src, "parity.js").unwrap();
        let mut h1 = Heap::new();
        h1.enable_output_capture();
        let mut vm1 = Vm::new(m1, &mut h1);
        let v1 = vm1.run(&mut h1).unwrap();
        let out_vm = if !h1.captured_output().is_empty() {
            h1.captured_output().join("\n")
        } else {
            h1.value_to_string(v1)
        };

        let m2 = compile_source(src, "parity.js").unwrap();
        let engine = AotEngine::compile(&m2).unwrap();
        check_aot(&m2, &engine);
        let mut h2 = Heap::new();
        h2.enable_output_capture();
        let mut vm2 = Vm::new(m2, &mut h2);
        let v2 = engine.execute(&mut vm2, &mut h2).unwrap();
        let out_aot = if !h2.captured_output().is_empty() {
            h2.captured_output().join("\n")
        } else {
            h2.value_to_string(v2)
        };

        (out_vm, out_aot)
    }

    fn run_both(src: &str) -> (String, String) {
        run_both_with(src, |_, _| {})
    }

    fn assert_all_native(module: &CompiledModule, engine: &AotEngine) {
        assert!(engine.entry_ptr.is_some());
        assert_eq!(engine.compiled_count, engine.total_count);
        assert!(
            module
                .functions
                .iter()
                .all(|proto| codegen::is_native_eligible(module, proto))
        );
    }

    fn run_both_native(src: &str) -> (String, String) {
        run_both_with(src, assert_all_native)
    }

    fn run_both_native_rem(src: &str) -> (String, String) {
        run_both_with(src, |module, engine| {
            assert_all_native(module, engine);
            assert!(module.functions[1..].iter().any(|proto| {
                proto
                    .code
                    .iter()
                    .any(|instr| matches!(instr, sje_compiler::Instr::Rem { .. }))
            }));
        })
    }

    fn run_aot_native_err(src: &str) -> (bool, Vec<String>) {
        let m = compile_source(src, "parity.js").unwrap();
        let engine = AotEngine::compile(&m).unwrap();
        assert!(engine.entry_ptr.is_some());
        let mut h = Heap::new();
        h.enable_output_capture();
        let mut vm = Vm::new(m, &mut h);
        let is_err = engine.execute(&mut vm, &mut h).is_err();
        (is_err, h.captured_output().to_vec())
    }

    #[test]
    fn vm_and_aot_parity() {
        let (vm, aot) = run_both(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(20);",
        );
        assert_eq!(vm, "6765");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function loop(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }\nloop(10000);",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "const pts = []; for (let i = 0; i < 10; i++) pts.push({ x: i, y: i * 2 }); let s = 0; for (let i = 0; i < pts.length; i++) s += pts[i].x + pts[i].y; s;",
        );
        assert_eq!(vm, "135");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both("let x = 2147483647; x + 1;");
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        // Pure i32 twin deoptimization on overflow, float arg, and -0.0 multiplication
        let (vm, aot) = run_both(
            "function add(a, b) { return a + b; }\n[add(1, 2), add(2147483647, 5), add(1.5, 2.5)].join(',');",
        );
        assert_eq!(vm, "3,2147483652,4");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both("function mul(a, b) { return a * b; }\nObject.is(mul(0, -5), -0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        // Inline array bounds & shape IC update/transition parity
        let (vm, aot) = run_both(
            "const a = [1, 2, 3]; a[1] = 20; a[5] = 50; const o = { x: 1, y: 2 }; o.x = 10; const f = Object.freeze({ x: 7 }); f.x = 99; [a[0], a[1], a[4], a[5], a[-1], o.x, f.x].join(',');",
        );
        assert_eq!(vm, "1,20,,50,,10,7");
        assert_eq!(vm, aot);

        // BigInt, Symbol keys, and getter/setter descriptor parity
        let (vm, aot) = run_both(
            "let n = 100n; n++; const s = Symbol('t'); const o = { _x: 5, get x() { return this._x * 3; }, set x(v) { this._x = v; }, [s]: n }; o.x = 7; [o.x, o[s], typeof o[s]].join(',');",
        );
        assert_eq!(vm, "21,101,bigint");
        assert_eq!(vm, aot);

        // Object literal data properties replace prior accessors and remain AOT-eligible
        let lit_src = "let hits = 0; const k = 'y'; const o = { get x() { return 1; }, set x(v) { hits++; }, x: 2, set y(v) { hits++; }, [k]: 3 }; [o.x, o.y, hits].join(',');";
        let lit_mod = compile_source(lit_src, "lit.js").unwrap();
        let lit_eng = AotEngine::compile(&lit_mod).unwrap();
        assert!(lit_eng.entry_ptr.is_some());
        let (vm, aot) = run_both(lit_src);
        assert_eq!(vm, "2,3,0");
        assert_eq!(vm, aot);

        // Layer 2 syntax, classes, private fields, optional chaining, and try/finally parity
        let (vm, aot) = run_both(
            "class A { #v = 4; get() { return this.#v; } }\nclass B extends A { get() { return super.get() + 1; } }\nconst b = new B(); const o = null; [b.get(), o?.a.b, typeof missingGlobal].join(',');",
        );
        assert_eq!(vm, "5,,undefined");
        assert_eq!(vm, aot);

        // Layer 3 iterators, generators, Promise, and async/await parity
        let (vm, aot) = run_both(
            "function* g() { yield 1; yield 2; yield 3; }\nasync function run() { const s = Iterator.from(g()).map(x => x * 10).reduce((a, b) => a + b, 0); return await Promise.resolve(s); }\nrun().then(v => console.log(v));",
        );
        assert_eq!(vm, "60");
        assert_eq!(vm, aot);

        // Layer 4 RegExp, Proxy, Reflect, and WeakMap parity
        let (vm, aot) = run_both(
            "const p = new Proxy({ n: 3 }, { get(t, k) { return Reflect.get(t, k) * 2; } }); const wm = new WeakMap(); wm.set(p, 'ok'); ['abc123'.match(/\\d+/)[0], p.n, wm.get(p)].join(',');",
        );
        assert_eq!(vm, "123,6,ok");
        assert_eq!(vm, aot);

        // Layer 5 TypedArray, DataView, base64/hex, and Atomics parity
        let (vm, aot) = run_both(
            "const a = new Int32Array(4); for (let i = 0; i < 4; i++) a[i] = i * 10; Atomics.add(a, 2, 5); [a[2], Uint8Array.fromHex('4142').toBase64()].join(',');",
        );
        assert_eq!(vm, "25,QUI=");
        assert_eq!(vm, aot);

        // Layer 6 Date, Math.sumPrecise, Set methods, JSON.rawJSON, and Function.bind parity
        let (vm, aot) = run_both(
            "const d = new Date('2026-06-15T00:00:00Z'); const s = new Set([1, 2]).union(new Set([2, 3])); [d.getUTCFullYear(), Math.sumPrecise([1e20, 1, -1e20]), [...s].join(','), JSON.stringify({ n: JSON.rawJSON('99') })].join('|');",
        );
        assert_eq!(vm, "2026|1|1,2,3|{\"n\":99}");
        assert_eq!(vm, aot);

        // Object spread getter exception aborts AOT execution without running later side effects
        let (is_err, output) = run_aot_native_err(
            "const o = { get x() { throw new Error('boom'); } }; const copy = { ...o }; console.log('after'); copy;",
        );
        assert!(is_err);
        assert!(output.is_empty());

        let (vm, aot) = run_both(
            "const s = { get a() { delete this.b; return 1; }, b: 2 }; Object.keys({ ...s }).join(',');",
        );
        assert_eq!(vm, "a");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "let bRead = false; const s = { get a() { Object.defineProperty(this, 'b', { enumerable: false }); return 1; }, get b() { bRead = true; return 2; } }; [Object.keys({ ...s }).join(','), bRead].join('|');",
        );
        assert_eq!(vm, "a|false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "const s = { get a() { Object.defineProperty(this, 'b', { enumerable: true }); return 1; } }; Object.defineProperty(s, 'b', { value: 2, enumerable: false, configurable: true }); const c = { ...s }; [Object.keys(c).join(','), c.b].join('|');",
        );
        assert_eq!(vm, "a,b|2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "const s = { get a() { this.added = 9; return 1; } }; Object.keys({ ...s }).join(',');",
        );
        assert_eq!(vm, "a");
        assert_eq!(vm, aot);
    }

    /// Runs `src` on the AOT engine with a collection on every VM step, and
    /// returns the completion value and the heap.
    fn run_aot_with_eager_gc(src: &str) -> (String, Heap) {
        let module = compile_source(src, "gc.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        heap.gc_threshold = 1;
        let val = engine.execute(&mut vm, &mut heap).unwrap();
        (heap.value_to_string(val), heap)
    }

    fn native_roots_unlinked(heap: &mut Heap) -> bool {
        unsafe { (*heap.native_roots_head()).is_null() }
    }

    #[test]
    fn native_frames_are_gc_roots() {
        // `vmOnly` uses `arguments`, so the VM runs it and collects garbage
        // while native frames hold the only references to `keep`.
        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmOnly() { return [arguments.length, {}]; }\nfunction main() { const keep = { n: 42 }; vmOnly(); return keep.n; }\nmain();",
        );
        assert_eq!(out, "42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmOnly() { return [arguments.length, {}]; }\nfunction mid(x) { vmOnly(); return x; }\nfunction main() { const keep = { n: 42 }; return mid(1) + keep.n; }\nmain();",
        );
        assert_eq!(out, "43");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function main(o) { const keep = [42]; const s = 2 * o; return keep[0] + s; }\nmain({ valueOf() { return arguments.length + 1; } });",
        );
        assert_eq!(out, "44");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmOnly() { return [arguments.length, {}]; }\nfunction read(a) { vmOnly(); return a[0]; }\nfunction main() { return read([42]); }\nmain();",
        );
        assert_eq!(out, "42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmOnly() { return [arguments.length, {}]; }\nfunction make(n) { return [n + 1]; }\nfunction bump(a) { a = make(a[0]); vmOnly(); return a[0]; }\nfunction main() { return bump([42]); }\nmain();",
        );
        assert_eq!(out, "43");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmThrow() { throw new Error(String(arguments.length)); }\nfunction nativeCall() { const o = {}; vmThrow(); return o; }\nlet r; try { nativeCall(); } catch (e) { r = e.message; }\nr;",
        );
        assert_eq!(out, "0");
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn emits_native_object_file() {
        let module = compile_source(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(10);",
            "fib.js",
        )
        .unwrap();
        assert!(codegen::is_pure_int_eligible(
            &module,
            1,
            &module.functions[1]
        ));
        let obj = emit_object_bytes(&module, "fib").unwrap();
        assert!(!obj.is_empty());

        let loop_mod = compile_source(
            "function sumLoop(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }\nsumLoop(10);",
            "loop.js",
        )
        .unwrap();
        assert!(codegen::is_pure_int_eligible(
            &loop_mod,
            1,
            &loop_mod.functions[1]
        ));
    }

    #[test]
    fn dynamic_eval_refreshes_aot_views() {
        let src = "let total = 0;\nfor (let i = 0; i < 64; i++) { total += eval('(\"s\" + ' + i + ')').length + new Function('a', 'return a + ' + i)(1); }\nconst obj = { tag: 'after-eval' };\n[total, obj.tag, Math.max(1, 2)].join('|');";
        let module = compile_source(src, "eval_refresh.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert!(engine.entry_ptr.is_some());
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        let val = engine.execute(&mut vm, &mut heap).unwrap();
        assert_eq!(heap.value_to_string(val), "2262|after-eval|2");

        let (vm_out, aot_out) = run_both(src);
        assert_eq!(vm_out, aot_out);
    }

    fn run_native_aot(src: &str) -> JsResult<JsValue> {
        let module = compile_source(src, "spread.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert!(engine.entry_ptr.is_some());
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        engine.execute(&mut vm, &mut heap)
    }

    #[test]
    fn array_spread_propagates_iterable_errors() {
        let err = run_native_aot("const x = { [Symbol.iterator]() { throw 42; } }; [...x].length;")
            .unwrap_err();
        assert!(matches!(err, JsError::Thrown(v) if v == JsValue::from_i32(42)));

        let err = run_native_aot(
            "const x = { [Symbol.iterator]() { return { next() { throw 'boom'; } }; } }; [...x];",
        )
        .unwrap_err();
        assert!(matches!(err, JsError::Thrown(_)));

        let err = run_native_aot("const x = 123; [...x];").unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
    }

    #[test]
    fn runtime_fast_paths_array_push_length_and_define_own_prop() {
        let (vm, aot) = run_both_native(
            "const a = []; let r = 0; for (let i = 0; i < 32; i++) r = a.push(i * 3); [r, a.length, a[0], a[31]].join(',');",
        );
        assert_eq!(vm, "32,32,0,93");
        assert_eq!(vm, aot);

        let err = run_native_aot("const a = Object.freeze([1, 2]); a.push(3);").unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));

        let (vm, aot) = run_both_native(
            "const o = { vals: [], push(x) { this.vals.push(x + 1); return 99; } }; [o.push(4), o.vals[0]].join(',');",
        );
        assert_eq!(vm, "99,5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "const a = Object.freeze([10, 20, 30]); [a.length, ''.length, 'hello'.length, 'a😀b'.length].join(',');",
        );
        assert_eq!(vm, "3,0,5,4");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "let sum = 0; for (let i = 0; i < 8; i++) { const o = { a: i, b: i * 2, a: i + 10 }; sum += o.a + o.b; } sum;",
        );
        assert_eq!(vm, "164");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("const o = { get x() { return 1; }, x: 2 }; o.x;");
        assert_eq!(vm, "2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "const seen = [];\nclass Base { constructor(t) { return new Proxy(t, { defineProperty(target, k, d) { seen.push(k + ':' + d.value); return Reflect.defineProperty(target, k, d); } }); } }\nclass Sub extends Base { x = 7; }\nconst s = new Sub({}); [s.x, seen.join('|')].join(',');",
        );
        assert_eq!(vm, "7,x:7");
        assert_eq!(vm, aot);

        let err = eval_aot_source(
            "class Base { constructor() { return new Proxy({}, { defineProperty() { return false; } }); } }\nclass Sub extends Base { x = 1; }\nnew Sub();",
            "proxy_field.js",
        )
        .map(|(v, _)| v)
        .unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
    }

    #[test]
    fn float_and_remainder_fast_path_parity() {
        let (vm, aot) = run_both_native(
            "function mandelbrot(size) { let inside = 0; for (let y = 0; y < size; y++) { for (let x = 0; x < size; x++) { const cr = (2 * x) / size - 1.5; const ci = (2 * y) / size - 1; let zr = 0; let zi = 0; let escaped = false; for (let i = 0; i < 50; i++) { const t = zr * zr - zi * zi + cr; zi = 2 * zr * zi + ci; zr = t; if (zr * zr + zi * zi > 4) { escaped = true; break; } } if (!escaped) inside++; } } return inside; }\nmandelbrot(32);",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return a + 1.5; }\nf(3);");
        assert_eq!(vm, "4.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return a - 1.5; }\nf(3);");
        assert_eq!(vm, "1.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return a * 1.5; }\nf(3);");
        assert_eq!(vm, "4.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a, b) { return a / b; }\nf(3, 1.5);");
        assert_eq!(vm, "2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return (a / 1) + 1; }\nf(3);");
        assert_eq!(vm, "4");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return (a / 1) - 1; }\nf(3);");
        assert_eq!(vm, "2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return -(a / 1); }\nf(3);");
        assert_eq!(vm, "-3");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_native("function f(a) { return a + -0.0; }\nObject.is(f(-0.0), -0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return a < 1.5; }\nf(3);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return a <= 1.5; }\nf(3);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return a > 1.5; }\nf(3);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a) { return a >= 1.5; }\nf(3);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a, b) { return a / b; }\nf(1, 0);");
        assert_eq!(vm, "Infinity");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a, b) { return a / b; }\nf(-1, 0);");
        assert_eq!(vm, "-Infinity");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(a, b) { return a / b; }\nf(0, 0);");
        assert_eq!(vm, "NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return Object.is(-x, -0.0); }\nf(0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_native("function f(x) { return Object.is(x * -5 + 0.0 - 0.0, -0.0); }\nf(0);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return (x / 0) < 1; }\nf(0);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return (x / 0) <= 1; }\nf(0);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return (x / 0) > 1; }\nf(0);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return (x / 0) >= 1; }\nf(0);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { const n = x / 0; return n < n; }\nf(0);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return -0.0 < x; }\nf(0);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return -0.0 <= x; }\nf(0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function floatLoop() { let s = 0; for (let x = 0.5; x < 5; x = x + 1) s = s + x; return s; }\nfloatLoop();",
        );
        assert_eq!(vm, "12.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native_rem(
            "function f(a, b) { return a % b; }\nObject.is(f(-2147483648, -1), -0);",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_native_rem("function f(a, b) { return a % b; }\nObject.is(f(-4, 2), -0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_native_rem("function f(a, b) { return a % b; }\nObject.is(f(4, -2), 0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native_rem("function f(a, b) { return a % b; }\nf(-5, 2);");
        assert_eq!(vm, "-1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native_rem("function f(a, b) { return a % b; }\nf(5, -2);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native_rem("function f(a, b) { return a % b; }\nf(5, 0);");
        assert_eq!(vm, "NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native_rem("function f(a, b) { return a % b; }\nf(5.5, 2);");
        assert_eq!(vm, "1.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "const arr = [10, 20, 30]; function f() { let k = 1.5 - 0.5; return arr[k + 1]; }\nf();",
        );
        assert_eq!(vm, "30");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(x) { return 'v:' + (x / 2); }\nf(5);");
        assert_eq!(vm, "v:2.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f(x, o) { return (x / 2) + o; }\nf(5, { valueOf() { return 1.5; } });",
        );
        assert_eq!(vm, "4");
        assert_eq!(vm, aot);
    }
}
