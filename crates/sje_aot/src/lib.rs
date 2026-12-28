//! Cranelift native code generation for SJE.
//!
//! [`emit_object_bytes`] compiles a module ahead of time to a native object
//! file that runs when it is linked with `sje_aot_rt`. With the `jit` feature, `AotEngine` also compiles a module to machine
//! code in memory at run time.

pub mod codegen;
mod dispatch_budget;
#[cfg(feature = "jit")]
mod jit;
mod liveness;

use std::sync::Arc;

use cranelift_codegen::{ir::Endianness, isa::TargetIsa};
use cranelift_module::{DataDescription, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use sje_aot_rt::{AOT_ABI_VERSION, LINKED_MODULE_SYMBOL};
use sje_compiler::{CompiledModule, encode_module};

pub use target_lexicon::Triple;

#[cfg(feature = "jit")]
pub use crate::jit::{AotEngine, eval_aot_source};
use crate::{
    codegen::{CompiledCranelift, build_host_isa, build_target_isa, compile_to_cranelift_module},
    dispatch_budget::plan_native_fns,
};

/// Emits a native platform object file (`.o` / `.obj`) for `module`.
///
/// The object file contains machine code for all eligible functions, the
/// `.sjec` bytecode of the module for the functions that run in the VM, and a
/// [`LinkedModule`](sje_aot_rt::LinkedModule) descriptor named
/// [`LINKED_MODULE_SYMBOL`]. A program that links the object file with
/// `sje_aot_rt` runs the module with
/// [`run_linked_module`](sje_aot_rt::run_linked_module).
///
/// The machine code is for the host and may use every CPU feature of the
/// host. Use [`emit_target_object_bytes`] for code that must run on other
/// machines.
pub fn emit_object_bytes(module: &CompiledModule, name: &str) -> Result<Vec<u8>, String> {
    emit_object_with_isa(module, name, None, build_host_isa(true)?)
}

/// Emits a native object file like [`emit_object_bytes`], with machine code for
/// `target` that uses only the baseline CPU features of its architecture.
///
/// `x86_64` and `aarch64` targets are supported. A target with an architecture
/// other than the host architecture needs the `cross-target` feature. The
/// object file format follows the target: ELF, Mach-O, or COFF.
pub fn emit_target_object_bytes(
    module: &CompiledModule,
    name: &str,
    target: &Triple,
) -> Result<Vec<u8>, String> {
    emit_object_with_isa(module, name, None, build_target_isa(target, true)?)
}

/// Emits a native object file for a script at `script_path`, like
/// [`emit_object_bytes`] for the host or like [`emit_target_object_bytes`]
/// for `target`.
///
/// The object file stores `script_path`. A program that runs the module with
/// [`run_linked_module`](sje_aot_rt::run_linked_module) resolves the relative
/// dynamic imports of the script from this path, as the VM does for a script
/// that it runs from source. Use an absolute path.
pub fn emit_script_object_bytes(
    module: &CompiledModule,
    name: &str,
    script_path: &str,
    target: Option<&Triple>,
) -> Result<Vec<u8>, String> {
    let isa = match target {
        Some(target) => build_target_isa(target, true)?,
        None => build_host_isa(true)?,
    };
    emit_object_with_isa(module, name, Some(script_path), isa)
}

fn emit_object_with_isa(
    module: &CompiledModule,
    name: &str,
    script_path: Option<&str>,
    isa: Arc<dyn TargetIsa>,
) -> Result<Vec<u8>, String> {
    let obj_builder = ObjectBuilder::new(isa, name, cranelift_module::default_libcall_names())
        .map_err(|e| e.to_string())?;
    let mut obj_module = ObjectModule::new(obj_builder);
    let compiled = compile_to_cranelift_module(module, &mut obj_module)?;
    define_linked_module(&mut obj_module, module, script_path, &compiled)?;
    let product = obj_module.finish();
    product.emit().map_err(|e| e.to_string())
}

/// Defines the bytecode, the native function table, and the
/// [`LINKED_MODULE_SYMBOL`] descriptor in `obj`.
///
/// The layouts match `#[repr(C)]` `NativeFnEntry` and `LinkedModule` for the
/// pointer width and the byte order of the target.
fn define_linked_module(
    obj: &mut ObjectModule,
    module: &CompiledModule,
    script_path: Option<&str>,
    compiled: &CompiledCranelift,
) -> Result<(), String> {
    let ptr = obj.isa().pointer_bytes() as usize;
    let big_endian = obj.isa().endianness() == Endianness::Big;
    let put_u16 = |buf: &mut [u8], off: usize, v: u16| {
        let bytes = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 2].copy_from_slice(&bytes);
    };
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        let bytes = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 4].copy_from_slice(&bytes);
    };
    let put_u64 = |buf: &mut [u8], off: usize, v: u64| {
        let bytes = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 8].copy_from_slice(&bytes);
    };
    let put_usize = |buf: &mut [u8], off: usize, v: usize| {
        if ptr == 8 {
            put_u64(buf, off, v as u64);
        } else {
            put_u32(buf, off, v as u32);
        }
    };
    let map_err = |e: cranelift_module::ModuleError| e.to_string();

    let bytecode = encode_module(module);
    let bytecode_len = bytecode.len();
    let bytecode_id = obj.declare_anonymous_data(false, false).map_err(map_err)?;
    let mut data = DataDescription::new();
    data.define(bytecode.into_boxed_slice());
    data.set_align(8);
    obj.define_data(bytecode_id, &data).map_err(map_err)?;

    // `NativeFnEntry { ptr, arity: u16, has_upvalues: u8, stack_bytes: u32 }`.
    let entry_size = ptr + 8;
    let plans = plan_native_fns(module, &compiled.fn_ids, &compiled.has_native);
    let mut table = vec![0u8; entry_size * plans.len()];
    for (i, plan) in plans.iter().enumerate() {
        put_u16(&mut table, i * entry_size + ptr, plan.arity);
        table[i * entry_size + ptr + 2] = plan.flags();
        if let Some((_, stack_bytes)) = plan.direct {
            put_u32(&mut table, i * entry_size + ptr + 4, stack_bytes);
        }
    }
    let table_id = obj.declare_anonymous_data(false, false).map_err(map_err)?;
    let mut data = DataDescription::new();
    data.define(table.into_boxed_slice());
    data.set_align(8);
    for (i, plan) in plans.iter().enumerate() {
        if let Some((fid, _)) = plan.direct {
            let func = obj.declare_func_in_data(fid, &mut data);
            data.write_function_addr((i * entry_size) as u32, func);
        }
    }
    obj.define_data(table_id, &data).map_err(map_err)?;

    let referrer_id = script_path
        .map(|path| {
            let id = obj.declare_anonymous_data(false, false).map_err(map_err)?;
            let mut data = DataDescription::new();
            data.define(path.as_bytes().to_vec().into_boxed_slice());
            obj.define_data(id, &data).map_err(map_err)?;
            Ok::<_, String>(id)
        })
        .transpose()?;

    // `LinkedModule { abi_version: u64, bytecode_ptr, bytecode_len,
    // native_fns_ptr, native_fns_len, entry, referrer_ptr, referrer_len }`.
    let mut desc = vec![0u8; 8 + 7 * ptr];
    put_u64(&mut desc, 0, AOT_ABI_VERSION);
    put_usize(&mut desc, 8 + ptr, bytecode_len);
    put_usize(&mut desc, 8 + 3 * ptr, plans.len());
    put_usize(&mut desc, 8 + 6 * ptr, script_path.map_or(0, str::len));
    let desc_id = obj
        .declare_data(LINKED_MODULE_SYMBOL, Linkage::Export, false, false)
        .map_err(map_err)?;
    let mut data = DataDescription::new();
    data.define(desc.into_boxed_slice());
    data.set_align(8);
    let bytecode_gv = obj.declare_data_in_data(bytecode_id, &mut data);
    data.write_data_addr(8, bytecode_gv, 0);
    let table_gv = obj.declare_data_in_data(table_id, &mut data);
    data.write_data_addr((8 + 2 * ptr) as u32, table_gv, 0);
    if let Some(entry) = compiled.fn_ids.first().copied().flatten() {
        let func = obj.declare_func_in_data(entry, &mut data);
        data.write_function_addr((8 + 4 * ptr) as u32, func);
    }
    if let Some(id) = referrer_id {
        let referrer_gv = obj.declare_data_in_data(id, &mut data);
        data.write_data_addr((8 + 5 * ptr) as u32, referrer_gv, 0);
    }
    obj.define_data(desc_id, &data).map_err(map_err)?;
    Ok(())
}

#[cfg(test)]
mod object_tests {
    use object::{Object, ObjectSection, ObjectSymbol};
    use sje_compiler::compile_source;

    use super::*;

    fn emit(src: &str) -> Vec<u8> {
        emit_object_bytes(&compile_source(src, "obj.js").unwrap(), "obj").unwrap()
    }

    /// Returns the ABI version and the number of relocations of the linked
    /// module descriptor in `bytes`.
    fn linked_module(bytes: &[u8]) -> (u64, usize) {
        let file = object::File::parse(bytes).unwrap();
        let sym = file
            .symbols()
            .find(|s| s.name().unwrap().trim_start_matches('_') == LINKED_MODULE_SYMBOL)
            .unwrap();
        assert!(sym.is_global() && !sym.is_undefined());
        let section = file.section_by_index(sym.section_index().unwrap()).unwrap();
        let start = sym.address() - section.address();
        let len = 8 + 7 * u64::from(file.architecture().address_size().unwrap().bytes());
        let data = section.data().unwrap();
        let version = u64::from_le_bytes(data[start as usize..][..8].try_into().unwrap());
        let relocs = section
            .relocations()
            .filter(|(offset, _)| (start..start + len).contains(offset))
            .count();
        (version, relocs)
    }

    #[cfg(feature = "cross-target")]
    fn emit_for(src: &str, target: &str) -> Vec<u8> {
        let module = compile_source(src, "obj.js").unwrap();
        emit_target_object_bytes(&module, "obj", &target.parse().unwrap()).unwrap()
    }

    #[cfg(feature = "cross-target")]
    fn format_and_arch(bytes: &[u8]) -> (object::BinaryFormat, object::Architecture) {
        let file = object::File::parse(bytes).unwrap();
        (file.format(), file.architecture())
    }

    #[cfg(feature = "cross-target")]
    #[test]
    fn object_file_targets() {
        let linux = emit_for(
            "function add(a, b) { return a + b; }\nadd(1, 2);",
            "x86_64-unknown-linux-gnu",
        );
        assert_eq!(
            format_and_arch(&linux),
            (object::BinaryFormat::Elf, object::Architecture::X86_64)
        );
        assert_eq!(linked_module(&linux), (AOT_ABI_VERSION, 3));

        let mac = emit_for(
            "function add(a, b) { return a + b; }\nadd(1, 2);",
            "aarch64-apple-darwin",
        );
        assert_eq!(
            format_and_arch(&mac),
            (object::BinaryFormat::MachO, object::Architecture::Aarch64)
        );
        assert_eq!(linked_module(&mac), (AOT_ABI_VERSION, 3));

        let module = compile_source("1;", "obj.js").unwrap();
        let unsupported = emit_target_object_bytes(
            &module,
            "obj",
            &"riscv64gc-unknown-linux-gnu".parse().unwrap(),
        );
        assert!(unsupported.is_err());
    }

    fn has_symbol(bytes: &[u8], name: &str) -> bool {
        let file = object::File::parse(bytes).unwrap();
        file.symbols()
            .any(|s| s.name().is_ok_and(|n| n.trim_start_matches('_') == name))
    }

    #[test]
    fn object_file_linked_module() {
        let loop_free = emit("function add(a, b) { return a + b; }\nadd(1, 2);");
        let (version, relocs) = linked_module(&loop_free);
        assert_eq!(version, AOT_ABI_VERSION);
        assert_eq!(relocs, 3);
        assert!(!has_symbol(&loop_free, "sje_rt_gc_safepoint"));

        let module =
            compile_source("function add(a, b) { return a + b; }\nadd(1, 2);", "obj.js").unwrap();
        let script = emit_script_object_bytes(&module, "obj", "/app/main.js", None).unwrap();
        assert_eq!(linked_module(&script).1, 4);

        let for_loop = emit("let last = null; for (let i = 0; i < 10; i++) { last = { a: i }; }");
        assert!(has_symbol(&for_loop, "sje_rt_gc_safepoint"));

        let do_while = emit("let i = 0; do { const o = { a: i }; i++; } while (i < 10);");
        assert!(has_symbol(&do_while, "sje_rt_gc_safepoint"));

        let push_loop = emit(
            "function fill(n) { const a = []; for (let i = 0; i < n; i++) a.push({ v: i }); return a.length; }\nfill(4);",
        );
        assert!(has_symbol(&push_loop, "sje_rt_array_push_one"));
        assert!(has_symbol(&push_loop, "sje_rt_call_method_1"));
        assert!(!has_symbol(&push_loop, "sje_rt_call_method"));

        let method1 =
            emit("function step(p, d) { return p.add(d); }\nstep({ add(x) { return x; } }, 1);");
        assert!(has_symbol(&method1, "sje_rt_call_method_1"));
        assert!(!has_symbol(&method1, "sje_rt_call_method"));

        let method2 = emit(
            "function step(p, a, b) { return p.add(a, b); }\nstep({ add(x, y) { return x + y; } }, 1, 2);",
        );
        assert!(has_symbol(&method2, "sje_rt_call_method"));
        assert!(!has_symbol(&method2, "sje_rt_call_method_1"));

        let ctor1 = emit("function Box(x) { this.x = x; }\nnew Box(1);");
        assert!(has_symbol(&ctor1, "sje_rt_construct_1"));
        assert!(!has_symbol(&ctor1, "sje_rt_construct"));
        assert!(!has_symbol(&ctor1, "sje_rt_construct_2"));

        let ctor2 = emit("function Point(x, y) { this.x = x; this.y = y; }\nnew Point(1, 2);");
        assert!(has_symbol(&ctor2, "sje_rt_construct_2"));
        assert!(!has_symbol(&ctor2, "sje_rt_construct"));
        assert!(!has_symbol(&ctor2, "sje_rt_construct_1"));

        let ctor3 = emit(
            "function Vec3(x, y, z) { this.x = x; this.y = y; this.z = z; }\nnew Vec3(1, 2, 3);",
        );
        assert!(has_symbol(&ctor3, "sje_rt_construct"));
        assert!(!has_symbol(&ctor3, "sje_rt_construct_1"));
        assert!(!has_symbol(&ctor3, "sje_rt_construct_2"));

        let call0 = emit("function run(f) { return f(); }\nrun(function () { return 1; });");
        assert!(has_symbol(&call0, "sje_rt_call_0"));
        assert!(!has_symbol(&call0, "sje_rt_call"));

        let call1 =
            emit("function run(f, x) { return f(x); }\nrun(function (a) { return a; }, 1);");
        assert!(has_symbol(&call1, "sje_rt_call"));
        assert!(!has_symbol(&call1, "sje_rt_call_0"));
    }

    #[test]
    fn fused_object_literal_symbols() {
        let lit1 = emit("function f(a) { return { a: a }; }\nf(1);");
        assert!(has_symbol(&lit1, "sje_rt_new_object_lit_1"));
        assert!(!has_symbol(&lit1, "sje_rt_new_object"));
        assert!(!has_symbol(&lit1, "sje_rt_define_own_prop"));

        let lit2 = emit("function f(a, b) { return { a: a, b: b }; }\nf(1, 2);");
        assert!(has_symbol(&lit2, "sje_rt_new_object_lit_2"));
        assert!(!has_symbol(&lit2, "sje_rt_new_object"));
        assert!(!has_symbol(&lit2, "sje_rt_define_own_prop"));

        let lit3 = emit(
            "function records(n) { const list = []; for (let i = 0; i < n; i++) list.push({ id: i, name: 'item' + i, score: i % 97 }); return list.length; }\nrecords(10);",
        );
        assert!(has_symbol(&lit3, "sje_rt_new_object_lit_3"));
        assert!(!has_symbol(&lit3, "sje_rt_new_object"));
        assert!(!has_symbol(&lit3, "sje_rt_define_own_prop"));

        let lit4 =
            emit("function f(a, b, c, d) { return { a: a, b: b, c: c, d: d }; }\nf(1, 2, 3, 4);");
        assert!(has_symbol(&lit4, "sje_rt_new_object_lit_4"));
        assert!(!has_symbol(&lit4, "sje_rt_new_object"));
        assert!(!has_symbol(&lit4, "sje_rt_define_own_prop"));

        let lit5 = emit("function f(a) { return { a: a, b: 1, c: 2, d: 3, e: 4 }; }\nf(0);");
        assert!(!has_symbol(&lit5, "sje_rt_new_object_lit_4"));
        assert!(has_symbol(&lit5, "sje_rt_new_object"));
        assert!(has_symbol(&lit5, "sje_rt_define_own_prop"));

        let str_add = emit(
            "function tag(n) { let out = ''; for (let i = 0; i < n; i++) out = ('item-' + i) + 1; return out; }\ntag(4);",
        );
        assert!(has_symbol(&str_add, "sje_rt_add_str"));
        assert!(!has_symbol(&str_add, "sje_rt_add"));

        let obj_add =
            emit("function f(x) { return 'v=' + x; }\nf({ toString() { return 'ok'; } });");
        assert!(has_symbol(&obj_add, "sje_rt_add"));
        assert!(!has_symbol(&obj_add, "sje_rt_add_str"));
    }

    fn inspect_wrapper_elision(src: &str) -> (Vec<bool>, Vec<bool>, usize, bool) {
        let module = compile_source(src, "wrap.js").unwrap();
        let isa = build_host_isa(true).unwrap();
        let builder =
            ObjectBuilder::new(isa, "wrap", cranelift_module::default_libcall_names()).unwrap();
        let mut obj = ObjectModule::new(builder);
        let compiled = compile_to_cranelift_module(&module, &mut obj).unwrap();
        let wrappers: Vec<bool> = compiled.fn_ids.iter().map(Option::is_some).collect();
        let has_native = compiled.has_native.clone();
        define_linked_module(&mut obj, &module, None, &compiled).unwrap();
        let bytes = obj.finish().emit().unwrap();
        let file = object::File::parse(bytes.as_slice()).unwrap();
        let defined_fns = file
            .symbols()
            .filter(|s| s.kind() == object::SymbolKind::Text && !s.is_undefined())
            .count();
        (
            wrappers,
            has_native,
            defined_fns,
            has_symbol(&bytes, "sje_rt_call_known"),
        )
    }

    #[test]
    fn single_site_twin_wrapper_elision() {
        let fib_one = inspect_wrapper_elision(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(20);",
        );
        assert_eq!(fib_one, (vec![true, false], vec![true, true], 2, true));

        let fib_two = inspect_wrapper_elision(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(10) + fib(12);",
        );
        assert_eq!(fib_two, (vec![true, true], vec![true, true], 3, true));

        let loop_one = inspect_wrapper_elision(
            "function sum(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + i) | 0; return s; }\nsum(100);",
        );
        assert_eq!(loop_one, (vec![true, false], vec![true, true], 2, true));

        let loop_two = inspect_wrapper_elision(
            "function sum(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + i) | 0; return s; }\nsum(10) + sum(20);",
        );
        assert_eq!(loop_two, (vec![true, true], vec![true, true], 3, true));

        let f64_const = inspect_wrapper_elision(
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) s = s + i * 0.5; return s; }\nf(10);",
        );
        assert_eq!(f64_const, (vec![true, false], vec![true, true], 2, false));

        let f64_zero = inspect_wrapper_elision(
            "function f() { let s = 0; for (let x = 0.5; x < 4; x = x + 1) s = s + x; return s; }\nf();",
        );
        assert_eq!(f64_zero, (vec![true, false], vec![true, true], 2, false));

        let f64_two = inspect_wrapper_elision(
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) s = s + i * 0.5; return s; }\nf(4) + f(6);",
        );
        assert_eq!(f64_two, (vec![true, true], vec![true, true], 3, true));

        let arr_one = inspect_wrapper_elision(
            "function fill(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); return a[n - 1]; }\nfill(10);",
        );
        assert_eq!(arr_one, (vec![true, false], vec![true, true], 2, true));

        let arr_two = inspect_wrapper_elision(
            "function fill(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); return a[n - 1]; }\nfill(4) + fill(6);",
        );
        assert_eq!(arr_two, (vec![true, true], vec![true, true], 3, true));

        let leaf_i32 = inspect_wrapper_elision("function add(a, b) { return a + b; }\nadd(1, 2);");
        assert_eq!(leaf_i32.0, vec![true, true]);
        assert_eq!(leaf_i32.1, vec![true, true]);
        assert_eq!(leaf_i32.2, 3);
    }
}

#[cfg(all(test, feature = "jit"))]
mod tests {
    use sje_compiler::compile_source;
    use sje_runtime::{Heap, JsError, JsResult};
    use sje_value::JsValue;
    use sje_vm::Vm;

    use super::*;

    fn run_limited(
        src: &str,
        limits: sje_runtime::ExecutionLimits,
        native: bool,
    ) -> (JsResult<JsValue>, JsResult<JsValue>) {
        use sje_aot_rt::{LinkedModule, run_linked_module_with_limits};

        let module = compile_source(src, "limit.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert_eq!(engine.entry_ptr.is_some(), native);
        let bytes = encode_module(&module);
        let descriptor = LinkedModule {
            abi_version: AOT_ABI_VERSION,
            bytecode_ptr: bytes.as_ptr(),
            bytecode_len: bytes.len(),
            native_fns_ptr: engine.native_fns.as_ptr(),
            native_fns_len: engine.native_fns.len(),
            entry: engine.entry_ptr.unwrap_or(std::ptr::null()),
            referrer_ptr: std::ptr::null(),
            referrer_len: 0,
        };
        // SAFETY: The bytecode, function table and entry all come from the
        // same module. The JIT keeps the host code alive through both calls.
        let linked = unsafe { run_linked_module_with_limits(&descriptor, limits.clone()) };
        let mut heap = Heap::with_limits(limits);
        heap.enable_output_capture();
        let mut vm = Vm::new(module, &mut heap);
        let jit = engine.execute(&mut vm, &mut heap);
        assert!(heap.captured_output().is_empty());
        (jit, linked.map(|(value, _)| value))
    }

    #[test]
    fn execution_limits() {
        use sje_runtime::{CancellationToken, ExecutionLimits};

        fn assert_kind(result: JsResult<JsValue>, expected: &str) {
            assert!(matches!(result, Err(JsError::Runtime { kind, .. }) if kind == expected));
        }

        let limits = ExecutionLimits {
            instructions: Some(100),
            ..Default::default()
        };
        let (jit, linked) = run_limited("console.log(1)", limits.clone(), true);
        assert_kind(jit, "UnsupportedExecutionLimits");
        assert_kind(linked, "UnsupportedExecutionLimits");

        let src = "try { for (;;) {} } catch { console.log(1) }";
        let (jit, linked) = run_limited(src, limits, false);
        assert_kind(jit, "TerminationError");
        assert_kind(linked, "TerminationError");

        let limits = ExecutionLimits {
            cancellation: Some(CancellationToken::default()),
            ..Default::default()
        };
        let (jit, linked) = run_limited("42", limits, true);
        assert_kind(jit, "UnsupportedExecutionLimits");
        assert_kind(linked, "UnsupportedExecutionLimits");

        let token = CancellationToken::default();
        token.cancel();
        let limits = ExecutionLimits {
            cancellation: Some(token),
            ..Default::default()
        };
        let (jit, linked) = run_limited("console.log(1)", limits, true);
        assert_kind(jit, "TerminationError");
        assert_kind(linked, "TerminationError");

        let limits = ExecutionLimits {
            microtasks: Some(0),
            ..Default::default()
        };
        let src = "try { queueMicrotask(() => console.log(1)) } catch {}";
        let (jit, linked) = run_limited(src, limits, false);
        assert_kind(jit, "TerminationError");
        assert_kind(linked, "TerminationError");

        let (jit, linked) = run_limited("40 + 2", ExecutionLimits::default(), true);
        assert_eq!(jit.unwrap().as_i32(), Some(42));
        assert_eq!(linked.unwrap().as_i32(), Some(42));
    }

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
    fn relational_operands() {
        let (error, unlinked) = run_native_aot_err("Symbol() < 2");
        assert!(matches!(
            error,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
        assert!(unlinked);

        let (vm, native) = run_both_native("({valueOf: function() { return 1 }}) < 2");
        assert_eq!(vm, "true");
        assert_eq!(native, vm);

        let (vm, native) = run_both("const obj = {valueOf() { return 2 }}; obj > 1 ? 42 : 0");
        assert_eq!(vm, "42");
        assert_eq!(native, vm);

        let (vm, native) = run_both(
            "let s = ''; const n = x => ({valueOf() { s += x; return x }}); n(2) >= n(1); s",
        );
        assert_eq!(vm, "21");
        assert_eq!(native, vm);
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

        // Functions named by computed keys stay AOT-eligible
        let names_src = "const k = 'dyn'; const s = Symbol('s'); const o = { [k]: function () {}, [s]() {}, get [k + 2]() { return 1; } }; [o.dyn.name, o[s].name, Object.getOwnPropertyDescriptor(o, 'dyn2').get.name].join(',');";
        let names_eng =
            AotEngine::compile(&compile_source(names_src, "names.js").unwrap()).unwrap();
        assert!(names_eng.entry_ptr.is_some());
        let (vm, aot) = run_both(names_src);
        assert_eq!(vm, "dyn,[s],get dyn2");
        assert_eq!(vm, aot);

        // Layer 2 syntax, classes, private fields, optional chaining, and try/finally parity
        let (vm, aot) = run_both(
            "class A { #v = 4; get() { return this.#v; } }\nclass B extends A { get() { return super.get() + 1; } }\nconst b = new B(); const o = null; [b.get(), o?.a.b, typeof missingGlobal].join(',');",
        );
        assert_eq!(vm, "5,,undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "const p = { v: 'p' };\nconst o = { m() { return () => super.v; } };\nObject.setPrototypeOf(o, p);\no.m()();",
        );
        assert_eq!(vm, "p");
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

        let (vm, aot) = run_both(
            "const a = [1]; a.tag = true; Reflect.defineProperty(a, '0', { get() { return 7; }, configurable: true });\na[0];",
        );
        assert_eq!(vm, "7");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "const a = [1]; a.tag = true; Reflect.defineProperty(a, '0', { value: 2, writable: false, configurable: true }); a[0] = 9;\na[0];",
        );
        assert_eq!(vm, "2");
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
        heap.set_gc_threshold(1);
        let val = engine.execute(&mut vm, &mut heap).unwrap();
        (heap.value_to_string(val), heap)
    }

    fn run_all_native_with_gc_threshold(src: &str, threshold: usize) -> (String, Heap) {
        let module = compile_source(src, "gc_native.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert_eq!(engine.compiled_count, engine.total_count);
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        heap.set_gc_threshold(threshold);
        let val = engine.execute(&mut vm, &mut heap).unwrap();
        (heap.value_to_string(val), heap)
    }

    fn native_roots_unlinked(heap: &mut Heap) -> bool {
        unsafe { (*heap.native_roots_head()).is_null() }
    }

    fn helper_dispatch_entry(src: &str, name: &str) -> bool {
        let module = compile_source(src, "helper_dispatch.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert_eq!(engine.compiled_count, engine.total_count);
        let idx = module
            .functions
            .iter()
            .position(|proto| module.strings[proto.name_str as usize] == name)
            .unwrap();
        !engine.native_fns[idx].ptr.is_null()
    }

    fn proto_needs_root_frame(src: &str, name: &str) -> bool {
        let module = compile_source(src, "root_frame.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert_eq!(engine.compiled_count, engine.total_count);
        let proto = module
            .functions
            .iter()
            .find(|proto| module.strings[proto.name_str as usize] == name)
            .unwrap();
        codegen::needs_root_frame(&module, proto)
    }

    #[test]
    fn direct_call_gc() {
        let src = "function make() { return { n: 21 }; }\nfunction batch() { make(); make(); make(); return make(); }\nfunction group() { batch(); batch(); batch(); return batch(); }\nfunction run() { const keep = group(); group(); group(); return keep.n + group().n; }\nrun();";
        let module = compile_source(src, "direct.js").unwrap();
        let native = vec![true; module.functions.len()];
        let budgets = dispatch_budget::plan_direct_call_budgets(&module, &native);
        assert!(budgets.iter().all(Option::is_some));
        assert!(budgets[0].is_some_and(|budget| budget.poll_calls()));
        assert!(!helper_dispatch_entry(src, "run"));

        let (out, mut heap) = run_all_native_with_gc_threshold(src, 1);
        assert_eq!(out, "42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn object_spread_keeps_live_values() {
        let churn = "function churn() { let x; for (let i = 0; i < 100; i++) x = { v: [i] }; return x.v[0]; }\n";

        let src = format!(
            "{churn}function f() {{ const keep = {{ y: [1, 2, 3] }}; const src = {{ get g() {{ churn(); return 1; }} }}; const o = {{ ...src }}; return keep.y.length + ':' + typeof o; }}\nf();"
        );
        let (out, mut heap) = run_aot_with_eager_gc(&src);
        assert_eq!(out, "3:object");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let src = format!(
            "{churn}function f() {{ const keep = {{ y: [1, 2, 3] }}; const src = new Proxy({{ a: 1 }}, {{ get(t, k) {{ churn(); return 1; }} }}); const o = {{ ...src }}; return keep.y.length + ':' + o.a; }}\nf();"
        );
        let (out, mut heap) = run_aot_with_eager_gc(&src);
        assert_eq!(out, "3:1");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let src = format!(
            "{churn}function f() {{ const keep = {{ y: [1, 2, 3] }}; const src = {{ get g() {{ churn(); throw 1; }} }}; try {{ ({{ ...src }}); }} catch (e) {{ return keep.y.length + ':' + e; }} }}\nf();"
        );
        let (out, mut heap) = run_aot_with_eager_gc(&src);
        assert_eq!(out, "3:1");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn completion_value_survives_microtask_gc() {
        let churn = "Promise.resolve().then(() => { for (let i = 0; i < 64; i++) globalThis.sink = { i }; });";

        let (out, heap) = run_all_native_with_gc_threshold(&format!("{churn} [1, 2, 3];"), 8);
        assert_eq!(out, "1,2,3");
        assert!(heap.gc_collections > 0);

        let (out, heap) =
            run_all_native_with_gc_threshold(&format!("{churn} ({{ marker: 1 }});"), 8);
        assert_eq!(out, "[object Object]");
        assert!(heap.gc_collections > 0);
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

        // Eager GC inside a native `new` constructor after its last use of `this`.
        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmOnly() { return [arguments.length, {}]; }\nfunction Box(v) { this.v = v; vmOnly(); }\nconst b = new Box(99); b.v;",
        );
        assert_eq!(out, "99");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmThrow() { throw new Error(String(arguments.length)); }\nfunction Bad(v) { this.v = v; vmThrow(); }\nlet r; try { new Bad(7); } catch (e) { r = e.message; }\nr;",
        );
        assert_eq!(out, "0");
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Box(v) { this.v = v; }\nlet last = null; for (let i = 0; i < 2000; i++) { last = new Box(i); }\nlast.v;",
            32,
        );
        assert_eq!(out, "1999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function make(v) { return { v }; }\nconst f = make; let last = null; for (let i = 0; i < 2000; i++) { last = f(i); }\nlast.v;",
            32,
        );
        assert_eq!(out, "1999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "const o = { make(v) { return { v }; } }; let last = null; for (let i = 0; i < 2000; i++) { last = o.make(i); }\nlast.v;",
            32,
        );
        assert_eq!(out, "1999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Box(x) { this.x = x; }\nconst b = new Box({ n: 42 }); b.x.n;",
            1,
        );
        assert_eq!(out, "42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function churn() { let x; for (let i = 0; i < 100; i++) x = { v: i }; return x.v; }\nObject.defineProperty(globalThis, 'g', { get: churn, set: churn });\nfunction main() { const keep = { n: 42 }; g = 1; return keep.n + g; }\nmain();",
            1,
        );
        assert_eq!(out, "141");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        // A primitive `this` becomes a wrapper object that the callee roots itself.
        let (out, mut heap) = run_all_native_with_gc_threshold(
            "const h = { churn() { let x; for (let i = 0; i < 100; i++) x = { v: i }; return x.v; } };\nfunction m() { h.churn(); return this.toFixed(1); }\nNumber.prototype.m = m;\nlet s = ''; for (let i = 0; i < 3; i++) s += i.m(); s;",
            1,
        );
        assert_eq!(out, "0.01.02.0");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function churn(n) { let x; for (let i = 0; i < n; i++) x = { v: i }; return x.v; }\nconst o = { m: churn }; o.m(2000);",
            32,
        );
        assert_eq!(out, "1999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function churn(n) { let x; for (let i = 0; i < n; i++) x = { v: i }; return x.v; }\nconst f = churn; f(2000);",
            32,
        );
        assert_eq!(out, "1999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Churn(n) { let x; for (let i = 0; i < n; i++) x = { v: i }; this.v = x.v; }\nnew Churn(2000).v;",
            32,
        );
        assert_eq!(out, "1999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function churn(n) { let x; for (let i = 0; i < n; i++) x = { v: i }; return x.v; }\nfunction wrap(n) { return churn(n); }\nconst o = { m: wrap }; o.m(2000);",
            32,
        );
        assert_eq!(out, "1999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function f0() { return { v: 1 }; }\nfunction f1() { f0(); return f0(); }\nfunction f2() { f1(); return f1(); }\nfunction f3() { f2(); return f2(); }\nfunction f4() { f3(); return f3(); }\nfunction f5() { f4(); return f4(); }\nfunction f6() { f5(); return f5(); }\nfunction f7() { f6(); return f6(); }\nfunction f8() { f7(); return f7(); }\nfunction f9() { f8(); return f8(); }\nfunction f10() { f9(); return f9(); }\nfunction f11() { f10(); return f10(); }\nconst o = { m: f11 }; o.m().v;",
            32,
        );
        assert_eq!(out, "1");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));

        let src = "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function add(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction churn(n) { let x; for (let i = 0; i < n; i++) x = { v: i }; return x.v; }";
        assert!(helper_dispatch_entry(src, "Point"));
        assert!(helper_dispatch_entry(src, "add"));
        assert!(!helper_dispatch_entry(src, "churn"));
        assert!(!proto_needs_root_frame(src, "Point"));
        assert!(proto_needs_root_frame(src, "add"));

        let need = proto_needs_root_frame("function f(a,b,c){return{a,b,c}}", "f");
        assert!(!need);

        let need = proto_needs_root_frame("function f(a){return{get x(){return 1},x:a}}", "f");
        assert!(!need);

        // Leaf constructor with elided RootFrame under eager GC, including a prototype setter that triggers GC.
        let (out, mut heap) = run_aot_with_eager_gc(
            "function gcNow() { return [arguments.length, {}]; }\nfunction Point(x, y) { this.x = x; this.y = y; }\nObject.defineProperty(Point.prototype, 'x', { set(v) { gcNow(); this._x = v; }, get() { return this._x; }, configurable: true });\nfunction main() { const p = new Point({ a: 11 }, { b: 31 }); return p.x.a + p.y.b; }\nmain();",
        );
        assert_eq!(out, "42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        // Leaf constructor + method call loop with heap-allocated string/object args under eager GC.
        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction run() { let p = new Point(1, 2); const d = new Point(3, 4); for (let i = 0; i < 30; i++) p = p.add(d); return p.x + p.y; }\nrun();",
            1,
        );
        assert_eq!(out, "213");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        // Fast-shape DefineOwnProp object literals with string concat and mid-literal GC.
        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function label(i) { return 'item' + i; }\nconst makeLabel = label;\nfunction records(n) { const out = []; for (let i = 0; i < n; i++) out.push({ id: i, name: makeLabel(i), score: i * 1.5 }); return out[n - 1].id + ':' + out[n - 1].name + ':' + out[n - 1].score; }\nrecords(120);",
            1,
        );
        assert_eq!(out, "119:item119:178.5");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        // DefineOwnProp on an accessor-replaced object literal under eager GC.
        let (out, mut heap) = run_aot_with_eager_gc(
            "function gcNow() { return [arguments.length, {}]; }\nfunction build() { const acc = { get x() { return 1; }, x: (gcNow(), 40), y: 2 }; return acc.x + acc.y; }\nbuild();",
        );
        assert_eq!(out, "42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        // DefineOwnProp on a dictionary-mode object literal under eager GC.
        let (out, mut heap) = run_aot_with_eager_gc(
            "function gcNow() { return [arguments.length, {}]; }\nfunction build() { const dict = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, p8: 8, p9: 9, p10: 10, p11: 11, p12: 12, p13: 13, p14: 14, p15: 15, p16: 16, p17: 17, p18: 18, p19: 19, p20: 20, p21: 21, p22: 22, p23: 23, p24: 24, p25: 25, p26: 26, p27: 27, p28: 28, p29: 29, p30: 30, p31: 31, p32: (gcNow(), 32) }; return dict.p32; }\nbuild();",
        );
        assert_eq!(out, "32");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        // sje_rt_add with both primitive string concat and valueOf() object allocating/triggering GC.
        let (out, mut heap) = run_aot_with_eager_gc(
            "function run() { const keep = { tag: 'ok' }; const arr = [10, 20]; const obj = { valueOf() { const tmp = []; for (let i = 0; i < 64; i++) tmp.push({ k: i }); return eval('12'); } }; const s = 'n=' + (obj + arr[0]) + ':' + keep.tag + ':' + arr[1]; return s; }\nrun();",
        );
        assert_eq!(out, "n=22:ok:20");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        // NewObject and NewArray slab growth keeps fast_objects_ptr and fast_arrays_ptr refreshed.
        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function grow() { const objs = []; const arrs = []; for (let i = 0; i < 200; i++) { objs.push({ v: i }); arrs.push([i, i + 1]); } return objs[199].v + arrs[199][1]; }\ngrow();",
            64,
        );
        assert_eq!(out, "399");
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn native_loops_poll_gc() {
        let (out, mut heap) = run_all_native_with_gc_threshold(
            "let last = null; for (let i = 0; i < 1000; i++) { last = { a: i }; }\nlast.a;",
            32,
        );
        assert_eq!(out, "999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 500);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "const arr = []; for (let i = 0; i < 100; i++) { arr.push({ a: i }); } let sum = 0; for (let i = 0; i < arr.length; i++) { sum += arr[i].a; }\nsum;",
            1,
        );
        assert_eq!(out, "4950");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "let last = null; for (let i = 0; i < 40; i++) { for (let j = 0; j < 25; j++) { last = { a: i * 25 + j }; } }\nlast.a;",
            32,
        );
        assert_eq!(out, "999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 500);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "let i = 0; let last = null; do { last = { a: i }; i++; } while (i < 1000);\nlast.a;",
            32,
        );
        assert_eq!(out, "999");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 500);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function allocOnly(cond) { let last = null; while (cond) { last = {}; cond = false; } return last; }\ntypeof allocOnly(true);",
            1,
        );
        assert_eq!(out, "object");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let need = proto_needs_root_frame(
            "function allocOnly(cond) { let last = null; while (cond) { last = {}; cond = false; } return last; }",
            "allocOnly",
        );
        assert!(need);

        let need = proto_needs_root_frame(
            "function numericOnly(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; }",
            "numericOnly",
        );
        assert!(!need);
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
        let loop_obj = emit_object_bytes(&loop_mod, "loop").unwrap();
        assert!(!loop_obj.is_empty());

        let multi_src = "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfunction mix(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }\nfunction combine(a, b) { return { sum: fib(a) + mix(b) }.sum; }\ncombine(10, 20);";
        let multi_mod = compile_source(multi_src, "multi.js").unwrap();
        assert!(codegen::is_pure_int_eligible(
            &multi_mod,
            1,
            &multi_mod.functions[1]
        ));
        assert!(codegen::is_pure_int_eligible(
            &multi_mod,
            2,
            &multi_mod.functions[2]
        ));
        let multi_obj = emit_object_bytes(&multi_mod, "multi").unwrap();
        assert!(!multi_obj.is_empty());
        let (vm, aot) = run_both_native(multi_src);
        assert_eq!(vm, aot);
    }

    #[test]
    fn dynamic_eval_refreshes_aot_views() {
        let src = "let total = 0;\nfor (let i = 0; i < 64; i++) { total += (0, eval)('(\"s\" + ' + i + ')').length + new Function('a', 'return a + ' + i)(1); }\nconst obj = { tag: 'after-eval' };\n[total, obj.tag, Math.max(1, 2)].join('|');";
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
    fn construct_spread_parity() {
        let (vm, aot) = run_both_native(
            "function C(a, b, c) { this.s = [a, b, c].join(); }\nfunction f(xs) { return new C(0, ...xs).s; }\nf([1, 2]);",
        );
        assert_eq!(vm, "0,1,2");
        assert_eq!(vm, aot);

        let err =
            run_native_aot("function f(xs) { return new Math.max(...xs); }\nf([]);").unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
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

    fn run_both_all_native(src: &str) -> (String, String) {
        let m1 = compile_source(src, "parity.js").unwrap();
        let mut h1 = Heap::new();
        let mut vm1 = Vm::new(m1, &mut h1);
        let v1 = vm1.run(&mut h1).unwrap();
        let out_vm = h1.value_to_string(v1);

        let m2 = compile_source(src, "parity.js").unwrap();
        let engine = AotEngine::compile(&m2).unwrap();
        assert_eq!(engine.compiled_count, engine.total_count);
        let mut h2 = Heap::new();
        let mut vm2 = Vm::new(m2, &mut h2);
        let v2 = engine.execute(&mut vm2, &mut h2).unwrap();
        let out_aot = h2.value_to_string(v2);

        (out_vm, out_aot)
    }

    fn run_native_aot_err(src: &str) -> (JsError, bool) {
        let module = compile_source(src, "dispatch_err.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert_eq!(engine.compiled_count, engine.total_count);
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        let err = engine.execute(&mut vm, &mut heap).unwrap_err();
        (err, native_roots_unlinked(&mut heap))
    }

    fn large_arg_method_src(extra_args: usize, depth: usize) -> String {
        let mut args = String::with_capacity(extra_args * 2 + 8);
        args.push_str("n - 1");
        for _ in 0..extra_args {
            args.push_str(",0");
        }
        format!(
            "const o = {{ m(n) {{ return n <= 0 ? 0 : 1 + this.m({args}); }} }};\no.m({depth});"
        )
    }

    fn large_arg_direct_helper_src(extra_args: usize, depth: usize) -> String {
        let mut args = String::with_capacity(extra_args * 2 + 8);
        args.push_str("n - 1");
        for _ in 0..extra_args {
            args.push_str(",0");
        }
        format!(
            "function step(o, n) {{ return n <= 0 ? 0 : 1 + o.m({args}); }}\nconst o = {{ m(n) {{ return step(this, n); }} }};\no.m({depth});"
        )
    }

    #[test]
    fn for_in_heap_views() {
        let src =
            "function read(s, o) { for (const k in s) o.x += 1; return o.x; } read('ab', {x: 40});";
        let module = compile_source(src, "for_in.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert_all_native(&module, &engine);
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        heap.set_gc_threshold(usize::MAX);
        let capacity = heap.fast_objects.capacity();
        // Leave one slot for the object literal. Boxing the string then grows the slab.
        while heap.fast_objects.len() + 1 < capacity {
            heap.alloc_object();
        }
        let result = engine.execute(&mut vm, &mut heap).unwrap();
        assert!(heap.fast_objects.capacity() > capacity);
        assert_eq!(result, JsValue::from_i32(42));

        let (vm, aot) = run_both_all_native(src);
        assert_eq!(vm, "42");
        assert_eq!(aot, vm);
    }

    #[test]
    fn for_in_parity() {
        let (vm, aot) = run_both_all_native(
            "function keys(o) { const ks = []; for (const k in o) ks.push(k); return ks.join(); }\nfunction F() { this.a = 1; } F.prototype.b = 2;\n[keys(new F()), keys([1, 2]), keys('ab')].join('|');",
        );
        assert_eq!(vm, "a,b|0,1|0,1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function f(o) { const ks = []; for (const k in o) { delete o.b; ks.push(k); } return ks.join(); }\nf({ a: 1, b: 2, c: 3 });",
        );
        assert_eq!(vm, "a,c");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function f(a) { const ks = []; for (const k in a) { a.length = 1; ks.push(k); } return ks.join(); }\nf([1, 2, 3]);",
        );
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let err = run_native_aot(
            "function f(o) { for (const k in o); }\nf(new Proxy({}, { ownKeys() { throw 42; } }));",
        )
        .unwrap_err();
        assert!(matches!(err, JsError::Thrown(v) if v == JsValue::from_i32(42)));

        let (vm, aot) = run_both_all_native(
            "function f(t, p) { const ks = []; for (const k in p) { delete t.b; ks.push(k); } return ks.join(); }\nconst t = { a: 1, b: 2 };\nf(t, new Proxy(t, {}));",
        );
        assert_eq!(vm, "a");
        assert_eq!(vm, aot);

        let err = run_native_aot(
            "function f(o) { for (const k in o); }\nf(new Proxy({ a: 1 }, { getOwnPropertyDescriptor() { throw 43; } }));",
        )
        .unwrap_err();
        assert!(matches!(err, JsError::Thrown(v) if v == JsValue::from_i32(43)));
    }

    #[test]
    fn native_dispatch_parity() {
        let (err, unlinked) = run_native_aot_err(
            "function rec(n) { if (n <= 0) return {}; return rec(n - 1); } rec(1000000);",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (vm, aot) = run_both_all_native(
            "function rec(n) { if (n <= 0) return {}; return rec(n - 1); } typeof rec(100);",
        );
        assert_eq!(vm, "object");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both_all_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nlet p = new Point(1, 2); const step = new Point(3, 4); for (let i = 0; i < 5; i++) p = p.add(step); [p.x, p.y, p instanceof Point].join(',');",
        );
        assert_eq!(vm, "16,22,true");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_all_native("function Prim(x) { this.x = x; return 42; }\nnew Prim(7).x;");
        assert_eq!(vm, "7");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function NullRet(x) { this.x = x; return null; }\nnew NullRet(8).x;",
        );
        assert_eq!(vm, "8");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function ObjRet(x) { this.x = x; return { k: x * 2 }; }\nnew ObjRet(5).k;",
        );
        assert_eq!(vm, "10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function ArrRet(x) { this.x = x; return [x, x + 1]; }\nnew ArrRet(3).join(':');",
        );
        assert_eq!(vm, "3:4");
        assert_eq!(vm, aot);

        let (err, unlinked) =
            run_native_aot_err("function Boom(x) { this.x = x; throw x + 1; }\nnew Boom(41);");
        assert!(matches!(err, JsError::Thrown(v) if v == JsValue::from_i32(42)));
        assert!(unlinked);

        let (vm, aot) = run_both_all_native(
            "function pack(a, b, c, d) { return [a, b, c, d].map(String).join(','); }\nconst fnRef = pack; fnRef(1, 2);",
        );
        assert_eq!(vm, "1,2,undefined,undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function pack(a, b, c, d) { return [a, b, c, d].map(String).join(','); }\nconst fnRef = pack; fnRef(1, 2, 3, 4, 5);",
        );
        assert_eq!(vm, "1,2,3,4");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function pack(a, b, c, d) { return [a, b, c, d].map(String).join(','); }\nconst o = { m: pack }; o.m(9);",
        );
        assert_eq!(vm, "9,undefined,undefined,undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function pack(a, b, c, d) { return [a, b, c, d].map(String).join(','); }\nconst o = { m: pack }; o.m(1, 2, 3, 4, 5, 6);",
        );
        assert_eq!(vm, "1,2,3,4");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function readX() { return this.x; }\nconst o = { x: 123, get m() { const junk = []; for (let i = 0; i < 64; i++) junk.push({ a: i }); return readX; } }; o.m();",
        );
        assert_eq!(vm, "123");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "const o = { rec(n) { return n <= 0 ? 0 : 1 + this.rec(n - 1); } }; o.rec(1500);",
        );
        assert_eq!(vm, "1500");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function rec(n, cb) { return n <= 0 ? 0 : 1 + cb(n - 1, cb); }\nconst f = rec; f(1500, f);",
        );
        assert_eq!(vm, "1500");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function make() { return () => this.v; }\nconst o = { v: 77, make }; const f = o.make(); f();",
        );
        assert_eq!(vm, "77");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(
            "function make() { return () => this.v; }\nconst o = { v: 77, make }; const other = { v: 1, f: o.make() }; other.f();",
        );
        assert_eq!(vm, "77");
        assert_eq!(vm, aot);

        let (err, unlinked) =
            run_native_aot_err("const o = { inf() { return this.inf(); } }; o.inf();");
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (err, unlinked) =
            run_native_aot_err("function inf(cb) { return cb(cb); }\nconst f = inf; f(f);");
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (err, unlinked) = run_native_aot_err(
            "function rec(n) { if (n <= 0) return 0; return 1 + rec(n - 1); }\nconst o = { m: rec }; o.m(1000000);",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (err, unlinked) = run_native_aot_err(
            "function rec(n) { if (n <= 0) return 0; return 1 + rec(n - 1); }\nconst f = rec; f(1000000);",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (err, unlinked) = run_native_aot_err(
            "function a(n) { return n <= 0 ? 0 : 1 + b(n - 1); }\nfunction b(n) { return n <= 0 ? 0 : 1 + a(n - 1); }\nconst o = { m: a }; o.m(1000000);",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (err, unlinked) = run_native_aot_err(
            "function rec(n) { if (n <= 0) return 0; return 1 + rec(n - 1); }\nfunction C(n) { this.v = rec(n); }\nnew C(1000000);",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (vm, aot) = run_both_all_native(
            "function step(o, n) { return n <= 0 ? 0 : 1 + o.m(n - 1); }\nconst o = { m(n) { return step(this, n); } }; o.m(1500);",
        );
        assert_eq!(vm, "1500");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(&large_arg_method_src(8191, 200));
        assert_eq!(vm, "200");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(&large_arg_method_src(511, 200));
        assert_eq!(vm, "200");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_all_native(&large_arg_direct_helper_src(1023, 200));
        assert_eq!(vm, "200");
        assert_eq!(vm, aot);

        let (err, unlinked) = run_native_aot_err(&large_arg_method_src(511, 100000));
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);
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

    #[test]
    fn branch_fusion_and_bitwise_parity() {
        let run = run_both_all_native;

        let (vm, aot) = run("function f(a, b) { if (a > b) return 1; return 0; }\nf(5, 4);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a > b) return 1; return 0; }\nf(4, 4);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a > b) return 1; return 0; }\nf('b', 'a');");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a > b) return 1; return 0; }\nf({}, 4);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a / 1 > b) return 1; return 0; }\nf(4.5, 4);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1>b)return 1;return 0;}\nf(0/0,4);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1>b)return 1;return 0;}\nf(-0.0,0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1>b)return 1;return 0;}\nf(1/0,4);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a >= b) return 1; return 0; }\nf(4, 4);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a >= b) return 1; return 0; }\nf(3, 4);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1>=b)return 1;return 0;}\nf(-0.0,0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1>=b)return 1;return 0;}\nf(0/0,0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1<b)return 1;return 0;}\nf(3,5);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1<b)return 1;return 0;}\nf(0/0,5);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1<=b)return 1;return 0;}\nf(-0.0,0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a/1<=b)return 1;return 0;}\nf(0/0,5);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a) { if (a / 1 < 5) return 1; return 0; }\nf(3);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a) { if (a / 1 < 5) return 1; return 0; }\nf(0 / 0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a === b) return 1; return 0; }\nf(-0.0, 0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a===b)return 1;return 0;}\nf(0/0,0/0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a===b)return 1;return 0;}\nf('ab','a'+'b');");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a,b){if(a!==b)return 1;return 0;}\nf(0/0,0/0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(a, b) { if (a !== b) return 1; return 0; }\nf(-0.0, 0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(v) { if (!v) return 1; return 0; }\nf(false);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(v) { if (!v) return 1; return 0; }\nf(true);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(v) { if (!v) return 1; return 0; }\nf(0 / 0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(v) { if (!v) return 1; return 0; }\nf('');");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(v) { if (!v) return 1; return 0; }\nf('x');");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(v) { if (!v) return 1; return 0; }\nf({});");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x){let a=0;do{a++;}while(a<x);return a;}\nf(3);");
        assert_eq!(vm, "3");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x){let b=0;do{b++;}while(b<=x);return b;}\nf(3);");
        assert_eq!(vm, "4");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x){let c=x;do{c--;}while(c>0);return c;}\nf(3);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x){let d=x;do{d--;}while(d>=0);return d;}\nf(3);");
        assert_eq!(vm, "-1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(n){let a=0;do{a++;}while(n/0<1);return a;}\nf(0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(n){let a=0;do{a++;}while(n/0<=1);return a;}\nf(0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(n){let a=0;do{a++;}while(n/0>1);return a;}\nf(0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(n){let a=0;do{a++;}while(n/0>=1);return a;}\nf(0);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(){let a=0;do{a++;}while(a===1);return a;}\nf();");
        assert_eq!(vm, "2");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(){let b=0;do{b++;}while(b!==3);return b;}\nf();");
        assert_eq!(vm, "3");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(){let c=0;do{c++;}while(!(c===2));return c;}\nf();");
        assert_eq!(vm, "2");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(){let d=0;do{d++;}while(0/0===0/0);return d;}\nf();");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x){let b=x>4;if(b)x+=10;return b+':'+x;}\nf(5);");
        assert_eq!(vm, "true:15");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x){let b=x>4;if(b)x+=10;return b+':'+x;}\nf(2);");
        assert_eq!(vm, "false:2");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x,y){let n=!x;if(n)y+=1;return n+':'+y;}\nf(false,0);");
        assert_eq!(vm, "true:1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x,y){let e=x===y;if(e)y+=2;return e+':'+y;}\nf(1,1);");
        assert_eq!(vm, "true:3");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x) { return (x > 4) || false; }\nf(5);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x) { return (x === 5) || 'no'; }\nf(2);");
        assert_eq!(vm, "no");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f() { return (3.9) & 1; }\nf();");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f() { return (3.9) | 0; }\nf();");
        assert_eq!(vm, "3");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f() { return (-7.9) >> 1; }\nf();");
        assert_eq!(vm, "-4");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x) { return x ^ 5; }\nf(3.9);");
        assert_eq!(vm, "6");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x) { return x << 2; }\nf(3.9);");
        assert_eq!(vm, "12");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x) { return (x * 1000000) | 0; }\nf(3000);");
        assert_eq!(vm, "-1294967296");
        assert_eq!(vm, aot);

        let (vm, aot) = run("function f(x) { return (x * 1000000) & 255; }\nf(3000);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);
    }

    #[test]
    fn aot_proto_read_and_transition_store_ic() {
        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction step(p, d) { return p.add(d); }\nconst d = new Point(1, 2);\nlet p = new Point(0, 0);\nfor (let i = 0; i < 5; i++) p = step(p, d);\nPoint.prototype.add = function(o) { return new Point(this.x + o.x * 10, this.y + o.y * 10); };\np = step(p, d);\np.add = function(o) { return new Point(this.x - o.x, this.y - o.y); };\nconst q = step(p, d);\n[p.x, p.y, q.x, q.y].join(',');",
        );
        assert_eq!(vm, "15,30,14,28");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Box(v) { this.v = v; }\nBox.prototype.tag = 10;\nfunction readTag(b) { return b.tag; }\nconst b = new Box(1);\nconst a = readTag(b) + readTag(b);\nBox.prototype.tag = 20;\nconst c = readTag(b);\nb.tag = 30;\nconst d = readTag(b);\n[a, c, d].join(',');",
        );
        assert_eq!(vm, "20,20,30");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function ProtoDel() {}\nProtoDel.prototype.m = function() { return 1; };\nfunction callM(o) { return typeof o.m === 'function' ? o.m() : -1; }\nconst p = new ProtoDel();\nconst a = callM(p) + callM(p);\ndelete ProtoDel.prototype.m;\nconst b = callM(p);\n[a, b].join(',');",
        );
        assert_eq!(vm, "2,-1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Holder(v) { this.v = v; }\nHolder.prototype.read = function() { return this.v; };\nfunction callRead(h) { return h.read(); }\nfunction getRead(h) { return h.read; }\nconst h = new Holder(3);\nconst r1 = callRead(h) + callRead(h);\nconst alt = { read: function() { return this.v * 10; } };\nObject.setPrototypeOf(h, alt);\nconst r2 = callRead(h);\nglobalThis.gets = 0;\nObject.defineProperty(alt, 'read', { get: function() { globalThis.gets++; return function() { return this.v * 100; }; } });\nconst r3 = callRead(h);\nconst r4 = getRead(h).call(h);\n[r1, r2, r3, r4, globalThis.gets].join(',');",
        );
        assert_eq!(vm, "6,30,300,300,2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Pair(x, y) { this.x = x; this.y = y; }\nconst a = new Pair(1, 2);\nconst b = new Pair(3, 4);\nglobalThis.setterHits = 0;\nObject.defineProperty(Pair.prototype, 'x', { set: function(v) { globalThis.setterHits += v; }, get: function() { return -1; } });\nconst c = new Pair(5, 6);\n[a.x, b.x, c.x, c.y, globalThis.setterHits, c.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(vm, "1,3,-1,6,5,false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function FrozenProto(x, y) { this.x = x; this.y = y; }\nconst a = new FrozenProto(1, 2);\nconst b = new FrozenProto(3, 4);\nFrozenProto.prototype.x = 99;\nObject.freeze(FrozenProto.prototype);\nconst c = new FrozenProto(5, 6);\n[a.x, b.x, c.x, c.y, c.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(vm, "1,3,99,6,false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Wide(n) { this.a = n; this.b = n + 1; this.c = n + 2; this.d = n + 3; this.e = n + 4; this.f = n + 5; }\nfunction sumWide(w) { return w.a + w.b + w.c + w.d + w.e + w.f; }\nlet total = 0;\nfor (let i = 0; i < 10; i++) total += sumWide(new Wide(i));\ntotal;",
        );
        assert_eq!(vm, "420");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function strMethods(s) { return s.indexOf('b') + s.toUpperCase().length + s.toLowerCase().split(',').join(':').length; }\nstrMethods('a,b,c');",
        );
        assert_eq!(vm, "12");
        assert_eq!(vm, aot);

        let (out, heap) = run_all_native_with_gc_threshold(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction readTag(o) { return o.tag; }\nfunction run(n) { let p = new Point(0, 0); const d = new Point(1, 2); for (let i = 0; i < n; i++) p = p.add(d); return p.x + p.y; }\nlet total = run(40);\nfor (let i = 0; i < 20; i++) { let proto = { tag: i }; let inst = Object.create(proto); total += readTag(inst); proto = null; inst = null; }\ntotal;",
            1,
        );
        assert_eq!(out, "310");
        assert!(heap.gc_collections > 0);
    }

    fn run_both_pure_i32(src: &str) -> (String, String) {
        run_both_with(src, |module, engine| {
            assert_all_native(module, engine);
            assert!(codegen::is_pure_int_eligible(
                module,
                1,
                &module.functions[1]
            ));
        })
    }

    #[test]
    fn pure_i32_loop_headers() {
        let (vm, aot) = run_both_pure_i32(
            "function f(i, n) { while (i < n) i++; return i; } [f(0, 5), f(3, 10), f(7, 2)].join()",
        );
        assert_eq!(vm, "5,10,7");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both_pure_i32("function f(i) { while (i < 5) i++; return i; } f(0)");
        assert_eq!(vm, "5");
        assert_eq!(aot, vm);
    }

    #[test]
    fn replaced_global_function_binding() {
        let (vm, aot) = run_both(
            "function f() { return 1; } globalThis.f = function () { return 2; }; console.log(f());",
        );
        assert_eq!(vm, "2");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both(
            "function g() { return 'g1'; } var g = function () { return 'g2'; }; console.log(g());",
        );
        assert_eq!(vm, "g2");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both(
            "function log(x) { return 'real:' + x; } function work() { return log('a'); } globalThis.log = function (x) { return 'mock:' + x; }; console.log(work());",
        );
        assert_eq!(vm, "mock:a");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both(
            "function f() { return 1; } var s = 0; for (var i = 0; i < 3; i++) s += f(); globalThis.f = function () { return 2; }; for (i = 0; i < 3; i++) s += f(); console.log(s);",
        );
        assert_eq!(vm, "9");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both(
            "function f(a) { return a * 100; } globalThis.f = function (a) { return a; }; console.log(f(5, 6));",
        );
        assert_eq!(vm, "5");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } globalThis.fib = function (n) { return 7; }; console.log(fib(5));",
        );
        assert_eq!(vm, "7");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } var old = fib; globalThis.fib = function (n) { return 1; }; console.log(old(5));",
        );
        assert_eq!(vm, "2");
        assert_eq!(aot, vm);

        let (vm, aot) = run_both(
            "function f() { return 1; } function g() { return f(); } console.log(g() + g());",
        );
        assert_eq!(vm, "2");
        assert_eq!(aot, vm);

        let (vm, aot) =
            run_both("function f() { return 1; } f = function () { return 2; }; console.log(f());");
        assert_eq!(vm, "2");
        assert_eq!(aot, vm);
    }

    #[test]
    fn pure_i32_wrapper_deopt_parity() {
        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(5.5);",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib('6');",
        );
        assert_eq!(vm, "8");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function mix(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }\nmix(5.5);",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function mix(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }\nmix('10');",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function sumFrom(start, n) { let s = start; for (let i = 0; i < n; i++) s = s + 1; return s; }\nsumFrom(2147483647, 5);",
        );
        assert_eq!(vm, "2147483652");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function mulLoop(a, b, n) { let r = 0; for (let i = 0; i < n; i++) r = a * b; return r; }\nObject.is(mulLoop(0, -5, 3), -0);",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function negLoop(a, n) { let r = 1; for (let i = 0; i < n; i++) r = -a; return r; }\nObject.is(negLoop(0, 2), -0);",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (is_err, output) = run_aot_native_err(
            "function addLoop(x, n) { let s = 0; for (let i = 0; i < n; i++) s = s + x; return s; }\naddLoop({ valueOf() { throw new Error('boom'); } }, 2); console.log('after');",
        );
        assert!(is_err);
        assert!(output.is_empty());

        let (out, mut heap) = run_aot_with_eager_gc(
            "function addLoop(x, n) { let s = 0; for (let i = 0; i < n; i++) s = s + x; return s; }\nfunction run() { const keep = { tag: 7 }; const v = addLoop({ valueOf() { const tmp = { a: 1 }; return 2; } }, 5); return v + keep.tag; }\nrun();",
        );
        assert_eq!(out, "17");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn object_comparison_parity() {
        let (vm, aot) = run_both_native(
            "function f(o) { return [o == 1, 1 != o, o == true, o == null, o == o].join(','); }\nf({ valueOf() { return 1; } });",
        );
        assert_eq!(vm, "true,false,true,false,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f(a, b) { const t = { s: '' }; a.t = b.t = t; return [a < b, a > b, a <= b, a >= b, t.s].join(','); }\nf({ valueOf() { this.t.s += 'a'; return 1; } }, { valueOf() { this.t.s += 'b'; return 2; } });",
        );
        assert_eq!(vm, "true,false,true,false,abababab");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f(o) { let n = 0; for (let i = 0; i < o; i++) n++; for (let i = 9; i > o; i--) n++; while (o >= 3) o = o - 1; return n + ':' + o; }\nf({ valueOf() { return 4; } });",
        );
        assert_eq!(vm, "9:2");
        assert_eq!(vm, aot);

        let err = run_native_aot("function f(o) { for (let i = 0; i < 2; i++) if (i < o) return 1; return 0; }\nf({ valueOf() { throw 42; } });").unwrap_err();
        assert!(matches!(err, JsError::Thrown(v) if v.as_i32() == Some(42)));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function f(o) { const keep = { tag: 7 }; let n = 0; for (let i = 0; i < o; i++) n++; return n + keep.tag; }\nf({ valueOf() { const tmp = { a: 1 }; return 3; } });",
        );
        assert_eq!(out, "10");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn object_member_key_parity() {
        let (vm, aot) = run_both_native(
            "function f(o, k) { const t = { s: 0 }; k.t = t; o[k] += 2; o[k]++; return [o.x, t.s, k in o, delete o[k], 'x' in o].join(','); }\nf({ x: 1 }, { toString() { this.t.s++; return 'x'; } });",
        );
        assert_eq!(vm, "4,2,true,true,false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native("function f(o) { return delete o.length; }\nf([]);");
        assert_eq!(vm, "false");
        assert_eq!(vm, aot);

        let (err, unlinked) =
            run_native_aot_err("'use strict';\nfunction f(o) { return delete o.length; }\nf([]);");
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
        assert!(unlinked);

        let err = run_native_aot(
            "function f(o) { o[{ toString() { throw 42; } }] += 1; return 0; }\nf({});",
        )
        .unwrap_err();
        assert!(matches!(err, JsError::Thrown(v) if v.as_i32() == Some(42)));

        let (vm, aot) = run_both_i32_array(
            "function acc(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); for (let i = 0; i < n; i++) a[i] += i; a[1]++; return a[n - 1] + a[1]; }\nacc(10);",
        );
        assert_eq!(vm, "21");
        assert_eq!(vm, aot);
    }

    fn compile_and_run_aot(src: &str) -> String {
        let module = compile_source(src, "reuse.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        assert_eq!(engine.compiled_count, engine.total_count);
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        let val = engine.execute(&mut vm, &mut heap).unwrap();
        heap.value_to_string(val)
    }

    fn compile_object(src: &str, name: &str) -> Vec<u8> {
        let module = compile_source(src, "reuse_obj.js").unwrap();
        emit_object_bytes(&module, name).unwrap()
    }

    fn fail_during_lowering(src: &str) -> bool {
        use cranelift_module::{Linkage, Module};

        let module = compile_source(src, "reuse_err.js").unwrap();
        let isa = build_host_isa(true).unwrap();
        let builder =
            ObjectBuilder::new(isa, "err_lower", cranelift_module::default_libcall_names())
                .unwrap();
        let mut obj = ObjectModule::new(builder);
        let wrong_sig = obj.make_signature();
        obj.declare_function("sje_rt_add", Linkage::Import, &wrong_sig)
            .unwrap();
        codegen::compile_to_cranelift(&module, &mut obj).is_err()
    }

    fn fail_during_define(src: &str) -> bool {
        let module = compile_source(src, "reuse_dup.js").unwrap();
        let isa = build_host_isa(true).unwrap();
        let builder =
            ObjectBuilder::new(isa, "err_def", cranelift_module::default_libcall_names()).unwrap();
        let mut obj = ObjectModule::new(builder);
        codegen::compile_to_cranelift(&module, &mut obj).unwrap();
        codegen::compile_to_cranelift(&module, &mut obj).is_err()
    }

    #[test]
    fn compiler_scratch_reuse_across_compilations() {
        let fib_src =
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(12);";
        let obj_src =
            "function sum(a, b) { const o = { x: a, y: b }; return o.x + o.y; }\nsum(19, 23);";

        let first_fib = compile_and_run_aot(fib_src);
        let first_obj = compile_object(fib_src, "fib");
        assert_eq!(first_fib, "144");
        assert!(!first_obj.is_empty());

        let obj_res = compile_and_run_aot(obj_src);
        let obj_bytes = compile_object(obj_src, "obj");
        assert_eq!(obj_res, "42");
        assert!(!obj_bytes.is_empty());

        let lower_failed = fail_during_lowering(obj_src);
        assert!(lower_failed);

        let after_lower_err_fib = compile_and_run_aot(fib_src);
        let after_lower_err_obj = compile_object(fib_src, "fib");
        assert_eq!(after_lower_err_fib, first_fib);
        assert_eq!(after_lower_err_obj, first_obj);

        let define_failed = fail_during_define(fib_src);
        assert!(define_failed);

        let after_def_err_res = compile_and_run_aot(obj_src);
        let after_def_err_bytes = compile_object(obj_src, "obj");
        assert_eq!(after_def_err_res, obj_res);
        assert_eq!(after_def_err_bytes, obj_bytes);

        let repeated_fib = compile_and_run_aot(fib_src);
        let repeated_obj = compile_object(fib_src, "fib");
        assert_eq!(repeated_fib, first_fib);
        assert_eq!(repeated_obj, first_obj);
    }

    fn assert_pure_f64(src: &str, expected: bool) {
        let module = compile_source(src, "pure_f64.js").unwrap();
        assert_eq!(
            codegen::is_pure_f64_eligible(&module, 1, &module.functions[1]),
            expected
        );
    }

    #[test]
    fn postfix_update_result() {
        let count =
            "function count(n) { let s = 0; let i = 0; while (i < n) s = s + i++; return s; }";
        let module = compile_source(count, "count.js").unwrap();
        assert!(codegen::is_pure_int_eligible(
            &module,
            1,
            &module.functions[1]
        ));
        assert_pure_f64(
            "function halve(n) { let x = 1.5; while (n-- > 0.5) x = x * 0.5; return x; }",
            true,
        );

        let (vm, aot) = run_both_native(&format!("{count}\ncount(5);"));
        assert_eq!(vm, "10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both("let s = '1'; const r = s++; typeof r + r + s;");
        assert_eq!(vm, "number12");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both("let o = { valueOf() { return 2; } }; const r = o--; r + ':' + o;");
        assert_eq!(vm, "2:1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both("let b = 1n; const r = b++; typeof r + r + b;");
        assert_eq!(vm, "bigint12");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_native("function f() { let x = Object(1n); void x++; return x === 2n; } f();");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_native("function f() { let x = Object(1n); void x--; return x === 0n; } f();");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { let x = Object(1n); const y = (x++, 0); return y + ':' + (x === 2n); } f();",
        );
        assert_eq!(vm, "0:true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { let x = Object(1n); for (x++; false; ) {} return x === 2n; } f();",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { let x = Object(0n); for (; x < 3n; x++) {} return x === 3n; } f();",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { let x = Object(1n); return (++x === 2n) + ':' + (--x === 1n); } f();",
        );
        assert_eq!(vm, "true:true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { let x = { [Symbol.toPrimitive]() { return 1n; } }; void x++; return x === 2n; } f();",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { let x = { [Symbol.toPrimitive]() { return 1n; } }; void x--; return x === 0n; } f();",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(x) { void x++; } let r = 'ok'; try { f(Symbol()); } catch (e) { r = e.name; } r;",
        );
        assert_eq!(vm, "TypeError");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(x) { void x++; } let r = 'ok'; try { f({ valueOf() { throw new RangeError('x'); } }); } catch (e) { r = e.name; } r;",
        );
        assert_eq!(vm, "RangeError");
        assert_eq!(vm, aot);
    }

    #[test]
    fn pure_f64_twin_parity() {
        let mandelbrot = "function mandelbrot(size) { let inside = 0; for (let y = 0; y < size; y++) { for (let x = 0; x < size; x++) { const cr = (2 * x) / size - 1.5; const ci = (2 * y) / size - 1; let zr = 0; let zi = 0; let escaped = false; for (let i = 0; i < 50; i++) { const t = zr * zr - zi * zi + cr; zi = 2 * zr * zi + ci; zr = t; if (zr * zr + zi * zi > 4) { escaped = true; break; } } if (!escaped) inside++; } } return inside; }";
        assert_pure_f64(mandelbrot, true);
        let obj = emit_object_bytes(&compile_source(mandelbrot, "m.js").unwrap(), "m").unwrap();
        assert!(!obj.is_empty());

        let (vm, aot) = run_both_native(&format!("{mandelbrot}\nmandelbrot(32);"));
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{mandelbrot}\nmandelbrot('16');"));
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{mandelbrot}\nmandelbrot(undefined);"));
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        assert_pure_f64("function f(a) { return a + 1.5; }", false);

        assert_pure_f64(
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; }",
            false,
        );

        let zero_arg = "function floatLoop() { let s = 0; for (let x = 0.5; x < 5; x = x + 1) s = s + x; return s; }";
        assert_pure_f64(zero_arg, true);
        let (vm, aot) = run_both_native(&format!("{zero_arg}\nfloatLoop();"));
        assert_eq!(vm, "12.5");
        assert_eq!(vm, aot);

        let nan_cmp = "function f(x) { let acc = 0; for (let i = 0; i < 3; i++) { const n = x / 0; if (n < 1) acc += 1; if (n <= 1) acc += 2; if (n > 4) acc += 4; if (n >= 4) acc += 8; if (n === n) acc += 16; if (n !== n) acc += 32; if (!n) acc += 64; if (n) acc += 128; } return acc; }";
        assert_pure_f64(nan_cmp, true);
        let (vm, aot) = run_both_native(&format!("{nan_cmp}\nf(0);"));
        assert_eq!(vm, "288");
        assert_eq!(vm, aot);

        let neg_zero =
            "function f(n) { let v = 0; for (let i = 0; i < n; i++) v = -0.0; return v; }";
        assert_pure_f64(neg_zero, true);
        let (vm, aot) = run_both_native(&format!("{neg_zero}\nObject.is(f(2), -0);"));
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{neg_zero}\nObject.is(f(0), 0);"));
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let inf_nan =
            "function f(x, y) { let r = 0; for (let i = 0; i < 2; i++) r = x / y; return r; }";
        assert_pure_f64(inf_nan, true);
        let (vm, aot) = run_both_native(&format!("{inf_nan}\nf(1, 0);"));
        assert_eq!(vm, "Infinity");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{inf_nan}\nf(-1, 0);"));
        assert_eq!(vm, "-Infinity");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{inf_nan}\nf(0, 0);"));
        assert_eq!(vm, "NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{inf_nan}\nf('6', '2');"));
        assert_eq!(vm, "3");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{inf_nan}\nf(undefined, 2);"));
        assert_eq!(vm, "NaN");
        assert_eq!(vm, aot);

        let dec_neg =
            "function f(n) { let s = 0; for (let i = n; i > 0; i--) s = s + i / 2; return -s; }";
        assert_pure_f64(dec_neg, true);
        let (vm, aot) = run_both_native(&format!("{dec_neg}\nf(4);"));
        assert_eq!(vm, "-5");
        assert_eq!(vm, aot);

        let int_ret =
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) s = s + 0.5 + 0.5; return s; }";
        assert_pure_f64(int_ret, true);
        let val = run_native_aot(&format!("{int_ret}\nf(7);")).unwrap();
        assert_eq!(val.as_i32(), Some(7));

        let bounds =
            "function f(x) { let r = x; for (let i = 0; i < 1; i++) r = r / 1; return r; }";
        assert_pure_f64(bounds, true);
        let min_val = run_native_aot(&format!("{bounds}\nf(-2147483648);")).unwrap();
        assert_eq!(min_val.as_i32(), Some(i32::MIN));

        let max_val = run_native_aot(&format!("{bounds}\nf(2147483647);")).unwrap();
        assert_eq!(max_val.as_i32(), Some(i32::MAX));

        let big_val = run_native_aot(&format!("{bounds}\nf(2147483648);")).unwrap();
        assert_eq!(big_val.as_i32(), None);
        assert_eq!(big_val.raw_bits(), 2_147_483_648.0_f64.to_bits());

        let neg_zero_val = run_native_aot(&format!("{bounds}\nf(-0.0);")).unwrap();
        assert_eq!(neg_zero_val.as_i32(), None);
        assert_eq!(neg_zero_val.raw_bits(), (-0.0_f64).to_bits());

        let nan_val = run_native_aot(&format!("{inf_nan}\nf(0, 0);")).unwrap();
        assert_eq!(nan_val.raw_bits(), JsValue::NAN.raw_bits());

        let mixed = "function f(n) { let x = 0; for (let i = 0; i < n; i++) { if (i > 1.5) x = true; } return x ? 1 : 0; }";
        assert_pure_f64(mixed, false);
        let (vm, aot) = run_both_native(&format!("{mixed}\nf(3);"));
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let truthy_and_eq = "function f(a) { let s = 0; let i = 0; do { const b = i === 0; if (b === true) s += 1; if (b !== false) s += 2; if (a === false) s += 4; if (a !== false) s += 8; if (!a) s += 16; if (a || i) s += 32; if (b || !b) s += 64; i = i + 0.5; } while (i < 1); return s; }";
        assert_pure_f64(truthy_and_eq, true);
        let (vm, aot) = run_both_native(&format!("{truthy_and_eq}\nf(-0.0);"));
        assert_eq!(vm, "211");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{truthy_and_eq}\nf(0 / 0);"));
        assert_eq!(vm, "211");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(&format!("{truthy_and_eq}\nf(1.5);"));
        assert_eq!(vm, "211");
        assert_eq!(vm, aot);

        let mixed_or = "function f(a) { let s = 0; for (let i = 0; i < 2; i++) { const b = i === 0; if (a || b) s += 0.5; } return s; }";
        assert_pure_f64(mixed_or, false);
        let (vm, aot) = run_both_native(&format!("{mixed_or}\nf(0);"));
        assert_eq!(vm, "0.5");
        assert_eq!(vm, aot);

        let obj_arg =
            "function f(n) { let s = 0; for (let i = 0; i < 2; i++) s = s + n / 2; return s; }";
        assert_pure_f64(obj_arg, true);
        let (vm, aot) = run_both_native(&format!("{obj_arg}\nf({{ valueOf() {{ return 3; }} }});"));
        assert_eq!(vm, "3");
        assert_eq!(vm, aot);

        let err =
            run_native_aot(&format!("{obj_arg}\nf({{ valueOf() {{ throw 42; }} }});")).unwrap_err();
        assert!(matches!(err, JsError::Thrown(v) if v.as_i32() == Some(42)));
    }

    #[test]
    fn one_shot_entry_and_known_val_parity() {
        let (vm, aot) =
            run_both_native("const o = { a: 10, b: 3 }; o.a = (o.a % o.b) + ((o.a ^ 6) | 1); o.a;");
        assert_eq!(vm, "14");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_native("const a = [2, 4, 6]; a[1] = a[0] * a[2]; a[1] + a.length;");
        assert_eq!(vm, "15");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "const x = 5; const y = 9; (x < y && y >= 9 && x !== y && !(x === y)) ? 1 : 0;",
        );
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function build(n) { const a = []; for (let i = 0; i < n; i++) a.push('k-' + i); return a.length + ':' + a[n - 1]; }\nbuild(4);",
        );
        assert_eq!(vm, "4:k-3");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function concatObj(o) { let s = ''; for (let i = 0; i < 2; i++) s = 'v=' + o; return s; }\nconcatObj({ valueOf() { return 7; } });",
        );
        assert_eq!(vm, "v=7");
        assert_eq!(vm, aot);

        let err = run_native_aot(
            "function concatSym(s) { for (let i = 0; i < 1; i++) return 'x' + s; }\nconcatSym(Symbol('s'));",
        );
        assert!(err.is_err());

        let (out, mut heap) = run_aot_with_eager_gc(
            "function vmOnly() { return [arguments.length, {}]; }\nfunction concatGc(o) { const keep = { n: 42 }; let r = ''; for (let i = 0; i < 1; i++) r = 'x' + o; return r + ':' + keep.n; }\nconcatGc({ toString() { vmOnly(); return 'ok'; } });",
        );
        assert_eq!(out, "xok:42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (vm, aot) = run_both_native(
            "function mulConst(a) { let r = 0; for (let i = 0; i < 1; i++) r = a * 7; return Object.is(r, -0); }\n[mulConst(0), mulConst(-1)].join(',');",
        );
        assert_eq!(vm, "false,false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function mulNegConst(a) { let r = 0; for (let i = 0; i < 1; i++) r = a * -5; return Object.is(r, -0); }\nmulNegConst(0);",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function remConst(n) { let s = 0; for (let i = 0; i < n; i++) s += i % 97; return [s, Object.is((-97) % 97, -0)].join(','); }\nremConst(100);",
        );
        assert_eq!(vm, "4659,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function remEdge(a, b) { let r = 0; for (let i = 0; i < 1; i++) r = a % b; return Object.is(r, -0) ? '-0' : String(r); }\n[remEdge(5, 0), remEdge(-2147483648, -1)].join(',');",
        );
        assert_eq!(vm, "NaN,-0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function arrProps(n) { const a = []; a.tag = 'ok'; for (let i = 0; i < n; i++) a.push(i); let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return a.tag + ':' + s; }\narrProps(5);",
        );
        assert_eq!(vm, "ok:10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function incOverflow() { let x = 2147483646; for (let i = 0; i < 4; i++) x++; return x; }\nincOverflow();",
        );
        assert_eq!(vm, "2147483650");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function joinBranch(flag) { let x = flag ? 's' : 1; for (let i = 0; i < 1; i++) x = x + 2; return x; }\n[joinBranch(true), joinBranch(false)].join(',');",
        );
        assert_eq!(vm, "s2,3");
        assert_eq!(vm, aot);

        let s1 = "function f(n) { const a = []; for (let i = 0; i < n; i++) a.push('t' + i); return a.join(','); }\nf(3);";
        let s2 = "function g(n) { let s = 0; for (let i = 0; i < n; i++) s += i % 7; return s; }\ng(20);";
        let o1 = compile_object(s1, "m1");
        let o2 = compile_object(s2, "m2");
        assert!(!o1.is_empty());
        assert!(!o2.is_empty());
        assert_eq!(compile_and_run_aot(s1), "t0,t1,t2");
        assert_eq!(compile_and_run_aot(s2), "57");
        assert_eq!(compile_object(s1, "m1"), o1);
    }

    fn pure_i32_ir(src: &str) -> String {
        let module = compile_source(src, "pure_i32_ir.js").unwrap();
        codegen::lower_pure_i32_ir(&module, 1)
    }

    #[test]
    fn pure_i32_overflow_elision_and_wrapping_parity() {
        let fib_ir =
            pure_i32_ir("function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }");
        assert!(!fib_ir.contains("ssub_overflow"));
        assert!(fib_ir.contains("sadd_overflow"));

        let fib_le_ir = pure_i32_ir(
            "function fib(n) { if (n <= 1) return n; return fib(n - 1) + fib(n - 2); }",
        );
        assert!(!fib_le_ir.contains("ssub_overflow"));
        assert!(fib_le_ir.contains("sadd_overflow"));

        let mix_ir = pure_i32_ir(
            "function mix(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }",
        );
        assert!(!mix_ir.contains("sadd_overflow"));
        assert!(!mix_ir.contains("ssub_overflow"));
        assert!(!mix_ir.contains("smul_overflow"));
        assert!(!mix_ir.contains("iconst.i64 -1"));

        let le_loop_ir = pure_i32_ir(
            "function f(n) { let s = 0; for (let i = 0; i <= n; i++) s = (s + 1) | 0; return s; }",
        );
        assert!(le_loop_ir.contains("sadd_overflow"));

        let mutated_loop_ir = pure_i32_ir(
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) { i = n; s = (s + 1) | 0; } return s; }",
        );
        assert!(mutated_loop_ir.contains("sadd_overflow"));

        let big_mul_ir = pure_i32_ir("function f(a) { return (a * 5000001) | 0; }");
        assert!(big_mul_ir.contains("smul_overflow"));

        let shared_mul_ir =
            pure_i32_ir("function f(a) { let x = a * 3; let y = x ^ 1; return x; }");
        assert!(shared_mul_ir.contains("smul_overflow"));

        let hoisted_mul_ir = pure_i32_ir(
            "function f(n) { const k = 3; let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * k) ^ (i >> 1))) | 0; return s; }",
        );
        assert!(!hoisted_mul_ir.contains("smul_overflow"));
        assert!(!hoisted_mul_ir.contains("sadd_overflow"));

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(25);",
        );
        assert_eq!(vm, "75025");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function mix(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + ((i * 3) ^ (i >> 1))) | 0; return s; }\nmix(200000);",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(n) { if (n < 10) return n - 1; return n + 1; }\n[f(-2147483648), f(2147483647), f(5), f(10)].join(',');",
        );
        assert_eq!(vm, "-2147483649,2147483648,4,11");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(n) { if (n < 10) return n + 1; return n - 1; }\n[f(-2147483648), f(2147483647), f(9), f(10)].join(',');",
        );
        assert_eq!(vm, "-2147483647,2147483646,10,9");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(n) { if (n <= 1) return n; return n - 2; }\n[f(-2147483648), f(1), f(2), f(2147483647)].join(',');",
        );
        assert_eq!(vm, "-2147483648,1,0,2147483645");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a, b) { return (a + b) | 0; }\n[f(2147483647, 1), f(-2147483648, -1), f(2147483647, 2147483647)].join(',');",
        );
        assert_eq!(vm, "-2147483648,2147483647,-2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a, b) { return (a - b) | 0; }\n[f(-2147483648, 1), f(2147483647, -1), f(-2147483648, 2147483647)].join(',');",
        );
        assert_eq!(vm, "2147483647,-2147483648,1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a) { return (a * 3) | 0; }\n[f(2147483647), f(-2147483648), f(0), f(-1)].join(',');",
        );
        assert_eq!(vm, "2147483645,-2147483648,0,-3");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a) { return (a * 2097152) | 0; }\n[f(2147483647), f(-2147483648)].join(',');",
        );
        assert_eq!(vm, "-2097152,0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a) { return (a * -2097152) | 0; }\n[f(2147483647), f(-2147483648)].join(',');",
        );
        assert_eq!(vm, "2097152,0");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_pure_i32("function f(a) { return (a * 5000000) | 0; }\nf(2147483647);");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_pure_i32("function f(a) { return (a * 5000001) | 0; }\nf(2147483647);");
        assert_eq!(vm, "2142483648");
        assert_eq!(vm, aot);

        let (vm, aot) =
            run_both_pure_i32("function f(a) { return (a * -3) | 0; }\nObject.is(f(0), 0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32("function f(a) { return a * -3; }\nObject.is(f(0), -0);");
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a) { let x = a * 3; let y = x ^ 1; return x; }\nf(2147483647);",
        );
        assert_eq!(vm, "6442450941");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a) { return 1 << (a + 3); }\n[f(2147483647), f(-2147483648)].join(',');",
        );
        assert_eq!(vm, "4,8");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(a) { return ~(-a); }\n[f(0), f(-2147483648), f(5)].join(',');",
        );
        assert_eq!(vm, "-1,2147483647,4");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(start, n) { let s = 0; for (let i = start; i <= n; i++) s = (s + 1) | 0; return s; }\nf(2147483646, 2147483647);",
        );
        assert_eq!(vm, "2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function f(n) { let s = 0; for (let i = 0; i < n; i++) { i = n; s = (s + 1) | 0; } return s; }\nf(2147483647);",
        );
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);
    }

    #[test]
    fn pure_i32_sentinel_and_self_inline_parity() {
        let fib_ir =
            pure_i32_ir("function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }");
        assert!(fib_ir.contains("uextend.i64"));
        assert!(!fib_ir.contains("sextend.i64"));
        assert!(fib_ir.contains("iconst.i64 -1"));
        assert!(!fib_ir.contains("-0x8000_0000_0000_0000"));
        assert!(fib_ir.contains("icmp slt"));
        assert_eq!(fib_ir.matches("call fn").count(), 1);

        let (vm, aot) = run_both_pure_i32("function id(x) { return x; }\nid(-1);");
        assert_eq!(vm, "-1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32("function id(x) { return x; }\nid(-2147483648);");
        assert_eq!(vm, "-2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function negSum(x, n) { let r = x; for (let i = 0; i < n; i++) r = r + 0; return r; }\nnegSum(-1, 2);",
        );
        assert_eq!(vm, "-1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function negSum(x, n) { let r = x; for (let i = 0; i < n; i++) r = r + 0; return r; }\nnegSum(-2147483648, 2);",
        );
        assert_eq!(vm, "-2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(-1);",
        );
        assert_eq!(vm, "-1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(-2147483648);",
        );
        assert_eq!(vm, "-2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(25);",
        );
        assert_eq!(vm, "75025");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function grow(n, v) { if (n < 1) return v; return grow(n - 1, v + v); }\ngrow(2, 1073741824);",
        );
        assert_eq!(vm, "4294967296");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function grow(n, v) { if (n < 1) return v; return grow(n - 1, v + v); }\ngrow(5, 1000000000);",
        );
        assert_eq!(vm, "32000000000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function tree(n, v) { if (n < 2) return v; return tree(n - 1, v) + tree(n - 2, v); }\ntree(3, 1073741824);",
        );
        assert_eq!(vm, "3221225472");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function tree(n, v) { if (n < 2) return v; return tree(n - 1, v) + tree(n - 2, v); }\ntree(6, 500000000);",
        );
        assert_eq!(vm, "6500000000");
        assert_eq!(vm, aot);
    }

    fn assert_pure_i32_range_error_parity(src: &str) {
        let module = compile_source(src, "pure_i32_range_err.js").unwrap();
        assert!(codegen::is_pure_int_eligible(
            &module,
            1,
            &module.functions[1]
        ));
        let mut vm_heap = Heap::new();
        let mut vm = Vm::new(module.clone(), &mut vm_heap);
        let vm_err = vm.run(&mut vm_heap).unwrap_err();
        assert!(matches!(
            vm_err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));

        let engine = AotEngine::compile(&module).unwrap();
        assert_all_native(&module, &engine);
        let mut aot_heap = Heap::new();
        let mut aot_vm = Vm::new(module, &mut aot_heap);
        let aot_err = engine.execute(&mut aot_vm, &mut aot_heap).unwrap_err();
        assert!(matches!(
            aot_err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(native_roots_unlinked(&mut aot_heap));
    }

    #[test]
    fn recursive_integer_dispatch() {
        let src = "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfunction run(n) { return fib(n); }\nrun(10);";
        let module = compile_source(src, "recursive.js").unwrap();
        let native = vec![true; module.functions.len()];
        let budgets = dispatch_budget::plan_direct_call_budgets(&module, &native);
        assert!(budgets.iter().all(Option::is_some));
        assert!(!helper_dispatch_entry(src, "run"));

        let (vm, aot) = run_both_pure_i32(
            "function rec(n, a, b, c) { if (n <= 0) return a + b + c; return rec(n - 1, a, b, c) ^ 1; }\nrec(301, 10, 20, 12);",
        );
        assert_eq!(vm, "43");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function sum(n) { if (n <= 0) return 0; return n + sum(n - 1); }\nsum(300);",
        );
        assert_eq!(vm, "45150");
        assert_eq!(vm, aot);

        assert_pure_i32_range_error_parity(
            "function rec(n) { if (n <= 0) return 0; return rec(n - 1) ^ 1; }\nrec(1) + rec(15000);",
        );
    }

    #[test]
    fn pure_i32_tail_and_accum_loop_parity() {
        let count_down_ir =
            pure_i32_ir("function countDown(n) { if (n <= 0) return 0; return countDown(n - 1); }");
        assert_eq!(count_down_ir.matches("call fn").count(), 0);
        assert!(!count_down_ir.contains("sadd_overflow"));

        let sum_to_ir =
            pure_i32_ir("function sumTo(n) { if (n <= 0) return 0; return n + sumTo(n - 1); }");
        assert_eq!(sum_to_ir.matches("call fn").count(), 0);
        assert!(sum_to_ir.contains("sadd_overflow"));

        let inf_ir = pure_i32_ir("function inf(n) { return 1 + inf(n); }");
        assert_eq!(inf_ir.matches("call fn").count(), 0);

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\n[fib(0), fib(1), fib(2), fib(10), fib(25)].join(',');",
        );
        assert_eq!(vm, "0,1,1,55,75025");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function fibLe(n) { if (n <= 1) return n; return fibLe(n - 1) + fibLe(n - 2); }\n[fibLe(0), fibLe(1), fibLe(10)].join(',');",
        );
        assert_eq!(vm, "0,1,55");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function constBase(n) { if (n < 2) return 5; return constBase(n - 1) + constBase(n - 2); }\nconstBase(6);",
        );
        assert_eq!(vm, "65");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function pairRec(a, b) { if (a < b) return a; return pairRec(a - 1, b) + pairRec(a - 2, b); }\npairRec(7, 3);",
        );
        assert_eq!(vm, "21");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function countDown(n) { if (n <= 0) return 0; return countDown(n - 1); }\n[countDown(0), countDown(10), countDown(5000)].join(',');",
        );
        assert_eq!(vm, "0,0,0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function sumTo(n) { if (n <= 0) return 0; return n + sumTo(n - 1); }\n[sumTo(0), sumTo(100), sumTo(5000)].join(',');",
        );
        assert_eq!(vm, "0,5050,12502500");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function sumBig(n) { if (n < 1) return 0; return 1000000000 + sumBig(n - 1); }\nsumBig(5);",
        );
        assert_eq!(vm, "5000000000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function sumScaled(n) { if (n < 1) return 0; return n * 1000000 + sumScaled(n - 1); }\nsumScaled(100);",
        );
        assert_eq!(vm, "5050000000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function incRec(n) { if (n < 1) return 3; return incRec(n - 1) + 1; }\nincRec(100);",
        );
        assert_eq!(vm, "103");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function decRec(n) { if (n < 1) return 50; return decRec(n - 1) - 1; }\ndecRec(100);",
        );
        assert_eq!(vm, "-50");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function sharedRet(n) { let r = 0; if (n < 2) { r = n; } else { r = sharedRet(n - 1) + sharedRet(n - 2); } return r; }\nsharedRet(12);",
        );
        assert_eq!(vm, "144");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function mixedPos(n) { if (n < 1) return -2000000000; return 1500000000 + mixedPos(n - 1); }\nmixedPos(2);",
        );
        assert_eq!(vm, "1000000000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function mixedNeg(n) { if (n < 1) return 2000000000; return -1500000000 + mixedNeg(n - 1); }\nmixedNeg(2);",
        );
        assert_eq!(vm, "-1000000000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function alt(n, s) { if (n < 1) return 2000000000; return s + alt(n - 1, -s); }\nalt(4, 1500000000);",
        );
        assert_eq!(vm, "2000000000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function dbl(n) { if (n < 1) return 1; let x = dbl(n - 1); return x + x; }\ndbl(10);",
        );
        assert_eq!(vm, "1024");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function wrap(n) { if (n < 1) return 0; return (1000000000 + wrap(n - 1)) | 0; }\nwrap(3);",
        );
        assert_eq!(vm, "-1294967296");
        assert_eq!(vm, aot);

        assert_pure_i32_range_error_parity("function inf(n) { return 1 + inf(n); }\ninf(0);");

        assert_pure_i32_range_error_parity("function inf(n) { return inf(n); }\ninf(0);");

        assert_pure_i32_range_error_parity(
            "function countDown(n) { if (n <= 0) return 0; return countDown(n - 1); }\ncountDown(15000);",
        );
    }

    fn run_both_with_instr(
        src: &str,
        pred: impl Fn(&sje_compiler::Instr) -> bool,
    ) -> (String, String) {
        run_both_with(src, |module, engine| {
            assert_all_native(module, engine);
            assert!(module.functions.iter().any(|f| f.code.iter().any(&pred)));
        })
    }

    fn assert_slow_path_throw_42(src: &str) {
        let (err, unlinked) = run_native_aot_err(src);
        assert!(matches!(err, JsError::Thrown(v) if v.as_i32() == Some(42)));
        assert!(unlinked);
    }

    fn assert_slow_path_type_error(src: &str) {
        let (err, unlinked) = run_native_aot_err(src);
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
        assert!(unlinked);
    }

    #[test]
    fn int_overflow_and_slow_path_exception_parity() {
        use sje_compiler::Instr;

        let (vm, aot) = run_both_with_instr("let a = 2147483647; let b = 1; a + b;", |i| {
            matches!(i, Instr::Add { .. })
        });
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = -2147483648; let b = -1; a + b;", |i| {
            matches!(i, Instr::Add { .. })
        });
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = -2147483648; let b = 1; a - b;", |i| {
            matches!(i, Instr::Sub { .. })
        });
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = 2147483647; let b = -1; a - b;", |i| {
            matches!(i, Instr::Sub { .. })
        });
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = 100000; let b = 100000; a * b;", |i| {
            matches!(i, Instr::Mul { .. })
        });
        assert_eq!(vm, "10000000000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = -2147483648; let b = -1; a * b;", |i| {
            matches!(i, Instr::Mul { .. })
        });
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = 0; let b = -5; Object.is(a * b, -0);", |i| {
            matches!(i, Instr::Mul { .. })
        });
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = -5; let b = 0; Object.is(a * b, -0);", |i| {
            matches!(i, Instr::Mul { .. })
        });
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = 2147483647; a + 1;", |i| {
            matches!(i, Instr::AddIntImm { .. })
        });
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = -2147483648; a + -1;", |i| {
            matches!(i, Instr::AddIntImm { .. })
        });
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = -2147483648; a - 1;", |i| {
            matches!(i, Instr::SubIntImm { .. })
        });
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = 2147483647; a - -1;", |i| {
            matches!(i, Instr::SubIntImm { .. })
        });
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = 2147483647; a++; a;", |i| {
            matches!(i, Instr::Inc { .. })
        });
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr("let a = -2147483648; a--; a;", |i| {
            matches!(i, Instr::Dec { .. })
        });
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(a) { const o = { x: 0 }; a++; return a + o.x; }\nf(2147483647);",
            |i| matches!(i, Instr::Inc { .. }),
        );
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(a) { const o = { x: 0 }; a--; return a + o.x; }\nf(-2147483648);",
            |i| matches!(i, Instr::Dec { .. }),
        );
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(a, b) { const o = { x: 0 }; return (a + b) + o.x; }\nf(2147483647, 1);",
            |i| matches!(i, Instr::Add { .. }),
        );
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(a, b) { const o = { x: 0 }; return (a - b) + o.x; }\nf(-2147483648, 1);",
            |i| matches!(i, Instr::Sub { .. }),
        );
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(a, b) { const o = { x: 0 }; return Object.is(a * b, -0) && o.x === 0; }\nf(0, -3);",
            |i| matches!(i, Instr::Mul { .. }),
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(a) { const o = { x: 0 }; return (a + 1) + o.x; }\nf(2147483647);",
            |i| matches!(i, Instr::AddIntImm { .. }),
        );
        assert_eq!(vm, "2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(a) { const o = { x: 0 }; return (a - 1) + o.x; }\nf(-2147483648);",
            |i| matches!(i, Instr::SubIntImm { .. }),
        );
        assert_eq!(vm, "-2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with_instr(
            "function f(x) { const a = [1, 2, 3]; const s = 'abcd'; let n = 0; for (let i = 0; i < 2; i++) { n += a.length + s.length + x.length; } return n; }\nf({ length: 5 });",
            |i| matches!(i, Instr::GetProp { .. }),
        );
        assert_eq!(vm, "24");
        assert_eq!(vm, aot);

        assert_slow_path_throw_42("const o = { get x() { throw 42; } }; o.x;");

        assert_slow_path_type_error("const o = null; o.x;");

        assert_slow_path_throw_42("const o = { set x(v) { throw 42; } }; o.x = 1;");

        assert_slow_path_type_error("const o = null; o.x = 1;");

        assert_slow_path_throw_42("const o = { get 0() { throw 42; } }; o[0];");

        assert_slow_path_type_error("const o = null; o[0];");

        assert_slow_path_throw_42("const o = { set 0(v) { throw 42; } }; o[0] = 1;");

        assert_slow_path_type_error("const o = null; o[0] = 1;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; let x = 1; x + bad;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; let x = 1; x - bad;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; let x = 1; x * bad;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; bad + 1;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; bad - 1;");

        assert_slow_path_throw_42("let bad = { valueOf() { throw 42; } }; bad++;");

        assert_slow_path_throw_42("let bad = { valueOf() { throw 42; } }; bad--;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; 10 % bad;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; bad & 1;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; bad | 0;");

        assert_slow_path_throw_42("const bad = { valueOf() { throw 42; } }; ~bad;");

        assert_slow_path_throw_42(
            "function f(a) { return a + 1.5; }\nf({ valueOf() { throw 42; } });",
        );

        assert_slow_path_throw_42(
            "function f(a) { return a - 1.5; }\nf({ valueOf() { throw 42; } });",
        );

        assert_slow_path_throw_42(
            "function f(a) { return a * 1.5; }\nf({ valueOf() { throw 42; } });",
        );

        assert_slow_path_throw_42(
            "function f(a, b) { return a / b; }\nf({ valueOf() { throw 42; } }, 2);",
        );

        assert_slow_path_throw_42(
            "function f(a) { const x = 0.5; return a + 1; }\nf({ valueOf() { throw 42; } });",
        );

        assert_slow_path_throw_42(
            "function f(a) { const x = 0.5; return a - 1; }\nf({ valueOf() { throw 42; } });",
        );

        assert_slow_path_throw_42(
            "function f(a) { const x = 0.5; return -a; }\nf({ valueOf() { throw 42; } });",
        );

        let (res, unlinked) = run_pc0_loop_aot();
        assert_eq!(res, "5");
        assert!(unlinked);
    }

    fn run_pc0_loop_aot() -> (String, bool) {
        use sje_compiler::Instr;

        let mut module = compile_source("function f(a) { return a; }\nf(0);", "pc0.js").unwrap();
        module.functions[1].num_regs = 2;
        module.functions[1].code = vec![
            Instr::NewObject { dst: 1, cap: 0 },
            Instr::AddIntImm {
                dst: 0,
                lhs: 0,
                imm: 1,
            },
            Instr::LtIntImmJumpFalse {
                lhs: 0,
                imm: 5,
                target: 4,
            },
            Instr::Jump { target: 0 },
            Instr::Return { val: 0 },
        ];
        assert!(!codegen::is_pure_int_eligible(
            &module,
            1,
            &module.functions[1]
        ));
        let engine = AotEngine::compile(&module).unwrap();
        assert_eq!(engine.compiled_count, engine.total_count);
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        let val = engine.execute(&mut vm, &mut heap).unwrap();
        (heap.value_to_string(val), native_roots_unlinked(&mut heap))
    }

    fn run_both_pure_f64(src: &str) -> (String, String) {
        run_both_with(src, |module, engine| {
            assert_all_native(module, engine);
            assert!(codegen::is_pure_f64_eligible(
                module,
                1,
                &module.functions[1]
            ));
        })
    }

    #[test]
    fn pure_f64_wrapper_fallback_parity() {
        let (vm, aot) = run_both_pure_f64(
            "function f(x, y) { let s = 0; for (let i = 0; i < 3; i++) s = s + x / y; return s; }\nf(5, 2.5);",
        );
        assert_eq!(vm, "6");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x, y) { let s = 0; for (let i = 0; i < 3; i++) s = s + x / y; return s; }\nf(6.5, 2);",
        );
        assert_eq!(vm, "9.75");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x, y) { let s = 0; for (let i = 0; i < 3; i++) s = s + x / y; return s; }\nf('6', 2);",
        );
        assert_eq!(vm, "9");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x, y) { let s = 0; for (let i = 0; i < 3; i++) s = s + x / y; return s; }\nf(6, '2');",
        );
        assert_eq!(vm, "9");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x) { let s = 0; for (let i = 0; i < 3; i++) s = s + x / 2; return s; }\nf(true);",
        );
        assert_eq!(vm, "1.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x, y) { let s = 0; for (let i = 0; i < 2; i++) s = s + x / y; return s; }\nf(6);",
        );
        assert_eq!(vm, "NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x) { let s = 0; for (let i = 0; i < x; i++) s = s + 0.5; return s; }\nf();",
        );
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let zero_src = "function f() { let s = 0; for (let x = 0.5; x < 4; x = x + 1) s = s + x; return s; }\nf();";
        let (vm, aot) = run_both_pure_f64(zero_src);
        assert_eq!(vm, "8");
        assert_eq!(vm, aot);
        let zero_obj = emit_object_bytes(&compile_source(zero_src, "z.js").unwrap(), "z").unwrap();
        assert!(!zero_obj.is_empty());

        let (vm, aot) = run_both_pure_f64(
            "function f() { let s = 0; for (let x = 0.5; x < 4; x = x + 1) s = s + x; return s; }\nf(1, 2);",
        );
        assert_eq!(vm, "8");
        assert_eq!(vm, aot);

        let (is_err, output) = run_aot_native_err(
            "function f(x, n) { let s = 0; for (let i = 0; i < n; i++) s = s + x / 2; return s; }\nf({ valueOf() { throw new Error('boom'); } }, 2); console.log('after');",
        );
        assert!(is_err);
        assert!(output.is_empty());

        let (out, mut heap) = run_aot_with_eager_gc(
            "function f(x, n) { let s = 0; for (let i = 0; i < n; i++) s = s + x / 2; return s; }\nfunction run() { const keep = { tag: 7 }; const v = f({ valueOf() { const tmp = { a: 1 }; return 4; } }, 3); return v + keep.tag; }\nrun();",
        );
        assert_eq!(out, "13");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn runtime_helper_fast_paths_and_invalidation() {
        let (vm, aot) = run_both_native(
            "var g = 10;\nfunction readG() { return g; }\nfunction run() { const a = readG(); const b = readG(); g = 25; return a + ':' + b + ':' + readG(); }\nrun();",
        );
        assert_eq!(vm, "10:10:25");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "var g = 10;\nfunction readG() { return g; }\nconst a = readG();\neval('g = 40');\na + ':' + readG();",
        );
        assert_eq!(vm, "10:40");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function readMissing() { return laterGlobal; }\nlet first = false;\ntry { readMissing(); } catch (e) { first = e.name === 'ReferenceError'; }\nlaterGlobal = 77;\nfirst + ':' + readMissing();",
        );
        assert_eq!(vm, "true:77");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Box(v) { this.v = v; }\nBox.prototype.get = function() { return this.v; };\nfunction run() { const a = new Box(1); Box.prototype = { get() { return this.v * 10; } }; const b = new Box(2); return a.get() + ':' + b.get(); }\nrun();",
        );
        assert_eq!(vm, "1:20");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Lazy(a, b, c) { this.a = a; this.b = b; this.c = c; }\nfunction run() { const p = new Lazy(3); return p.a + ':' + p.b + ':' + p.c + ':' + (p instanceof Lazy); }\nrun();",
        );
        assert_eq!(vm, "3:undefined:undefined:true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function RetObj(x) { this.x = x; return { x: x + 100 }; }\nfunction RetPrim(x) { this.x = x; return 999; }\nfunction run() { return new RetObj(5).x + ':' + new RetPrim(6).x; }\nrun();",
        );
        assert_eq!(vm, "105:6");
        assert_eq!(vm, aot);

        let err = run_native_aot("const arrow = (x) => x;\nnew arrow(1);").unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));

        let err = run_native_aot("const n = 42;\nnew n();").unwrap_err();
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));

        let (vm, aot) = run_both(
            "function run() { let a = false; let b = false; try { const o = {}; new o(); } catch (e) { a = e.name === 'TypeError'; } try { const n = 42; new n(); } catch (e) { b = e.name === 'TypeError'; } return a + ':' + b; }\nrun();",
        );
        assert_eq!(vm, "true:true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_with(
            "function Wide(a, b, c, d, e) { this.sum = a + b + c + d + e; }\nfunction run() { return new Wide(1, 2, 3, 4, 5).sum; }\nrun();",
            |_, engine| assert!(engine.entry_ptr.is_some()),
        );
        assert_eq!(vm, "15");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function mk(n) { return { get callMe() { return function(x) { return this.v + x; }; }, v: n }; }\nfunction run() { const o = mk(10); return o.callMe(5); }\nrun();",
        );
        assert_eq!(vm, "15");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function counter() { let n = 0; return function() { n += 1; return n; }; }\nfunction run() { const inc = counter(); let s = 0; for (let i = 0; i < 10; i++) s = inc(); return s; }\nrun();",
        );
        assert_eq!(vm, "10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function run() { const vo = { valueOf() { return 9; } }; return ('k' + 7) + '|' + (8 + 'm') + '|' + ('a' + 'b') + '|' + ('' + 'z') + '|' + ('z' + '') + '|' + ('v' + vo) + '|' + (vo + 'v'); }\nrun();",
        );
        assert_eq!(vm, "k7|8m|ab|z|z|v9|9v");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function run() { try { return 'x' + Symbol('s'); } catch (e) { return e.name; } }\nrun();",
        );
        assert_eq!(vm, "TypeError");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction run() { let p = new Point(1, 2); const d = new Point(2, 3); const tags = []; for (let i = 0; i < 40; i++) { p = p.add(d); tags.push('p-' + i + '-' + (i + 'k')); } return p.x + ':' + p.y + ':' + tags[39]; }\nrun();",
            1,
        );
        assert_eq!(out, "81:122:p-39-39k");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    fn run_both_i32_array(src: &str) -> (String, String) {
        run_both_with(src, |module, engine| {
            assert_all_native(module, engine);
            assert!(codegen::is_i32_array_eligible(
                module,
                1,
                &module.functions[1]
            ));
        })
    }

    /// Like `run_both_i32_array`, for sources whose entry code is not native.
    fn run_both_i32_array_function(src: &str) -> (String, String) {
        run_both_with(src, |module, _| {
            assert!(codegen::is_i32_array_eligible(
                module,
                1,
                &module.functions[1]
            ));
        })
    }

    fn i32_array_ir(src: &str) -> String {
        let module = compile_source(src, "i32_array_ir.js").unwrap();
        codegen::lower_i32_array_ir(&module, 1)
    }

    #[test]
    fn dense_array_fast_paths_and_edge_cases() {
        let (vm, aot) = run_both(
            "function f(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }\nf([10, 20, 30]);",
        );
        assert_eq!(vm, "60");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(a, idx) { let r = 0; for (let i = 0; i < 2; i++) r = a[idx]; return String(r); }\n[f([1, 2], 5), f([1, 2], -1), f([1, 2], -2147483648), f([1, 2], 0.5)].join(',');",
        );
        assert_eq!(vm, "undefined,undefined,undefined,undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(a) { for (let i = 0; i < 2; i++) { a[4] = 99; a[-1] = 7; } return [a.length, a[4], a[-1], String(a[2])].join(','); }\nf([1]);",
        );
        assert_eq!(vm, "5,99,7,undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "Array.prototype[5] = 77;\nfunction f(a) { let s = 0; for (let i = 0; i < 2; i++) s = a[5]; return s; }\nconst a = [1, , 3]; delete a[0];\n[String(a[0]), String(a[1]), f(a)].join(',');",
        );
        assert_eq!(vm, "undefined,undefined,77");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "Array.prototype[1] = 'p';\nfunction f(a) { let r = ''; for (let i = 0; i < a.length; i++) r += String(a[i]); return r; }\nconst a = [1, , 3, 4]; delete a[3];\nf(a);",
        );
        assert_eq!(vm, "1p3undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(a) { for (let i = 0; i < 2; i++) a[0] = 99; return [a.length, a[0]].join(','); }\nf(Object.freeze([10, 20]));",
        );
        assert_eq!(vm, "2,10");
        assert_eq!(vm, aot);

        let (is_err, output) = run_aot_native_err(
            "function f(a) { for (let i = 0; i < 1; i++) a.push(3); return a.length; }\nf(Object.freeze([1, 2])); console.log('after');",
        );
        assert!(is_err);
        assert!(output.is_empty());

        let (vm, aot) = run_both(
            "function f(a) { for (let i = 0; i < 2; i++) { a[0] = 5; a[3] = 8; } return [a.length, a[0], String(a[3])].join(','); }\nconst a = [1, 2]; Reflect.defineProperty(a, 'length', { writable: false });\nf(a);",
        );
        assert_eq!(vm, "2,5,undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(a, i) { return a[i]; }\nconst a = [1]; Object.defineProperty(a, 'x', { value: 0 }); Object.defineProperty(a, '0', { get() { return 2; } });\nf(a, 0);",
        );
        assert_eq!(vm, "2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(a, i) { return a[i]; }\nconst a = [1]; a.x = 0; Object.defineProperty(a, '0', { get() { return 3; } });\nf(a, 0);",
        );
        assert_eq!(vm, "3");
        assert_eq!(vm, aot);

        let (is_err, output) = run_aot_native_err(
            "function f(a) { for (let i = 0; i < 1; i++) a.push(3); return a.length; }\nconst a = [1, 2]; Reflect.defineProperty(a, 'length', { writable: false });\nf(a); console.log('after');",
        );
        assert!(is_err);
        assert!(output.is_empty());

        let (vm, aot) = run_both(
            "function f(a) { let r = 0; for (let i = 0; i < 2; i++) r = a.push(10 + i); return [r, a.length, a.tag].join(','); }\nconst a = [1]; a.tag = 99;\nf(a);",
        );
        assert_eq!(vm, "3,3,99");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(a) { let s = 0; for (let i = 0; i < a.length; i++) { a[i] = a[i] + 1; s += a[i]; } return s; }\nconst a = [10, 20]; Reflect.defineProperty(a, '0', { value: 10, writable: false });\nf(a);",
        );
        assert_eq!(vm, "31");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }\nconst a = [1, 20]; Reflect.defineProperty(a, '0', { get() { return 55; }, configurable: true });\nf(a);",
        );
        assert_eq!(vm, "75");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(t) { let s = 0; for (let i = 0; i < t.length; i++) { t[i] = t[i] * 2; s += t[i]; } return s; }\nf(new Int32Array([3, 4, 5]));",
        );
        assert_eq!(vm, "24");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(s) { let out = ''; for (let i = 0; i < s.length; i++) out += s[i]; return [out, String(s[-1]), String(s[9])].join(','); }\nf('abc');",
        );
        assert_eq!(vm, "abc,undefined,undefined");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function f(o) { let r = 0; for (let i = 0; i < o.length; i++) r += o[i]; return [r, o.push(7)].join(','); }\nf({ 0: 4, 1: 6, length: 2, push(x) { return x + 100; } });",
        );
        assert_eq!(vm, "10,107");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function grow(n) { const a = []; for (let i = 0; i < n; i++) a.push({ v: i }); let s = 0; for (let i = 0; i < a.length; i++) s += a[i].v; return s; }\ngrow(100);",
        );
        assert_eq!(vm, "4950");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_aot_with_eager_gc(
            "function run(n) { const a = []; const extra = { tag: 9 }; const sink = { push(x) { const tmp = { k: x }; return tmp.k; } }; for (let i = 0; i < n; i++) { a.push({ v: i }); sink.push(i); } let s = 0; for (let i = 0; i < a.length; i++) s += a[i].v; return s + extra.tag; }\nrun(20);",
        );
        assert_eq!(out, "199");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn i32_array_twin_and_deopt_parity() {
        let sieve_src = "function sieve(n) { const flags = []; for (let i = 0; i <= n; i++) flags.push(true); let count = 0; for (let i = 2; i <= n; i++) { if (flags[i]) { count++; for (let j = i * 2; j <= n; j += i) flags[j] = false; } } return count; }\nsieve(100);";
        let (vm, aot) = run_both_i32_array(sieve_src);
        assert_eq!(vm, "25");
        assert_eq!(vm, aot);
        let obj =
            emit_object_bytes(&compile_source(sieve_src, "sieve.js").unwrap(), "sieve").unwrap();
        assert!(!obj.is_empty());

        let sieve_ir = i32_array_ir(sieve_src);
        assert!(!sieve_ir.contains("icmp ult"));
        assert!(sieve_ir.matches("\nblock").count() <= 30);

        let (vm, aot) = run_both_i32_array(
            "function sieve(n) { const flags = []; for (let i = 0; i <= n; i++) flags.push(true); let count = 0; for (let i = 2; i <= n; i++) { if (flags[i]) { count++; for (let j = i * 2; j <= n; j += i) flags[j] = false; } } return count; }\nsieve(50000);",
        );
        assert_eq!(vm, "5133");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function zeroTrip(start, limit, step) { const a = []; for (let i = 0; i < 4; i++) a.push(i + 1); let s = 0; for (let i = start; i <= limit; i += step) s += a[i]; return s; }\n[zeroTrip(10, 5, 1), zeroTrip(-1, -5, 1), zeroTrip(2147483647, 2147483646, 1), zeroTrip(5, 4, -1), zeroTrip(0, 3, 1)].join(',');",
        );
        assert_eq!(vm, "0,0,0,0,10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function negInit(start, limit) { const a = []; for (let i = 0; i < 4; i++) a.push(i + 10); let s = 0; for (let i = start; i <= limit; i++) s += a[i]; return s; }\n[negInit(0, 3), String(negInit(-1, 2)), negInit(-3, -4)].join(',');",
        );
        assert_eq!(vm, "46,NaN,0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function negStep(n, step) { const a = []; for (let i = 0; i < 5; i++) a.push(i + 1); let s = 0; for (let i = 0; i < n; i += step) { s += a[i]; if (i < 0) break; } return s; }\n[negStep(5, 2), negStep(0, -1), String(negStep(5, -1))].join(',');",
        );
        assert_eq!(vm, "9,0,NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array_function(
            "function fill(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); return a.length; }\nvar hits = 0; Array.prototype.push = function(x) { hits++; return 7; };\n[fill(5), hits].join(',');",
        );
        assert_eq!(vm, "0,5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array_function(
            "function fill(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); return a.length; }\ndelete Array.prototype.push;\nlet err = ''; try { fill(5); } catch (e) { err = e.name; }\nerr;",
        );
        assert_eq!(vm, "TypeError");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array_function(
            "function fill(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); return a.length; }\nconst before = fill(5); Array.prototype.extra = 1; const after = fill(6); Array.prototype.push = function(x) { return 7; };\n[before, after, fill(7)].join(',');",
        );
        assert_eq!(vm, "5,6,0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function maxOvfLe(start, limit, step) { const a = []; for (let i = 0; i < 2; i++) a.push(i); let c = 0; for (let i = start; i <= limit; i += step) c++; return c + a[0]; }\n[maxOvfLe(2147483646, 2147483646, 1), maxOvfLe(2147483647, 2147483647, 1), maxOvfLe(2147483640, 2147483640, 10), maxOvfLe(0, 5, 2147483642), maxOvfLe(0, 5, 2147483643)].join(',');",
        );
        assert_eq!(vm, "1,1,1,1,1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function maxOvfLt(start, limit, step) { const a = []; for (let i = 0; i < 2; i++) a.push(i); let c = 0; for (let i = start; i < limit; i += step) c++; return c + a[0]; }\n[maxOvfLt(2147483646, 2147483647, 1), maxOvfLt(2147483645, 2147483647, 2), maxOvfLt(2147483646, 2147483647, 2), maxOvfLt(0, 1, 2147483647), maxOvfLt(0, 2, 2147483647)].join(',');",
        );
        assert_eq!(vm, "1,1,1,1,1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function oobLimit(n, limit) { const a = []; for (let i = 0; i < n; i++) a.push(i + 1); let s = 0; for (let i = 0; i <= limit; i++) { if (i === 2) break; s += a[i]; } return s; }\n[oobLimit(4, 3), oobLimit(4, 4), oobLimit(0, -1), String(oobLimit(0, 0)), oobLimit(2, 10)].join(',');",
        );
        assert_eq!(vm, "3,3,0,NaN,3");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function mismatchedLen(na, nb) { const a = []; const b = []; for (let i = 0; i < na; i++) a.push(i + 1); for (let i = 0; i < nb; i++) b.push(i * 10); let s = 0; for (let i = 0; i < a.length; i++) s += a[i] + b[i]; return s; }\n[mismatchedLen(4, 4), String(mismatchedLen(4, 2)), mismatchedLen(0, 0)].join(',');",
        );
        assert_eq!(vm, "70,NaN,0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function incBeforeRead(n) { const a = []; for (let i = 0; i < n; i++) a.push(i + 1); let s = 0; for (let i = 0; i < n; ) { i++; s += a[i]; } return s; }\n[incBeforeRead(0), String(incBeforeRead(3))].join(',');",
        );
        assert_eq!(vm, "0,NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function constLimit(n) { const a = []; for (let i = 0; i < n; i++) a.push(i + 1); let s = 0; for (let i = 0; i < 5; i++) s += a[i]; return s; }\n[constLimit(5), constLimit(6), String(constLimit(3))].join(',');",
        );
        assert_eq!(vm, "15,15,NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function dp(n) { const a = []; const b = a; for (let i = 0; i < n; i++) a.push(i < 2 ? 1 : a[i - 1] + b[i - 2]); return b[b.length - 1]; }\ndp(20);",
        );
        assert_eq!(vm, "6765");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function two(n) { const a = []; const b = []; for (let i = 0; i < n; i++) { a.push(i * 3); b.push((i & 1) === 0); } let s = 0; for (let i = 0; i < a.length; i++) { if (b[i]) { a[i] = a[i] + 1; s += a[i]; } } return s; }\ntwo(30);",
        );
        assert_eq!(vm, "645");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function oobRead(n, k) { const a = []; for (let i = 0; i < n; i++) a.push(i + 1); return a[k]; }\nArray.prototype[5] = 88;\n[oobRead(3, 5), String(oobRead(3, -1)), oobRead(6, 5)].join(',');",
        );
        assert_eq!(vm, "88,undefined,6");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function oobWrite(n, k) { const a = []; for (let i = 0; i < n; i++) a.push(i); a[k] = 42; return a.length; }\n[oobWrite(3, 1), oobWrite(3, 5)].join(',');",
        );
        assert_eq!(vm, "3,6");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function ovf(n, x) { const a = []; for (let i = 0; i < n; i++) a.push(x); return a[0] + a[1]; }\n[ovf(2, 10), ovf(2, 2147483647), ovf(2, 1.5), ovf('2', 3)].join(',');",
        );
        assert_eq!(vm, "20,4294967294,3,6");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function mulZero(n, x) { const a = []; for (let i = 0; i < n; i++) a.push(x); return a[0] * 0; }\n[1 / mulZero(2, -1), 1 / mulZero(2, 1)].join(',');",
        );
        assert_eq!(vm, "-Infinity,Infinity");
        assert_eq!(vm, aot);

        fn run_call(def: &str, call: &str) -> (String, String) {
            run_both_i32_array(&format!("{def}\n{call}"))
        }

        let bulk_step = "function bulkStep(start, limit, val) { const a = []; let last = -1; let i = start; for (; i <= limit; i += 3) last = a.push(val); let s = 0; for (let k = 0; k < a.length; k++) s += a[k]; return s * 1000 + last * 100 + i; }";
        let (vm, aot) = run_call(bulk_step, "bulkStep(0, 10, 5);");
        assert_eq!(vm, "20412");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_step, "bulkStep(-10, -2, -4);");
        assert_eq!(vm, "-11701");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_step, "bulkStep(5, 4, 7);");
        assert_eq!(vm, "-95");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_step, "bulkStep(0, 0, 9);");
        assert_eq!(vm, "9103");
        assert_eq!(vm, aot);

        let bulk_step_lt = "function bulkStepLt(start, limit, val) { const a = []; let i = start; for (; i < limit; i += 3) a.push(val); let s = 0; for (let k = 0; k < a.length; k++) s += a[k]; return s * 100 + i; }";
        let (vm, aot) = run_call(bulk_step_lt, "bulkStepLt(0, 9, 2);");
        assert_eq!(vm, "609");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_step_lt, "bulkStepLt(0, 10, 2);");
        assert_eq!(vm, "812");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_step_lt, "bulkStepLt(5, 5, 2);");
        assert_eq!(vm, "5");
        assert_eq!(vm, aot);

        let bulk_append = "function bulkAppend(n, m, x) { const a = []; a.push(10); for (let i = 0; i < n; i++) a.push(x); for (let i = 0; i < m; i++) a.push(i); let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }";
        let (vm, aot) = run_call(bulk_append, "bulkAppend(0, 0, 5);");
        assert_eq!(vm, "10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_append, "bulkAppend(4, 3, 5);");
        assert_eq!(vm, "33");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_append, "bulkAppend(20, 5, -2);");
        assert_eq!(vm, "-20");
        assert_eq!(vm, aot);

        let bulk_arr_len = "function bulkArrLen(n) { const b = []; const a = []; for (let i = 0; i < n; i++) b.push(i); for (let i = 0; i < b.length; i++) a.push(true); let c = 0; for (let i = 0; i < a.length; i++) if (a[i]) c++; return c; }";
        let (vm, aot) = run_call(bulk_arr_len, "bulkArrLen(0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_arr_len, "bulkArrLen(7);");
        assert_eq!(vm, "7");
        assert_eq!(vm, aot);

        let bulk_nested = "function bulkNested(rows, cols) { const a = []; for (let r = 0; r < rows; r++) { for (let c = 0; c < cols; c++) a.push(r + 1); } let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }";
        let (vm, aot) = run_call(bulk_nested, "bulkNested(0, 4);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_nested, "bulkNested(3, 0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_nested, "bulkNested(3, 5);");
        assert_eq!(vm, "30");
        assert_eq!(vm, aot);

        let bulk_mutated_val = "function bulkMutatedVal(n) { const a = []; let v = true; for (let i = 0; i < n; i++) { a.push(v); v = false; } let c = 0; for (let i = 0; i < a.length; i++) if (a[i]) c++; return c; }";
        let (vm, aot) = run_call(bulk_mutated_val, "bulkMutatedVal(0);");
        assert_eq!(vm, "0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_mutated_val, "bulkMutatedVal(5);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let bulk_ovf = "function bulkOvf(start, limit) { const a = []; for (let i = start; i <= limit; i++) a.push(1); return a.length; }";
        let (vm, aot) = run_call(bulk_ovf, "bulkOvf(2147483647, 2147483647);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_ovf, "bulkOvf(2147483646, 2147483646);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let bulk_ovf_step = "function bulkOvfStep(start, limit) { const a = []; for (let i = start; i < limit; i += 2) a.push(1); return a.length; }";
        let (vm, aot) = run_call(bulk_ovf_step, "bulkOvfStep(2147483646, 2147483647);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_call(bulk_ovf_step, "bulkOvfStep(2147483645, 2147483647);");
        assert_eq!(vm, "1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function neg(n, x) { const a = []; for (let i = 0; i < n; i++) a.push(x); return -a[0]; }\n[1 / neg(2, 0), neg(2, -2147483648), neg(2, 5)].join(',');",
        );
        assert_eq!(vm, "-Infinity,2147483648,-5");
        assert_eq!(vm, aot);

        let mixed = compile_source("function f(n) { const a = []; for (let i = 0; i < n; i++) a.push(i === 0 ? true : i); return a.length; }\nf(3);", "mixed.js").unwrap();
        assert!(!codegen::is_i32_array_eligible(
            &mixed,
            1,
            &mixed.functions[1]
        ));

        let loop_alloc = compile_source("function f(n) { let s = 0; for (let i = 0; i < n; i++) { const a = []; a.push(i); s += a[0]; } return s; }\nf(5);", "loop_alloc.js").unwrap();
        assert!(!codegen::is_i32_array_eligible(
            &loop_alloc,
            1,
            &loop_alloc.functions[1]
        ));

        let escaping = compile_source("function f(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); return a; }\nf(5).length;", "escaping.js").unwrap();
        assert!(!codegen::is_i32_array_eligible(
            &escaping,
            1,
            &escaping.functions[1]
        ));
    }

    fn run_aot_inspect_pure_ctor(src: &str, ctor_name: &str) -> (String, bool, bool, Heap) {
        let module = compile_source(src, "pure_ctor.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        let val = engine.execute(&mut vm, &mut heap).unwrap();
        let out = heap.value_to_string(val);
        let fn_idx = vm
            .prepared()
            .module()
            .functions
            .iter()
            .position(|proto| vm.prepared().module().strings[proto.name_str as usize] == ctor_name)
            .unwrap();
        let ctor_idx = vm.prepared().pure_ctor_idx(fn_idx);
        let recognized = ctor_idx != sje_vm::NO_PURE_CTOR;
        let cached = recognized
            && vm.prepared().pure_ctors()[ctor_idx as usize].proto_set_version
                == heap.proto_set_version;
        (out, recognized, cached, heap)
    }

    #[test]
    fn pure_ctor_fast_path_and_invalidation() {
        let (out, recognized, cached, _) = run_aot_inspect_pure_ctor(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nlet p = new Point(1, 2); const d = new Point(3, 4); for (let i = 0; i < 10; i++) p = p.add(d); [p.x, p.y, p instanceof Point, Object.keys(p).join(':')].join(',');",
            "Point",
        );
        assert_eq!(out, "31,42,true,x:y");
        assert!(recognized);
        assert!(cached);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst a = new Point(5); const b = new Point(1, 2, 3, 4); const c = new Point();\n[a.x, String(a.y), b.x, b.y, String(c.x), String(c.y), Object.keys(a).join(':')].join(',');",
        );
        assert_eq!(vm, "5,undefined,1,2,undefined,undefined,x:y");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Swap(a, b) { this.first = b; this.second = a; this.tag = 'ok'; this.flag = false; return this; }\nconst s = new Swap(10, 20); const t = new Swap(7);\n[s.first, s.second, s.tag, s.flag, String(t.first), t.second, Object.keys(s).join(':')].join(',');",
        );
        assert_eq!(vm, "20,10,ok,false,undefined,7,first:second:tag:flag");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst p1 = new Point(1, 2);\nlet hits = 0;\nObject.defineProperty(Point.prototype, 'x', { set(v) { hits += v; this._x = v; }, get() { return this._x; }, configurable: true });\nconst p2 = new Point(10, 20);\n[p1.x, p1.y, p2.x, p2.y, hits, p2.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(vm, "1,2,10,20,10,false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst p1 = new Point(1, 2);\nlet hits = 0;\nObject.defineProperty(Object.prototype, 'y', { set(v) { hits += v; }, get() { return -7; }, configurable: true });\nconst p2 = new Point(3, 4);\nconst p2y = p2.y;\ndelete Object.prototype.y;\nconst p3 = new Point(5, 6);\n[p1.y, p2.x, p2y, hits, p2.hasOwnProperty('y'), p3.y, p3.hasOwnProperty('y')].join(',');",
        );
        assert_eq!(vm, "2,3,-7,4,false,6,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst p1 = new Point(1, 2);\nObject.defineProperty(Point.prototype, 'x', { value: 99, writable: false, configurable: true });\nconst p2 = new Point(10, 20);\n[p1.x, p2.x, p2.y, p1.hasOwnProperty('x'), p2.hasOwnProperty('x'), p2.hasOwnProperty('y')].join(',');",
        );
        assert_eq!(vm, "1,99,20,true,false,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst p1 = new Point(1, 2);\nconst nullProto = Object.create(null); nullProto.tag = 'n';\nPoint.prototype = nullProto;\nconst p2 = new Point(3, 4); const inst = p1 instanceof Point;\nPoint.prototype = 123;\nconst p3 = new Point(5, 6);\n[inst, p2.tag, Object.getPrototypeOf(p2) === nullProto, p3.x, p3.y, Object.getPrototypeOf(p3) === Object.prototype].join(',');",
        );
        assert_eq!(vm, "false,n,true,5,6,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst p1 = new Point(1, 2);\nlet sets = 0;\nPoint.prototype = new Proxy({}, { set(t, k, v) { sets++; return true; } });\nconst p2 = new Point(3, 4);\n[p1.x, p2.x, p2.y, sets].join(',');",
        );
        assert_eq!(vm, "1,,,2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "class Base { constructor(x, y) { this.x = x; this.y = y; } }\nclass Sub extends Base { constructor(x, y, z) { super(x, y); this.z = z; } }\nclass WithField { k = 9; constructor(x) { this.x = x; } }\nconst s = new Sub(1, 2, 3); const f = new WithField(4);\n[s.x, s.y, s.z, s instanceof Sub, s instanceof Base, f.k, f.x].join(',');",
        );
        assert_eq!(vm, "1,2,3,true,true,9,4");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function C(x) { this.x = x; }\nC.prototype = { x: 0 };\nObject.setPrototypeOf(C.prototype, { set x(v) { this.seen = v; } });\nnew C(1);\ndelete C.prototype.x;\nconst c = new C(2);\n[String(c.seen), c.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(vm, "2,false");
        assert_eq!(vm, aot);

        let (out, recognized, cached, _) = run_aot_inspect_pure_ctor(
            "function RetObj(x) { this.x = x; return { x: x + 1 }; }\nnew RetObj(5).x;",
            "RetObj",
        );
        assert_eq!(out, "6");
        assert!(!recognized);
        assert!(!cached);

        let (out, recognized, _, _) = run_aot_inspect_pure_ctor(
            "function RetArg(x) { this.x = x; return x; }\nnew RetArg({ n: 8 }).n;",
            "RetArg",
        );
        assert_eq!(out, "8");
        assert!(!recognized);

        let (out, recognized, _, _) = run_aot_inspect_pure_ctor(
            "function DupKey(x, y) { this.x = x; this.x = y; }\nnew DupKey(1, 2).x;",
            "DupKey",
        );
        assert_eq!(out, "2");
        assert!(!recognized);

        let (out, recognized, _, _) = run_aot_inspect_pure_ctor(
            "function Branch(x, y) { if (x === undefined) x = 7; this.x = x; this.y = y; }\nconst d = new Branch(undefined, 8); d.x + d.y;",
            "Branch",
        );
        assert_eq!(out, "15");
        assert!(!recognized);

        let (out, recognized, _, _) = run_aot_inspect_pure_ctor(
            "function Rest(x, ...r) { this.x = x; }\nnew Rest(4, 5, 6).x;",
            "Rest",
        );
        assert_eq!(out, "4");
        assert!(!recognized);

        let (out, recognized, _, _) = run_aot_inspect_pure_ctor(
            "function Five(a, b, c, d, e) { this.a = a; this.b = b; this.c = c; this.d = d; this.e = e; }\nconst f = new Five(1, 2, 3, 4, 5); f.a + f.e;",
            "Five",
        );
        assert_eq!(out, "6");
        assert!(!recognized);

        let (out, recognized, cached, _) = run_aot_inspect_pure_ctor(
            "function Point(x, y) { this.x = x; this.y = y; }\nObject.defineProperty(Point.prototype, 'other', { get() { return this.x + this.y; } });\nconst p = new Point(3, 4); p.other;",
            "Point",
        );
        assert_eq!(out, "7");
        assert!(recognized);
        assert!(cached);

        let (vm, aot) = run_both(
            "const Dyn = eval('(function Dyn(a, b) { this.a = a; this.b = b; })');\nlet s = 0; for (let i = 0; i < 10; i++) { const o = new Dyn(i, i * 2); s += o.a + o.b; }\ns;",
        );
        assert_eq!(vm, "135");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Pair(a, b) { this.a = a; this.b = b; }\nlet last = null;\nfor (let i = 0; i < 500; i++) { last = new Pair({ v: i }, 's' + i); }\nlast.a.v + ':' + last.b;",
            16,
        );
        assert_eq!(out, "499:s499");
        assert!(heap.gc_collections > 0);
        assert!(heap.objects_len() < 1000);
        assert!(native_roots_unlinked(&mut heap));
    }

    fn inspect_pure_ctor_compile(src: &str, name: &str) -> (bool, usize, usize) {
        let module = compile_source(src, "pure_ctor_fast.js").unwrap();
        let engine = AotEngine::compile(&module).unwrap();
        let proto = module
            .functions
            .iter()
            .find(|p| module.strings[p.name_str as usize] == name)
            .unwrap();
        (
            codegen::is_pure_ctor_proto(&module, proto),
            engine.compiled_count,
            engine.total_count,
        )
    }

    #[test]
    fn pure_ctor_fast_compile_and_fallback_parity() {
        let (is_pure, compiled, total) = inspect_pure_ctor_compile(
            "function Point(x, y) { this.x = x; this.y = y; }\nnew Point(1, 2);",
            "Point",
        );
        assert!(is_pure);
        assert_eq!(compiled, total);

        let (is_pure, compiled, total) = inspect_pure_ctor_compile(
            "function Tagged(a) { this.a = a; this.k = 'ok'; this.n = 42; this.f = true; return this; }\nnew Tagged(7);",
            "Tagged",
        );
        assert!(is_pure);
        assert_eq!(compiled, total);

        let (is_pure, _, _) =
            inspect_pure_ctor_compile("function ProtoKey(x) { this.__proto__ = x; }", "ProtoKey");
        assert!(!is_pure);

        let (is_pure, _, _) =
            inspect_pure_ctor_compile("function Dup(x, y) { this.x = x; this.x = y; }", "Dup");
        assert!(!is_pure);

        let (is_pure, _, _) = inspect_pure_ctor_compile(
            "function Five(a, b, c, d, e) { this.a = a; this.b = b; this.c = c; this.d = d; this.e = e; }",
            "Five",
        );
        assert!(!is_pure);

        let (is_pure, _, _) = inspect_pure_ctor_compile(
            "function Loopy(x) { for (let i = 0; i < 1; i++) this.x = x; }",
            "Loopy",
        );
        assert!(!is_pure);

        let (is_pure, _, _) =
            inspect_pure_ctor_compile("function RetObj(x) { this.x = x; return { x }; }", "RetObj");
        assert!(!is_pure);

        let (is_pure, _, _) = inspect_pure_ctor_compile(
            "function make() { let k = 1; return function Cap(x) { this.x = x; return k; }; }",
            "Cap",
        );
        assert!(!is_pure);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst p = new Point(3, 4); [p.x, p.y, p instanceof Point].join(',');",
        );
        assert_eq!(vm, "3,4,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nconst target = {}; const r = Point.call(target, 7, 8);\nconst holder = { init: Point }; holder.init(11, 12);\n[String(r), target.x, target.y, holder.x, holder.y].join(',');",
        );
        assert_eq!(vm, "undefined,7,8,11,12");
        assert_eq!(vm, aot);

        let (err, unlinked) = run_native_aot_err(
            "'use strict';\nfunction Point(x, y) { this.x = x; this.y = y; }\nPoint(1, 2);",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
        assert!(unlinked);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint(1, 2);\n[globalThis.x, globalThis.y].join(',');",
        );
        assert_eq!(vm, "1,2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Ctor(x, y) { this.x = x; this.y = y; }\nlet seen = [];\nObject.defineProperty(Ctor.prototype, 'x', { set(v) { seen.push(v); this._x = v * 2; }, get() { return this._x; }, configurable: true });\nconst a = new Ctor(5, 6); const b = new Ctor(9, 10);\n[a.x, a.y, b.x, b.y, seen.join(':'), a.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(vm, "10,6,18,10,5:9,false");
        assert_eq!(vm, aot);
    }

    #[test]
    fn construct_mru_and_global_cache_invalidation() {
        let (vm, aot) = run_both_native(
            "function Box(x) { this.x = x; }\nlet sum = 0; for (let i = 0; i < 20; i++) sum += new Box(i).x; const extra = new Box(7, 99); [sum, extra.x, Object.keys(extra).join(':')].join(',');",
        );
        assert_eq!(vm, "190,7,x");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Box(x) { this.x = x; }\nBox.prototype.tag = 'a';\nlet before = null; for (let i = 0; i < 8; i++) before = new Box(i);\nconst nextProto = { tag: 'b' }; Box.prototype = nextProto;\nlet after = null; for (let i = 0; i < 8; i++) after = new Box(i + 10);\n[before.x, before.tag, before instanceof Box, after.x, after.tag, Object.getPrototypeOf(after) === nextProto].join(',');",
        );
        assert_eq!(vm, "7,a,false,17,b,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.sum = function() { return this.x + this.y; };\nlet p1 = null; for (let i = 0; i < 8; i++) p1 = new Point(i, i + 1);\nconst p2Proto = { sum() { return this.x * 10 + this.y; } }; Point.prototype = p2Proto;\nlet p2 = null; for (let i = 0; i < 8; i++) p2 = new Point(i, i + 2);\n[p1.sum(), p1 instanceof Point, p2.sum(), p2 instanceof Point, Object.getPrototypeOf(p2) === p2Proto].join(',');",
        );
        assert_eq!(vm, "15,false,79,true,true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nfor (let i = 0; i < 5; i++) new Point(i, i);\nlet seen = 0; Point.prototype = { set x(v) { seen += v; this._x = v; }, get x() { return this._x; } };\nconst p = new Point(12, 34); [p.x, p.y, seen, p.hasOwnProperty('x')].join(',');",
        );
        assert_eq!(vm, "12,34,12,false");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nfunction Pair(a, b) { this.a = a; this.b = b; }\nlet total = 0; for (let i = 0; i < 10; i++) { const p = new Point(i, 1); const q = new Pair(2, i); total += p.x + p.y + q.a + q.b; } total;",
        );
        assert_eq!(vm, "120");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Box(x) { this.x = x; }\nlet last = null; for (let i = 0; i < 300; i++) last = new Box({ n: i }); last.x.n;",
            8,
        );
        assert_eq!(out, "299");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function makeCtor(mode) { return mode ? function A(x, y) { this.x = x; this.y = y; } : function B(x, y) { this.x = x + 100; this.y = y + 100; }; }\nlet sum = 0; for (let i = 0; i < 200; i++) { const C = makeCtor(i % 2 === 0); const o = new C(i, 1); sum += o.x + o.y; } sum;",
            8,
        );
        assert_eq!(out, "40100");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (vm, aot) = run_both_native(
            "var g = 1;\nfunction readG() { let s = 0; for (let i = 0; i < 5; i++) s += g; return s; }\nconst a = readG(); g = 10; const b = readG(); g = 100; const c = readG(); [a, b, c].join(',');",
        );
        assert_eq!(vm, "5,50,500");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nfunction make(x, y) { return new Point(x, y); }\nlet a = null; for (let i = 0; i < 5; i++) a = make(i, i + 1);\nPoint = function(x, y) { this.x = x * 10; this.y = y * 10; };\nconst b = make(3, 4); [a.x, a.y, b.x, b.y].join(',');",
        );
        assert_eq!(vm, "4,5,30,40");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "var g = 2;\nfunction readG() { return g; }\nconst a = readG(); eval('var dyn1 = 1, dyn2 = 2, dyn3 = 3, dyn4 = 4, dyn5 = 5; g = 9;'); const b = readG(); [a, b].join(',');",
        );
        assert_eq!(vm, "2,9");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function readMissing() { return missingGlobalForCacheTest; }\nlet errName = 'none'; try { readMissing(); } catch (e) { errName = e.name; } errName;",
        );
        assert_eq!(vm, "ReferenceError");
        assert_eq!(vm, aot);
    }

    #[test]
    fn call_method_one_and_array_push_fast_path_parity() {
        let (vm, aot) = run_both_native(
            "function fill(n) { const a = []; let r = 0; for (let i = 0; i < n; i++) r = a.push({ v: i }); return [r, a.length, a[0].v, a[n - 1].v].join(','); }\nfill(25);",
        );
        assert_eq!(vm, "25,25,0,24");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function doPush(target, x) { return target.push(x); }\nconst a = []; const o = { out: 0, push(x) { this.out = x * 2; return 100 + x; } };\n[doPush(a, 7), doPush(a, 9), a.join(':'), doPush(o, 6), o.out].join(',');",
        );
        assert_eq!(vm, "1,2,7:9,106,12");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function doPush(target, x) { return target.push(x); }\nArray.prototype.push = function(x) { this.last = x; return 200 + x; };\nconst protoObj = Object.create(Array.prototype); const arr = [1];\n[doPush(protoObj, 5), protoObj.last, doPush(arr, 8), arr.length].join(',');",
        );
        assert_eq!(vm, "205,5,208,1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function doPush(target, x) { return target.push(x); }\ndelete Array.prototype.push;\nconst a = [];\nlet err = ''; try { doPush(a, 1); } catch (e) { err = e.name; }\n[err, a.length].join(',');",
        );
        assert_eq!(vm, "TypeError,0");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function doPush(target, x) { return target.push(x); }\nconst a = [1]; Object.setPrototypeOf(a, { push(x) { return 77; } });\n[doPush(a, 2), a.length].join(',');",
        );
        assert_eq!(vm, "77,1");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function doPush(target, x) { return target.push(x); }\nconst arr = [1]; arr.push = function(x) { return 300 + x; };\nconst obj = { push(x) { return 400 + x; } };\n[doPush(arr, 2), arr.length, doPush(obj, 3)].join(',');",
        );
        assert_eq!(vm, aot);
        assert!(vm.ends_with(",403"));

        let (vm, aot) = run_both(
            "function tryPush(a) { try { return a.push(9); } catch (e) { return e.name; } }\nfunction tryFrozenLocal() { const a = [1]; Object.freeze(a); try { return a.push(2); } catch (e) { return e.name; } }\nconst nw = [1]; Reflect.defineProperty(nw, 'length', { writable: false });\n[tryPush(Object.freeze([1])), tryFrozenLocal(), tryPush(nw), tryPush(Object.seal([1]))].join(',');",
        );
        assert_eq!(vm, aot);
        assert!(vm.starts_with("TypeError,TypeError,TypeError,"));

        let (vm, aot) = run_both_native(
            "function pushTag(a) { return [a.push(10), a.push(20), a.length, a.tag].join(','); }\nconst a = [1]; a.tag = 'ok';\npushTag(a);",
        );
        assert_eq!(vm, "2,3,3,ok");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function pushSetter(a, x) { return a.push(x); }\nvar seen = 0; const a = [1]; a.tag = 1; Reflect.defineProperty(Array.prototype, '1', { set(v) { seen = v * 3; }, configurable: true });\n[pushSetter(a, 7), a.length, seen].join(',');",
        );
        assert_eq!(vm, "2,2,21");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function pushReadonlyIdx(a) { try { return a.push(7); } catch (e) { return e.name; } }\nconst a = [1]; a.tag = 1; Reflect.defineProperty(Array.prototype, '1', { value: 0, writable: false, configurable: true });\npushReadonlyIdx(a);",
        );
        assert_eq!(vm, "TypeError");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function(o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction walk(n) { let p = new Point(0, 0); const step = new Point(1, 2); for (let i = 0; i < n; i++) p = p.add(step); return p.x + ':' + p.y; }\nwalk(100);",
        );
        assert_eq!(vm, "100:200");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function callArities(o, x) { return [o.a0(x), o.a1(x), o.a2(x), o.a3(x), o.a4(x), o.zero(), o.two(x, 10)].join(','); }\nconst o = { k: 5, a0() { return this.k; }, a1(a) { return this.k + a; }, a2(a, b) { return this.k + a + (b === undefined ? 1 : 0); }, a3(a, b, c) { return a + (b === undefined ? 2 : 0) + (c === undefined ? 4 : 0); }, a4(a, b, c, d) { return a + (d === undefined ? 8 : 0); }, zero() { return 77; }, two(a, b) { return a * b; } };\n[callArities(o, 3), callArities(o, 4)].join('|');",
        );
        assert_eq!(vm, "5,8,9,9,11,77,30|5,9,10,10,12,77,40");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function callGet(o, x) { return o.m(x); }\nvar gets = 0; const o = { get m() { gets++; return function(v) { return v + gets; }; } };\n[callGet(o, 10), callGet(o, 20), gets].join(',');",
        );
        assert_eq!(vm, "11,22,2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function findAll(text, n) { let c = 0; for (let i = 0; i < n; i++) { if (text.indexOf('t-' + i) >= 0) c++; } return c; }\nconst parts = []; for (let i = 0; i < 20; i++) parts.push('t-' + i);\nfindAll(parts.join(','), 25);",
        );
        assert_eq!(vm, "20");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function run(o) { try { return o.boom(42); } catch (e) { return e.message; } }\nrun({ boom(v) { throw new Error('err:' + v); } });",
        );
        assert_eq!(vm, "err:42");
        assert_eq!(vm, aot);

        let (is_err, output) = run_aot_native_err(
            "function run(o) { return o.boom(1); }\nrun({ boom() { throw new Error('stop'); } }); console.log('after');",
        );
        assert!(is_err);
        assert!(output.is_empty());

        let (vm, aot) = run_both_native(
            "const a = []; a.push(11); const o = { add(x) { return x + 1; } }; [a[0], o.add(41)].join(',');",
        );
        assert_eq!(vm, "11,42");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "var gcSum = 0;\nReflect.defineProperty(Array.prototype, '0', { set(v) { const junk = { a: v, b: 'g-' + v.k }; gcSum += junk.a.k; }, configurable: true });\nfunction run(n) { const keep = { tag: 'alive', n: 99 }; const a = []; a.tag = 1; for (let i = 0; i < n; i++) { a.length = 0; a.push({ k: i + 1 }); } return keep.tag + ':' + keep.n + ':' + gcSum; }\nrun(20);",
            1,
        );
        assert_eq!(out, "alive:99:210");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (vm, aot) = run_both(
            "function makeAdder(base) { return { bias: 2, add(x) { base += x; return base + this.bias; } }; }\nconst o = makeAdder(10); [o.add(5), o.add(3)].join(',');",
        );
        assert_eq!(vm, "17,20");
        assert_eq!(vm, aot);
    }

    #[test]
    fn native_upvalue_closures_and_gc() {
        let upval_entry = |src: &str, name: &str| {
            let module = compile_source(src, "upval.js").unwrap();
            let engine = AotEngine::compile(&module).unwrap();
            let idx = module
                .functions
                .iter()
                .position(|proto| module.strings[proto.name_str as usize] == name)
                .unwrap();
            (
                engine.native_fns[idx],
                codegen::needs_root_frame(&module, &module.functions[idx]),
            )
        };

        let counter_src = "function counter() { let count = 0; return function next() { count += 1; return count; }; }\nfunction run(n) { const next = counter(); let last = 0; for (let i = 0; i < n; i++) last = next(); return last; }\nrun(1000);";
        let (entry, needs_roots) = upval_entry(counter_src, "next");
        assert!(!entry.ptr.is_null());
        assert!(entry.has_upvalues());
        assert!(entry.is_native_leaf());
        assert!(!needs_roots);
        let (vm, aot) = run_both(counter_src);
        assert_eq!(vm, "1000");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function pair(init) { let v = init; return [function inc(d) { v += d; return v; }, function dec(d) { v -= d; return v; }, function get() { return v; }]; }\nconst p = pair(10); const inc = p[0]; const dec = p[1]; const get = p[2]; [inc(5), dec(3), get(), inc(8)].join(',');",
        );
        assert_eq!(vm, "15,12,12,20");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let b = 10; return [function f0() { return b; }, function f1(a) { return b + (a ?? 1); }, function f2(a, c) { return b + (a ?? 1) + (c ?? 2); }, function f3(a, c, d) { return b + (a ?? 1) + (c ?? 2) + (d ?? 3); }, function f4(a, c, d, e) { return b + (a ?? 1) + (c ?? 2) + (d ?? 3) + (e ?? 4); }]; }\nconst fs = make(); [fs[0](99), fs[1](), fs[1](5), fs[2](5), fs[2](5, 6), fs[3](1, 2), fs[3](1, 2, 3), fs[4](1, 2, 3), fs[4](1, 2, 3, 4, 5)].join(',');",
        );
        assert_eq!(vm, "10,11,15,17,21,16,16,20,20");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function many() { let a = 1, b = 2, c = 3, d = 4, e = 5, f = 6; return function step(k) { a += k; f += a; return a + b + c + d + e + f; }; }\nconst s = many(); [s(1), s(2), s(3)].join(',');",
        );
        assert_eq!(vm, "24,30,40");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_aot_with_eager_gc(
            "function churnClosures(n) { const arr = []; for (let i = 0; i < n; i++) { let local = i; arr.push(function () { return local; }); } return arr[n - 1](); }\nfunction make() { let x = 10; let y = 20; return function step() { const before = x; const r = churnClosures(200); x = before + 1; y += 2; return x + y + r; }; }\nconst f = make(); f() + f();",
        );
        assert_eq!(out, "467");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (vm, aot) = run_both(
            "function nested() { let v = 1; const inner = function (d) { v += d; return v; }; const outer = function (a) { const x = inner(a); v += 10; return x + v; }; return [outer, inner]; }\nconst ns = nested(); [ns[0](2), ns[0](3), ns[1](1)].join(',');",
        );
        assert_eq!(vm, "16,42,27");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function makeRec() { let scale = 1; let rec = function (n) { if (n <= 0) return 0; return scale + rec(n - 1); }; return rec; }\nconst r = makeRec(); [r(5), r(400)].join(',');",
        );
        assert_eq!(vm, "5,400");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_aot_with_eager_gc(
            "function gcChurn() { const a = []; for (let i = 0; i < 40; i++) a.push({ v: i }); return a.length; }\nfunction makeObj() { let state = { val: 41 }; const obj = { m() { delete obj.m; gcChurn(); state.val += 1; return state.val; } }; return obj; }\nfunction run() { const o = makeObj(); return o.m(); }\nrun();",
        );
        assert_eq!(out, "42");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function gcChurn() { const a = []; for (let i = 0; i < 40; i++) a.push({ v: i }); return a.length; }\nfunction makeGetterObj() { const obj = {}; Object.defineProperty(obj, 'm', { get() { let tag = { n: 99 }; return function () { gcChurn(); return tag.n; }; }, configurable: true }); return obj; }\nfunction run() { const o = makeGetterObj(); return o.m(); }\nrun();",
        );
        assert_eq!(out, "99");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (vm, aot) = run_both(
            "function makeCtor() { let nextId = 0; return function Item(v) { nextId += 1; this.id = nextId; this.v = v; }; }\nconst Item = makeCtor(); const a = new Item('a'); const b = new Item('b'); [a.id, a.v, b.id, b.v].join(',');",
        );
        assert_eq!(vm, "1,a,2,b");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function makeArrow() { let n = 3; return { k: 7, f: () => this.k + n }; }\nconst o = { k: 100, make: makeArrow }; const r = o.make(); r.f();",
        );
        assert_eq!(vm, "103");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_aot_with_eager_gc(
            "function growUpvals() { const a = []; for (let i = 0; i < 200; i++) { let c = i; a.push(function () { return c; }); } return a.length; }\nfunction makeSlowAdd() { let x = { valueOf() { x = 0; growUpvals(); return {}; }, toString() { return '41'; } }; return function step() { x += 1; return x; }; }\nconst step = makeSlowAdd(); step();",
        );
        assert_eq!(out, "411");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (vm, aot) = run_both(
            "function targeted(flag) { let x = 1; let y = 20; return function (c) { if (c) { x = 5; } else { x = 9; } return x + y; }; }\nconst f = targeted(true); [f(true), f(false)].join(',');",
        );
        assert_eq!(vm, "25,29");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function twoSlots() { let a = 1; let b = 100; return function (v) { a = v; return b + a; }; }\nconst f = twoSlots(); [f(7), f(8)].join(',');",
        );
        assert_eq!(vm, "107,108");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_aot_with_eager_gc(
            "function churn() { const a = []; for (let i = 0; i < 40; i++) a.push({ v: i }); return a.length; }\nfunction makeBox() { let box = null; return [function set(v) { box = { val: v }; }, function get() { churn(); return box.val; }]; }\nconst b = makeBox(); b[0](77); b[1]();",
        );
        assert_eq!(out, "77");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn native_leaf_tailcall_and_fused_upval_arith() {
        let fn_entry = |src: &str, name: &str| {
            let module = compile_source(src, "leaf.js").unwrap();
            let engine = AotEngine::compile(&module).unwrap();
            let idx = module
                .functions
                .iter()
                .position(|proto| module.strings[proto.name_str as usize] == name)
                .unwrap();
            engine.native_fns[idx]
        };

        let leaf_no_upval = fn_entry(
            "function leafNoUpval() { return 7; }\nleafNoUpval();",
            "leafNoUpval",
        );
        assert!(!leaf_no_upval.ptr.is_null());
        assert!(!leaf_no_upval.has_upvalues());
        assert!(leaf_no_upval.is_native_leaf());

        let leaf_with_upval = fn_entry(
            "function makeLeaf() { let c = 0; return function leafWithUpval() { c += 1; return c; }; }\nmakeLeaf()();",
            "leafWithUpval",
        );
        assert!(!leaf_with_upval.ptr.is_null());
        assert!(leaf_with_upval.has_upvalues());
        assert!(leaf_with_upval.is_native_leaf());

        let calls_known = fn_entry(
            "function helper() { return 1; }\nfunction callsKnown() { return helper(); }\ncallsKnown();",
            "callsKnown",
        );
        assert!(!calls_known.is_native_leaf());

        let calls_dynamic = fn_entry(
            "function callsDynamic(f) { return f(); }\ncallsDynamic(function () { return 1; });",
            "callsDynamic",
        );
        assert!(!calls_dynamic.is_native_leaf());

        let calls_method = fn_entry(
            "function callsMethod(o) { return o.m(); }\ncallsMethod({ m() { return 1; } });",
            "callsMethod",
        );
        assert!(!calls_method.is_native_leaf());

        let calls_new = fn_entry(
            "function callsNew(C) { return new C(); }\ncallsNew(function C() { this.x = 1; });",
            "callsNew",
        );
        assert!(!calls_new.is_native_leaf());

        let (vm, aot) = run_both(
            "function leafPlain() { return 41; }\nfunction run(n) { const f = leafPlain; let s = 0; for (let i = 0; i < n; i++) s += f(); return s; }\nrun(200);",
        );
        assert_eq!(vm, "8200");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function makeMismatch() { let c = 10; return function f(x) { c += (x === undefined ? 1 : x); return c; }; }\nfunction run(n) { const f = makeMismatch(); let last = 0; for (let i = 0; i < n; i++) last = f(); return last; }\nrun(50);",
        );
        assert_eq!(vm, "60");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let a = 2147483646; return function () { a += 1; return a; }; }\nconst f = make(); [f(), f(), f()].join(',');",
        );
        assert_eq!(vm, "2147483647,2147483648,2147483649");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let b = -2147483647; return function () { b -= 1; return b; }; }\nconst f = make(); [f(), f(), f()].join(',');",
        );
        assert_eq!(vm, "-2147483648,-2147483649,-2147483650");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let a = 2147483646; return function () { return a++; }; }\nconst f = make(); [f(), f(), f()].join(',');",
        );
        assert_eq!(vm, "2147483646,2147483647,2147483648");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let b = -2147483647; return function () { return --b; }; }\nconst f = make(); [f(), f(), f()].join(',');",
        );
        assert_eq!(vm, "-2147483648,-2147483649,-2147483650");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let s = 'a'; return function () { s += 1; return s; }; }\nconst f = make(); [f(), f()].join(',');",
        );
        assert_eq!(vm, "a1,a11");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let n = 1.5; return function () { n += 2; return n; }; }\nconst f = make(); [f(), f()].join(',');",
        );
        assert_eq!(vm, "3.5,5.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let n = 1.5; return function () { n -= 1; return n; }; }\nconst f = make(); [f(), f()].join(',');",
        );
        assert_eq!(vm, "0.5,-0.5");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let old = 10; return function () { const prev = old; old = prev + 3; return prev + ':' + old; }; }\nconst f = make(); [f(), f()].join(',');",
        );
        assert_eq!(vm, "10:13,13:16");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let x = { valueOf() { throw new Error('boom'); } }; return [function () { x += 1; return x; }, function () { return typeof x; }]; }\nconst fs = make(); let msg = ''; try { fs[0](); } catch (e) { msg = e.message; } msg + ':' + fs[1]();",
        );
        assert_eq!(vm, "boom:object");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let y = 10n; return [function () { y += 1; return y; }, function () { return y.toString(); }]; }\nconst fs = make(); let name = ''; try { fs[0](); } catch (e) { name = e.name; } name + ':' + fs[1]();",
        );
        assert_eq!(vm, "TypeError:10");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_aot_with_eager_gc(
            "function makeCounter() { let count = 0; return function next() { count += 1; return count; }; }\nfunction run(n) { const next = makeCounter(); const keep = { tag: 'ok' }; let last = 0; for (let i = 0; i < n; i++) { const tmp = { k: i }; last = next() + (tmp.k - tmp.k); } return keep.tag + ':' + last; }\nrun(64);",
        );
        assert_eq!(out, "ok:64");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let deep_src = "function makeDeep() { let hits = 0; const leaf = function leaf() { hits += 1; return hits; }; const rec = function rec(n) { const a = leaf(); const b = leaf(); if (n <= 0) return a + b; return rec(n - 1); }; return rec; }\nconst rec = makeDeep(); rec(600);";
        let rec_entry = fn_entry(deep_src, "rec");
        let leaf_entry = fn_entry(deep_src, "leaf");
        assert!(!rec_entry.ptr.is_null());
        assert!(!rec_entry.is_native_leaf());
        assert!(leaf_entry.is_native_leaf());
        assert!(rec_entry.stack_bytes.saturating_mul(600) > sje_aot_rt::MAX_NATIVE_STACK_BYTES);
        let (vm, aot) = run_both(deep_src);
        assert_eq!(vm, "2403");
        assert_eq!(vm, aot);
    }

    #[test]
    fn fused_object_literal_parity_and_gc() {
        let (vm, aot) = run_both_native(
            "function f(a, b, c, d) { const o1 = { a: a }; const o2 = { a: a, b: b }; const o3 = { a: a, b: b, c: c }; const o4 = { a: a, b: b, c: c, d: d }; return [JSON.stringify(o1), JSON.stringify(o2), JSON.stringify(o3), JSON.stringify(o4)].join('|'); }\nf(1, 'two', true, null);",
        );
        assert_eq!(
            vm,
            "{\"a\":1}|{\"a\":1,\"b\":\"two\"}|{\"a\":1,\"b\":\"two\",\"c\":true}|{\"a\":1,\"b\":\"two\",\"c\":true,\"d\":null}"
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function records(n) { const list = []; for (let i = 0; i < n; i++) list.push({ id: i, name: 'item' + i, score: i % 97 }); let total = 0; for (let i = 0; i < list.length; i++) total += list[i].score; return total + ':' + list[n - 1].name + ':' + Object.keys(list[0]).join(','); }\nrecords(250);",
        );
        assert_eq!(vm, "10852:item249:id,name,score");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f(x) { const o = { a: x, b: x + 1, c: x + 2, d: x + 3 }; o.e = x + 4; o.b = 99; return JSON.stringify(o); }\nf(10);",
        );
        assert_eq!(vm, "{\"a\":10,\"b\":99,\"c\":12,\"d\":13,\"e\":14}");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { return [JSON.stringify({ a: 1, a: 2 }), JSON.stringify({ a: 1, b: 2, a: 3 }), JSON.stringify({ a: 1, b: 2, c: 3, a: 4 })].join('|'); }\nf();",
        );
        assert_eq!(vm, "{\"a\":2}|{\"a\":3,\"b\":2}|{\"a\":4,\"b\":2,\"c\":3}");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f(k) { return [JSON.stringify({ a: 1, [k]: 2, b: 3 }), JSON.stringify({ [k]: 4, a: 5 })].join('|'); }\nf('mid');",
        );
        assert_eq!(vm, "{\"a\":1,\"mid\":2,\"b\":3}|{\"mid\":4,\"a\":5}");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { const o1 = { get x() { return 10; }, x: 20, y: 3 }; const o2 = { a: 4, get b() { return this.a + 5; } }; const o3 = { a: 1, set b(v) { this.a = v; } }; o3.b = 7; return [o1.x, o1.y, o2.b, o3.a].join(','); }\nf();",
        );
        assert_eq!(vm, "20,3,9,7");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { const p = { inherited: 42 }; const o1 = { __proto__: p, a: 1 }; const o2 = { a: 2, __proto__: p }; return [o1.a, o1.inherited, o2.a, o2.inherited].join(','); }\nf();",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { const src = { b: 2, c: 3 }; const o1 = { ...src, a: 1 }; const o2 = { a: 1, ...src }; const o3 = { a: 1, b: 9, ...src }; return [JSON.stringify(o1), JSON.stringify(o2), JSON.stringify(o3)].join('|'); }\nf();",
        );
        assert_eq!(
            vm,
            "{\"b\":2,\"c\":3,\"a\":1}|{\"a\":1,\"b\":2,\"c\":3}|{\"a\":1,\"b\":2,\"c\":3}"
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f(i) { const o = { a: {}, b: { x: i, y: i + 1 }, c: [i, i + 2] }; return JSON.stringify(o); }\nf(5);",
        );
        assert_eq!(vm, "{\"a\":{},\"b\":{\"x\":5,\"y\":6},\"c\":[5,7]}");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { const out = []; for (let i = 0; i < 4; i++) { const a = { k: i }; const b = { k: i, m: i + 1 }; const c = { k: i, m: i + 1, n: i + 2 }; const d = { k: i, m: i + 1, n: i + 2, p: i + 3 }; if (i === 1) (0, eval)('const extra = { z0: 0, z1: 1 };'); out.push(Object.keys(a).length + ',' + Object.keys(b).length + ',' + Object.keys(c).length + ',' + Object.keys(d).length + ':' + d.p); } return out.join('|'); }\nf();",
        );
        assert_eq!(vm, "1,2,3,4:3|1,2,3,4:4|1,2,3,4:5|1,2,3,4:6");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f() { let p = 'x'; for (let i = 0; i < 9; i++) p = p + p; return ['a' + 42, 'a' + -7, 'a' + 'b', 'a' + 1.5, 'a' + true, 'a' + null, 'a' + undefined, (p + 99).length].join('|'); }\nf();",
        );
        assert_eq!(vm, "a42|a-7|ab|a1.5|atrue|anull|aundefined|514");
        assert_eq!(vm, aot);

        let (is_err, output) = run_aot_native_err(
            "function f() { return { a: 1, b: missingGlobal, c: 3 }; }\nf(); console.log('after');",
        );
        assert!(is_err);
        assert!(output.is_empty());

        let (is_err, output) = run_aot_native_err(
            "function boom() { console.log('boom'); throw new Error('fail'); }\nfunction f() { return { a: 1, b: boom(), c: (console.log('after_c'), 3) }; }\nf(); console.log('after');",
        );
        assert!(is_err);
        assert_eq!(output, vec!["boom".to_owned()]);

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function records(n) { const list = []; for (let i = 0; i < n; i++) list.push({ id: i, name: 'item' + i, score: i % 97 }); return list[n - 1].id + ':' + list[n - 1].name + ':' + list[n - 1].score; }\nrecords(120);",
            1,
        );
        assert_eq!(out, "119:item119:22");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function churn(i) { const tmp = []; for (let j = 0; j < 32; j++) tmp.push({ k: j }); return 'c' + i; }\nfunction build(n) { const out = []; for (let i = 0; i < n; i++) { const first = { tag: 't' + i }; out.push({ a: first, b: churn(i), c: { v: i * 2 } }); } return out[n - 1].a.tag + ':' + out[n - 1].b + ':' + out[n - 1].c.v; }\nbuild(25);",
        );
        assert_eq!(out, "t24:c24:48");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function build(x) { const o = { a: 's' + 42, b: x + 1, c: { ok: true } }; return o.a + ':' + o.b + ':' + o.c.ok; }\nconst trigger = { valueOf() { const tmp = []; for (let i = 0; i < 64; i++) tmp.push({ k: i }); return eval('9'); } };\nbuild(trigger);",
        );
        assert_eq!(out, "s42:10:true");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn noopt_ion_strength_reduction_and_profile_selection() {
        let (vm, aot) = run_both_native(
            "function r(x) { return [x % 1, x % 2, x % -2, x % 4, x % -4, x % 3, x % -3, x % 7, x % -7, x % 97, x % -97, x % 2147483647, x % -2147483647, x % -2147483648].map((v) => Object.is(v, -0) ? '-0' : String(v)).join(','); }\n[0, 1, -1, 2, -2, 3, -3, 4, -4, 96, 97, -97, -98, 2147483647, -2147483647, -2147483648].map(r).join('|');",
        );
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function mulConsts(x) { return ((x * 0) + (x * 1) + (x * -1) + (x * 2) + (x * 3) + (x * 4) + (x * 5) + (x * 8) + (x * 9) + (x * 16) + (x * 97)) | 0; }\n[0, 1, -1, 7, -13, 100000, -100000, 2147483647, -2147483648].map(mulConsts).join(',');",
        );
        assert_eq!(vm, aot);

        let mod_loop_free = compile_source("function add(a, b) { return a + b; }", "t.js").unwrap();
        assert!(codegen::should_use_noopt_ion(
            &mod_loop_free,
            &mod_loop_free.functions[1]
        ));

        let mod_call_loop = compile_source(
            "function walk(n, f) { let s = 0; for (let i = 0; i < n; i++) s = f(s); return s; }",
            "t.js",
        )
        .unwrap();
        assert!(codegen::should_use_noopt_ion(
            &mod_call_loop,
            &mod_call_loop.functions[1]
        ));

        let mod_records = compile_source(
            "function records(n) { const list = []; for (let i = 0; i < n; i++) list.push({ s: i % 97 }); let t = 0; for (let i = 0; i < list.length; i++) t += list[i].s; return t; }",
            "t.js",
        )
        .unwrap();
        assert!(codegen::should_use_noopt_ion(
            &mod_records,
            &mod_records.functions[1]
        ));

        let mod_tight_loop = compile_source(
            "function sumArr(arr) { let s = 0; for (let i = 0; i < arr.length; i++) s += arr[i]; return s; }",
            "t.js",
        )
        .unwrap();
        assert!(!codegen::should_use_noopt_ion(
            &mod_tight_loop,
            &mod_tight_loop.functions[1]
        ));

        let mod_mixed_float = compile_source(
            "function mixed(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); let s = 0.5; for (let i = 0; i < n; i++) s = s * 1.25 + 0.5; return s; }",
            "t.js",
        )
        .unwrap();
        assert!(!codegen::should_use_noopt_ion(
            &mod_mixed_float,
            &mod_mixed_float.functions[1]
        ));

        let uses_fast_str_loop = |src: &str, called_in_loop_or_escaped: bool| {
            let module = compile_source(src, "t.js").unwrap();
            codegen::should_use_fast_string_loop_profile(
                &module,
                &module.functions[1],
                called_in_loop_or_escaped,
            )
        };

        assert!(uses_fast_str_loop(
            "function search(text, n) { let c = 0; for (let i = 0; i < n; i++) if (text.indexOf('token-' + (i * 7)) >= 0) c++; return c; }",
            false
        ));

        assert!(!uses_fast_str_loop(
            "function search(text, n) { let c = 0; for (let i = 0; i < n; i++) if (text.indexOf('token-' + (i * 7)) >= 0) c++; return c; }",
            true
        ));

        assert!(!uses_fast_str_loop(
            "function build(n) { const a = []; for (let i = 0; i < n; i++) a.push('token-' + i); return a.join(','); }",
            false
        ));

        assert!(!uses_fast_str_loop(
            "function mixed(text, a, n) { let c = 0; for (let i = 0; i < n; i++) if (text.indexOf('k-' + i) >= 0) c++; for (let i = 0; i < a.length; i++) c += a[i]; return c; }",
            false
        ));

        assert!(!uses_fast_str_loop(
            "function walk(p, step, n) { for (let i = 0; i < n; i++) p = p.add(step); return p; }",
            false
        ));

        let (vm, aot) = run_both_native(
            "function search(text, n) { let c = 0; for (let i = 0; i < n; i++) if (text.indexOf('token-' + (i * 3)) >= 0) c++; return c; }\nsearch('token-0,token-6,token-9', 5);",
        );
        assert_eq!(vm, "3");
        assert_eq!(vm, aot);
    }

    #[test]
    fn call_0_and_mru_cache() {
        let (vm, aot) = run_both(
            "function counter() { let n = 0; return function () { n += 1; return n; }; }\nfunction run(k) { const next = counter(); let last = 0; for (let i = 0; i < k; i++) last = next(); return last; }\nrun(200);",
        );
        assert_eq!(vm, "200");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function make() { let b = 10; return [function (a) { return b + (a ?? 1); }, function (a, c) { return b + (a ?? 1) + (c ?? 2); }, function (a, c, d) { return b + (a ?? 1) + (c ?? 2) + (d ?? 3); }, function (a, c, d, e) { return b + (a ?? 1) + (c ?? 2) + (d ?? 3) + (e ?? 4); }]; }\nfunction call0(f) { return f(); }\nconst fs = make(); [call0(fs[0]), call0(fs[0]), call0(fs[1]), call0(fs[2]), call0(fs[3])].join(',');",
        );
        assert_eq!(vm, "11,11,13,16,20");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f1(a) { return a === undefined ? 1 : a; }\nfunction f2(a, b) { return (a === undefined ? 2 : a) + (b === undefined ? 3 : b); }\nfunction f3(a, b, c) { return (a === undefined ? 1 : a) + (b === undefined ? 2 : b) + (c === undefined ? 3 : c); }\nfunction f4(a, b, c, d) { return (a === undefined ? 1 : a) + (b === undefined ? 2 : b) + (c === undefined ? 3 : c) + (d === undefined ? 4 : d); }\nfunction call0(f) { return f(); }\nfunction run() { return [call0(f1), call0(f1), call0(f2), call0(f3), call0(f4)].join(','); }\nrun();",
        );
        assert_eq!(vm, "1,1,5,6,10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function f0() { return 7; }\nfunction f2(a, b) { return a + (b === undefined ? 2 : b); }\nfunction f3(a, b, c) { return a + (b === undefined ? 2 : b) + (c === undefined ? 3 : c); }\nfunction f4(a, b, c, d) { return a + (b === undefined ? 2 : b) + (c === undefined ? 3 : c) + (d === undefined ? 4 : d); }\nfunction run() { const o = { f0: f0, f2: f2, f3: f3, f4: f4 }; return [o.f0(9), o.f0(9), o.f2(10), o.f2(10), o.f3(10), o.f4(10)].join(','); }\nrun();",
        );
        assert_eq!(vm, "7,7,12,12,15,19");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function base() { return this.v; }\nconst b = base.bind({ v: 42 }); const arrFn = Array; const o = { v: 9, make() { return () => this.v; } }; const arrow = o.make();\n[b(), arrFn().length, arrow()].join(',');",
        );
        assert_eq!(vm, "42,0,9");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function many() { let a = 1, b = 2, c = 3, d = 4, e = 5; return function () { a += 1; e += a; return a + b + c + d + e; }; }\nconst f = many(); [f(), f(), f()].join(',');",
        );
        assert_eq!(vm, "18,22,27");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function makePair() { let x = 10, y = 20; const inner = function () { y += 3; return y; }; const outer = function () { x += 1; const r = inner(); x += r; return x + y; }; return [outer, inner]; }\nconst p = makePair(); [p[0](), p[0](), p[1]()].join(',');",
        );
        assert_eq!(vm, "57,87,29");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function makeObj() { let a = 1, b = 10; const o = { outer(d) { a += d; const r = this.inner(d * 2); a += r; return a + b; }, inner(k) { b += k; return b; } }; return o; }\nconst o = makeObj(); [o.outer(2), o.outer(3)].join(',');",
        );
        assert_eq!(vm, "31,60");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "function makeRec() { let n = 400; let sum = 0; const step = function () { if (n <= 0) return sum; sum += 1; n -= 1; return step(); }; return step; }\nmakeRec()();",
        );
        assert_eq!(vm, "400");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function rec(n) { if (n <= 0) return 0; return 1 + this.rec(n - 1); }\nfunction run() { const obj = { rec: rec }; return obj.rec(400); }\nrun();",
        );
        assert_eq!(vm, "400");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function run() { let sum = 0; for (let i = 0; i < 60; i++) { let f = i % 2 === 0 ? function () { return 1; } : function () { return 10; }; sum += f(); sum += f(); f = null; let o = i % 2 === 0 ? { step: function (d) { return d + 1; } } : { step: function (d) { return d + 100; } }; sum += o.step(2); sum += o.step(3); o = null; } return sum; }\nrun();",
            1,
        );
        assert_eq!(out, "7020");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function make(tag, base) { let v = base; return function () { v += 1; return tag * 1000 + v; }; }\nfunction run() { let sum = 0; for (let i = 0; i < 60; i++) { let f = make(i, i * 2); sum += f(); sum += f(); f = null; const tmp = { a: i, b: i + 1 }; sum += tmp.a - tmp.a; } return sum; }\nrun();",
        );
        assert_eq!(out, "3547260");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (out, mut heap) = run_aot_with_eager_gc(
            "function makeObj(base) { let v = base; return { step(d) { v += d; return v; } }; }\nfunction run() { let sum = 0; for (let i = 0; i < 60; i++) { let o = makeObj(i * 10); sum += o.step(1); sum += o.step(2); o = null; const tmp = { a: i, b: i + 1 }; sum += tmp.a - tmp.a; } return sum; }\nrun();",
        );
        assert_eq!(out, "35640");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (vm, aot) = run_both(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function (o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction run() { let p = new Point(1, 2); const s = new Point(3, 4); p = p.add(s); eval('function dyn() { return 1; }'); p = p.add(s); return p.x + ':' + p.y; }\nrun();",
        );
        assert_eq!(vm, "7:10");
        assert_eq!(vm, aot);
    }

    #[test]
    fn loop_cold_site_analysis_and_parity() {
        use sje_compiler::{ExceptionHandler, FunctionProto, Instr};

        fn find_fn<'a>(
            module: &'a sje_compiler::CompiledModule,
            name: &str,
        ) -> (usize, &'a FunctionProto) {
            module
                .functions
                .iter()
                .enumerate()
                .find(|(_, p)| module.strings[p.name_str as usize] == name)
                .unwrap_or_else(|| panic!("missing function {name}"))
        }

        fn prop_in_loop(
            module: &sje_compiler::CompiledModule,
            proto: &FunctionProto,
            in_loop: &[bool],
            name: &str,
        ) -> bool {
            proto
                .code
                .iter()
                .enumerate()
                .find_map(|(pc, instr)| match *instr {
                    Instr::GetProp { key, .. } if module.strings[key as usize] == name => {
                        Some(in_loop[pc])
                    }
                    _ => None,
                })
                .unwrap()
        }

        fn all_in_loop(
            proto: &FunctionProto,
            in_loop: &[bool],
            pred: impl Fn(&Instr) -> bool,
            expected: bool,
        ) -> bool {
            proto
                .code
                .iter()
                .enumerate()
                .filter(|(_, instr)| pred(instr))
                .all(|(pc, _)| in_loop[pc] == expected)
        }

        fn analyze_fn(
            src: &str,
            name: &str,
        ) -> (sje_compiler::CompiledModule, Vec<bool>, Vec<bool>) {
            let module = compile_source(src, "loop.js").unwrap();
            let hot = codegen::compute_called_in_loop_or_escaped(&module);
            let (_, proto) = find_fn(&module, name);
            let in_loop = codegen::compute_in_loop_pcs(proto);
            (module, hot, in_loop)
        }

        fn in_loop_of(src: &str, name: &str) -> impl Fn(&str) -> bool + use<> {
            let module = compile_source(src, "loop.js").unwrap();
            let (id, proto) = find_fn(&module, name);
            let in_loop = codegen::compute_in_loop_pcs(proto);
            move |prop| prop_in_loop(&module, &module.functions[id], &in_loop, prop)
        }

        fn in_loop(body: &str) -> impl Fn(&str) -> bool + use<> {
            in_loop_of(&format!("function f(n, o) {{ {body} }}"), "f")
        }

        fn call_hot(src: &str) -> impl Fn(&str) -> bool + use<> {
            let module = compile_source(src, "calls.js").unwrap();
            let hot = codegen::compute_called_in_loop_or_escaped(&module);
            move |name| hot[find_fn(&module, name).0]
        }

        fn walk_src(n: u32) -> String {
            format!(
                "function Point(x, y) {{ this.x = x; this.y = y; }}\nPoint.prototype.add = function (o) {{ return new Point(this.x + o.x, this.y + o.y); }};\nfunction walk(n) {{ let p = new Point(0, 0); const step = new Point(1, 2); for (let i = 0; i < n; i++) p = p.add(step); return p.x + p.y; }}\nwalk({n});"
            )
        }

        fn flow_src(n: u32) -> String {
            format!(
                "function flow(n, obj) {{ let acc = obj.init; for (let i = 0; i < n; i++) {{ if (i === 2) {{ acc += obj.cont; continue; }} if (i === 5) {{ acc += obj.brk; break; }} acc += i % 2 === 0 ? obj.even : obj.odd; }} return acc + obj.done; }}\nflow({n}, {{ init: 1, cont: 10, brk: 20, even: 3, odd: 4, done: 5 }});"
            )
        }

        let (walk_mod, walk_hot, walk_in_loop) = analyze_fn(&walk_src(10), "walk");
        let (point_id, _) = find_fn(&walk_mod, "Point");
        let (walk_id, walk_proto) = find_fn(&walk_mod, "walk");
        let add_id = (1..walk_mod.functions.len())
            .find(|&id| id != point_id && id != walk_id)
            .unwrap();
        assert!(walk_hot[point_id]);
        assert!(walk_hot[add_id]);
        assert!(!walk_hot[walk_id]);
        assert!(walk_in_loop.iter().any(|&v| v));
        assert!(all_in_loop(
            walk_proto,
            &walk_in_loop,
            |i| matches!(i, Instr::GetProp { .. }),
            false,
        ));
        assert!(all_in_loop(
            walk_proto,
            &walk_in_loop,
            |i| matches!(i, Instr::CallMethod { .. }),
            true,
        ));
        assert!(!codegen::function_has_hot_prop_ic(
            &walk_mod,
            walk_proto,
            false,
            true,
            &walk_in_loop,
        ));

        let p = in_loop("let s = o.a; while (n--) { s += o.b; while (s) s--; } return o.c;");
        assert!(!p("a"));
        assert!(p("b"));
        assert!(!p("c"));

        let p = in_loop("let s = o.a; while (n--) { if (n) s = o.b; else s = o.c; } s + o.d;");
        assert!(!p("a"));
        assert!(p("b"));
        assert!(p("c"));
        assert!(!p("d"));

        let p = in_loop_of(&flow_src(10), "flow");
        assert!(!p("init"));
        assert!(p("cont"));
        assert!(!p("brk"));
        assert!(p("even"));
        assert!(p("odd"));
        assert!(!p("done"));

        let p = in_loop("while (n--) { while (n) { if (n) { o.a; break; } } }");
        assert!(p("a"));

        let eh_proto = FunctionProto {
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
            num_regs: 2,
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            ic_count: 0,
            handlers: vec![ExceptionHandler {
                try_start: 2,
                try_end: 3,
                catch_pc: 3,
                catch_reg: 1,
            }],
            return_handlers: Vec::new(),
            source: Default::default(),
            code: vec![
                Instr::LoadInt { dst: 0, imm: 0 },
                Instr::JumpIfFalse { cond: 0, target: 5 },
                Instr::Throw { val: 0 },
                Instr::Inc { reg: 0 },
                Instr::Jump { target: 1 },
                Instr::Return { val: 0 },
            ],
        };
        assert_eq!(
            codegen::compute_in_loop_pcs(&eh_proto),
            vec![false, true, true, true, true, false]
        );

        let hot = call_hot("function h() {}\nfunction d(n) { while (n--) h(); }\nd(2);");
        assert!(!hot("d"));
        assert!(hot("h"));

        let hot = call_hot("function f() {}\nf(); f();");
        assert!(hot("f"));

        let hot = call_hot("function f(n) { return n ? f(n - 1) : 0; }\nf(2);");
        assert!(hot("f"));

        let hot = call_hot("function a() { return b(); }\nfunction b() { return a(); }\na();");
        assert!(hot("a"));
        assert!(hot("b"));

        let hot = call_hot("function f(v) { return v; }\n[1].map(f);");
        assert!(hot("f"));

        let (vm, aot) = run_both(&walk_src(25));
        assert_eq!(vm, "75");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(&flow_src(10));
        assert_eq!(vm, "50");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_aot_with_eager_gc(&walk_src(200));
        assert_eq!(out, "600");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }

    #[test]
    fn method1_mru_cache_and_invalidation() {
        let (vm, aot) = run_both_native(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function (o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction run() { let p = new Point(1, 2); const step = new Point(3, 4); for (let i = 0; i < 30; i++) p = p.add(step); return p.x + ':' + p.y; }\nrun();",
        );
        assert_eq!(vm, "91:122");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "const proto = { scale(k) { return this.x * k + this.y; } };\nfunction run() { const p = Object.create(proto); p.x = 3; p.y = 4; let sum = 0; for (let i = 0; i < 20; i++) sum += p.scale(i); return sum; }\nrun();",
        );
        assert_eq!(vm, "650");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function A(x, y) { this.x = x; this.y = y; }\nA.prototype.calc = function (k) { return this.x + this.y + k; };\nfunction B(x, y) { this.x = x; this.y = y; }\nB.prototype.calc = function (k) { return (this.x + this.y) * k; };\nfunction invoke(o, k) { return o.calc(k); }\nfunction run() { const a = new A(2, 3); const b = new B(2, 3); let s = 0; for (let i = 0; i < 6; i++) s += invoke(a, 4); const r = invoke(b, 4); return s + ':' + r; }\nrun();",
        );
        assert_eq!(vm, "54:20");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Box(x, y) { this.x = x; this.y = y; }\nBox.prototype.op = function (k) { return this.x + this.y + k; };\nfunction callOp(o, k) { return o.op(k); }\nfunction run() { const b = new Box(2, 3); let s = 0; for (let i = 0; i < 6; i++) s += callOp(b, 1); Object.setPrototypeOf(b, { op(k) { return this.x * k + this.y; } }); return s + ':' + callOp(b, 10); }\nrun();",
        );
        assert_eq!(vm, "36:23");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Box(x) { this.x = x; }\nBox.prototype.op = function (k) { return this.x + k; };\nfunction callOp(o, k) { return o.op(k); }\nfunction run() { const b = new Box(5); let s = 0; for (let i = 0; i < 6; i++) s += callOp(b, 2); Box.prototype.op = function (k) { return this.x * k; }; const r1 = callOp(b, 3); const r2 = callOp(b, 4); b.op = function (k) { return this.x - k; }; const r3 = callOp(b, 1); return [s, r1, r2, r3].join(','); }\nrun();",
        );
        assert_eq!(vm, "42,15,20,4");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_native(
            "function Box(x) { this.x = x; }\nBox.prototype.op = function (k) { return this.x + k; };\nfunction callOp(o, k) { return o.op(k); }\nfunction run() { const b = new Box(5); let s = 0; for (let i = 0; i < 6; i++) s += callOp(b, 1); globalThis.gets = 0; Object.defineProperty(Box.prototype, 'op', { get() { globalThis.gets += 1; return function (k) { return this.x * k; }; }, configurable: true }); const r1 = callOp(b, 3); const r2 = callOp(b, 4); return [s, r1, r2, globalThis.gets].join(','); }\nrun();",
        );
        assert_eq!(vm, "36,15,20,2");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both(
            "class Vec2 { constructor(x, y) { this.x = x; this.y = y; } add(o) { return new Vec2(this.x + o.x, this.y + o.y); } }\nfunction run() { let v = new Vec2(1, 2); const d = new Vec2(3, 4); for (let i = 0; i < 15; i++) v = v.add(d); return v.x + ':' + v.y; }\nrun();",
        );
        assert_eq!(vm, "46:62");
        assert_eq!(vm, aot);

        let (err, unlinked) = run_native_aot_err(
            "function Box(x) { this.x = x; }\nBox.prototype.op = function (k) { return this.x + k; };\nfunction callOp(o, k) { return o.op(k); }\nfunction run() { const b = new Box(5); for (let i = 0; i < 4; i++) callOp(b, 1); Box.prototype.op = 42; return callOp(b, 1); }\nrun();",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "TypeError",
                ..
            }
        ));
        assert!(unlinked);

        let (vm, aot) = run_both_native(
            "function Pair(x) { this.x = x; }\nPair.prototype.inc = function (k) { return this.x + k; };\nPair.prototype.mul = function (k) { return this.x * k; };\nPair.prototype.both = function (k) { return this.inc(k) + this.mul(k); };\nfunction run() { const a = new Pair(3); const b = new Pair(7); let s = 0; for (let i = 0; i < 10; i++) s += (i % 2 === 0 ? a : b).both(i); return s; }\nrun();",
        );
        assert_eq!(vm, "330");
        assert_eq!(vm, aot);

        let (out, mut heap) = run_all_native_with_gc_threshold(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function (o) { return new Point(this.x + o.x, this.y + o.y); };\nfunction run() { let p = new Point(1, 2); const step = new Point(2, 3); for (let i = 0; i < 40; i++) p = p.add(step); return p.x + ':' + p.y; }\nrun();",
            1,
        );
        assert_eq!(out, "81:122");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));

        let (err, unlinked) = run_native_aot_err(
            "function Rec() {}\nRec.prototype.go = function (n) { return this.go(n + 1); };\nfunction run() { const r = new Rec(); return r.go(0); }\nrun();",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);
    }

    #[test]
    fn single_site_direct_twin_call_parity() {
        let (vm, aot) = run_both_pure_i32(
            "function sum(n) { let s = 0; for (let i = 0; i < n; i++) s = (s + i) | 0; return s; }\nfunction run(x) { return sum(x); }\n[run(10), run(5.5), run('6')].join(',');",
        );
        assert_eq!(vm, "45,15,15");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfunction run(x) { return fib(x); }\n[run(10), run(5.5), run('6')].join(',');",
        );
        assert_eq!(vm, "55,9,8");
        assert_eq!(vm, aot);

        // A deep call must deopt before it exhausts the native stack.
        let (err, unlinked) = run_native_aot_err(
            "function rec(n) { if (n <= 0) return 0; return rec(n - 1) ^ 1; }\nrec(1000000);",
        );
        assert!(matches!(
            err,
            JsError::Runtime {
                kind: "RangeError",
                ..
            }
        ));
        assert!(unlinked);

        let (vm, aot) = run_both_pure_i32(
            "function sumFrom(start, n) { let s = start; for (let i = 0; i < n; i++) s = s + 1; return s; }\nsumFrom(2147483647, 5);",
        );
        assert_eq!(vm, "2147483652");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function sumFrom(start, n) { let s = start; for (let i = 0; i < n; i++) s = s + 1; return s; }\nsumFrom(10);",
        );
        assert_eq!(vm, "10");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_i32(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\n[fib(8), fib(5.5), fib('6')].join(',');",
        );
        assert_eq!(vm, "21,9,8");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x) { let s = x; for (let i = 0; i < 1; i++) s = s * 0.5; return s; }\nObject.is(f(-0.0), -0);",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x) { let s = x; for (let i = 0; i < 2; i++) s = s + 0.5; return s; }\nNumber.isNaN(f(NaN));",
        );
        assert_eq!(vm, "true");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x, y) { let s = 0; for (let i = 0; i < 3; i++) s = s + x / y; return s; }\nfunction run(a, b) { return f(a, b); }\n[run(5, 2.5), run(6.5, 2), run('6', 2), run(true, 0.5)].join(',');",
        );
        assert_eq!(vm, "6,9.75,9,6");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_pure_f64(
            "function f(x, y) { let s = 0; for (let i = 0; i < 3; i++) s = s + x / y; return s; }\n[f(5, 2.5), f('6', 2), f(6)].join(',');",
        );
        assert_eq!(vm, "6,9,NaN");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function acc(n, x) { const a = []; for (let i = 0; i < n; i++) a.push(x); return a[0] + a[1]; }\nfunction run(n, x) { return acc(n, x); }\n[run(2, 10), run(2, 2147483647), run(2, 1.5), run('2', 3)].join(',');",
        );
        assert_eq!(vm, "20,4294967294,3,6");
        assert_eq!(vm, aot);

        let (vm, aot) = run_both_i32_array(
            "function acc(n, x) { const a = []; for (let i = 0; i < n; i++) a.push(x); return a[0] + a[1]; }\n[acc(2, 10), acc(2, 2147483647), acc('2', 3)].join(',');",
        );
        assert_eq!(vm, "20,4294967294,6");
        assert_eq!(vm, aot);

        // Callers of wrapper-skipped looping/recursive twins stay excluded from helper dispatch.
        assert!(!helper_dispatch_entry(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfunction run(x) { return fib(x); }\nrun(10);",
            "run",
        ));

        assert!(!helper_dispatch_entry(
            "function f(x) { let s = 0; for (let i = 0; i < x; i++) s = s + 0.5; return s; }\nfunction run(x) { return f(x); }\nrun(4);",
            "run",
        ));

        assert!(!helper_dispatch_entry(
            "function fill(n) { const a = []; for (let i = 0; i < n; i++) a.push(i); return a.length; }\nfunction run(x) { return fill(x); }\nrun(4);",
            "run",
        ));

        // Eager GC inside an inline single-site twin fallback keeps caller roots alive.
        let (out, mut heap) = run_aot_with_eager_gc(
            "function sum(x, n) { let s = 0; for (let i = 0; i < n; i++) s = s + x; return s; }\nfunction run(arg) { let total = 0; for (let i = 0; i < 3; i++) { const keep = { tag: i + 1 }; total += sum(arg, 2) + keep.tag; } return total; }\nrun({ valueOf() { const tmp = { a: 1 }; return 5; } });",
        );
        assert_eq!(out, "36");
        assert!(heap.gc_collections > 0);
        assert!(native_roots_unlinked(&mut heap));
    }
}
