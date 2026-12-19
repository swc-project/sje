//! In-memory compilation of modules to machine code at run time.
//!
//! This module generates and runs machine code in the process, like a JIT
//! compiler. Only builds with the `jit` feature include it.

use cranelift_jit::{JITBuilder, JITModule};
use sje_aot_rt::{AotContext, EXCEPTION_SENTINEL, NativeFnEntry, lookup_runtime_symbol};
use sje_compiler::{CompiledModule, compile_source};
use sje_runtime::{Heap, JsError, JsResult};
use sje_value::JsValue;
use sje_vm::Vm;

use crate::{
    codegen::{MAX_DIRECT_ARITY, build_host_isa, compile_to_cranelift},
    dispatch_budget::compute_helper_dispatch_budget,
};

/// Native execution engine backed by Cranelift-compiled machine code with
/// seamless fallback to [`Vm`] for non-native functions.
pub struct AotEngine {
    _jit: JITModule,
    pub(crate) entry_ptr: Option<*const u8>,
    pub(crate) native_fns: Vec<NativeFnEntry>,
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
        let entry_ptr = fn_ids[0].map(|fid| jit.get_finalized_function(fid));
        let direct_stack_bytes = compute_helper_dispatch_budget(module, &fn_ids);
        let native_fns: Vec<NativeFnEntry> = fn_ids
            .iter()
            .enumerate()
            .map(|(idx, id)| match (*id, direct_stack_bytes[idx]) {
                (Some(fid), Some(stack_bytes))
                    if module.functions[idx].arity <= MAX_DIRECT_ARITY =>
                {
                    NativeFnEntry {
                        ptr: jit.get_finalized_function(fid),
                        arity: module.functions[idx].arity,
                        stack_bytes,
                    }
                }
                _ => NativeFnEntry {
                    ptr: std::ptr::null(),
                    arity: module.functions[idx].arity,
                    stack_bytes: 0,
                },
            })
            .collect();

        Ok(Self {
            _jit: jit,
            entry_ptr,
            native_fns,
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
            native_fns_ptr: self.native_fns.as_ptr(),
            native_fns_len: self.native_fns.len(),
            native_stack_bytes: 0,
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

/// Convenience helper compiling and executing JS source via Cranelift AOT.
pub fn eval_aot_source(source: &str, filename: &str) -> JsResult<(JsValue, Heap)> {
    let module = compile_source(source, filename).map_err(|e| JsError::syntax_error(e.message))?;
    let engine = AotEngine::compile(&module).map_err(JsError::error)?;
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    let val = engine.execute(&mut vm, &mut heap)?;
    Ok((val, heap))
}
