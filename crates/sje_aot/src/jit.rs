//! In-memory compilation of modules to machine code at run time.
//!
//! This module generates and runs machine code in the process, like a JIT
//! compiler. Only builds with the `jit` feature include it.

use cranelift_jit::{JITBuilder, JITModule};
use sje_aot_rt::{NativeFnEntry, execute_native, lookup_runtime_symbol};
use sje_compiler::{CompiledModule, compile_source};
use sje_runtime::{Heap, JsError, JsResult};
use sje_value::JsValue;
use sje_vm::Vm;

use crate::{
    codegen::{build_host_isa, compile_to_cranelift_module},
    dispatch_budget::plan_native_fns,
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
    /// Compiles all eligible functions in `module` to machine code in memory.
    pub fn compile(module: &CompiledModule) -> Result<Self, String> {
        let isa = build_host_isa(cfg!(target_arch = "x86_64"))?;
        let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        builder.symbol_lookup_fn(Box::new(lookup_runtime_symbol));
        let mut jit = JITModule::new(builder);
        let compiled = compile_to_cranelift_module(module, &mut jit)?;
        jit.finalize_definitions().map_err(|e| e.to_string())?;

        let compiled_count = compiled.has_native.iter().filter(|&&b| b).count();
        let entry_ptr = compiled.fn_ids[0].map(|fid| jit.get_finalized_function(fid));
        let native_fns: Vec<NativeFnEntry> =
            plan_native_fns(module, &compiled.fn_ids, &compiled.has_native)
                .into_iter()
                .map(|plan| match plan.direct {
                    Some((fid, stack_bytes)) => NativeFnEntry {
                        ptr: jit.get_finalized_function(fid),
                        arity: plan.arity,
                        has_upvalues: u8::from(plan.has_upvalues),
                        stack_bytes,
                    },
                    None => NativeFnEntry {
                        ptr: std::ptr::null(),
                        arity: plan.arity,
                        has_upvalues: u8::from(plan.has_upvalues),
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
    ///
    /// VM fallback honors [`Heap::with_limits`]. If the entry is native and
    /// the heap has limits, this returns `UnsupportedExecutionLimits` before
    /// the first instruction. An existing termination or cancellation takes
    /// precedence. Use [`Vm::run`] to execute that module with limits.
    pub fn execute(&self, vm: &mut Vm, heap: &mut Heap) -> JsResult<JsValue> {
        // SAFETY: `compile` generated the code for the module of `vm` and for
        // the host, and `self` keeps the code alive.
        unsafe { execute_native(self.entry_ptr, &self.native_fns, vm, heap) }
    }
}

/// Convenience helper compiling and executing JS source via Cranelift AOT.
pub fn eval_aot_source(source: &str, filename: &str) -> JsResult<(JsValue, Heap)> {
    let module =
        compile_source(source, filename).map_err(|e| JsError::syntax_error(e.to_string()))?;
    let engine = AotEngine::compile(&module).map_err(JsError::error)?;
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    let val = engine.execute(&mut vm, &mut heap)?;
    Ok((val, heap))
}
