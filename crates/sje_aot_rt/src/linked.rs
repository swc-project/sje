//! Execution of native code, either from the in-memory JIT engine or from a
//! native object file that was linked into the program.

use sje_compiler::decode_module;
use sje_runtime::{ExecutionLimits, Heap, JsError, JsResult};
use sje_value::JsValue;
use sje_vm::{Vm, VmIc};

use crate::{
    AotContext, EXCEPTION_SENTINEL, Method1Mru, NativeCalleeMru, NativeFnEntry, ObjectLitShapeMru,
    PureCtorMruCache, RUNTIME_SYMBOLS,
};

/// Name of the [`LinkedModule`] data symbol that a native object file defines.
pub const LINKED_MODULE_SYMBOL: &str = "sje_aot_module";

/// Version of the interface between generated native code and this crate.
///
/// A native object file stores the version that its compiler used in
/// [`LinkedModule::abi_version`], and [`run_linked_module`] rejects an object
/// file with a different version. The value changes when the helper symbols or
/// the layouts of the shared structures change. Increase `REVISION` for other
/// changes to the calling convention or to the meaning of a helper.
pub const AOT_ABI_VERSION: u64 = {
    const REVISION: &[u8] = b"sje-aot-abi-2";

    let mut hash = fnv1a(0xcbf2_9ce4_8422_2325, REVISION);
    let mut i = 0;
    while i < RUNTIME_SYMBOLS.len() {
        hash = fnv1a(hash, RUNTIME_SYMBOLS[i].0.as_bytes());
        hash = fnv1a(hash, b";");
        i += 1;
    }
    let sizes = [
        core::mem::size_of::<usize>() as u64,
        core::mem::size_of::<AotContext>() as u64,
        core::mem::size_of::<NativeFnEntry>() as u64,
        core::mem::size_of::<LinkedModule>() as u64,
    ];
    let mut i = 0;
    while i < sizes.len() {
        hash = fnv1a(hash, &sizes[i].to_le_bytes());
        i += 1;
    }
    hash
};

const fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

/// Descriptor of a module in a native object file.
///
/// The compiler writes this structure as the read-only data symbol
/// [`LINKED_MODULE_SYMBOL`]. The pointers refer to other data and functions in
/// the same object file, and the linker resolves them.
#[repr(C)]
pub struct LinkedModule {
    /// [`AOT_ABI_VERSION`] of the compiler that wrote the object file.
    pub abi_version: u64,
    /// Start of the `.sjec` bytecode of the module.
    pub bytecode_ptr: *const u8,
    /// Length of the bytecode in bytes.
    pub bytecode_len: usize,
    /// Start of the native function table, one entry for each function of
    /// the module, indexed by function prototype ID.
    pub native_fns_ptr: *const NativeFnEntry,
    /// Number of entries in the native function table.
    pub native_fns_len: usize,
    /// Native code of the entry function, or null when the VM must run it.
    pub entry: *const u8,
    /// Start of the UTF-8 path of the script, which resolves its relative
    /// dynamic imports. Null when the module has no path.
    pub referrer_ptr: *const u8,
    /// Length of the script path in bytes.
    pub referrer_len: usize,
}

// SAFETY: A `LinkedModule` is immutable data that refers only to immutable
// data and code.
unsafe impl Sync for LinkedModule {}

/// Decodes and runs a module that was linked into the program.
///
/// Returns the completion value of the script and the heap that holds it.
///
/// # Safety
///
/// `module` must be a descriptor that `sje_aot` wrote. Its pointers must refer
/// to the bytecode, the native function table, and the native code of the same
/// object file, and that code must be for the current target.
pub unsafe fn run_linked_module(module: &LinkedModule) -> JsResult<(JsValue, Heap)> {
    // SAFETY: Both entry points require the same descriptor and target.
    unsafe { run_linked_module_with_limits(module, ExecutionLimits::default()) }
}

/// Runs a linked module with the host's execution limits.
///
/// A module with a VM entry runs with all configured limits. If the module
/// has a native entry and any limit is set, this returns a runtime error of
/// kind `UnsupportedExecutionLimits` before executing the script. The default
/// limits preserve native execution. Cancellation or termination during
/// preparation takes precedence. Decoding is outside the VM budgets.
///
/// # Safety
///
/// The bytecode, the native function table, and the script path must be valid
/// for their declared lengths throughout the call. They and any native entry must come from
/// the same module that `sje_aot` compiled for this target. All generated code
/// must remain valid until the call returns.
pub unsafe fn run_linked_module_with_limits(
    module: &LinkedModule,
    limits: ExecutionLimits,
) -> JsResult<(JsValue, Heap)> {
    let mut heap = Heap::with_limits(limits);
    // SAFETY: The caller upholds the requirements of this function.
    let value = unsafe { run_linked_module_in_heap(module, &mut heap)? };
    Ok((value, heap))
}

/// Runs a linked module in a heap that the caller created.
///
/// This behaves like [`run_linked_module_with_limits`] with the limits of
/// `heap`. The caller keeps the heap when the script throws, so it can format
/// the thrown value, for example with [`Heap::format_uncaught`].
///
/// # Safety
///
/// The requirements of [`run_linked_module_with_limits`] apply.
pub unsafe fn run_linked_module_in_heap(
    module: &LinkedModule,
    heap: &mut Heap,
) -> JsResult<JsValue> {
    if module.abi_version != AOT_ABI_VERSION {
        return Err(JsError::error(
            "the native code was compiled for a different version of the SJE runtime",
        ));
    }
    // SAFETY: The caller guarantees that the pointers and lengths describe
    // data of the object file.
    let (bytecode, native_fns, referrer) = unsafe {
        (
            slice_or_empty(module.bytecode_ptr, module.bytecode_len),
            slice_or_empty(module.native_fns_ptr, module.native_fns_len),
            slice_or_empty(module.referrer_ptr, module.referrer_len),
        )
    };
    let compiled = decode_module(bytecode).map_err(JsError::error)?;
    if native_fns.len() != compiled.functions.len() {
        return Err(JsError::error(
            "the native function table does not match the bytecode",
        ));
    }
    let entry = (!module.entry.is_null()).then_some(module.entry);
    heap.track_rejections();
    let mut vm = Vm::new(compiled, heap);
    if !referrer.is_empty() {
        let referrer = core::str::from_utf8(referrer)
            .map_err(|_| JsError::error("the script path of the native code is not UTF-8"))?;
        vm.set_script_referrer(referrer);
    }
    // SAFETY: The caller guarantees that the code is native code that
    // `sje_aot` generated for this module and target.
    unsafe { execute_native(entry, native_fns, &mut vm, heap) }
}

unsafe fn slice_or_empty<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: The caller guarantees that `ptr` points to `len` elements.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// Runs the entry function of the module of `vm` with native code, and runs
/// the module in the VM when `entry` is `None`.
///
/// After the entry function returns, this function drains the pending
/// microtasks. VM fallback uses the limits on `heap`. A native entry with
/// limits returns `UnsupportedExecutionLimits` before any generated code runs.
/// An existing termination or cancellation takes precedence.
///
/// # Safety
///
/// `entry` and the non-null pointers of `native_fns` must be native code that
/// `sje_aot` generated for the module of `vm` and for the current target.
/// `native_fns` must have one entry for each function of that module.
pub unsafe fn execute_native(
    entry: Option<*const u8>,
    native_fns: &[NativeFnEntry],
    vm: &mut Vm,
    heap: &mut Heap,
) -> JsResult<JsValue> {
    let Some(entry) = entry else {
        return vm.run(heap);
    };

    // Native loops and direct calls can run without entering a runtime helper.
    // Guard both JIT and linked code here, before the first native instruction.
    if heap.has_execution_limits() {
        heap.check_execution()?;
        return Err(JsError::runtime(
            "UnsupportedExecutionLimits",
            "Native code cannot enforce execution limits. Run the module in the VM.",
        ));
    }

    vm.init_pure_ctors(heap.well_known.proto_key);

    let ics_ptrs_vec = vm.ic_table_ptrs();
    // Each inner `Vec<VmIc>` for compiled `proto_id < native_fns.len()` has a
    // fixed length and is never reallocated even when `Vm::append_module` grows
    // the outer `vm_ics` vector.
    let vm_ics_ptrs_vec: Vec<*const VmIc> = (0..vm.prepared().module().functions.len())
        .map(|i| vm.vm_ics_mut(i).as_mut_ptr().cast_const())
        .collect();
    let consts_ptr = vm.prepared().consts().as_ptr() as *const u64;
    let str_ids_ptr = vm.prepared().str_ids().as_ptr() as *const u32;
    let global_cache_ptr = vm.prepared().global_cache().as_ptr();
    let fast_arrays_ptr = heap.fast_arrays.as_ptr();
    let fast_objects_ptr = heap.fast_objects.as_ptr();
    let global_this = JsValue::from_obj_id(heap.global_obj).raw_bits();
    let native_roots_head = heap.native_roots_head();
    let heap_ptr = heap as *mut Heap;
    let alloc_since_gc_ptr = unsafe { &raw const (*heap_ptr).alloc_since_gc };
    let gc_threshold_ptr = unsafe { &raw const (*heap_ptr).gc_threshold };
    let globals_version_ptr = unsafe { &raw const (*heap_ptr).globals_version };
    let proto_set_version_ptr = unsafe { &raw const (*heap_ptr).proto_set_version };
    let for_in_initial_state_ptr =
        unsafe { (&raw const (*heap_ptr).for_in_initial_state).cast::<u64>() };
    let upvalues_ptr = unsafe { (*heap_ptr).upvalues.as_mut_ptr() as *mut u64 };

    let mut ctx = AotContext {
        heap: heap_ptr,
        vm: vm as *mut Vm,
        consts_ptr,
        str_ids_ptr,
        fast_arrays_ptr,
        fast_objects_ptr,
        ics_ptrs: ics_ptrs_vec.as_ptr(),
        native_roots_head,
        alloc_since_gc_ptr,
        gc_threshold_ptr,
        upvalues_ptr,
        last_error: None,
        native_fns_ptr: native_fns.as_ptr(),
        native_fns_len: native_fns.len(),
        native_stack_bytes: 0,
        global_cache_ptr,
        globals_version_ptr,
        known_guard_ptr: vm.prepared().known_guard_ptr(),
        proto_set_version_ptr,
        for_in_initial_state_ptr,
        pure_ctor_mru: PureCtorMruCache::EMPTY,
        vm_ics_ptrs: vm_ics_ptrs_vec.as_ptr(),
        mru_call: NativeCalleeMru::EMPTY,
        mru_method: NativeCalleeMru::EMPTY,
        obj_lit_mru: ObjectLitShapeMru::EMPTY,
        method1_mru: Method1Mru::EMPTY,
    };

    // SAFETY: The caller guarantees that `entry` is the native entry function
    // of the module, which has this signature.
    let entry_fn: extern "C" fn(*mut AotContext, u64) -> u64 =
        unsafe { std::mem::transmute(entry) };
    vm.enter_native_host();
    let raw = entry_fn(&mut ctx as *mut AotContext, global_this);
    vm.leave_native_host();
    if raw == EXCEPTION_SENTINEL {
        Err(ctx
            .last_error
            .unwrap_or_else(|| JsError::error("Unknown native exception")))
    } else {
        let value = JsValue::from_raw_bits(raw);
        if heap.has_pending_microtask_work() {
            let mark = heap.push_gc_root(value);
            let drained = heap.drain_microtasks(vm);
            heap.truncate_gc_roots(mark);
            drained?;
        }
        Ok(value)
    }
}
