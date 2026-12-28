//! Runtime helpers that SJE native code calls.
//!
//! Native code that `sje_aot` generates calls the `sje_rt_*` functions of this
//! crate by symbol name. The functions have unmangled C ABI symbols, so a
//! native object file can link against this crate. The crate does not depend
//! on Cranelift.

mod linked;

use std::slice;

use sje_compiler::{FN_NAME_PREFIX_GET, FN_NAME_PREFIX_SET};
use sje_runtime::{
    FastArrayView, FastObjectView, FnNameSlot, Heap, IC_UNINITIALIZED, JsClosure, JsError,
    JsInvoker, JsResult, NativeRootFrame, PropKey, ShapeIc,
};
use sje_value::{FuncId, JsValue, ObjId, StrId};
use sje_vm::{GlobalCacheEntry, NO_PURE_CTOR, Vm, VmIc, class_constructor_call_error};

pub use crate::linked::{
    AOT_ABI_VERSION, LINKED_MODULE_SYMBOL, LinkedModule, execute_native, run_linked_module,
    run_linked_module_in_heap, run_linked_module_with_limits,
};

/// Maximum fixed parameter count for direct-register native ABI.
pub const MAX_DIRECT_ARITY: u16 = 4;

/// Sentinel returned by native code and helpers to signal a pending exception
/// stored in [`AotContext::last_error`].
pub const EXCEPTION_SENTINEL: u64 = JsValue::EMPTY.raw_bits();

/// Sentinel returned by `sje_rt_array_push_one` when the fast path cannot
/// handle the push and the caller must spill GC roots and fall back to
/// `sje_rt_call_method_1`.
///
/// A successful push returns `box_usize(len)` with `len >= 1`, which is either
/// an `INT_TAG`-tagged `i32 >= 1` or an IEEE-754 `f64 >= 2^31`, never `0u64`.
pub const ARRAY_PUSH_MISS_SENTINEL: u64 = 0;

/// Maximum conservative native stack bytes allowed for helper-dispatched calls
/// before falling back to [`Vm`] so deep or wide-frame JavaScript recursion
/// uses the VM's heap-backed stack without exhausting the host thread stack.
pub const MAX_NATIVE_STACK_BYTES: u32 = 256 * 1024;

/// Maximum unpolled allocation-capable instructions allowed across a loop-free
/// helper-dispatched function and its direct native `CallKnown` callees.
/// Functions that contain loops or exceed this bound retain [`Vm`] dispatch so
/// GC thresholds are polled continuously during execution.
pub const MAX_HELPER_UNPOLLED_ALLOC_OPS: u32 = 64;

const _: () = {
    assert!(MAX_DIRECT_ARITY == 4);
};

/// Compiled native entry point, declared fixed parameter count, entry flags,
/// and conservative maximum native stack bytes required by the function and any
/// direct native `CallKnown` chain reachable from it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeFnEntry {
    pub ptr: *const u8,
    pub arity: u16,
    /// Bit flags describing the native entry:
    /// - bit 0 ([`Self::HAS_UPVALUES_FLAG`]): the compiled function captures
    ///   upvalues and takes a trailing `*const u32` pointer to the closure's
    ///   upvalue ID table.
    /// - bit 1 ([`Self::NATIVE_LEAF_FLAG`]): the compiled function never
    ///   re-enters any compiled native function directly or through runtime
    ///   dispatch helpers.
    pub has_upvalues: u8,
    pub stack_bytes: u32,
}

impl NativeFnEntry {
    /// Bit 0 of [`Self::has_upvalues`]: function captures upvalues and expects
    /// a trailing `*const u32` upvalue ID table pointer.
    pub const HAS_UPVALUES_FLAG: u8 = 1 << 0;

    /// Bit 1 of [`Self::has_upvalues`]: function is a native-stack leaf that
    /// cannot re-enter compiled native code directly or via runtime helpers.
    pub const NATIVE_LEAF_FLAG: u8 = 1 << 1;

    /// Returns `true` when the compiled function captures upvalues.
    #[inline(always)]
    pub const fn has_upvalues(self) -> bool {
        (self.has_upvalues & Self::HAS_UPVALUES_FLAG) != 0
    }

    /// Returns `true` when the compiled function is a native-stack leaf.
    #[inline(always)]
    pub const fn is_native_leaf(self) -> bool {
        (self.has_upvalues & Self::NATIVE_LEAF_FLAG) != 0
    }
}

const _: () = {
    let ptr = core::mem::size_of::<usize>();
    assert!(core::mem::size_of::<NativeFnEntry>() == ptr + 8);
    assert!(core::mem::offset_of!(NativeFnEntry, ptr) == 0);
    assert!(core::mem::offset_of!(NativeFnEntry, arity) == ptr);
    assert!(core::mem::offset_of!(NativeFnEntry, has_upvalues) == ptr + 2);
    assert!(core::mem::offset_of!(NativeFnEntry, stack_bytes) == ptr + 4);
};

#[repr(C)]
struct SingleNativeRoot {
    header: NativeRootFrame,
    value: u64,
}

#[repr(C)]
struct PairNativeRoot {
    header: NativeRootFrame,
    values: [u64; 2],
}

const _: () = {
    assert!(
        core::mem::offset_of!(SingleNativeRoot, value) == core::mem::size_of::<NativeRootFrame>()
    );
    assert!(
        core::mem::offset_of!(PairNativeRoot, values) == core::mem::size_of::<NativeRootFrame>()
    );
};

struct NativeRootGuard {
    head: *mut *const NativeRootFrame,
    prev: *const NativeRootFrame,
}

impl Drop for NativeRootGuard {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe {
            *self.head = self.prev;
        }
    }
}

#[inline(always)]
unsafe fn with_native_root<R>(ctx: *mut AotContext, val: JsValue, f: impl FnOnce() -> R) -> R {
    let head = unsafe { (*ctx).native_roots_head };
    let prev = unsafe { *head };
    let root = SingleNativeRoot {
        header: NativeRootFrame { prev, len: 1 },
        value: val.raw_bits(),
    };
    unsafe {
        *head = (&raw const root).cast::<NativeRootFrame>();
    }
    let _guard = NativeRootGuard { head, prev };
    f()
}

/// Stack-passed `(data, cap)` pair updated in place by `sje_rt_local_buf_grow`
/// for unboxed `i32` + local dense-array twins.
#[repr(C)]
pub struct LocalBufState {
    pub data: *mut u8,
    pub cap: usize,
}

const _: () = {
    assert!(core::mem::offset_of!(LocalBufState, data) == 0);
    assert!(core::mem::offset_of!(LocalBufState, cap) == core::mem::size_of::<usize>());
    assert!(core::mem::size_of::<LocalBufState>() == 2 * core::mem::size_of::<usize>());
};

/// 1-entry MRU cache for pure field-initializer constructors.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PureCtorMruCache {
    pub gc_epoch: usize,
    pub proto_set_version: u64,
    pub fid: u32,
    pub expected_proto: ObjId,
    pub final_shape_id: u32,
    pub field_count: u8,
    pub all_identity_args: bool,
}

impl PureCtorMruCache {
    pub const EMPTY: Self = Self {
        gc_epoch: 0,
        proto_set_version: 0,
        fid: u32::MAX,
        expected_proto: ObjId(u32::MAX),
        final_shape_id: 0,
        field_count: 0,
        all_identity_args: false,
    };
}

/// 1-entry MRU cache for a validated native closure callee (`bound_this.is_none()`,
/// `module_exports.is_none()`, `upvalues.len() <= 4`).
///
/// Keyed by `(gc_epoch, fid)`: `FuncId` slots are recycled only during GC sweep
/// (which increments `Heap::gc_collections`), and `JsClosure::{proto_id,
/// bound_this, module_exports, upvalues}` are immutable for a closure's
/// lifetime.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NativeCalleeMru {
    pub(crate) gc_epoch: usize,
    pub(crate) fid: u32,
    pub(crate) upval_len: u8,
    pub(crate) entry: NativeFnEntry,
    pub(crate) upvals: [u32; 4],
}

impl NativeCalleeMru {
    pub(crate) const EMPTY: Self = Self {
        gc_epoch: usize::MAX,
        fid: u32::MAX,
        upval_len: 0,
        entry: NativeFnEntry {
            ptr: std::ptr::null(),
            arity: 0,
            has_upvalues: 0,
            stack_bytes: 0,
        },
        upvals: [0; 4],
    };

    #[inline(always)]
    fn matches(&self, fid: FuncId, gc_epoch: usize) -> bool {
        self.fid == fid.0 && self.gc_epoch == gc_epoch
    }

    #[inline(always)]
    fn store(&mut self, gc_epoch: usize, fid: FuncId, entry: NativeFnEntry, cl: &JsClosure) {
        if cl.upvalues.len() <= 4 {
            let mut upvals = [0u32; 4];
            for (dst, &uid) in upvals.iter_mut().zip(cl.upvalues.iter()) {
                *dst = uid.0;
            }
            *self = Self {
                gc_epoch,
                fid: fid.0,
                upval_len: cl.upvalues.len() as u8,
                entry,
                upvals,
            };
        }
    }
}

/// 1-entry MRU cache mapping `(len, k01, k23)` string-table indices to a
/// resolved hidden-class `shape_id` for `sje_rt_new_object_lit_1..4`.
///
/// Sound for the lifetime of an [`AotContext`]: `Vm::prepared().str_ids()` is
/// strictly append-only (interned `StrId`s at existing indices never change)
/// and `Heap::shapes` is a monotonic arena of immutable shapes.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ObjectLitShapeMru {
    pub(crate) k01: u64,
    pub(crate) k23: u64,
    pub(crate) shape_id: u32,
    /// Number of keys (`1..=4`), or `0` when empty.
    pub(crate) len: u8,
}

impl ObjectLitShapeMru {
    pub(crate) const EMPTY: Self = Self {
        k01: 0,
        k23: 0,
        shape_id: 0,
        len: 0,
    };
}

/// 1-entry MRU direct-method cache for monomorphic 1-argument prototype-chain
/// method calls in `sje_rt_call_method_1`.
///
/// Populated only when a `VmIc::ProtoRead` hits a validated upvalue-free,
/// `arity == 1` native method (`bound_this.is_none()`,
/// `module_exports.is_none()`). Valid while `packed_ic`, `gc_epoch`,
/// `proto_set_version`, receiver shape/prototype/fast-shape state, prototype
/// shape/slot-backed state, and the prototype slot value all match.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Method1Mru {
    pub(crate) packed_ic: u64,
    pub(crate) gc_epoch: usize,
    pub(crate) proto_set_version: u64,
    pub(crate) expected_method_bits: u64,
    pub(crate) fn_ptr: *const u8,
    pub(crate) recv_shape: u32,
    pub(crate) proto_oid: ObjId,
    pub(crate) proto_shape: u32,
    pub(crate) proto_slot: u32,
    pub(crate) stack_bytes: u32,
}

impl Method1Mru {
    pub(crate) const EMPTY: Self = Self {
        packed_ic: u64::MAX,
        gc_epoch: usize::MAX,
        proto_set_version: 0,
        expected_method_bits: 0,
        fn_ptr: std::ptr::null(),
        recv_shape: u32::MAX,
        proto_oid: ObjId(u32::MAX),
        proto_shape: u32::MAX,
        proto_slot: 0,
        stack_bytes: 0,
    };
}

/// Execution context passed as the first argument to every Cranelift-compiled function.
///
/// Field layout is fixed (`#[repr(C)]`) because Cranelift-generated code loads
/// `consts_ptr`, `fast_arrays_ptr`, `fast_objects_ptr`, `ics_ptrs`,
/// `native_roots_head`, `alloc_since_gc_ptr`, `gc_threshold_ptr`, and
/// `upvalues_ptr` directly at constant byte offsets from `ctx`.
#[repr(C)]
pub struct AotContext {
    /// Offset 0 * ptr_bytes
    pub heap: *mut Heap,
    /// Offset 1 * ptr_bytes
    pub vm: *mut Vm,
    /// Offset 2 * ptr_bytes
    pub consts_ptr: *const u64,
    /// Offset 3 * ptr_bytes
    pub str_ids_ptr: *const u32,
    /// Offset 4 * ptr_bytes
    pub fast_arrays_ptr: *const FastArrayView,
    /// Offset 5 * ptr_bytes
    pub fast_objects_ptr: *const FastObjectView,
    /// Offset 6 * ptr_bytes
    pub ics_ptrs: *const *mut ShapeIc,
    /// Offset 7 * ptr_bytes: head of the heap's native GC root frame list.
    pub native_roots_head: *mut *const NativeRootFrame,
    /// Offset 8 * ptr_bytes: pointer to `Heap::alloc_since_gc`.
    pub alloc_since_gc_ptr: *const usize,
    /// Offset 9 * ptr_bytes: pointer to `Heap::gc_threshold`.
    pub gc_threshold_ptr: *const usize,
    /// Offset 10 * ptr_bytes: base pointer to `Heap::upvalues` (`UpvalueCell` = `u64`).
    pub upvalues_ptr: *mut u64,
    pub last_error: Option<JsError>,
    pub native_fns_ptr: *const NativeFnEntry,
    pub native_fns_len: usize,
    pub native_stack_bytes: u32,
    pub global_cache_ptr: *const GlobalCacheEntry,
    pub globals_version_ptr: *const u64,
    /// Base pointer to `PreparedModule::known_guard`: for each function, the
    /// `globals_version` at which the global binding of its name last held the function.
    pub known_guard_ptr: *const u64,
    /// Pointer to `Heap::proto_set_version`, which the inline fast path of
    /// `ForInHas` reads.
    pub proto_set_version_ptr: *const u64,
    /// Pointer to `Heap::for_in_initial_state`, which `ForInHas` reads at the first
    /// key of a loop.
    pub for_in_initial_state_ptr: *const u64,
    pub pure_ctor_mru: PureCtorMruCache,
    /// Base pointers to each compiled function's fixed-size [`VmIc`] table.
    /// Stable across `Vm::append_module` for all compiled `proto_id < native_fns_len`.
    pub(crate) vm_ics_ptrs: *const *const VmIc,
    /// 1-entry MRU native-callee cache for `sje_rt_call_0` and `sje_rt_call`.
    pub(crate) mru_call: NativeCalleeMru,
    /// 1-entry MRU native-callee cache for `sje_rt_call_method_1` and `sje_rt_call_method`.
    pub(crate) mru_method: NativeCalleeMru,
    /// 1-entry MRU hidden-class shape cache for `sje_rt_new_object_lit_1..4`.
    pub(crate) obj_lit_mru: ObjectLitShapeMru,
    /// 1-entry MRU direct-method cache for monomorphic 1-argument prototype-chain
    /// method calls in `sje_rt_call_method_1`.
    pub(crate) method1_mru: Method1Mru,
}

impl AotContext {
    #[inline(always)]
    unsafe fn heap(&mut self) -> &mut Heap {
        unsafe { &mut *self.heap }
    }

    #[inline(always)]
    unsafe fn vm(&mut self) -> &mut Vm {
        unsafe { &mut *self.vm }
    }

    /// Synchronizes cached slab and prepared-module base pointers after any
    /// operation that may grow `Heap::fast_arrays`, `Heap::fast_objects`,
    /// `Heap::upvalues`, or `Vm::prepared` (for example via `eval` or `Function`).
    #[inline(always)]
    pub(crate) unsafe fn refresh_views(&mut self) {
        let heap = unsafe { &mut *self.heap };
        let vm = unsafe { &*self.vm };
        self.consts_ptr = vm.prepared().consts().as_ptr() as *const u64;
        self.str_ids_ptr = vm.prepared().str_ids().as_ptr() as *const u32;
        self.fast_arrays_ptr = heap.fast_arrays.as_ptr();
        self.fast_objects_ptr = heap.fast_objects.as_ptr();
        self.upvalues_ptr = heap.upvalues.as_mut_ptr() as *mut u64;
        self.global_cache_ptr = vm.prepared().global_cache().as_ptr();
        self.known_guard_ptr = vm.prepared().known_guard_ptr();
    }

    #[inline(always)]
    fn finish(&mut self, res: JsResult<JsValue>) -> u64 {
        match res {
            Ok(v) => v.raw_bits(),
            Err(e) => {
                self.last_error = Some(e);
                EXCEPTION_SENTINEL
            }
        }
    }
}

macro_rules! define_runtime_symbols {
    ($($name:ident),* $(,)?) => {
        const RUNTIME_SYMBOLS: &[(&str, *const u8)] = &[
            $((stringify!($name), $name as *const u8),)*
        ];

        /// Lists all runtime helper `(symbol_name, fn_ptr)` pairs.
        pub fn runtime_symbols() -> &'static [(&'static str, *const u8)] {
            RUNTIME_SYMBOLS
        }

        /// Resolves a runtime helper symbol pointer by name without heap allocation.
        pub fn lookup_runtime_symbol(name: &str) -> Option<*const u8> {
            match name {
                $(stringify!($name) => Some($name as *const u8),)*
                _ => None,
            }
        }
    };
}

define_runtime_symbols!(
    sje_rt_add,
    sje_rt_add_str,
    sje_rt_sub,
    sje_rt_mul,
    sje_rt_div,
    sje_rt_rem,
    sje_rt_pow,
    sje_rt_neg,
    sje_rt_bit_not,
    sje_rt_bit_and,
    sje_rt_bit_or,
    sje_rt_bit_xor,
    sje_rt_shl,
    sje_rt_shr,
    sje_rt_ushr,
    sje_rt_inc,
    sje_rt_dec,
    sje_rt_to_number,
    sje_rt_to_numeric,
    sje_rt_to_string,
    sje_rt_to_boolean,
    sje_rt_typeof,
    sje_rt_strict_eq,
    sje_rt_eq,
    sje_rt_lt,
    sje_rt_le,
    sje_rt_gt,
    sje_rt_ge,
    sje_rt_in,
    sje_rt_instanceof,
    sje_rt_get_global,
    sje_rt_set_global,
    sje_rt_init_global,
    sje_rt_new_object,
    sje_rt_new_object_lit_1,
    sje_rt_new_object_lit_2,
    sje_rt_new_object_lit_3,
    sje_rt_new_object_lit_4,
    sje_rt_new_array,
    sje_rt_array_push,
    sje_rt_array_push_one,
    sje_rt_local_buf_grow,
    sje_rt_local_buf_fill,
    sje_rt_local_buf_free,
    sje_rt_array_push_intact,
    sje_rt_array_spread,
    sje_rt_object_spread,
    sje_rt_get_prop,
    sje_rt_set_prop,
    sje_rt_get_elem,
    sje_rt_set_elem,
    sje_rt_define_own_prop,
    sje_rt_define_data_prop,
    sje_rt_delete_elem,
    sje_rt_object_keys,
    sje_rt_for_in_has,
    sje_rt_set_proto,
    sje_rt_define_accessor,
    sje_rt_to_prop_key,
    sje_rt_to_elem_key,
    sje_rt_set_function_name,
    sje_rt_make_closure,
    sje_rt_call,
    sje_rt_call_0,
    sje_rt_call_method,
    sje_rt_call_method_1,
    sje_rt_call_known,
    sje_rt_call_known_by_name,
    sje_rt_known_bound,
    sje_rt_call_spread,
    sje_rt_construct_spread,
    sje_rt_construct,
    sje_rt_construct_1,
    sje_rt_construct_2,
    sje_rt_throw,
    sje_rt_gc_safepoint,
    sje_rt_direct_eval,
    sje_rt_coerce_this,
    sje_rt_declare_globals,
);

#[inline(always)]
fn v(bits: u64) -> JsValue {
    JsValue::from_raw_bits(bits)
}

#[inline(always)]
fn box_usize(len: usize) -> u64 {
    if len <= i32::MAX as usize {
        JsValue::from_i32(len as i32).raw_bits()
    } else {
        JsValue::from_f64(len as f64).raw_bits()
    }
}

/// Zero-copy slice view over stack-passed `u64` argument slots.
/// Safety: `JsValue` is `#[repr(transparent)]` over `u64`.
#[inline(always)]
unsafe fn args_slice<'a>(args_ptr: *const u64, argc: u32) -> &'a [JsValue] {
    if argc == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(args_ptr as *const JsValue, argc as usize) }
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_add_slow(ctx: *mut AotContext, va: JsValue, vb: JsValue) -> u64 {
    unsafe {
        let res = if va.is_object_like() || vb.is_object_like() {
            let head = (*ctx).native_roots_head;
            let prev = *head;
            let root = PairNativeRoot {
                header: NativeRootFrame { prev, len: 2 },
                values: [va.raw_bits(), vb.raw_bits()],
            };
            *head = (&raw const root).cast::<NativeRootFrame>();
            let _guard = NativeRootGuard { head, prev };
            let heap = (*ctx).heap();
            let vm = (*ctx).vm();
            let res = heap.add_checked(vm, va, vb);
            (*ctx).refresh_views();
            res
        } else {
            let heap = (*ctx).heap();
            let vm = (*ctx).vm();
            heap.add_checked(vm, va, vb)
        };
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_add(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if va.is_number() && vb.is_number() {
        return va.add_numbers(vb).raw_bits();
    }
    unsafe {
        if let Some(res) = (*ctx).heap().add_str_fast_no_limits(va, vb) {
            return res.raw_bits();
        }
        sje_rt_add_slow(ctx, va, vb)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_add_str(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    unsafe {
        if let Some(sa_id) = va.as_str_id() {
            let heap = (*ctx).heap();
            if let Some(n) = vb.as_i32() {
                if let Some(id) = heap.alloc_concat_str_i32_no_limits(sa_id, n) {
                    return JsValue::from_str_id(id).raw_bits();
                }
            } else if let Some(sb_id) = vb.as_str_id()
                && let Some(id) = heap.concat_str_str_no_limits(sa_id, sb_id)
            {
                return JsValue::from_str_id(id).raw_bits();
            }
        }
        sje_rt_add_slow(ctx, va, vb)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_sub(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if va.is_number() && vb.is_number() {
        return va.sub_numbers(vb).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.sub_checked(vm, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_mul(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if va.is_number() && vb.is_number() {
        return va.mul_numbers(vb).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.mul_checked(vm, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_div(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.as_number(), vb.as_number()) {
        return JsValue::from_number(na / nb).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.div_checked(vm, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_rem(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.as_number(), vb.as_number()) {
        return JsValue::from_number(na % nb).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.rem_checked(vm, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_pow(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.as_number(), vb.as_number()) {
        let r = if nb.is_nan() || (na.abs() == 1.0 && nb.is_infinite()) {
            f64::NAN
        } else {
            na.powf(nb)
        };
        return JsValue::from_number(r).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.pow_checked(vm, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_neg(ctx: *mut AotContext, a: u64) -> u64 {
    let va = v(a);
    if let Some(n) = va.as_number() {
        return JsValue::from_number(-n).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.neg_checked(vm, va);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_bit_not(ctx: *mut AotContext, a: u64) -> u64 {
    let va = v(a);
    if let Some(n) = va.to_number_fast() {
        return JsValue::from_i32(!sje_value::to_int32(n)).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.bit_not_checked(vm, va);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_bit_and(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.to_number_fast(), vb.to_number_fast()) {
        return JsValue::from_i32(sje_value::to_int32(na) & sje_value::to_int32(nb)).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.bit_op_checked(vm, 0, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_bit_or(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.to_number_fast(), vb.to_number_fast()) {
        return JsValue::from_i32(sje_value::to_int32(na) | sje_value::to_int32(nb)).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.bit_op_checked(vm, 1, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_bit_xor(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.to_number_fast(), vb.to_number_fast()) {
        return JsValue::from_i32(sje_value::to_int32(na) ^ sje_value::to_int32(nb)).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.bit_op_checked(vm, 2, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_shl(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.to_number_fast(), vb.to_number_fast()) {
        return JsValue::from_i32(
            sje_value::to_int32(na).wrapping_shl(sje_value::to_uint32(nb) & 0x1f),
        )
        .raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.bit_op_checked(vm, 3, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_shr(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.to_number_fast(), vb.to_number_fast()) {
        return JsValue::from_i32(
            sje_value::to_int32(na).wrapping_shr(sje_value::to_uint32(nb) & 0x1f),
        )
        .raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.bit_op_checked(vm, 4, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_ushr(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if let (Some(na), Some(nb)) = (va.to_number_fast(), vb.to_number_fast()) {
        let r = sje_value::to_uint32(na).wrapping_shr(sje_value::to_uint32(nb) & 0x1f);
        return JsValue::from_number(r as f64).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.bit_op_checked(vm, 5, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_inc(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.inc_checked(vm, v(a));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_dec(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.dec_checked(vm, v(a));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_to_number(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let val = v(a);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.to_number_checked(vm, val).map(JsValue::from_number);
        if val.is_object_like() {
            (*ctx).refresh_views();
        }
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_to_numeric(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let val = v(a);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.to_numeric(vm, val);
        if val.is_object_like() {
            (*ctx).refresh_views();
        }
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_to_string(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let val = v(a);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.to_string_checked(vm, val).map(JsValue::from_str_id);
        if val.is_object_like() {
            (*ctx).refresh_views();
        }
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_to_boolean(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe { (*ctx).heap().to_boolean(v(a)) as u64 }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_typeof(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let val = v(a);
        let tag = if heap.is_callable_val(val) {
            "function"
        } else {
            val.typeof_str()
        };
        JsValue::from_str_id(heap.intern(tag)).raw_bits()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_strict_eq(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    unsafe { (*ctx).heap().strict_eq(v(a), v(b)) as u64 }
}

/// Evaluates `==` when exactly one operand is an object, which calls
/// `ToPrimitive`, with both operands rooted. Returns `0` or `1`, or
/// [`EXCEPTION_SENTINEL`] when the conversion throws.
#[cold]
#[inline(never)]
unsafe fn sje_rt_loose_eq_slow(ctx: *mut AotContext, va: JsValue, vb: JsValue) -> u64 {
    unsafe {
        let head = (*ctx).native_roots_head;
        let prev = *head;
        let root = PairNativeRoot {
            header: NativeRootFrame { prev, len: 2 },
            values: [va.raw_bits(), vb.raw_bits()],
        };
        *head = (&raw const root).cast::<NativeRootFrame>();
        let _guard = NativeRootGuard { head, prev };
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.loose_eq_invoker(vm, va, vb);
        (*ctx).refresh_views();
        match res {
            Ok(b) => b as u64,
            Err(e) => {
                (*ctx).last_error = Some(e);
                EXCEPTION_SENTINEL
            }
        }
    }
}

/// Evaluates `a == b`. Returns `0`, `1`, or [`EXCEPTION_SENTINEL`].
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_eq(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let (va, vb) = (v(a), v(b));
    if va.is_object_like() != vb.is_object_like() && !va.is_nullish() && !vb.is_nullish() {
        return unsafe { sje_rt_loose_eq_slow(ctx, va, vb) };
    }
    unsafe { (*ctx).heap().abstract_eq(va, vb) as u64 }
}

macro_rules! relational_helper {
    ($name:ident, $compare:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
            unsafe {
                let heap = (*ctx).heap();
                let result = heap
                    .relational_operands((*ctx).vm(), v(a), v(b))
                    .map(|(lhs, rhs)| heap.$compare(lhs, rhs));
                (*ctx).refresh_views();
                match result {
                    Ok(value) => value as u64,
                    Err(err) => (*ctx).finish(Err(err)),
                }
            }
        }
    };
}

relational_helper!(sje_rt_lt, less_than);
relational_helper!(sje_rt_le, less_eq);
relational_helper!(sje_rt_gt, greater_than);
relational_helper!(sje_rt_ge, greater_eq);

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_in(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap
            .has_property_invoker(vm, v(b), v(a))
            .map(JsValue::from_bool);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_instanceof(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap
            .instance_of_invoker(vm, v(a), v(b))
            .map(JsValue::from_bool);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_get_global_slow(ctx: *mut AotContext, idx: usize, ver: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let key = vm.prepared().str_ids()[idx];
        if let Some(val) = heap.global_binding_cacheable(key) {
            vm.global_cache_mut()[idx] = GlobalCacheEntry {
                version: ver,
                value: val,
            };
            return val.raw_bits();
        }
        // Reading an accessor property of the global object can run JavaScript code.
        let res = heap.get_global_binding(vm, key);
        (*ctx).refresh_views();
        let res = res.and_then(|val| {
            val.ok_or_else(|| {
                JsError::reference_error(format!("{} is not defined", heap.get_str(key)))
            })
        });
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_get_global(ctx: *mut AotContext, name_idx: u32) -> u64 {
    unsafe {
        let idx = name_idx as usize;
        debug_assert!(idx < (&*(*ctx).vm).prepared().global_cache().len());
        let ver = *(*ctx).globals_version_ptr;
        let entry = *(*ctx).global_cache_ptr.add(idx);
        if entry.version == ver {
            return entry.value.raw_bits();
        }
        sje_rt_get_global_slow(ctx, idx, ver)
    }
}

/// Returns the `this` value that a non-strict function binds for the call `this` value
/// `this_val` (ECMA-262 OrdinaryCallBindThis). A primitive becomes a new wrapper object,
/// which the calling function keeps in its root frame.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_coerce_this(ctx: *mut AotContext, this_val: u64) -> u64 {
    unsafe {
        let res = (*ctx).heap().coerce_sloppy_this(v(this_val)).raw_bits();
        if res != this_val {
            // Boxing a primitive allocates and can relocate the object slabs.
            (*ctx).refresh_views();
        }
        res
    }
}

/// Runs `Instr::DeclareGlobals` for the declarations in module string `decls_idx`.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_declare_globals(ctx: *mut AotContext, decls_idx: u32) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let res = (*ctx)
            .vm()
            .declare_globals(heap, decls_idx)
            .map(|()| JsValue::UNDEFINED);
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_set_global(
    ctx: *mut AotContext,
    name_idx: u32,
    val: u64,
    strict: u32,
) -> u64 {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(name_idx as usize));
        let heap = (*ctx).heap();
        if heap.try_set_global_binding_fast(key, v(val)) {
            return JsValue::UNDEFINED.raw_bits();
        }
        set_global_slow(ctx, key, val, strict != 0)
    }
}

/// Runs `Instr::InitGlobal`, which ends the temporal dead zone of a global lexical binding.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_init_global(
    ctx: *mut AotContext,
    name_idx: u32,
    val: u64,
    strict: u32,
) -> u64 {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(name_idx as usize));
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap
            .init_global_binding(vm, key, v(val), strict != 0)
            .map(|()| JsValue::UNDEFINED);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn set_global_slow(ctx: *mut AotContext, key: StrId, val: u64, strict: bool) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        // Assigning to an accessor property of the global object can run JavaScript code.
        let res = heap
            .set_global_binding(vm, key, v(val), strict)
            .map(|()| JsValue::UNDEFINED);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_new_object(ctx: *mut AotContext, cap: u32) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let id = heap.alloc_object_with_capacity(cap as usize);
        (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
        JsValue::from_obj_id(id).raw_bits()
    }
}

#[cold]
#[inline(never)]
unsafe fn resolve_object_lit_shape_slow<const N: usize>(
    ctx: *mut AotContext,
    k01: u64,
    k23: u64,
) -> u32 {
    unsafe {
        let str_ids = (*ctx).str_ids_ptr;
        let mut keys = [StrId(0); N];
        keys[0] = StrId(*str_ids.add((k01 as u32) as usize));
        if N >= 2 {
            keys[1] = StrId(*str_ids.add((k01 >> 32) as usize));
        }
        if N >= 3 {
            keys[2] = StrId(*str_ids.add((k23 as u32) as usize));
        }
        if N >= 4 {
            keys[3] = StrId(*str_ids.add((k23 >> 32) as usize));
        }
        let shape_id = (*ctx).heap().shapes.resolve_literal_shape(keys);
        (*ctx).obj_lit_mru = ObjectLitShapeMru {
            k01,
            k23,
            shape_id,
            len: N as u8,
        };
        shape_id
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_new_object_lit_1(ctx: *mut AotContext, k0: u32, v0: u64) -> u64 {
    unsafe {
        let k01 = k0 as u64;
        let mru = (*ctx).obj_lit_mru;
        let shape_id = if mru.len == 1 && mru.k01 == k01 {
            mru.shape_id
        } else {
            resolve_object_lit_shape_slow::<1>(ctx, k01, 0)
        };
        let heap = (*ctx).heap();
        debug_assert_eq!(
            heap.shapes.get(shape_id).keys.as_slice(),
            &[StrId(*(*ctx).str_ids_ptr.add(k0 as usize))]
        );
        let (id, grew) = heap.alloc_object_with_shape_inline_fixed_no_limits(
            Some(heap.protos.object_proto),
            shape_id,
            [v(v0)],
        );
        if grew {
            (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
        }
        debug_assert_eq!((*ctx).fast_objects_ptr, heap.fast_objects.as_ptr());
        JsValue::from_obj_id(id).raw_bits()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_new_object_lit_2(
    ctx: *mut AotContext,
    k01: u64,
    v0: u64,
    v1: u64,
) -> u64 {
    unsafe {
        let mru = (*ctx).obj_lit_mru;
        let shape_id = if mru.len == 2 && mru.k01 == k01 {
            mru.shape_id
        } else {
            resolve_object_lit_shape_slow::<2>(ctx, k01, 0)
        };
        let heap = (*ctx).heap();
        debug_assert_eq!(
            heap.shapes.get(shape_id).keys.as_slice(),
            &[
                StrId(*(*ctx).str_ids_ptr.add((k01 as u32) as usize)),
                StrId(*(*ctx).str_ids_ptr.add((k01 >> 32) as usize)),
            ]
        );
        let (id, grew) = heap.alloc_object_with_shape_inline_fixed_no_limits(
            Some(heap.protos.object_proto),
            shape_id,
            [v(v0), v(v1)],
        );
        if grew {
            (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
        }
        debug_assert_eq!((*ctx).fast_objects_ptr, heap.fast_objects.as_ptr());
        JsValue::from_obj_id(id).raw_bits()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_new_object_lit_3(
    ctx: *mut AotContext,
    k01: u64,
    k2: u32,
    v0: u64,
    v1: u64,
    v2: u64,
) -> u64 {
    unsafe {
        let k23 = k2 as u64;
        let mru = (*ctx).obj_lit_mru;
        let shape_id = if mru.len == 3 && mru.k01 == k01 && mru.k23 == k23 {
            mru.shape_id
        } else {
            resolve_object_lit_shape_slow::<3>(ctx, k01, k23)
        };
        let heap = (*ctx).heap();
        debug_assert_eq!(
            heap.shapes.get(shape_id).keys.as_slice(),
            &[
                StrId(*(*ctx).str_ids_ptr.add((k01 as u32) as usize)),
                StrId(*(*ctx).str_ids_ptr.add((k01 >> 32) as usize)),
                StrId(*(*ctx).str_ids_ptr.add(k2 as usize)),
            ]
        );
        let (id, grew) = heap.alloc_object_with_shape_inline_fixed_no_limits(
            Some(heap.protos.object_proto),
            shape_id,
            [v(v0), v(v1), v(v2)],
        );
        if grew {
            (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
        }
        debug_assert_eq!((*ctx).fast_objects_ptr, heap.fast_objects.as_ptr());
        JsValue::from_obj_id(id).raw_bits()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_new_object_lit_4(
    ctx: *mut AotContext,
    k01: u64,
    k23: u64,
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
) -> u64 {
    unsafe {
        let mru = (*ctx).obj_lit_mru;
        let shape_id = if mru.len == 4 && mru.k01 == k01 && mru.k23 == k23 {
            mru.shape_id
        } else {
            resolve_object_lit_shape_slow::<4>(ctx, k01, k23)
        };
        let heap = (*ctx).heap();
        debug_assert_eq!(
            heap.shapes.get(shape_id).keys.as_slice(),
            &[
                StrId(*(*ctx).str_ids_ptr.add((k01 as u32) as usize)),
                StrId(*(*ctx).str_ids_ptr.add((k01 >> 32) as usize)),
                StrId(*(*ctx).str_ids_ptr.add((k23 as u32) as usize)),
                StrId(*(*ctx).str_ids_ptr.add((k23 >> 32) as usize)),
            ]
        );
        let (id, grew) = heap.alloc_object_with_shape_inline_fixed_no_limits(
            Some(heap.protos.object_proto),
            shape_id,
            [v(v0), v(v1), v(v2), v(v3)],
        );
        if grew {
            (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
        }
        debug_assert_eq!((*ctx).fast_objects_ptr, heap.fast_objects.as_ptr());
        JsValue::from_obj_id(id).raw_bits()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_new_array(ctx: *mut AotContext, ptr: *const u64, count: u32) -> u64 {
    unsafe {
        let elems = args_slice(ptr, count).to_vec();
        let heap = (*ctx).heap();
        let id = heap.alloc_array(elems);
        (*ctx).fast_arrays_ptr = heap.fast_arrays.as_ptr();
        JsValue::from_arr_id(id).raw_bits()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_array_push(ctx: *mut AotContext, arr: u64, val: u64) {
    unsafe {
        if let Some(aid) = v(arr).as_arr_id() {
            let heap = (*ctx).heap();
            heap.get_array_mut(aid).elements.push(v(val));
            heap.sync_array_view(aid);
        }
    }
}

/// Grows a native twin's non-escaping local dense array buffer (`elem_size` in `{1, 4}`).
/// Returns `1` on success or `0` if capacity cannot grow within `i32::MAX` (deopt).
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_local_buf_grow(state: *mut LocalBufState, elem_size: u32) -> u64 {
    let elem_size = elem_size as usize;
    debug_assert!(elem_size == 1 || elem_size == 4);
    let st = unsafe { &mut *state };
    let old_cap = st.cap;
    if old_cap >= i32::MAX as usize {
        return 0;
    }
    let new_cap = if old_cap == 0 {
        16usize
    } else {
        old_cap.saturating_mul(2).min(i32::MAX as usize)
    };
    let Some(new_bytes) = new_cap.checked_mul(elem_size) else {
        return 0;
    };
    let Ok(new_layout) = std::alloc::Layout::from_size_align(new_bytes, elem_size) else {
        return 0;
    };
    let new_ptr = if old_cap == 0 {
        unsafe { std::alloc::alloc(new_layout) }
    } else {
        let old_bytes = old_cap * elem_size;
        let old_layout =
            unsafe { std::alloc::Layout::from_size_align_unchecked(old_bytes, elem_size) };
        unsafe { std::alloc::realloc(st.data, old_layout, new_bytes) }
    };
    if new_ptr.is_null() {
        std::alloc::handle_alloc_error(new_layout);
    }
    st.data = new_ptr;
    st.cap = new_cap;
    1
}

/// Ensures capacity for `old_len + count` elements in a native twin's
/// non-escaping local dense array buffer and fills the appended range with
/// `val` (`elem_size` in `{1, 4}`).
/// Returns `1` on success or `0` if the resulting length would exceed
/// `i32::MAX` (deopt without mutating `state`).
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_local_buf_fill(
    state: *mut LocalBufState,
    old_len: usize,
    count: u64,
    val: u32,
    elem_size: u32,
) -> u64 {
    let elem_size = elem_size as usize;
    debug_assert!(elem_size == 1 || elem_size == 4);
    let Ok(count) = usize::try_from(count) else {
        return 0;
    };
    let Some(new_len) = old_len.checked_add(count) else {
        return 0;
    };
    if new_len > i32::MAX as usize {
        return 0;
    }
    let st = unsafe { &mut *state };
    if new_len > st.cap {
        let old_cap = st.cap;
        let new_cap = if old_cap == 0 {
            new_len.max(16)
        } else {
            old_cap
                .saturating_mul(2)
                .max(new_len)
                .min(i32::MAX as usize)
        };
        let Some(new_bytes) = new_cap.checked_mul(elem_size) else {
            return 0;
        };
        let Ok(new_layout) = std::alloc::Layout::from_size_align(new_bytes, elem_size) else {
            return 0;
        };
        let new_ptr = if old_cap == 0 {
            unsafe { std::alloc::alloc(new_layout) }
        } else {
            let old_bytes = old_cap * elem_size;
            let old_layout =
                unsafe { std::alloc::Layout::from_size_align_unchecked(old_bytes, elem_size) };
            unsafe { std::alloc::realloc(st.data, old_layout, new_bytes) }
        };
        if new_ptr.is_null() {
            std::alloc::handle_alloc_error(new_layout);
        }
        st.data = new_ptr;
        st.cap = new_cap;
    }
    if elem_size == 1 {
        unsafe { std::ptr::write_bytes(st.data.add(old_len), val as u8, count) };
    } else {
        let dst =
            unsafe { std::slice::from_raw_parts_mut(st.data.cast::<u32>().add(old_len), count) };
        dst.fill(val);
    }
    1
}

/// Frees a native twin's non-escaping local dense array buffer.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_local_buf_free(data: *mut u8, cap: usize, elem_size: u32) {
    if cap == 0 || data.is_null() {
        return;
    }
    let elem_size = elem_size as usize;
    debug_assert!(elem_size == 1 || elem_size == 4);
    let bytes = cap * elem_size;
    let layout = unsafe { std::alloc::Layout::from_size_align_unchecked(bytes, elem_size) };
    unsafe { std::alloc::dealloc(data, layout) };
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_array_spread(ctx: *mut AotContext, arr: u64, src: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = (|| -> JsResult<JsValue> {
            if let Some(dst_aid) = v(arr).as_arr_id() {
                let items = heap.collect_iterable(vm, v(src))?;
                heap.get_array_mut(dst_aid)
                    .elements
                    .extend_from_slice(&items);
                heap.sync_array_view(dst_aid);
            }
            Ok(JsValue::UNDEFINED)
        })();
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_object_spread(ctx: *mut AotContext, obj: u64, src: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = if let Some(dst_oid) = v(obj).as_obj_id() {
            heap.copy_data_properties(vm, dst_oid, v(src))
                .map(|()| JsValue::UNDEFINED)
        } else {
            Ok(JsValue::UNDEFINED)
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_get_prop_slow(
    ctx: *mut AotContext,
    recv: JsValue,
    key_idx: u32,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        if let Some(oid) = recv.as_obj_id() {
            let pid = proto_id as usize;
            let ic_i = ic_idx as usize;
            let mut ic = ShapeIc::new();
            let res = heap.get_property_ic_invoker(vm, recv, key, &mut ic);
            if res.is_ok() {
                let (ics, vm_ics) = vm.ic_slots_mut(pid);
                if ic.shape_id != IC_UNINITIALIZED {
                    ics[ic_i] = ic;
                }
                vm_ics[ic_i].update_read(heap, oid, key, &ic);
            }
            (*ctx).refresh_views();
            return (*ctx).finish(res);
        }
        let res = heap.get_prop_key_invoker(vm, recv, PropKey::Str(key));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_get_prop(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let recv = v(obj);
        let heap = (*ctx).heap();
        if let Some(oid) = recv.as_obj_id() {
            debug_assert!((proto_id as usize) < (*ctx).vm().prepared().module().functions.len());
            debug_assert!(
                (ic_idx as usize) < (*ctx).vm().prepared().vm_ics(proto_id as usize).len()
            );
            let ic = &*(*(*ctx).vm_ics_ptrs.add(proto_id as usize)).add(ic_idx as usize);
            if let Some(val) = ic.get_proto_prop_fast(heap, oid) {
                return val.raw_bits();
            }
        } else {
            let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
            if key == heap.well_known.length {
                if let Some(aid) = recv.as_arr_id() {
                    return box_usize(heap.get_array(aid).elements.len());
                }
                if let Some(sid) = recv.as_str_id() {
                    return box_usize(heap.string_utf16_len(sid));
                }
            }
        }
        sje_rt_get_prop_slow(ctx, recv, key_idx, proto_id, ic_idx)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_set_prop_slow(
    ctx: *mut AotContext,
    target: JsValue,
    key_idx: u32,
    value: JsValue,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        if let Some(oid) = target.as_obj_id() {
            let pid = proto_id as usize;
            let ic_i = ic_idx as usize;
            let pre_state = {
                let obj_ref = heap.get_object(oid);
                obj_ref.is_fast_shape().then_some(obj_ref.shape_id)
            };
            let mut ic = ShapeIc::new();
            let res = heap.set_property_ic_invoker(vm, target, key, value, &mut ic);
            let succeeded = matches!(res, Ok(true));
            let res = finish_set(heap, vm, res, proto_id, PropKey::Str(key));
            if succeeded {
                let (ics, vm_ics) = vm.ic_slots_mut(pid);
                if ic.shape_id != IC_UNINITIALIZED {
                    ics[ic_i] = ic;
                }
                if let Some(from_shape) = pre_state {
                    vm_ics[ic_i].update_write(heap, oid, from_shape, key, &ic);
                }
            }
            (*ctx).refresh_views();
            return (*ctx).finish(res);
        }
        let res = heap.set_prop_key_invoker(vm, target, PropKey::Str(key), value);
        let res = finish_set(heap, vm, res, proto_id, PropKey::Str(key));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

/// Finishes a property assignment in the function `proto_id`: a rejected `[[Set]]` throws
/// a `TypeError` in strict mode code and is ignored otherwise (ECMA-262 PutValue).
#[inline]
fn finish_set(
    heap: &Heap,
    vm: &Vm,
    res: JsResult<bool>,
    proto_id: u32,
    key: PropKey,
) -> JsResult<JsValue> {
    match res {
        Ok(false) if vm.prepared().module().functions[proto_id as usize].strict => {
            Err(heap.failed_assignment_error(key))
        }
        Ok(_) => Ok(JsValue::UNDEFINED),
        Err(e) => Err(e),
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_set_prop(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    val: u64,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let target = v(obj);
        let value = v(val);
        if let Some(oid) = target.as_obj_id() {
            debug_assert!((proto_id as usize) < (*ctx).vm().prepared().module().functions.len());
            debug_assert!(
                (ic_idx as usize) < (*ctx).vm().prepared().vm_ics(proto_id as usize).len()
            );
            let heap = (*ctx).heap();
            let ic = &*(*(*ctx).vm_ics_ptrs.add(proto_id as usize)).add(ic_idx as usize);
            if ic.set_transition_prop_fast(heap, oid, value) {
                return JsValue::UNDEFINED.raw_bits();
            }
        }
        sje_rt_set_prop_slow(ctx, target, key_idx, value, proto_id, ic_idx)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_get_elem(ctx: *mut AotContext, obj: u64, key: u64) -> u64 {
    unsafe {
        let vm = (*ctx).vm();
        let res = (*ctx).heap().get_element_invoker(vm, v(obj), v(key));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_set_elem(
    ctx: *mut AotContext,
    obj: u64,
    key: u64,
    val: u64,
    strict: u32,
) -> u64 {
    unsafe {
        let vm = (*ctx).vm();
        let heap = (*ctx).heap();
        let res = match heap.set_element_invoker(vm, v(obj), v(key), v(val)) {
            Ok(false) if strict != 0 => Err(heap.failed_assignment_error_val(v(key))),
            Ok(_) => Ok(JsValue::UNDEFINED),
            Err(e) => Err(e),
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_define_own_prop_slow(
    ctx: *mut AotContext,
    target: JsValue,
    key: StrId,
    value: JsValue,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap
            .create_data_property(vm, target, PropKey::Str(key), value)
            .map(|()| JsValue::UNDEFINED);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_define_own_prop(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    val: u64,
) -> u64 {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        let target = v(obj);
        let value = v(val);
        let heap = (*ctx).heap();
        if let Some(oid) = target.as_obj_id()
            && heap.get_object(oid).is_fast_shape()
        {
            heap.define_fast_shape_prop(oid, key, value);
            return JsValue::UNDEFINED.raw_bits();
        }
        sje_rt_define_own_prop_slow(ctx, target, key, value)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_define_data_prop(
    ctx: *mut AotContext,
    obj: u64,
    key: u64,
    val: u64,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap
            .to_prop_key_invoker(vm, v(key))
            .and_then(|pk| heap.create_data_property(vm, v(obj), pk, v(val)))
            .map(|()| JsValue::UNDEFINED);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_delete_elem(
    ctx: *mut AotContext,
    obj: u64,
    key: u64,
    strict: u32,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = match heap.delete_element_invoker(vm, v(obj), v(key)) {
            Ok(false) if strict != 0 => Err(heap.failed_delete_error_val(v(key))),
            res => res.map(JsValue::from_bool),
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_object_keys(ctx: *mut AotContext, obj: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        // Even without a proxy, enumeration can box a primitive or evaluate
        // a deferred namespace. Either operation can move cached heap views.
        let res = heap.for_in_keys(vm, v(obj));
        (*ctx).refresh_views();
        debug_assert_eq!(
            (*ctx).fast_objects_ptr,
            (*(*ctx).heap).fast_objects.as_ptr()
        );
        debug_assert_eq!((*ctx).fast_arrays_ptr, (*(*ctx).heap).fast_arrays.as_ptr());
        (*ctx).finish(res.map(|(aid, _)| JsValue::from_arr_id(aid)))
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_for_in_has(
    ctx: *mut AotContext,
    state: u64,
    obj: u64,
    key: u64,
    idx: u64,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        if let Some(next) = heap.for_in_has(v(state), v(obj), v(key), v(idx)) {
            return next.raw_bits();
        }
        let vm = (*ctx).vm();
        let res = heap.for_in_has_proxy(vm, v(obj), v(key));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_set_proto(ctx: *mut AotContext, obj: u64, proto: u64) {
    unsafe {
        let proto = v(proto);
        if let Some(oid) = v(obj).as_obj_id()
            && (proto.is_null() || proto.is_object_like())
        {
            (*ctx).heap().set_object_prototype_value(oid, proto);
        }
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_define_accessor(
    ctx: *mut AotContext,
    obj: u64,
    key: u64,
    func: u64,
    is_setter: u32,
) {
    unsafe {
        let heap = (*ctx).heap();
        let pkey = heap.to_prop_key(v(key));
        heap.define_accessor_val(v(obj), pkey, v(func), is_setter != 0);
        (*ctx).refresh_views();
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_to_prop_key(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let val = v(a);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.to_prop_key_invoker(vm, val).map(|pkey| match pkey {
            PropKey::Str(s) => JsValue::from_str_id(s),
            PropKey::Sym(s) => JsValue::from_sym_id(s),
        });
        if val.is_object_like() {
            (*ctx).refresh_views();
        }
        (*ctx).finish(res)
    }
}

/// Converts the object key `key` of the computed member reference `obj[key]`
/// with `ToPrimitive`. Returns the key, or [`EXCEPTION_SENTINEL`] when the
/// conversion throws.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_to_elem_key(ctx: *mut AotContext, obj: u64, key: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.to_elem_key_invoker(vm, v(obj), v(key));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_set_function_name(
    ctx: *mut AotContext,
    func: u64,
    key: u64,
    prefix: u32,
) {
    unsafe {
        let prefix = match prefix as u16 {
            FN_NAME_PREFIX_GET => Some("get"),
            FN_NAME_PREFIX_SET => Some("set"),
            _ => None,
        };
        (*ctx).heap().set_function_name(v(func), v(key), prefix);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_make_closure(
    ctx: *mut AotContext,
    proto_id: u32,
    this_val: u64,
) -> u64 {
    unsafe {
        let vm = (*ctx).vm();
        let child = &vm.prepared().module().functions[proto_id as usize];
        let name = vm.prepared().str_ids()[child.name_str as usize];
        let arity = child.length;
        let is_arrow = child.is_arrow;
        let (is_constructor, has_prototype, generator) = JsClosure::kind_fields(
            is_arrow,
            child.is_generator,
            child.is_async,
            child.is_method,
        );
        let bound_this = if is_arrow { Some(v(this_val)) } else { None };
        let proto_override = (*ctx)
            .heap()
            .intrinsic_function_proto(generator, child.is_async);
        let fid = (*ctx).heap().alloc_closure(JsClosure {
            proto_id,
            upvalues: Default::default(),
            name,
            name_slot: FnNameSlot::Builtin,
            length_slot: FnNameSlot::Builtin,
            arity,
            prototype: None,
            prototype_value: None,
            prototype_writable: true,
            bound_this,
            is_arrow,
            is_constructor,
            is_class_constructor: child.is_class_constructor,
            has_prototype,
            generator,
            extra_props: None,
            home_object: None,
            proto_override,
            is_derived: false,
            field_init: None,
            module_exports: None,
        });
        JsValue::from_func_id(fid).raw_bits()
    }
}

#[inline(always)]
unsafe fn lookup_native_entry_from_closure(
    ctx: *mut AotContext,
    cl: &JsClosure,
) -> Option<NativeFnEntry> {
    if cl.is_class_constructor {
        return None;
    }
    unsafe { lookup_native_construct_entry_from_closure(ctx, cl) }
}

/// Like [`lookup_native_entry_from_closure`], but it also accepts a class constructor,
/// which `new` runs and a plain call rejects.
#[inline(always)]
unsafe fn lookup_native_construct_entry_from_closure(
    ctx: *mut AotContext,
    cl: &JsClosure,
) -> Option<NativeFnEntry> {
    if cl.bound_this.is_some() || cl.module_exports.is_some() {
        return None;
    }
    let idx = cl.proto_id as usize;
    if idx >= unsafe { (*ctx).native_fns_len } {
        return None;
    }
    let entry = unsafe { *(*ctx).native_fns_ptr.add(idx) };
    if entry.ptr.is_null() {
        return None;
    }
    if entry.has_upvalues() != !cl.upvalues.is_empty() {
        return None;
    }
    debug_assert!(entry.arity <= MAX_DIRECT_ARITY);
    debug_assert!(entry.stack_bytes > 0);
    let used_stack = unsafe { (*ctx).native_stack_bytes };
    if used_stack.saturating_add(entry.stack_bytes) > MAX_NATIVE_STACK_BYTES {
        return None;
    }
    Some(entry)
}

#[inline(always)]
unsafe fn lookup_native_entry(ctx: *mut AotContext, callee_fid: FuncId) -> Option<NativeFnEntry> {
    let cl = unsafe { (*(*ctx).heap).get_closure(callee_fid) };
    unsafe { lookup_native_entry_from_closure(ctx, cl) }
}

#[inline(always)]
unsafe fn lookup_native_construct_entry(
    ctx: *mut AotContext,
    callee_fid: FuncId,
) -> Option<(NativeFnEntry, Option<ObjId>)> {
    let cl = unsafe { (*(*ctx).heap).get_closure(callee_fid) };
    if cl.is_derived || cl.field_init.is_some() || cl.prototype_value.is_some() {
        return None;
    }
    let entry = unsafe { lookup_native_construct_entry_from_closure(ctx, cl) }?;
    Some((entry, cl.prototype))
}

#[cold]
#[inline(never)]
unsafe fn run_gc_safepoint(ctx: *mut AotContext) {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        vm.maybe_gc(heap);
        (*ctx).refresh_views();
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_gc_safepoint(ctx: *mut AotContext) {
    unsafe { run_gc_safepoint(ctx) };
}

/// Dispatches a verified native entry point using an already-resolved
/// `upvals_ptr` (which may be null when `!entry.has_upvalues()`) after GC
/// polling has already run.
#[inline(always)]
unsafe fn invoke_native_entry_checked(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    upvals_ptr: *const u32,
    this_val: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    let stack_bytes = unsafe { (*ctx).native_stack_bytes };
    unsafe { (*ctx).native_stack_bytes = stack_bytes + entry.stack_bytes };
    let undef = JsValue::UNDEFINED.raw_bits();
    let raw = if !entry.has_upvalues() {
        match entry.arity {
            0 => {
                let f: extern "C" fn(*mut AotContext, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val)
            }
            1 => {
                let a0 = if argc >= 1 {
                    unsafe { *args_ptr }
                } else {
                    undef
                };
                let f: extern "C" fn(*mut AotContext, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0)
            }
            2 => {
                let (a0, a1) = if argc >= 2 {
                    unsafe { (*args_ptr, *args_ptr.add(1)) }
                } else if argc == 1 {
                    (unsafe { *args_ptr }, undef)
                } else {
                    (undef, undef)
                };
                let f: extern "C" fn(*mut AotContext, u64, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0, a1)
            }
            3 => {
                let (a0, a1, a2) = if argc >= 3 {
                    unsafe { (*args_ptr, *args_ptr.add(1), *args_ptr.add(2)) }
                } else {
                    let a0 = if argc >= 1 {
                        unsafe { *args_ptr }
                    } else {
                        undef
                    };
                    let a1 = if argc >= 2 {
                        unsafe { *args_ptr.add(1) }
                    } else {
                        undef
                    };
                    (a0, a1, undef)
                };
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0, a1, a2)
            }
            4 => {
                let (a0, a1, a2, a3) = if argc >= 4 {
                    unsafe {
                        (
                            *args_ptr,
                            *args_ptr.add(1),
                            *args_ptr.add(2),
                            *args_ptr.add(3),
                        )
                    }
                } else {
                    let a0 = if argc >= 1 {
                        unsafe { *args_ptr }
                    } else {
                        undef
                    };
                    let a1 = if argc >= 2 {
                        unsafe { *args_ptr.add(1) }
                    } else {
                        undef
                    };
                    let a2 = if argc >= 3 {
                        unsafe { *args_ptr.add(2) }
                    } else {
                        undef
                    };
                    (a0, a1, a2, undef)
                };
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0, a1, a2, a3)
            }
            _ => unreachable!("validated by lookup_native_entry"),
        }
    } else {
        match entry.arity {
            0 => {
                let f: extern "C" fn(*mut AotContext, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, upvals_ptr)
            }
            1 => {
                let a0 = if argc >= 1 {
                    unsafe { *args_ptr }
                } else {
                    undef
                };
                let f: extern "C" fn(*mut AotContext, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0, upvals_ptr)
            }
            2 => {
                let (a0, a1) = if argc >= 2 {
                    unsafe { (*args_ptr, *args_ptr.add(1)) }
                } else if argc == 1 {
                    (unsafe { *args_ptr }, undef)
                } else {
                    (undef, undef)
                };
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0, a1, upvals_ptr)
            }
            3 => {
                let (a0, a1, a2) = if argc >= 3 {
                    unsafe { (*args_ptr, *args_ptr.add(1), *args_ptr.add(2)) }
                } else {
                    let a0 = if argc >= 1 {
                        unsafe { *args_ptr }
                    } else {
                        undef
                    };
                    let a1 = if argc >= 2 {
                        unsafe { *args_ptr.add(1) }
                    } else {
                        undef
                    };
                    (a0, a1, undef)
                };
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0, a1, a2, upvals_ptr)
            }
            4 => {
                let (a0, a1, a2, a3) = if argc >= 4 {
                    unsafe {
                        (
                            *args_ptr,
                            *args_ptr.add(1),
                            *args_ptr.add(2),
                            *args_ptr.add(3),
                        )
                    }
                } else {
                    let a0 = if argc >= 1 {
                        unsafe { *args_ptr }
                    } else {
                        undef
                    };
                    let a1 = if argc >= 2 {
                        unsafe { *args_ptr.add(1) }
                    } else {
                        undef
                    };
                    let a2 = if argc >= 3 {
                        unsafe { *args_ptr.add(2) }
                    } else {
                        undef
                    };
                    (a0, a1, a2, undef)
                };
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, a0, a1, a2, a3, upvals_ptr)
            }
            _ => unreachable!("validated by lookup_native_entry"),
        }
    };
    unsafe { (*ctx).native_stack_bytes = stack_bytes };
    raw
}

/// Dispatches a verified stack- and allocation-bounded native entry point after
/// polling the GC threshold on entry.
///
/// The caller must guarantee that `callee_fid` is GC-rooted for the duration of
/// the call whenever `entry.has_upvalues()`.
#[inline]
unsafe fn invoke_native_entry(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    callee_fid: FuncId,
    this_val: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    if unsafe { (*(*ctx).heap).alloc_since_gc >= (*(*ctx).heap).gc_threshold } {
        unsafe { run_gc_safepoint(ctx) };
    }
    let upvals_ptr = if entry.has_upvalues() {
        unsafe { (*(*ctx).heap).get_closure(callee_fid).upvalues.as_ptr() as *const u32 }
    } else {
        std::ptr::null()
    };
    unsafe { invoke_native_entry_checked(ctx, entry, upvals_ptr, this_val, args_ptr, argc) }
}

/// Dispatches a verified native entry point using a stack-local copy of its
/// upvalue IDs (`upvals_ptr`) after polling the GC threshold on entry.
///
/// The caller must guarantee that the closure is GC-rooted for the duration of
/// the call whenever `entry.has_upvalues()`.
#[inline]
unsafe fn invoke_native_entry_with_upvals(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    upvals_ptr: *const u32,
    this_val: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    if unsafe { (*(*ctx).heap).alloc_since_gc >= (*(*ctx).heap).gc_threshold } {
        unsafe { run_gc_safepoint(ctx) };
    }
    unsafe { invoke_native_entry_checked(ctx, entry, upvals_ptr, this_val, args_ptr, argc) }
}

#[cold]
#[inline(never)]
unsafe fn invoke_native_entry_0_mismatch(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    this_val: u64,
    upvals_ptr: *const u32,
) -> u64 {
    let undef = JsValue::UNDEFINED.raw_bits();
    if !entry.has_upvalues() {
        match entry.arity {
            1 => {
                let f: extern "C" fn(*mut AotContext, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef)
            }
            2 => {
                let f: extern "C" fn(*mut AotContext, u64, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef, undef)
            }
            3 => {
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef, undef, undef)
            }
            4 => {
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef, undef, undef, undef)
            }
            _ => unreachable!("validated by lookup_native_entry"),
        }
    } else {
        match entry.arity {
            1 => {
                let f: extern "C" fn(*mut AotContext, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef, upvals_ptr)
            }
            2 => {
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef, undef, upvals_ptr)
            }
            3 => {
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef, undef, undef, upvals_ptr)
            }
            4 => {
                let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, u64, *const u32) -> u64 =
                    unsafe { std::mem::transmute(entry.ptr) };
                f(ctx, this_val, undef, undef, undef, undef, upvals_ptr)
            }
            _ => unreachable!("validated by lookup_native_entry"),
        }
    }
}

/// 0-argument specialization of [`invoke_native_entry`] with a straight-line
/// `arity == 0` fast path and an outlined mismatch fallback.
///
/// The caller passes a stack-local copy of `upvals` so re-entrant MRU updates
/// cannot alias the upvalue table pointer read by the callee prologue.
#[inline(always)]
unsafe fn invoke_native_entry_0(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    this_val: u64,
    upvals: [u32; 4],
) -> u64 {
    if unsafe { (*(*ctx).heap).alloc_since_gc >= (*(*ctx).heap).gc_threshold } {
        unsafe { run_gc_safepoint(ctx) };
    }
    let stack_bytes = unsafe { (*ctx).native_stack_bytes };
    unsafe { (*ctx).native_stack_bytes = stack_bytes + entry.stack_bytes };
    let raw = if entry.arity == 0 {
        if !entry.has_upvalues() {
            let f: extern "C" fn(*mut AotContext, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val)
        } else {
            let f: extern "C" fn(*mut AotContext, u64, *const u32) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val, upvals.as_ptr())
        }
    } else {
        unsafe { invoke_native_entry_0_mismatch(ctx, entry, this_val, upvals.as_ptr()) }
    };
    unsafe { (*ctx).native_stack_bytes = stack_bytes };
    raw
}

/// Out-of-line 0-argument MRU dispatch for non-leaf callees, arity mismatches,
/// or calls that need a GC safepoint, keeping `sje_rt_call_0`'s leaf fast path
/// frameless for sibling tail calls.
#[inline(never)]
unsafe fn invoke_native_entry_0_mru(ctx: *mut AotContext) -> u64 {
    let entry = unsafe { (*ctx).mru_call.entry };
    let upvals = unsafe { (*ctx).mru_call.upvals };
    unsafe { invoke_native_entry_0(ctx, entry, JsValue::UNDEFINED.raw_bits(), upvals) }
}

#[cold]
#[inline(never)]
unsafe fn invoke_native_entry_1_mismatch(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    this_val: u64,
    arg0: u64,
) -> u64 {
    let undef = JsValue::UNDEFINED.raw_bits();
    match entry.arity {
        0 => {
            let f: extern "C" fn(*mut AotContext, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val)
        }
        2 => {
            let f: extern "C" fn(*mut AotContext, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val, arg0, undef)
        }
        3 => {
            let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val, arg0, undef, undef)
        }
        4 => {
            let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val, arg0, undef, undef, undef)
        }
        _ => unreachable!("validated by lookup_native_entry"),
    }
}

/// Register-passed 1-argument specialization of [`invoke_native_entry`] for
/// upvalue-free callees, with a straight-line `arity == 1` fast path.
#[inline(always)]
unsafe fn invoke_native_entry_1(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    this_val: u64,
    arg0: u64,
) -> u64 {
    if unsafe { (*(*ctx).heap).alloc_since_gc >= (*(*ctx).heap).gc_threshold } {
        unsafe { run_gc_safepoint(ctx) };
    }
    let stack_bytes = unsafe { (*ctx).native_stack_bytes };
    unsafe { (*ctx).native_stack_bytes = stack_bytes + entry.stack_bytes };
    let raw = if entry.arity == 1 {
        let f: extern "C" fn(*mut AotContext, u64, u64) -> u64 =
            unsafe { std::mem::transmute(entry.ptr) };
        f(ctx, this_val, arg0)
    } else {
        unsafe { invoke_native_entry_1_mismatch(ctx, entry, this_val, arg0) }
    };
    unsafe { (*ctx).native_stack_bytes = stack_bytes };
    raw
}

#[inline(never)]
unsafe fn sje_rt_call_closure_vm(
    ctx: *mut AotContext,
    proto_id: u32,
    fid: FuncId,
    effective_this: JsValue,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let args = args_slice(args_ptr, argc);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = if heap.get_closure(fid).is_class_constructor {
            Err(class_constructor_call_error(heap, fid))
        } else {
            vm.call_proto(heap, proto_id, Some(fid), effective_this, args, None)
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_call_slow(
    ctx: *mut AotContext,
    callee_val: JsValue,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let args = args_slice(args_ptr, argc);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = vm.invoke(heap, callee_val, JsValue::UNDEFINED, args);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_call_0_miss(ctx: *mut AotContext, callee_val: JsValue) -> u64 {
    unsafe {
        if let Some(fid) = callee_val.as_func_id() {
            let heap = &*(*ctx).heap;
            let cl = heap.get_closure(fid);
            if let Some(entry) = lookup_native_entry_from_closure(ctx, cl) {
                if cl.upvalues.len() <= 4 {
                    (*ctx).mru_call.store(heap.gc_collections, fid, entry, cl);
                    return invoke_native_entry_0_mru(ctx);
                }
                return invoke_native_entry(
                    ctx,
                    entry,
                    fid,
                    JsValue::UNDEFINED.raw_bits(),
                    std::ptr::null(),
                    0,
                );
            }
            let proto_id = cl.proto_id;
            let effective_this = cl.bound_this.unwrap_or(JsValue::UNDEFINED);
            return sje_rt_call_closure_vm(ctx, proto_id, fid, effective_this, std::ptr::null(), 0);
        }
        sje_rt_call_slow(ctx, callee_val, std::ptr::null(), 0)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_call_0(ctx: *mut AotContext, callee: u64) -> u64 {
    unsafe {
        let callee_val = v(callee);
        if let Some(fid) = callee_val.as_func_id() {
            let heap = &*(*ctx).heap;
            let mru = &(*ctx).mru_call;
            if mru.matches(fid, heap.gc_collections) {
                let entry = mru.entry;
                if (*ctx).native_stack_bytes.saturating_add(entry.stack_bytes)
                    <= MAX_NATIVE_STACK_BYTES
                {
                    debug_assert!(!entry.ptr.is_null());
                    debug_assert_eq!(entry.has_upvalues(), mru.upval_len > 0);
                    if entry.is_native_leaf()
                        && entry.arity == 0
                        && heap.alloc_since_gc < heap.gc_threshold
                    {
                        let undef = JsValue::UNDEFINED.raw_bits();
                        if entry.has_upvalues() {
                            // Compiled callees snapshot all used `UpvalueId`
                            // offsets in their entry prologue before any helper
                            // call, and native-leaf callees never re-enter MRU
                            // dispatch, so passing `mru_call.upvals` directly
                            // avoids a stack copy and enables a sibling tail call.
                            let upvals_ptr = (&raw const (*ctx).mru_call.upvals).cast::<u32>();
                            let f: extern "C" fn(*mut AotContext, u64, *const u32) -> u64 =
                                std::mem::transmute(entry.ptr);
                            return f(ctx, undef, upvals_ptr);
                        }
                        let f: extern "C" fn(*mut AotContext, u64) -> u64 =
                            std::mem::transmute(entry.ptr);
                        return f(ctx, undef);
                    }
                    return invoke_native_entry_0_mru(ctx);
                }
            }
        }
        sje_rt_call_0_miss(ctx, callee_val)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_call(
    ctx: *mut AotContext,
    callee: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let callee_val = v(callee);
        if let Some(fid) = callee_val.as_func_id() {
            let heap = &*(*ctx).heap;
            let mru = &(*ctx).mru_call;
            if mru.matches(fid, heap.gc_collections) {
                let entry = mru.entry;
                if (*ctx).native_stack_bytes.saturating_add(entry.stack_bytes)
                    <= MAX_NATIVE_STACK_BYTES
                {
                    debug_assert!(!entry.ptr.is_null());
                    debug_assert_eq!(entry.has_upvalues(), mru.upval_len > 0);
                    let upvals = mru.upvals;
                    return invoke_native_entry_with_upvals(
                        ctx,
                        entry,
                        upvals.as_ptr(),
                        JsValue::UNDEFINED.raw_bits(),
                        args_ptr,
                        argc,
                    );
                }
            }
            let cl = heap.get_closure(fid);
            if let Some(entry) = lookup_native_entry_from_closure(ctx, cl) {
                if cl.upvalues.len() <= 4 {
                    (*ctx).mru_call.store(heap.gc_collections, fid, entry, cl);
                    let upvals = (*ctx).mru_call.upvals;
                    return invoke_native_entry_with_upvals(
                        ctx,
                        entry,
                        upvals.as_ptr(),
                        JsValue::UNDEFINED.raw_bits(),
                        args_ptr,
                        argc,
                    );
                }
                return invoke_native_entry(
                    ctx,
                    entry,
                    fid,
                    JsValue::UNDEFINED.raw_bits(),
                    args_ptr,
                    argc,
                );
            }
            let proto_id = cl.proto_id;
            let effective_this = cl.bound_this.unwrap_or(JsValue::UNDEFINED);
            return sje_rt_call_closure_vm(ctx, proto_id, fid, effective_this, args_ptr, argc);
        }
        sje_rt_call_slow(ctx, callee_val, args_ptr, argc)
    }
}

/// Calls `callee` from a possible direct eval call site whose static context is the module
/// string `eval_ctx` and whose `this` value is `this_val`.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_direct_eval(
    ctx: *mut AotContext,
    callee: u64,
    args_ptr: *const u64,
    argc: u32,
    eval_ctx: u32,
    this_val: u64,
) -> u64 {
    unsafe {
        let callee_val = v(callee);
        if !(*(*ctx).heap).is_intrinsic_eval(callee_val) {
            // The first argument is the environment closure of the call site, when it has one.
            let has_env = !(*ctx)
                .vm()
                .direct_eval_context((*ctx).heap(), eval_ctx)
                .bindings
                .is_empty();
            let skip = u32::from(has_env);
            return sje_rt_call(ctx, callee, args_ptr.add(skip as usize), argc - skip);
        }
        let args = args_slice(args_ptr, argc);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = vm.call_direct_eval(heap, callee_val, args, eval_ctx, v(this_val));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[inline(never)]
unsafe fn sje_rt_call_method_dispatch(
    ctx: *mut AotContext,
    obj: u64,
    method: JsValue,
    args_ptr: *const u64,
    argc: u32,
    used_slow_lookup: bool,
) -> u64 {
    unsafe {
        if used_slow_lookup
            && let Some(fid) = method.as_func_id()
            && let Some(entry) = lookup_native_entry(ctx, fid)
        {
            (*ctx).refresh_views();
            if entry.has_upvalues() {
                return with_native_root(ctx, method, || {
                    invoke_native_entry(ctx, entry, fid, obj, args_ptr, argc)
                });
            }
            return invoke_native_entry(ctx, entry, fid, obj, args_ptr, argc);
        }
        let args = args_slice(args_ptr, argc);
        let recv = v(obj);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = if let Some(nid) = method.as_native_fn_id() {
            let func = heap.native_fn(nid).func;
            func(heap, vm, recv, args)
        } else {
            vm.invoke(heap, method, recv, args)
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_call_method_slow(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    args_ptr: *const u64,
    argc: u32,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let recv = v(obj);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        let method = if let Some(oid) = recv.as_obj_id() {
            let pid = proto_id as usize;
            let ic_i = ic_idx as usize;
            let mut ic = ShapeIc::new();
            match heap.get_property_ic_invoker(vm, recv, key, &mut ic) {
                Ok(m) => {
                    let (ics, vm_ics) = vm.ic_slots_mut(pid);
                    if ic.shape_id != IC_UNINITIALIZED {
                        ics[ic_i] = ic;
                    }
                    vm_ics[ic_i].update_read(heap, oid, key, &ic);
                    m
                }
                Err(e) => {
                    (*ctx).refresh_views();
                    (*ctx).last_error = Some(e);
                    return EXCEPTION_SENTINEL;
                }
            }
        } else {
            match heap.get_prop_key_invoker(vm, recv, PropKey::Str(key)) {
                Ok(m) => m,
                Err(e) => {
                    (*ctx).refresh_views();
                    (*ctx).last_error = Some(e);
                    return EXCEPTION_SENTINEL;
                }
            }
        };
        sje_rt_call_method_dispatch(ctx, obj, method, args_ptr, argc, true)
    }
}

/// Returns `1` while `Array.prototype.push` is the intrinsic function, which native
/// twins that append to local arrays without a property lookup require.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_array_push_intact(ctx: *mut AotContext) -> u32 {
    u32::from(unsafe { (*ctx).heap() }.array_push_is_intrinsic())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_array_push_one(ctx: *mut AotContext, obj: u64, val: u64) -> u64 {
    unsafe {
        if let Some(aid) = v(obj).as_arr_id()
            && let Some(len) = (*ctx).heap().array_push_one_fast_no_limits(aid, v(val))
        {
            let boxed = box_usize(len);
            debug_assert_ne!(boxed, ARRAY_PUSH_MISS_SENTINEL);
            return boxed;
        }
        ARRAY_PUSH_MISS_SENTINEL
    }
}

#[inline(never)]
unsafe fn sje_rt_call_method_upval_1(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    method: JsValue,
    fid: FuncId,
    obj: u64,
    arg0: u64,
) -> u64 {
    unsafe {
        with_native_root(ctx, method, || {
            invoke_native_entry(ctx, entry, fid, obj, &arg0, 1)
        })
    }
}

#[inline(never)]
unsafe fn sje_rt_call_method_dispatch_1(
    ctx: *mut AotContext,
    obj: u64,
    method: JsValue,
    arg0: u64,
) -> u64 {
    unsafe { sje_rt_call_method_dispatch(ctx, obj, method, &arg0, 1, false) }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_call_method_slow_1(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    arg0: u64,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe { sje_rt_call_method_slow(ctx, obj, key_idx, &arg0, 1, proto_id, ic_idx) }
}

#[inline(never)]
unsafe fn sje_rt_call_method_upval_1_cached(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    method: JsValue,
    upvals: [u32; 4],
    obj: u64,
    arg0: u64,
) -> u64 {
    unsafe {
        with_native_root(ctx, method, || {
            invoke_native_entry_with_upvals(ctx, entry, upvals.as_ptr(), obj, &arg0, 1)
        })
    }
}

#[inline(always)]
unsafe fn try_store_method1_mru(
    ctx: *mut AotContext,
    packed_ic: u64,
    heap: &Heap,
    ic: &VmIc,
    method: JsValue,
    entry: NativeFnEntry,
) {
    if entry.arity == 1
        && !entry.has_upvalues()
        && let VmIc::ProtoRead {
            recv_shape,
            proto_oid,
            proto_shape,
            proto_slot,
            ..
        } = *ic
    {
        debug_assert!(!entry.ptr.is_null());
        debug_assert!(heap.proto_set_version != 0);
        unsafe {
            (*ctx).method1_mru = Method1Mru {
                packed_ic,
                gc_epoch: heap.gc_collections,
                proto_set_version: heap.proto_set_version,
                expected_method_bits: method.raw_bits(),
                fn_ptr: entry.ptr,
                recv_shape,
                proto_oid,
                proto_shape,
                proto_slot,
                stack_bytes: entry.stack_bytes,
            };
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_call_method_1_miss(
    ctx: *mut AotContext,
    obj: u64,
    method: JsValue,
    fid: FuncId,
    arg0: u64,
    packed_ic: u64,
    ic: &VmIc,
) -> u64 {
    unsafe {
        let heap = &*(*ctx).heap;
        let cl = heap.get_closure(fid);
        if let Some(entry) = lookup_native_entry_from_closure(ctx, cl) {
            if cl.upvalues.len() <= 4 {
                (*ctx).mru_method.store(heap.gc_collections, fid, entry, cl);
                if entry.has_upvalues() {
                    let upvals = (*ctx).mru_method.upvals;
                    return sje_rt_call_method_upval_1_cached(
                        ctx, entry, method, upvals, obj, arg0,
                    );
                }
                try_store_method1_mru(ctx, packed_ic, heap, ic, method, entry);
                return invoke_native_entry_1(ctx, entry, obj, arg0);
            }
            return sje_rt_call_method_upval_1(ctx, entry, method, fid, obj, arg0);
        }
        sje_rt_call_method_dispatch_1(ctx, obj, method, arg0)
    }
}

#[inline(never)]
unsafe fn sje_rt_call_method_1_fallback(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    arg0: u64,
    packed_ic: u64,
) -> u64 {
    unsafe {
        let proto_id = (packed_ic >> 32) as u32;
        let ic_idx = packed_ic as u32;
        let recv = v(obj);
        if let Some(oid) = recv.as_obj_id() {
            debug_assert!((proto_id as usize) < (*ctx).vm().prepared().module().functions.len());
            debug_assert!(
                (ic_idx as usize) < (*ctx).vm().prepared().vm_ics(proto_id as usize).len()
            );
            let heap = &*(*ctx).heap;
            let ic = &*(*(*ctx).vm_ics_ptrs.add(proto_id as usize)).add(ic_idx as usize);
            if let Some(method) = ic.get_prop_fast(heap, oid) {
                if let Some(fid) = method.as_func_id() {
                    let mru = &(*ctx).mru_method;
                    if mru.matches(fid, heap.gc_collections) {
                        let entry = mru.entry;
                        if (*ctx).native_stack_bytes.saturating_add(entry.stack_bytes)
                            <= MAX_NATIVE_STACK_BYTES
                        {
                            debug_assert!(!entry.ptr.is_null());
                            debug_assert_eq!(entry.has_upvalues(), mru.upval_len > 0);
                            if !entry.has_upvalues() {
                                try_store_method1_mru(ctx, packed_ic, heap, ic, method, entry);
                                return invoke_native_entry_1(ctx, entry, obj, arg0);
                            }
                            let upvals = mru.upvals;
                            return sje_rt_call_method_upval_1_cached(
                                ctx, entry, method, upvals, obj, arg0,
                            );
                        }
                    }
                    return sje_rt_call_method_1_miss(ctx, obj, method, fid, arg0, packed_ic, ic);
                }
                return sje_rt_call_method_dispatch_1(ctx, obj, method, arg0);
            }
        } else if let Some(aid) = recv.as_arr_id() {
            let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
            let heap = (*ctx).heap();
            if key == heap.well_known.push
                && let Some(len) = heap.array_push_one_fast_no_limits(aid, v(arg0))
            {
                return box_usize(len);
            }
        }
        sje_rt_call_method_slow_1(ctx, obj, key_idx, arg0, proto_id, ic_idx)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_call_method_1(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    arg0: u64,
    packed_ic: u64,
) -> u64 {
    unsafe {
        let mru = &(*ctx).method1_mru;
        if mru.packed_ic == packed_ic
            && let Some(oid) = v(obj).as_obj_id()
        {
            let heap = &*(*ctx).heap;
            if mru.gc_epoch == heap.gc_collections
                && mru.proto_set_version == heap.proto_set_version
                && heap.alloc_since_gc < heap.gc_threshold
            {
                let recv = heap.get_object(oid);
                if recv.shape_id == mru.recv_shape
                    && recv.prototype == JsValue::from_obj_id(mru.proto_oid)
                    && recv.is_fast_shape()
                {
                    let proto = heap.get_object(mru.proto_oid);
                    if proto.shape_id == mru.proto_shape
                        && proto.is_slot_backed()
                        && proto.get_slot(mru.proto_slot as usize).raw_bits()
                            == mru.expected_method_bits
                    {
                        let fn_ptr = mru.fn_ptr;
                        let stack_bytes = mru.stack_bytes;
                        let prev_stack = (*ctx).native_stack_bytes;
                        let next_stack = prev_stack.saturating_add(stack_bytes);
                        if next_stack <= MAX_NATIVE_STACK_BYTES {
                            debug_assert!(!fn_ptr.is_null());
                            let f: extern "C" fn(*mut AotContext, u64, u64) -> u64 =
                                std::mem::transmute(fn_ptr);
                            (*ctx).native_stack_bytes = next_stack;
                            let raw = f(ctx, obj, arg0);
                            (*ctx).native_stack_bytes = prev_stack;
                            return raw;
                        }
                    }
                }
            }
        }
        sje_rt_call_method_1_fallback(ctx, obj, key_idx, arg0, packed_ic)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_call_method(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    args_ptr: *const u64,
    argc: u32,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let recv = v(obj);
        if let Some(oid) = recv.as_obj_id() {
            debug_assert!((proto_id as usize) < (*ctx).vm().prepared().module().functions.len());
            debug_assert!(
                (ic_idx as usize) < (*ctx).vm().prepared().vm_ics(proto_id as usize).len()
            );
            let heap = &*(*ctx).heap;
            let ic = &*(*(*ctx).vm_ics_ptrs.add(proto_id as usize)).add(ic_idx as usize);
            if let Some(method) = ic.get_prop_fast(heap, oid) {
                if let Some(fid) = method.as_func_id() {
                    let mru = &(*ctx).mru_method;
                    if mru.matches(fid, heap.gc_collections) {
                        let entry = mru.entry;
                        if (*ctx).native_stack_bytes.saturating_add(entry.stack_bytes)
                            <= MAX_NATIVE_STACK_BYTES
                        {
                            debug_assert!(!entry.ptr.is_null());
                            debug_assert_eq!(entry.has_upvalues(), mru.upval_len > 0);
                            if entry.has_upvalues() {
                                let upvals = mru.upvals;
                                return with_native_root(ctx, method, || {
                                    invoke_native_entry_with_upvals(
                                        ctx,
                                        entry,
                                        upvals.as_ptr(),
                                        obj,
                                        args_ptr,
                                        argc,
                                    )
                                });
                            }
                            return invoke_native_entry_with_upvals(
                                ctx,
                                entry,
                                std::ptr::null(),
                                obj,
                                args_ptr,
                                argc,
                            );
                        }
                    }
                    let cl = heap.get_closure(fid);
                    if let Some(entry) = lookup_native_entry_from_closure(ctx, cl) {
                        if cl.upvalues.len() <= 4 {
                            (*ctx).mru_method.store(heap.gc_collections, fid, entry, cl);
                            let upvals = (*ctx).mru_method.upvals;
                            if entry.has_upvalues() {
                                return with_native_root(ctx, method, || {
                                    invoke_native_entry_with_upvals(
                                        ctx,
                                        entry,
                                        upvals.as_ptr(),
                                        obj,
                                        args_ptr,
                                        argc,
                                    )
                                });
                            }
                            return invoke_native_entry_with_upvals(
                                ctx,
                                entry,
                                std::ptr::null(),
                                obj,
                                args_ptr,
                                argc,
                            );
                        }
                        return with_native_root(ctx, method, || {
                            invoke_native_entry(ctx, entry, fid, obj, args_ptr, argc)
                        });
                    }
                }
                return sje_rt_call_method_dispatch(ctx, obj, method, args_ptr, argc, false);
            }
        } else if argc == 1
            && let Some(aid) = recv.as_arr_id()
        {
            let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
            let heap = (*ctx).heap();
            if key == heap.well_known.push
                && let Some(len) = heap.array_push_one_fast_no_limits(aid, v(*args_ptr))
            {
                return box_usize(len);
            }
        }
        sje_rt_call_method_slow(ctx, obj, key_idx, args_ptr, argc, proto_id, ic_idx)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_call_known(
    ctx: *mut AotContext,
    proto_id: u32,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let args = args_slice(args_ptr, argc);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = vm.call_proto(heap, proto_id, None, JsValue::UNDEFINED, args, None);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

/// Calls the top-level script function `proto_id` by its name, so that a call site whose
/// guard found the global binding changed runs the current value of the binding.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_call_known_by_name(
    ctx: *mut AotContext,
    proto_id: u32,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let args = args_slice(args_ptr, argc);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = vm.call_known_by_name(heap, proto_id, args);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

/// Returns `1` while the global binding of the name of the top-level function `proto_id`
/// holds that function, and records the check in the guard that native call sites read.
#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_known_bound(ctx: *mut AotContext, proto_id: u32) -> u32 {
    unsafe {
        let heap = (*ctx).heap();
        u32::from((*ctx).vm().prepared().known_function_bound(heap, proto_id))
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_call_spread(
    ctx: *mut AotContext,
    callee: u64,
    this_val: u64,
    args_arr: u64,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let args = match v(args_arr).as_arr_id() {
            Some(aid) => heap.get_array(aid).elements.clone(),
            None => Vec::new(),
        };
        let res = vm.invoke(heap, v(callee), v(this_val), &args);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_construct_spread(
    ctx: *mut AotContext,
    callee: u64,
    args_arr: u64,
) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let args = match v(args_arr).as_arr_id() {
            Some(aid) => heap.get_array(aid).elements.clone(),
            None => Vec::new(),
        };
        let res = vm.construct_value(heap, v(callee), &args);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[cold]
#[inline(never)]
unsafe fn sje_rt_construct_slow(
    ctx: *mut AotContext,
    callee_val: JsValue,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let args = args_slice(args_ptr, argc);
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = vm.construct_value(heap, callee_val, args);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

#[inline]
unsafe fn try_construct_pure_ctor_fast(
    ctx: *mut AotContext,
    fid: FuncId,
    args_ptr: *const u64,
    argc: u32,
) -> Option<u64> {
    unsafe {
        let (ctor_idx, mut proto_opt) = {
            let cl = (&*(*ctx).heap).get_closure(fid);
            if cl.is_arrow
                || cl.is_derived
                || cl.field_init.is_some()
                || cl.bound_this.is_some()
                || cl.module_exports.is_some()
                || !cl.upvalues.is_empty()
                || cl.prototype_value.is_some()
            {
                return None;
            }
            let idx = (&*(*ctx).vm).prepared().pure_ctor_idx(cl.proto_id as usize);
            if idx == NO_PURE_CTOR {
                return None;
            }
            (idx, cl.prototype)
        };
        // Poll GC before allocating so the new object never needs a native root
        // frame; the caller has already rooted `callee` (`fid`) and `args`.
        if (*(*ctx).heap).alloc_since_gc >= (*(*ctx).heap).gc_threshold {
            run_gc_safepoint(ctx);
            proto_opt = (&*(*ctx).heap).get_closure(fid).prototype;
        }
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let fast = vm.pure_ctor_mut(ctor_idx as usize);
        let (proto_obj, final_shape_id) = if let Some(proto_obj) = proto_opt
            && fast.proto_set_version == heap.proto_set_version
            && fast.expected_proto == proto_obj
        {
            (proto_obj, fast.final_shape_id)
        } else {
            let Some(cached) = fast.prepare_cache_slow(heap, fid) else {
                // `closure_prototype(fid)` inside `prepare_cache_slow` may have
                // grown `heap.fast_objects` before prototype validation rejected
                // the fast path.
                (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
                return None;
            };
            cached
        };
        let args = args_slice(args_ptr, argc);
        let inst = fast.alloc_instance(heap, proto_obj, final_shape_id, args);
        (*ctx).pure_ctor_mru = PureCtorMruCache {
            gc_epoch: heap.gc_collections,
            proto_set_version: heap.proto_set_version,
            fid: fid.0,
            expected_proto: proto_obj,
            final_shape_id,
            field_count: fast.field_count,
            all_identity_args: fast.all_identity_args,
        };
        (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
        Some(JsValue::from_obj_id(inst).raw_bits())
    }
}

#[inline(never)]
unsafe fn sje_rt_construct_miss(
    ctx: *mut AotContext,
    callee_val: JsValue,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        if let Some(fid) = callee_val.as_func_id()
            && (&*(*ctx).heap).get_closure(fid).is_constructor
        {
            if let Some(raw) = try_construct_pure_ctor_fast(ctx, fid, args_ptr, argc) {
                return raw;
            }
            if let Some((entry, proto_opt)) = lookup_native_construct_entry(ctx, fid) {
                let inst = {
                    let heap = (*ctx).heap();
                    let proto_obj = match proto_opt {
                        Some(p) => p,
                        None => heap.closure_prototype(fid),
                    };
                    let inst = heap.alloc_object_with_proto(Some(proto_obj));
                    (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
                    inst
                };
                let inst_val = JsValue::from_obj_id(inst);
                let raw = with_native_root(ctx, inst_val, || {
                    invoke_native_entry(ctx, entry, fid, inst_val.raw_bits(), args_ptr, argc)
                });
                if raw == EXCEPTION_SENTINEL {
                    return EXCEPTION_SENTINEL;
                }
                return if v(raw).is_object_like() {
                    raw
                } else {
                    inst_val.raw_bits()
                };
            }
        }
        sje_rt_construct_slow(ctx, callee_val, args_ptr, argc)
    }
}

#[inline(never)]
unsafe fn sje_rt_construct_1_miss(ctx: *mut AotContext, callee: u64, a0: u64) -> u64 {
    let args = [a0];
    unsafe { sje_rt_construct_miss(ctx, v(callee), args.as_ptr(), 1) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_construct_1(ctx: *mut AotContext, callee: u64, a0: u64) -> u64 {
    unsafe {
        let callee_val = v(callee);
        if let Some(fid) = callee_val.as_func_id() {
            let mru = (*ctx).pure_ctor_mru;
            let heap = (*ctx).heap();
            debug_assert!(!heap.has_execution_limits());
            if mru.fid == fid.0
                && mru.all_identity_args
                && mru.field_count == 1
                && heap.alloc_since_gc < heap.gc_threshold
                && mru.gc_epoch == heap.gc_collections
                && mru.proto_set_version == heap.proto_set_version
                && heap.get_closure(fid).prototype == Some(mru.expected_proto)
            {
                let (inst, grew) = heap.alloc_object_with_shape_inline_fixed_no_limits(
                    Some(mru.expected_proto),
                    mru.final_shape_id,
                    [v(a0)],
                );
                if grew {
                    (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
                }
                debug_assert_eq!((*ctx).fast_objects_ptr, heap.fast_objects.as_ptr());
                return JsValue::from_obj_id(inst).raw_bits();
            }
        }
        sje_rt_construct_1_miss(ctx, callee, a0)
    }
}

#[inline(never)]
unsafe fn sje_rt_construct_2_miss(ctx: *mut AotContext, callee: u64, a0: u64, a1: u64) -> u64 {
    let args = [a0, a1];
    unsafe { sje_rt_construct_miss(ctx, v(callee), args.as_ptr(), 2) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_construct_2(
    ctx: *mut AotContext,
    callee: u64,
    a0: u64,
    a1: u64,
) -> u64 {
    unsafe {
        let callee_val = v(callee);
        if let Some(fid) = callee_val.as_func_id() {
            let mru = (*ctx).pure_ctor_mru;
            let heap = (*ctx).heap();
            debug_assert!(!heap.has_execution_limits());
            if mru.fid == fid.0
                && mru.all_identity_args
                && mru.field_count == 2
                && heap.alloc_since_gc < heap.gc_threshold
                && mru.gc_epoch == heap.gc_collections
                && mru.proto_set_version == heap.proto_set_version
                && heap.get_closure(fid).prototype == Some(mru.expected_proto)
            {
                let (inst, grew) = heap.alloc_object_with_shape_inline_fixed_no_limits(
                    Some(mru.expected_proto),
                    mru.final_shape_id,
                    [v(a0), v(a1)],
                );
                if grew {
                    (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
                }
                debug_assert_eq!((*ctx).fast_objects_ptr, heap.fast_objects.as_ptr());
                return JsValue::from_obj_id(inst).raw_bits();
            }
        }
        sje_rt_construct_2_miss(ctx, callee, a0, a1)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_construct(
    ctx: *mut AotContext,
    callee: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let callee_val = v(callee);
        if let Some(fid) = callee_val.as_func_id() {
            let mru = (*ctx).pure_ctor_mru;
            let count = mru.field_count as usize;
            let heap = (*ctx).heap();
            debug_assert!(!heap.has_execution_limits());
            if mru.fid == fid.0
                && mru.all_identity_args
                && count > 0
                && (argc as usize) >= count
                && heap.alloc_since_gc < heap.gc_threshold
                && mru.gc_epoch == heap.gc_collections
                && mru.proto_set_version == heap.proto_set_version
                && heap.get_closure(fid).prototype == Some(mru.expected_proto)
            {
                let args = args_slice(args_ptr, mru.field_count as u32);
                let (inst, grew) = heap.alloc_object_with_shape_inline_no_limits(
                    Some(mru.expected_proto),
                    mru.final_shape_id,
                    args,
                );
                if grew {
                    (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
                }
                debug_assert_eq!((*ctx).fast_objects_ptr, heap.fast_objects.as_ptr());
                return JsValue::from_obj_id(inst).raw_bits();
            }
        }
        sje_rt_construct_miss(ctx, callee_val, args_ptr, argc)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sje_rt_throw(ctx: *mut AotContext, val: u64) -> u64 {
    unsafe {
        (*ctx).last_error = Some(JsError::Thrown(v(val)));
        EXCEPTION_SENTINEL
    }
}
