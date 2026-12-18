//! Runtime trampoline helpers callable from Cranelift-generated native code.

use std::slice;

use sje_runtime::{
    FastArrayView, FastObjectView, Heap, JsClosure, JsError, JsInvoker, JsResult, NativeRootFrame,
    ShapeIc,
};
use sje_value::{FuncId, JsValue, StrId};
use sje_vm::Vm;

use crate::codegen::MAX_DIRECT_ARITY;

/// Sentinel returned by native code and helpers to signal a pending exception
/// stored in [`AotContext::last_error`].
pub const EXCEPTION_SENTINEL: u64 = JsValue::EMPTY.raw_bits();

/// Maximum nested native helper-dispatched calls before falling back to [`Vm`]
/// to preserve deep JavaScript recursion limits without risking host stack overflow.
const MAX_NATIVE_DEPTH: u32 = 256;

const _: () = {
    assert!(MAX_DIRECT_ARITY == 4);
};

/// Compiled native entry point and declared fixed parameter count for a module function.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeFnEntry {
    pub ptr: *const u8,
    pub arity: u16,
}

#[repr(C)]
struct SingleNativeRoot {
    header: NativeRootFrame,
    value: u64,
}

const _: () = {
    assert!(
        core::mem::offset_of!(SingleNativeRoot, value) == core::mem::size_of::<NativeRootFrame>()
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

/// Execution context passed as the first argument to every Cranelift-compiled function.
///
/// Field layout is fixed (`#[repr(C)]`) because Cranelift-generated code loads
/// `consts_ptr`, `fast_arrays_ptr`, `fast_objects_ptr`, and `ics_ptrs` directly
/// at constant byte offsets from `ctx`.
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
    pub last_error: Option<JsError>,
    pub native_fns_ptr: *const NativeFnEntry,
    pub native_fns_len: usize,
    pub native_depth: u32,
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
    /// operation that may grow `Heap::fast_arrays`, `Heap::fast_objects`, or
    /// `Vm::prepared` (for example via `eval` or `Function`).
    #[inline(always)]
    pub(crate) unsafe fn refresh_views(&mut self) {
        let heap = unsafe { &*self.heap };
        let vm = unsafe { &*self.vm };
        self.consts_ptr = vm.prepared.consts.as_ptr() as *const u64;
        self.str_ids_ptr = vm.prepared.str_ids.as_ptr() as *const u32;
        self.fast_arrays_ptr = heap.fast_arrays.as_ptr();
        self.fast_objects_ptr = heap.fast_objects.as_ptr();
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

/// Lists all runtime helper `(symbol_name, fn_ptr)` pairs registered with Cranelift JIT.
pub fn runtime_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sje_rt_add", sje_rt_add as *const u8),
        ("sje_rt_sub", sje_rt_sub as *const u8),
        ("sje_rt_mul", sje_rt_mul as *const u8),
        ("sje_rt_div", sje_rt_div as *const u8),
        ("sje_rt_rem", sje_rt_rem as *const u8),
        ("sje_rt_pow", sje_rt_pow as *const u8),
        ("sje_rt_neg", sje_rt_neg as *const u8),
        ("sje_rt_bit_not", sje_rt_bit_not as *const u8),
        ("sje_rt_bit_and", sje_rt_bit_and as *const u8),
        ("sje_rt_bit_or", sje_rt_bit_or as *const u8),
        ("sje_rt_bit_xor", sje_rt_bit_xor as *const u8),
        ("sje_rt_shl", sje_rt_shl as *const u8),
        ("sje_rt_shr", sje_rt_shr as *const u8),
        ("sje_rt_ushr", sje_rt_ushr as *const u8),
        ("sje_rt_inc", sje_rt_inc as *const u8),
        ("sje_rt_dec", sje_rt_dec as *const u8),
        ("sje_rt_to_number", sje_rt_to_number as *const u8),
        ("sje_rt_to_string", sje_rt_to_string as *const u8),
        ("sje_rt_to_boolean", sje_rt_to_boolean as *const u8),
        ("sje_rt_typeof", sje_rt_typeof as *const u8),
        ("sje_rt_strict_eq", sje_rt_strict_eq as *const u8),
        ("sje_rt_eq", sje_rt_eq as *const u8),
        ("sje_rt_lt", sje_rt_lt as *const u8),
        ("sje_rt_le", sje_rt_le as *const u8),
        ("sje_rt_in", sje_rt_in as *const u8),
        ("sje_rt_instanceof", sje_rt_instanceof as *const u8),
        ("sje_rt_get_global", sje_rt_get_global as *const u8),
        ("sje_rt_set_global", sje_rt_set_global as *const u8),
        ("sje_rt_new_object", sje_rt_new_object as *const u8),
        ("sje_rt_new_array", sje_rt_new_array as *const u8),
        ("sje_rt_array_push", sje_rt_array_push as *const u8),
        ("sje_rt_array_spread", sje_rt_array_spread as *const u8),
        ("sje_rt_object_spread", sje_rt_object_spread as *const u8),
        ("sje_rt_get_prop", sje_rt_get_prop as *const u8),
        ("sje_rt_set_prop", sje_rt_set_prop as *const u8),
        ("sje_rt_get_elem", sje_rt_get_elem as *const u8),
        ("sje_rt_set_elem", sje_rt_set_elem as *const u8),
        (
            "sje_rt_define_own_prop",
            sje_rt_define_own_prop as *const u8,
        ),
        (
            "sje_rt_define_data_prop",
            sje_rt_define_data_prop as *const u8,
        ),
        ("sje_rt_delete_elem", sje_rt_delete_elem as *const u8),
        ("sje_rt_object_keys", sje_rt_object_keys as *const u8),
        ("sje_rt_set_proto", sje_rt_set_proto as *const u8),
        (
            "sje_rt_define_accessor",
            sje_rt_define_accessor as *const u8,
        ),
        ("sje_rt_make_closure", sje_rt_make_closure as *const u8),
        ("sje_rt_call", sje_rt_call as *const u8),
        ("sje_rt_call_method", sje_rt_call_method as *const u8),
        ("sje_rt_call_known", sje_rt_call_known as *const u8),
        ("sje_rt_call_spread", sje_rt_call_spread as *const u8),
        ("sje_rt_construct", sje_rt_construct as *const u8),
        ("sje_rt_throw", sje_rt_throw as *const u8),
    ]
}

#[inline(always)]
fn v(bits: u64) -> JsValue {
    JsValue::from_raw_bits(bits)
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

unsafe extern "C" fn sje_rt_add(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    let va = v(a);
    let vb = v(b);
    if va.is_number() && vb.is_number() {
        return va.add_numbers(vb).raw_bits();
    }
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.add_checked(vm, va, vb);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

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

unsafe extern "C" fn sje_rt_inc(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let val = v(a);
        let res = if let Some(bid) = val.as_bigint_id() {
            let next = heap.get_bigint(bid) + 1;
            Ok(JsValue::from_bigint_id(heap.alloc_bigint(next)))
        } else {
            heap.to_number_checked(vm, val)
                .map(|n| JsValue::from_f64(n + 1.0))
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_dec(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let val = v(a);
        let res = if let Some(bid) = val.as_bigint_id() {
            let next = heap.get_bigint(bid) - 1;
            Ok(JsValue::from_bigint_id(heap.alloc_bigint(next)))
        } else {
            heap.to_number_checked(vm, val)
                .map(|n| JsValue::from_f64(n - 1.0))
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_to_number(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.to_number_checked(vm, v(a)).map(JsValue::from_number);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_to_string(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap.to_string_checked(vm, v(a)).map(JsValue::from_str_id);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_to_boolean(ctx: *mut AotContext, a: u64) -> u64 {
    unsafe { (*ctx).heap().to_boolean(v(a)) as u64 }
}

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

unsafe extern "C" fn sje_rt_strict_eq(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    unsafe { (*ctx).heap().strict_eq(v(a), v(b)) as u64 }
}

unsafe extern "C" fn sje_rt_eq(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    unsafe { (*ctx).heap().abstract_eq(v(a), v(b)) as u64 }
}

unsafe extern "C" fn sje_rt_lt(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    unsafe { (*ctx).heap().less_than(v(a), v(b)) as u64 }
}

unsafe extern "C" fn sje_rt_le(ctx: *mut AotContext, a: u64, b: u64) -> u64 {
    unsafe { (*ctx).heap().less_eq(v(a), v(b)) as u64 }
}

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

unsafe extern "C" fn sje_rt_get_global(ctx: *mut AotContext, name_idx: u32) -> u64 {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(name_idx as usize));
        let res = match (*ctx).heap().get_global(key) {
            Some(val) => Ok(val),
            None => Err(JsError::reference_error(format!(
                "{} is not defined",
                (*ctx).heap().get_str(key)
            ))),
        };
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_set_global(ctx: *mut AotContext, name_idx: u32, val: u64) {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(name_idx as usize));
        (*ctx).heap().set_global_by_id(key, v(val));
    }
}

unsafe extern "C" fn sje_rt_new_object(ctx: *mut AotContext, cap: u32) -> u64 {
    unsafe {
        let id = (*ctx).heap().alloc_object_with_capacity(cap as usize);
        (*ctx).refresh_views();
        JsValue::from_obj_id(id).raw_bits()
    }
}

unsafe extern "C" fn sje_rt_new_array(ctx: *mut AotContext, ptr: *const u64, count: u32) -> u64 {
    unsafe {
        let elems = args_slice(ptr, count).to_vec();
        let id = (*ctx).heap().alloc_array(elems);
        (*ctx).refresh_views();
        JsValue::from_arr_id(id).raw_bits()
    }
}

unsafe extern "C" fn sje_rt_array_push(ctx: *mut AotContext, arr: u64, val: u64) {
    unsafe {
        if let Some(aid) = v(arr).as_arr_id() {
            let heap = (*ctx).heap();
            heap.get_array_mut(aid).elements.push(v(val));
            heap.sync_array_view(aid);
        }
    }
}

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

unsafe extern "C" fn sje_rt_get_prop(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        let vm = (*ctx).vm();
        let mut ic = vm.prepared.ics[proto_id as usize][ic_idx as usize];
        let res = (*ctx)
            .heap()
            .get_property_ic_invoker(vm, v(obj), key, &mut ic);
        vm.prepared.ics[proto_id as usize][ic_idx as usize] = ic;
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_set_prop(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    val: u64,
    proto_id: u32,
    ic_idx: u32,
) -> u64 {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        let vm = (*ctx).vm();
        let mut ic = vm.prepared.ics[proto_id as usize][ic_idx as usize];
        let res = (*ctx)
            .heap()
            .set_property_ic_invoker(vm, v(obj), key, v(val), &mut ic)
            .map(|()| JsValue::UNDEFINED);
        vm.prepared.ics[proto_id as usize][ic_idx as usize] = ic;
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_get_elem(ctx: *mut AotContext, obj: u64, key: u64) -> u64 {
    unsafe {
        let vm = (*ctx).vm();
        let res = (*ctx).heap().get_element_invoker(vm, v(obj), v(key));
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_set_elem(ctx: *mut AotContext, obj: u64, key: u64, val: u64) -> u64 {
    unsafe {
        let vm = (*ctx).vm();
        let res = (*ctx)
            .heap()
            .set_element_invoker(vm, v(obj), v(key), v(val))
            .map(|()| JsValue::UNDEFINED);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_define_own_prop(
    ctx: *mut AotContext,
    obj: u64,
    key_idx: u32,
    val: u64,
) -> u64 {
    unsafe {
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap
            .create_data_property_str(vm, v(obj), key, v(val))
            .map(|()| JsValue::UNDEFINED);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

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

unsafe extern "C" fn sje_rt_delete_elem(ctx: *mut AotContext, obj: u64, key: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = heap
            .delete_element_invoker(vm, v(obj), v(key))
            .map(JsValue::from_bool);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_object_keys(ctx: *mut AotContext, obj: u64) -> u64 {
    unsafe {
        let heap = (*ctx).heap();
        let target = v(obj);
        let keys: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
            heap.object_own_keys_mut(oid)
                .into_iter()
                .map(JsValue::from_str_id)
                .collect()
        } else if let Some(aid) = target.as_arr_id() {
            let len = heap.get_array(aid).elements.len();
            (0..len)
                .map(|i| JsValue::from_str_id(heap.alloc_string(i.to_string())))
                .collect()
        } else {
            Vec::new()
        };
        let id = heap.alloc_array(keys);
        (*ctx).refresh_views();
        JsValue::from_arr_id(id).raw_bits()
    }
}

unsafe extern "C" fn sje_rt_set_proto(ctx: *mut AotContext, obj: u64, proto: u64) {
    unsafe {
        if let (Some(oid), Some(pid)) = (v(obj).as_obj_id(), v(proto).as_obj_id()) {
            (*ctx).heap().get_object_mut(oid).prototype = Some(pid);
        }
    }
}

unsafe extern "C" fn sje_rt_define_accessor(
    ctx: *mut AotContext,
    obj: u64,
    key: u64,
    func: u64,
    is_setter: u32,
) {
    unsafe {
        if let Some(oid) = v(obj).as_obj_id() {
            let heap = (*ctx).heap();
            let pkey = heap.to_prop_key(v(key));
            heap.object_define_accessor(oid, pkey, v(func), is_setter != 0);
            (*ctx).refresh_views();
        }
    }
}

unsafe extern "C" fn sje_rt_make_closure(
    ctx: *mut AotContext,
    proto_id: u32,
    this_val: u64,
) -> u64 {
    unsafe {
        let vm = (*ctx).vm();
        let child = &vm.prepared.module.functions[proto_id as usize];
        let name = vm.prepared.str_ids[child.name_str as usize];
        let arity = child.arity;
        let is_arrow = child.is_arrow;
        let bound_this = if is_arrow { Some(v(this_val)) } else { None };
        let fid = (*ctx).heap().alloc_closure(JsClosure {
            proto_id,
            upvalues: Default::default(),
            name,
            arity,
            prototype: None,
            bound_this,
            is_arrow,
            extra_props: None,
            home_object: None,
            super_ctor: None,
            field_init: None,
            module_exports: None,
        });
        JsValue::from_func_id(fid).raw_bits()
    }
}

#[inline(always)]
fn arg_bits(args: &[JsValue], idx: usize) -> u64 {
    args.get(idx)
        .copied()
        .unwrap_or(JsValue::UNDEFINED)
        .raw_bits()
}

#[inline(always)]
unsafe fn lookup_native_entry(
    ctx: *mut AotContext,
    callee_fid: FuncId,
    for_construct: bool,
) -> Option<NativeFnEntry> {
    if unsafe { (*ctx).native_depth } >= MAX_NATIVE_DEPTH {
        return None;
    }
    let cl = unsafe { (*(*ctx).heap).get_closure(callee_fid) };
    if cl.bound_this.is_some() || cl.module_exports.is_some() || !cl.upvalues.is_empty() {
        return None;
    }
    if for_construct && (cl.super_ctor.is_some() || cl.field_init.is_some()) {
        return None;
    }
    let idx = cl.proto_id as usize;
    if idx >= unsafe { (*ctx).native_fns_len } {
        return None;
    }
    let entry = unsafe { *(*ctx).native_fns_ptr.add(idx) };
    if entry.ptr.is_null() || entry.arity > MAX_DIRECT_ARITY {
        return None;
    }
    Some(entry)
}

#[inline]
unsafe fn invoke_native_entry(
    ctx: *mut AotContext,
    entry: NativeFnEntry,
    this_val: u64,
    args: &[JsValue],
) -> u64 {
    let depth = unsafe { (*ctx).native_depth };
    unsafe { (*ctx).native_depth = depth + 1 };
    let raw = match entry.arity {
        0 => {
            let f: extern "C" fn(*mut AotContext, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val)
        }
        1 => {
            let f: extern "C" fn(*mut AotContext, u64, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val, arg_bits(args, 0))
        }
        2 => {
            let f: extern "C" fn(*mut AotContext, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(ctx, this_val, arg_bits(args, 0), arg_bits(args, 1))
        }
        3 => {
            let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(
                ctx,
                this_val,
                arg_bits(args, 0),
                arg_bits(args, 1),
                arg_bits(args, 2),
            )
        }
        4 => {
            let f: extern "C" fn(*mut AotContext, u64, u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(entry.ptr) };
            f(
                ctx,
                this_val,
                arg_bits(args, 0),
                arg_bits(args, 1),
                arg_bits(args, 2),
                arg_bits(args, 3),
            )
        }
        _ => unreachable!("validated by lookup_native_entry"),
    };
    unsafe { (*ctx).native_depth = depth };
    raw
}

#[inline]
unsafe fn try_call_native(
    ctx: *mut AotContext,
    callee_fid: FuncId,
    this_val: u64,
    args: &[JsValue],
) -> Option<u64> {
    let entry = unsafe { lookup_native_entry(ctx, callee_fid, false) }?;
    Some(unsafe { invoke_native_entry(ctx, entry, this_val, args) })
}

unsafe extern "C" fn sje_rt_call(
    ctx: *mut AotContext,
    callee: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let args = args_slice(args_ptr, argc);
        let callee_val = v(callee);
        if let Some(fid) = callee_val.as_func_id()
            && let Some(raw) = try_call_native(ctx, fid, JsValue::UNDEFINED.raw_bits(), args)
        {
            return raw;
        }
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = vm.invoke(heap, callee_val, JsValue::UNDEFINED, args);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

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
        let key = StrId(*(*ctx).str_ids_ptr.add(key_idx as usize));
        let recv = v(obj);
        let method = {
            let heap = (*ctx).heap();
            let vm = (*ctx).vm();
            let mut ic = vm.prepared.ics[proto_id as usize][ic_idx as usize];
            let res = heap.get_property_ic_invoker(vm, recv, key, &mut ic);
            vm.prepared.ics[proto_id as usize][ic_idx as usize] = ic;
            match res {
                Ok(m) => m,
                Err(e) => {
                    (*ctx).refresh_views();
                    (*ctx).last_error = Some(e);
                    return EXCEPTION_SENTINEL;
                }
            }
        };
        let args = args_slice(args_ptr, argc);
        if let Some(fid) = method.as_func_id()
            && let Some(entry) = lookup_native_entry(ctx, fid, false)
        {
            (*ctx).refresh_views();
            return invoke_native_entry(ctx, entry, obj, args);
        }
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = vm.invoke(heap, method, recv, args);
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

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

unsafe extern "C" fn sje_rt_construct(
    ctx: *mut AotContext,
    callee: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    unsafe {
        let args = args_slice(args_ptr, argc);
        let callee_val = v(callee);
        if let Some(fid) = callee_val.as_func_id() {
            if let Some(entry) = lookup_native_entry(ctx, fid, true) {
                let inst = {
                    let heap = (*ctx).heap();
                    let proto_obj = heap.closure_prototype(fid);
                    let inst = heap.alloc_object_with_proto(Some(proto_obj));
                    (*ctx).fast_objects_ptr = heap.fast_objects.as_ptr();
                    inst
                };
                let inst_val = JsValue::from_obj_id(inst);
                let raw = with_native_root(ctx, inst_val, || {
                    invoke_native_entry(ctx, entry, inst_val.raw_bits(), args)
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
            let heap = (*ctx).heap();
            let vm = (*ctx).vm();
            let proto_obj = heap.closure_prototype(fid);
            let inst = heap.alloc_object_with_proto(Some(proto_obj));
            let cl_proto = heap.get_closure(fid).proto_id;
            let has_super = heap.get_closure(fid).super_ctor.is_some();
            let field_init = heap.get_closure(fid).field_init;
            let init_res = if !has_super && let Some(fi) = field_init {
                vm.invoke(heap, fi, JsValue::from_obj_id(inst), &[])
                    .map(|_| ())
            } else {
                Ok(())
            };
            let res = match init_res {
                Ok(()) => vm.call_proto(
                    heap,
                    cl_proto,
                    Some(fid),
                    JsValue::from_obj_id(inst),
                    args,
                    Some(inst),
                ),
                Err(e) => Err(e),
            };
            (*ctx).refresh_views();
            return (*ctx).finish(res);
        }
        let heap = (*ctx).heap();
        let vm = (*ctx).vm();
        let res = if let Some(oid) = callee_val.as_obj_id()
            && heap.is_proxy_obj(oid)
        {
            heap.proxy_construct(vm, oid, args, callee_val)
        } else if let Some(oid) = callee_val.as_obj_id()
            && {
                let no_ctor = heap.intern("__no_construct__");
                heap.get_object_prop(oid, no_ctor).as_bool() == Some(true)
            }
        {
            Err(JsError::type_error("Target is not a constructor"))
        } else {
            vm.invoke(heap, callee_val, JsValue::UNDEFINED, args)
        };
        (*ctx).refresh_views();
        (*ctx).finish(res)
    }
}

unsafe extern "C" fn sje_rt_throw(ctx: *mut AotContext, val: u64) -> u64 {
    unsafe {
        (*ctx).last_error = Some(JsError::Thrown(v(val)));
        EXCEPTION_SENTINEL
    }
}
