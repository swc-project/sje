//! `Array.fromAsync`.
//!
//! The steps run as the async closure of `AsyncFunctionStart`. Each `Await` attaches
//! native continuations to a promise. The continuations keep the loop state in a
//! hidden state object.

use sje_value::{JsValue, ObjId};

use super::{
    error_to_js_value,
    promise::{alloc_closure, arg, state_get, state_set},
};
use crate::{
    array_proto,
    error::{JsError, JsResult},
    exotic::PromiseReaction,
    heap::{Heap, JsInvoker, NativeFn, PropKey},
};

const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
const MAX_ARRAY_LENGTH: u64 = u32::MAX as u64;

/// `Array.fromAsync(asyncItems [, mapper [, thisArg]])`.
pub(crate) fn array_from_async(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pid = heap.alloc_promise();
    let state = heap.alloc_object();
    let mark = heap.push_gc_roots(&[JsValue::from_obj_id(pid), JsValue::from_obj_id(state)]);
    state_set(heap, state, "__pid__", JsValue::from_obj_id(pid));
    if let Err(e) = start(heap, invoker, state, this_val, args) {
        reject(heap, state, e);
    }
    heap.truncate_gc_roots(mark);
    Ok(JsValue::from_obj_id(pid))
}

/// Runs the steps of the async closure up to its first `Await`.
fn start(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: ObjId,
    c: JsValue,
    args: &[JsValue],
) -> JsResult<()> {
    let items = arg(args, 0);
    let mapper = arg(args, 1);
    if !mapper.is_undefined() && !heap.is_callable_val(mapper) {
        return Err(JsError::type_error(
            "Array.fromAsync: mapper is not a function",
        ));
    }
    state_set(heap, state, "__map__", mapper);
    state_set(heap, state, "__this__", arg(args, 2));
    state_set(heap, state, "__k__", JsValue::from_i32(0));

    let sym_async = heap.well_known_symbols.async_iterator;
    let using_async = get_method(heap, invoker, items, PropKey::Sym(sym_async))?;
    let using_sync = match using_async {
        Some(_) => None,
        None => {
            let sym_iter = heap.well_known_symbols.iterator;
            get_method(heap, invoker, items, PropKey::Sym(sym_iter))?
        }
    };

    let iterator = match (using_async, using_sync) {
        (Some(method), _) => Some(get_iterator_from_method(heap, invoker, items, method)?),
        (None, Some(method)) => {
            let sync_iter = get_iterator_from_method(heap, invoker, items, method)?;
            Some(heap.create_async_from_sync_iterator(invoker, sync_iter)?)
        }
        (None, None) => None,
    };

    if let Some(iterator) = iterator {
        state_set(heap, state, "__iter__", iterator);
        let k_next = heap.intern("next");
        let next = heap.get_property_invoker(invoker, iterator, k_next)?;
        state_set(heap, state, "__next__", next);
        let a = construct_target(heap, invoker, c, None)?;
        state_set(heap, state, "__a__", a);
        return iterator_step(heap, invoker, state);
    }

    // `asyncItems` is neither async iterable nor iterable, so it is array-like.
    let len = array_proto::length_of_array_like(heap, invoker, items)?;
    state_set(heap, state, "__src__", items);
    state_set(heap, state, "__len__", JsValue::from_number(len as f64));
    let a = construct_target(heap, invoker, c, Some(len))?;
    state_set(heap, state, "__a__", a);
    array_like_step(heap, invoker, state)
}

/// `GetMethod(v, key)`.
fn get_method(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    v: JsValue,
    key: PropKey,
) -> JsResult<Option<JsValue>> {
    let f = heap.get_prop_key_invoker(invoker, v, key)?;
    if f.is_nullish() {
        return Ok(None);
    }
    if !heap.is_callable_val(f) {
        return Err(JsError::type_error("iterator method is not a function"));
    }
    Ok(Some(f))
}

/// The iterator of `GetIteratorFromMethod(obj, method)`.
fn get_iterator_from_method(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    obj: JsValue,
    method: JsValue,
) -> JsResult<JsValue> {
    let iterator = invoker.invoke(heap, method, obj, &[])?;
    if !iterator.is_object_like() {
        return Err(JsError::type_error(
            "Result of the iterator method is not an object",
        ));
    }
    Ok(iterator)
}

/// `Construct(C)` or `Construct(C, « len »)` when `C` is a constructor, else `ArrayCreate`.
fn construct_target(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    c: JsValue,
    len: Option<u64>,
) -> JsResult<JsValue> {
    let is_intrinsic_array = heap
        .array_ctor
        .is_some_and(|a| c == JsValue::from_obj_id(a));
    if heap.is_constructor_val(c) && !is_intrinsic_array {
        let args = len.map(|l| JsValue::from_number(l as f64));
        return invoker.construct_value(heap, c, args.as_slice());
    }
    if len.is_some_and(|l| l > MAX_ARRAY_LENGTH) {
        return Err(JsError::range_error("Invalid array length"));
    }
    // The elements are defined in order and `length` is set at the end, so an empty
    // array is the same as `ArrayCreate(len)`.
    Ok(JsValue::from_arr_id(heap.alloc_array(Vec::new())))
}

fn get_k(heap: &mut Heap, state: ObjId) -> f64 {
    let k = state_get(heap, JsValue::from_obj_id(state), "__k__");
    heap.to_number(k)
}

fn is_iterator_mode(heap: &mut Heap, state: ObjId) -> bool {
    !state_get(heap, JsValue::from_obj_id(state), "__iter__").is_undefined()
}

/// Rejects the result promise with `err`.
fn reject(heap: &mut Heap, state: ObjId, err: JsError) {
    let ev = error_to_js_value(heap, err);
    reject_value(heap, state, ev);
}

fn reject_value(heap: &mut Heap, state: ObjId, reason: JsValue) {
    if let Some(pid) = state_get(heap, JsValue::from_obj_id(state), "__pid__").as_obj_id() {
        heap.reject_promise(pid, reason);
    }
}

/// Sets `A.length` to `len` and resolves the result promise with `A`.
fn finish(heap: &mut Heap, invoker: &mut dyn JsInvoker, state: ObjId, len: u64) -> JsResult<()> {
    let a = state_get(heap, JsValue::from_obj_id(state), "__a__");
    array_proto::set_length(heap, invoker, a, len)?;
    let Some(pid) = state_get(heap, JsValue::from_obj_id(state), "__pid__").as_obj_id() else {
        return Ok(());
    };
    heap.resolve_promise(invoker, pid, a)
}

/// `Await(v)`: continues with `on_fulfilled` or `on_rejected` and the settled value.
fn await_value(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: ObjId,
    v: JsValue,
    on_fulfilled: NativeFn,
    on_rejected: NativeFn,
) -> JsResult<()> {
    let p = heap.promise_resolve_value(invoker, v)?;
    let mark = heap.push_gc_root(JsValue::from_obj_id(p));
    let on_fulfilled = alloc_closure(heap, on_fulfilled, state, 1);
    heap.push_gc_root(on_fulfilled);
    let on_rejected = alloc_closure(heap, on_rejected, state, 1);
    heap.push_gc_root(on_rejected);
    let target_promise = heap.alloc_promise();
    heap.attach_promise_reaction(
        p,
        PromiseReaction::Then {
            on_fulfilled: Some(on_fulfilled),
            on_rejected: Some(on_rejected),
            target_promise,
        },
    );
    heap.truncate_gc_roots(mark);
    Ok(())
}

/// Runs a continuation. An abrupt completion rejects the result promise.
fn continue_with(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    f: impl FnOnce(&mut Heap, &mut dyn JsInvoker, ObjId) -> JsResult<()>,
) -> JsResult<JsValue> {
    let Some(state) = state.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let mark = heap.push_gc_root(JsValue::from_obj_id(state));
    if let Err(e) = f(heap, invoker, state) {
        reject(heap, state, e);
    }
    heap.truncate_gc_roots(mark);
    Ok(JsValue::UNDEFINED)
}

// ----------------------------------------------------------------------------
// Iterator path
// ----------------------------------------------------------------------------

/// Calls `next` and awaits its result.
fn iterator_step(heap: &mut Heap, invoker: &mut dyn JsInvoker, state: ObjId) -> JsResult<()> {
    let state_v = JsValue::from_obj_id(state);
    if get_k(heap, state) >= MAX_SAFE_INTEGER {
        let err = JsError::type_error("Array.fromAsync: too many elements");
        let ev = error_to_js_value(heap, err);
        close_and_reject(heap, invoker, state, ev);
        return Ok(());
    }
    let next = state_get(heap, state_v, "__next__");
    let iterator = state_get(heap, state_v, "__iter__");
    let next_result = invoker.invoke(heap, next, iterator, &[])?;
    let mark = heap.push_gc_root(next_result);
    let res = await_value(
        heap,
        invoker,
        state,
        next_result,
        on_next_result,
        on_rejected,
    );
    heap.truncate_gc_roots(mark);
    res
}

fn on_next_result(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let result = arg(args, 0);
    continue_with(heap, invoker, state, |heap, invoker, state| {
        if !result.is_object_like() {
            return Err(JsError::type_error("Iterator result is not an object"));
        }
        let k_done = heap.intern("done");
        let done = heap.get_property_invoker(invoker, result, k_done)?;
        if heap.to_boolean(done) {
            let k = get_k(heap, state) as u64;
            return finish(heap, invoker, state, k);
        }
        let k_value = heap.intern("value");
        let value = heap.get_property_invoker(invoker, result, k_value)?;
        map_value(heap, invoker, state, value)
    })
}

/// `AsyncIteratorClose(iteratorRecord, ThrowCompletion(err))`, then rejects the result
/// promise with `err`.
fn close_and_reject(heap: &mut Heap, invoker: &mut dyn JsInvoker, state: ObjId, err: JsValue) {
    let mark = heap.push_gc_root(err);
    state_set(heap, state, "__err__", err);
    let awaited = (|| -> JsResult<bool> {
        let iterator = state_get(heap, JsValue::from_obj_id(state), "__iter__");
        let k_return = heap.intern("return");
        let Some(ret) = get_method(heap, invoker, iterator, PropKey::Str(k_return))? else {
            return Ok(false);
        };
        let inner = invoker.invoke(heap, ret, iterator, &[])?;
        heap.push_gc_root(inner);
        await_value(heap, invoker, state, inner, on_closed, on_closed)?;
        Ok(true)
    })();
    // The original error wins over an abrupt completion of `return`.
    if !matches!(awaited, Ok(true)) {
        reject_value(heap, state, err);
    }
    heap.truncate_gc_roots(mark);
}

fn on_closed(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    state: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(state) = state.as_obj_id() {
        let err = state_get(heap, JsValue::from_obj_id(state), "__err__");
        reject_value(heap, state, err);
    }
    Ok(JsValue::UNDEFINED)
}

// ----------------------------------------------------------------------------
// Array-like path
// ----------------------------------------------------------------------------

/// Gets the next element and awaits it, or finishes when all elements are stored.
fn array_like_step(heap: &mut Heap, invoker: &mut dyn JsInvoker, state: ObjId) -> JsResult<()> {
    let state_v = JsValue::from_obj_id(state);
    let k = get_k(heap, state) as u64;
    let len = state_get(heap, state_v, "__len__");
    let len = heap.to_number(len) as u64;
    if k >= len {
        return finish(heap, invoker, state, len);
    }
    let src = state_get(heap, state_v, "__src__");
    let key = JsValue::from_number(k as f64);
    let value = heap.get_element_invoker(invoker, src, key)?;
    let mark = heap.push_gc_root(value);
    let res = await_value(heap, invoker, state, value, on_element, on_rejected);
    heap.truncate_gc_roots(mark);
    res
}

fn on_element(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let value = arg(args, 0);
    continue_with(heap, invoker, state, |heap, invoker, state| {
        map_value(heap, invoker, state, value)
    })
}

// ----------------------------------------------------------------------------
// Shared steps
// ----------------------------------------------------------------------------

/// Rejects the result promise with the reason of an awaited promise.
fn on_rejected(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(state) = state.as_obj_id() {
        reject_value(heap, state, arg(args, 0));
    }
    Ok(JsValue::UNDEFINED)
}

/// Calls the mapper and awaits its result, or stores `value` when there is no mapper.
fn map_value(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: ObjId,
    value: JsValue,
) -> JsResult<()> {
    let state_v = JsValue::from_obj_id(state);
    let mapper = state_get(heap, state_v, "__map__");
    if mapper.is_undefined() {
        return store(heap, invoker, state, value);
    }
    let this_arg = state_get(heap, state_v, "__this__");
    let k = state_get(heap, state_v, "__k__");
    let mapping = (|| {
        let mapped = invoker.invoke(heap, mapper, this_arg, &[value, k])?;
        let mark = heap.push_gc_root(mapped);
        let res = await_value(heap, invoker, state, mapped, on_mapped, on_mapped_rejected);
        heap.truncate_gc_roots(mark);
        res
    })();
    match mapping {
        // `IfAbruptCloseAsyncIterator` in the iterator path.
        Err(e) if is_iterator_mode(heap, state) => {
            let ev = error_to_js_value(heap, e);
            close_and_reject(heap, invoker, state, ev);
            Ok(())
        }
        res => res,
    }
}

fn on_mapped(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let value = arg(args, 0);
    continue_with(heap, invoker, state, |heap, invoker, state| {
        store(heap, invoker, state, value)
    })
}

fn on_mapped_rejected(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let reason = arg(args, 0);
    let Some(state) = state.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let mark = heap.push_gc_root(JsValue::from_obj_id(state));
    if is_iterator_mode(heap, state) {
        close_and_reject(heap, invoker, state, reason);
    } else {
        reject_value(heap, state, reason);
    }
    heap.truncate_gc_roots(mark);
    Ok(JsValue::UNDEFINED)
}

/// `CreateDataPropertyOrThrow(A, k, value)`, then continues with the next element.
fn store(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: ObjId,
    value: JsValue,
) -> JsResult<()> {
    let state_v = JsValue::from_obj_id(state);
    let a = state_get(heap, state_v, "__a__");
    let k = get_k(heap, state);
    let iterator_mode = is_iterator_mode(heap, state);
    if let Err(e) = array_proto::create_data_index(heap, invoker, a, k as u64, value) {
        if iterator_mode {
            let ev = error_to_js_value(heap, e);
            close_and_reject(heap, invoker, state, ev);
            return Ok(());
        }
        return Err(e);
    }
    state_set(heap, state, "__k__", JsValue::from_number(k + 1.0));
    if iterator_mode {
        iterator_step(heap, invoker, state)
    } else {
        array_like_step(heap, invoker, state)
    }
}
