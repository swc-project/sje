//! Generic `Array.prototype` algorithms (ECMA-262 §23.1.3).
//!
//! Every method here works on any receiver: arrays, array-like objects,
//! proxies, typed arrays, and primitives. Each method reads `length` with
//! `LengthOfArrayLike` and accesses elements with `HasProperty`, `Get`, `Set`,
//! `DeletePropertyOrThrow`, and `CreateDataPropertyOrThrow` in spec order.
//! The element helpers have inline fast paths for dense arrays without
//! extra properties, so plain arrays stay fast.

use std::cmp::Ordering;

use sje_value::{ArrId, JsValue, StrId};

use crate::{
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker, PropKey, PropKind},
};

/// `2^53 - 1`, the largest length of an array-like object.
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;
/// `2^32 - 1`, the largest length of an Array exotic object.
const MAX_ARRAY_LENGTH: u64 = u32::MAX as u64;
/// Nesting limit for `FlattenIntoArray`, which guards the host stack.
const MAX_FLATTEN_NESTING: u32 = 1024;

// ============================================================================
// Abstract operations
// ============================================================================

/// Runs `f` and releases every temporary GC root that it pushed.
#[inline]
fn rooted<R>(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    f: impl FnOnce(&mut Heap, &mut dyn JsInvoker) -> JsResult<R>,
) -> JsResult<R> {
    let mark = heap.temp_roots_mark();
    let res = f(heap, inv);
    heap.truncate_temp_roots(mark);
    res
}

#[inline]
fn arg(args: &[JsValue], idx: usize) -> JsValue {
    args.get(idx).copied().unwrap_or(JsValue::UNDEFINED)
}

/// Keep a primitive receiver's wrapper alive across getters and callbacks.
/// Object receivers are already rooted by the caller.
#[inline]
fn with_object<R>(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    f: impl FnOnce(&mut Heap, &mut dyn JsInvoker, JsValue) -> JsResult<R>,
) -> JsResult<R> {
    rooted(heap, inv, |heap, inv| {
        let o = heap.to_object(this)?;
        if o != this {
            heap.push_temp_root(o);
        }
        f(heap, inv, o)
    })
}

fn require_callable(heap: &Heap, f: JsValue, method: &str) -> JsResult<()> {
    if heap.is_callable_val(f) {
        Ok(())
    } else {
        Err(JsError::type_error(format!(
            "Array.prototype.{method}: callback is not a function"
        )))
    }
}

/// Returns the array if `v` is a dense array without extra own properties.
#[inline]
pub(crate) fn plain_array(heap: &Heap, v: JsValue) -> Option<ArrId> {
    let aid = v.as_arr_id()?;
    heap.get_array(aid).extra_props.is_none().then_some(aid)
}

/// Returns the array if `v` is a dense array whose elements and length can be
/// changed directly.
#[inline]
pub(crate) fn plain_mutable_array(heap: &Heap, v: JsValue) -> Option<ArrId> {
    let aid = v.as_arr_id()?;
    let arr = heap.get_array(aid);
    (arr.extra_props.is_none() && arr.length_writable && !arr.frozen).then_some(aid)
}

fn to_length_f64(n: f64) -> u64 {
    if n.is_nan() || n <= 0.0 {
        0
    } else if n >= MAX_SAFE_INTEGER as f64 {
        MAX_SAFE_INTEGER
    } else {
        n as u64
    }
}

/// `LengthOfArrayLike(o)`.
pub(crate) fn length_of_array_like(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
) -> JsResult<u64> {
    if let Some(aid) = o.as_arr_id() {
        return Ok(heap.get_array(aid).elements.len() as u64);
    }
    let k_len = heap.well_known.length;
    let len = heap.get_property_invoker(inv, o, k_len)?;
    if let Some(i) = len.as_i32() {
        return Ok(i.max(0) as u64);
    }
    let n = heap.to_number_checked(inv, len)?;
    Ok(to_length_f64(n))
}

/// `ToIntegerOrInfinity(v)`.
fn to_integer_or_infinity(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<f64> {
    if let Some(i) = v.as_i32() {
        return Ok(i as f64);
    }
    if v.is_undefined() {
        return Ok(0.0);
    }
    let n = heap.to_number_checked(inv, v)?;
    Ok(if n.is_nan() { 0.0 } else { n.trunc() + 0.0 })
}

/// Resolves a relative index against `len` and clamps it to `0..=len`.
fn relative_index(rel: f64, len: u64) -> u64 {
    if rel < 0.0 {
        let r = len as f64 + rel;
        if r <= 0.0 { 0 } else { r as u64 }
    } else if rel >= len as f64 {
        len
    } else {
        rel as u64
    }
}

/// Resolves an optional `end` argument: `undefined` means `len`.
fn relative_end(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue, len: u64) -> JsResult<u64> {
    if v.is_undefined() {
        return Ok(len);
    }
    let rel = to_integer_or_infinity(heap, inv, v)?;
    Ok(relative_index(rel, len))
}

#[inline]
fn index_value(k: u64) -> JsValue {
    if k <= i32::MAX as u64 {
        JsValue::from_i32(k as i32)
    } else {
        JsValue::from_f64(k as f64)
    }
}

fn index_key(heap: &mut Heap, k: u64) -> PropKey {
    PropKey::Str(heap.intern(&k.to_string()))
}

fn length_overflow() -> JsError {
    JsError::type_error("Array length exceeds the maximum safe integer")
}

/// Reads index `k` of a dense array without extra own properties. Returns
/// `None` when the generic algorithm must handle the access.
#[inline(always)]
fn fast_element(heap: &Heap, o: JsValue, k: u64) -> Option<JsValue> {
    let arr = heap.get_array(o.as_arr_id()?);
    if arr.extra_props.is_some() {
        return None;
    }
    arr.elements
        .get(k as usize)
        .copied()
        .filter(|v| !v.is_empty())
}

/// `Get(o, k)` for an integer index `k`.
#[inline(always)]
fn get_index(heap: &mut Heap, inv: &mut dyn JsInvoker, o: JsValue, k: u64) -> JsResult<JsValue> {
    match fast_element(heap, o, k) {
        Some(v) => Ok(v),
        None => get_index_slow(heap, inv, o, k),
    }
}

#[cold]
#[inline(never)]
fn get_index_slow(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    k: u64,
) -> JsResult<JsValue> {
    heap.get_element_invoker(inv, o, index_value(k))
}

/// `HasProperty(o, k)` for an integer index `k`.
#[inline]
fn has_index(heap: &mut Heap, inv: &mut dyn JsInvoker, o: JsValue, k: u64) -> JsResult<bool> {
    if let Some(aid) = o.as_arr_id()
        && heap
            .get_array(aid)
            .elements
            .get(k as usize)
            .is_some_and(|v| !v.is_empty())
    {
        return Ok(true);
    }
    heap.has_property_invoker(inv, o, index_value(k))
}

/// `HasProperty(o, k)`, then `Get(o, k)` if the property exists.
#[inline(always)]
fn get_if_present(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    k: u64,
) -> JsResult<Option<JsValue>> {
    match fast_element(heap, o, k) {
        Some(v) => Ok(Some(v)),
        None => get_if_present_slow(heap, inv, o, k),
    }
}

#[cold]
#[inline(never)]
fn get_if_present_slow(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    k: u64,
) -> JsResult<Option<JsValue>> {
    if has_index(heap, inv, o, k)? {
        get_index(heap, inv, o, k).map(Some)
    } else {
        Ok(None)
    }
}

/// `Set(o, key, v, true)`.
fn set_key(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    key: PropKey,
    v: JsValue,
) -> JsResult<()> {
    if heap.ordinary_set(inv, o, key, v, o)? {
        return Ok(());
    }
    let name = match key {
        PropKey::Str(s) => heap.get_str(s).to_owned(),
        PropKey::Sym(_) => "symbol".to_owned(),
    };
    Err(JsError::type_error(format!(
        "Cannot assign to read only property '{name}' of object"
    )))
}

/// `Set(o, k, v, true)` for an integer index `k`.
#[inline(always)]
fn set_index(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    k: u64,
    v: JsValue,
) -> JsResult<()> {
    if let Some(aid) = plain_mutable_array(heap, o)
        && let Some(slot) = heap.get_array_mut(aid).elements.get_mut(k as usize)
    {
        *slot = v;
        return Ok(());
    }
    set_index_slow(heap, inv, o, k, v)
}

#[cold]
#[inline(never)]
fn set_index_slow(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    k: u64,
    v: JsValue,
) -> JsResult<()> {
    let key = index_key(heap, k);
    set_key(heap, inv, o, key, v)
}

/// `Set(o, "length", len, true)`.
pub(crate) fn set_length(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    len: u64,
) -> JsResult<()> {
    if let Some(aid) = plain_mutable_array(heap, o)
        && len <= heap.get_array(aid).elements.len() as u64
    {
        heap.get_array_mut(aid).elements.truncate(len as usize);
        heap.sync_array_view(aid);
        return Ok(());
    }
    let key = PropKey::Str(heap.well_known.length);
    set_key(heap, inv, o, key, JsValue::from_number(len as f64))
}

/// `DeletePropertyOrThrow(o, k)` for an integer index `k`.
fn delete_index(heap: &mut Heap, inv: &mut dyn JsInvoker, o: JsValue, k: u64) -> JsResult<()> {
    if heap.delete_element_invoker(inv, o, index_value(k))? {
        Ok(())
    } else {
        Err(JsError::type_error(format!(
            "Cannot delete property '{k}' of object"
        )))
    }
}

/// `CreateDataPropertyOrThrow(a, k, v)` for an integer index `k`.
#[inline(always)]
pub(crate) fn create_data_index(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    a: JsValue,
    k: u64,
    v: JsValue,
) -> JsResult<()> {
    if let Some(aid) = plain_mutable_array(heap, a) {
        let elems = &mut heap.get_array_mut(aid).elements;
        let len = elems.len() as u64;
        if k < len {
            elems[k as usize] = v;
            return Ok(());
        }
        if k == len && k < MAX_ARRAY_LENGTH {
            heap.charge_array_growth(1)?;
            heap.get_array_mut(aid).elements.push(v);
            heap.sync_array_view(aid);
            return Ok(());
        }
    }
    create_data_index_slow(heap, inv, a, k, v)
}

#[cold]
#[inline(never)]
fn create_data_index_slow(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    a: JsValue,
    k: u64,
    v: JsValue,
) -> JsResult<()> {
    if let Some(aid) = a.as_arr_id() {
        let arr = heap.get_array(aid);
        if arr.frozen
            || (k >= arr.elements.len() as u64 && (!arr.length_writable || !arr.extensible))
        {
            return Err(JsError::type_error(format!(
                "Cannot add property {k}, object is not extensible"
            )));
        }
        if k >= MAX_ARRAY_LENGTH {
            // Not an array index: an ordinary own property that does not
            // change `length`.
            let extra = match arr.extra_props {
                Some(extra) => extra,
                None => {
                    let extra = heap.alloc_object();
                    heap.get_array_mut(aid).extra_props = Some(extra);
                    heap.sync_array_view(aid);
                    extra
                }
            };
            let key = index_key(heap, k);
            return heap.create_data_property(inv, JsValue::from_obj_id(extra), key, v);
        }
    }
    let key = index_key(heap, k);
    heap.create_data_property(inv, a, key, v)
}

/// `IsArray(v)`, which looks through proxies.
pub(crate) fn is_array(heap: &Heap, mut v: JsValue) -> JsResult<bool> {
    loop {
        if v.is_array() {
            return Ok(true);
        }
        let Some(oid) = v.as_obj_id() else {
            return Ok(false);
        };
        match heap.proxy_parts(oid)? {
            Some((target, _)) => v = target,
            None => return Ok(false),
        }
    }
}

/// Allocates an empty, rooted array for results that are filled with
/// `push_fresh` before script code can observe them. Checks the
/// `ArrayCreate(len)` length limit first.
fn alloc_result(heap: &mut Heap, len: u64) -> JsResult<ArrId> {
    if len > MAX_ARRAY_LENGTH {
        return Err(JsError::range_error("Invalid array length"));
    }
    let cap = len.min(1 << 16) as usize;
    let aid = heap.alloc_array(Vec::with_capacity(cap));
    heap.push_temp_root(JsValue::from_arr_id(aid));
    Ok(aid)
}

/// Returns `true` if `ArraySpeciesCreate` for the array `aid` produces a plain
/// `Array`: the array has no own `constructor`, `Array.prototype.constructor`
/// is the intrinsic `%Array%`, and `%Array%[@@species]` is the intrinsic getter.
pub(crate) fn species_is_default(heap: &Heap, aid: ArrId) -> bool {
    if heap.get_array(aid).extra_props.is_some() {
        return false;
    }
    let (Some(ctor), Some(getter)) = (heap.array_ctor, heap.array_species_getter) else {
        return false;
    };
    let proto = heap.protos.array_proto;
    let k_ctor = PropKey::Str(heap.well_known.constructor);
    let ctor_is_data = matches!(
        heap.get_own_prop_attrs(proto, k_ctor).map(|a| a.kind),
        Some(PropKind::Data { .. })
    );
    if !ctor_is_data || heap.get_own_raw_value(proto, k_ctor) != Some(JsValue::from_obj_id(ctor)) {
        return false;
    }
    let k_species = PropKey::Sym(heap.well_known_symbols.species);
    matches!(
        heap.get_own_prop_attrs(ctor, k_species).map(|a| a.kind),
        Some(PropKind::Accessor { get, .. }) if get == JsValue::from_native_fn_id(getter)
    )
}

/// `ArraySpeciesCreate(orig, len)`.
fn array_species_create(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    orig: JsValue,
    len: u64,
) -> JsResult<JsValue> {
    match species_target(heap, inv, orig, len)? {
        SpeciesTarget::Fresh(aid) => {
            heap.charge_array_growth(len as usize)?;
            // `ArrayCreate(len)` has no own index properties, so the slots
            // start as holes.
            heap.get_array_mut(aid)
                .elements
                .resize(len as usize, JsValue::EMPTY);
            heap.sync_array_view(aid);
            Ok(JsValue::from_arr_id(aid))
        }
        SpeciesTarget::Custom(a) => Ok(a),
    }
}

/// The result of `ArraySpeciesCreate`.
#[derive(Clone, Copy)]
enum SpeciesTarget {
    /// A new, empty, rooted `Array` that script code cannot observe yet. The
    /// caller fills it with `push_fresh` and then calls `finish_fresh`.
    Fresh(ArrId),
    /// An object made by a species constructor.
    Custom(JsValue),
}

/// Runs `ArraySpeciesCreate(orig, len)`, but returns `ArrayCreate(len)` results
/// as an empty array, so that callers can append elements without per-element
/// checks.
fn species_target(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    orig: JsValue,
    len: u64,
) -> JsResult<SpeciesTarget> {
    let a = species_constructed(heap, inv, orig, len)?;
    if a.is_undefined() {
        return alloc_result(heap, len).map(SpeciesTarget::Fresh);
    }
    Ok(SpeciesTarget::Custom(a))
}

/// Appends `v` to a `SpeciesTarget::Fresh` array.
#[inline(always)]
fn push_fresh(heap: &mut Heap, aid: ArrId, v: JsValue) -> JsResult<()> {
    heap.charge_array_growth(1)?;
    heap.get_array_mut(aid).elements.push(v);
    Ok(())
}

/// Refreshes the array view after `push_fresh` calls.
fn finish_fresh(heap: &mut Heap, aid: ArrId) -> JsValue {
    heap.sync_array_view(aid);
    JsValue::from_arr_id(aid)
}

/// The species-constructor part of `ArraySpeciesCreate(orig, len)`. Returns
/// `undefined` when the result is `ArrayCreate(len)`.
fn species_constructed(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    orig: JsValue,
    len: u64,
) -> JsResult<JsValue> {
    if let Some(aid) = orig.as_arr_id()
        && species_is_default(heap, aid)
    {
        return Ok(JsValue::UNDEFINED);
    }
    if !is_array(heap, orig)? {
        return Ok(JsValue::UNDEFINED);
    }
    let k_ctor = heap.well_known.constructor;
    let mut c = heap.get_property_invoker(inv, orig, k_ctor)?;
    if c.is_object_like() {
        let k_species = PropKey::Sym(heap.well_known_symbols.species);
        c = heap.get_prop_key_invoker(inv, c, k_species)?;
        if c.is_null() {
            c = JsValue::UNDEFINED;
        }
    }
    if c.is_undefined() {
        return Ok(c);
    }
    if !heap.is_constructor_val(c) {
        return Err(JsError::type_error(
            "Array species constructor is not a constructor",
        ));
    }
    heap.push_temp_root(c);
    let a = inv.construct_value(heap, c, &[JsValue::from_number(len as f64)])?;
    heap.push_temp_root(a);
    Ok(a)
}

/// `IsConcatSpreadable(v)`.
fn is_concat_spreadable(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<bool> {
    if !v.is_object_like() {
        return Ok(false);
    }
    let sym = PropKey::Sym(heap.well_known_symbols.is_concat_spreadable);
    let spreadable = heap.get_prop_key_invoker(inv, v, sym)?;
    if !spreadable.is_undefined() {
        return Ok(heap.to_boolean(spreadable));
    }
    is_array(heap, v)
}

// ============================================================================
// Iteration methods
// ============================================================================

/// Shared loop of `every`, `some`, and `forEach`. Stops at the first callback
/// result whose truthiness equals `stop_on`.
#[inline(always)]
fn iterate_until(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    method: &str,
    stop_on: Option<bool>,
) -> JsResult<bool> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let cb = arg(args, 0);
        require_callable(heap, cb, method)?;
        let this_arg = arg(args, 1);
        for k in 0..len {
            let Some(v) = get_if_present(heap, inv, o, k)? else {
                continue;
            };
            let res = inv.invoke(heap, cb, this_arg, &[v, index_value(k), o])?;
            if let Some(stop) = stop_on
                && heap.to_boolean(res) == stop
            {
                return Ok(true);
            }
        }
        Ok(false)
    })
}

/// `Array.prototype.forEach`.
pub(crate) fn for_each(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    iterate_until(heap, inv, this, args, "forEach", None)?;
    Ok(JsValue::UNDEFINED)
}

/// `Array.prototype.every`.
pub(crate) fn every(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let stopped = iterate_until(heap, inv, this, args, "every", Some(false))?;
    Ok(JsValue::from_bool(!stopped))
}

/// `Array.prototype.some`.
pub(crate) fn some(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let stopped = iterate_until(heap, inv, this, args, "some", Some(true))?;
    Ok(JsValue::from_bool(stopped))
}

/// `Array.prototype.map`.
pub(crate) fn map(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let cb = arg(args, 0);
        require_callable(heap, cb, "map")?;
        let this_arg = arg(args, 1);
        let a = match species_target(heap, inv, o, len)? {
            SpeciesTarget::Fresh(aid) => {
                for k in 0..len {
                    let mapped = match get_if_present(heap, inv, o, k)? {
                        Some(v) => inv.invoke(heap, cb, this_arg, &[v, index_value(k), o])?,
                        // `ArrayCreate(len)` leaves absent indices as holes.
                        None => JsValue::EMPTY,
                    };
                    push_fresh(heap, aid, mapped)?;
                }
                return Ok(finish_fresh(heap, aid));
            }
            SpeciesTarget::Custom(a) => a,
        };
        for k in 0..len {
            let Some(v) = get_if_present(heap, inv, o, k)? else {
                continue;
            };
            let mapped = inv.invoke(heap, cb, this_arg, &[v, index_value(k), o])?;
            create_data_index(heap, inv, a, k, mapped)?;
        }
        Ok(a)
    })
}

/// `Array.prototype.filter`.
pub(crate) fn filter(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let cb = arg(args, 0);
        require_callable(heap, cb, "filter")?;
        let this_arg = arg(args, 1);
        let target = species_target(heap, inv, o, 0)?;
        let slot = heap.push_gc_root(JsValue::UNDEFINED);
        let mut to = 0;
        for k in 0..len {
            let Some(v) = get_if_present(heap, inv, o, k)? else {
                continue;
            };
            heap.temp_roots[slot] = v;
            let selected = inv.invoke(heap, cb, this_arg, &[v, index_value(k), o])?;
            if heap.to_boolean(selected) {
                match target {
                    SpeciesTarget::Fresh(aid) => push_fresh(heap, aid, v)?,
                    SpeciesTarget::Custom(a) => create_data_index(heap, inv, a, to, v)?,
                }
                to += 1;
            }
        }
        Ok(match target {
            SpeciesTarget::Fresh(aid) => finish_fresh(heap, aid),
            SpeciesTarget::Custom(a) => a,
        })
    })
}

/// Shared loop of `find`, `findIndex`, `findLast`, and `findLastIndex`.
fn find_via_predicate(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    method: &str,
    from_end: bool,
) -> JsResult<Option<(u64, JsValue)>> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let pred = arg(args, 0);
        require_callable(heap, pred, method)?;
        let this_arg = arg(args, 1);
        let slot = heap.push_gc_root(JsValue::UNDEFINED);
        for i in 0..len {
            let k = if from_end { len - 1 - i } else { i };
            let v = get_index(heap, inv, o, k)?;
            heap.temp_roots[slot] = v;
            let res = inv.invoke(heap, pred, this_arg, &[v, index_value(k), o])?;
            if heap.to_boolean(res) {
                return Ok(Some((k, v)));
            }
        }
        Ok(None)
    })
}

/// `Array.prototype.find`.
pub(crate) fn find(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let found = find_via_predicate(heap, inv, this, args, "find", false)?;
    Ok(found.map_or(JsValue::UNDEFINED, |(_, v)| v))
}

/// `Array.prototype.findIndex`.
pub(crate) fn find_index(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let found = find_via_predicate(heap, inv, this, args, "findIndex", false)?;
    Ok(found.map_or(JsValue::from_i32(-1), |(k, _)| index_value(k)))
}

/// `Array.prototype.findLast`.
pub(crate) fn find_last(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let found = find_via_predicate(heap, inv, this, args, "findLast", true)?;
    Ok(found.map_or(JsValue::UNDEFINED, |(_, v)| v))
}

/// `Array.prototype.findLastIndex`.
pub(crate) fn find_last_index(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let found = find_via_predicate(heap, inv, this, args, "findLastIndex", true)?;
    Ok(found.map_or(JsValue::from_i32(-1), |(k, _)| index_value(k)))
}

/// Shared body of `reduce` and `reduceRight`.
fn reduce_impl(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    method: &str,
    from_end: bool,
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let cb = arg(args, 0);
        require_callable(heap, cb, method)?;
        if len == 0 && args.len() < 2 {
            return Err(JsError::type_error(
                "Reduce of empty array with no initial value",
            ));
        }
        let index_at = |i: u64| if from_end { len - 1 - i } else { i };
        let slot = heap.push_gc_root(JsValue::UNDEFINED);
        let mut i = 0;
        let mut acc = if args.len() >= 2 {
            args[1]
        } else {
            let mut found = None;
            while found.is_none() && i < len {
                let k = index_at(i);
                found = get_if_present(heap, inv, o, k)?;
                i += 1;
            }
            found
                .ok_or_else(|| JsError::type_error("Reduce of empty array with no initial value"))?
        };
        heap.temp_roots[slot] = acc;
        while i < len {
            let k = index_at(i);
            if let Some(v) = get_if_present(heap, inv, o, k)? {
                acc = inv.invoke(heap, cb, JsValue::UNDEFINED, &[acc, v, index_value(k), o])?;
                heap.temp_roots[slot] = acc;
            }
            i += 1;
        }
        Ok(acc)
    })
}

/// `Array.prototype.reduce`.
pub(crate) fn reduce(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    reduce_impl(heap, inv, this, args, "reduce", false)
}

/// `Array.prototype.reduceRight`.
pub(crate) fn reduce_right(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    reduce_impl(heap, inv, this, args, "reduceRight", true)
}

// ============================================================================
// Search methods
// ============================================================================

/// Resolves the `fromIndex` of `indexOf` and `includes`. Returns `None` when
/// the search starts at or after `len`.
fn search_start(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    from: JsValue,
    len: u64,
) -> JsResult<Option<u64>> {
    let n = to_integer_or_infinity(heap, inv, from)?;
    if n >= len as f64 {
        return Ok(None);
    }
    Ok(Some(if n >= 0.0 {
        n as u64
    } else {
        relative_index(n, len)
    }))
}

/// `Array.prototype.indexOf`.
pub(crate) fn index_of(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        if len == 0 {
            return Ok(JsValue::from_i32(-1));
        }
        let target = arg(args, 0);
        let Some(mut k) = search_start(heap, inv, arg(args, 1), len)? else {
            return Ok(JsValue::from_i32(-1));
        };
        if let Some(aid) = plain_array(heap, o) {
            let elems = &heap.get_array(aid).elements;
            let end = len.min(elems.len() as u64);
            while k < end {
                let v = elems[k as usize];
                if v.is_empty() {
                    // A hole may be inherited; check the rest with `HasProperty`.
                    break;
                }
                if heap.strict_eq(v, target) {
                    return Ok(index_value(k));
                }
                k += 1;
            }
        }
        while k < len {
            if let Some(v) = get_if_present(heap, inv, o, k)?
                && heap.strict_eq(v, target)
            {
                return Ok(index_value(k));
            }
            k += 1;
        }
        Ok(JsValue::from_i32(-1))
    })
}

/// `Array.prototype.lastIndexOf`.
pub(crate) fn last_index_of(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        if len == 0 {
            return Ok(JsValue::from_i32(-1));
        }
        let target = arg(args, 0);
        let n = if args.len() > 1 {
            to_integer_or_infinity(heap, inv, args[1])?
        } else {
            len as f64 - 1.0
        };
        let start = if n >= 0.0 {
            n.min(len as f64 - 1.0)
        } else {
            len as f64 + n
        };
        if start < 0.0 {
            return Ok(JsValue::from_i32(-1));
        }
        let mut k = start as u64;
        loop {
            if let Some(v) = get_if_present(heap, inv, o, k)?
                && heap.strict_eq(v, target)
            {
                return Ok(index_value(k));
            }
            if k == 0 {
                return Ok(JsValue::from_i32(-1));
            }
            k -= 1;
        }
    })
}

/// `Array.prototype.includes`.
pub(crate) fn includes(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        if len == 0 {
            return Ok(JsValue::FALSE);
        }
        let target = arg(args, 0);
        let Some(mut k) = search_start(heap, inv, arg(args, 1), len)? else {
            return Ok(JsValue::FALSE);
        };
        if let Some(aid) = plain_array(heap, o) {
            let elems = &heap.get_array(aid).elements;
            let end = len.min(elems.len() as u64);
            while k < end {
                let v = elems[k as usize];
                if v.is_empty() {
                    break;
                }
                if heap.same_value_zero(v, target) {
                    return Ok(JsValue::TRUE);
                }
                k += 1;
            }
        }
        while k < len {
            let v = get_index(heap, inv, o, k)?;
            if heap.same_value_zero(v, target) {
                return Ok(JsValue::TRUE);
            }
            k += 1;
        }
        Ok(JsValue::FALSE)
    })
}

// ============================================================================
// Mutating methods
// ============================================================================

/// `Array.prototype.push`.
pub(crate) fn push(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let mut len = length_of_array_like(heap, inv, o)?;
        if len + args.len() as u64 > MAX_SAFE_INTEGER {
            return Err(length_overflow());
        }
        for &item in args {
            set_index(heap, inv, o, len, item)?;
            len += 1;
        }
        set_length(heap, inv, o, len)?;
        Ok(index_value(len))
    })
}

/// `Array.prototype.pop`.
pub(crate) fn pop(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        if len == 0 {
            set_length(heap, inv, o, 0)?;
            return Ok(JsValue::UNDEFINED);
        }
        let new_len = len - 1;
        let element = get_index(heap, inv, o, new_len)?;
        heap.push_temp_root(element);
        delete_index(heap, inv, o, new_len)?;
        set_length(heap, inv, o, new_len)?;
        Ok(element)
    })
}

/// `Array.prototype.shift`.
pub(crate) fn shift(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        if len == 0 {
            set_length(heap, inv, o, 0)?;
            return Ok(JsValue::UNDEFINED);
        }
        let first = get_index(heap, inv, o, 0)?;
        heap.push_temp_root(first);
        for k in 1..len {
            move_index(heap, inv, o, k, k - 1)?;
        }
        delete_index(heap, inv, o, len - 1)?;
        set_length(heap, inv, o, len - 1)?;
        Ok(first)
    })
}

/// Copies index `from` to index `to`, or deletes `to` when `from` is absent.
fn move_index(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    from: u64,
    to: u64,
) -> JsResult<()> {
    if let Some(v) = get_if_present(heap, inv, o, from)? {
        set_index(heap, inv, o, to, v)
    } else {
        delete_index(heap, inv, o, to)
    }
}

/// `Array.prototype.unshift`.
pub(crate) fn unshift(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let count = args.len() as u64;
        if count > 0 {
            if len + count > MAX_SAFE_INTEGER {
                return Err(length_overflow());
            }
            for k in (0..len).rev() {
                move_index(heap, inv, o, k, k + count)?;
            }
            for (j, &item) in args.iter().enumerate() {
                set_index(heap, inv, o, j as u64, item)?;
            }
        }
        set_length(heap, inv, o, len + count)?;
        Ok(index_value(len + count))
    })
}

/// `Array.prototype.reverse`.
pub(crate) fn reverse(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let lower_slot = heap.push_gc_root(JsValue::UNDEFINED);
        for lower in 0..len / 2 {
            let upper = len - lower - 1;
            let lower_exists = has_index(heap, inv, o, lower)?;
            let lower_val = if lower_exists {
                get_index(heap, inv, o, lower)?
            } else {
                JsValue::UNDEFINED
            };
            heap.temp_roots[lower_slot] = lower_val;
            let upper_exists = has_index(heap, inv, o, upper)?;
            let upper_val = if upper_exists {
                get_index(heap, inv, o, upper)?
            } else {
                JsValue::UNDEFINED
            };
            match (lower_exists, upper_exists) {
                (true, true) => {
                    set_index(heap, inv, o, lower, upper_val)?;
                    set_index(heap, inv, o, upper, lower_val)?;
                }
                (false, true) => {
                    set_index(heap, inv, o, lower, upper_val)?;
                    delete_index(heap, inv, o, upper)?;
                }
                (true, false) => {
                    delete_index(heap, inv, o, lower)?;
                    set_index(heap, inv, o, upper, lower_val)?;
                }
                (false, false) => {}
            }
        }
        Ok(o)
    })
}

/// `Array.prototype.fill`.
pub(crate) fn fill(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let value = arg(args, 0);
        let rel_start = to_integer_or_infinity(heap, inv, arg(args, 1))?;
        let start = relative_index(rel_start, len);
        let end = relative_end(heap, inv, arg(args, 2), len)?;
        if start >= end {
            return Ok(o);
        }
        if let Some(aid) = plain_mutable_array(heap, o)
            && let Some(slice) = heap
                .get_array_mut(aid)
                .elements
                .get_mut(start as usize..end as usize)
        {
            slice.fill(value);
            return Ok(o);
        }
        for k in start..end {
            set_index(heap, inv, o, k, value)?;
        }
        Ok(o)
    })
}

/// Returns `true` if `c` is a constructor other than the intrinsic `%Array%`.
fn is_custom_constructor(heap: &Heap, c: JsValue) -> bool {
    !heap
        .array_ctor
        .is_some_and(|id| c == JsValue::from_obj_id(id))
        && heap.is_constructor_val(c)
}

/// Returns the new array of `Array.from` and `Array.of`: `Construct(c, args)`
/// when `c` is a constructor other than the intrinsic `%Array%`, otherwise an
/// empty `Array` that the caller fills with `store_from`. For `%Array%`, an
/// empty array gives the same result as `Construct(%Array%, «len»)`, because
/// script code cannot observe the array before the method returns it.
fn construct_or_array_create(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    c: JsValue,
    len: Option<u64>,
) -> JsResult<SpeciesTarget> {
    if is_custom_constructor(heap, c) {
        let a = match len {
            Some(len) => inv.construct_value(heap, c, &[JsValue::from_number(len as f64)])?,
            None => inv.construct_value(heap, c, &[])?,
        };
        heap.push_temp_root(a);
        return Ok(SpeciesTarget::Custom(a));
    }
    alloc_result(heap, len.unwrap_or(0)).map(SpeciesTarget::Fresh)
}

/// `CreateDataPropertyOrThrow(a, k, v)` for the `k`-th element of an
/// `Array.from` or `Array.of` result. A fresh array gets `v` appended, because
/// the methods store the elements in index order.
#[inline(always)]
fn store_from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    a: SpeciesTarget,
    k: u64,
    v: JsValue,
) -> JsResult<()> {
    match a {
        SpeciesTarget::Fresh(aid) => push_fresh(heap, aid, v),
        SpeciesTarget::Custom(a) => {
            let mark = heap.temp_roots_mark();
            heap.push_temp_root(v);
            let res = create_data_index(heap, inv, a, k, v);
            heap.truncate_temp_roots(mark);
            res
        }
    }
}

/// Finishes an `Array.from` or `Array.of` result with `Set(a, "length", len, true)`.
fn finish_from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    a: SpeciesTarget,
    len: u64,
) -> JsResult<JsValue> {
    match a {
        SpeciesTarget::Fresh(aid) => Ok(finish_fresh(heap, aid)),
        SpeciesTarget::Custom(a) => {
            set_length(heap, inv, a, len)?;
            Ok(a)
        }
    }
}

/// `Array.from(items [, mapfn [, thisArg]])`.
pub(crate) fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let items = arg(args, 0);
    let map_fn = arg(args, 1);
    let this_arg = arg(args, 2);
    let map_fn = if map_fn.is_undefined() {
        None
    } else if heap.is_callable_val(map_fn) {
        Some(map_fn)
    } else {
        return Err(JsError::type_error("Array.from: mapper is not a function"));
    };
    rooted(heap, inv, |heap, inv| {
        if let Some(aid) = items.as_arr_id()
            && heap.array_iterates_by_default(aid)
            && !is_custom_constructor(heap, this)
        {
            return from_array(heap, inv, aid, map_fn, this_arg);
        }
        let k_iter = PropKey::Sym(heap.well_known_symbols.iterator);
        let using_iterator = heap.get_prop_key_invoker(inv, items, k_iter)?;
        if !using_iterator.is_nullish() {
            // `GetMethod` rejects a non-callable method before `Construct(C)`.
            if !heap.is_callable_val(using_iterator) {
                return Err(JsError::type_error(
                    "Array.from: @@iterator is not a function",
                ));
            }
            heap.push_temp_root(using_iterator);
            return from_iterable(heap, inv, this, items, using_iterator, map_fn, this_arg);
        }
        let len = length_of_array_like(heap, inv, items)?;
        let a = construct_or_array_create(heap, inv, this, Some(len))?;
        for k in 0..len {
            // Nothing allocates between the read and the call, and the call
            // roots its arguments.
            let value = get_index(heap, inv, items, k)?;
            let value = match map_fn {
                Some(f) => inv.invoke(heap, f, this_arg, &[value, index_value(k)])?,
                None => value,
            };
            store_from(heap, inv, a, k, value)?;
        }
        finish_from(heap, inv, a, len)
    })
}

/// `Array.from(items, mapfn, thisArg)` for an array `items` that iterates with
/// the built-in array iterator and a `this` value that makes a plain `Array`.
/// It reads the elements in the order that the array iterator reads them.
fn from_array(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    items: ArrId,
    map_fn: Option<JsValue>,
    this_arg: JsValue,
) -> JsResult<JsValue> {
    let elems = &heap.get_array(items).elements;
    if map_fn.is_none() && !elems.iter().any(|v| v.is_empty()) {
        // `alloc_array` charges the element storage, so only check the budget here.
        let bytes = elems.len().saturating_mul(size_of::<JsValue>());
        heap.check_heap_request(bytes)?;
        let elems = heap.get_array(items).elements.clone();
        return Ok(JsValue::from_arr_id(heap.alloc_array(elems)));
    }
    let len = heap.get_array(items).elements.len() as u64;
    let aid = alloc_result(heap, len)?;
    let src = JsValue::from_arr_id(items);
    let mut k = 0;
    while k < heap.get_array(items).elements.len() as u64 {
        let value = get_index(heap, inv, src, k)?;
        let value = match map_fn {
            Some(f) => inv.invoke(heap, f, this_arg, &[value, index_value(k)])?,
            None => value,
        };
        push_fresh(heap, aid, value)?;
        k += 1;
    }
    Ok(finish_fresh(heap, aid))
}

/// The iterable branch of `Array.from`, which iterates `items` with the
/// callable `@@iterator` method `method`.
fn from_iterable(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    c: JsValue,
    items: JsValue,
    method: JsValue,
    map_fn: Option<JsValue>,
    this_arg: JsValue,
) -> JsResult<JsValue> {
    let a = construct_or_array_create(heap, inv, c, None)?;
    let iter = inv.invoke(heap, method, items, &[])?;
    if !iter.is_object_like() {
        return Err(JsError::type_error("Iterator result is not an object"));
    }
    heap.push_temp_root(iter);
    let record = heap.get_iterator_direct(inv, iter)?;
    if let Some(next) = record.next_method {
        heap.push_temp_root(next);
    }
    let mut k = 0;
    loop {
        let (value, done) = heap.iterator_record_step(inv, record)?;
        if done {
            return finish_from(heap, inv, a, k);
        }
        let stored = match map_fn {
            Some(f) => inv
                .invoke(heap, f, this_arg, &[value, index_value(k)])
                .and_then(|mapped| store_from(heap, inv, a, k, mapped)),
            None => store_from(heap, inv, a, k, value),
        };
        if let Err(e) = stored {
            heap.iterator_close_on_error(inv, iter, &e);
            return Err(e);
        }
        k += 1;
    }
}

/// `Array.of(...items)`.
pub(crate) fn of(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let len = args.len() as u64;
    rooted(heap, inv, |heap, inv| {
        let a = construct_or_array_create(heap, inv, this, Some(len))?;
        for (k, &value) in args.iter().enumerate() {
            store_from(heap, inv, a, k as u64, value)?;
        }
        finish_from(heap, inv, a, len)
    })
}

/// `Array.prototype.copyWithin`.
pub(crate) fn copy_within(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let rel_target = to_integer_or_infinity(heap, inv, arg(args, 0))?;
        let to = relative_index(rel_target, len);
        let rel_start = to_integer_or_infinity(heap, inv, arg(args, 1))?;
        let from = relative_index(rel_start, len);
        let end = relative_end(heap, inv, arg(args, 2), len)?;
        let count = end.saturating_sub(from).min(len - to);
        if count == 0 {
            return Ok(o);
        }
        if let Some(aid) = plain_mutable_array(heap, o) {
            let elems = &mut heap.get_array_mut(aid).elements;
            let (from, to, count) = (from as usize, to as usize, count as usize);
            // A hole can inherit an indexed property from the prototype chain,
            // so a source range with holes uses `HasProperty` and `Get`.
            if from + count <= elems.len()
                && to + count <= elems.len()
                && !elems[from..from + count].iter().any(|v| v.is_empty())
            {
                elems.copy_within(from..from + count, to);
                return Ok(o);
            }
        }
        if from < to && to < from + count {
            for i in (0..count).rev() {
                move_index(heap, inv, o, from + i, to + i)?;
            }
        } else {
            for i in 0..count {
                move_index(heap, inv, o, from + i, to + i)?;
            }
        }
        Ok(o)
    })
}

/// `Array.prototype.splice`.
pub(crate) fn splice(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let rel_start = to_integer_or_infinity(heap, inv, arg(args, 0))?;
        let start = relative_index(rel_start, len);
        let items = args.get(2..).unwrap_or(&[]);
        let item_count = items.len() as u64;
        let skip = match args.len() {
            0 => 0,
            1 => len - start,
            _ => {
                let dc = to_integer_or_infinity(heap, inv, args[1])?;
                dc.clamp(0.0, (len - start) as f64) as u64
            }
        };
        if len + item_count - skip > MAX_SAFE_INTEGER {
            return Err(length_overflow());
        }
        let a = array_species_create(heap, inv, o, skip)?;
        heap.push_temp_root(a);
        for k in 0..skip {
            let from = start + k;
            if let Some(v) = get_if_present(heap, inv, o, from)? {
                create_data_index(heap, inv, a, k, v)?;
            }
        }
        set_length(heap, inv, a, skip)?;
        if item_count < skip {
            for k in start..len - skip {
                move_index(heap, inv, o, k + skip, k + item_count)?;
            }
            for k in ((len - skip + item_count)..len).rev() {
                delete_index(heap, inv, o, k)?;
            }
        } else if item_count > skip {
            for k in (start..len - skip).rev() {
                move_index(heap, inv, o, k + skip, k + item_count)?;
            }
        }
        for (i, &item) in items.iter().enumerate() {
            set_index(heap, inv, o, start + i as u64, item)?;
        }
        set_length(heap, inv, o, len - skip + item_count)?;
        Ok(a)
    })
}

// ============================================================================
// Copying methods
// ============================================================================

/// `Array.prototype.at`.
pub(crate) fn at(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let rel = to_integer_or_infinity(heap, inv, arg(args, 0))?;
        let k = if rel >= 0.0 { rel } else { len as f64 + rel };
        if k < 0.0 || k >= len as f64 {
            return Ok(JsValue::UNDEFINED);
        }
        get_index(heap, inv, o, k as u64)
    })
}

/// `Array.prototype.slice`.
pub(crate) fn slice(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let rel_start = to_integer_or_infinity(heap, inv, arg(args, 0))?;
        let start = relative_index(rel_start, len);
        let end = relative_end(heap, inv, arg(args, 1), len)?;
        let count = end.saturating_sub(start);
        let a = array_species_create(heap, inv, o, count)?;
        heap.push_temp_root(a);
        for n in 0..count {
            let k = start + n;
            if let Some(v) = get_if_present(heap, inv, o, k)? {
                create_data_index(heap, inv, a, n, v)?;
            }
        }
        set_length(heap, inv, a, count)?;
        Ok(a)
    })
}

/// `Array.prototype.concat`.
pub(crate) fn concat(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let a = array_species_create(heap, inv, o, 0)?;
        heap.push_temp_root(a);
        let mut n: u64 = 0;
        for e in std::iter::once(o).chain(args.iter().copied()) {
            if is_concat_spreadable(heap, inv, e)? {
                let len = length_of_array_like(heap, inv, e)?;
                if n + len > MAX_SAFE_INTEGER {
                    return Err(length_overflow());
                }
                for k in 0..len {
                    if let Some(v) = get_if_present(heap, inv, e, k)? {
                        create_data_index(heap, inv, a, n, v)?;
                    }
                    n += 1;
                }
            } else {
                if n >= MAX_SAFE_INTEGER {
                    return Err(length_overflow());
                }
                create_data_index(heap, inv, a, n, e)?;
                n += 1;
            }
        }
        set_length(heap, inv, a, n)?;
        Ok(a)
    })
}

/// `FlattenIntoArray(target, source, sourceLen, start, depth, mapper)`.
#[allow(clippy::too_many_arguments)]
fn flatten_into_array(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    target: JsValue,
    source: JsValue,
    source_len: u64,
    start: u64,
    depth: f64,
    mapper: Option<(JsValue, JsValue)>,
    nesting: u32,
) -> JsResult<u64> {
    if nesting > MAX_FLATTEN_NESTING {
        return Err(JsError::range_error("Maximum call stack size exceeded"));
    }
    let mut target_index = start;
    for source_index in 0..source_len {
        let Some(mut element) = get_if_present(heap, inv, source, source_index)? else {
            continue;
        };
        let mark = heap.temp_roots_mark();
        heap.push_temp_root(element);
        if let Some((f, this_arg)) = mapper {
            element = inv.invoke(
                heap,
                f,
                this_arg,
                &[element, index_value(source_index), source],
            )?;
            heap.push_temp_root(element);
        }
        if depth > 0.0 && is_array(heap, element)? {
            let element_len = length_of_array_like(heap, inv, element)?;
            target_index = flatten_into_array(
                heap,
                inv,
                target,
                element,
                element_len,
                target_index,
                depth - 1.0,
                None,
                nesting + 1,
            )?;
        } else {
            if target_index >= MAX_SAFE_INTEGER {
                return Err(length_overflow());
            }
            create_data_index(heap, inv, target, target_index, element)?;
            target_index += 1;
        }
        heap.truncate_temp_roots(mark);
    }
    Ok(target_index)
}

/// `Array.prototype.flat`.
pub(crate) fn flat(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let source_len = length_of_array_like(heap, inv, o)?;
        let depth_arg = arg(args, 0);
        let depth = if depth_arg.is_undefined() {
            1.0
        } else {
            to_integer_or_infinity(heap, inv, depth_arg)?.max(0.0)
        };
        let a = array_species_create(heap, inv, o, 0)?;
        heap.push_temp_root(a);
        flatten_into_array(heap, inv, a, o, source_len, 0, depth, None, 0)?;
        Ok(a)
    })
}

/// `Array.prototype.flatMap`.
pub(crate) fn flat_map(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let source_len = length_of_array_like(heap, inv, o)?;
        let mapper = arg(args, 0);
        require_callable(heap, mapper, "flatMap")?;
        let this_arg = arg(args, 1);
        let a = array_species_create(heap, inv, o, 0)?;
        heap.push_temp_root(a);
        flatten_into_array(
            heap,
            inv,
            a,
            o,
            source_len,
            0,
            1.0,
            Some((mapper, this_arg)),
            0,
        )?;
        Ok(a)
    })
}

/// `Array.prototype.toReversed`.
pub(crate) fn to_reversed(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let aid = alloc_result(heap, len)?;
        for k in 0..len {
            let v = get_index(heap, inv, o, len - 1 - k)?;
            push_fresh(heap, aid, v)?;
        }
        Ok(finish_fresh(heap, aid))
    })
}

/// `Array.prototype.with`.
pub(crate) fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let rel = to_integer_or_infinity(heap, inv, arg(args, 0))?;
        let actual = if rel >= 0.0 { rel } else { len as f64 + rel };
        if actual < 0.0 || actual >= len as f64 {
            return Err(JsError::range_error(
                "Invalid index for Array.prototype.with",
            ));
        }
        let actual = actual as u64;
        let value = arg(args, 1);
        let aid = alloc_result(heap, len)?;
        for k in 0..len {
            let v = if k == actual {
                value
            } else {
                get_index(heap, inv, o, k)?
            };
            push_fresh(heap, aid, v)?;
        }
        Ok(finish_fresh(heap, aid))
    })
}

/// `Array.prototype.toSpliced`.
pub(crate) fn to_spliced(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let rel_start = to_integer_or_infinity(heap, inv, arg(args, 0))?;
        let start = relative_index(rel_start, len);
        let items = args.get(2..).unwrap_or(&[]);
        let skip = match args.len() {
            0 => 0,
            1 => len - start,
            _ => {
                let sc = to_integer_or_infinity(heap, inv, args[1])?;
                sc.clamp(0.0, (len - start) as f64) as u64
            }
        };
        let new_len = len + items.len() as u64 - skip;
        if new_len > MAX_SAFE_INTEGER {
            return Err(length_overflow());
        }
        let aid = alloc_result(heap, new_len)?;
        for k in 0..start {
            let v = get_index(heap, inv, o, k)?;
            push_fresh(heap, aid, v)?;
        }
        for &item in items {
            push_fresh(heap, aid, item)?;
        }
        for k in start + skip..len {
            let v = get_index(heap, inv, o, k)?;
            push_fresh(heap, aid, v)?;
        }
        Ok(finish_fresh(heap, aid))
    })
}

// ============================================================================
// Sorting
// ============================================================================

/// Compares two strings by UTF-16 code units, as `IsLessThan` does.
fn cmp_utf16(a: &str, b: &str) -> Ordering {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let Some(i) = ab.iter().zip(bb).position(|(x, y)| x != y) else {
        return ab.len().cmp(&bb.len());
    };
    if ab[i] < 0xEE && bb[i] < 0xEE {
        // Neither byte can start a character at or above U+E000, so byte
        // order equals UTF-16 order.
        return ab[i].cmp(&bb[i]);
    }
    // The common prefix ends on the same character boundary in both strings.
    let start = (0..=i).rev().find(|&j| a.is_char_boundary(j)).unwrap_or(0);
    let (Some(x), Some(y)) = (a[start..].chars().next(), b[start..].chars().next()) else {
        return ab.len().cmp(&bb.len());
    };
    // UTF-8 order is code point order. UTF-16 order differs only because a
    // supplementary character starts with a surrogate (0xD800..=0xDBFF).
    let first_unit = |c: char| {
        let c = c as u32;
        if c >= 0x10000 {
            0xD800 + ((c - 0x10000) >> 10)
        } else {
            c
        }
    };
    first_unit(x).cmp(&first_unit(y)).then(x.cmp(&y))
}

enum SortKey {
    Heap(StrId),
    Owned(String),
}

impl SortKey {
    fn as_str<'a>(&'a self, heap: &'a Heap) -> &'a str {
        match self {
            Self::Heap(sid) => heap.get_str(*sid),
            Self::Owned(s) => s,
        }
    }
}

/// Reports whether the second value must precede the first in a sort.
type SortAfter<'a> =
    dyn FnMut(&mut Heap, &mut dyn JsInvoker, JsValue, JsValue) -> JsResult<bool> + 'a;

/// Stable merge sort. `after(a, b)` reports whether `b` must precede `a`.
fn merge_sort_by(
    items: &mut [JsValue],
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    after: &mut SortAfter<'_>,
) -> JsResult<()> {
    let n = items.len();
    if n <= 1 {
        return Ok(());
    }
    let mid = n / 2;
    merge_sort_by(&mut items[..mid], heap, inv, after)?;
    merge_sort_by(&mut items[mid..], heap, inv, after)?;
    let mut merged = Vec::with_capacity(n);
    let (mut i, mut j) = (0, mid);
    while i < mid && j < n {
        if after(heap, inv, items[i], items[j])? {
            merged.push(items[j]);
            j += 1;
        } else {
            merged.push(items[i]);
            i += 1;
        }
    }
    merged.extend_from_slice(&items[i..mid]);
    merged.extend_from_slice(&items[j..n]);
    items.copy_from_slice(&merged);
    Ok(())
}

/// Stable merge sort with a user comparator (`SortCompare` with `comparefn`).
pub(crate) fn merge_sort_with(
    items: &mut [JsValue],
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    cmp: JsValue,
) -> JsResult<()> {
    merge_sort_by(items, heap, inv, &mut |heap, inv, a, b| {
        let res = inv.invoke(heap, cmp, JsValue::UNDEFINED, &[a, b])?;
        let order = match res.as_i32() {
            Some(v) => v as f64,
            None => heap.to_number_checked(inv, res)?,
        };
        Ok(order > 0.0)
    })
}

/// Converts `v` for the default `SortCompare`. The caller roots `v`.
fn sort_key(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<SortKey> {
    Ok(if let Some(sid) = v.as_str_id() {
        SortKey::Heap(sid)
    } else if v.is_object_like() || v.is_symbol() {
        let sid = heap.to_string_checked(inv, v)?;
        SortKey::Owned(heap.get_str(sid).to_owned())
    } else {
        SortKey::Owned(heap.value_to_string(v))
    })
}

/// Sorts `items` with `SortCompare`: `undefined` values go last, the rest are
/// ordered by `cmp` or by their string values. The caller roots `items`.
fn sort_values(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    items: &mut Vec<JsValue>,
    cmp: Option<JsValue>,
) -> JsResult<()> {
    let total = items.len();
    items.retain(|v| !v.is_undefined());
    if let Some(cmp) = cmp {
        merge_sort_with(items, heap, inv, cmp)?;
    } else if items.len() > 1 {
        // A single value is never compared, so it is never converted to a string.
        if items.iter().any(|v| v.is_object_like() || v.is_symbol()) {
            // Converting an object or symbol can run user code, so each
            // comparison converts both operands, as `CompareArrayElements` does.
            merge_sort_by(items, heap, inv, &mut |heap, inv, a, b| {
                let x = sort_key(heap, inv, a)?;
                let y = sort_key(heap, inv, b)?;
                let h: &Heap = heap;
                Ok(cmp_utf16(x.as_str(h), y.as_str(h)).is_gt())
            })?;
        } else {
            // Primitive conversions are unobservable, so convert each value once.
            let mut keyed = Vec::with_capacity(items.len());
            for &v in items.iter() {
                keyed.push((sort_key(heap, inv, v)?, v));
            }
            let h: &Heap = heap;
            let mut resolved: Vec<(&str, JsValue)> =
                keyed.iter().map(|(k, v)| (k.as_str(h), *v)).collect();
            resolved.sort_by(|a, b| cmp_utf16(a.0, b.0));
            items.clear();
            items.extend(resolved.into_iter().map(|(_, v)| v));
        }
    }
    items.resize(total, JsValue::UNDEFINED);
    Ok(())
}

/// `SortIndexedProperties(o, len, SortCompare, holes)`. Roots the values it
/// reads on the temporary root stack.
fn sort_indexed_properties(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    len: u64,
    cmp: Option<JsValue>,
    skip_holes: bool,
) -> JsResult<Vec<JsValue>> {
    let mut items = match plain_array(heap, o) {
        Some(aid)
            if heap.get_array(aid).elements.len() as u64 == len
                && !heap.get_array(aid).elements.iter().any(|v| v.is_empty()) =>
        {
            let items = heap.get_array(aid).elements.clone();
            heap.push_gc_roots(&items);
            items
        }
        _ => {
            let mut items = Vec::new();
            for k in 0..len {
                if skip_holes && !has_index(heap, inv, o, k)? {
                    continue;
                }
                let v = get_index(heap, inv, o, k)?;
                heap.push_temp_root(v);
                items.push(v);
            }
            items
        }
    };
    sort_values(heap, inv, &mut items, cmp)?;
    Ok(items)
}

fn sort_comparator(heap: &Heap, cmp: JsValue, method: &str) -> JsResult<Option<JsValue>> {
    if cmp.is_undefined() {
        return Ok(None);
    }
    if !heap.is_callable_val(cmp) {
        return Err(JsError::type_error(format!(
            "Array.prototype.{method}: the comparison function must be either a function or undefined"
        )));
    }
    Ok(Some(cmp))
}

/// `Array.prototype.sort`.
pub(crate) fn sort(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cmp = sort_comparator(heap, arg(args, 0), "sort")?;
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        if len <= 1 {
            return Ok(o);
        }
        let items = sort_indexed_properties(heap, inv, o, len, cmp, true)?;
        if let Some(aid) = plain_mutable_array(heap, o)
            && heap.get_array(aid).elements.len() == items.len()
        {
            heap.get_array_mut(aid).elements.copy_from_slice(&items);
            return Ok(o);
        }
        for (j, &v) in items.iter().enumerate() {
            set_index(heap, inv, o, j as u64, v)?;
        }
        for j in items.len() as u64..len {
            delete_index(heap, inv, o, j)?;
        }
        Ok(o)
    })
}

/// `Array.prototype.toSorted`.
pub(crate) fn to_sorted(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cmp = sort_comparator(heap, arg(args, 0), "toSorted")?;
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        if len > MAX_ARRAY_LENGTH {
            return Err(JsError::range_error("Invalid array length"));
        }
        let items = sort_indexed_properties(heap, inv, o, len, cmp, false)?;
        Ok(JsValue::from_arr_id(heap.alloc_array(items)))
    })
}

// ============================================================================
// String conversion
// ============================================================================

/// The result of a `join`, which keeps the exact UTF-16 units when a piece has
/// an unpaired surrogate, because the UTF-8 form of such a piece is lossy.
#[derive(Default)]
pub(crate) struct JoinBuf {
    out: String,
    units: Option<Vec<u16>>,
}

impl JoinBuf {
    pub(crate) fn len(&self) -> usize {
        self.out.len()
    }

    /// Appends the string `sid`.
    pub(crate) fn push(&mut self, heap: &Heap, sid: StrId) {
        let unpaired = if heap.get_string(sid).is_ascii() {
            None
        } else {
            heap.unpaired_units(sid)
        };
        if unpaired.is_some() && self.units.is_none() {
            self.units = Some(self.out.encode_utf16().collect());
        }
        let s = heap.get_str(sid);
        if let Some(units) = &mut self.units {
            match unpaired {
                Some(exact) => units.extend_from_slice(exact),
                None => units.extend(s.encode_utf16()),
            }
        }
        self.out.push_str(s);
    }

    /// Appends the separator `sep`, or a comma when it is `None`.
    pub(crate) fn push_sep(&mut self, heap: &Heap, sep: Option<StrId>) {
        match sep {
            Some(sid) => self.push(heap, sid),
            None => {
                self.out.push(',');
                if let Some(units) = &mut self.units {
                    units.push(u16::from(b','));
                }
            }
        }
    }

    pub(crate) fn finish(self, heap: &mut Heap) -> StrId {
        match self.units {
            Some(units) => heap.alloc_utf16(&units),
            None => heap.alloc_string(self.out),
        }
    }
}

/// `Array.prototype.join`.
pub(crate) fn join(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let sep_val = arg(args, 0);
        let sep_sid = if sep_val.is_undefined() {
            None
        } else {
            Some(heap.to_string_checked(inv, sep_val)?)
        };
        if let Some(sid) = sep_sid {
            // `with_object` releases this root. The converted separator is
            // reachable only through this local while the elements convert.
            heap.push_temp_root(JsValue::from_str_id(sid));
        }
        let Some(out) = with_join_guard(heap, inv, o, |heap, inv| {
            let mut out = JoinBuf::default();
            for k in 0..len {
                if k > 0 {
                    out.push_sep(heap, sep_sid);
                }
                if out.len() > crate::heap::MAX_STRING_BYTES {
                    return Err(JsError::range_error("Invalid string length"));
                }
                let v = get_index(heap, inv, o, k)?;
                if !v.is_nullish() {
                    let sid = heap.to_string_checked(inv, v)?;
                    out.push(heap, sid);
                }
            }
            if out.len() > crate::heap::MAX_STRING_BYTES {
                return Err(JsError::range_error("Invalid string length"));
            }
            Ok(out.finish(heap))
        })?
        else {
            return Ok(JsValue::from_str_id(heap.well_known.empty));
        };
        Ok(JsValue::from_str_id(out))
    })
}

/// Runs `f` while `o` is on the cycle guard of `join` and `toLocaleString`,
/// which is shared with the dense-array `join`. Returns `None` without
/// calling `f` when `o` is already being converted, so a cyclic structure
/// converts its inner occurrence to the empty string.
fn with_join_guard<R>(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    f: impl FnOnce(&mut Heap, &mut dyn JsInvoker) -> JsResult<R>,
) -> JsResult<Option<R>> {
    if heap.active_array_joins.contains(&o) {
        return Ok(None);
    }
    let depth = heap.active_array_joins.len();
    heap.active_array_joins.push(o);
    let res = f(heap, inv);
    heap.active_array_joins.truncate(depth);
    res.map(Some)
}

/// `Array.prototype.toLocaleString`.
pub(crate) fn to_locale_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let len = length_of_array_like(heap, inv, o)?;
        let k_method = heap.intern("toLocaleString");
        let Some(out) = with_join_guard(heap, inv, o, |heap, inv| {
            let mut out = String::new();
            for k in 0..len {
                if k > 0 {
                    out.push(',');
                }
                let v = get_index(heap, inv, o, k)?;
                if v.is_nullish() {
                    continue;
                }
                let s = rooted(heap, inv, |heap, inv| {
                    heap.push_temp_root(v);
                    let f = heap.get_property_invoker(inv, v, k_method)?;
                    if !heap.is_callable_val(f) {
                        return Err(JsError::type_error("toLocaleString is not a function"));
                    }
                    let res = inv.invoke(heap, f, v, &[])?;
                    heap.to_string_checked(inv, res)
                })?;
                out.push_str(heap.get_str(s));
            }
            Ok(out)
        })?
        else {
            return Ok(JsValue::from_str_id(heap.well_known.empty));
        };
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
    })
}

/// `Array.prototype.toString`.
pub(crate) fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    with_object(heap, inv, this, |heap, inv, o| {
        let k_join = heap.intern("join");
        let f = heap.get_property_invoker(inv, o, k_join)?;
        if heap.is_callable_val(f) {
            inv.invoke(heap, f, o, &[])
        } else {
            crate::builtins::object_proto_to_string(heap, inv, o, &[])
        }
    })
}

// ============================================================================
// Species
// ============================================================================

/// The getter of `Array[@@species]`, which returns the `this` value.
pub(crate) fn species_getter(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(this)
}
