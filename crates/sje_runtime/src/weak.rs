//! ECMAScript weak collections and references: `WeakMap`, `WeakSet`, `WeakRef`,
//! and `FinalizationRegistry`, supporting both object and non-registered Symbol
//! keys (ES2023) and full GC ephemeron/finalizer integration.

use rustc_hash::{FxHashMap, FxHashSet};
use sje_value::{JsValue, ObjId};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, NativeCallSlots},
};

/// Internal storage of a `WeakMap` keyed by raw NaN-boxed `JsValue` bits.
#[derive(Clone, Debug, Default)]
pub struct WeakMapState {
    pub entries: FxHashMap<u64, JsValue>,
}

/// Internal storage of a `WeakSet` keyed by raw NaN-boxed `JsValue` bits.
#[derive(Clone, Debug, Default)]
pub struct WeakSetState {
    pub entries: FxHashSet<u64>,
}

/// Internal storage of a `WeakRef`.
#[derive(Clone, Debug)]
pub struct WeakRefState {
    pub target: Option<JsValue>,
}

/// A single registration record in a `FinalizationRegistry`.
#[derive(Clone, Debug)]
pub struct FinalizationCell {
    pub target: JsValue,
    pub held_value: JsValue,
    pub unregister_token: Option<JsValue>,
}

/// Internal storage of a `FinalizationRegistry`.
#[derive(Clone, Debug)]
pub struct FinalizationRegistryState {
    pub cleanup_callback: JsValue,
    pub cells: Vec<FinalizationCell>,
}

impl Heap {
    /// Returns `true` if `val` can be held weakly per ES2023 `CanBeHeldWeakly`:
    /// any object-like value OR any non-registered Symbol (`Symbol.keyFor(sym) === undefined`).
    pub fn can_be_held_weakly(&self, val: JsValue) -> bool {
        if val.is_object_like() {
            return true;
        }
        if let Some(sym) = val.as_sym_id() {
            return !self.symbol_registry_rev.contains_key(&sym);
        }
        false
    }
}

/// Installs `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry`.
#[cold]
pub fn install_weak_builtins(heap: &mut Heap) {
    let sym_tag = heap.well_known_symbols.to_string_tag;

    // --- WeakMap ---
    let wm_proto = heap.protos.weak_map_proto;
    heap.install_methods(
        wm_proto,
        &[
            ("get", 1, weak_map_get),
            ("set", 2, weak_map_set),
            ("has", 1, weak_map_has),
            ("delete", 1, weak_map_delete),
            ("getOrInsert", 2, weak_map_get_or_insert),
            ("getOrInsertComputed", 2, weak_map_get_or_insert_computed),
        ],
    );
    crate::temporal::define_to_string_tag(heap, wm_proto, "WeakMap");
    let wm_ctor = heap.alloc_object();
    let wm_construct = heap.register_native_fn("WeakMap", 0, weak_map_ctor);
    heap.collection_construct_fns[2] = Some(wm_construct);
    let wm_slots = NativeCallSlots {
        call: heap.register_native_fn("WeakMap", 0, throw_ctor_requires_new),
        construct: Some(wm_construct),
        is_constructor: true,
    };
    heap.init_builtin_function(wm_ctor, wm_slots, Some(wm_proto));
    heap.set_global("WeakMap", JsValue::from_obj_id(wm_ctor));

    // --- WeakSet ---
    let ws_proto = heap.protos.weak_set_proto;
    heap.install_methods(
        ws_proto,
        &[
            ("add", 1, weak_set_add),
            ("has", 1, weak_set_has),
            ("delete", 1, weak_set_delete),
        ],
    );
    crate::temporal::define_to_string_tag(heap, ws_proto, "WeakSet");
    let ws_ctor = heap.alloc_object();
    let ws_construct = heap.register_native_fn("WeakSet", 0, weak_set_ctor);
    heap.collection_construct_fns[3] = Some(ws_construct);
    let ws_slots = NativeCallSlots {
        call: heap.register_native_fn("WeakSet", 0, throw_ctor_requires_new),
        construct: Some(ws_construct),
        is_constructor: true,
    };
    heap.init_builtin_function(ws_ctor, ws_slots, Some(ws_proto));
    heap.set_global("WeakSet", JsValue::from_obj_id(ws_ctor));

    // --- WeakRef ---
    let wr_proto = heap.protos.weak_ref_proto;
    install_method(heap, wr_proto, "deref", 0, weak_ref_deref);
    let wr_tag = JsValue::from_str_id(heap.intern("WeakRef"));
    heap.set_object_symbol_prop(wr_proto, sym_tag, wr_tag);
    let wr_ctor = heap.alloc_object();
    let wr_fn = heap.register_native_fn("WeakRef", 1, weak_ref_ctor);
    heap.init_builtin_function(wr_ctor, NativeCallSlots::constructor(wr_fn), Some(wr_proto));
    heap.set_global("WeakRef", JsValue::from_obj_id(wr_ctor));

    // --- FinalizationRegistry ---
    let fr_proto = heap.protos.finalization_registry_proto;
    install_method(heap, fr_proto, "register", 2, fin_reg_register);
    install_method(heap, fr_proto, "unregister", 1, fin_reg_unregister);
    let fr_tag = JsValue::from_str_id(heap.intern("FinalizationRegistry"));
    heap.set_object_symbol_prop(fr_proto, sym_tag, fr_tag);
    let fr_ctor = heap.alloc_object();
    let fr_fn = heap.register_native_fn("FinalizationRegistry", 1, fin_reg_ctor);
    heap.init_builtin_function(fr_ctor, NativeCallSlots::constructor(fr_fn), Some(fr_proto));
    heap.set_global("FinalizationRegistry", JsValue::from_obj_id(fr_ctor));
}

#[inline(always)]
fn install_method(
    heap: &mut Heap,
    obj: ObjId,
    name: &str,
    arity: u16,
    func: crate::heap::NativeFn,
) {
    heap.install_method(obj, name, arity, func);
}

fn throw_ctor_requires_new(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error("Constructor requires 'new'"))
}

// --- WeakMap methods ---

fn weak_map_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    construct_weak_map(heap, invoker, args, None)
}

/// Constructs a `WeakMap` for `new_target`, whose `prototype` is the prototype of the
/// new object when `new_target` is given, before `set` is read.
pub(crate) fn construct_weak_map(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    new_target: Option<JsValue>,
) -> JsResult<JsValue> {
    let intrinsic = heap.protos.weak_map_proto;
    let proto = crate::builtins::collection_prototype(heap, invoker, new_target, intrinsic)?;
    let oid = heap.alloc_exotic_object(Some(intrinsic), ExoticObject::WeakMap(Box::default()));
    if proto != JsValue::from_obj_id(intrinsic) {
        heap.set_object_prototype_value(oid, proto);
    }
    initialize_weak_collection(heap, invoker, oid, args, "set")
}

fn initialize_weak_collection(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    oid: ObjId,
    args: &[JsValue],
    method: &str,
) -> JsResult<JsValue> {
    let collection = JsValue::from_obj_id(oid);
    let Some(&src) = args.first().filter(|v| !v.is_nullish()) else {
        return Ok(collection);
    };
    let mark = heap.push_gc_root(collection);
    let result = (|| {
        let key = heap.intern(method);
        let adder = heap.get_property_invoker(invoker, collection, key)?;
        if !heap.is_callable_val(adder) {
            return Err(JsError::type_error(
                "Weak collection adder must be callable",
            ));
        }
        heap.push_gc_root(adder);
        if method == "set" {
            heap.add_entries_from_iterable(invoker, src, &mut |heap, invoker, k, v| {
                invoker.invoke(heap, adder, collection, &[k, v]).map(|_| ())
            })?;
        } else {
            let record = heap.get_iterator_record(invoker, src, false)?;
            heap.push_gc_root(record.iterator);
            if let Some(next) = record.next_method {
                heap.push_gc_root(next);
            }
            while let (item, false) = heap.iterator_record_step(invoker, record)? {
                let item_mark = heap.push_gc_root(item);
                let added = invoker.invoke(heap, adder, collection, &[item]);
                heap.truncate_gc_roots(item_mark);
                if let Err(err) = added {
                    heap.iterator_close_on_error(invoker, record.iterator, &err);
                    return Err(err);
                }
            }
        }
        Ok(collection)
    })();
    heap.truncate_gc_roots(mark);
    result
}

fn weak_map_get(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.get requires a WeakMap",
        ));
    };
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(ExoticObject::WeakMap(wm)) = heap.get_object(oid).exotic() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.get requires a WeakMap",
        ));
    };
    if !heap.can_be_held_weakly(key) {
        return Ok(JsValue::UNDEFINED);
    }
    Ok(wm
        .entries
        .get(&key.raw_bits())
        .copied()
        .unwrap_or(JsValue::UNDEFINED))
}

fn weak_map_set(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.set requires a WeakMap",
        ));
    };
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.can_be_held_weakly(key) {
        return Err(JsError::type_error("Invalid value used as weak map key"));
    }
    let Some(ExoticObject::WeakMap(wm)) = heap.get_object_mut(oid).exotic_mut() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.set requires a WeakMap",
        ));
    };
    wm.entries.insert(key.raw_bits(), val);
    Ok(this_val)
}

fn weak_map_has(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.has requires a WeakMap",
        ));
    };
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(ExoticObject::WeakMap(wm)) = heap.get_object(oid).exotic() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.has requires a WeakMap",
        ));
    };
    Ok(JsValue::from_bool(
        heap.can_be_held_weakly(key) && wm.entries.contains_key(&key.raw_bits()),
    ))
}

fn weak_map_delete(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.delete requires a WeakMap",
        ));
    };
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.can_be_held_weakly(key) {
        return Ok(JsValue::FALSE);
    }
    let Some(ExoticObject::WeakMap(wm)) = heap.get_object_mut(oid).exotic_mut() else {
        return Err(JsError::type_error(
            "WeakMap.prototype.delete requires a WeakMap",
        ));
    };
    Ok(JsValue::from_bool(
        wm.entries.remove(&key.raw_bits()).is_some(),
    ))
}

/// Returns the entries of the `WeakMap` `this_val`, or a `TypeError` that names `method`.
fn weak_map_entries_mut<'h>(
    heap: &'h mut Heap,
    this_val: JsValue,
    method: &str,
) -> JsResult<&'h mut FxHashMap<u64, JsValue>> {
    match this_val
        .as_obj_id()
        .and_then(|oid| heap.get_object_mut(oid).exotic_mut())
    {
        Some(ExoticObject::WeakMap(wm)) => Ok(&mut wm.entries),
        _ => Err(JsError::type_error(format!(
            "WeakMap.prototype.{method} requires a WeakMap"
        ))),
    }
}

fn weak_map_get_or_insert(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    weak_map_entries_mut(heap, this_val, "getOrInsert")?;
    if !heap.can_be_held_weakly(key) {
        return Err(JsError::type_error("Invalid value used as weak map key"));
    }
    let entries = weak_map_entries_mut(heap, this_val, "getOrInsert")?;
    Ok(*entries.entry(key.raw_bits()).or_insert(val))
}

fn weak_map_get_or_insert_computed(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    const NAME: &str = "getOrInsertComputed";
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let callback = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    weak_map_entries_mut(heap, this_val, NAME)?;
    if !heap.can_be_held_weakly(key) {
        return Err(JsError::type_error("Invalid value used as weak map key"));
    }
    if !heap.is_callable_val(callback) {
        return Err(JsError::type_error(
            "WeakMap.prototype.getOrInsertComputed callback is not a function",
        ));
    }
    if let Some(&existing) = weak_map_entries_mut(heap, this_val, NAME)?.get(&key.raw_bits()) {
        return Ok(existing);
    }
    let value = invoker.invoke(heap, callback, JsValue::UNDEFINED, &[key])?;
    // The callback may have added the key; its value is overwritten.
    weak_map_entries_mut(heap, this_val, NAME)?.insert(key.raw_bits(), value);
    Ok(value)
}

// --- WeakSet methods ---

fn weak_set_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    construct_weak_set(heap, invoker, args, None)
}

/// Constructs a `WeakSet` for `new_target`, whose `prototype` is the prototype of the
/// new object when `new_target` is given, before `add` is read.
pub(crate) fn construct_weak_set(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    new_target: Option<JsValue>,
) -> JsResult<JsValue> {
    let intrinsic = heap.protos.weak_set_proto;
    let proto = crate::builtins::collection_prototype(heap, invoker, new_target, intrinsic)?;
    let oid = heap.alloc_exotic_object(Some(intrinsic), ExoticObject::WeakSet(Box::default()));
    if proto != JsValue::from_obj_id(intrinsic) {
        heap.set_object_prototype_value(oid, proto);
    }
    initialize_weak_collection(heap, invoker, oid, args, "add")
}

fn weak_set_add(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakSet.prototype.add requires a WeakSet",
        ));
    };
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.can_be_held_weakly(val) {
        return Err(JsError::type_error("Invalid value used in weak set"));
    }
    let Some(ExoticObject::WeakSet(ws)) = heap.get_object_mut(oid).exotic_mut() else {
        return Err(JsError::type_error(
            "WeakSet.prototype.add requires a WeakSet",
        ));
    };
    ws.entries.insert(val.raw_bits());
    Ok(this_val)
}

fn weak_set_has(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakSet.prototype.has requires a WeakSet",
        ));
    };
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(ExoticObject::WeakSet(ws)) = heap.get_object(oid).exotic() else {
        return Err(JsError::type_error(
            "WeakSet.prototype.has requires a WeakSet",
        ));
    };
    Ok(JsValue::from_bool(
        heap.can_be_held_weakly(val) && ws.entries.contains(&val.raw_bits()),
    ))
}

fn weak_set_delete(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakSet.prototype.delete requires a WeakSet",
        ));
    };
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.can_be_held_weakly(val) {
        return Ok(JsValue::FALSE);
    }
    let Some(ExoticObject::WeakSet(ws)) = heap.get_object_mut(oid).exotic_mut() else {
        return Err(JsError::type_error(
            "WeakSet.prototype.delete requires a WeakSet",
        ));
    };
    Ok(JsValue::from_bool(ws.entries.remove(&val.raw_bits())))
}

// --- WeakRef methods ---

fn weak_ref_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.can_be_held_weakly(target) {
        return Err(JsError::type_error(
            "WeakRef: target must be an object or non-registered symbol",
        ));
    }
    let proto = heap.protos.weak_ref_proto;
    let oid = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::WeakRef(Box::new(WeakRefState {
            target: Some(target),
        })),
    );
    Ok(JsValue::from_obj_id(oid))
}

fn weak_ref_deref(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "WeakRef.prototype.deref requires a WeakRef",
        ));
    };
    let Some(ExoticObject::WeakRef(wr)) = heap.get_object(oid).exotic() else {
        return Err(JsError::type_error(
            "WeakRef.prototype.deref requires a WeakRef",
        ));
    };
    Ok(wr.target.unwrap_or(JsValue::UNDEFINED))
}

// --- FinalizationRegistry methods ---

fn fin_reg_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "FinalizationRegistry cleanup callback must be a function",
        ));
    }
    let proto = heap.protos.finalization_registry_proto;
    let oid = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::FinalizationRegistry(Box::new(FinalizationRegistryState {
            cleanup_callback: cb,
            cells: Vec::new(),
        })),
    );
    Ok(JsValue::from_obj_id(oid))
}

fn fin_reg_register(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "FinalizationRegistry.prototype.register requires a FinalizationRegistry",
        ));
    };
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let held_value = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let token = args.get(2).copied().filter(|v| !v.is_undefined());
    if !heap.can_be_held_weakly(target) {
        return Err(JsError::type_error(
            "FinalizationRegistry target must be an object or non-registered symbol",
        ));
    }
    if target == held_value {
        return Err(JsError::type_error(
            "FinalizationRegistry target and heldValue cannot be the same",
        ));
    }
    if let Some(t) = token
        && !heap.can_be_held_weakly(t)
    {
        return Err(JsError::type_error(
            "FinalizationRegistry unregisterToken must be an object or non-registered symbol",
        ));
    }
    let Some(ExoticObject::FinalizationRegistry(fr)) = heap.get_object_mut(oid).exotic_mut() else {
        return Err(JsError::type_error(
            "FinalizationRegistry.prototype.register requires a FinalizationRegistry",
        ));
    };
    fr.cells.push(FinalizationCell {
        target,
        held_value,
        unregister_token: token,
    });
    Ok(JsValue::UNDEFINED)
}

fn fin_reg_unregister(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "FinalizationRegistry.prototype.unregister requires a FinalizationRegistry",
        ));
    };
    let token = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.can_be_held_weakly(token) {
        return Err(JsError::type_error(
            "FinalizationRegistry unregisterToken must be an object or non-registered symbol",
        ));
    }
    let Some(ExoticObject::FinalizationRegistry(fr)) = heap.get_object_mut(oid).exotic_mut() else {
        return Err(JsError::type_error(
            "FinalizationRegistry.prototype.unregister requires a FinalizationRegistry",
        ));
    };
    let before = fr.cells.len();
    fr.cells.retain(|c| c.unregister_token != Some(token));
    Ok(JsValue::from_bool(fr.cells.len() < before))
}
