//! ECMAScript weak collections and references: `WeakMap`, `WeakSet`, `WeakRef`,
//! and `FinalizationRegistry`, supporting both object and non-registered Symbol
//! keys (ES2023) and full GC ephemeron/finalizer integration.

use rustc_hash::{FxHashMap, FxHashSet};
use sje_value::{JsValue, ObjId};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker},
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
pub fn install_weak_builtins(heap: &mut Heap) {
    let proto_key = heap.well_known.prototype;
    let call_key = heap.intern("__call__");
    let sym_tag = heap.well_known_symbols.to_string_tag;

    // --- WeakMap ---
    let wm_proto = heap.protos.weak_map_proto;
    install_method(heap, wm_proto, "get", 1, weak_map_get);
    install_method(heap, wm_proto, "set", 2, weak_map_set);
    install_method(heap, wm_proto, "has", 1, weak_map_has);
    install_method(heap, wm_proto, "delete", 1, weak_map_delete);
    let wm_tag = JsValue::from_str_id(heap.intern("WeakMap"));
    heap.set_object_symbol_prop(wm_proto, sym_tag, wm_tag);
    let wm_ctor = heap.alloc_object();
    heap.set_object_prop(wm_ctor, proto_key, JsValue::from_obj_id(wm_proto));
    let wm_fn = heap.register_native_fn("WeakMap", 0, weak_map_ctor);
    heap.set_object_prop(wm_ctor, call_key, JsValue::from_native_fn_id(wm_fn));
    heap.set_global("WeakMap", JsValue::from_obj_id(wm_ctor));

    // --- WeakSet ---
    let ws_proto = heap.protos.weak_set_proto;
    install_method(heap, ws_proto, "add", 1, weak_set_add);
    install_method(heap, ws_proto, "has", 1, weak_set_has);
    install_method(heap, ws_proto, "delete", 1, weak_set_delete);
    let ws_tag = JsValue::from_str_id(heap.intern("WeakSet"));
    heap.set_object_symbol_prop(ws_proto, sym_tag, ws_tag);
    let ws_ctor = heap.alloc_object();
    heap.set_object_prop(ws_ctor, proto_key, JsValue::from_obj_id(ws_proto));
    let ws_fn = heap.register_native_fn("WeakSet", 0, weak_set_ctor);
    heap.set_object_prop(ws_ctor, call_key, JsValue::from_native_fn_id(ws_fn));
    heap.set_global("WeakSet", JsValue::from_obj_id(ws_ctor));

    // --- WeakRef ---
    let wr_proto = heap.protos.weak_ref_proto;
    install_method(heap, wr_proto, "deref", 0, weak_ref_deref);
    let wr_tag = JsValue::from_str_id(heap.intern("WeakRef"));
    heap.set_object_symbol_prop(wr_proto, sym_tag, wr_tag);
    let wr_ctor = heap.alloc_object();
    heap.set_object_prop(wr_ctor, proto_key, JsValue::from_obj_id(wr_proto));
    let wr_fn = heap.register_native_fn("WeakRef", 1, weak_ref_ctor);
    heap.set_object_prop(wr_ctor, call_key, JsValue::from_native_fn_id(wr_fn));
    heap.set_global("WeakRef", JsValue::from_obj_id(wr_ctor));

    // --- FinalizationRegistry ---
    let fr_proto = heap.protos.finalization_registry_proto;
    install_method(heap, fr_proto, "register", 2, fin_reg_register);
    install_method(heap, fr_proto, "unregister", 1, fin_reg_unregister);
    let fr_tag = JsValue::from_str_id(heap.intern("FinalizationRegistry"));
    heap.set_object_symbol_prop(fr_proto, sym_tag, fr_tag);
    let fr_ctor = heap.alloc_object();
    heap.set_object_prop(fr_ctor, proto_key, JsValue::from_obj_id(fr_proto));
    let fr_fn = heap.register_native_fn("FinalizationRegistry", 1, fin_reg_ctor);
    heap.set_object_prop(fr_ctor, call_key, JsValue::from_native_fn_id(fr_fn));
    heap.set_global("FinalizationRegistry", JsValue::from_obj_id(fr_ctor));
}

fn install_method(
    heap: &mut Heap,
    obj: ObjId,
    name: &str,
    arity: u16,
    func: crate::heap::NativeFn,
) {
    let key = heap.intern(name);
    let fid = heap.register_native_fn(name, arity, func);
    heap.set_object_prop(obj, key, JsValue::from_native_fn_id(fid));
}

// --- WeakMap methods ---

fn weak_map_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let proto = heap.protos.weak_map_proto;
    let oid = heap.alloc_exotic_object(Some(proto), ExoticObject::WeakMap(Box::default()));
    if let Some(&src) = args.first()
        && !src.is_undefined()
        && !src.is_null()
    {
        let pairs = heap.collect_iterable(invoker, src)?;
        for pair in pairs {
            if !pair.is_object_like() {
                return Err(JsError::type_error("Iterator value is not an entry object"));
            }
            let k = heap.get_element_invoker(invoker, pair, JsValue::from_i32(0))?;
            let v = heap.get_element_invoker(invoker, pair, JsValue::from_i32(1))?;
            if !heap.can_be_held_weakly(k) {
                return Err(JsError::type_error("Invalid value used as weak map key"));
            }
            if let Some(ExoticObject::WeakMap(wm)) = heap.get_object_mut(oid).exotic_mut() {
                wm.entries.insert(k.raw_bits(), v);
            }
        }
    }
    Ok(JsValue::from_obj_id(oid))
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

// --- WeakSet methods ---

fn weak_set_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let proto = heap.protos.weak_set_proto;
    let oid = heap.alloc_exotic_object(Some(proto), ExoticObject::WeakSet(Box::default()));
    if let Some(&src) = args.first()
        && !src.is_undefined()
        && !src.is_null()
    {
        let items = heap.collect_iterable(invoker, src)?;
        for item in items {
            if !heap.can_be_held_weakly(item) {
                return Err(JsError::type_error("Invalid value used in weak set"));
            }
            if let Some(ExoticObject::WeakSet(ws)) = heap.get_object_mut(oid).exotic_mut() {
                ws.entries.insert(item.raw_bits());
            }
        }
    }
    Ok(JsValue::from_obj_id(oid))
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
