//! ECMAScript `Proxy` (all 13 essential traps + `Proxy.revocable`) and `Reflect`
//! (all 13 static reflection methods).

use sje_value::{JsValue, ObjId, StrId};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, PropKey, PropKind},
};

/// Internal slots of an ECMAScript `Proxy` exotic object.
#[derive(Clone, Debug)]
pub struct ProxyState {
    pub target: JsValue,
    pub handler: JsValue,
    pub revoked: bool,
}

impl Heap {
    /// Returns `(target, handler)` if `oid` is a `Proxy`, returning `TypeError` if revoked.
    pub fn proxy_parts(&self, oid: ObjId) -> JsResult<Option<(JsValue, JsValue)>> {
        match self.get_object(oid).exotic() {
            Some(ExoticObject::Proxy(p)) => {
                if p.revoked {
                    Err(JsError::type_error(
                        "Cannot perform operation on a revoked Proxy",
                    ))
                } else {
                    Ok(Some((p.target, p.handler)))
                }
            }
            _ => Ok(None),
        }
    }

    /// Returns `true` if `oid` is a `Proxy` exotic object.
    #[inline]
    pub fn is_proxy_obj(&self, oid: ObjId) -> bool {
        matches!(self.get_object(oid).exotic(), Some(ExoticObject::Proxy(_)))
    }

    fn get_proxy_trap(
        &mut self,
        invoker: &mut dyn JsInvoker,
        handler: JsValue,
        trap_name: &str,
    ) -> JsResult<Option<JsValue>> {
        let key = self.intern(trap_name);
        let trap = self.get_property_invoker(invoker, handler, key)?;
        if trap.is_undefined() || trap.is_null() {
            return Ok(None);
        }
        if !self.is_callable_val(trap) {
            return Err(JsError::type_error(format!(
                "Proxy trap '{trap_name}' is not a function"
            )));
        }
        Ok(Some(trap))
    }

    fn prop_key_to_js(&self, key: PropKey) -> JsValue {
        match key {
            PropKey::Str(s) => JsValue::from_str_id(s),
            PropKey::Sym(s) => JsValue::from_sym_id(s),
        }
    }

    /// Dispatches `[[Get]]` through a `Proxy` trap (or forwards to `target`).
    pub fn proxy_get(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        key: PropKey,
        receiver: JsValue,
    ) -> JsResult<JsValue> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(JsValue::UNDEFINED);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "get")? {
            let k = self.prop_key_to_js(key);
            return invoker.invoke(self, trap, handler, &[target, k, receiver]);
        }
        self.get_prop_key_invoker(invoker, target, key)
    }

    /// Dispatches `[[Set]]` through a `Proxy` trap (or forwards to `target`).
    pub fn proxy_set(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        key: PropKey,
        val: JsValue,
        receiver: JsValue,
    ) -> JsResult<bool> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(false);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "set")? {
            let k = self.prop_key_to_js(key);
            let res = invoker.invoke(self, trap, handler, &[target, k, val, receiver])?;
            return Ok(self.to_boolean(res));
        }
        self.set_prop_key_invoker(invoker, target, key, val)?;
        Ok(true)
    }

    /// Dispatches `[[HasProperty]]` (`in`) through a `Proxy` trap.
    pub fn proxy_has(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        key: PropKey,
    ) -> JsResult<bool> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(false);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "has")? {
            let k = self.prop_key_to_js(key);
            let res = invoker.invoke(self, trap, handler, &[target, k])?;
            return Ok(self.to_boolean(res));
        }
        let k = self.prop_key_to_js(key);
        self.has_property_invoker(invoker, target, k)
    }

    /// Dispatches `[[Delete]]` (`delete`) through a `Proxy` trap.
    pub fn proxy_delete(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        key: PropKey,
    ) -> JsResult<bool> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(false);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "deleteProperty")? {
            let k = self.prop_key_to_js(key);
            let res = invoker.invoke(self, trap, handler, &[target, k])?;
            return Ok(self.to_boolean(res));
        }
        let k = self.prop_key_to_js(key);
        self.delete_element_invoker(invoker, target, k)
    }

    /// Dispatches `[[Call]]` through a `Proxy` `apply` trap.
    pub fn proxy_apply(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        this_arg: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Err(JsError::type_error("Target is not a function"));
        };
        if !self.is_callable_val(target) {
            return Err(JsError::type_error("Proxy target is not callable"));
        }
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "apply")? {
            let args_arr = JsValue::from_arr_id(self.alloc_array(args.to_vec()));
            return invoker.invoke(self, trap, handler, &[target, this_arg, args_arr]);
        }
        invoker.invoke(self, target, this_arg, args)
    }

    /// Dispatches `[[Construct]]` through a `Proxy` `construct` trap.
    pub fn proxy_construct(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        args: &[JsValue],
        new_target: JsValue,
    ) -> JsResult<JsValue> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Err(JsError::type_error("Target is not a constructor"));
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "construct")? {
            let args_arr = JsValue::from_arr_id(self.alloc_array(args.to_vec()));
            let res = invoker.invoke(self, trap, handler, &[target, args_arr, new_target])?;
            if !res.is_object_like() {
                return Err(JsError::type_error(
                    "'construct' on proxy: trap returned non-object",
                ));
            }
            return Ok(res);
        }
        invoker.construct_value(self, target, args)
    }

    /// Dispatches `[[OwnPropertyKeys]]` through a `Proxy` `ownKeys` trap.
    pub fn proxy_own_keys(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
    ) -> JsResult<Vec<PropKey>> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(Vec::new());
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "ownKeys")? {
            let arr_val = invoker.invoke(self, trap, handler, &[target])?;
            let items = self.collect_iterable(invoker, arr_val)?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if let Some(sym) = item.as_sym_id() {
                    out.push(PropKey::Sym(sym));
                } else if let Some(s) = item.as_str_id() {
                    out.push(PropKey::Str(self.intern_str_id(s)));
                } else {
                    return Err(JsError::type_error(
                        "Proxy ownKeys trap must return strings or symbols",
                    ));
                }
            }
            return Ok(out);
        }
        self.ordinary_own_keys(target)
    }

    pub fn ordinary_own_keys(&mut self, target: JsValue) -> JsResult<Vec<PropKey>> {
        let mut keys = Vec::new();
        if let Some(oid) = target.as_obj_id() {
            for s in self.object_own_all_keys_mut(oid) {
                keys.push(PropKey::Str(s));
            }
            for sym in self.object_own_symbols(oid) {
                keys.push(PropKey::Sym(sym));
            }
        } else if let Some(aid) = target.as_arr_id() {
            let len = self.get_array(aid).elements.len();
            for i in 0..len {
                let s = self.intern(&i.to_string());
                keys.push(PropKey::Str(s));
            }
            keys.push(PropKey::Str(self.well_known.length));
        }
        Ok(keys)
    }

    /// Dispatches `[[GetPrototypeOf]]` through a `Proxy` trap.
    pub fn proxy_get_prototype_of(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
    ) -> JsResult<JsValue> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(JsValue::NULL);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "getPrototypeOf")? {
            let res = invoker.invoke(self, trap, handler, &[target])?;
            if !res.is_null() && !res.is_object_like() {
                return Err(JsError::type_error(
                    "'getPrototypeOf' on proxy: trap returned neither object nor null",
                ));
            }
            return Ok(res);
        }
        self.get_prototype_of_val(invoker, target)
    }

    /// Dispatches `[[SetPrototypeOf]]` through a `Proxy` trap.
    pub fn proxy_set_prototype_of(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        proto: JsValue,
    ) -> JsResult<bool> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(false);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "setPrototypeOf")? {
            let res = invoker.invoke(self, trap, handler, &[target, proto])?;
            return Ok(self.to_boolean(res));
        }
        self.set_prototype_of_val(invoker, target, proto)
    }

    /// Dispatches `[[IsExtensible]]` through a `Proxy` trap.
    pub fn proxy_is_extensible(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
    ) -> JsResult<bool> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(false);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "isExtensible")? {
            let res = invoker.invoke(self, trap, handler, &[target])?;
            return Ok(self.to_boolean(res));
        }
        if let Some(toid) = target.as_obj_id() {
            if self.is_proxy_obj(toid) {
                return self.proxy_is_extensible(invoker, toid);
            }
            return Ok(self.get_object(toid).is_extensible());
        }
        Ok(true)
    }

    /// Dispatches `[[PreventExtensions]]` through a `Proxy` trap.
    pub fn proxy_prevent_extensions(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
    ) -> JsResult<bool> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(false);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "preventExtensions")? {
            let res = invoker.invoke(self, trap, handler, &[target])?;
            return Ok(self.to_boolean(res));
        }
        if let Some(toid) = target.as_obj_id() {
            if self.is_proxy_obj(toid) {
                return self.proxy_prevent_extensions(invoker, toid);
            }
            self.object_prevent_extensions(toid);
        }
        Ok(true)
    }

    /// Dispatches `[[GetOwnProperty]]` through a `Proxy` trap.
    pub fn proxy_get_own_property_descriptor(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        key: PropKey,
    ) -> JsResult<JsValue> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(JsValue::UNDEFINED);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "getOwnPropertyDescriptor")? {
            let k = self.prop_key_to_js(key);
            return invoker.invoke(self, trap, handler, &[target, k]);
        }
        self.get_own_property_descriptor_val(invoker, target, key)
    }

    /// Dispatches `[[DefineOwnProperty]]` through a `Proxy` trap.
    pub fn proxy_define_property(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proxy_oid: ObjId,
        key: PropKey,
        desc_obj: JsValue,
    ) -> JsResult<bool> {
        let Some((target, handler)) = self.proxy_parts(proxy_oid)? else {
            return Ok(false);
        };
        if let Some(trap) = self.get_proxy_trap(invoker, handler, "defineProperty")? {
            let k = self.prop_key_to_js(key);
            let res = invoker.invoke(self, trap, handler, &[target, k, desc_obj])?;
            return Ok(self.to_boolean(res));
        }
        self.define_property_from_desc(invoker, target, key, desc_obj)
    }

    /// Helper: reads prototype of any JS value (handling Proxy transparently).
    pub fn get_prototype_of_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
    ) -> JsResult<JsValue> {
        if let Some(oid) = target.as_obj_id() {
            if self.is_proxy_obj(oid) {
                return self.proxy_get_prototype_of(invoker, oid);
            }
            return Ok(self
                .get_object(oid)
                .prototype()
                .map(JsValue::from_obj_id)
                .unwrap_or(JsValue::NULL));
        }
        if target.is_array() {
            return Ok(JsValue::from_obj_id(self.protos.array_proto));
        }
        if target.is_callable() {
            return Ok(JsValue::from_obj_id(self.protos.function_proto));
        }
        if target.is_map() {
            return Ok(JsValue::from_obj_id(self.protos.map_proto));
        }
        if target.is_set() {
            return Ok(JsValue::from_obj_id(self.protos.set_proto));
        }
        Ok(JsValue::NULL)
    }

    /// Helper: sets prototype of an object (handling Proxy transparently).
    pub fn set_prototype_of_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        proto: JsValue,
    ) -> JsResult<bool> {
        if !proto.is_null() && !proto.is_object_like() {
            return Err(JsError::type_error(
                "Object prototype may only be an Object or null",
            ));
        }
        let Some(oid) = target.as_obj_id() else {
            return Ok(false);
        };
        if self.is_proxy_obj(oid) {
            return self.proxy_set_prototype_of(invoker, oid, proto);
        }
        let new_proto = proto.as_obj_id();
        let obj = self.get_object(oid);
        if obj.prototype() == new_proto {
            return Ok(true);
        }
        if !obj.is_extensible() || obj.is_sealed() || obj.is_frozen() {
            return Ok(false);
        }
        // Cycle check
        let mut cur = new_proto;
        while let Some(p) = cur {
            if p == oid {
                return Ok(false);
            }
            cur = self.get_object(p).prototype();
        }
        self.get_object_mut(oid).set_prototype(new_proto);
        Ok(true)
    }

    /// Helper: builds a JS descriptor object for an own property (handling Proxy).
    pub fn get_own_property_descriptor_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
    ) -> JsResult<JsValue> {
        let Some(oid) = target.as_obj_id() else {
            return Ok(JsValue::UNDEFINED);
        };
        if self.is_proxy_obj(oid) {
            return self.proxy_get_own_property_descriptor(invoker, oid, key);
        }
        if let PropKey::Str(k) = key
            && matches!(
                self.get_object(oid).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            )
            && let Some(num) = crate::binary::canonical_numeric_index_string(self.get_str(k))
        {
            let Some(len) = self.typed_array_len_checked(oid) else {
                return Ok(JsValue::UNDEFINED);
            };
            let Some(idx) = crate::binary::valid_integer_index(num, len) else {
                return Ok(JsValue::UNDEFINED);
            };
            let val = self.typed_array_get_elem(oid, idx);
            let desc = self.alloc_object_with_capacity(4);
            let k_val = self.intern("value");
            let k_w = self.intern("writable");
            let k_enum = self.intern("enumerable");
            let k_conf = self.intern("configurable");
            self.set_object_prop(desc, k_val, val);
            self.set_object_prop(desc, k_w, JsValue::TRUE);
            self.set_object_prop(desc, k_enum, JsValue::TRUE);
            self.set_object_prop(desc, k_conf, JsValue::TRUE);
            return Ok(JsValue::from_obj_id(desc));
        }
        let Some(attrs) = self.get_own_prop_attrs(oid, key) else {
            return Ok(JsValue::UNDEFINED);
        };
        let desc = self.alloc_object_with_capacity(4);
        match attrs.kind {
            PropKind::Data { writable } => {
                let raw = self
                    .get_own_raw_value(oid, key)
                    .unwrap_or(JsValue::UNDEFINED);
                let k_val = self.intern("value");
                let k_w = self.intern("writable");
                self.set_object_prop(desc, k_val, raw);
                self.set_object_prop(desc, k_w, JsValue::from_bool(writable));
            }
            PropKind::Accessor { get, set } => {
                let k_get = self.intern("get");
                let k_set = self.intern("set");
                self.set_object_prop(desc, k_get, get);
                self.set_object_prop(desc, k_set, set);
            }
        }
        let k_enum = self.intern("enumerable");
        let k_conf = self.intern("configurable");
        self.set_object_prop(desc, k_enum, JsValue::from_bool(attrs.enumerable));
        self.set_object_prop(desc, k_conf, JsValue::from_bool(attrs.configurable));
        Ok(JsValue::from_obj_id(desc))
    }

    /// Evaluates `HasOwnProperty(target, key)` per ECMA-262 7.3.12, dispatching
    /// `[[GetOwnProperty]]` through `Proxy` traps when `target` is a `Proxy`.
    pub fn has_own_property_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: StrId,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id() {
            if self.is_proxy_obj(oid) {
                let Some((proxy_target, handler)) = self.proxy_parts(oid)? else {
                    return Ok(false);
                };
                if let Some(trap) =
                    self.get_proxy_trap(invoker, handler, "getOwnPropertyDescriptor")?
                {
                    let res = invoker.invoke(
                        self,
                        trap,
                        handler,
                        &[proxy_target, JsValue::from_str_id(key)],
                    )?;
                    if res.is_undefined() {
                        return Ok(false);
                    }
                    if !res.is_object_like() {
                        return Err(JsError::type_error(
                            "'getOwnPropertyDescriptor' on proxy: trap returned neither object nor undefined",
                        ));
                    }
                    return Ok(true);
                }
                return self.has_own_property_invoker(invoker, proxy_target, key);
            }
            return Ok(self.has_own_object_prop(oid, key));
        }
        if let Some(fid) = target.as_func_id() {
            if key == self.well_known.length
                || key == self.well_known.name
                || key == self.well_known.prototype
            {
                return Ok(true);
            }
            return Ok(self
                .get_closure(fid)
                .extra_props
                .is_some_and(|extra| self.has_own_object_prop(extra, key)));
        }
        if target.as_native_fn_id().is_some() {
            return Ok(key == self.well_known.length || key == self.well_known.name);
        }
        if let Some(aid) = target.as_arr_id() {
            return Ok(key == self.well_known.length
                || self
                    .get_str(key)
                    .parse::<usize>()
                    .is_ok_and(|i| i < self.get_array(aid).elements.len())
                || self
                    .get_array(aid)
                    .extra_props
                    .is_some_and(|extra| self.has_own_object_prop(extra, key)));
        }
        Ok(false)
    }

    /// Helper: defines an own property from a JS descriptor object (returning bool success).
    pub fn define_property_from_desc(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
        desc_val: JsValue,
    ) -> JsResult<bool> {
        let Some(oid) = target.as_obj_id() else {
            return Err(JsError::type_error("Target must be an object"));
        };
        if self.is_proxy_obj(oid) {
            return self.proxy_define_property(invoker, oid, key, desc_val);
        }
        if !desc_val.is_object_like() {
            return Err(JsError::type_error(
                "Property description must be an object",
            ));
        }
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(desc_val);
        let res = (|| -> JsResult<bool> {
            let read_opt = |heap: &mut Heap,
                            inv: &mut dyn JsInvoker,
                            name: &str|
             -> JsResult<Option<JsValue>> {
                let k = heap.intern(name);
                if heap.has_property_invoker(inv, desc_val, JsValue::from_str_id(k))? {
                    let v = heap.get_property_invoker(inv, desc_val, k)?;
                    heap.push_temp_root(v);
                    Ok(Some(v))
                } else {
                    Ok(None)
                }
            };
            let value = read_opt(self, invoker, "value")?;
            let writable = read_opt(self, invoker, "writable")?.map(|v| self.to_boolean(v));
            let get = read_opt(self, invoker, "get")?;
            let set = read_opt(self, invoker, "set")?;
            let enumerable = read_opt(self, invoker, "enumerable")?.map(|v| self.to_boolean(v));
            let configurable = read_opt(self, invoker, "configurable")?.map(|v| self.to_boolean(v));
            self.object_define_own_property_invoker(
                invoker,
                oid,
                key,
                value,
                writable,
                get,
                set,
                enumerable,
                configurable,
            )
        })();
        self.truncate_temp_roots(root_mark);
        res
    }
}

/// Installs global `Proxy` (with `Proxy.revocable`) and `Reflect` (all 13 methods).
pub fn install_proxy_and_reflect(heap: &mut Heap) {
    // --- Proxy ---
    let proxy_ctor = heap.alloc_object();
    let call_key = heap.intern("__call__");
    let ctor_fn = heap.register_native_fn("Proxy", 2, proxy_ctor_fn);
    heap.set_object_prop(proxy_ctor, call_key, JsValue::from_native_fn_id(ctor_fn));
    install_method(heap, proxy_ctor, "revocable", 2, proxy_revocable);
    heap.set_global("Proxy", JsValue::from_obj_id(proxy_ctor));

    // --- Reflect ---
    let reflect = heap.alloc_object();
    install_method(heap, reflect, "apply", 3, reflect_apply);
    install_method(heap, reflect, "construct", 2, reflect_construct);
    install_method(heap, reflect, "defineProperty", 3, reflect_define_property);
    install_method(heap, reflect, "deleteProperty", 2, reflect_delete_property);
    install_method(heap, reflect, "get", 2, reflect_get);
    install_method(
        heap,
        reflect,
        "getOwnPropertyDescriptor",
        2,
        reflect_get_own_property_descriptor,
    );
    install_method(heap, reflect, "getPrototypeOf", 1, reflect_get_prototype_of);
    install_method(heap, reflect, "has", 2, reflect_has);
    install_method(heap, reflect, "isExtensible", 1, reflect_is_extensible);
    install_method(heap, reflect, "ownKeys", 1, reflect_own_keys);
    install_method(
        heap,
        reflect,
        "preventExtensions",
        1,
        reflect_prevent_extensions,
    );
    install_method(heap, reflect, "set", 3, reflect_set);
    install_method(heap, reflect, "setPrototypeOf", 2, reflect_set_prototype_of);
    let sym_tag = heap.well_known_symbols.to_string_tag;
    let tag_v = JsValue::from_str_id(heap.intern("Reflect"));
    heap.set_object_symbol_prop(reflect, sym_tag, tag_v);
    heap.set_global("Reflect", JsValue::from_obj_id(reflect));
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

fn make_proxy_obj(heap: &mut Heap, target: JsValue, handler: JsValue) -> JsResult<ObjId> {
    if !target.is_object_like() || !handler.is_object_like() {
        return Err(JsError::type_error(
            "Cannot create proxy with a non-object as target or handler",
        ));
    }
    if let Some(toid) = target.as_obj_id() {
        heap.proxy_parts(toid)?;
    }
    if let Some(hoid) = handler.as_obj_id() {
        heap.proxy_parts(hoid)?;
    }
    let proto = heap.protos.object_proto;
    Ok(heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::Proxy(Box::new(ProxyState {
            target,
            handler,
            revoked: false,
        })),
    ))
}

fn proxy_ctor_fn(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let handler = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    Ok(JsValue::from_obj_id(make_proxy_obj(heap, target, handler)?))
}

fn proxy_revocable(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let handler = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let p_oid = make_proxy_obj(heap, target, handler)?;
    let revoke_fn = heap.alloc_exotic_object(
        Some(heap.protos.function_proto),
        ExoticObject::BoundNative {
            func: proxy_revoke_action,
            state: p_oid,
        },
    );
    let res = heap.alloc_object_with_capacity(2);
    let k_proxy = heap.intern("proxy");
    let k_revoke = heap.intern("revoke");
    heap.set_object_prop(res, k_proxy, JsValue::from_obj_id(p_oid));
    heap.set_object_prop(res, k_revoke, JsValue::from_obj_id(revoke_fn));
    Ok(JsValue::from_obj_id(res))
}

fn proxy_revoke_action(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(p_oid) = this_val.as_obj_id()
        && let Some(ExoticObject::Proxy(p)) = heap.get_object_mut(p_oid).exotic_mut()
    {
        p.revoked = true;
        p.target = JsValue::UNDEFINED;
        p.handler = JsValue::UNDEFINED;
    }
    Ok(JsValue::UNDEFINED)
}

// ============================================================================
// Reflect.* (all 13 methods)
// ============================================================================

fn require_object_arg(val: JsValue, method: &str) -> JsResult<()> {
    if !val.is_object_like() {
        return Err(JsError::type_error(format!(
            "Reflect.{method} called on non-object"
        )));
    }
    Ok(())
}

fn reflect_apply(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let arg_list = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(target) {
        return Err(JsError::type_error("Reflect.apply target is not callable"));
    }
    let call_args = extract_array_like(heap, invoker, arg_list)?;
    invoker.invoke(heap, target, this_arg, &call_args)
}

fn reflect_construct(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let arg_list = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let call_args = extract_array_like(heap, invoker, arg_list)?;
    let inst = invoker.construct_value(heap, target, &call_args)?;
    if let Some(&new_target) = args.get(2)
        && new_target != target
        && let Some(inst_oid) = inst.as_obj_id()
    {
        let proto_key = heap.well_known.prototype;
        let nt_proto = heap.get_property_invoker(invoker, new_target, proto_key)?;
        if let Some(pid) = nt_proto.as_obj_id() {
            heap.get_object_mut(inst_oid).set_prototype(Some(pid));
        }
    }
    Ok(inst)
}

fn extract_array_like(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    val: JsValue,
) -> JsResult<Vec<JsValue>> {
    if !val.is_object_like() {
        return Err(JsError::type_error(
            "CreateListFromArrayLike called on non-object",
        ));
    }
    if let Some(aid) = val.as_arr_id() {
        return Ok(heap.get_array(aid).elements.clone());
    }
    let k_len = heap.well_known.length;
    let len_v = heap.get_property_invoker(invoker, val, k_len)?;
    let len = heap.to_uint32_val(len_v) as usize;
    let mut out = Vec::with_capacity(len);
    let root_mark = heap.temp_roots_mark();
    let res = (|| -> JsResult<()> {
        for i in 0..len {
            let elem = heap.get_element_invoker(invoker, val, JsValue::from_i32(i as i32))?;
            heap.push_temp_root(elem);
            out.push(elem);
        }
        Ok(())
    })();
    heap.truncate_temp_roots(root_mark);
    res?;
    Ok(out)
}

fn reflect_get(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "get")?;
    let key = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let receiver = args.get(2).copied().unwrap_or(target);
    if let Some(oid) = target.as_obj_id()
        && heap.is_proxy_obj(oid)
    {
        return heap.proxy_get(invoker, oid, key, receiver);
    }
    if receiver != target
        && let Some(oid) = target.as_obj_id()
        && let Some((_, attrs, val)) = heap.lookup_prop_in_chain(oid, key)
    {
        if let PropKind::Accessor { get, .. } = attrs.kind {
            return if heap.is_callable_val(get) {
                invoker.invoke(heap, get, receiver, &[])
            } else {
                Ok(JsValue::UNDEFINED)
            };
        }
        return Ok(val);
    }
    heap.get_prop_key_invoker(invoker, target, key)
}

fn reflect_set(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "set")?;
    let key = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let val = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let receiver = args.get(3).copied().unwrap_or(target);
    if let Some(oid) = target.as_obj_id()
        && heap.is_proxy_obj(oid)
    {
        let ok = heap.proxy_set(invoker, oid, key, val, receiver)?;
        return Ok(JsValue::from_bool(ok));
    }
    if let Some(oid) = target.as_obj_id() {
        let obj = heap.get_object(oid);
        if obj.is_frozen() {
            return Ok(JsValue::FALSE);
        }
        if let Some(attrs) = heap.get_own_prop_attrs(oid, key) {
            match attrs.kind {
                PropKind::Data { writable: false } => return Ok(JsValue::FALSE),
                PropKind::Accessor { set, .. } => {
                    return if heap.is_callable_val(set) {
                        invoker.invoke(heap, set, receiver, &[val])?;
                        Ok(JsValue::TRUE)
                    } else {
                        Ok(JsValue::FALSE)
                    };
                }
                PropKind::Data { writable: true } => {}
            }
        } else if !obj.is_extensible() || obj.is_sealed() {
            return Ok(JsValue::FALSE);
        }
    }
    heap.set_prop_key_invoker(invoker, target, key, val)?;
    Ok(JsValue::TRUE)
}

fn reflect_has(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "has")?;
    let key = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let ok = heap.has_property_invoker(invoker, target, key)?;
    Ok(JsValue::from_bool(ok))
}

fn reflect_delete_property(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "deleteProperty")?;
    let key = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let ok = heap.delete_element_invoker(invoker, target, key)?;
    Ok(JsValue::from_bool(ok))
}

fn reflect_define_property(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "defineProperty")?;
    let key = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let desc = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let ok = heap.define_property_from_desc(invoker, target, key, desc)?;
    Ok(JsValue::from_bool(ok))
}

fn reflect_get_own_property_descriptor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "getOwnPropertyDescriptor")?;
    let key = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    heap.get_own_property_descriptor_val(invoker, target, key)
}

fn reflect_get_prototype_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "getPrototypeOf")?;
    heap.get_prototype_of_val(invoker, target)
}

fn reflect_set_prototype_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "setPrototypeOf")?;
    let proto = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let ok = heap.set_prototype_of_val(invoker, target, proto)?;
    Ok(JsValue::from_bool(ok))
}

fn reflect_is_extensible(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "isExtensible")?;
    let ok = if let Some(oid) = target.as_obj_id() {
        if heap.is_proxy_obj(oid) {
            heap.proxy_is_extensible(invoker, oid)?
        } else {
            heap.get_object(oid).is_extensible()
        }
    } else {
        true
    };
    Ok(JsValue::from_bool(ok))
}

fn reflect_prevent_extensions(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "preventExtensions")?;
    let ok = if let Some(oid) = target.as_obj_id() {
        if heap.is_proxy_obj(oid) {
            heap.proxy_prevent_extensions(invoker, oid)?
        } else {
            heap.object_prevent_extensions(oid);
            true
        }
    } else {
        true
    };
    Ok(JsValue::from_bool(ok))
}

fn reflect_own_keys(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "ownKeys")?;
    let keys = if let Some(oid) = target.as_obj_id()
        && heap.is_proxy_obj(oid)
    {
        heap.proxy_own_keys(invoker, oid)?
    } else {
        heap.ordinary_own_keys(target)?
    };
    let vals: Vec<JsValue> = keys
        .into_iter()
        .map(|k| match k {
            PropKey::Str(s) => JsValue::from_str_id(s),
            PropKey::Sym(s) => JsValue::from_sym_id(s),
        })
        .collect();
    Ok(JsValue::from_arr_id(heap.alloc_array(vals)))
}
