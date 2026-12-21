//! ECMAScript `Proxy` (all 13 essential traps + `Proxy.revocable`) and `Reflect`
//! (all 13 static reflection methods).

use rustc_hash::FxHashSet;
use sje_value::{ArrId, FuncId, JsValue, ObjId, StrId, format_js_number};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{FnNameSlot, Heap, JsInvoker, NativeCallSlots, PropAttrs, PropKey, PropKind},
};

/// The kind of a class element that [`Heap::define_method_property`] defines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MethodKind {
    /// A method, defined as a data property.
    Method,
    /// A getter.
    Getter,
    /// A setter.
    Setter,
}

/// Internal slots of an ECMAScript `Proxy` exotic object.
#[derive(Clone, Debug)]
pub struct ProxyState {
    pub target: JsValue,
    pub handler: JsValue,
    pub revoked: bool,
    pub is_callable: bool,
    pub is_constructor: bool,
}

/// A property descriptor whose fields are present only when the descriptor
/// object that it was read from has them.
#[derive(Clone, Copy, Debug, Default)]
pub struct PropertyDescriptor {
    pub value: Option<JsValue>,
    pub writable: Option<bool>,
    pub get: Option<JsValue>,
    pub set: Option<JsValue>,
    pub enumerable: Option<bool>,
    pub configurable: Option<bool>,
}

pub(crate) fn parse_canonical_array_index(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    let idx = s.parse::<u32>().ok()?;
    (idx < u32::MAX).then_some(idx as usize)
}

/// Classifies an ECMA-262 `CanonicalNumericIndexString`.
///
/// Returns `None` if `s` is not a canonical numeric index string,
/// `Some(Some(idx))` if `s` is a canonical non-negative integer index, and
/// `Some(None)` for any other canonical numeric index string (such as `"-0"`,
/// `"-1"`, `"1.5"`, `"NaN"`, `"Infinity"`, or `"-Infinity"`).
fn canonical_numeric_index(s: &str) -> Option<Option<usize>> {
    if s == "-0" || s == "NaN" || s == "Infinity" || s == "-Infinity" {
        return Some(None);
    }
    if s.is_empty()
        || s.bytes().next().is_some_and(|b| b.is_ascii_whitespace())
        || s.bytes().last().is_some_and(|b| b.is_ascii_whitespace())
    {
        return None;
    }
    if s.bytes().all(|b| b.is_ascii_digit()) && (s.len() == 1 || !s.starts_with('0')) {
        if let Ok(idx) = s.parse::<usize>()
            && (idx as u64) <= 9_007_199_254_740_991
        {
            return Some(Some(idx));
        }
        let n = s.parse::<f64>().ok()?;
        return (format_js_number(n) == s).then_some(None);
    }
    let n = s.parse::<f64>().ok()?;
    (n.is_finite() && format_js_number(n) == s).then_some(None)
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

    pub(crate) fn prop_key_to_js(&self, key: PropKey) -> JsValue {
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
        let k = self.prop_key_to_js(key);
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        self.push_temp_root(k);
        self.push_temp_root(receiver);
        let res = (|| -> JsResult<JsValue> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "get")? {
                let trap_result = invoker.invoke(self, trap, handler, &[target, k, receiver])?;
                self.push_temp_root(trap_result);
                self.validate_proxy_get_result(invoker, target, key, trap_result)?;
                return Ok(trap_result);
            }
            if let Some(toid) = target.as_obj_id()
                && self.is_proxy_obj(toid)
            {
                return self.proxy_get(invoker, toid, key, receiver);
            }
            self.get_prop_key_with_receiver_invoker(invoker, target, key, receiver)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    fn validate_proxy_get_result(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
        trap_result: JsValue,
    ) -> JsResult<()> {
        if let Some(toid) = target.as_obj_id() {
            if self.is_proxy_obj(toid) {
                let desc = self.proxy_get_own_property_descriptor(invoker, toid, key)?;
                if desc.is_undefined() {
                    return Ok(());
                }
                let root_len = self.temp_roots.len();
                self.temp_roots.push(desc);
                let res = self.validate_proxy_get_desc(invoker, desc, trap_result);
                self.temp_roots.truncate(root_len);
                return res;
            }
            // The invariant check reads `[[GetOwnProperty]]` of the target.
            self.module_namespace_evaluate(invoker, toid, Some(key))?;
            return self.validate_ordinary_get_invariant(toid, key, trap_result);
        }
        if let Some(aid) = target.as_arr_id() {
            if let PropKey::Str(s) = key
                && s == self.well_known.length
                && !self.get_array(aid).length_writable
            {
                let len = JsValue::from_number(self.get_array(aid).elements.len() as f64);
                if !self.same_value(trap_result, len) {
                    return Err(JsError::type_error(
                        "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value",
                    ));
                }
                return Ok(());
            }
            if let Some(extra) = self.get_array(aid).extra_props {
                return self.validate_ordinary_get_invariant(extra, key, trap_result);
            }
        }
        if let Some(fid) = target.as_func_id() {
            if let PropKey::Str(s) = key
                && self.is_builtin_closure_prototype(fid, s)
                && !self.get_closure(fid).prototype_writable
            {
                let proto = self.closure_prototype_value(fid);
                if !self.same_value(trap_result, proto) {
                    return Err(JsError::type_error(
                        "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value",
                    ));
                }
                return Ok(());
            }
            if let Some(extra) = self.get_closure(fid).extra_props {
                return self.validate_ordinary_get_invariant(extra, key, trap_result);
            }
        }
        if let Some(extra) = self.aux_extra_props(target) {
            return self.validate_ordinary_get_invariant(extra, key, trap_result);
        }
        Ok(())
    }

    fn validate_proxy_get_desc(
        &mut self,
        invoker: &mut dyn JsInvoker,
        desc: JsValue,
        trap_result: JsValue,
    ) -> JsResult<()> {
        let k_conf = self.intern("configurable");
        let configurable =
            self.has_property_invoker(invoker, desc, JsValue::from_str_id(k_conf))? && {
                let v = self.get_property_invoker(invoker, desc, k_conf)?;
                self.to_boolean(v)
            };
        if configurable {
            return Ok(());
        }
        let k_get = self.intern("get");
        let k_set = self.intern("set");
        let has_get = self.has_property_invoker(invoker, desc, JsValue::from_str_id(k_get))?;
        let has_set = self.has_property_invoker(invoker, desc, JsValue::from_str_id(k_set))?;
        if has_get || has_set {
            let getter = if has_get {
                self.get_property_invoker(invoker, desc, k_get)?
            } else {
                JsValue::UNDEFINED
            };
            if getter.is_undefined() && !trap_result.is_undefined() {
                return Err(JsError::type_error(
                    "'get' on proxy: property is a non-configurable accessor property without a getter on the proxy target but the proxy did not return undefined",
                ));
            }
            return Ok(());
        }
        let k_w = self.intern("writable");
        let writable = self.has_property_invoker(invoker, desc, JsValue::from_str_id(k_w))? && {
            let v = self.get_property_invoker(invoker, desc, k_w)?;
            self.to_boolean(v)
        };
        if !writable {
            let k_val = self.intern("value");
            let target_val =
                if self.has_property_invoker(invoker, desc, JsValue::from_str_id(k_val))? {
                    self.get_property_invoker(invoker, desc, k_val)?
                } else {
                    JsValue::UNDEFINED
                };
            if !self.same_value(trap_result, target_val) {
                return Err(JsError::type_error(
                    "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value",
                ));
            }
        }
        Ok(())
    }

    fn validate_ordinary_get_invariant(
        &mut self,
        oid: ObjId,
        key: PropKey,
        trap_result: JsValue,
    ) -> JsResult<()> {
        let Some(attrs) = self.get_own_prop_attrs(oid, key) else {
            return Ok(());
        };
        if attrs.configurable {
            return Ok(());
        }
        match attrs.kind {
            PropKind::Data { writable: false } => {
                let target_val = match self.typed_array_own_index(oid, key) {
                    Some(idx) => self.typed_array_get_elem(oid, idx),
                    None => self
                        .string_wrapper_index_value(oid, key)
                        .or_else(|| self.get_own_raw_value(oid, key))
                        .unwrap_or(JsValue::UNDEFINED),
                };
                if !self.same_value(trap_result, target_val) {
                    return Err(JsError::type_error(
                        "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value",
                    ));
                }
            }
            PropKind::Accessor { get, .. } if get.is_undefined() && !trap_result.is_undefined() => {
                return Err(JsError::type_error(
                    "'get' on proxy: property is a non-configurable accessor property without a getter on the proxy target but the proxy did not return undefined",
                ));
            }
            _ => {}
        }
        Ok(())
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
        let k = self.prop_key_to_js(key);
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        self.push_temp_root(k);
        self.push_temp_root(val);
        self.push_temp_root(receiver);
        let res = (|| -> JsResult<bool> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "set")? {
                let res = invoker.invoke(self, trap, handler, &[target, k, val, receiver])?;
                let success = self.to_boolean(res);
                if success
                    && let Some(desc) = self.get_own_property_val(invoker, target, key)?
                    && desc.configurable == Some(false)
                    && (desc.set.is_some_and(|s| s.is_undefined())
                        || (desc.writable == Some(false)
                            && desc.value.is_some_and(|v| !self.same_value(v, val))))
                {
                    return Err(JsError::type_error(
                        "Proxy set trap contradicts a non-configurable property",
                    ));
                }
                return Ok(success);
            }
            self.ordinary_set(invoker, target, key, val, receiver)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Performs ECMA-262 `OrdinarySet` / `OrdinarySetWithOwnDescriptor`, writing
    /// data properties onto `receiver` and invoking accessors with `this = receiver`.
    pub fn ordinary_set(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
        val: JsValue,
        receiver: JsValue,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id() {
            if self.is_proxy_obj(oid) {
                return self.proxy_set(invoker, oid, key, val, receiver);
            }
            if self.is_module_namespace(oid) {
                // `[[Set]]` of a module namespace object always fails.
                return Ok(false);
            }
            if let PropKey::Str(s) = key
                && matches!(
                    self.get_object(oid).exotic(),
                    Some(ExoticObject::TypedArray(_))
                )
                && let Some(numeric_idx) = canonical_numeric_index(self.get_str(s))
            {
                if self.typed_array_is_immutable(oid) {
                    return Ok(false);
                }
                if receiver == target {
                    return self.typed_array_set_elem(
                        invoker,
                        oid,
                        numeric_idx.unwrap_or(usize::MAX),
                        val,
                    );
                }
                if numeric_idx.is_none_or(|idx| idx >= self.typed_array_len(oid)) {
                    return Ok(true);
                }
            }
        }

        let own_desc = match self.get_own_prop_attrs_val(target, key) {
            Some(attrs) => attrs,
            None => {
                let parent = self.get_prototype_of_val(invoker, target)?;
                if !parent.is_null() {
                    return self.ordinary_set(invoker, parent, key, val, receiver);
                }
                PropAttrs::default()
            }
        };

        match own_desc.kind {
            PropKind::Accessor { set, .. } => {
                if self.is_callable_val(set) {
                    invoker.invoke(self, set, receiver, &[val])?;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            PropKind::Data { writable: false } => Ok(false),
            PropKind::Data { writable: true } => {
                if !receiver.is_object_like() {
                    return Ok(false);
                }
                self.ordinary_set_on_receiver(invoker, receiver, key, val)
            }
        }
    }

    pub(crate) fn get_own_prop_attrs_val(
        &self,
        target: JsValue,
        key: PropKey,
    ) -> Option<PropAttrs> {
        if let Some(oid) = target.as_obj_id() {
            if let PropKey::Str(s) = key
                && matches!(
                    self.get_object(oid).exotic(),
                    Some(ExoticObject::TypedArray(_))
                )
                && let Some(numeric_idx) = canonical_numeric_index(self.get_str(s))
            {
                let mutable = !self.typed_array_is_immutable(oid);
                return numeric_idx
                    .filter(|&idx| idx < self.typed_array_len(oid))
                    .map(|_| PropAttrs {
                        kind: PropKind::Data { writable: mutable },
                        enumerable: true,
                        configurable: mutable,
                    });
            }
            return self.get_own_prop_attrs(oid, key);
        }
        if let Some(aid) = target.as_arr_id() {
            let arr = self.get_array(aid);
            if let PropKey::Str(s) = key {
                if s == self.well_known.length {
                    return Some(PropAttrs {
                        kind: PropKind::Data {
                            writable: arr.length_writable && !arr.frozen,
                        },
                        enumerable: false,
                        configurable: false,
                    });
                }
                if let Some(extra) = arr.extra_props
                    && let Some(attrs) = self.get_own_prop_attrs(extra, key)
                {
                    return Some(attrs);
                }
                if let Some(idx) = parse_canonical_array_index(self.get_str(s)) {
                    let mutable = !arr.frozen;
                    let present = arr.elements.get(idx).is_some_and(|v| !v.is_empty());
                    return present.then_some(PropAttrs {
                        kind: PropKind::Data { writable: mutable },
                        enumerable: true,
                        configurable: mutable,
                    });
                }
            }
            return arr
                .extra_props
                .and_then(|extra| self.get_own_prop_attrs(extra, key));
        }
        if let Some(fid) = target.as_func_id() {
            if let PropKey::Str(s) = key {
                if self.is_builtin_closure_prototype(fid, s) {
                    return Some(PropAttrs {
                        kind: PropKind::Data {
                            writable: self.get_closure(fid).prototype_writable,
                        },
                        enumerable: false,
                        configurable: false,
                    });
                }
                if self.is_builtin_fn_prop(target, s) {
                    return Some(PropAttrs {
                        kind: PropKind::Data { writable: false },
                        enumerable: false,
                        configurable: true,
                    });
                }
            }
            return self
                .get_closure(fid)
                .extra_props
                .and_then(|extra| self.get_own_prop_attrs(extra, key));
        }
        if let Some(nid) = target.as_native_fn_id() {
            if let PropKey::Str(s) = key
                && self.is_builtin_fn_prop(target, s)
            {
                return Some(PropAttrs {
                    kind: PropKind::Data { writable: false },
                    enumerable: false,
                    configurable: true,
                });
            }
            return self
                .native_fn(nid)
                .extra_props
                .and_then(|extra| self.get_own_prop_attrs(extra, key));
        }
        if let Some(eid) = target.as_err_id() {
            if let Some(extra) = self.get_error(eid).extra_props
                && let Some(attrs) = self.get_own_prop_attrs(extra, key)
            {
                return Some(attrs);
            }
            if let PropKey::Str(s) = key
                && (s == self.well_known.message || s == self.well_known.stack)
            {
                return Some(PropAttrs {
                    kind: PropKind::Data { writable: true },
                    enumerable: false,
                    configurable: true,
                });
            }
            return None;
        }
        if let Some(extra) = self.aux_extra_props(target) {
            return self.get_own_prop_attrs(extra, key);
        }
        None
    }

    /// Returns the attributes of the own property `key` of any object `target`, as
    /// its `[[GetOwnProperty]]` internal method reports them. A `Proxy` runs its
    /// `getOwnPropertyDescriptor` trap. Returns `None` for a primitive `target`.
    ///
    /// The accessor functions in the result are not rooted.
    pub(crate) fn get_own_prop_attrs_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
    ) -> JsResult<Option<PropAttrs>> {
        let Some(oid) = target.as_obj_id() else {
            return Ok(self.get_own_prop_attrs_val(target, key));
        };
        if !self.is_proxy_obj(oid) {
            self.module_namespace_evaluate(invoker, oid, Some(key))?;
            self.check_module_export_initialized(oid, key)?;
            return Ok(self.get_own_prop_attrs(oid, key));
        }
        let desc = self.proxy_get_own_property_descriptor(invoker, oid, key)?;
        if desc.is_undefined() {
            return Ok(None);
        }
        let desc = self.to_property_descriptor(invoker, desc)?;
        let kind = if desc.get.is_some() || desc.set.is_some() {
            PropKind::Accessor {
                get: desc.get.unwrap_or(JsValue::UNDEFINED),
                set: desc.set.unwrap_or(JsValue::UNDEFINED),
            }
        } else {
            PropKind::Data {
                writable: desc.writable.unwrap_or(false),
            }
        };
        Ok(Some(PropAttrs {
            kind,
            enumerable: desc.enumerable.unwrap_or(false),
            configurable: desc.configurable.unwrap_or(false),
        }))
    }

    /// Returns whether `key` names the built-in `prototype` own property of the
    /// closure `fid`, which is backed by the closure's prototype slot. Arrow functions,
    /// methods, accessors, and async functions have no `prototype` property, so on them
    /// `key` is an ordinary property.
    pub(crate) fn is_builtin_closure_prototype(&self, fid: FuncId, key: StrId) -> bool {
        key == self.well_known.prototype && self.get_closure(fid).has_prototype
    }

    /// Returns the state of the `length` or `name` own property `key` of the closure or
    /// native function `target`, or `None` when `key` is neither or `target` is not
    /// such a function.
    pub(crate) fn fn_prop_slot(&self, target: JsValue, key: StrId) -> Option<FnNameSlot> {
        let is_length = if key == self.well_known.length {
            true
        } else if key == self.well_known.name {
            false
        } else {
            return None;
        };
        if let Some(fid) = target.as_func_id() {
            let closure = self.get_closure(fid);
            return Some(if is_length {
                closure.length_slot
            } else {
                closure.name_slot
            });
        }
        let entry = self.native_fn(target.as_native_fn_id()?);
        Some(if is_length {
            entry.length_slot
        } else {
            entry.name_slot
        })
    }

    /// Sets the state of the `length` or `name` own property `key` of the closure or
    /// native function `target`.
    pub(crate) fn set_fn_prop_slot(&mut self, target: JsValue, key: StrId, slot: FnNameSlot) {
        let is_length = key == self.well_known.length;
        if let Some(fid) = target.as_func_id() {
            let closure = self.get_closure_mut(fid);
            if is_length {
                closure.length_slot = slot;
            } else {
                closure.name_slot = slot;
            }
        } else if let Some(nid) = target.as_native_fn_id() {
            let entry = self.native_fn_mut(nid);
            if is_length {
                entry.length_slot = slot;
            } else {
                entry.name_slot = slot;
            }
        }
    }

    /// Returns whether `key` names the built-in `length` or `name` own property of the
    /// closure or native function `target`, which is still backed by the function's
    /// `arity` or `name` slot.
    pub(crate) fn is_builtin_fn_prop(&self, target: JsValue, key: StrId) -> bool {
        self.fn_prop_slot(target, key) == Some(FnNameSlot::Builtin)
    }

    /// Returns the value of the built-in `length` or `name` own property `key` of the
    /// closure or native function `target`.
    pub(crate) fn builtin_fn_prop_value(&self, target: JsValue, key: StrId) -> JsValue {
        let (arity, name) = if let Some(fid) = target.as_func_id() {
            let closure = self.get_closure(fid);
            (closure.arity, closure.name)
        } else if let Some(nid) = target.as_native_fn_id() {
            let entry = self.native_fn(nid);
            (entry.arity, entry.name)
        } else {
            return JsValue::UNDEFINED;
        };
        if key == self.well_known.length {
            JsValue::from_i32(i32::from(arity))
        } else {
            JsValue::from_str_id(name)
        }
    }

    /// Moves the built-in `length` or `name` property `key` of the closure or native
    /// function `target` into its `extra_props` as an ordinary non-writable,
    /// non-enumerable, configurable data property, so that it can be redefined like any
    /// other own property.
    pub(crate) fn materialize_builtin_fn_prop(&mut self, target: JsValue, key: StrId) {
        if !self.is_builtin_fn_prop(target, key) {
            return;
        }
        let value = self.builtin_fn_prop_value(target, key);
        let extra = if let Some(fid) = target.as_func_id() {
            match self.get_closure(fid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_closure_mut(fid).extra_props = Some(id);
                    id
                }
            }
        } else if let Some(nid) = target.as_native_fn_id() {
            match self.native_fn(nid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.native_fn_mut(nid).extra_props = Some(id);
                    id
                }
            }
        } else {
            return;
        };
        self.set_fn_prop_slot(target, key, FnNameSlot::Redefined);
        let _ = self.object_define_own_property(
            extra,
            PropKey::Str(key),
            Some(value),
            Some(false),
            None,
            None,
            Some(false),
            Some(true),
        );
    }

    /// Defines the getter or setter `func` for `key` on the object or class constructor
    /// `target`, as an object literal or class body does.
    pub fn define_accessor_val(
        &mut self,
        target: JsValue,
        key: PropKey,
        func: JsValue,
        is_setter: bool,
    ) {
        if let Some(oid) = target.as_obj_id() {
            self.object_define_accessor(oid, key, func, is_setter);
            return;
        }
        let Some(fid) = target.as_func_id() else {
            return;
        };
        if let PropKey::Str(s) = key
            && self.is_builtin_fn_prop(target, s)
        {
            self.materialize_builtin_fn_prop(target, s);
        }
        let extra = match self.get_closure(fid).extra_props {
            Some(id) => id,
            None => {
                let id = self.alloc_object();
                self.get_closure_mut(fid).extra_props = Some(id);
                id
            }
        };
        // An accessor on a function is defined like a class member, which is not
        // enumerable. Class bodies use `define_method_property` instead.
        self.object_define_accessor_with_enumerable(extra, key, func, is_setter, false);
    }

    /// Defines the class element `func` on `target`, the prototype object or the
    /// constructor of a class.
    ///
    /// This is ECMA-262 `DefineMethodProperty` for a method and the accessor cases of
    /// `MethodDefinitionEvaluation` for a getter or a setter: the property is not
    /// enumerable and is configurable, and a method is also writable. A getter keeps
    /// an existing setter of the same accessor property, and a setter keeps an
    /// existing getter. Throws a `TypeError` when the property cannot be defined,
    /// for example for a computed static key `"prototype"`.
    pub fn define_method_property(
        &mut self,
        target: JsValue,
        key: PropKey,
        func: JsValue,
        kind: MethodKind,
    ) -> JsResult<()> {
        let oid = if let Some(oid) = target.as_obj_id() {
            oid
        } else if let Some(fid) = target.as_func_id() {
            if let PropKey::Str(s) = key {
                if self.is_builtin_closure_prototype(fid, s) {
                    return Err(JsError::type_error("Cannot redefine property: prototype"));
                }
                if self.is_builtin_fn_prop(target, s) {
                    self.materialize_builtin_fn_prop(target, s);
                }
            }
            match self.get_closure(fid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_closure_mut(fid).extra_props = Some(id);
                    id
                }
            }
        } else {
            return Err(JsError::type_error("Cannot define property on non-object"));
        };
        let (value, writable, get, set) = match kind {
            MethodKind::Method => (Some(func), Some(true), None, None),
            MethodKind::Getter => (None, None, Some(func), None),
            MethodKind::Setter => (None, None, None, Some(func)),
        };
        self.object_define_own_property(
            oid,
            key,
            value,
            writable,
            get,
            set,
            Some(false),
            Some(true),
        )
    }

    /// Performs ECMA-262 `SetFunctionName(target, key, prefix)` for a closure named by the
    /// runtime property key `key`.
    ///
    /// A symbol key yields `"[description]"`, or `""` for a symbol without a description.
    /// Does nothing when `target` is not a closure or its `name` was already redefined,
    /// for example by a class `static name` member.
    /// Returns the name that `SetFunctionName` gives a function for the property key `key`: the
    /// description of a symbol in brackets, or the string of any other key.
    pub fn function_name_from_key(&mut self, key: JsValue) -> String {
        if let Some(sym) = key.as_sym_id() {
            match self.get_symbol(sym).description {
                Some(desc) => format!("[{}]", self.get_str(desc)),
                None => String::new(),
            }
        } else {
            match self.to_prop_key(key) {
                PropKey::Str(s) => self.get_str(s).to_owned(),
                PropKey::Sym(_) => String::new(),
            }
        }
    }

    pub fn set_function_name(&mut self, target: JsValue, key: JsValue, prefix: Option<&str>) {
        let Some(fid) = target.as_func_id() else {
            return;
        };
        if self.get_closure(fid).name_slot != FnNameSlot::Builtin {
            return;
        }
        let base = self.function_name_from_key(key);
        let name = match prefix {
            Some(prefix) => format!("{prefix} {base}"),
            None => base,
        };
        let name = self.intern(&name);
        self.get_closure_mut(fid).name = name;
    }

    pub(crate) fn aux_extra_props(&self, target: JsValue) -> Option<ObjId> {
        if let Some(mid) = target.as_map_id() {
            return self.get_map(mid).extra_props;
        }
        if let Some(sid) = target.as_set_id() {
            return self.get_set(sid).extra_props;
        }
        if let Some(eid) = target.as_err_id() {
            return self.get_error(eid).extra_props;
        }
        if let Some(nid) = target.as_native_fn_id() {
            return self.native_fn(nid).extra_props;
        }
        None
    }

    fn ensure_aux_extra_props(&mut self, target: JsValue) -> Option<ObjId> {
        if let Some(mid) = target.as_map_id() {
            return Some(match self.get_map(mid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_map_mut(mid).extra_props = Some(id);
                    id
                }
            });
        }
        if let Some(sid) = target.as_set_id() {
            return Some(match self.get_set(sid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_set_mut(sid).extra_props = Some(id);
                    id
                }
            });
        }
        if let Some(eid) = target.as_err_id() {
            return Some(match self.get_error(eid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_error_mut(eid).extra_props = Some(id);
                    id
                }
            });
        }
        if let Some(nid) = target.as_native_fn_id() {
            return Some(match self.native_fn(nid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.native_fn_mut(nid).extra_props = Some(id);
                    id
                }
            });
        }
        None
    }

    fn seed_error_builtin_prop(&mut self, eid: sje_value::ErrId, extra: ObjId, key: PropKey) {
        if self.get_own_prop_attrs(extra, key).is_some() {
            return;
        }
        let PropKey::Str(s) = key else {
            return;
        };
        let init_val = if s == self.well_known.message {
            Some(JsValue::from_str_id(self.get_error(eid).message))
        } else if s == self.well_known.stack {
            let stack = self.get_error(eid).stack.join("\n");
            let stack_id = self.alloc_string(stack);
            Some(JsValue::from_str_id(stack_id))
        } else {
            None
        };
        if let Some(val) = init_val {
            let _ = self.object_define_own_property(
                extra,
                key,
                Some(val),
                Some(true),
                None,
                None,
                Some(false),
                Some(true),
            );
        }
    }

    pub(crate) fn ordinary_set_on_receiver(
        &mut self,
        invoker: &mut dyn JsInvoker,
        receiver: JsValue,
        key: PropKey,
        val: JsValue,
    ) -> JsResult<bool> {
        if let Some(recv_oid) = receiver.as_obj_id() {
            if self.is_proxy_obj(recv_oid) {
                let k = self.prop_key_to_js(key);
                let root_mark = self.temp_roots_mark();
                self.push_temp_root(receiver);
                self.push_temp_root(k);
                self.push_temp_root(val);
                let res = (|| -> JsResult<bool> {
                    let existing =
                        self.proxy_get_own_property_descriptor(invoker, recv_oid, key)?;
                    if !existing.is_undefined() {
                        self.push_temp_root(existing);
                        let k_get = self.intern("get");
                        let k_set = self.intern("set");
                        let has_get = self.has_property_invoker(
                            invoker,
                            existing,
                            JsValue::from_str_id(k_get),
                        )?;
                        let has_set = self.has_property_invoker(
                            invoker,
                            existing,
                            JsValue::from_str_id(k_set),
                        )?;
                        if has_get || has_set {
                            return Ok(false);
                        }
                        let k_w = self.intern("writable");
                        if !self.has_property_invoker(
                            invoker,
                            existing,
                            JsValue::from_str_id(k_w),
                        )? {
                            return Ok(false);
                        }
                        let w = self.get_property_invoker(invoker, existing, k_w)?;
                        if !self.to_boolean(w) {
                            return Ok(false);
                        }
                        let value_desc = self.alloc_object_with_capacity(1);
                        let value_desc_val = JsValue::from_obj_id(value_desc);
                        self.push_temp_root(value_desc_val);
                        let k_val = self.intern("value");
                        self.set_object_prop(value_desc, k_val, val);
                        return self.proxy_define_property(invoker, recv_oid, key, value_desc_val);
                    }
                    let desc = self.alloc_data_descriptor_obj(val, true, true, true);
                    let desc_val = JsValue::from_obj_id(desc);
                    self.push_temp_root(desc_val);
                    self.proxy_define_property(invoker, recv_oid, key, desc_val)
                })();
                self.truncate_temp_roots(root_mark);
                return res;
            }
            self.module_namespace_evaluate(invoker, recv_oid, Some(key))?;
            if let PropKey::Str(s) = key
                && self.is_module_namespace(recv_oid)
            {
                // `[[DefineOwnProperty]]` of the namespace accepts only the current value
                // of an export.
                return Ok(self
                    .module_export_get(recv_oid, s)?
                    .is_some_and(|current| self.same_value(current, val)));
            }
            if let PropKey::Str(s) = key
                && matches!(
                    self.get_object(recv_oid).exotic(),
                    Some(ExoticObject::TypedArray(_))
                )
                && let Some(numeric_idx) = canonical_numeric_index(self.get_str(s))
            {
                if let Some(idx) = numeric_idx
                    && idx < self.typed_array_len(recv_oid)
                {
                    return self.typed_array_set_elem(invoker, recv_oid, idx, val);
                }
                return Ok(false);
            }
            if let Some(existing) = self.get_own_prop_attrs(recv_oid, key) {
                return match existing.kind {
                    PropKind::Accessor { .. } | PropKind::Data { writable: false } => Ok(false),
                    PropKind::Data { writable: true } => {
                        self.force_set_own_raw_value(recv_oid, key, val);
                        Ok(true)
                    }
                };
            }
            let obj = self.get_object(recv_oid);
            if !obj.is_extensible() || obj.is_sealed() || obj.is_frozen() {
                return Ok(false);
            }
            self.force_set_own_raw_value(recv_oid, key, val);
            return Ok(true);
        }
        if let Some(aid) = receiver.as_arr_id() {
            if let PropKey::Str(s) = key {
                if s == self.well_known.length {
                    if !self.get_array(aid).length_writable || self.get_array(aid).frozen {
                        return Ok(false);
                    }
                    let new_len = self.validate_array_length(invoker, val)?;
                    return Ok(self.set_array_length(aid, new_len));
                }
                if let Some(idx) = parse_canonical_array_index(self.get_str(s)) {
                    if self.get_array(aid).frozen {
                        return Ok(false);
                    }
                    if idx >= self.get_array(aid).elements.len()
                        && (!self.get_array(aid).length_writable || !self.get_array(aid).extensible)
                    {
                        return Ok(false);
                    }
                    if let Some(extra) = self.get_array(aid).extra_props
                        && let Some(existing) = self.get_own_prop_attrs(extra, key)
                    {
                        return match existing.kind {
                            PropKind::Accessor { .. } | PropKind::Data { writable: false } => {
                                Ok(false)
                            }
                            PropKind::Data { writable: true } => {
                                self.force_set_own_raw_value(extra, key, val);
                                if idx >= self.get_array(aid).elements.len() {
                                    self.resize_array_elements(aid, idx + 1)?;
                                }
                                self.get_array_mut(aid).elements[idx] = val;
                                Ok(true)
                            }
                        };
                    }
                    if idx >= self.get_array(aid).elements.len() {
                        self.resize_array_elements(aid, idx + 1)?;
                    }
                    self.get_array_mut(aid).elements[idx] = val;
                    return Ok(true);
                }
            }
            if self.get_array(aid).frozen {
                return Ok(false);
            }
            let extra = match self.get_array(aid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_array_mut(aid).extra_props = Some(id);
                    id
                }
            };
            return self.ordinary_set_on_receiver(invoker, JsValue::from_obj_id(extra), key, val);
        }
        if let Some(fid) = receiver.as_func_id() {
            if let PropKey::Str(s) = key {
                if self.is_builtin_closure_prototype(fid, s) {
                    if !self.get_closure(fid).prototype_writable {
                        return Ok(false);
                    }
                    self.set_closure_prototype_value(fid, val);
                    return Ok(true);
                }
                if self.is_builtin_fn_prop(receiver, s) {
                    return Ok(false);
                }
            }
            let extra = match self.get_closure(fid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_closure_mut(fid).extra_props = Some(id);
                    id
                }
            };
            return self.ordinary_set_on_receiver(invoker, JsValue::from_obj_id(extra), key, val);
        }
        if receiver.is_native_fn()
            && let PropKey::Str(s) = key
            && self.is_builtin_fn_prop(receiver, s)
        {
            return Ok(false);
        }
        if let Some(extra) = self.ensure_aux_extra_props(receiver) {
            if let Some(eid) = receiver.as_err_id() {
                self.seed_error_builtin_prop(eid, extra, key);
            }
            return self.ordinary_set_on_receiver(invoker, JsValue::from_obj_id(extra), key, val);
        }
        self.set_prop_key_invoker(invoker, receiver, key, val)?;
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
        let k = self.prop_key_to_js(key);
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        self.push_temp_root(k);
        let res = (|| -> JsResult<bool> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "has")? {
                let res = invoker.invoke(self, trap, handler, &[target, k])?;
                let success = self.to_boolean(res);
                if !success {
                    let current = self.get_own_property_val(invoker, target, key)?;
                    self.check_proxy_absence(invoker, target, current)?;
                }
                return Ok(success);
            }
            self.has_property_invoker(invoker, target, k)
        })();
        self.truncate_temp_roots(root_mark);
        res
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
        let k = self.prop_key_to_js(key);
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        self.push_temp_root(k);
        let res = (|| -> JsResult<bool> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "deleteProperty")? {
                let res = invoker.invoke(self, trap, handler, &[target, k])?;
                let success = self.to_boolean(res);
                if success {
                    let current = self.get_own_property_val(invoker, target, key)?;
                    self.check_proxy_absence(invoker, target, current)?;
                }
                return Ok(success);
            }
            self.delete_element_invoker(invoker, target, k)
        })();
        self.truncate_temp_roots(root_mark);
        res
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
        let root_len = self.temp_roots.len();
        self.temp_roots.push(target);
        self.temp_roots.push(handler);
        self.temp_roots.push(this_arg);
        self.temp_roots.extend_from_slice(args);
        let res = (|| {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "apply")? {
                let args_arr = JsValue::from_arr_id(self.alloc_array(args.to_vec()));
                self.temp_roots.push(args_arr);
                return invoker.invoke(self, trap, handler, &[target, this_arg, args_arr]);
            }
            invoker.invoke(self, target, this_arg, args)
        })();
        self.temp_roots.truncate(root_len);
        res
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
        if !self.is_constructor_val(target) {
            return Err(JsError::type_error("Proxy target is not a constructor"));
        }
        let root_len = self.temp_roots.len();
        self.temp_roots.push(target);
        self.temp_roots.push(handler);
        self.temp_roots.push(new_target);
        self.temp_roots.extend_from_slice(args);
        let res = (|| {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "construct")? {
                let args_arr = JsValue::from_arr_id(self.alloc_array(args.to_vec()));
                self.temp_roots.push(args_arr);
                let res = invoker.invoke(self, trap, handler, &[target, args_arr, new_target])?;
                if !res.is_object_like() {
                    return Err(JsError::type_error(
                        "'construct' on proxy: trap returned non-object",
                    ));
                }
                return Ok(res);
            }
            invoker.construct_value_with_new_target(self, target, args, new_target)
        })();
        self.temp_roots.truncate(root_len);
        res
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
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        let res = (|| -> JsResult<Vec<PropKey>> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "ownKeys")? {
                let arr_val = invoker.invoke(self, trap, handler, &[target])?;
                self.push_temp_root(arr_val);
                if !arr_val.is_object_like() {
                    return Err(JsError::type_error(
                        "Proxy ownKeys trap must return an object",
                    ));
                }
                let len = crate::array_proto::length_of_array_like(self, invoker, arr_val)?;
                // CreateListFromArrayLike validates each key before reading the
                // next. The reported length can be up to 2^53 - 1.
                let mut out = Vec::new();
                for i in 0..len {
                    let item =
                        self.get_element_invoker(invoker, arr_val, JsValue::from_number(i as f64))?;
                    let key = if let Some(sym) = item.as_sym_id() {
                        PropKey::Sym(sym)
                    } else if let Some(s) = item.as_str_id() {
                        PropKey::Str(self.intern_str_id(s))
                    } else {
                        return Err(JsError::type_error(
                            "Proxy ownKeys trap must return strings or symbols",
                        ));
                    };
                    self.push_temp_root(self.prop_key_to_js(key));
                    out.push(key);
                }
                let mut remaining: FxHashSet<_> = out.iter().copied().collect();
                if remaining.len() != out.len() {
                    return Err(JsError::type_error(
                        "Proxy ownKeys trap returned a duplicate key",
                    ));
                }
                let extensible = self.is_extensible_val(invoker, target)?;
                let keys = self.own_property_keys_val(invoker, target)?;
                for &key in &keys {
                    self.push_temp_root(self.prop_key_to_js(key));
                }
                let mut missing = false;
                for key in keys {
                    let desc = self.get_own_property_val(invoker, target, key)?;
                    if !remaining.remove(&key)
                        && (!extensible || desc.is_some_and(|d| d.configurable == Some(false)))
                    {
                        missing = true;
                    }
                }
                if missing || (!extensible && !remaining.is_empty()) {
                    return Err(JsError::type_error(
                        "Proxy ownKeys trap returned inconsistent keys",
                    ));
                }
                return Ok(out);
            }
            self.own_property_keys_val(invoker, target)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Returns the own property keys of the non-`Proxy` value `target`, without the
    /// evaluation of a deferred namespace object. Use [`Heap::own_property_keys_val`] for
    /// `[[OwnPropertyKeys]]` of a value from JavaScript code.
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
            let extra = self.get_array(aid).extra_props;
            for i in 0..len {
                let s = self.intern_weak(&i.to_string());
                // A hole is not an own property unless the extra properties object
                // holds a property at that index.
                if self.get_array(aid).elements[i].is_empty()
                    && !extra.is_some_and(|extra| self.has_own_object_prop(extra, s))
                {
                    continue;
                }
                keys.push(PropKey::Str(s));
            }
            keys.push(PropKey::Str(self.well_known.length));
            if let Some(extra) = extra {
                for s in self.object_own_all_keys(extra) {
                    if parse_canonical_array_index(self.get_str(s)).is_some_and(|i| i < len) {
                        continue;
                    }
                    keys.push(PropKey::Str(s));
                }
                for sym in self.object_own_symbols(extra) {
                    keys.push(PropKey::Sym(sym));
                }
            }
        } else {
            let extra = target
                .as_func_id()
                .and_then(|fid| self.get_closure(fid).extra_props)
                .or_else(|| self.aux_extra_props(target));
            // A function's integer-index keys come first, in ascending order, then its
            // `length`, `name`, and `prototype` in creation order; a redefined `length`
            // or `name` keeps its position.
            let length_key = self.well_known.length;
            let name_key = self.well_known.name;
            let name_slot = self.fn_prop_slot(target, name_key);
            let builtin_first = |slot: Option<FnNameSlot>, key: StrId| match slot {
                Some(FnNameSlot::Builtin) => true,
                Some(FnNameSlot::Redefined) => {
                    extra.is_some_and(|extra| self.has_own_object_prop(extra, key))
                }
                _ => false,
            };
            let length_first = builtin_first(self.fn_prop_slot(target, length_key), length_key);
            let name_first = builtin_first(name_slot, name_key);
            let extra_keys = match extra {
                Some(extra) => self.object_own_all_keys_mut(extra),
                None => Vec::new(),
            };
            if name_slot.is_some() {
                let mut indices: Vec<(usize, StrId)> = extra_keys
                    .iter()
                    .filter_map(|&s| parse_canonical_array_index(self.get_str(s)).map(|i| (i, s)))
                    .collect();
                indices.sort_unstable_by_key(|&(i, _)| i);
                keys.extend(indices.into_iter().map(|(_, s)| PropKey::Str(s)));
            }
            let index_count = keys.len();
            if name_slot.is_some() {
                if length_first {
                    keys.push(PropKey::Str(length_key));
                }
                if name_first {
                    keys.push(PropKey::Str(name_key));
                }
                if let Some(fid) = target.as_func_id()
                    && self.is_builtin_closure_prototype(fid, self.well_known.prototype)
                {
                    keys.push(PropKey::Str(self.well_known.prototype));
                }
            }
            let builtin_count = keys.len();
            let Some(extra) = extra else {
                return Ok(keys);
            };
            for s in extra_keys {
                // `extra_props` can also hold a built-in key, for example the field of
                // `class C { static length = 7; }`; list each key once.
                if keys[index_count..builtin_count].contains(&PropKey::Str(s))
                    || (name_slot.is_some()
                        && parse_canonical_array_index(self.get_str(s)).is_some())
                {
                    continue;
                }
                keys.push(PropKey::Str(s));
            }
            for sym in self.object_own_symbols(extra) {
                keys.push(PropKey::Sym(sym));
            }
        }
        Ok(keys)
    }

    /// Returns the own string keys of a function or of another value whose own properties
    /// live in an `extra_props` object (`Map`, `Set`, error), in `[[OwnPropertyKeys]]`
    /// order: array indices in ascending order, then the other keys in creation order.
    ///
    /// Returns no keys when the value has no `extra_props` object, because the built-in
    /// `length`, `name`, and `prototype` properties are not enumerable.
    pub fn extra_props_own_str_keys(&mut self, target: JsValue) -> JsResult<Vec<StrId>> {
        if self.extra_props_of(target).is_none() {
            return Ok(Vec::new());
        }
        let mut keys: Vec<StrId> = self
            .ordinary_own_keys(target)?
            .into_iter()
            .filter_map(|k| match k {
                PropKey::Str(s) => Some(s),
                PropKey::Sym(_) => None,
            })
            .collect();
        keys.sort_by_key(|&s| parse_canonical_array_index(self.get_str(s)).unwrap_or(usize::MAX));
        Ok(keys)
    }

    /// Returns `true` if `key` is an enumerable own property in the `extra_props` object of
    /// `target`. Only keys of that object can be enumerable.
    pub fn extra_prop_is_enumerable(&self, target: JsValue, key: StrId) -> bool {
        self.extra_props_of(target).is_some_and(|extra| {
            self.get_own_prop_attrs(extra, PropKey::Str(key))
                .is_some_and(|attrs| attrs.enumerable)
        })
    }

    /// Returns the enumerable own string keys of a value that
    /// [`Heap::extra_props_own_str_keys`] accepts, in `[[OwnPropertyKeys]]` order.
    pub fn extra_props_enumerable_keys(&mut self, target: JsValue) -> JsResult<Vec<StrId>> {
        let mut keys = self.extra_props_own_str_keys(target)?;
        keys.retain(|&k| self.extra_prop_is_enumerable(target, k));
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
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        let res = (|| -> JsResult<JsValue> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "getPrototypeOf")? {
                let res = invoker.invoke(self, trap, handler, &[target])?;
                if !res.is_null() && !res.is_object_like() {
                    return Err(JsError::type_error(
                        "'getPrototypeOf' on proxy: trap returned neither object nor null",
                    ));
                }
                self.push_temp_root(res);
                if !self.is_extensible_val(invoker, target)? {
                    let actual = self.get_prototype_of_val(invoker, target)?;
                    if !self.same_value(actual, res) {
                        return Err(JsError::type_error(
                            "Proxy getPrototypeOf trap returned a different prototype for a non-extensible target",
                        ));
                    }
                }
                return Ok(res);
            }
            self.get_prototype_of_val(invoker, target)
        })();
        self.truncate_temp_roots(root_mark);
        res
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
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        self.push_temp_root(proto);
        let res = (|| -> JsResult<bool> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "setPrototypeOf")? {
                let res = invoker.invoke(self, trap, handler, &[target, proto])?;
                let success = self.to_boolean(res);
                if success && !self.is_extensible_val(invoker, target)? {
                    let actual = self.get_prototype_of_val(invoker, target)?;
                    if !self.same_value(actual, proto) {
                        return Err(JsError::type_error(
                            "Proxy setPrototypeOf trap cannot change the prototype of a non-extensible target",
                        ));
                    }
                }
                return Ok(success);
            }
            self.set_prototype_of_val(invoker, target, proto)
        })();
        self.truncate_temp_roots(root_mark);
        res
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
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        let res = (|| -> JsResult<bool> {
            let Some(trap) = self.get_proxy_trap(invoker, handler, "isExtensible")? else {
                return self.is_extensible_val(invoker, target);
            };
            let res = invoker.invoke(self, trap, handler, &[target])?;
            let trap_result = self.to_boolean(res);
            if trap_result != self.is_extensible_val(invoker, target)? {
                return Err(JsError::type_error(
                    "'isExtensible' on proxy: trap result does not reflect extensibility of proxy target",
                ));
            }
            Ok(trap_result)
        })();
        self.truncate_temp_roots(root_mark);
        res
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
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        let res = (|| -> JsResult<bool> {
            let Some(trap) = self.get_proxy_trap(invoker, handler, "preventExtensions")? else {
                return self.prevent_extensions_val(invoker, target);
            };
            let res = invoker.invoke(self, trap, handler, &[target])?;
            let trap_result = self.to_boolean(res);
            if trap_result && self.is_extensible_val(invoker, target)? {
                return Err(JsError::type_error(
                    "'preventExtensions' on proxy: trap returned truish but the proxy target is extensible",
                ));
            }
            Ok(trap_result)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Returns the object that holds the own properties of the function, `Map`,
    /// `Set`, or `Error` value `target`, if it has one.
    fn extra_props_of(&self, target: JsValue) -> Option<ObjId> {
        match target.as_func_id() {
            Some(fid) => self.get_closure(fid).extra_props,
            None => self.aux_extra_props(target),
        }
    }

    /// Moves every built-in own property of the function, `Map`, `Set`, or `Error`
    /// value `target` into its extra properties object and returns that object.
    ///
    /// After this, the extra properties object holds every own property of `target`
    /// except the `prototype` of a closure, so integrity flags set on it apply to
    /// all of them. Returns `None` for other values.
    fn materialize_own_props(&mut self, target: JsValue) -> Option<ObjId> {
        if target.is_function() || target.is_native_fn() {
            self.materialize_builtin_fn_prop(target, self.well_known.length);
            self.materialize_builtin_fn_prop(target, self.well_known.name);
        }
        let extra = match target.as_func_id() {
            Some(fid) => match self.get_closure(fid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_closure_mut(fid).extra_props = Some(id);
                    id
                }
            },
            None => self.ensure_aux_extra_props(target)?,
        };
        if let Some(eid) = target.as_err_id() {
            self.seed_error_builtin_prop(eid, extra, PropKey::Str(self.well_known.message));
            self.seed_error_builtin_prop(eid, extra, PropKey::Str(self.well_known.stack));
        }
        Some(extra)
    }

    /// Returns whether `oid` is a non-`Proxy` object whose own properties all follow
    /// the ordinary object rules, so that its integrity flags describe them fully.
    fn has_ordinary_own_props(&self, oid: ObjId) -> bool {
        // Freezing or sealing a mapped arguments object must remove its mappings, so it
        // uses `[[DefineOwnProperty]]`.
        !self.has_argument_mappings(oid)
            && !matches!(
                self.get_object(oid).exotic(),
                Some(
                    ExoticObject::Proxy(_)
                        | ExoticObject::TypedArray(_)
                        | ExoticObject::ModuleNamespace(_)
                )
            )
    }

    /// Runs `[[IsExtensible]]` on the object `target`.
    pub fn is_extensible_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id() {
            return match self.get_object(oid).exotic() {
                Some(ExoticObject::Proxy(_)) => self.proxy_is_extensible(invoker, oid),
                Some(ExoticObject::ModuleNamespace(_)) => Ok(false),
                _ => Ok(self.get_object(oid).is_extensible()),
            };
        }
        if let Some(aid) = target.as_arr_id() {
            return Ok(self.get_array(aid).extensible);
        }
        if !target.is_object_like() {
            return Ok(false);
        }
        Ok(self
            .extra_props_of(target)
            .is_none_or(|extra| self.get_object(extra).is_extensible()))
    }

    /// Runs `[[PreventExtensions]]` on the object `target` and returns whether it
    /// succeeded.
    pub fn prevent_extensions_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id() {
            match self.get_object(oid).exotic() {
                Some(ExoticObject::Proxy(_)) => {
                    return self.proxy_prevent_extensions(invoker, oid);
                }
                // A namespace is always non-extensible; set the flag on its backing
                // object too so that ordinary property definitions reject new keys.
                Some(ExoticObject::ModuleNamespace(_)) => {}
                // A TypedArray whose length can change cannot become non-extensible
                // (`IsTypedArrayFixedLength`).
                Some(ExoticObject::TypedArray(ta)) => {
                    let resizable_buffer = matches!(
                        self.get_object(ta.buffer).exotic(),
                        Some(ExoticObject::ArrayBuffer(buf))
                            if buf.max_byte_length.is_some() && !buf.shared
                    );
                    if ta.length.is_none() || resizable_buffer {
                        return Ok(false);
                    }
                }
                _ => {}
            }
            self.object_prevent_extensions(oid);
            return Ok(true);
        }
        if let Some(aid) = target.as_arr_id() {
            self.array_prevent_extensions(aid);
            return Ok(true);
        }
        let Some(extra) = self.materialize_own_props(target) else {
            return Ok(false);
        };
        self.object_prevent_extensions(extra);
        Ok(true)
    }

    /// Runs `SetIntegrityLevel(target, level)` on the object `target`, where `frozen`
    /// selects the `frozen` level over `sealed`. Returns `false` when `target`
    /// rejects `[[PreventExtensions]]`, and throws `TypeError` when it rejects a
    /// property redefinition.
    pub fn set_integrity_level(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        frozen: bool,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id()
            && self.has_ordinary_own_props(oid)
        {
            if frozen {
                self.object_freeze(oid);
            } else {
                self.object_seal(oid);
            }
            return Ok(true);
        }
        if let Some(aid) = target.as_arr_id() {
            // A frozen array already satisfies both levels, and its elements
            // reject every redefinition, so sealing it must not reach the
            // generic descriptor loop below.
            if self.get_array(aid).frozen {
                return Ok(true);
            }
            if frozen {
                self.array_freeze(aid);
                return Ok(true);
            }
        }
        if !target.is_object_like() {
            return Ok(false);
        }
        if !target.is_object()
            && !target.is_array()
            && let Some(extra) = self.materialize_own_props(target)
        {
            if frozen {
                self.object_freeze(extra);
                if let Some(fid) = target.as_func_id() {
                    self.get_closure_mut(fid).prototype_writable = false;
                }
            } else {
                self.object_seal(extra);
            }
            return Ok(true);
        }
        if !self.prevent_extensions_val(invoker, target)? {
            return Ok(false);
        }
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        let res = (|| -> JsResult<bool> {
            let keys = self.own_property_keys_val(invoker, target)?;
            for key in keys {
                let mut desc = PropertyDescriptor {
                    configurable: Some(false),
                    ..PropertyDescriptor::default()
                };
                if frozen {
                    let Some(current) = self.get_own_property_val(invoker, target, key)? else {
                        continue;
                    };
                    if current.get.is_none() && current.set.is_none() {
                        desc.writable = Some(false);
                    }
                }
                if !self.define_own_property_with_descriptor(invoker, target, key, desc)? {
                    return Err(JsError::type_error("Cannot redefine property"));
                }
            }
            Ok(true)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Runs `TestIntegrityLevel(target, level)` on the object `target`, where
    /// `frozen` selects the `frozen` level over `sealed`.
    pub fn test_integrity_level(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        frozen: bool,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id()
            && self.has_ordinary_own_props(oid)
        {
            return Ok(if frozen {
                self.object_is_frozen(oid)
            } else {
                self.object_is_sealed(oid)
            });
        }
        if let Some(aid) = target.as_arr_id()
            && self.get_array(aid).frozen
        {
            return Ok(true);
        }
        if self.is_extensible_val(invoker, target)? {
            return Ok(false);
        }
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        let res = (|| -> JsResult<bool> {
            let keys = self.own_property_keys_val(invoker, target)?;
            for key in keys {
                let Some(current) = self.get_own_property_val(invoker, target, key)? else {
                    continue;
                };
                if current.configurable == Some(true) || (frozen && current.writable == Some(true))
                {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Runs `[[DefineOwnProperty]]` for the key `key`, other than `length`, on the
    /// frozen array `aid`.
    ///
    /// Every own property of a frozen array is non-configurable, and its data
    /// properties are not writable, so the definition succeeds only when `desc`
    /// keeps the current property unchanged (`ValidateAndApplyPropertyDescriptor`).
    fn frozen_array_define_own_property(
        &mut self,
        aid: ArrId,
        key: PropKey,
        desc: PropertyDescriptor,
    ) -> bool {
        // `array_freeze` froze the extra properties object, so it validates the
        // definition of every property that it holds.
        if let Some(extra) = self.get_array(aid).extra_props
            && self.get_own_prop_attrs(extra, key).is_some()
        {
            return self
                .object_define_own_property(
                    extra,
                    key,
                    desc.value,
                    desc.writable,
                    desc.get,
                    desc.set,
                    desc.enumerable,
                    desc.configurable,
                )
                .is_ok();
        }
        let PropKey::Str(s) = key else {
            return false;
        };
        let Some(current) = parse_canonical_array_index(self.get_str(s))
            .and_then(|idx| self.get_array(aid).elements.get(idx).copied())
            .filter(|v| !v.is_empty())
        else {
            return false;
        };
        desc.get.is_none()
            && desc.set.is_none()
            && desc.configurable != Some(true)
            && desc.enumerable != Some(false)
            && desc.writable != Some(true)
            && desc.value.is_none_or(|v| self.same_value(v, current))
    }

    /// Runs `[[OwnPropertyKeys]]` on the object `target`: the `ownKeys` trap of a
    /// `Proxy`, and the evaluation of the module of a deferred namespace object. Callers
    /// that list the keys of a value from JavaScript code use it, so that no caller skips
    /// these steps.
    pub(crate) fn own_property_keys_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
    ) -> JsResult<Vec<PropKey>> {
        if let Some(oid) = target.as_obj_id()
            && self.is_proxy_obj(oid)
        {
            return self.proxy_own_keys(invoker, oid);
        }
        self.module_namespace_evaluate_val(invoker, target, None)?;
        self.ordinary_own_keys(target)
    }

    /// Runs `[[GetOwnProperty]]` on the object `target`, returning `None` when it
    /// has no own property `key`.
    ///
    /// The returned values are not rooted; root them before the next allocation.
    pub(crate) fn get_own_property_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
    ) -> JsResult<Option<PropertyDescriptor>> {
        let desc = self.get_own_property_descriptor_val(invoker, target, key)?;
        if desc.is_undefined() {
            return Ok(None);
        }
        self.to_property_descriptor(invoker, desc).map(Some)
    }

    fn check_proxy_absence(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        current: Option<PropertyDescriptor>,
    ) -> JsResult<()> {
        if let Some(desc) = current
            && (desc.configurable == Some(false) || !self.is_extensible_val(invoker, target)?)
        {
            return Err(JsError::type_error(
                "Proxy trap cannot hide this own property",
            ));
        }
        Ok(())
    }

    fn root_descriptor(&mut self, desc: PropertyDescriptor) {
        for v in [desc.value, desc.get, desc.set].into_iter().flatten() {
            self.push_temp_root(v);
        }
    }

    // Both descriptor traps must report a compatible descriptor. They also
    // cannot claim that the target has made a property non-configurable or
    // non-writable unless the target has already done so.
    fn check_proxy_descriptor(
        &self,
        current: Option<PropertyDescriptor>,
        desc: PropertyDescriptor,
        extensible: bool,
    ) -> JsResult<()> {
        let invalid =
            || JsError::type_error("Proxy trap returned an incompatible property descriptor");
        let Some(old) = current else {
            return if !extensible || desc.configurable == Some(false) {
                Err(invalid())
            } else {
                Ok(())
            };
        };
        if old.configurable == Some(true) {
            return if desc.configurable == Some(false) {
                Err(invalid())
            } else {
                Ok(())
            };
        }
        if desc.configurable == Some(true)
            || (desc.enumerable.is_some() && desc.enumerable != old.enumerable)
        {
            return Err(invalid());
        }
        if let Some(writable) = old.writable {
            if desc.get.is_some()
                || desc.set.is_some()
                || desc.writable.is_some_and(|w| w != writable)
                || (!writable
                    && desc
                        .value
                        .is_some_and(|v| !self.same_value(v, old.value.unwrap())))
            {
                return Err(invalid());
            }
        } else if desc.value.is_some()
            || desc.writable.is_some()
            || desc
                .get
                .is_some_and(|v| !self.same_value(v, old.get.unwrap()))
            || desc
                .set
                .is_some_and(|v| !self.same_value(v, old.set.unwrap()))
        {
            return Err(invalid());
        }
        Ok(())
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
        let k = self.prop_key_to_js(key);
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        self.push_temp_root(k);
        let res = (|| -> JsResult<JsValue> {
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "getOwnPropertyDescriptor")? {
                let res = invoker.invoke(self, trap, handler, &[target, k])?;
                if !res.is_undefined() && !res.is_object_like() {
                    return Err(JsError::type_error(
                        "'getOwnPropertyDescriptor' on proxy: trap returned neither object nor undefined",
                    ));
                }
                self.push_temp_root(res);
                let current = self.get_own_property_val(invoker, target, key)?;
                if res.is_undefined() {
                    self.check_proxy_absence(invoker, target, current)?;
                    return Ok(res);
                }
                if let Some(old) = current {
                    self.root_descriptor(old);
                }
                let extensible = self.is_extensible_val(invoker, target)?;
                let mut desc = self.to_property_descriptor(invoker, res)?;
                self.root_descriptor(desc);
                if desc.get.is_some() || desc.set.is_some() {
                    desc.get.get_or_insert(JsValue::UNDEFINED);
                    desc.set.get_or_insert(JsValue::UNDEFINED);
                } else {
                    desc.value.get_or_insert(JsValue::UNDEFINED);
                    desc.writable.get_or_insert(false);
                }
                desc.enumerable.get_or_insert(false);
                desc.configurable.get_or_insert(false);
                self.check_proxy_descriptor(current, desc, extensible)?;
                return Ok(JsValue::from_obj_id(self.alloc_descriptor_obj(desc)));
            }
            self.get_own_property_descriptor_val(invoker, target, key)
        })();
        self.truncate_temp_roots(root_mark);
        res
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
        let k = self.prop_key_to_js(key);
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(target);
        self.push_temp_root(handler);
        self.push_temp_root(k);
        self.push_temp_root(desc_obj);
        let res = (|| -> JsResult<bool> {
            let desc = self.to_property_descriptor(invoker, desc_obj)?;
            self.root_descriptor(desc);
            if let Some(trap) = self.get_proxy_trap(invoker, handler, "defineProperty")? {
                let copy = JsValue::from_obj_id(self.alloc_descriptor_obj(desc));
                self.push_temp_root(copy);
                let res = invoker.invoke(self, trap, handler, &[target, k, copy])?;
                if !self.to_boolean(res) {
                    return Ok(false);
                }
                let current = self.get_own_property_val(invoker, target, key)?;
                if let Some(old) = current {
                    self.root_descriptor(old);
                }
                let extensible = self.is_extensible_val(invoker, target)?;
                self.check_proxy_descriptor(current, desc, extensible)?;
                return Ok(true);
            }
            self.define_own_property_with_descriptor(invoker, target, key, desc)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Helper: reads prototype of any JS value (handling Proxy transparently).
    pub fn get_prototype_of_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
    ) -> JsResult<JsValue> {
        if let Some(oid) = target.as_obj_id()
            && self.is_proxy_obj(oid)
        {
            return self.proxy_get_prototype_of(invoker, oid);
        }
        Ok(self.ordinary_prototype_of(target))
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
        let oid = target.as_obj_id();
        if let Some(oid) = oid {
            if self.is_proxy_obj(oid) {
                return self.proxy_set_prototype_of(invoker, oid, proto);
            }
        } else if !(target.is_callable() || target.is_array() || target.is_map() || target.is_set())
        {
            return Ok(false);
        }
        if self.ordinary_prototype_of(target) == proto {
            return Ok(true);
        }
        if oid == Some(self.protos.object_proto) || !self.is_extensible_val(invoker, target)? {
            return Ok(false);
        }
        // Reject a cycle. The walk stops at a Proxy, whose prototype is not known
        // without running its trap.
        let mut cur = proto;
        while !cur.is_null() {
            if cur == target {
                return Ok(false);
            }
            if cur.as_obj_id().is_some_and(|oid| self.is_proxy_obj(oid)) {
                break;
            }
            cur = self.ordinary_prototype_of(cur);
        }
        if let Some(oid) = oid {
            self.set_object_prototype_value(oid, proto);
        } else if target.is_callable() {
            self.set_function_proto(target, proto);
        } else {
            // The extra object is traced with the collection. Its presence also
            // disables array fast paths that assume the intrinsic prototype.
            let extra = if let Some(aid) = target.as_arr_id() {
                self.get_array(aid).extra_props.unwrap_or_else(|| {
                    let id = self.alloc_object();
                    self.get_array_mut(aid).extra_props = Some(id);
                    id
                })
            } else {
                self.ensure_aux_extra_props(target).expect("Map or Set")
            };
            self.set_collection_proto(extra, proto);
        }
        Ok(true)
    }

    /// Helper: builds a JS descriptor object for an own property (handling Proxy).
    pub fn get_own_property_descriptor_val(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
    ) -> JsResult<JsValue> {
        if let Some(aid) = target.as_arr_id() {
            if let PropKey::Str(s) = key {
                if s == self.well_known.length {
                    let arr = self.get_array(aid);
                    let len = arr.elements.len();
                    let writable = arr.length_writable && !arr.frozen;
                    return Ok(JsValue::from_obj_id(self.alloc_data_descriptor_obj(
                        JsValue::from_number(len as f64),
                        writable,
                        false,
                        false,
                    )));
                }
                if let Some(extra) = self.get_array(aid).extra_props
                    && self.has_own_object_prop(extra, s)
                {
                    return self.get_own_property_descriptor_val(
                        invoker,
                        JsValue::from_obj_id(extra),
                        key,
                    );
                }
                if let Some(idx) = parse_canonical_array_index(self.get_str(s)) {
                    let arr = self.get_array(aid);
                    let elem = arr.elements.get(idx).copied().filter(|v| !v.is_empty());
                    let mutable = !arr.frozen;
                    return Ok(match elem.filter(|v| !v.is_empty()) {
                        Some(val) => JsValue::from_obj_id(
                            self.alloc_data_descriptor_obj(val, mutable, true, mutable),
                        ),
                        None => JsValue::UNDEFINED,
                    });
                }
            }
            if let Some(extra) = self.get_array(aid).extra_props {
                return self.get_own_property_descriptor_val(
                    invoker,
                    JsValue::from_obj_id(extra),
                    key,
                );
            }
            return Ok(JsValue::UNDEFINED);
        }
        if let Some(fid) = target.as_func_id() {
            if let PropKey::Str(s) = key {
                if self.is_builtin_closure_prototype(fid, s) {
                    let proto = self.closure_prototype_value(fid);
                    let writable = self.get_closure(fid).prototype_writable;
                    return Ok(JsValue::from_obj_id(
                        self.alloc_data_descriptor_obj(proto, writable, false, false),
                    ));
                }
                if self.is_builtin_fn_prop(target, s) {
                    let value = self.builtin_fn_prop_value(target, s);
                    return Ok(JsValue::from_obj_id(
                        self.alloc_data_descriptor_obj(value, false, false, true),
                    ));
                }
            }
            if let Some(extra) = self.get_closure(fid).extra_props {
                return self.get_own_property_descriptor_val(
                    invoker,
                    JsValue::from_obj_id(extra),
                    key,
                );
            }
            return Ok(JsValue::UNDEFINED);
        }
        if let Some(nid) = target.as_native_fn_id() {
            if let PropKey::Str(s) = key
                && self.is_builtin_fn_prop(target, s)
            {
                let value = self.builtin_fn_prop_value(target, s);
                return Ok(JsValue::from_obj_id(
                    self.alloc_data_descriptor_obj(value, false, false, true),
                ));
            }
            if let Some(extra) = self.native_fn(nid).extra_props {
                return self.get_own_property_descriptor_val(
                    invoker,
                    JsValue::from_obj_id(extra),
                    key,
                );
            }
            return Ok(JsValue::UNDEFINED);
        }
        if let Some(eid) = target.as_err_id() {
            if let Some(extra) = self.get_error(eid).extra_props
                && self.get_own_prop_attrs(extra, key).is_some()
            {
                return self.get_own_property_descriptor_val(
                    invoker,
                    JsValue::from_obj_id(extra),
                    key,
                );
            }
            if let PropKey::Str(s) = key {
                if s == self.well_known.message {
                    let msg = self.get_error(eid).message;
                    return Ok(JsValue::from_obj_id(self.alloc_data_descriptor_obj(
                        JsValue::from_str_id(msg),
                        true,
                        false,
                        true,
                    )));
                }
                if s == self.well_known.stack {
                    let stack = self.get_error(eid).stack.join("\n");
                    let stack_id = self.alloc_string(stack);
                    return Ok(JsValue::from_obj_id(self.alloc_data_descriptor_obj(
                        JsValue::from_str_id(stack_id),
                        true,
                        false,
                        true,
                    )));
                }
            }
            return Ok(JsValue::UNDEFINED);
        }
        if target.is_map() || target.is_set() {
            if let Some(extra) = self.aux_extra_props(target) {
                return self.get_own_property_descriptor_val(
                    invoker,
                    JsValue::from_obj_id(extra),
                    key,
                );
            }
            return Ok(JsValue::UNDEFINED);
        }
        let Some(oid) = target.as_obj_id() else {
            return Ok(JsValue::UNDEFINED);
        };
        if self.is_proxy_obj(oid) {
            return self.proxy_get_own_property_descriptor(invoker, oid, key);
        }
        self.module_namespace_evaluate(invoker, oid, Some(key))?;
        if let PropKey::Str(k) = key
            && self.is_module_namespace(oid)
        {
            return Ok(match self.module_export_get(oid, k)? {
                Some(value) => {
                    JsValue::from_obj_id(self.alloc_data_descriptor_obj(value, true, true, false))
                }
                None => JsValue::UNDEFINED,
            });
        }
        if let PropKey::Str(k) = key
            && matches!(
                self.get_object(oid).exotic(),
                Some(ExoticObject::TypedArray(_))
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
            let mutable = !self.typed_array_is_immutable(oid);
            return Ok(JsValue::from_obj_id(
                self.alloc_data_descriptor_obj(val, mutable, true, mutable),
            ));
        }
        let Some(attrs) = self.get_own_prop_attrs(oid, key) else {
            return Ok(JsValue::UNDEFINED);
        };
        let desc = self.alloc_object_with_capacity(4);
        match attrs.kind {
            PropKind::Data { writable } => {
                let raw = self
                    .string_wrapper_index_value(oid, key)
                    .or_else(|| self.get_own_raw_value(oid, key))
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

    fn alloc_data_descriptor_obj(
        &mut self,
        value: JsValue,
        writable: bool,
        enumerable: bool,
        configurable: bool,
    ) -> ObjId {
        let desc = self.alloc_object_with_capacity(4);
        let k_val = self.intern("value");
        let k_w = self.intern("writable");
        let k_enum = self.intern("enumerable");
        let k_conf = self.intern("configurable");
        self.set_object_prop(desc, k_val, value);
        self.set_object_prop(desc, k_w, JsValue::from_bool(writable));
        self.set_object_prop(desc, k_enum, JsValue::from_bool(enumerable));
        self.set_object_prop(desc, k_conf, JsValue::from_bool(configurable));
        desc
    }

    /// Creates a descriptor object with the present fields of `desc` per ECMA-262
    /// `FromPropertyDescriptor`.
    fn alloc_descriptor_obj(&mut self, desc: PropertyDescriptor) -> ObjId {
        let obj = self.alloc_object_with_capacity(4);
        let values = [
            ("value", desc.value),
            ("writable", desc.writable.map(JsValue::from_bool)),
            ("get", desc.get),
            ("set", desc.set),
            ("enumerable", desc.enumerable.map(JsValue::from_bool)),
            ("configurable", desc.configurable.map(JsValue::from_bool)),
        ];
        for (name, v) in values {
            if let Some(v) = v {
                let k = self.intern(name);
                self.set_object_prop(obj, k, v);
            }
        }
        obj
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
                return Ok(!self
                    .proxy_get_own_property_descriptor(invoker, oid, PropKey::Str(key))?
                    .is_undefined());
            }
            if self.is_module_namespace(oid) {
                self.module_namespace_evaluate(invoker, oid, Some(PropKey::Str(key)))?;
                return Ok(self.module_export_get(oid, key)?.is_some());
            }
            return Ok(self.has_own_object_prop(oid, key));
        }
        if let Some(fid) = target.as_func_id() {
            if self.is_builtin_closure_prototype(fid, key) || self.is_builtin_fn_prop(target, key) {
                return Ok(true);
            }
            return Ok(self
                .get_closure(fid)
                .extra_props
                .is_some_and(|extra| self.has_own_object_prop(extra, key)));
        }
        if let Some(nid) = target.as_native_fn_id() {
            if self.is_builtin_fn_prop(target, key) {
                return Ok(true);
            }
            return Ok(self
                .native_fn(nid)
                .extra_props
                .is_some_and(|extra| self.has_own_object_prop(extra, key)));
        }
        if let Some(aid) = target.as_arr_id() {
            return Ok(key == self.well_known.length
                || parse_canonical_array_index(self.get_str(key))
                    .is_some_and(|i| i < self.get_array(aid).elements.len())
                || self
                    .get_array(aid)
                    .extra_props
                    .is_some_and(|extra| self.has_own_object_prop(extra, key)));
        }
        Ok(false)
    }

    /// Defines an own property from a JS descriptor object (returning bool success).
    ///
    /// A proxy receives a copy of the converted descriptor. Other targets read it with
    /// [`Self::to_property_descriptor`] and defines it with
    /// [`Self::define_own_property_with_descriptor`].
    pub fn define_property_from_desc(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
        desc_val: JsValue,
    ) -> JsResult<bool> {
        if !target.is_object_like() {
            return Err(JsError::type_error("Target must be an object"));
        }
        if let Some(oid) = target.as_obj_id()
            && self.is_proxy_obj(oid)
        {
            return self.proxy_define_property(invoker, oid, key, desc_val);
        }
        let desc = self.to_property_descriptor(invoker, desc_val)?;
        self.define_own_property_with_descriptor(invoker, target, key, desc)
    }

    /// Reads a property descriptor from the object `desc_val` per ECMA-262
    /// `ToPropertyDescriptor`, in the order the specification gives.
    ///
    /// The returned values are not rooted; root them before the next allocation.
    pub fn to_property_descriptor(
        &mut self,
        invoker: &mut dyn JsInvoker,
        desc_val: JsValue,
    ) -> JsResult<PropertyDescriptor> {
        if !desc_val.is_object_like() {
            return Err(JsError::type_error(
                "Property description must be an object",
            ));
        }
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(desc_val);
        let res = (|| -> JsResult<PropertyDescriptor> {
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
            let enumerable = read_opt(self, invoker, "enumerable")?.map(|v| self.to_boolean(v));
            let configurable = read_opt(self, invoker, "configurable")?.map(|v| self.to_boolean(v));
            let value = read_opt(self, invoker, "value")?;
            let writable = read_opt(self, invoker, "writable")?.map(|v| self.to_boolean(v));
            let get = read_opt(self, invoker, "get")?;
            if get.is_some_and(|g| !g.is_undefined() && !self.is_callable_val(g)) {
                return Err(JsError::type_error("Getter must be a function"));
            }
            let set = read_opt(self, invoker, "set")?;
            if set.is_some_and(|s| !s.is_undefined() && !self.is_callable_val(s)) {
                return Err(JsError::type_error("Setter must be a function"));
            }
            if (get.is_some() || set.is_some()) && (value.is_some() || writable.is_some()) {
                return Err(JsError::type_error(
                    "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
                ));
            }
            Ok(PropertyDescriptor {
                value,
                writable,
                get,
                set,
                enumerable,
                configurable,
            })
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Defines an own property of any object `target` from `desc`, dispatching
    /// through the `defineProperty` trap when `target` is a `Proxy`.
    ///
    /// Returns `Ok(false)` when `target` rejects the definition.
    pub fn define_own_property_with_descriptor(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
        desc: PropertyDescriptor,
    ) -> JsResult<bool> {
        if !target.is_object_like() {
            return Err(JsError::type_error("Target must be an object"));
        }
        let PropertyDescriptor {
            value,
            writable,
            get,
            set,
            enumerable,
            configurable,
        } = desc;
        let root_mark = self.temp_roots_mark();
        for v in [value, get, set].into_iter().flatten() {
            self.push_temp_root(v);
        }
        let res = (|| -> JsResult<bool> {
            if let Some(oid) = target.as_obj_id()
                && self.is_proxy_obj(oid)
            {
                let desc_obj = JsValue::from_obj_id(self.alloc_descriptor_obj(desc));
                self.push_temp_root(desc_obj);
                return self.proxy_define_property(invoker, oid, key, desc_obj);
            }
            if let (Some(oid), PropKey::Str(s)) = (target.as_obj_id(), key)
                && self.is_module_namespace(oid)
            {
                self.module_namespace_evaluate(invoker, oid, Some(key))?;
                return self.module_namespace_define_own_property(oid, s, &desc);
            }
            let is_accessor = get.is_some() || set.is_some();
            if let Some(oid) = target.as_obj_id() {
                if let Some(cell) = self.mapped_argument_cell(oid, key) {
                    return self
                        .mapped_arguments_define_own_property(invoker, oid, key, cell, desc);
                }
                return self.object_define_own_property_invoker(
                    invoker,
                    oid,
                    key,
                    value,
                    writable,
                    get,
                    set,
                    enumerable,
                    configurable,
                );
            }
            if let Some(aid) = target.as_arr_id() {
                if self.get_array(aid).frozen && key != PropKey::Str(self.well_known.length) {
                    return Ok(self.frozen_array_define_own_property(aid, key, desc));
                }
                if let PropKey::Str(s) = key {
                    if s == self.well_known.length {
                        let requested_len = match value {
                            Some(v) => Some(self.validate_array_length(invoker, v)?),
                            None => None,
                        };
                        if is_accessor || enumerable == Some(true) || configurable == Some(true) {
                            return Ok(false);
                        }
                        let old_len = self.get_array(aid).elements.len();
                        let old_writable = self.get_array(aid).length_writable;
                        if !old_writable {
                            if writable == Some(true) {
                                return Ok(false);
                            }
                            if let Some(requested_len) = requested_len
                                && requested_len != old_len
                            {
                                return Ok(false);
                            }
                            return Ok(true);
                        }
                        let new_writable = writable.unwrap_or(true);
                        let mut ok = true;
                        if let Some(requested_len) = requested_len {
                            ok = self.set_array_length(aid, requested_len);
                        }
                        if !new_writable {
                            self.get_array_mut(aid).length_writable = false;
                        }
                        return Ok(ok);
                    }
                    if let Some(idx) = parse_canonical_array_index(self.get_str(s)) {
                        let arr = self.get_array(aid);
                        // A hole is in bounds but is not an own property.
                        let in_bounds = idx < arr.elements.len();
                        let exists = in_bounds && !arr.elements[idx].is_empty();
                        if (!in_bounds && !arr.length_writable) || (!exists && !arr.extensible) {
                            return Ok(false);
                        }
                        let has_extra_desc = self
                            .get_array(aid)
                            .extra_props
                            .is_some_and(|e| self.has_own_object_prop(e, s));
                        let keeps_default_attrs = !is_accessor
                            && if exists {
                                writable != Some(false)
                                    && enumerable != Some(false)
                                    && configurable != Some(false)
                            } else {
                                writable == Some(true)
                                    && enumerable == Some(true)
                                    && configurable == Some(true)
                            };
                        if !has_extra_desc && keeps_default_attrs {
                            if !in_bounds {
                                self.resize_array_elements(aid, idx + 1)?;
                            }
                            if let Some(v) = value {
                                self.get_array_mut(aid).elements[idx] = v;
                            } else if !exists {
                                self.get_array_mut(aid).elements[idx] = JsValue::UNDEFINED;
                            }
                            return Ok(true);
                        }
                        let extra = match self.get_array(aid).extra_props {
                            Some(id) => id,
                            None => {
                                let id = self.alloc_object();
                                self.get_array_mut(aid).extra_props = Some(id);
                                id
                            }
                        };
                        // Another path may have created `extra_props` without
                        // dropping the dense view. Compiled indexed reads trust
                        // that view, so drop it before an element gets a
                        // descriptor of its own.
                        self.sync_array_view(aid);
                        if !has_extra_desc && exists {
                            let cur_val = self.get_array(aid).elements[idx];
                            self.force_set_own_raw_value(extra, key, cur_val);
                        }
                        if self
                            .object_define_own_property(
                                extra,
                                key,
                                value,
                                writable,
                                get,
                                set,
                                enumerable,
                                configurable,
                            )
                            .is_err()
                        {
                            return Ok(false);
                        }
                        let elem_val = match self.get_own_prop_attrs(extra, key).map(|a| a.kind) {
                            Some(PropKind::Data { .. }) => self
                                .get_own_raw_value(extra, key)
                                .unwrap_or(JsValue::UNDEFINED),
                            _ => JsValue::UNDEFINED,
                        };
                        if idx >= self.get_array(aid).elements.len() {
                            self.resize_array_elements(aid, idx + 1)?;
                        }
                        self.get_array_mut(aid).elements[idx] = elem_val;
                        return Ok(true);
                    }
                }
                let extra = match self.get_array(aid).extra_props {
                    Some(id) => id,
                    None => {
                        let id = self.alloc_object();
                        self.get_array_mut(aid).extra_props = Some(id);
                        self.sync_array_view(aid);
                        id
                    }
                };
                return Ok(self
                    .object_define_own_property(
                        extra,
                        key,
                        value,
                        writable,
                        get,
                        set,
                        enumerable,
                        configurable,
                    )
                    .is_ok());
            }
            if let Some(fid) = target.as_func_id() {
                if let PropKey::Str(s) = key {
                    if self.is_builtin_closure_prototype(fid, s) {
                        if is_accessor || enumerable == Some(true) || configurable == Some(true) {
                            return Ok(false);
                        }
                        if !self.get_closure(fid).prototype_writable {
                            if writable == Some(true) {
                                return Ok(false);
                            }
                            if let Some(v) = value {
                                let cur = self.closure_prototype_value(fid);
                                if !self.same_value(v, cur) {
                                    return Ok(false);
                                }
                            }
                            return Ok(true);
                        }
                        if let Some(v) = value {
                            self.set_closure_prototype_value(fid, v);
                        }
                        if writable == Some(false) {
                            self.get_closure_mut(fid).prototype_writable = false;
                        }
                        return Ok(true);
                    }
                    if self.is_builtin_fn_prop(target, s) {
                        self.materialize_builtin_fn_prop(target, s);
                    }
                }
                let extra = match self.get_closure(fid).extra_props {
                    Some(id) => id,
                    None => {
                        let id = self.alloc_object();
                        self.get_closure_mut(fid).extra_props = Some(id);
                        id
                    }
                };
                return Ok(self
                    .object_define_own_property(
                        extra,
                        key,
                        value,
                        writable,
                        get,
                        set,
                        enumerable,
                        configurable,
                    )
                    .is_ok());
            }
            if target.is_native_fn()
                && let PropKey::Str(s) = key
                && self.is_builtin_fn_prop(target, s)
            {
                self.materialize_builtin_fn_prop(target, s);
            }
            if let Some(extra) = self.ensure_aux_extra_props(target) {
                if let Some(eid) = target.as_err_id() {
                    self.seed_error_builtin_prop(eid, extra, key);
                }
                return Ok(self
                    .object_define_own_property(
                        extra,
                        key,
                        value,
                        writable,
                        get,
                        set,
                        enumerable,
                        configurable,
                    )
                    .is_ok());
            }
            Ok(false)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Validates and converts `val` to an array length (`0..=u32::MAX`) per
    /// ECMA-262 `ArraySetLength`, throwing `RangeError` for non-uint32 values.
    pub(crate) fn validate_array_length(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> JsResult<usize> {
        let first = self.to_number_checked(invoker, val)?;
        let new_len = sje_value::to_uint32(first);
        let number_len = if val.is_object_like() {
            self.to_number_checked(invoker, val)?
        } else {
            first
        };
        if !number_len.is_finite() || number_len != new_len as f64 {
            return Err(JsError::range_error("Invalid array length"));
        }
        Ok(new_len as usize)
    }

    /// Sets an array's `length` using descriptor-aware truncation.
    ///
    /// Deletes configurable element descriptors at or above `requested_len` in
    /// descending index order and stops before any non-configurable element,
    /// returning `false` if truncation stopped early.
    pub(crate) fn set_array_length(&mut self, aid: ArrId, requested_len: usize) -> bool {
        if !self.get_array(aid).length_writable {
            return false;
        }
        let mut final_len = requested_len;
        let mut truncated_all = true;
        if let Some(extra) = self.get_array(aid).extra_props {
            let mut indices: Vec<(usize, sje_value::StrId)> = self
                .object_own_all_keys(extra)
                .into_iter()
                .filter_map(|k| {
                    parse_canonical_array_index(self.get_str(k))
                        .filter(|&i| i >= requested_len)
                        .map(|i| (i, k))
                })
                .collect();
            indices.sort_by_key(|a| std::cmp::Reverse(a.0));
            for (i, k) in indices {
                if !self.delete_object_prop(extra, k) {
                    final_len = i + 1;
                    truncated_all = false;
                    break;
                }
            }
        }
        self.resize_array_elements(aid, final_len).is_ok() && truncated_all
    }

    pub(crate) fn array_get_index(
        &mut self,
        invoker: &mut dyn JsInvoker,
        aid: ArrId,
        idx: usize,
    ) -> JsResult<JsValue> {
        let key = self.intern(&idx.to_string());
        let arr_val = JsValue::from_arr_id(aid);
        self.get_prop_key_with_receiver_invoker(invoker, arr_val, PropKey::Str(key), arr_val)
    }

    /// Reads element `idx` of array `aid`, routing through descriptor-aware
    /// property lookup when `extra_props` is present.
    #[inline]
    pub(crate) fn array_read_index(
        &mut self,
        invoker: &mut dyn JsInvoker,
        aid: ArrId,
        idx: usize,
    ) -> JsResult<JsValue> {
        let arr = self.get_array(aid);
        let elem = arr.elements.get(idx).copied();
        // A hole reads through the prototype chain.
        if arr.extra_props.is_some() || elem.is_some_and(JsValue::is_empty) {
            return self.array_get_index(invoker, aid, idx);
        }
        Ok(elem.unwrap_or(JsValue::UNDEFINED))
    }

    /// Reads elements `start..end` of array `aid`, honoring indexed accessors
    /// when `extra_props` is present.
    pub(crate) fn array_read_range(
        &mut self,
        invoker: &mut dyn JsInvoker,
        aid: ArrId,
        start: usize,
        mut end: usize,
    ) -> JsResult<Vec<JsValue>> {
        if self.get_array(aid).extra_props.is_none() {
            let elems = &self.get_array(aid).elements;
            end = end.min(elems.len());
            if start >= end {
                return Ok(Vec::new());
            }
            let elems = &elems[start..end];
            // A hole reads through the prototype chain below.
            if !elems.iter().any(|v| v.is_empty()) {
                return Ok(elems.to_vec());
            }
        }
        let root_len = self.temp_roots.len();
        let res = (|| {
            let mut out = Vec::with_capacity(end.saturating_sub(start));
            for i in start..end {
                let val = self.array_get_index(invoker, aid, i)?;
                self.temp_roots.push(val);
                out.push(val);
            }
            Ok(out)
        })();
        self.temp_roots.truncate(root_len);
        res
    }

    /// Returns the own string keys of array `aid` in `[[OwnPropertyKeys]]` order: index
    /// keys, `length`, then the named properties in creation order.
    pub fn array_own_str_keys(&mut self, aid: ArrId) -> JsResult<Vec<StrId>> {
        let keys = self.ordinary_own_keys(JsValue::from_arr_id(aid))?;
        Ok(keys
            .into_iter()
            .filter_map(|k| match k {
                PropKey::Str(s) => Some(s),
                PropKey::Sym(_) => None,
            })
            .collect())
    }

    /// Returns the enumerable own string keys of array `aid` in `[[OwnPropertyKeys]]`
    /// order. Holes and non-enumerable properties are skipped.
    pub fn array_enumerable_own_keys(&mut self, aid: ArrId) -> JsResult<Vec<JsValue>> {
        if self.get_array(aid).extra_props.is_none() {
            let len = self.get_array(aid).elements.len();
            let mut keys = Vec::with_capacity(len);
            for i in 0..len {
                if !self.get_array(aid).elements[i].is_empty() {
                    keys.push(JsValue::from_str_id(self.alloc_string(i.to_string())));
                }
            }
            return Ok(keys);
        }
        let target = JsValue::from_arr_id(aid);
        let mut keys = self.array_own_str_keys(aid)?;
        keys.retain(|&k| {
            self.get_own_prop_attrs_val(target, PropKey::Str(k))
                .is_some_and(|a| a.enumerable)
        });
        Ok(keys.into_iter().map(JsValue::from_str_id).collect())
    }

    /// Reads all elements `0..len` of array `aid`, honoring indexed accessors
    /// when `extra_props` is present.
    pub(crate) fn array_read_all(
        &mut self,
        invoker: &mut dyn JsInvoker,
        aid: ArrId,
    ) -> JsResult<Vec<JsValue>> {
        let len = self.get_array(aid).elements.len();
        self.array_read_range(invoker, aid, 0, len)
    }
}

/// Installs global `Proxy` (with `Proxy.revocable`) and `Reflect` (all 13 methods).
#[cold]
pub fn install_proxy_and_reflect(heap: &mut Heap) {
    // --- Proxy ---
    let proxy_ctor = heap.alloc_object();
    let slots = NativeCallSlots {
        call: heap.register_native_fn("Proxy", 2, proxy_call_fn),
        construct: Some(heap.register_native_fn("Proxy", 2, proxy_ctor_fn)),
        is_constructor: true,
    };
    heap.init_builtin_function(proxy_ctor, slots, None);
    install_method(heap, proxy_ctor, "revocable", 2, proxy_revocable);
    heap.set_global("Proxy", JsValue::from_obj_id(proxy_ctor));

    // --- Reflect ---
    let reflect = heap.alloc_object();
    heap.install_methods(
        reflect,
        &[
            ("apply", 3, reflect_apply),
            ("construct", 2, reflect_construct),
            ("defineProperty", 3, reflect_define_property),
            ("deleteProperty", 2, reflect_delete_property),
            ("get", 2, reflect_get),
            (
                "getOwnPropertyDescriptor",
                2,
                reflect_get_own_property_descriptor,
            ),
            ("getPrototypeOf", 1, reflect_get_prototype_of),
            ("has", 2, reflect_has),
            ("isExtensible", 1, reflect_is_extensible),
            ("ownKeys", 1, reflect_own_keys),
            ("preventExtensions", 1, reflect_prevent_extensions),
            ("set", 3, reflect_set),
            ("setPrototypeOf", 2, reflect_set_prototype_of),
        ],
    );
    let sym_tag = heap.well_known_symbols.to_string_tag;
    let tag_v = JsValue::from_str_id(heap.intern("Reflect"));
    heap.object_define_own_property(
        reflect,
        PropKey::Sym(sym_tag),
        Some(tag_v),
        Some(false),
        None,
        None,
        Some(false),
        Some(true),
    )
    .expect("built-in property can be defined");
    heap.set_global("Reflect", JsValue::from_obj_id(reflect));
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

fn make_proxy_obj(heap: &mut Heap, target: JsValue, handler: JsValue) -> JsResult<ObjId> {
    if !target.is_object_like() || !handler.is_object_like() {
        return Err(JsError::type_error(
            "Cannot create proxy with a non-object as target or handler",
        ));
    }
    // A revoked proxy is a valid target or handler (ECMA-262 ProxyCreate).
    let is_callable = heap.is_callable_val(target);
    let is_constructor = is_callable && heap.is_constructor_val(target);
    let proto = heap.protos.object_proto;
    Ok(heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::Proxy(Box::new(ProxyState {
            target,
            handler,
            revoked: false,
            is_callable,
            is_constructor,
        })),
    ))
}

/// `Proxy` called as a function, which ECMA-262 forbids.
fn proxy_call_fn(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error("Constructor Proxy requires 'new'"))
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
            is_constructor: false,
        },
    );
    // The revocation function is an anonymous built-in function.
    for (key, value) in [
        (heap.well_known.length, JsValue::from_i32(0)),
        (heap.well_known.name, JsValue::from_str_id(heap.intern(""))),
    ] {
        heap.object_define_own_property(
            revoke_fn,
            PropKey::Str(key),
            Some(value),
            Some(false),
            None,
            None,
            Some(false),
            Some(true),
        )
        .expect("built-in property can be defined");
    }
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
    let root_len = heap.temp_roots.len();
    heap.temp_roots.extend_from_slice(&call_args);
    let res = invoker.invoke(heap, target, this_arg, &call_args);
    heap.temp_roots.truncate(root_len);
    res
}

fn reflect_construct(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_constructor_val(target) {
        return Err(JsError::type_error(
            "Reflect.construct target is not a constructor",
        ));
    }
    let new_target = if let Some(&nt) = args.get(2) {
        if !heap.is_constructor_val(nt) {
            return Err(JsError::type_error(
                "Reflect.construct newTarget is not a constructor",
            ));
        }
        nt
    } else {
        target
    };
    let arg_list = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let call_args = extract_array_like(heap, invoker, arg_list)?;
    let root_len = heap.temp_roots.len();
    heap.temp_roots.extend_from_slice(&call_args);
    let res = invoker.construct_value_with_new_target(heap, target, &call_args, new_target);
    heap.temp_roots.truncate(root_len);
    res
}

/// `CreateListFromArrayLike(val)` (ECMA-262 §7.3.18) for an argument list.
pub(crate) fn extract_array_like(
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
        return heap.array_read_all(invoker, aid);
    }
    let len = crate::array_proto::length_of_array_like(heap, invoker, val)?;
    let Ok(len) = u32::try_from(len) else {
        return Err(JsError::range_error("Too many arguments in function call"));
    };
    let len = len as usize;
    // Reserve a bounded amount: the elements are read one at a time.
    let mut out = Vec::with_capacity(len.min(1024));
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
    let key =
        heap.to_prop_key_invoker(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let receiver = args.get(2).copied().unwrap_or(target);
    heap.get_prop_key_with_receiver_invoker(invoker, target, key, receiver)
}

fn reflect_set(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    require_object_arg(target, "set")?;
    let key =
        heap.to_prop_key_invoker(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let val = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let receiver = args.get(3).copied().unwrap_or(target);
    let ok = heap.ordinary_set(invoker, target, key, val, receiver)?;
    Ok(JsValue::from_bool(ok))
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
    let key =
        heap.to_prop_key_invoker(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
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
    let key =
        heap.to_prop_key_invoker(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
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
    let ok = heap.is_extensible_val(invoker, target)?;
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
    let ok = heap.prevent_extensions_val(invoker, target)?;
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
    let keys = heap.own_property_keys_val(invoker, target)?;
    let vals: Vec<JsValue> = keys
        .into_iter()
        .map(|k| match k {
            PropKey::Str(s) => JsValue::from_str_id(s),
            PropKey::Sym(s) => JsValue::from_sym_id(s),
        })
        .collect();
    Ok(JsValue::from_arr_id(heap.alloc_array(vals)))
}
