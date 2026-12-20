//! Key enumeration of `for-in` statements (ECMA-262 14.7.5.9
//! `EnumerateObjectProperties`).

use rustc_hash::FxHashSet;
use sje_value::{ArrId, JsValue, ObjId, StrId};

use crate::{
    error::JsResult,
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, NoopInvoker, ObjProto, PropKey},
    proxy_reflect::parse_canonical_array_index,
};

/// The `for-in` loop state of [`Heap::for_in_has`] for an array whose keys are its
/// indices.
pub const FOR_IN_DENSE_ARRAY: i32 = -1;

impl Heap {
    /// Returns an array of the keys that a `for-in` statement over `target` visits.
    ///
    /// The array holds the enumerable own string keys of `target` (array indices in
    /// ascending order, then the other keys in creation order), and then the
    /// enumerable string keys of each object on its prototype chain. A key is listed
    /// once, and a key of a prototype is not listed when an object before it on the
    /// chain has an own property with that key, even a non-enumerable one.
    ///
    /// A `Proxy` on the chain is enumerated with its `ownKeys` and `getPrototypeOf`
    /// traps. Each of its keys shadows the same key on later objects, and
    /// [`Heap::for_in_has_proxy`] checks the descriptor of the key when the loop
    /// reaches it.
    ///
    /// It also sets [`Heap::for_in_initial_state`] for [`Heap::for_in_has`]. The
    /// returned flag tells whether the traps of a `Proxy` ran, which can run any
    /// JavaScript code.
    pub fn for_in_keys(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
    ) -> JsResult<(ArrId, bool)> {
        if let Some(oid) = target.as_obj_id()
            && self.is_module_namespace(oid)
        {
            self.module_namespace_evaluate(invoker, oid, None)?;
            // Reading the descriptor of an export in its temporal dead zone throws.
            self.check_module_exports_initialized(oid)?;
        }
        let (keys, state, proxy) = match self.for_in_own_keys_fast(target) {
            Some((keys, state)) => (keys, state, false),
            None => {
                let keys = self.for_in_keys_slow(invoker, target)?;
                let proxy = self.for_in_target_chain_has_proxy(target);
                (keys, self.for_in_initial_state_of(target, proxy), proxy)
            }
        };
        self.for_in_initial_state = state;
        Ok((self.alloc_array(keys), proxy))
    }

    /// Returns the first `state` of a `for-in` loop over `target`, as described in
    /// [`Heap::for_in_has`]. `proxy` tells whether the prototype chain of `target` has
    /// a `Proxy`.
    fn for_in_initial_state_of(&self, target: JsValue, proxy: bool) -> JsValue {
        if proxy {
            return JsValue::TRUE;
        }
        if let Some(aid) = target.as_arr_id() {
            let arr = self.get_array(aid);
            if arr.extra_props.is_none() && !arr.elements.iter().any(|v| v.is_empty()) {
                return JsValue::from_i32(FOR_IN_DENSE_ARRAY);
            }
            return JsValue::TRUE;
        }
        if target
            .as_obj_id()
            .is_some_and(|oid| self.get_object(oid).has_exotic())
        {
            return JsValue::TRUE;
        }
        self.for_in_version_state()
    }

    /// Returns [`Heap::proto_set_version`] as a `for-in` loop state, or `true` if it
    /// does not fit in an integer. The version is never `0`, so the state is truthy.
    fn for_in_version_state(&self) -> JsValue {
        match i32::try_from(self.proto_set_version) {
            Ok(version) => JsValue::from_i32(version),
            Err(_) => JsValue::TRUE,
        }
    }

    /// Checks `key`, the key at index `idx` of the array from [`Heap::for_in_keys`],
    /// before a `for-in` statement over `target` visits it, and returns the next value
    /// of the loop's `state` register. The value is falsy when the loop must skip `key`
    /// because its property was deleted after the keys were collected.
    ///
    /// At the first key (`idx` is `0`), the check ignores `state` and uses
    /// [`Heap::for_in_initial_state`], which [`Heap::for_in_keys`] chose for the loop:
    ///
    /// - Deleting a property of an object bumps [`Heap::proto_set_version`]. When
    ///   `target` is not an array or an exotic object, `state` is that version as an
    ///   integer, and while the version stays the same, no key needs a check.
    /// - When `target` is an array without holes or other own properties, the key at
    ///   each index `idx` below its length is `idx`. `state` is
    ///   [`FOR_IN_DENSE_ARRAY`], and such a key needs only a check of the element.
    /// - Otherwise `state` is a boolean, and each key is checked.
    ///
    /// This check runs no JavaScript code. It returns `None` when the object that
    /// can own `key` is a `Proxy`: then [`Heap::for_in_has_proxy`] must check `key`.
    #[inline(never)]
    pub fn for_in_has(
        &mut self,
        state: JsValue,
        target: JsValue,
        key: JsValue,
        idx: JsValue,
    ) -> Option<JsValue> {
        let state = if idx == JsValue::from_i32(0) {
            self.for_in_initial_state
        } else {
            state
        };
        if self.for_in_state_is_current(state, target, idx) {
            return Some(state);
        }
        let has = self.for_in_has_key(target, key)?;
        if has && state.as_i32() == Some(FOR_IN_DENSE_ARRAY) {
            return Some(state);
        }
        Some(JsValue::from_bool(has))
    }

    /// Checks `key` like [`Heap::for_in_has`] when a `Proxy` can own it, and returns
    /// the next `state`. As in the `next` method of a for-in iterator (ECMA-262
    /// 14.7.5.10.2.1), the check runs `[[GetOwnProperty]]` at the time the loop visits
    /// `key`, so it sees deletions and calls the `getOwnPropertyDescriptor` trap only
    /// for keys that the loop reaches. The first object on the prototype chain of
    /// `target` that has an own property `key` decides whether the loop visits it.
    pub fn for_in_has_proxy(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: JsValue,
    ) -> JsResult<JsValue> {
        let Some(sid) = key.as_str_id() else {
            return Ok(JsValue::TRUE);
        };
        let key = PropKey::Str(self.intern_str_id(sid));
        let root_mark = self.temp_roots_mark();
        let res = (|| -> JsResult<bool> {
            let mut cur = target;
            while cur.is_object_like() {
                self.push_temp_root(cur);
                let enumerable = if cur.as_obj_id().is_some_and(|oid| self.is_proxy_obj(oid)) {
                    self.get_own_property_val(invoker, cur, key)?
                        .map(|desc| desc.enumerable == Some(true))
                } else {
                    self.get_own_prop_attrs_val(cur, key)
                        .map(|attrs| attrs.enumerable)
                };
                if let Some(enumerable) = enumerable {
                    return Ok(enumerable);
                }
                cur = self.get_prototype_of_val(invoker, cur)?;
            }
            Ok(false)
        })();
        self.truncate_temp_roots(root_mark);
        res.map(JsValue::from_bool)
    }

    /// Returns `true` if an object on the prototype chain of the value `target` (a
    /// function, an array, or a primitive, for example) is a `Proxy`.
    fn for_in_target_chain_has_proxy(&mut self, target: JsValue) -> bool {
        if let Some(oid) = target.as_obj_id() {
            return self.for_in_chain_has_proxy(oid);
        }
        // Only an object with an `ObjId` can be a `Proxy`, so reading the prototype of
        // `target` runs no trap.
        let proto = if target.is_object_like() {
            self.get_prototype_of_val(&mut NoopInvoker, target).ok()
        } else {
            self.primitive_wrapper_proto(target)
                .map(JsValue::from_obj_id)
        };
        proto.is_some_and(|proto| self.for_in_value_chain_has_proxy(proto))
    }

    /// Returns `true` if `oid` or an object on its prototype chain is a `Proxy`.
    fn for_in_chain_has_proxy(&self, oid: ObjId) -> bool {
        self.for_in_value_chain_has_proxy(JsValue::from_obj_id(oid))
    }

    /// Returns `true` if the object `start` or an object on its prototype chain is a
    /// `Proxy`.
    fn for_in_value_chain_has_proxy(&self, start: JsValue) -> bool {
        let mut cur = start;
        while cur.is_object_like() {
            if cur.as_obj_id().is_some_and(|oid| self.is_proxy_obj(oid)) {
                return true;
            }
            cur = self.ordinary_prototype_of(cur);
        }
        false
    }

    /// Returns `true` if `idx` is not the first key and `state` shows that the key at
    /// `idx` needs no check, the common case in which [`Heap::for_in_has`] keeps
    /// `state`.
    #[inline(always)]
    pub fn for_in_key_is_current(&self, state: JsValue, target: JsValue, idx: JsValue) -> bool {
        idx != JsValue::from_i32(0) && self.for_in_state_is_current(state, target, idx)
    }

    /// Returns `true` if the `for-in` loop `state` from [`Heap::for_in_has`] shows
    /// that the key at index `idx` needs no check.
    #[inline(always)]
    fn for_in_state_is_current(&self, state: JsValue, target: JsValue, idx: JsValue) -> bool {
        match state.as_i32() {
            Some(FOR_IN_DENSE_ARRAY) => target.as_arr_id().is_some_and(|aid| {
                idx.as_i32()
                    .and_then(|i| usize::try_from(i).ok())
                    .and_then(|i| self.get_array(aid).elements.get(i))
                    .is_some_and(|v| !v.is_empty())
            }),
            Some(version) => u64::try_from(version) == Ok(self.proto_set_version),
            None => false,
        }
    }

    /// Returns `false` if `target` no longer has the property `key`, or `None` when
    /// the check reaches a `Proxy`.
    fn for_in_has_key(&mut self, target: JsValue, key: JsValue) -> Option<bool> {
        let Some(sid) = key.as_str_id() else {
            return Some(true);
        };
        if let Some(oid) = target.as_obj_id() {
            let key = self.to_property_key(key);
            let mut cur = Some(oid);
            while let Some(oid) = cur {
                let obj = self.get_object(oid);
                match obj.exotic() {
                    Some(ExoticObject::Proxy(_)) => return None,
                    Some(ExoticObject::PrimitiveWrapper(_) | ExoticObject::TypedArray(_))
                    | None => {}
                    // Other exotic objects can have keys that are not in their shape.
                    Some(_) => return Some(true),
                }
                if self.has_own_object_prop(oid, key) {
                    return Some(true);
                }
                let proto = self.get_object(oid).prototype;
                if proto.is_non_obj_id() {
                    return Some(self.has_inherited_prop(proto.value(), PropKey::Str(key)));
                }
                cur = proto.as_obj_id();
            }
            return Some(false);
        }
        if let Some(aid) = target.as_arr_id()
            && let Some(i) = parse_canonical_array_index(self.get_str(sid))
            && self
                .get_array(aid)
                .elements
                .get(i)
                .is_some_and(|v| !v.is_empty())
        {
            return Some(true);
        }
        if self.for_in_target_chain_has_proxy(target) {
            return None;
        }
        if !target.is_object_like() {
            return Some(true);
        }
        Some(self.has_property(target, key).unwrap_or(true))
    }

    /// Returns the `for-in` keys of a plain object or array `target` when no object
    /// on its prototype chain has an enumerable string key, or `None` when the
    /// general algorithm must run.
    fn for_in_own_keys_fast(&mut self, target: JsValue) -> Option<(Vec<JsValue>, JsValue)> {
        if target.is_nullish() {
            return Some((Vec::new(), JsValue::TRUE));
        }
        if let Some(oid) = target.as_obj_id() {
            let obj = self.get_object(oid);
            if matches!(obj.exotic(), Some(ExoticObject::Proxy(_))) {
                return None;
            }
            let exotic = obj.has_exotic();
            if !self.for_in_chain_is_empty(obj.prototype) {
                return None;
            }
            if exotic {
                // `TypedArray` and `String` objects list their indices first.
                let keys = self.object_own_keys_mut(oid);
                let keys = keys.into_iter().map(JsValue::from_str_id).collect();
                return Some((keys, JsValue::TRUE));
            }
            let mut keys = self.ordinary_enumerable_keys(oid);
            if !self.shape_has_no_index_key(oid) {
                self.sort_index_keys_first(&mut keys);
            }
            return Some((keys, self.for_in_version_state()));
        }
        let aid = target.as_arr_id()?;
        if !self.for_in_chain_is_empty(ObjProto::from_obj_id(self.protos.array_proto)) {
            return None;
        }
        let arr = self.get_array(aid);
        let len = arr.elements.len();
        let extra = arr.extra_props;
        if extra.is_none() && !arr.elements.iter().any(|v| v.is_empty()) {
            // The common dense array: its keys are `"0"..len`.
            let keys = (0..len)
                .map(|i| JsValue::from_str_id(self.alloc_string(i.to_string())))
                .collect();
            return Some((keys, JsValue::from_i32(FOR_IN_DENSE_ARRAY)));
        }
        // Index properties in `extra` (accessors, holes, or changed attributes)
        // override the elements.
        let overrides = extra.is_some_and(|extra| {
            self.object_own_all_keys(extra)
                .into_iter()
                .any(|k| parse_canonical_array_index(self.get_str(k)).is_some_and(|i| i < len))
        });
        let mut keys = Vec::with_capacity(len);
        for i in 0..len {
            if overrides && let Some(extra) = extra {
                let key = self.intern(&i.to_string());
                match self.get_own_prop_attrs(extra, PropKey::Str(key)) {
                    Some(attrs) if !attrs.enumerable => continue,
                    None if self.get_array(aid).elements[i].is_empty() => continue,
                    _ => keys.push(JsValue::from_str_id(key)),
                }
            } else if !self.get_array(aid).elements[i].is_empty() {
                keys.push(JsValue::from_str_id(self.alloc_string(i.to_string())));
            }
        }
        let Some(extra) = extra else {
            return Some((keys, JsValue::TRUE));
        };
        let mut others = self.ordinary_enumerable_keys(extra);
        others.retain(|k| {
            k.as_str_id()
                .and_then(|k| parse_canonical_array_index(self.get_str(k)))
                .is_none_or(|i| i >= len)
        });
        self.sort_index_keys_first(&mut others);
        keys.extend(others);
        Some((keys, JsValue::TRUE))
    }

    /// Returns `true` if no object on the prototype chain that starts at `proto` has
    /// an enumerable string key and none of them is a `Proxy`.
    fn for_in_chain_is_empty(&mut self, mut proto: ObjProto) -> bool {
        while !proto.is_null() {
            // Other objects, such as arrays and functions, can have keys that are
            // not in a shape.
            let Some(oid) = proto.as_obj_id() else {
                return false;
            };
            let obj = self.get_object(oid);
            let (shape_id, has_dict, next) = (obj.shape_id, obj.has_dict(), obj.prototype);
            // Adding a key changes the shape, and changing the attributes of a key
            // bumps `proto_set_version`.
            let version = self.proto_set_version;
            let cached = !has_dict && self.for_in_empty_protos.contains(&(oid, shape_id, version));
            if !cached {
                if !self.for_in_proto_is_empty(oid) {
                    return false;
                }
                if !has_dict {
                    let slot = self.for_in_empty_protos_next;
                    self.for_in_empty_protos[slot] = (oid, shape_id, version);
                    self.for_in_empty_protos_next = (slot + 1) % self.for_in_empty_protos.len();
                }
            }
            proto = next;
        }
        true
    }

    /// Returns `true` if `oid` has no enumerable string key and is not a `Proxy`.
    fn for_in_proto_is_empty(&self, oid: ObjId) -> bool {
        let obj = self.get_object(oid);
        if let Some(exotic) = obj.exotic() {
            // Other exotic objects can have keys that are not in their shape.
            let ExoticObject::PrimitiveWrapper(prim) = exotic else {
                return false;
            };
            if prim
                .as_str_id()
                .is_some_and(|sid| self.get_string(sid).utf16_len() != 0)
            {
                return false;
            }
        }
        let keys = match obj.rare().and_then(|r| r.dict_order.as_ref()) {
            Some(order) => order.as_slice(),
            None => self.shapes.get(obj.shape_id).keys.as_slice(),
        };
        if keys.is_empty() {
            return true;
        }
        let Some(attrs) = obj.attrs() else {
            return false;
        };
        keys.iter()
            .all(|&k| attrs.get(&PropKey::Str(k)).is_some_and(|a| !a.enumerable))
    }

    /// Runs `EnumerateObjectProperties` on `target` with the internal methods of each
    /// object on its prototype chain.
    fn for_in_keys_slow(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
    ) -> JsResult<Vec<JsValue>> {
        let root_mark = self.temp_roots_mark();
        let res = (|| -> JsResult<Vec<JsValue>> {
            let mut cur = if target.is_object_like() {
                target
            } else if target.is_string() {
                self.to_object(target)?
            } else {
                // A wrapper of another primitive has no own enumerable keys.
                match self.primitive_wrapper_proto(target) {
                    Some(proto) => JsValue::from_obj_id(proto),
                    None => return Ok(Vec::new()),
                }
            };
            let mut out = Vec::new();
            let mut visited: FxHashSet<StrId> = FxHashSet::default();
            while cur.is_object_like() {
                self.push_temp_root(cur);
                let proxy = cur.as_obj_id().filter(|&oid| self.is_proxy_obj(oid));
                let mut keys: Vec<StrId> = self
                    .own_property_keys_val(invoker, cur)?
                    .into_iter()
                    .filter_map(|k| match k {
                        PropKey::Str(s) => Some(s),
                        PropKey::Sym(_) => None,
                    })
                    .collect();
                for &k in &keys {
                    self.push_temp_root(JsValue::from_str_id(k));
                }
                if proxy.is_none() {
                    self.sort_index_keys_first(&mut keys);
                }
                for key in keys {
                    if visited.contains(&key) {
                        continue;
                    }
                    let enumerable = if proxy.is_some() {
                        // `Heap::for_in_has_proxy` reads the descriptor when the loop
                        // reaches the key.
                        Some(true)
                    } else {
                        self.get_own_prop_attrs_val(cur, PropKey::Str(key))
                            .map(|attrs| attrs.enumerable)
                    };
                    let Some(enumerable) = enumerable else {
                        continue;
                    };
                    visited.insert(key);
                    if enumerable {
                        out.push(JsValue::from_str_id(key));
                    }
                }
                cur = self.get_prototype_of_val(invoker, cur)?;
            }
            Ok(out)
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Returns `true` if the ordinary object `oid` is not in dictionary mode and its
    /// shape has no array index key, so its keys need no sorting. Caches such shapes.
    fn shape_has_no_index_key(&mut self, oid: ObjId) -> bool {
        let obj = self.get_object(oid);
        if obj.has_dict() {
            return false;
        }
        let shape = obj.shape_id;
        if self.for_in_no_index_shapes.contains(&shape) {
            return true;
        }
        let has_index = self.shapes.get(shape).keys.iter().any(|&k| {
            self.get_string(k)
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_digit)
        });
        if has_index {
            return false;
        }
        let slot = self.for_in_no_index_shapes_next;
        self.for_in_no_index_shapes[slot] = shape;
        self.for_in_no_index_shapes_next = (slot + 1) % self.for_in_no_index_shapes.len();
        true
    }

    /// Returns the enumerable own string keys of the ordinary object `oid` in creation
    /// order.
    fn ordinary_enumerable_keys(&self, oid: ObjId) -> Vec<JsValue> {
        let obj = self.get_object(oid);
        let keys = match obj.rare().and_then(|r| r.dict_order.as_ref()) {
            Some(order) => order.as_slice(),
            None => self.shapes.get(obj.shape_id).keys.as_slice(),
        };
        let mut out = Vec::with_capacity(keys.len());
        match obj.attrs() {
            None => out.extend(keys.iter().map(|&k| JsValue::from_str_id(k))),
            Some(attrs) => {
                for &k in keys {
                    if attrs.get(&PropKey::Str(k)).is_none_or(|a| a.enumerable) {
                        out.push(JsValue::from_str_id(k));
                    }
                }
            }
        }
        out
    }

    /// Moves the array index keys of `keys` to the front in ascending order and keeps
    /// the order of the other keys (ECMA-262 10.1.11.1 `OrdinaryOwnPropertyKeys`).
    pub(crate) fn sort_index_keys_first<K: Copy + KeyStr>(&self, keys: &mut [K]) {
        let index = |k: K| parse_canonical_array_index(self.get_str(k.str_id()));
        let mut last_index = None;
        let mut seen_other = false;
        let sorted = keys.iter().all(|&k| match index(k) {
            // An index after another key or after a larger index is out of order.
            Some(i) => {
                let in_order = !seen_other && last_index.is_none_or(|last| last < i);
                last_index = Some(i);
                in_order
            }
            None => {
                seen_other = true;
                true
            }
        });
        if sorted {
            return;
        }
        keys.sort_by_cached_key(|&k| match index(k) {
            Some(i) => (false, i),
            None => (true, 0),
        });
    }
}

/// A key that [`Heap::sort_index_keys_first`] sorts.
pub(crate) trait KeyStr {
    fn str_id(self) -> StrId;
}

impl KeyStr for StrId {
    fn str_id(self) -> StrId {
        self
    }
}

impl KeyStr for JsValue {
    fn str_id(self) -> StrId {
        self.as_str_id().expect("a for-in key is a string")
    }
}
