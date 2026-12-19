//! Primitive wrapper objects (`Boolean`, `Number`, `String`, `Symbol`, and `BigInt`
//! objects), `ToObject`, and the String exotic object (ECMA-262 10.4.3).
//!
//! A wrapper object stores its primitive in [`ExoticObject::PrimitiveWrapper`]. A
//! `String` wrapper has a real own `length` property, and its index properties are
//! virtual: the property operations ask [`Heap::string_wrapper_index`] for them.

use num_traits::ToPrimitive as _;
use sje_value::{JsValue, ObjId, StrId};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, NativeFn, PropAttrs, PropKey, PropKind},
    ops::{PrimitiveHint, from_usize_len},
    proxy_reflect::parse_canonical_array_index,
};

impl Heap {
    /// Allocates a wrapper object for the primitive `prim` with the prototype `proto`.
    ///
    /// A `String` wrapper also gets its own non-writable, non-enumerable,
    /// non-configurable `length` property.
    pub fn alloc_primitive_wrapper(&mut self, prim: JsValue, proto: ObjId) -> ObjId {
        let oid = self.alloc_object_with_proto(Some(proto));
        // A new object is not the prototype of any object yet, so prototype-set
        // caches stay valid.
        self.get_object_mut(oid)
            .set_exotic(ExoticObject::PrimitiveWrapper(prim));
        self.sync_object_view(oid);
        if let Some(sid) = prim.as_str_id() {
            let len = from_usize_len(self.get_string(sid).utf16_len());
            let key = PropKey::Str(self.well_known.length);
            let _ = self.object_define_own_property(
                oid,
                key,
                Some(len),
                Some(false),
                None,
                None,
                Some(false),
                Some(false),
            );
        }
        oid
    }

    /// Returns the built-in prototype for wrapper objects of the primitive `prim`, or
    /// `None` if `prim` is not a `Boolean`, `Number`, `String`, `Symbol`, or `BigInt`.
    pub fn primitive_wrapper_proto(&self, prim: JsValue) -> Option<ObjId> {
        if prim.is_string() {
            Some(self.protos.string_proto)
        } else if prim.is_number() {
            Some(self.protos.number_proto)
        } else if prim.is_bool() {
            Some(self.protos.boolean_proto)
        } else if prim.is_symbol() {
            Some(self.protos.symbol_proto)
        } else if prim.is_bigint() {
            Some(self.protos.bigint_proto)
        } else {
            None
        }
    }

    /// Evaluates ECMAScript `ToObject` (ECMA-262 7.1.18).
    ///
    /// Returns `val` unchanged if it is an object, a new wrapper object for a
    /// `Boolean`, `Number`, `String`, `Symbol`, or `BigInt`, and a `TypeError` for
    /// `undefined` and `null`.
    pub fn to_object(&mut self, val: JsValue) -> JsResult<JsValue> {
        if val.is_object_like() {
            return Ok(val);
        }
        match self.primitive_wrapper_proto(val) {
            Some(proto) => Ok(JsValue::from_obj_id(
                self.alloc_primitive_wrapper(val, proto),
            )),
            None => Err(JsError::type_error(
                "Cannot convert undefined or null to object",
            )),
        }
    }

    /// Returns the primitive in the internal data slot of the wrapper object `val`, or
    /// `None` if `val` is not a primitive wrapper object.
    #[inline]
    pub fn primitive_wrapper_value(&self, val: JsValue) -> Option<JsValue> {
        let oid = val.as_obj_id()?;
        let obj = self.get_object(oid);
        if !obj.has_exotic() {
            return None;
        }
        match obj.exotic() {
            Some(ExoticObject::PrimitiveWrapper(prim)) => Some(*prim),
            _ => None,
        }
    }

    /// Returns the primitive of the `Boolean`, `Number`, `String`, or `BigInt` wrapper
    /// object `val`, or `None` for any other value.
    ///
    /// The conversion helpers that cannot run JavaScript code ([`Heap::to_number`],
    /// [`Heap::value_to_string`], [`Heap::abstract_eq`], and the relational
    /// comparisons) use this value in place of `ToPrimitive`. The result is the same
    /// as long as the wrapper's `valueOf` and `toString` methods are the built-in ones.
    #[inline]
    pub fn convertible_wrapper_value(&self, val: JsValue) -> Option<JsValue> {
        self.primitive_wrapper_value(val)
            .filter(|prim| !prim.is_symbol())
    }

    /// Replaces each wrapper object in the operand pair `(a, b)` with its primitive.
    /// Returns `None` if neither operand is such a wrapper.
    #[inline]
    pub(crate) fn unwrap_primitive_wrapper_pair(
        &self,
        a: JsValue,
        b: JsValue,
    ) -> Option<(JsValue, JsValue)> {
        if !a.is_object_like() && !b.is_object_like() {
            return None;
        }
        let ua = self.primitive_wrapper_value(a);
        let ub = self.primitive_wrapper_value(b);
        if ua.is_none() && ub.is_none() {
            return None;
        }
        Some((ua.unwrap_or(a), ub.unwrap_or(b)))
    }

    /// Returns the string and the UTF-16 length of the String exotic object `obj_id`, or
    /// `None` if `obj_id` is not a `String` wrapper.
    #[inline]
    pub fn string_wrapper_data(&self, obj_id: ObjId) -> Option<(StrId, usize)> {
        let obj = self.get_object(obj_id);
        if !obj.has_exotic() {
            return None;
        }
        match obj.exotic() {
            Some(ExoticObject::PrimitiveWrapper(prim)) => {
                let sid = prim.as_str_id()?;
                Some((sid, self.get_string(sid).utf16_len()))
            }
            _ => None,
        }
    }

    /// Returns the string and the index if `key` names a virtual index property of the
    /// String exotic object `obj_id` (an array index below the string length).
    #[inline]
    pub fn string_wrapper_index(&self, obj_id: ObjId, key: PropKey) -> Option<(StrId, usize)> {
        let PropKey::Str(key) = key else {
            return None;
        };
        let (sid, len) = self.string_wrapper_data(obj_id)?;
        let idx = parse_canonical_array_index(self.get_str(key))?;
        (idx < len).then_some((sid, idx))
    }

    /// Returns the value of the virtual index property `key` of the String exotic
    /// object `obj_id`, or `None` if `key` is not such a property.
    pub fn string_wrapper_index_value(&mut self, obj_id: ObjId, key: PropKey) -> Option<JsValue> {
        let (sid, idx) = self.string_wrapper_index(obj_id, key)?;
        Some(self.string_char_at_value(sid, idx))
    }

    /// Returns the attributes of a virtual index property of a String exotic object.
    #[inline]
    pub(crate) const fn string_index_attrs() -> PropAttrs {
        PropAttrs {
            kind: PropKind::Data { writable: false },
            enumerable: true,
            configurable: false,
        }
    }

    /// Returns the own string keys of the String exotic object `obj_id` in the order of
    /// ECMA-262 10.4.3.3: the string indices, the other array indices of `ordinary` in
    /// ascending order, and then the other keys of `ordinary` in creation order.
    pub(crate) fn string_wrapper_own_keys(
        &mut self,
        obj_id: ObjId,
        ordinary: Vec<StrId>,
    ) -> Vec<StrId> {
        let len = self.string_wrapper_data(obj_id).map_or(0, |(_, len)| len);
        let mut out: Vec<StrId> = Vec::with_capacity(len + ordinary.len());
        for i in 0..len {
            out.push(self.intern_index(i));
        }
        let mut indices: Vec<(usize, StrId)> = Vec::new();
        let mut others = Vec::with_capacity(ordinary.len());
        for key in ordinary {
            match parse_canonical_array_index(self.get_str(key)) {
                Some(idx) => indices.push((idx, key)),
                None => others.push(key),
            }
        }
        indices.sort_unstable_by_key(|&(idx, _)| idx);
        out.extend(indices.into_iter().map(|(_, key)| key));
        out.extend(others);
        out
    }

    /// Interns the decimal string of the index `i`.
    fn intern_index(&mut self, i: usize) -> StrId {
        let mut buf = [0u8; 12];
        if let Ok(n) = i32::try_from(i) {
            self.intern(sje_value::format_i32_buf(n, &mut buf))
        } else {
            self.intern(&i.to_string())
        }
    }

    /// Evaluates the `thisNumberValue` abstract operation for the built-in method
    /// `method`.
    pub fn this_number_value(&self, val: JsValue, method: &str) -> JsResult<f64> {
        if let Some(n) = val.as_number() {
            return Ok(n);
        }
        self.primitive_wrapper_value(val)
            .and_then(JsValue::as_number)
            .ok_or_else(|| {
                JsError::type_error(format!("{method} requires that 'this' be a Number"))
            })
    }

    /// Evaluates the `thisBooleanValue` abstract operation for the built-in method
    /// `method`.
    pub fn this_boolean_value(&self, val: JsValue, method: &str) -> JsResult<bool> {
        if let Some(b) = val.as_bool() {
            return Ok(b);
        }
        self.primitive_wrapper_value(val)
            .and_then(JsValue::as_bool)
            .ok_or_else(|| {
                JsError::type_error(format!("{method} requires that 'this' be a Boolean"))
            })
    }

    /// Evaluates the `thisStringValue` abstract operation for the built-in method
    /// `method`.
    pub fn this_string_value(&self, val: JsValue, method: &str) -> JsResult<StrId> {
        if let Some(sid) = val.as_str_id() {
            return Ok(sid);
        }
        self.primitive_wrapper_value(val)
            .and_then(JsValue::as_str_id)
            .ok_or_else(|| {
                JsError::type_error(format!("{method} requires that 'this' be a String"))
            })
    }

    /// Evaluates the `thisSymbolValue` abstract operation for the built-in method
    /// `method`, returning the symbol value.
    pub fn this_symbol_value(&self, val: JsValue, method: &str) -> JsResult<JsValue> {
        if val.is_symbol() {
            return Ok(val);
        }
        self.primitive_wrapper_value(val)
            .filter(|v| v.is_symbol())
            .ok_or_else(|| {
                JsError::type_error(format!("{method} requires that 'this' be a Symbol"))
            })
    }

    /// Evaluates the `thisBigIntValue` abstract operation for the built-in method
    /// `method`, returning the BigInt value.
    pub fn this_bigint_value(&self, val: JsValue, method: &str) -> JsResult<JsValue> {
        if val.is_bigint() {
            return Ok(val);
        }
        self.primitive_wrapper_value(val)
            .filter(|v| v.is_bigint())
            .ok_or_else(|| {
                JsError::type_error(format!("{method} requires that 'this' be a BigInt"))
            })
    }
}

/// Gives the `Boolean`, `Number`, and `String` constructors their `[[Construct]]`
/// behavior, links each prototype back to its constructor, and gives
/// `Boolean.prototype`, `Number.prototype`, and `String.prototype` their internal data
/// slots (`false`, `+0`, and `""`).
///
/// Runs after [`Heap::make_all_props_non_enumerable`], so it defines every property as
/// non-enumerable itself.
pub(crate) fn install_primitive_wrappers(heap: &mut Heap) {
    let construct_key = heap.intern("__construct__");
    let ctor_key = PropKey::Str(heap.well_known.constructor);
    for (name, func, proto) in [
        (
            "Number",
            number_construct as NativeFn,
            heap.protos.number_proto,
        ),
        ("String", string_construct, heap.protos.string_proto),
    ] {
        let name_key = heap.intern(name);
        let Some(ctor) = heap.get_global(name_key).and_then(JsValue::as_obj_id) else {
            continue;
        };
        let nid = heap.register_native_fn(name, 1, func);
        heap.native_fn_mut(nid).is_constructor = true;
        define_hidden(
            heap,
            ctor,
            PropKey::Str(construct_key),
            JsValue::from_native_fn_id(nid),
        );
        define_hidden(heap, proto, ctor_key, JsValue::from_obj_id(ctor));
    }

    let boolean_key = heap.intern("Boolean");
    if let Some(boolean) = heap
        .get_global(boolean_key)
        .and_then(JsValue::as_native_fn_id)
    {
        let construct = heap.register_native_fn("Boolean", 1, boolean_construct);
        heap.native_fn_mut(construct).is_constructor = true;
        heap.native_fn_mut(boolean).construct = Some(construct);
        let extra = match heap.native_fn(boolean).extra_props {
            Some(extra) => extra,
            None => {
                let extra = heap.alloc_object();
                heap.native_fn_mut(boolean).extra_props = Some(extra);
                extra
            }
        };
        let proto = heap.protos.boolean_proto;
        let _ = heap.object_define_own_property(
            extra,
            PropKey::Str(heap.well_known.prototype),
            Some(JsValue::from_obj_id(proto)),
            Some(false),
            None,
            None,
            Some(false),
            Some(false),
        );
        define_hidden(heap, proto, ctor_key, JsValue::from_native_fn_id(boolean));
    }

    for (proto, prim) in [
        (heap.protos.boolean_proto, JsValue::FALSE),
        (heap.protos.number_proto, JsValue::ZERO),
        (
            heap.protos.string_proto,
            JsValue::from_str_id(heap.well_known.empty),
        ),
    ] {
        heap.get_object_mut(proto)
            .set_exotic(ExoticObject::PrimitiveWrapper(prim));
        heap.sync_object_view(proto);
        if prim.is_string() {
            let _ = heap.object_define_own_property(
                proto,
                PropKey::Str(heap.well_known.length),
                Some(JsValue::ZERO),
                Some(false),
                None,
                None,
                Some(false),
                Some(false),
            );
        }
    }
    heap.bump_proto_set_version();
}

/// Defines the writable, non-enumerable, configurable data property `key` on `obj`.
fn define_hidden(heap: &mut Heap, obj: ObjId, key: PropKey, value: JsValue) {
    let _ = heap.object_define_own_property(
        obj,
        key,
        Some(value),
        Some(true),
        None,
        None,
        Some(false),
        Some(true),
    );
}

/// Returns the wrapper object for `prim`, with the prototype taken from `new.target`
/// by the caller of the `[[Construct]]` function.
fn wrap(heap: &mut Heap, prim: JsValue) -> JsResult<JsValue> {
    heap.to_object(prim)
}

/// Evaluates the `ToNumeric` part of `Number(value)` (ECMA-262 21.1.1.1): a BigInt
/// becomes the Number with the same mathematical value.
pub(crate) fn number_ctor_value(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(&value) = args.first() else {
        return Ok(JsValue::ZERO);
    };
    let prim = heap.to_primitive(invoker, value, PrimitiveHint::Number)?;
    if let Some(bid) = prim.as_bigint_id() {
        let n = heap.get_bigint(bid).to_f64().unwrap_or(f64::NAN);
        return Ok(JsValue::from_number(n));
    }
    Ok(JsValue::from_number(heap.to_number_checked(invoker, prim)?))
}

/// `new Number(value)`.
fn number_construct(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = number_ctor_value(heap, invoker, args)?;
    wrap(heap, n)
}

/// `new String(value)`.
fn string_construct(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = match args.first() {
        Some(&value) => heap.to_string_checked(invoker, value)?,
        None => heap.well_known.empty,
    };
    wrap(heap, JsValue::from_str_id(s))
}

/// `new Boolean(value)`.
fn boolean_construct(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let b = heap.to_boolean(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    wrap(heap, JsValue::from_bool(b))
}
