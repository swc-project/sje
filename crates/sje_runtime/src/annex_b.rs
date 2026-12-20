//! ECMA-262 Annex B.2 additional built-in properties:
//! - Global `escape` / `unescape`
//! - `String.prototype.substr`, the HTML methods (`anchor` .. `sup`), and
//!   `trimLeft` / `trimRight` (the same function objects as `trimStart` / `trimEnd`)
//! - `Date.prototype.getYear` / `setYear` / `toGMTString` (the same function object as `toUTCString`)
//! - `Object.prototype.__proto__`, `__defineGetter__`, `__defineSetter__`,
//!   `__lookupGetter__`, `__lookupSetter__`
//! - `RegExp.prototype.compile` and the legacy static properties of `RegExp`
//!   (`RegExp.$1`-`$9`, `input`, `lastMatch`, `lastParen`, `leftContext`,
//!   `rightContext`, and their aliases) from the RegExp Legacy Features proposal
//!
//! Prototype methods are non-enumerable, as the specification requires.

use std::sync::Arc;

use sje_value::{JsValue, ObjId, StrId};

use crate::{
    builtins_ext::{decompose_ms, local_time, make_date_ms, require_date, utc_from_local},
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, NativeFn, PropKey, PropKind},
    regexp::{CompiledRegExp, LegacyStatic},
};

/// Installs the Annex B.2 built-ins onto `heap`.
///
/// Runs after the standard built-ins, because some Annex B properties are
/// aliases of standard methods.
#[cold]
pub fn install_annex_b_builtins(heap: &mut Heap) {
    install_global_functions(heap);
    install_string_methods(heap);
    install_date_methods(heap);
    install_object_methods(heap);
    install_regexp_methods(heap);
}

/// Defines `obj[name] = value` as a writable, non-enumerable, configurable data property.
fn define_hidden_value(heap: &mut Heap, obj: ObjId, name: &str, value: JsValue) {
    let key = PropKey::Str(heap.intern(name));
    heap.object_define_own_property(
        obj,
        key,
        Some(value),
        Some(true),
        None,
        None,
        Some(false),
        Some(true),
    )
    .expect("built-in prototype accepts new properties");
}

/// Registers a native method and defines it as a non-enumerable property of `obj`.
fn define_hidden_method(heap: &mut Heap, obj: ObjId, name: &str, arity: u16, func: NativeFn) {
    let id = heap.register_native_fn(name, arity, func);
    define_hidden_value(heap, obj, name, JsValue::from_native_fn_id(id));
}

fn require_object_coercible(this_val: JsValue, method: &str) -> JsResult<()> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(format!(
            "{method} called on null or undefined"
        )));
    }
    Ok(())
}

/// ECMAScript `ToIntegerOrInfinity` applied to an already converted number.
fn integer_or_infinity(n: f64) -> f64 {
    if n.is_nan() { 0.0 } else { n.trunc() }
}

// ============================================================================
// B.2.1 escape / unescape
// ============================================================================

fn install_global_functions(heap: &mut Heap) {
    let globals: &[(&str, u16, NativeFn)] = &[
        ("escape", 1, global_escape),
        ("unescape", 1, global_unescape),
    ];
    for &(name, arity, func) in globals {
        let id = heap.register_native_fn(name, arity, func);
        heap.set_global(name, JsValue::from_native_fn_id(id));
    }
}

/// Encodes every UTF-16 code unit outside `A-Z a-z 0-9 @ * _ + - . /` as `%XX` or `%uXXXX`.
fn escape_str(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for unit in s.encode_utf16() {
        if unit < 0x80 && (unit as u8 as char).is_ascii_alphanumeric()
            || matches!(unit, 0x40 | 0x2A | 0x5F | 0x2B | 0x2D | 0x2E | 0x2F)
        {
            out.push(unit as u8 as char);
        } else if unit < 0x100 {
            out.push('%');
            out.push(HEX[usize::from(unit >> 4)] as char);
            out.push(HEX[usize::from(unit & 0xF)] as char);
        } else {
            out.push_str("%u");
            for shift in [12, 8, 4, 0] {
                out.push(HEX[usize::from((unit >> shift) & 0xF)] as char);
            }
        }
    }
    out
}

/// Decodes `%XX` and `%uXXXX` escapes; any other text, including malformed escapes, is kept.
fn unescape_str(s: &str) -> String {
    if !s.contains('%') {
        return s.to_owned();
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    let hex = |range: &[u16]| -> Option<u16> {
        range.iter().try_fold(0u16, |acc, &u| {
            let digit = char::from_u32(u32::from(u))?.to_digit(16)?;
            Some((acc << 4) | digit as u16)
        })
    };
    let mut out = Vec::with_capacity(units.len());
    let mut k = 0;
    while k < units.len() {
        let mut unit = units[k];
        if unit == u16::from(b'%') {
            if units.get(k + 1) == Some(&u16::from(b'u'))
                && let Some(code) = units.get(k + 2..k + 6).and_then(hex)
            {
                unit = code;
                k += 5;
            } else if let Some(code) = units.get(k + 1..k + 3).and_then(hex) {
                unit = code;
                k += 2;
            }
        }
        out.push(unit);
        k += 1;
    }
    String::from_utf16_lossy(&out)
}

fn global_escape(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let out = escape_str(h.get_str(sid));
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}

fn global_unescape(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let out = unescape_str(h.get_str(sid));
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}

// ============================================================================
// B.2.2 String.prototype methods
// ============================================================================

fn install_string_methods(heap: &mut Heap) {
    let proto = heap.protos.string_proto;

    let substr_id = heap.register_native_fn("substr", 2, string_substr);
    define_hidden_value(heap, proto, "substr", JsValue::from_native_fn_id(substr_id));
    let k_substr = heap.intern("substr");
    heap.string_methods.insert(k_substr, substr_id);

    // `trimLeft` and `trimRight` are the same function objects as `trimStart` and `trimEnd`.
    for (alias, target) in [("trimLeft", "trimStart"), ("trimRight", "trimEnd")] {
        let k_target = heap.intern(target);
        let id = *heap
            .string_methods
            .get(&k_target)
            .expect("String.prototype trim methods are installed");
        define_hidden_value(heap, proto, alias, JsValue::from_native_fn_id(id));
        let k_alias = heap.intern(alias);
        heap.string_methods.insert(k_alias, id);
    }

    let html: &[(&str, u16, NativeFn)] = &[
        ("anchor", 1, string_anchor),
        ("big", 0, string_big),
        ("blink", 0, string_blink),
        ("bold", 0, string_bold),
        ("fixed", 0, string_fixed),
        ("fontcolor", 1, string_fontcolor),
        ("fontsize", 1, string_fontsize),
        ("italics", 0, string_italics),
        ("link", 1, string_link),
        ("small", 0, string_small),
        ("strike", 0, string_strike),
        ("sub", 0, string_sub),
        ("sup", 0, string_sup),
    ];
    for &(name, arity, func) in html {
        define_hidden_method(heap, proto, name, arity, func);
    }
}

/// `String.prototype.substr(start, length)` on UTF-16 code units (B.2.2.1).
fn string_substr(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    require_object_coercible(t, "String.prototype.substr")?;
    let sid = h.to_string_checked(inv, t)?;
    let mark = h.push_gc_root(JsValue::from_str_id(sid));
    let res = (|| -> JsResult<(f64, Option<f64>)> {
        let start = h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
        let length = match a.get(1).copied() {
            Some(v) if !v.is_undefined() => Some(h.to_number_checked(inv, v)?),
            _ => None,
        };
        Ok((start, length))
    })();
    h.truncate_gc_roots(mark);
    let (start, length) = res?;

    let js = h.get_string(sid);
    let is_ascii = js.is_ascii();
    let size = js.utf16_len() as f64;
    let start = integer_or_infinity(start);
    let start = if start < 0.0 {
        (size + start).max(0.0)
    } else {
        start.min(size)
    };
    let length = length.map_or(size, integer_or_infinity).clamp(0.0, size);
    let end = (start + length).min(size);
    if start >= end {
        return Ok(JsValue::from_str_id(h.well_known.empty));
    }
    let (start, end) = (start as usize, end as usize);
    let s = h.get_str(sid);
    let out = if is_ascii {
        s[start..end].to_owned()
    } else {
        let units: Vec<u16> = s.encode_utf16().skip(start).take(end - start).collect();
        String::from_utf16_lossy(&units)
    };
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}

/// `CreateHTML(string, tag, attribute, value)` (B.2.2.2.1).
fn create_html(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    this_val: JsValue,
    method: &str,
    tag: &str,
    attribute: Option<(&str, JsValue)>,
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(format!(
            "String.prototype.{method} called on null or undefined"
        )));
    }
    let sid = h.to_string_checked(inv, this_val)?;
    let mut out = String::new();
    out.push('<');
    out.push_str(tag);
    if let Some((name, value)) = attribute {
        let mark = h.push_gc_root(JsValue::from_str_id(sid));
        let value_res = h.to_string_checked(inv, value);
        h.truncate_gc_roots(mark);
        let value_sid = value_res?;
        out.push(' ');
        out.push_str(name);
        out.push_str("=\"");
        out.push_str(&h.get_str(value_sid).replace('"', "&quot;"));
        out.push('"');
    }
    out.push('>');
    out.push_str(h.get_str(sid));
    out.push_str("</");
    out.push_str(tag);
    out.push('>');
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}

macro_rules! html_methods {
    ($($func:ident => $method:literal, $tag:literal $(, $attr:literal)?;)*) => {
        $(
            fn $func(
                h: &mut Heap,
                inv: &mut dyn JsInvoker,
                t: JsValue,
                _a: &[JsValue],
            ) -> JsResult<JsValue> {
                #[allow(unused_mut, unused_assignments)]
                let mut attribute = None;
                $(attribute = Some(($attr, _a.first().copied().unwrap_or(JsValue::UNDEFINED)));)?
                create_html(h, inv, t, $method, $tag, attribute)
            }
        )*
    };
}

html_methods! {
    string_anchor => "anchor", "a", "name";
    string_big => "big", "big";
    string_blink => "blink", "blink";
    string_bold => "bold", "b";
    string_fixed => "fixed", "tt";
    string_fontcolor => "fontcolor", "font", "color";
    string_fontsize => "fontsize", "font", "size";
    string_italics => "italics", "i";
    string_link => "link", "a", "href";
    string_small => "small", "small";
    string_strike => "strike", "strike";
    string_sub => "sub", "sub";
    string_sup => "sup", "sup";
}

// ============================================================================
// B.2.3 Date.prototype methods
// ============================================================================

fn install_date_methods(heap: &mut Heap) {
    let proto = heap.protos.date_proto;
    define_hidden_method(heap, proto, "getYear", 0, date_get_year);
    define_hidden_method(heap, proto, "setYear", 1, date_set_year);
    // `toGMTString` is the same function object as `toUTCString`.
    let k_utc = heap.intern("toUTCString");
    let to_utc_string = heap.get_object_prop(proto, k_utc);
    define_hidden_value(heap, proto, "toGMTString", to_utc_string);
}

/// `Date.prototype.getYear()`: the full year minus 1900 (B.2.3.1).
fn date_get_year(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(local_time(ms)).map_or(f64::NAN, |c| c.0 as f64 - 1900.0),
    ))
}

/// `Date.prototype.setYear(year)`: years 0 to 99 mean 1900 to 1999 (B.2.3.2).
fn date_set_year(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    // The time value is read before `ToNumber(year)`, which can run user code.
    let (oid, time) = require_date(h, t)?;
    let year = h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let next = if year.is_nan() {
        f64::NAN
    } else {
        let year = year.trunc();
        let full_year = if (0.0..=99.0).contains(&year) {
            1900.0 + year
        } else {
            year
        };
        let time = if time.is_nan() { 0.0 } else { local_time(time) };
        let (_, month, day, _, hour, min, sec, msec) =
            decompose_ms(time).expect("finite time value");
        // Years this far out are outside the time value range; avoid overflow in the calendar math.
        if full_year.abs() > 1_000_000.0 {
            f64::NAN
        } else {
            utc_from_local(make_date_ms(
                full_year,
                f64::from(month),
                f64::from(day),
                f64::from(hour),
                f64::from(min),
                f64::from(sec),
                f64::from(msec),
            ))
        }
    };
    if let Some(ExoticObject::Date(slot)) = h.get_object_mut(oid).exotic_mut() {
        *slot = next;
    }
    Ok(JsValue::from_number(next))
}

// ============================================================================
// B.2.4 Object.prototype properties
// ============================================================================

fn install_object_methods(heap: &mut Heap) {
    let proto = heap.protos.object_proto;
    let getter = heap.register_native_fn("get __proto__", 0, object_proto_get_proto);
    let setter = heap.register_native_fn("set __proto__", 1, object_proto_set_proto);
    let k_proto = heap.intern("__proto__");
    heap.object_define_own_property(
        proto,
        PropKey::Str(k_proto),
        None,
        None,
        Some(JsValue::from_native_fn_id(getter)),
        Some(JsValue::from_native_fn_id(setter)),
        Some(false),
        Some(true),
    )
    .expect("Object.prototype accepts new properties");

    let methods: &[(&str, u16, NativeFn)] = &[
        ("__defineGetter__", 2, object_proto_define_getter),
        ("__defineSetter__", 2, object_proto_define_setter),
        ("__lookupGetter__", 1, object_proto_lookup_getter),
        ("__lookupSetter__", 1, object_proto_lookup_setter),
    ];
    for &(name, arity, func) in methods {
        define_hidden_method(heap, proto, name, arity, func);
    }
}

/// `get Object.prototype.__proto__` (B.2.4.1.1).
fn object_proto_get_proto(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    require_object_coercible(t, "Object.prototype.__proto__ getter")?;
    crate::builtins::object_get_prototype_of(h, inv, JsValue::UNDEFINED, &[t])
}

/// `set Object.prototype.__proto__` (B.2.4.1.2).
fn object_proto_set_proto(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    require_object_coercible(t, "Object.prototype.__proto__ setter")?;
    let proto = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !proto.is_null() && !proto.is_object_like() {
        return Ok(JsValue::UNDEFINED);
    }
    // Primitives have no [[SetPrototypeOf]] to run. Arrays and the other
    // non-ordinary value kinds keep their built-in prototype, as with
    // `Object.setPrototypeOf`.
    if t.as_obj_id().is_none() && !t.is_callable() {
        return Ok(JsValue::UNDEFINED);
    }
    if !h.set_prototype_of_val(inv, t, proto)? {
        return Err(JsError::type_error(
            "Object.prototype.__proto__ setter could not set the prototype",
        ));
    }
    Ok(JsValue::UNDEFINED)
}

fn object_proto_define_getter(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    define_legacy_accessor(h, inv, t, a, false)
}

fn object_proto_define_setter(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    define_legacy_accessor(h, inv, t, a, true)
}

/// `Object.prototype.__defineGetter__` / `__defineSetter__` (B.2.4.2, B.2.4.3).
fn define_legacy_accessor(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    is_setter: bool,
) -> JsResult<JsValue> {
    let method = if is_setter {
        "Object.prototype.__defineSetter__"
    } else {
        "Object.prototype.__defineGetter__"
    };
    require_object_coercible(this_val, method)?;
    let key_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let func = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !h.is_callable_val(func) {
        return Err(JsError::type_error(format!(
            "{method}: the accessor is not a function"
        )));
    }
    let mark = h.push_gc_roots(&[this_val, func]);
    let res = (|| -> JsResult<()> {
        let key = h.to_prop_key_invoker(inv, key_val)?;
        if !this_val.is_object_like() {
            // ToObject(primitive) creates a new wrapper; defining on it has no visible effect.
            return Ok(());
        }
        // DefinePropertyOrThrow through the generic descriptor path, so arrays, functions and
        // proxies get the same behavior as ordinary objects.
        let desc = h.alloc_object();
        let mark = h.push_gc_root(JsValue::from_obj_id(desc));
        let k_acc = h.intern(if is_setter { "set" } else { "get" });
        let k_enum = h.intern("enumerable");
        let k_conf = h.intern("configurable");
        h.set_object_prop(desc, k_acc, func);
        h.set_object_prop(desc, k_enum, JsValue::TRUE);
        h.set_object_prop(desc, k_conf, JsValue::TRUE);
        let ok = h.define_property_from_desc(inv, this_val, key, JsValue::from_obj_id(desc));
        h.truncate_gc_roots(mark);
        if !ok? {
            return Err(JsError::type_error(format!(
                "{method}: cannot define property"
            )));
        }
        Ok(())
    })();
    h.truncate_gc_roots(mark);
    res?;
    Ok(JsValue::UNDEFINED)
}

fn object_proto_lookup_getter(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    lookup_legacy_accessor(h, inv, t, a, false)
}

fn object_proto_lookup_setter(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    lookup_legacy_accessor(h, inv, t, a, true)
}

/// `Object.prototype.__lookupGetter__` / `__lookupSetter__` (B.2.4.4, B.2.4.5).
fn lookup_legacy_accessor(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    is_setter: bool,
) -> JsResult<JsValue> {
    require_object_coercible(
        this_val,
        if is_setter {
            "Object.prototype.__lookupSetter__"
        } else {
            "Object.prototype.__lookupGetter__"
        },
    )?;
    let mark = h.push_gc_root(this_val);
    let res = (|| -> JsResult<JsValue> {
        let key =
            h.to_prop_key_invoker(inv, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
        // ToObject(primitive): the wrapper has only data properties of its own.
        let mut cur = if this_val.is_object_like() {
            this_val
        } else {
            crate::builtins::object_get_prototype_of(h, inv, JsValue::UNDEFINED, &[this_val])?
        };
        while !cur.is_null() {
            h.push_gc_root(cur);
            if let Some(oid) = cur.as_obj_id()
                && !h.is_proxy_obj(oid)
            {
                if let Some(attrs) = h.get_own_prop_attrs(oid, key) {
                    return Ok(match attrs.kind {
                        PropKind::Accessor { get, set } => {
                            if is_setter {
                                set
                            } else {
                                get
                            }
                        }
                        PropKind::Data { .. } => JsValue::UNDEFINED,
                    });
                }
            } else {
                let desc = h.get_own_property_descriptor_val(inv, cur, key)?;
                if let Some(desc_oid) = desc.as_obj_id() {
                    let k_get = h.intern("get");
                    let k_set = h.intern("set");
                    let is_accessor = h.has_own_object_prop(desc_oid, k_get)
                        || h.has_own_object_prop(desc_oid, k_set);
                    if !is_accessor {
                        return Ok(JsValue::UNDEFINED);
                    }
                    let k = if is_setter { k_set } else { k_get };
                    return Ok(h.get_object_prop(desc_oid, k));
                }
            }
            cur = h.get_prototype_of_val(inv, cur)?;
        }
        Ok(JsValue::UNDEFINED)
    })();
    h.truncate_gc_roots(mark);
    res
}

// ============================================================================
// B.2.5 RegExp.prototype.compile and the RegExp legacy static properties
// ============================================================================

fn install_regexp_methods(heap: &mut Heap) {
    let proto = heap.protos.regexp_proto;
    define_hidden_method(heap, proto, "compile", 2, regexp_compile);

    let Some(ctor) = heap
        .regexp_pristine_constructor()
        .and_then(|v| v.as_obj_id())
    else {
        return;
    };
    for name in ["input", "$_"] {
        define_regexp_static(heap, ctor, name, regexp_get_input, Some(regexp_set_input));
    }
    let getters: &[(&str, &str, NativeFn)] = &[
        ("lastMatch", "$&", regexp_get_last_match),
        ("lastParen", "$+", regexp_get_last_paren),
        ("leftContext", "$`", regexp_get_left_context),
        ("rightContext", "$'", regexp_get_right_context),
    ];
    for &(name, alias, getter) in getters {
        define_regexp_static(heap, ctor, name, getter, None);
        define_regexp_static(heap, ctor, alias, getter, None);
    }
    let parens: [NativeFn; 9] = [
        regexp_get_paren::<1>,
        regexp_get_paren::<2>,
        regexp_get_paren::<3>,
        regexp_get_paren::<4>,
        regexp_get_paren::<5>,
        regexp_get_paren::<6>,
        regexp_get_paren::<7>,
        regexp_get_paren::<8>,
        regexp_get_paren::<9>,
    ];
    for (i, getter) in parens.into_iter().enumerate() {
        define_regexp_static(heap, ctor, &format!("${}", i + 1), getter, None);
    }
}

/// Defines the non-enumerable, configurable accessor property `RegExp[name]`.
fn define_regexp_static(
    heap: &mut Heap,
    ctor: ObjId,
    name: &str,
    getter: NativeFn,
    setter: Option<NativeFn>,
) {
    let get_id = heap.register_native_fn(&format!("get {name}"), 0, getter);
    let set = setter.map_or(JsValue::UNDEFINED, |setter| {
        JsValue::from_native_fn_id(heap.register_native_fn(&format!("set {name}"), 1, setter))
    });
    let key = PropKey::Str(heap.intern(name));
    heap.object_define_own_property(
        ctor,
        key,
        None,
        None,
        Some(JsValue::from_native_fn_id(get_id)),
        Some(set),
        Some(false),
        Some(true),
    )
    .expect("RegExp accepts new properties");
}

/// `get RegExp.input` and `get RegExp.$_`.
fn regexp_get_input(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    h.regexp_legacy_input(t)
}

/// `set RegExp.input` and `set RegExp.$_`.
fn regexp_set_input(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let val = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    h.set_regexp_legacy_input(inv, t, val)?;
    Ok(JsValue::UNDEFINED)
}

/// `get RegExp.lastMatch` and `get RegExp.$&`.
fn regexp_get_last_match(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    h.regexp_legacy_match_part(t, LegacyStatic::LastMatch)
}

/// `get RegExp.lastParen` and `get RegExp.$+`.
fn regexp_get_last_paren(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    h.regexp_legacy_match_part(t, LegacyStatic::LastParen)
}

/// `get RegExp.leftContext` and ``get RegExp.$` ``.
fn regexp_get_left_context(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    h.regexp_legacy_match_part(t, LegacyStatic::LeftContext)
}

/// `get RegExp.rightContext` and `get RegExp.$'`.
fn regexp_get_right_context(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    h.regexp_legacy_match_part(t, LegacyStatic::RightContext)
}

/// `get RegExp.$1` to `get RegExp.$9`.
fn regexp_get_paren<const N: usize>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    h.regexp_legacy_match_part(t, LegacyStatic::Paren(N))
}

/// `RegExp.prototype.compile(pattern, flags)` (B.2.5.1).
fn regexp_compile(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (Some(oid), Some(legacy_features)) = (t.as_obj_id(), h.regexp_legacy_features(t)) else {
        return Err(JsError::type_error(
            "RegExp.prototype.compile called on incompatible receiver",
        ));
    };
    if !legacy_features {
        return Err(JsError::type_error(
            "RegExp.prototype.compile called on a RegExp subclass instance",
        ));
    }
    let pattern = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let flags = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let compiled = if let Some(source) = h.as_regexp(pattern) {
        if !flags.is_undefined() {
            return Err(JsError::type_error(
                "Cannot supply flags when constructing one RegExp from another",
            ));
        }
        source
    } else {
        let mark = h.push_gc_roots(&[t, pattern, flags]);
        let res = (|| -> JsResult<(String, String)> {
            let p = to_string_or_empty(h, inv, pattern)?;
            let f = to_string_or_empty(h, inv, flags)?;
            Ok((p, f))
        })();
        h.truncate_gc_roots(mark);
        let (p, f) = res?;
        Arc::new(CompiledRegExp::compile(&p, &f)?)
    };
    reinitialize_regexp(h, oid, compiled);

    // Set(O, "lastIndex", 0, true) throws when `lastIndex` is not writable.
    let k_last = h.intern("lastIndex");
    if let Some(attrs) = h.get_own_prop_attrs(oid, PropKey::Str(k_last))
        && attrs.kind == (PropKind::Data { writable: false })
    {
        return Err(JsError::type_error(
            "Cannot assign to read only property 'lastIndex' of RegExp",
        ));
    }
    h.set_object_prop(oid, k_last, JsValue::from_i32(0));
    Ok(t)
}

fn to_string_or_empty(h: &mut Heap, inv: &mut dyn JsInvoker, val: JsValue) -> JsResult<String> {
    if val.is_undefined() {
        return Ok(String::new());
    }
    let sid: StrId = h.to_string_checked(inv, val)?;
    Ok(h.get_str(sid).to_owned())
}

/// Replaces the matcher of RegExp `oid`. The source and flag accessors on
/// `RegExp.prototype` read it.
fn reinitialize_regexp(h: &mut Heap, oid: ObjId, compiled: Arc<CompiledRegExp>) {
    if let Some(ExoticObject::RegExp(state)) = h.get_object_mut(oid).exotic_mut() {
        state.compiled = compiled;
    }
}
