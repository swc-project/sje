//! ECMAScript abstract and runtime value operations on `Heap`.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive as NumToPrimitive, Zero};
use sje_value::{JsValue, ObjId, StrId, format_js_i32, format_js_number, to_int32, to_uint32};

use crate::{
    binary::{TypedArrayKind, f16_bits_to_f64},
    error::{JsError, JsResult},
    exotic::{ExoticObject, PromiseStatus},
    heap::{FnNameSlot, Heap, JsInvoker, MAX_STRING_BYTES, NoopInvoker, PropKey, PropKind},
    shape::ShapeIc,
};

/// Formats the function value named `name` the way `console.log` shows it.
fn console_function_text(name: &str) -> String {
    if name.is_empty() {
        "[Function (anonymous)]".to_owned()
    } else {
        format!("[Function: {name}]")
    }
}

/// Joins the `name` and `message` of an error as `name: message`.
fn join_error_header(name: String, msg: String) -> String {
    if name.is_empty() {
        return msg;
    }
    if msg.is_empty() {
        return name;
    }
    format!("{name}: {msg}")
}

/// Quotes and escapes the UTF-16 `units` of a string the way Node.js prints a nested string.
///
/// The quotes are the first of `'`, `"`, and `` ` `` that needs no escape in the string, or
/// `'` with escapes when the string needs an escape for each of them.
fn console_quoted(units: &[u16]) -> String {
    let has = |c: char| units.contains(&(c as u16));
    let quote = if !has('\'') {
        '\''
    } else if !has('"') {
        '"'
    } else if !has('`') && !units.windows(2).any(|pair| pair == [0x24, 0x7b]) {
        '`'
    } else {
        '\''
    };
    let mut out = String::with_capacity(units.len() + 2);
    out.push(quote);
    for unit in char::decode_utf16(units.iter().copied()) {
        match unit {
            Ok('\n') => out.push_str("\\n"),
            Ok('\r') => out.push_str("\\r"),
            Ok('\t') => out.push_str("\\t"),
            Ok('\u{8}') => out.push_str("\\b"),
            Ok('\u{c}') => out.push_str("\\f"),
            Ok('\\') => out.push_str("\\\\"),
            Ok('\'') if quote == '\'' => out.push_str("\\'"),
            Ok(c) if c.is_control() => out.push_str(&format!("\\x{:02X}", c as u32)),
            Ok(c) => out.push(c),
            Err(lone) => out.push_str(&format!("\\u{:x}", lone.unpaired_surrogate())),
        }
    }
    out.push(quote);
    out
}

/// Returns whether the console shows the property key `key` without quotes, as Node.js does.
fn is_console_plain_key(key: &str) -> bool {
    key.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The number of typed array elements or buffer bytes that the console shows, as in Node.js.
const CONSOLE_BINARY_ITEMS: usize = 100;

/// Returns `... 2 more items` for the `hidden` items that the console leaves out, if any.
fn console_more_items(hidden: usize, unit: &str) -> Option<String> {
    let plural = if hidden == 1 { "" } else { "s" };
    (hidden > 0).then(|| format!("... {hidden} more {unit}{plural}"))
}

/// Joins `items` as `prefix { a, b }`, or `prefix {}` when there are none.
fn console_braced(prefix: &str, items: &[String]) -> String {
    let prefix = if prefix.is_empty() {
        String::new()
    } else {
        format!("{prefix} ")
    };
    if items.is_empty() {
        format!("{prefix}{{}}")
    } else {
        format!("{prefix}{{ {} }}", items.join(", "))
    }
}

/// Boxes a non-negative length or index without an `f64` round-trip when it
/// fits in an inline `i32`.
#[inline(always)]
pub fn from_usize_len(len: usize) -> JsValue {
    if len <= i32::MAX as usize {
        JsValue::from_i32(len as i32)
    } else {
        JsValue::from_f64(len as f64)
    }
}

/// Hint passed to ECMAScript `ToPrimitive` (`Symbol.toPrimitive`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveHint {
    Default,
    Number,
    String,
}

impl PrimitiveHint {
    #[inline(always)]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Number => "number",
            Self::String => "string",
        }
    }
}

/// Concatenates two string slices into a newly allocated `String` with a single
/// allocation and no intermediate capacity checks.
#[inline]
fn concat_two_strs(a: &str, b: &str) -> String {
    let a_len = a.len();
    let b_len = b.len();
    let total = a_len + b_len;
    let mut out = String::with_capacity(total);
    // SAFETY: `a` and `b` are valid UTF-8 and `out` has capacity >= `total`.
    unsafe {
        let vec = out.as_mut_vec();
        let ptr = vec.as_mut_ptr();
        core::ptr::copy_nonoverlapping(a.as_ptr(), ptr, a_len);
        core::ptr::copy_nonoverlapping(b.as_ptr(), ptr.add(a_len), b_len);
        vec.set_len(total);
    }
    out
}

impl Heap {
    /// Evaluates ECMAScript `ToBoolean`.
    #[inline(always)]
    pub fn to_boolean(&self, val: JsValue) -> bool {
        if let Some(b) = val.to_boolean_fast() {
            return b;
        }
        if let Some(sid) = val.as_str_id() {
            return !self.get_str(sid).is_empty();
        }
        if let Some(bid) = val.as_bigint_id() {
            return !self.get_bigint(bid).is_zero();
        }
        true
    }

    /// Evaluates ECMAScript `ToPrimitive` (ECMA-262 §7.1.1).
    pub fn to_primitive(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
        hint: PrimitiveHint,
    ) -> JsResult<JsValue> {
        if !val.is_object_like() {
            return Ok(val);
        }
        let sym = self.well_known_symbols.to_primitive;
        let exotic_fn = self.get_prop_key_invoker(invoker, val, PropKey::Sym(sym))?;
        if !exotic_fn.is_nullish() {
            if !self.is_callable_val(exotic_fn) {
                return Err(JsError::type_error("@@toPrimitive is not a function"));
            }
            let hint_str = JsValue::from_str_id(self.intern(hint.as_str()));
            let res = invoker.invoke(self, exotic_fn, val, &[hint_str])?;
            if res.is_object_like() {
                return Err(JsError::type_error(
                    "Cannot convert object to primitive value",
                ));
            }
            return Ok(res);
        }
        self.ordinary_to_primitive(invoker, val, hint)
    }

    /// Evaluates ECMAScript `OrdinaryToPrimitive` (ECMA-262 §7.1.1.1) on the
    /// object `val`. The `default` hint calls the methods in the order of the
    /// `number` hint.
    pub(crate) fn ordinary_to_primitive(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
        hint: PrimitiveHint,
    ) -> JsResult<JsValue> {
        let order = match hint {
            PrimitiveHint::String => [self.well_known.to_string, self.well_known.value_of],
            PrimitiveHint::Default | PrimitiveHint::Number => {
                [self.well_known.value_of, self.well_known.to_string]
            }
        };
        for key in order {
            let method = self.get_prop_key_invoker(invoker, val, PropKey::Str(key))?;
            if self.is_callable_val(method) {
                let res = invoker.invoke(self, method, val, &[])?;
                if !res.is_object_like() {
                    return Ok(res);
                }
            }
        }
        Err(JsError::type_error(
            "Cannot convert object to primitive value",
        ))
    }

    /// Evaluates ECMAScript `ToString` with `ToPrimitive(String)` and `Symbol` TypeError check.
    pub fn to_string_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> JsResult<StrId> {
        if let Some(sid) = val.as_str_id() {
            return Ok(sid);
        }
        if val.is_symbol() {
            return Err(JsError::type_error(
                "Cannot convert a Symbol value to a string",
            ));
        }
        if val.is_object_like() {
            let prim = self.to_primitive(invoker, val, PrimitiveHint::String)?;
            return self.to_string_checked(invoker, prim);
        }
        Ok(self.to_js_string(val))
    }

    /// Evaluates ECMAScript `ToNumber` (throws `TypeError` for `BigInt` and `Symbol`).
    pub fn to_number_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> JsResult<f64> {
        if let Some(n) = val.to_number_fast() {
            return Ok(n);
        }
        if val.is_bigint() {
            return Err(JsError::type_error(
                "Cannot convert a BigInt value to a number",
            ));
        }
        if val.is_symbol() {
            return Err(JsError::type_error(
                "Cannot convert a Symbol value to a number",
            ));
        }
        if let Some(sid) = val.as_str_id() {
            return Ok(parse_js_number_str(self.get_str(sid)));
        }
        if val.is_object_like() {
            let prim = self.to_primitive(invoker, val, PrimitiveHint::Number)?;
            return self.to_number_checked(invoker, prim);
        }
        Ok(f64::NAN)
    }

    /// Evaluates ECMAScript `ToNumeric`: returns a BigInt unchanged and converts any
    /// other value to a Number.
    pub fn to_numeric(&mut self, invoker: &mut dyn JsInvoker, val: JsValue) -> JsResult<JsValue> {
        if val.is_number() || val.is_bigint() {
            return Ok(val);
        }
        let prim = if val.is_object_like() {
            self.to_primitive(invoker, val, PrimitiveHint::Number)?
        } else {
            val
        };
        if prim.is_bigint() {
            return Ok(prim);
        }
        Ok(JsValue::from_number(self.to_number_checked(invoker, prim)?))
    }

    /// Converts a `JsValue` into a `PropKey` (`Sym` for symbols, interned `Str` otherwise).
    #[inline]
    pub fn to_prop_key(&mut self, val: JsValue) -> PropKey {
        if let Some(sym) = val.as_sym_id() {
            PropKey::Sym(sym)
        } else {
            PropKey::Str(self.to_property_key(val))
        }
    }

    /// Evaluates ECMAScript `ToPropertyKey` with `ToPrimitive` coercion for objects.
    pub fn to_prop_key_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> JsResult<PropKey> {
        let key = if val.is_object_like() {
            self.to_primitive(invoker, val, PrimitiveHint::String)?
        } else {
            val
        };
        if let Some(sym) = key.as_sym_id() {
            Ok(PropKey::Sym(sym))
        } else {
            Ok(PropKey::Str(self.to_property_key(key)))
        }
    }

    /// Evaluates ECMAScript `ToNumber`.
    #[inline]
    pub fn to_number(&self, val: JsValue) -> f64 {
        if let Some(n) = val.to_number_fast() {
            return n;
        }
        if let Some(sid) = val.as_str_id() {
            return parse_js_number_str(self.get_str(sid));
        }
        if let Some(prim) = self.convertible_wrapper_value(val) {
            return self.to_number(prim);
        }
        if let Some(aid) = val.as_arr_id() {
            let elems = &self.get_array(aid).elements;
            if elems.is_empty() {
                return 0.0;
            }
            if elems.len() == 1 {
                let first = elems[0];
                // A hole joins to the empty string, like `null` and `undefined`.
                if first.is_nullish() || first.is_empty() {
                    return 0.0;
                }
                return self.to_number(first);
            }
            return f64::NAN;
        }
        f64::NAN
    }

    /// Evaluates ECMAScript `ToInt32`.
    #[inline(always)]
    pub fn to_int32_val(&self, val: JsValue) -> i32 {
        if let Some(i) = val.as_i32() {
            return i;
        }
        to_int32(self.to_number(val))
    }

    /// Evaluates ECMAScript `ToUint32`.
    #[inline(always)]
    pub fn to_uint32_val(&self, val: JsValue) -> u32 {
        if let Some(i) = val.as_i32() {
            return i as u32;
        }
        to_uint32(self.to_number(val))
    }

    /// Formats a `JsValue` into an owned Rust `String` without invoking JS callbacks.
    ///
    /// Protects recursive array and object-backed error formatting against cycles and
    /// excessive nesting depth so diagnostic formatting cannot overflow the host stack.
    pub fn value_to_string(&self, val: JsValue) -> String {
        let mut visited = smallvec::SmallVec::<[u64; 8]>::new();
        self.value_to_string_inner(val, &mut visited, 0)
    }

    fn value_to_string_inner(
        &self,
        val: JsValue,
        visited: &mut smallvec::SmallVec<[u64; 8]>,
        depth: usize,
    ) -> String {
        const MAX_DEPTH: usize = 32;

        if let Some(sid) = val.as_str_id() {
            return self.get_str(sid).to_owned();
        }
        if let Some(i) = val.as_i32() {
            return format_js_i32(i);
        }
        if let Some(n) = val.as_f64_only() {
            return format_js_number(n);
        }
        if val.is_undefined() || val.is_empty() {
            return "undefined".to_owned();
        }
        if val.is_null() {
            return "null".to_owned();
        }
        if let Some(b) = val.as_bool() {
            return if b { "true" } else { "false" }.to_owned();
        }
        if let Some(aid) = val.as_arr_id() {
            let bits = val.raw_bits();
            if depth >= MAX_DEPTH || visited.contains(&bits) {
                return String::new();
            }
            visited.push(bits);
            let elems = &self.get_array(aid).elements;
            let mut out = String::new();
            for (idx, &el) in elems.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if !el.is_nullish() && !el.is_empty() {
                    out.push_str(&self.value_to_string_inner(el, visited, depth + 1));
                }
            }
            visited.pop();
            return out;
        }
        if let Some(eid) = val.as_err_id() {
            let err = self.get_error(eid);
            let name = self.get_str(err.name);
            let msg = self.get_str(err.message);
            if msg.is_empty() {
                return name.to_owned();
            }
            return format!("{name}: {msg}");
        }
        if let Some(fid) = val.as_func_id() {
            let name = self.get_str(self.get_closure(fid).name);
            return format!("function {name}() {{ [sje code] }}");
        }
        if let Some(nid) = val.as_native_fn_id() {
            let name = self.get_str(self.native_fn(nid).name);
            return format!("function {name}() {{ [native code] }}");
        }
        if let Some(sid) = val.as_sym_id() {
            let desc = self
                .get_symbol(sid)
                .description
                .map(|id| self.get_str(id))
                .unwrap_or("");
            return format!("Symbol({desc})");
        }
        if let Some(bid) = val.as_bigint_id() {
            return self.get_bigint(bid).to_string();
        }
        if val.is_map() {
            return "[object Map]".to_owned();
        }
        if val.is_set() {
            return "[object Set]".to_owned();
        }
        if let Some(oid) = val.as_obj_id()
            && self.is_error_object(oid)
        {
            let bits = val.raw_bits();
            if depth >= MAX_DEPTH || visited.contains(&bits) {
                return "[object Error]".to_owned();
            }
            visited.push(bits);
            let name_val = self.get_object_prop(oid, self.well_known.name);
            let name = if name_val.is_undefined() {
                "Error".to_owned()
            } else {
                self.value_to_string_inner(name_val, visited, depth + 1)
            };
            let msg_val = self.get_object_prop(oid, self.well_known.message);
            let msg = if msg_val.is_undefined() {
                String::new()
            } else {
                self.value_to_string_inner(msg_val, visited, depth + 1)
            };
            visited.pop();
            return join_error_header(name, msg);
        }
        if let Some(prim) = self.convertible_wrapper_value(val) {
            return self.value_to_string_inner(prim, visited, depth);
        }
        if let Some(oid) = val.as_obj_id()
            && let Some(tag) = self.data_to_string_tag(oid)
        {
            return format!("[object {}]", self.get_str(tag));
        }
        "[object Object]".to_owned()
    }

    /// Returns the string `@@toStringTag` of `oid` when the nearest such property on its
    /// prototype chain is a data property, without running user code.
    fn data_to_string_tag(&self, oid: ObjId) -> Option<StrId> {
        let sym = self.well_known_symbols.to_string_tag;
        let mut cur = Some(oid);
        while let Some(id) = cur {
            let obj = self.get_object(id);
            if let Some(rare) = obj.rare()
                && let Some(&value) = rare.symbol_props.as_ref().and_then(|m| m.get(&sym))
            {
                let is_data = rare
                    .attrs
                    .as_ref()
                    .and_then(|a| a.get(&PropKey::Sym(sym)))
                    .is_none_or(|attrs| matches!(attrs.kind, crate::heap::PropKind::Data { .. }));
                return if is_data { value.as_str_id() } else { None };
            }
            cur = obj.prototype.as_obj_id();
        }
        None
    }

    /// Returns `true` if `oid` carries a genuine internal error brand (`[[ErrorData]]`).
    #[inline]
    pub fn is_branded_error(&self, oid: sje_value::ObjId) -> bool {
        self.get_object(oid).is_error
    }

    /// Marks `oid` as an arguments object.
    pub fn mark_arguments_object(&mut self, oid: sje_value::ObjId) {
        self.get_object_mut(oid).is_arguments = true;
    }

    /// Returns `true` if `oid` is an error object (with `[[ErrorData]]` or
    /// inheriting from `Error.prototype`).
    pub fn is_error_object(&self, oid: sje_value::ObjId) -> bool {
        if self.is_branded_error(oid) {
            return true;
        }
        let mut cur = self.get_object(oid).prototype.as_obj_id();
        while let Some(p) = cur {
            if p == self.protos.error_proto {
                return true;
            }
            cur = self.get_object(p).prototype.as_obj_id();
        }
        false
    }

    /// Formats a value for `console.log` readability.
    pub fn format_console_value(&self, val: JsValue, depth: usize) -> String {
        if let Some(sid) = val.as_str_id() {
            return self.get_str(sid).to_owned();
        }
        if let Some(bid) = val.as_bigint_id() {
            return format!("{}n", self.get_bigint(bid));
        }
        if let Some(n) = val.as_number() {
            return if n == 0.0 && n.is_sign_negative() {
                "-0".to_owned()
            } else {
                self.value_to_string(val)
            };
        }
        if let Some(fid) = val.as_func_id() {
            return console_function_text(self.get_str(self.get_closure(fid).name));
        }
        if let Some(nid) = val.as_native_fn_id() {
            return console_function_text(self.get_str(self.native_fn(nid).name));
        }
        if depth > 4 {
            return "[Object]".to_owned();
        }
        if let Some(aid) = val.as_arr_id() {
            return self.format_console_array(self.get_array(aid).elements.as_slice(), depth);
        }
        if let Some(mid) = val.as_map_id() {
            let items = self
                .get_map(mid)
                .entries
                .iter()
                .flatten()
                .map(|&(k, v)| {
                    format!(
                        "{} => {}",
                        self.format_console_nested(k, depth + 1),
                        self.format_console_nested(v, depth + 1)
                    )
                })
                .collect::<Vec<_>>();
            return console_braced(&format!("Map({})", items.len()), &items);
        }
        if let Some(sid) = val.as_set_id() {
            let items = self
                .get_set(sid)
                .entries
                .iter()
                .flatten()
                .map(|&v| self.format_console_nested(v, depth + 1))
                .collect::<Vec<_>>();
            return console_braced(&format!("Set({})", items.len()), &items);
        }
        if let Some(oid) = val.as_obj_id() {
            if self.is_branded_error(oid) {
                return self.value_to_string(val);
            }
            if let Some(name) = self.builtin_constructor_name(oid) {
                return console_function_text(&name);
            }
            if let Some(text) = self.format_console_exotic(oid, depth) {
                return text;
            }
            return self.format_console_object(oid, depth);
        }
        self.value_to_string(val)
    }

    /// Formats `val` like [`Heap::format_console_value`], and reads the `name` and
    /// `message` of an error object through its accessors.
    ///
    /// The `&self` formatter cannot run JavaScript, so it reads the stored
    /// placeholder of an accessor property. A getter that throws leaves the
    /// result of [`Heap::format_console_value`]. Errors nested in other values
    /// still use the `&self` formatter.
    pub fn format_console_value_invoking(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> String {
        if let Some(oid) = val.as_obj_id()
            && self.is_branded_error(oid)
        {
            let mark = self.push_gc_roots(&[val]);
            let header = self.error_header_invoking(invoker, val);
            self.truncate_gc_roots(mark);
            if let Ok(header) = header {
                return header;
            }
        }
        self.format_console_value(val, 0)
    }

    fn error_header_invoking(
        &mut self,
        invoker: &mut dyn JsInvoker,
        err: JsValue,
    ) -> JsResult<String> {
        let name_val = self.get_property_invoker(invoker, err, self.well_known.name)?;
        let name = if name_val.is_undefined() {
            "Error".to_owned()
        } else {
            self.value_to_string(name_val)
        };
        let msg_val = self.get_property_invoker(invoker, err, self.well_known.message)?;
        let msg = if msg_val.is_undefined() {
            String::new()
        } else {
            self.value_to_string(msg_val)
        };
        Ok(join_error_header(name, msg))
    }

    /// Formats `val` as a child of an array, object, or collection: strings are quoted
    /// and escaped.
    fn format_console_nested(&self, val: JsValue, depth: usize) -> String {
        match val.as_str_id() {
            Some(sid) => console_quoted(&self.string_units(sid)),
            None => self.format_console_value(val, depth),
        }
    }

    fn format_console_array(&self, elems: &[JsValue], depth: usize) -> String {
        let mut items = Vec::new();
        let mut idx = 0;
        while idx < elems.len() {
            if elems[idx].is_empty() {
                let holes = elems[idx..].iter().take_while(|e| e.is_empty()).count();
                let plural = if holes == 1 { "" } else { "s" };
                items.push(format!("<{holes} empty item{plural}>"));
                idx += holes;
            } else {
                items.push(self.format_console_nested(elems[idx], depth + 1));
                idx += 1;
            }
        }
        if items.is_empty() {
            return "[]".to_owned();
        }
        format!("[ {} ]", items.join(", "))
    }

    /// Formats a `Date`, `RegExp`, `Promise`, primitive wrapper, or binary data object with
    /// its own enumerable properties, or returns `None` for any other object.
    fn format_console_exotic(&self, oid: ObjId, depth: usize) -> Option<String> {
        let obj = self.get_object(oid);
        if !obj.has_exotic() {
            return None;
        }
        let props = self.format_console_properties(oid, depth);
        let with_props = |base: String| {
            if props.is_empty() {
                base
            } else {
                console_braced(&base, &props)
            }
        };
        match obj.exotic()? {
            ExoticObject::Date(ms) => Some(with_props(
                crate::builtins_ext::format_iso(*ms).unwrap_or_else(|_| "Invalid Date".to_owned()),
            )),
            ExoticObject::RegExp(state) => Some(with_props(crate::regexp::regexp_literal_text(
                &state.compiled,
            ))),
            ExoticObject::Promise(state) => {
                let state_text = match state.status {
                    PromiseStatus::Pending => "<pending>".to_owned(),
                    PromiseStatus::Fulfilled(v) => self.format_console_nested(v, depth + 1),
                    PromiseStatus::Rejected(v) => {
                        format!("<rejected> {}", self.format_console_nested(v, depth + 1))
                    }
                };
                let mut items = vec![state_text];
                items.extend(props);
                Some(console_braced("Promise", &items))
            }
            ExoticObject::PrimitiveWrapper(prim) => {
                let kind = if prim.is_string() {
                    "String"
                } else if prim.is_bool() {
                    "Boolean"
                } else if prim.is_bigint() {
                    "BigInt"
                } else if prim.is_symbol() {
                    "Symbol"
                } else {
                    "Number"
                };
                Some(with_props(format!(
                    "[{kind}: {}]",
                    self.format_console_nested(*prim, depth + 1)
                )))
            }
            ExoticObject::TypedArray(state) => {
                let len = self.typed_array_len(oid);
                let shown = len.min(CONSOLE_BINARY_ITEMS);
                let mut items = Vec::with_capacity(shown + 1 + props.len());
                if let Some(ExoticObject::ArrayBuffer(buffer)) =
                    self.get_object(state.buffer).exotic()
                    && shown > 0
                {
                    let size = state.kind.elem_size();
                    let bytes = &buffer.data[state.byte_offset..][..shown * size];
                    items.extend(
                        bytes
                            .chunks_exact(size)
                            .map(|elem| self.console_typed_array_elem(state.kind, elem)),
                    );
                }
                items.extend(console_more_items(len - shown, "item"));
                items.extend(props);
                let prefix = self.console_class_prefix(oid, state.kind.name(), Some(len));
                Some(if items.is_empty() {
                    format!("{prefix} []")
                } else {
                    format!("{prefix} [ {} ]", items.join(", "))
                })
            }
            ExoticObject::ArrayBuffer(state) => {
                let len = state.data.len();
                let mut items = vec![if state.detached {
                    "(detached)".to_owned()
                } else {
                    let shown = len.min(CONSOLE_BINARY_ITEMS);
                    let bytes = state.data[..shown]
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .chain(console_more_items(len - shown, "byte"))
                        .collect::<Vec<_>>();
                    format!("[Uint8Contents]: <{}>", bytes.join(" "))
                }];
                items.push(format!("[byteLength]: {len}"));
                items.extend(props);
                let class = if state.shared {
                    "SharedArrayBuffer"
                } else {
                    "ArrayBuffer"
                };
                Some(console_braced(
                    &self.console_class_prefix(oid, class, None),
                    &items,
                ))
            }
            ExoticObject::DataView(state) => {
                let byte_len = self.data_view_byte_len(oid);
                // The `byteOffset` getter throws for a view that is out of bounds.
                let byte_offset = byte_len
                    .map_or_else(|| "undefined".to_owned(), |_| state.byte_offset.to_string());
                let mut items = vec![
                    format!("[byteLength]: {}", byte_len.unwrap_or(0)),
                    format!("[byteOffset]: {byte_offset}"),
                    format!(
                        "[buffer]: {}",
                        self.format_console_nested(JsValue::from_obj_id(state.buffer), depth + 1)
                    ),
                ];
                items.extend(props);
                Some(console_braced(
                    &self.console_class_prefix(oid, "DataView", None),
                    &items,
                ))
            }
            _ => None,
        }
    }

    /// Formats the stored bytes of one typed array element. This does not allocate a
    /// heap value, so it also works for `BigInt` elements.
    fn console_typed_array_elem(&self, kind: TypedArrayKind, bytes: &[u8]) -> String {
        fn read<const N: usize>(bytes: &[u8]) -> [u8; N] {
            bytes.try_into().unwrap()
        }
        let number = match kind {
            TypedArrayKind::BigInt64 => return format!("{}n", i64::from_ne_bytes(read(bytes))),
            TypedArrayKind::BigUint64 => return format!("{}n", u64::from_ne_bytes(read(bytes))),
            TypedArrayKind::Int8 => f64::from(i8::from_ne_bytes(read(bytes))),
            TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => f64::from(bytes[0]),
            TypedArrayKind::Int16 => f64::from(i16::from_ne_bytes(read(bytes))),
            TypedArrayKind::Uint16 => f64::from(u16::from_ne_bytes(read(bytes))),
            TypedArrayKind::Int32 => f64::from(i32::from_ne_bytes(read(bytes))),
            TypedArrayKind::Uint32 => f64::from(u32::from_ne_bytes(read(bytes))),
            TypedArrayKind::Float16 => f16_bits_to_f64(u16::from_ne_bytes(read(bytes))),
            TypedArrayKind::Float32 => f64::from(f32::from_ne_bytes(read(bytes))),
            TypedArrayKind::Float64 => f64::from_ne_bytes(read(bytes)),
        };
        self.format_console_value(JsValue::from_number(number), 0)
    }

    /// Returns the console prefix of an instance of the built-in `class`, with its element
    /// count if it has one: `Uint8Array(2)`, `Sub(2) [Uint8Array]` for a subclass, or
    /// `[Uint8Array(2): null prototype]`.
    fn console_class_prefix(&self, oid: ObjId, class: &str, len: Option<usize>) -> String {
        let len = len.map(|len| format!("({len})")).unwrap_or_default();
        match self.console_constructor_name(oid) {
            None => format!("[{class}{len}: null prototype]"),
            Some(name) if name == class => format!("{class}{len}"),
            Some(name) => format!("{name}{len} [{class}]"),
        }
    }

    /// Formats each own enumerable property of `oid` as `key: value`, showing an accessor
    /// as `[Getter]`, `[Setter]`, or `[Getter/Setter]` without calling it.
    fn format_console_properties(&self, oid: ObjId, depth: usize) -> Vec<String> {
        let attrs = self.get_object(oid).attrs();
        self.object_own_keys(oid)
            .into_iter()
            .map(|key| {
                let accessor = attrs
                    .and_then(|a| a.get(&PropKey::Str(key)))
                    .and_then(|a| match a.kind {
                        PropKind::Accessor { get, set } => Some((get, set)),
                        PropKind::Data { .. } => None,
                    });
                let text = match accessor {
                    Some((get, set)) => match (get.is_undefined(), set.is_undefined()) {
                        (false, false) => "[Getter/Setter]".to_owned(),
                        (true, false) => "[Setter]".to_owned(),
                        _ => "[Getter]".to_owned(),
                    },
                    None => self.format_console_nested(self.get_object_prop(oid, key), depth + 1),
                };
                let name = self.get_str(key);
                if is_console_plain_key(name) {
                    format!("{name}: {text}")
                } else {
                    format!("{}: {text}", console_quoted(&self.string_units(key)))
                }
            })
            .collect()
    }

    fn format_console_object(&self, oid: ObjId, depth: usize) -> String {
        let items = self.format_console_properties(oid, depth);
        let prefix = match self.console_constructor_name(oid) {
            None => "[Object: null prototype]".to_owned(),
            Some(name) if name == "Object" => String::new(),
            Some(name) => name,
        };
        console_braced(&prefix, &items)
    }

    /// Returns the name of the nearest `constructor` function on the prototype chain of
    /// `oid`, or `None` when the chain has none.
    fn console_constructor_name(&self, oid: ObjId) -> Option<String> {
        let proto = self.get_object(oid).prototype.as_obj_id()?;
        let ctor = self.get_object_prop(proto, self.well_known.constructor);
        let name = if let Some(fid) = ctor.as_func_id() {
            self.get_closure(fid).name
        } else if let Some(nid) = ctor.as_native_fn_id() {
            self.native_fn(nid).name
        } else {
            return self.builtin_constructor_name(ctor.as_obj_id()?);
        };
        Some(self.get_str(name).to_owned())
    }

    /// Returns the `name` of the built-in function object `oid`, or `None` if `oid` is
    /// not a built-in function object.
    fn builtin_constructor_name(&self, oid: ObjId) -> Option<String> {
        self.get_object(oid).rare()?.native_call?;
        let name = self
            .get_object_prop(oid, self.well_known.name)
            .as_str_id()?;
        Some(self.get_str(name).to_owned())
    }

    /// Formats an uncaught exception for a host to print.
    ///
    /// A thrown value prints as `Uncaught ` followed by its console form, such as
    /// `Uncaught Error: boom` or `Uncaught 5`. A native runtime error prints as
    /// `Kind: message`.
    pub fn format_uncaught(&self, err: &JsError) -> String {
        match err {
            JsError::Thrown(val) => format!("Uncaught {}", self.format_console_value(*val, 0)),
            JsError::Runtime { .. } => err.to_string(),
        }
    }

    /// Formats an uncaught exception like [`Heap::format_uncaught`], and reads the
    /// `name` and `message` of a thrown error through its accessors with `invoker`.
    pub fn format_uncaught_invoking(
        &mut self,
        invoker: &mut dyn JsInvoker,
        err: &JsError,
    ) -> String {
        match err {
            JsError::Thrown(val) => {
                format!(
                    "Uncaught {}",
                    self.format_console_value_invoking(invoker, *val)
                )
            }
            JsError::Runtime { .. } => err.to_string(),
        }
    }

    /// Converts a `JsValue` into an interned property key `StrId`.
    #[inline]
    pub fn to_property_key(&mut self, val: JsValue) -> StrId {
        if let Some(sid) = val.as_str_id() {
            return self.intern_str_id(sid);
        }
        if let Some(n) = val.as_i32() {
            let mut buf = [0u8; 12];
            return self.intern_weak(sje_value::format_i32_buf(n, &mut buf));
        }
        let s = self.value_to_string(val);
        self.intern_weak(&s)
    }

    /// Evaluates ECMAScript `ToString` as a `JsValue` string handle.
    #[inline]
    pub fn to_js_string(&mut self, val: JsValue) -> StrId {
        if let Some(sid) = val.as_str_id() {
            return sid;
        }
        let s = self.value_to_string(val);
        self.alloc_string(s)
    }

    /// Strict equality (`===`).
    #[inline(always)]
    pub fn strict_eq(&self, a: JsValue, b: JsValue) -> bool {
        if let Some(res) = a.strict_eq_fast(b) {
            return res;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.strings_eq(sa, sb);
        }
        if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
            return self.bigints_eq(ba, bb);
        }
        false
    }

    /// Evaluates ECMAScript `SameValue` (`Object.is`).
    #[inline(always)]
    pub fn same_value(&self, a: JsValue, b: JsValue) -> bool {
        if let Some(res) = a.same_value_fast(b) {
            return res;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.strings_eq(sa, sb);
        }
        if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
            return self.bigints_eq(ba, bb);
        }
        false
    }

    /// Evaluates ECMAScript `SameValueZero`.
    #[inline(always)]
    pub fn same_value_zero(&self, a: JsValue, b: JsValue) -> bool {
        if let Some(res) = a.same_value_zero_fast(b) {
            return res;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.strings_eq(sa, sb);
        }
        if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
            return self.bigints_eq(ba, bb);
        }
        false
    }

    /// Abstract equality (`==`).
    pub fn abstract_eq(&self, a: JsValue, b: JsValue) -> bool {
        if let Some(res) = a.strict_eq_fast(b)
            && (a.is_number() && b.is_number()
                || a.is_bool() && b.is_bool()
                || a.is_object_like() && b.is_object_like()
                || a.is_undefined() && b.is_undefined()
                || a.is_null() && b.is_null()
                || a.is_symbol() && b.is_symbol())
        {
            return res;
        }
        if a.is_nullish() && b.is_nullish() {
            return true;
        }
        if a.is_object_like() != b.is_object_like()
            && let Some((a, b)) = self.unwrap_primitive_wrapper_pair(a, b)
        {
            return self.abstract_eq(a, b);
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.strings_eq(sa, sb);
        }
        if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
            return self.bigints_eq(ba, bb);
        }
        if let Some(ba) = a.as_bigint_id() {
            if let Some(n) = b.as_number() {
                return bigint_eq_f64(self.get_bigint(ba), n);
            }
            if let Some(sb) = b.as_str_id() {
                return parse_js_bigint_str(self.get_str(sb))
                    .is_some_and(|bi| &bi == self.get_bigint(ba));
            }
            if let Some(bv) = b.as_bool() {
                return bigint_eq_f64(self.get_bigint(ba), if bv { 1.0 } else { 0.0 });
            }
            return false;
        }
        if b.is_bigint() {
            return self.abstract_eq(b, a);
        }
        if a.is_number() && b.is_string() {
            return a.as_number().unwrap() == self.to_number(b);
        }
        if a.is_string() && b.is_number() {
            return self.to_number(a) == b.as_number().unwrap();
        }
        if a.is_bool() {
            return self.abstract_eq(JsValue::from_i32(a.as_bool().unwrap() as i32), b);
        }
        if b.is_bool() {
            return self.abstract_eq(a, JsValue::from_i32(b.as_bool().unwrap() as i32));
        }
        false
    }

    /// Evaluates `==` (ECMA-262 IsLooselyEqual), calling `ToPrimitive` with the
    /// `default` hint when exactly one operand is an object and the other is not
    /// `null` or `undefined`.
    pub fn loose_eq_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<bool> {
        let a_obj = a.is_object_like();
        if a_obj == b.is_object_like() {
            return Ok(self.abstract_eq(a, b));
        }
        let (obj, other) = if a_obj { (a, b) } else { (b, a) };
        if other.is_nullish() {
            return Ok(false);
        }
        // `x == true` compares `x` with `ToNumber(true)`.
        let other = match other.as_bool() {
            Some(bv) => JsValue::from_i32(bv as i32),
            None => other,
        };
        let (prim, other) =
            self.coerce_primitive_pair(invoker, obj, other, PrimitiveHint::Default)?;
        Ok(self.abstract_eq(prim, other))
    }

    /// Coerces the operand pair of a numeric binary operator (all except `+`)
    /// with `ToPrimitive` (hint `number`). Like `ToNumeric(lhs)` before
    /// `ToNumeric(rhs)`, it throws for a Symbol left operand before it converts
    /// the right operand.
    #[inline]
    fn coerce_numeric_pair(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<(JsValue, JsValue)> {
        if a.is_symbol() || (a.is_object_like() && b.is_object_like()) {
            return self.coerce_numeric_pair_slow(invoker, a, b);
        }
        self.coerce_primitive_pair(invoker, a, b, PrimitiveHint::Number)
    }

    #[cold]
    #[inline(never)]
    fn coerce_numeric_pair_slow(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<(JsValue, JsValue)> {
        let a = if a.is_object_like() {
            let mark = self.push_gc_root(b);
            let res = self.to_primitive(invoker, a, PrimitiveHint::Number);
            self.truncate_gc_roots(mark);
            res?
        } else {
            a
        };
        if a.is_symbol() {
            return Err(JsError::type_error(
                "Cannot convert a Symbol value to a number",
            ));
        }
        self.coerce_primitive_pair(invoker, a, b, PrimitiveHint::Number)
    }

    /// Coerces a binary operand pair with `ToPrimitive`, rooting any heap
    /// reference in the other operand across each JavaScript invocation.
    #[inline]
    fn coerce_primitive_pair(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
        hint: PrimitiveHint,
    ) -> JsResult<(JsValue, JsValue)> {
        let a = if a.is_object_like() {
            if b.is_heap_ref() {
                let root_len = self.temp_roots.len();
                self.temp_roots.push(b);
                let a_res = self.to_primitive(invoker, a, hint);
                self.temp_roots.truncate(root_len);
                a_res?
            } else {
                self.to_primitive(invoker, a, hint)?
            }
        } else {
            a
        };
        let b = if b.is_object_like() {
            if a.is_heap_ref() {
                let root_len = self.temp_roots.len();
                self.temp_roots.push(a);
                let b_res = self.to_primitive(invoker, b, hint);
                self.temp_roots.truncate(root_len);
                b_res?
            } else {
                self.to_primitive(invoker, b, hint)?
            }
        } else {
            b
        };
        Ok((a, b))
    }

    #[inline]
    fn concat_str_str_inner<const CHECK_LIMITS: bool>(
        &mut self,
        sa_id: StrId,
        sb_id: StrId,
    ) -> Option<StrId> {
        let sa = self.get_string(sa_id);
        let sb = self.get_string(sb_id);
        let a_len = sa.len();
        if a_len == 0 {
            return Some(sb_id);
        }
        let b_len = sb.len();
        if b_len == 0 {
            return Some(sa_id);
        }
        if a_len + b_len > MAX_STRING_BYTES {
            return None;
        }
        let is_ascii = sa.is_ascii() && sb.is_ascii();
        if !is_ascii
            && (self.unpaired_units(sa_id).is_some() || self.unpaired_units(sb_id).is_some())
        {
            let mut units = self.string_units(sa_id);
            units.extend(self.string_units(sb_id));
            return Some(self.alloc_utf16(&units));
        }
        let a_ptr = sa.as_bytes().as_ptr();
        let b_ptr = sb.as_bytes().as_ptr();
        // SAFETY: Both `a_ptr` and `b_ptr` point into fixed owned/arena buffers that
        // remain valid while allocating the destination string.
        Some(unsafe {
            self.alloc_concat_two_raw_inner::<CHECK_LIMITS>(
                sa_id, a_ptr, a_len, b_ptr, b_len, is_ascii,
            )
        })
    }

    /// No-limits AOT fast path for concatenating two strings. Returns `None`
    /// when the result is longer than [`MAX_STRING_BYTES`].
    #[inline]
    pub fn concat_str_str_no_limits(&mut self, sa_id: StrId, sb_id: StrId) -> Option<StrId> {
        self.concat_str_str_inner::<false>(sa_id, sb_id)
    }

    #[inline(always)]
    fn add_str_fast_inner<const CHECK_LIMITS: bool>(
        &mut self,
        a: JsValue,
        b: JsValue,
    ) -> Option<JsValue> {
        if let Some(sa_id) = a.as_str_id() {
            if let Some(n) = b.as_i32() {
                return self
                    .alloc_concat_str_i32_inner::<CHECK_LIMITS>(sa_id, n)
                    .map(JsValue::from_str_id);
            }
            if let Some(sb_id) = b.as_str_id() {
                return self
                    .concat_str_str_inner::<CHECK_LIMITS>(sa_id, sb_id)
                    .map(JsValue::from_str_id);
            }
        } else if let (Some(n), Some(sb_id)) = (a.as_i32(), b.as_str_id()) {
            return self
                .alloc_concat_i32_str_inner::<CHECK_LIMITS>(n, sb_id)
                .map(JsValue::from_str_id);
        }
        None
    }

    /// Fast path for JavaScript `+` on `(StrId, i32)`, `(StrId, StrId)`, and
    /// `(i32, StrId)` operands without invoking `ToPrimitive` or throwing.
    #[inline(always)]
    pub fn add_str_fast(&mut self, a: JsValue, b: JsValue) -> Option<JsValue> {
        self.add_str_fast_inner::<true>(a, b)
    }

    /// No-limits AOT fast path for [`Self::add_str_fast`].
    #[inline(always)]
    pub fn add_str_fast_no_limits(&mut self, a: JsValue, b: JsValue) -> Option<JsValue> {
        self.add_str_fast_inner::<false>(a, b)
    }

    /// Evaluates JavaScript `+` with `BigInt` and `ToPrimitive` support.
    #[inline]
    pub fn add_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        if a.is_number() && b.is_number() {
            return Ok(a.add_numbers(b));
        }
        if let Some(res) = self.add_str_fast(a, b) {
            return Ok(res);
        }
        self.add_checked_slow(invoker, a, b)
    }

    #[cold]
    #[inline(never)]
    fn add_checked_slow(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        let (a, b) = self.coerce_primitive_pair(invoker, a, b, PrimitiveHint::Default)?;
        if a.is_string() || b.is_string() {
            if a.is_symbol() || b.is_symbol() {
                return Err(JsError::type_error(
                    "Cannot convert a Symbol value to a string",
                ));
            }
            if let Some(res) = self.add_str_fast(a, b) {
                return Ok(res);
            }
            // Reject an over-long string operand before `value_to_string` copies it.
            let str_len =
                |heap: &Self, v: JsValue| v.as_str_id().map_or(0, |id| heap.get_string(id).len());
            if str_len(self, a) + str_len(self, b) > MAX_STRING_BYTES {
                return Err(JsError::range_error("Invalid string length"));
            }
            let sa = self.value_to_string(a);
            let sb = self.value_to_string(b);
            if sa.len() + sb.len() > MAX_STRING_BYTES {
                return Err(JsError::range_error("Invalid string length"));
            }
            let out = concat_two_strs(&sa, &sb);
            let id = self.alloc_string(out);
            return Ok(JsValue::from_str_id(id));
        }
        if a.is_bigint() || b.is_bigint() {
            if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
                let sum = self.get_bigint(ba) + self.get_bigint(bb);
                return Ok(JsValue::from_bigint_id(self.alloc_bigint(sum)));
            }
            return Err(JsError::type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ));
        }
        let na = self.to_number_checked(invoker, a)?;
        let nb = self.to_number_checked(invoker, b)?;
        Ok(JsValue::from_number(na + nb))
    }

    /// Evaluates JavaScript `-` with `BigInt` and `ToPrimitive` support.
    #[inline]
    pub fn sub_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        if a.is_number() && b.is_number() {
            return Ok(a.sub_numbers(b));
        }
        let (a, b) = self.coerce_numeric_pair(invoker, a, b)?;
        if a.is_bigint() || b.is_bigint() {
            if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
                let diff = self.get_bigint(ba) - self.get_bigint(bb);
                return Ok(JsValue::from_bigint_id(self.alloc_bigint(diff)));
            }
            return Err(JsError::type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ));
        }
        let na = self.to_number_checked(invoker, a)?;
        let nb = self.to_number_checked(invoker, b)?;
        Ok(JsValue::from_number(na - nb))
    }

    /// Evaluates JavaScript `*` with `BigInt` and `ToPrimitive` support.
    #[inline]
    pub fn mul_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        if a.is_number() && b.is_number() {
            return Ok(a.mul_numbers(b));
        }
        let (a, b) = self.coerce_numeric_pair(invoker, a, b)?;
        if a.is_bigint() || b.is_bigint() {
            if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
                let prod = self.get_bigint(ba) * self.get_bigint(bb);
                return Ok(JsValue::from_bigint_id(self.alloc_bigint(prod)));
            }
            return Err(JsError::type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ));
        }
        let na = self.to_number_checked(invoker, a)?;
        let nb = self.to_number_checked(invoker, b)?;
        Ok(JsValue::from_number(na * nb))
    }

    /// Evaluates JavaScript `/` with `BigInt` and `ToPrimitive` support.
    #[inline]
    pub fn div_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        if a.is_number() && b.is_number() {
            return Ok(a.div_numbers(b));
        }
        let (a, b) = self.coerce_numeric_pair(invoker, a, b)?;
        if a.is_bigint() || b.is_bigint() {
            if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
                let divisor = self.get_bigint(bb);
                if divisor.is_zero() {
                    return Err(JsError::range_error("Division by zero"));
                }
                let q = self.get_bigint(ba) / divisor;
                return Ok(JsValue::from_bigint_id(self.alloc_bigint(q)));
            }
            return Err(JsError::type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ));
        }
        let na = self.to_number_checked(invoker, a)?;
        let nb = self.to_number_checked(invoker, b)?;
        Ok(JsValue::from_number(na / nb))
    }

    /// Evaluates JavaScript `%` with `BigInt` and `ToPrimitive` support.
    #[inline]
    pub fn rem_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        if a.is_number() && b.is_number() {
            return Ok(a.rem_numbers(b));
        }
        let (a, b) = self.coerce_numeric_pair(invoker, a, b)?;
        if a.is_bigint() || b.is_bigint() {
            if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
                let divisor = self.get_bigint(bb);
                if divisor.is_zero() {
                    return Err(JsError::range_error("Division by zero"));
                }
                let r = self.get_bigint(ba) % divisor;
                return Ok(JsValue::from_bigint_id(self.alloc_bigint(r)));
            }
            return Err(JsError::type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ));
        }
        let na = self.to_number_checked(invoker, a)?;
        let nb = self.to_number_checked(invoker, b)?;
        Ok(JsValue::from_f64(na % nb))
    }

    /// Evaluates JavaScript `**` with `BigInt` and `ToPrimitive` support.
    #[inline]
    pub fn pow_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        let (a, b) = self.coerce_numeric_pair(invoker, a, b)?;
        if a.is_bigint() || b.is_bigint() {
            if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
                let exp = self.get_bigint(bb);
                if exp.is_negative() {
                    return Err(JsError::range_error("Exponent must be positive"));
                }
                let base = self.get_bigint(ba);
                if exp.is_zero() {
                    return Ok(JsValue::from_bigint_id(self.alloc_bigint(BigInt::from(1))));
                }
                let exp_u32 = exp
                    .to_u32()
                    .ok_or_else(|| JsError::range_error("Maximum BigInt size exceeded"))?;
                let res = base.pow(exp_u32);
                return Ok(JsValue::from_bigint_id(self.alloc_bigint(res)));
            }
            return Err(JsError::type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ));
        }
        let na = self.to_number_checked(invoker, a)?;
        let nb = self.to_number_checked(invoker, b)?;
        if nb.is_nan() {
            return Ok(JsValue::NAN);
        }
        if nb == 0.0 {
            return Ok(JsValue::ONE);
        }
        if na.abs() == 1.0 && nb.is_infinite() {
            return Ok(JsValue::NAN);
        }
        Ok(JsValue::from_number(na.powf(nb)))
    }

    /// Evaluates JavaScript unary `-` with `BigInt` support.
    #[inline]
    pub fn neg_checked(&mut self, invoker: &mut dyn JsInvoker, val: JsValue) -> JsResult<JsValue> {
        if let Some(i) = val.as_i32() {
            return Ok(if i == 0 {
                JsValue::from_f64(-0.0)
            } else if let Some(neg) = i.checked_neg() {
                JsValue::from_i32(neg)
            } else {
                JsValue::from_f64(-(i as f64))
            });
        }
        if let Some(bid) = val.as_bigint_id() {
            let neg = -self.get_bigint(bid);
            return Ok(JsValue::from_bigint_id(self.alloc_bigint(neg)));
        }
        let n = self.to_number_checked(invoker, val)?;
        Ok(JsValue::from_f64(-n))
    }

    /// Evaluates JavaScript `++` (`ToNumeric(val) + 1`) with `BigInt` support.
    #[inline]
    pub fn inc_checked(&mut self, invoker: &mut dyn JsInvoker, val: JsValue) -> JsResult<JsValue> {
        let num = self.to_numeric(invoker, val)?;
        if let Some(bid) = num.as_bigint_id() {
            let next = self.get_bigint(bid) + 1;
            Ok(JsValue::from_bigint_id(self.alloc_bigint(next)))
        } else {
            Ok(JsValue::from_number(
                num.as_number().unwrap_or(f64::NAN) + 1.0,
            ))
        }
    }

    /// Evaluates JavaScript `--` (`ToNumeric(val) - 1`) with `BigInt` support.
    #[inline]
    pub fn dec_checked(&mut self, invoker: &mut dyn JsInvoker, val: JsValue) -> JsResult<JsValue> {
        let num = self.to_numeric(invoker, val)?;
        if let Some(bid) = num.as_bigint_id() {
            let next = self.get_bigint(bid) - 1;
            Ok(JsValue::from_bigint_id(self.alloc_bigint(next)))
        } else {
            Ok(JsValue::from_number(
                num.as_number().unwrap_or(f64::NAN) - 1.0,
            ))
        }
    }

    /// Evaluates JavaScript unary `~` with `BigInt` support.
    #[inline]
    pub fn bit_not_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> JsResult<JsValue> {
        if let Some(i) = val.as_i32() {
            return Ok(JsValue::from_i32(!i));
        }
        if let Some(bid) = val.as_bigint_id() {
            let res = !self.get_bigint(bid);
            return Ok(JsValue::from_bigint_id(self.alloc_bigint(res)));
        }
        let n = self.to_number_checked(invoker, val)?;
        Ok(JsValue::from_i32(!to_int32(n)))
    }

    /// Evaluates JavaScript `&`, `|`, `^`, `<<`, `>>`, `>>>` with `BigInt` support.
    pub fn bit_op_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        op: u8,
        a: JsValue,
        b: JsValue,
    ) -> JsResult<JsValue> {
        let (a, b) = self.coerce_numeric_pair(invoker, a, b)?;
        if a.is_bigint() || b.is_bigint() {
            let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) else {
                return Err(JsError::type_error(
                    "Cannot mix BigInt and other types, use explicit conversions",
                ));
            };
            let res = match op {
                0 => self.get_bigint(ba) & self.get_bigint(bb),
                1 => self.get_bigint(ba) | self.get_bigint(bb),
                2 => self.get_bigint(ba) ^ self.get_bigint(bb),
                3 => {
                    let shift = self
                        .get_bigint(bb)
                        .to_i64()
                        .ok_or_else(|| JsError::range_error("Maximum BigInt size exceeded"))?;
                    if shift >= 0 {
                        self.get_bigint(ba) << (shift as usize)
                    } else {
                        self.get_bigint(ba) >> ((-shift) as usize)
                    }
                }
                4 => {
                    let shift = self
                        .get_bigint(bb)
                        .to_i64()
                        .ok_or_else(|| JsError::range_error("Maximum BigInt size exceeded"))?;
                    if shift >= 0 {
                        self.get_bigint(ba) >> (shift as usize)
                    } else {
                        self.get_bigint(ba) << ((-shift) as usize)
                    }
                }
                _ => {
                    return Err(JsError::type_error(
                        "BigInts have no unsigned right shift, use >> instead",
                    ));
                }
            };
            return Ok(JsValue::from_bigint_id(self.alloc_bigint(res)));
        }
        let na = self.to_number_checked(invoker, a)?;
        let nb = self.to_number_checked(invoker, b)?;
        let res = match op {
            0 => JsValue::from_i32(to_int32(na) & to_int32(nb)),
            1 => JsValue::from_i32(to_int32(na) | to_int32(nb)),
            2 => JsValue::from_i32(to_int32(na) ^ to_int32(nb)),
            3 => JsValue::from_i32(to_int32(na).wrapping_shl(to_uint32(nb) & 0x1f)),
            4 => JsValue::from_i32(to_int32(na).wrapping_shr(to_uint32(nb) & 0x1f)),
            _ => {
                let r = to_uint32(na).wrapping_shr(to_uint32(nb) & 0x1f);
                if r <= i32::MAX as u32 {
                    JsValue::from_i32(r as i32)
                } else {
                    JsValue::from_f64(r as f64)
                }
            }
        };
        Ok(res)
    }

    /// Evaluates JavaScript `+` operator (numeric addition or string concatenation).
    #[inline]
    pub fn add(&mut self, a: JsValue, b: JsValue) -> JsValue {
        self.add_checked(&mut NoopInvoker, a, b)
            .unwrap_or(JsValue::NAN)
    }

    /// Evaluates JavaScript `-` operator.
    #[inline(always)]
    pub fn sub(&self, a: JsValue, b: JsValue) -> JsValue {
        if a.is_number() && b.is_number() {
            return a.sub_numbers(b);
        }
        JsValue::from_number(self.to_number(a) - self.to_number(b))
    }

    /// Evaluates JavaScript `*` operator.
    #[inline(always)]
    pub fn mul(&self, a: JsValue, b: JsValue) -> JsValue {
        if a.is_number() && b.is_number() {
            return a.mul_numbers(b);
        }
        JsValue::from_number(self.to_number(a) * self.to_number(b))
    }

    /// Evaluates JavaScript `/` operator.
    #[inline(always)]
    pub fn div(&self, a: JsValue, b: JsValue) -> JsValue {
        if a.is_number() && b.is_number() {
            return a.div_numbers(b);
        }
        JsValue::from_number(self.to_number(a) / self.to_number(b))
    }

    /// Evaluates JavaScript `%` operator.
    #[inline(always)]
    pub fn rem(&self, a: JsValue, b: JsValue) -> JsValue {
        if a.is_number() && b.is_number() {
            return a.rem_numbers(b);
        }
        JsValue::from_f64(self.to_number(a) % self.to_number(b))
    }

    /// Evaluates JavaScript `**` operator.
    #[inline]
    pub fn pow(&self, a: JsValue, b: JsValue) -> JsValue {
        let na = self.to_number(a);
        let nb = self.to_number(b);
        if nb.is_nan() {
            return JsValue::NAN;
        }
        if nb == 0.0 {
            return JsValue::ONE;
        }
        if na.abs() == 1.0 && nb.is_infinite() {
            return JsValue::NAN;
        }
        JsValue::from_number(na.powf(nb))
    }

    /// Coerce relational operands in source order, including for > and >=.
    pub fn relational_operands(
        &mut self,
        invoker: &mut dyn JsInvoker,
        lhs: JsValue,
        rhs: JsValue,
    ) -> JsResult<(JsValue, JsValue)> {
        let (a, b) = self.coerce_primitive_pair(invoker, lhs, rhs, PrimitiveHint::Number)?;
        if a.is_symbol() || b.is_symbol() {
            return Err(JsError::type_error(
                "Cannot convert a Symbol value to a number",
            ));
        }
        Ok((a, b))
    }

    /// Evaluates JavaScript `<` relational comparison.
    #[inline]
    pub fn less_than(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_i32() && b.is_i32() {
            return a.as_i32_unchecked() < b.as_i32_unchecked();
        }
        if a.is_number() && b.is_number() {
            return a.as_number().unwrap() < b.as_number().unwrap();
        }
        if let Some((a, b)) = self.unwrap_primitive_wrapper_pair(a, b) {
            return self.less_than(a, b);
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.get_str(sa) < self.get_str(sb);
        }
        if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
            return self.get_bigint(ba) < self.get_bigint(bb);
        }
        if let Some(ba) = a.as_bigint_id() {
            if let Some(nb) = b.to_number_fast() {
                return bigint_cmp_f64(self.get_bigint(ba), nb) == Some(Ordering::Less);
            }
            if let Some(sb) = b.as_str_id() {
                return parse_js_bigint_str(self.get_str(sb))
                    .is_some_and(|bi| self.get_bigint(ba) < &bi);
            }
            return false;
        }
        if let Some(bb) = b.as_bigint_id() {
            if let Some(na) = a.to_number_fast() {
                return bigint_cmp_f64(self.get_bigint(bb), na) == Some(Ordering::Greater);
            }
            if let Some(sa) = a.as_str_id() {
                return parse_js_bigint_str(self.get_str(sa))
                    .is_some_and(|bi| &bi < self.get_bigint(bb));
            }
            return false;
        }
        self.to_number(a) < self.to_number(b)
    }

    /// Evaluates JavaScript `<=` relational comparison.
    #[inline]
    pub fn less_eq(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_i32() && b.is_i32() {
            return a.as_i32_unchecked() <= b.as_i32_unchecked();
        }
        if a.is_number() && b.is_number() {
            return a.as_number().unwrap() <= b.as_number().unwrap();
        }
        if let Some((a, b)) = self.unwrap_primitive_wrapper_pair(a, b) {
            return self.less_eq(a, b);
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.get_str(sa) <= self.get_str(sb);
        }
        if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
            return self.get_bigint(ba) <= self.get_bigint(bb);
        }
        if let Some(ba) = a.as_bigint_id() {
            if let Some(nb) = b.to_number_fast() {
                return matches!(
                    bigint_cmp_f64(self.get_bigint(ba), nb),
                    Some(Ordering::Less | Ordering::Equal)
                );
            }
            if let Some(sb) = b.as_str_id() {
                return parse_js_bigint_str(self.get_str(sb))
                    .is_some_and(|bi| self.get_bigint(ba) <= &bi);
            }
            return false;
        }
        if let Some(bb) = b.as_bigint_id() {
            if let Some(na) = a.to_number_fast() {
                return matches!(
                    bigint_cmp_f64(self.get_bigint(bb), na),
                    Some(Ordering::Greater | Ordering::Equal)
                );
            }
            if let Some(sa) = a.as_str_id() {
                return parse_js_bigint_str(self.get_str(sa))
                    .is_some_and(|bi| &bi <= self.get_bigint(bb));
            }
            return false;
        }
        self.to_number(a) <= self.to_number(b)
    }

    /// Evaluates JavaScript `>` relational comparison.
    #[inline]
    pub fn greater_than(&self, a: JsValue, b: JsValue) -> bool {
        self.less_than(b, a)
    }

    /// Evaluates JavaScript `>=` relational comparison.
    #[inline]
    pub fn greater_eq(&self, a: JsValue, b: JsValue) -> bool {
        self.less_eq(b, a)
    }

    /// Named property read with monomorphic inline cache and accessor getter invocation.
    #[inline]
    pub fn get_property_ic_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: StrId,
        ic: &mut ShapeIc,
    ) -> JsResult<JsValue> {
        if let Some(oid) = target.as_obj_id() {
            if let Some(val) = self.get_object_prop_ic_fast(oid, ic) {
                return Ok(val);
            }
            return self.get_object_prop_invoker(invoker, oid, target, PropKey::Str(key), Some(ic));
        }
        self.get_prop_key_invoker(invoker, target, PropKey::Str(key))
    }

    /// Named property read with monomorphic inline cache (no JS getter execution).
    #[inline]
    pub fn get_property_ic(
        &mut self,
        target: JsValue,
        key: StrId,
        ic: &mut ShapeIc,
    ) -> JsResult<JsValue> {
        self.get_property_ic_invoker(&mut NoopInvoker, target, key, ic)
    }

    /// Named property read without an inline cache.
    #[inline]
    pub fn get_property(&mut self, target: JsValue, key: StrId) -> JsResult<JsValue> {
        self.get_prop_key_invoker(&mut NoopInvoker, target, PropKey::Str(key))
    }

    fn get_object_prop_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        obj_id: ObjId,
        receiver: JsValue,
        pkey: PropKey,
        ic: Option<&mut ShapeIc>,
    ) -> JsResult<JsValue> {
        if self.get_object(obj_id).has_exotic() {
            if self.is_proxy_obj(obj_id) {
                return self.proxy_get(invoker, obj_id, pkey, receiver);
            }
            if let PropKey::Str(key) = pkey
                && matches!(
                    self.get_object(obj_id).exotic(),
                    Some(crate::exotic::ExoticObject::TypedArray(_))
                )
            {
                let ks = self.get_str(key).to_owned();
                if let Some(val) = self.binary_get_prop(obj_id, &ks) {
                    return Ok(val);
                }
            }
        }
        let mut cur = Some(obj_id);
        let mut is_own = true;
        while let Some(oid) = cur {
            let obj = self.get_object(oid);
            if !is_own && obj.has_exotic() && self.is_proxy_obj(oid) {
                // An inherited property of a Proxy prototype is read by its `[[Get]]`.
                return self.proxy_get(invoker, oid, pkey, receiver);
            }
            if obj.has_exotic()
                && let Some(cell) = self.mapped_argument_cell(oid, pkey)
            {
                return Ok(self.get_upvalue(cell));
            }
            let found = match pkey {
                PropKey::Str(key) => {
                    if let Some(dict) = obj.dict() {
                        dict.get(&key).copied().map(|v| (v, None))
                    } else if let Some(slot) = self.shapes.lookup_slot(obj.shape_id, key) {
                        let can_cache = is_own && obj.is_fast_shape();
                        Some((
                            obj.get_slot(slot as usize),
                            can_cache.then_some((obj.shape_id, slot)),
                        ))
                    } else {
                        None
                    }
                }
                PropKey::Sym(sym) => obj
                    .rare()
                    .and_then(|r| r.symbol_props.as_ref())
                    .and_then(|m| m.get(&sym).copied())
                    .map(|v| (v, None)),
            };
            if let Some((val, cache_info)) = found {
                if let Some(attrs) = obj.attrs().and_then(|a| a.get(&pkey).copied())
                    && let PropKind::Accessor { get, .. } = attrs.kind
                {
                    if self.is_callable_val(get) {
                        return invoker.invoke(self, get, receiver, &[]);
                    }
                    return Ok(JsValue::UNDEFINED);
                }
                if let (Some(cache), Some((shape_id, slot))) = (ic, cache_info) {
                    cache.shape_id = shape_id;
                    cache.slot = slot;
                }
                return Ok(val);
            }
            if let PropKey::Str(key) = pkey
                && obj.has_exotic()
            {
                self.module_namespace_evaluate(invoker, oid, Some(pkey))?;
                if let Some(val) = self.module_export_get(oid, key)? {
                    return Ok(val);
                }
            }
            let obj = self.get_object(oid);
            let next = obj.prototype;
            if obj.has_exotic()
                && let Some(val) = self.string_wrapper_index_value(oid, pkey)
            {
                return Ok(val);
            }
            if !next.is_null() && !next.is_object() {
                return self.get_prop_key_with_receiver_invoker(invoker, next, pkey, receiver);
            }
            cur = next.as_obj_id();
            is_own = false;
        }
        Ok(JsValue::UNDEFINED)
    }

    /// Property read with accessor getter support (without inline cache).
    pub fn get_property_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: StrId,
    ) -> JsResult<JsValue> {
        self.get_prop_key_invoker(invoker, target, PropKey::Str(key))
    }

    /// Copies own enumerable string and symbol properties from `src_val` onto
    /// `dst_oid` per ECMA-262 `CopyDataProperties`, snapshotting all own keys
    /// first and rechecking each key's current own descriptor and enumerability
    /// before reading its value.
    pub fn copy_data_properties(
        &mut self,
        invoker: &mut dyn JsInvoker,
        dst_oid: ObjId,
        src_val: JsValue,
    ) -> JsResult<()> {
        let Some(src_oid) = src_val.as_obj_id().filter(|&oid| !self.is_proxy_obj(oid)) else {
            // Proxies, arrays, functions, and strings take the generic path.
            return self.copy_data_properties_excluding(invoker, dst_oid, src_val, &[]);
        };
        self.module_namespace_evaluate(invoker, src_oid, None)?;
        let keys = self.object_own_all_keys_mut(src_oid);
        let syms = self.object_own_symbols(src_oid);
        let root_len = self.temp_roots.len();
        self.temp_roots.push(JsValue::from_obj_id(dst_oid));
        self.temp_roots.push(src_val);
        for &k in &keys {
            self.temp_roots.push(JsValue::from_str_id(k));
        }
        let res = (|| -> JsResult<()> {
            for k in keys {
                if self
                    .get_own_prop_attrs(src_oid, PropKey::Str(k))
                    .is_some_and(|a| a.enumerable)
                {
                    let v = self.get_property_invoker(invoker, src_val, k)?;
                    self.set_object_prop(dst_oid, k, v);
                }
            }
            for s in syms {
                if self
                    .get_own_prop_attrs(src_oid, PropKey::Sym(s))
                    .is_some_and(|a| a.enumerable)
                {
                    let v = self.get_prop_key_invoker(invoker, src_val, PropKey::Sym(s))?;
                    self.set_object_symbol_prop(dst_oid, s, v);
                }
            }
            Ok(())
        })();
        self.temp_roots.truncate(root_len);
        res
    }

    /// Copies own enumerable properties from `src_val` onto the new ordinary object
    /// `dst_oid` per ECMA-262 `CopyDataProperties(dst, src, excluded)`, skipping the
    /// keys in `excluded`.
    ///
    /// This creates the rest object of an object destructuring pattern, and it never
    /// reads an excluded property. It also reads proxies, arrays, functions, and
    /// strings.
    pub fn copy_data_properties_excluding(
        &mut self,
        invoker: &mut dyn JsInvoker,
        dst_oid: ObjId,
        src_val: JsValue,
        excluded: &[PropKey],
    ) -> JsResult<()> {
        if src_val.is_nullish() {
            return Ok(());
        }
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(JsValue::from_obj_id(dst_oid));
        self.push_temp_root(src_val);
        let res = (|| -> JsResult<()> {
            let plain_oid = src_val.as_obj_id().filter(|&oid| !self.is_proxy_obj(oid));
            let keys = if let Some(oid) = src_val.as_obj_id()
                && self.is_proxy_obj(oid)
            {
                self.proxy_own_keys(invoker, oid)?
            } else if src_val.is_string() {
                let len = self.get_property_invoker(invoker, src_val, self.well_known.length)?;
                let len = self.to_number(len) as usize;
                (0..len)
                    .map(|i| PropKey::Str(self.intern_weak(&i.to_string())))
                    .collect()
            } else {
                self.own_property_keys_val(invoker, src_val)?
            };
            for &key in &keys {
                self.push_temp_root(match key {
                    PropKey::Str(s) => JsValue::from_str_id(s),
                    PropKey::Sym(s) => JsValue::from_sym_id(s),
                });
            }
            let k_enum = self.intern("enumerable");
            for key in keys {
                if excluded.contains(&key) {
                    continue;
                }
                let enumerable = if let Some(oid) = plain_oid {
                    self.get_own_prop_attrs(oid, key)
                        .is_some_and(|a| a.enumerable)
                } else if src_val.is_string() {
                    // Only the index keys are listed; they are enumerable.
                    true
                } else {
                    let desc = self.get_own_property_descriptor_val(invoker, src_val, key)?;
                    if desc.is_undefined() {
                        false
                    } else {
                        let is_enum = self.get_property_invoker(invoker, desc, k_enum)?;
                        self.to_boolean(is_enum)
                    }
                };
                if !enumerable {
                    continue;
                }
                let v = self.get_prop_key_invoker(invoker, src_val, key)?;
                match key {
                    PropKey::Str(s) => self.set_object_prop(dst_oid, s, v),
                    PropKey::Sym(s) => {
                        self.set_object_symbol_prop(dst_oid, s, v);
                    }
                }
            }
            Ok(())
        })();
        self.truncate_temp_roots(root_mark);
        res
    }

    /// Unified property read for string or symbol keys with accessor getter support.
    pub fn get_prop_key_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        pkey: PropKey,
    ) -> JsResult<JsValue> {
        self.get_prop_key_with_receiver_invoker(invoker, target, pkey, target)
    }

    /// Unified property read for string or symbol keys with an explicit getter `receiver`.
    pub fn get_prop_key_with_receiver_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        pkey: PropKey,
        receiver: JsValue,
    ) -> JsResult<JsValue> {
        if let Some(oid) = target.as_obj_id() {
            return self.get_object_prop_invoker(invoker, oid, receiver, pkey, None);
        }
        if target.is_nullish() {
            let key_desc = match pkey {
                PropKey::Str(s) => self.get_str(s).to_owned(),
                PropKey::Sym(sym) => {
                    let d = self
                        .get_symbol(sym)
                        .description
                        .map(|id| self.get_str(id))
                        .unwrap_or("");
                    format!("Symbol({d})")
                }
            };
            return Err(JsError::type_error(format!(
                "Cannot read properties of {} (reading '{}')",
                if target.is_null() {
                    "null"
                } else {
                    "undefined"
                },
                key_desc
            )));
        }

        if let PropKey::Sym(sym) = pkey {
            if let Some(aid) = target.as_arr_id() {
                if let Some(extra) = self.get_array(aid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
                }
                if let Some(proto) = self.collection_proto_override(self.get_array(aid).extra_props)
                {
                    return self.get_inherited_prop(invoker, proto, pkey, receiver);
                }
                return self.get_object_prop_invoker(
                    invoker,
                    self.protos.array_proto,
                    receiver,
                    pkey,
                    None,
                );
            }
            if let Some(fid) = target.as_func_id() {
                if let Some(extra) = self.get_closure(fid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
                }
                if let Some(proto) = self.get_closure(fid).proto_override {
                    return self.get_inherited_prop(invoker, proto, pkey, receiver);
                }
                return self.get_object_prop_invoker(
                    invoker,
                    self.protos.function_proto,
                    receiver,
                    pkey,
                    None,
                );
            }
            if let Some(mid) = target.as_map_id() {
                if let Some(extra) = self.get_map(mid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
                }
                if let Some(proto) = self.collection_proto_override(self.get_map(mid).extra_props) {
                    return self.get_inherited_prop(invoker, proto, pkey, receiver);
                }
                return self.get_object_prop_invoker(
                    invoker,
                    self.protos.map_proto,
                    receiver,
                    pkey,
                    None,
                );
            }
            if let Some(sid) = target.as_set_id() {
                if let Some(extra) = self.get_set(sid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
                }
                if let Some(proto) = self.collection_proto_override(self.get_set(sid).extra_props) {
                    return self.get_inherited_prop(invoker, proto, pkey, receiver);
                }
                return self.get_object_prop_invoker(
                    invoker,
                    self.protos.set_proto,
                    receiver,
                    pkey,
                    None,
                );
            }
            if let Some(eid) = target.as_err_id() {
                if let Some(extra) = self.get_error(eid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
                }
                return self.get_object_prop_invoker(
                    invoker,
                    self.protos.error_proto,
                    receiver,
                    pkey,
                    None,
                );
            }
            if let Some(nid) = target.as_native_fn_id() {
                if let Some(extra) = self.native_fn(nid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
                }
                if let Some(proto) = self.native_fn(nid).proto_override {
                    return self.get_inherited_prop(invoker, proto, pkey, receiver);
                }
                return self.get_object_prop_invoker(
                    invoker,
                    self.protos.function_proto,
                    receiver,
                    pkey,
                    None,
                );
            }
            let proto = if target.is_string() {
                self.protos.string_proto
            } else if target.is_number() {
                self.protos.number_proto
            } else if target.is_bool() {
                self.protos.boolean_proto
            } else if target.is_bigint() {
                self.protos.bigint_proto
            } else if target.is_symbol() {
                self.protos.symbol_proto
            } else if target.is_map() {
                self.protos.map_proto
            } else if target.is_set() {
                self.protos.set_proto
            } else if target.is_error() {
                self.protos.error_proto
            } else if target.is_native_fn() {
                self.protos.function_proto
            } else {
                self.protos.object_proto
            };
            return self.get_object_prop_invoker(invoker, proto, receiver, pkey, None);
        }

        let PropKey::Str(key) = pkey else {
            unreachable!()
        };

        if let Some(aid) = target.as_arr_id() {
            if key == self.well_known.length {
                let len = self.get_array(aid).elements.len();
                return Ok(from_usize_len(len));
            }
            if let Some(extra) = self.get_array(aid).extra_props
                && self.has_own_object_prop(extra, key)
            {
                return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
            }
            if let Some(idx) = crate::proxy_reflect::parse_canonical_array_index(self.get_str(key))
            {
                let elems = &self.get_array(aid).elements;
                if let Some(&v) = elems.get(idx)
                    && !v.is_empty()
                {
                    return Ok(v);
                }
            }
            if let Some(proto) = self.collection_proto_override(self.get_array(aid).extra_props) {
                return self.get_inherited_prop(invoker, proto, pkey, receiver);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.array_proto,
                receiver,
                pkey,
                None,
            );
        }

        if let Some(sid) = target.as_str_id() {
            if key == self.well_known.length {
                let len = self.string_utf16_len(sid);
                return Ok(from_usize_len(len));
            }
            if let Ok(idx) = self.get_str(key).parse::<usize>() {
                return Ok(self.string_char_at_value(sid, idx));
            }
            if let Some(value) = self.proto_own_data_prop(self.protos.string_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.string_proto,
                receiver,
                pkey,
                None,
            );
        }

        if target.is_number() {
            if let Some(value) = self.proto_own_data_prop(self.protos.number_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.number_proto,
                receiver,
                pkey,
                None,
            );
        }

        if target.is_bool() {
            if let Some(value) = self.proto_own_data_prop(self.protos.boolean_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.boolean_proto,
                receiver,
                pkey,
                None,
            );
        }

        if target.is_bigint() {
            if let Some(value) = self.proto_own_data_prop(self.protos.bigint_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.bigint_proto,
                receiver,
                pkey,
                None,
            );
        }

        if let Some(sym_id) = target.as_sym_id() {
            if self.get_str(key) == "description" {
                return Ok(self
                    .get_symbol(sym_id)
                    .description
                    .map(JsValue::from_str_id)
                    .unwrap_or(JsValue::UNDEFINED));
            }
            if let Some(value) = self.proto_own_data_prop(self.protos.symbol_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.symbol_proto,
                receiver,
                pkey,
                None,
            );
        }

        if let Some(fid) = target.as_func_id() {
            if self.is_builtin_closure_prototype(fid, key) {
                return Ok(self.closure_prototype_value(fid));
            }
            if self.is_builtin_fn_prop(target, key) {
                return Ok(self.builtin_fn_prop_value(target, key));
            }
            if let Some(extra) = self.get_closure(fid).extra_props
                && self.has_own_object_prop(extra, key)
            {
                return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
            }
            if let Some(proto) = self.get_closure(fid).proto_override {
                return self.get_inherited_prop(invoker, proto, pkey, receiver);
            }
            if let Some(value) = self.proto_own_data_prop(self.protos.function_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.function_proto,
                receiver,
                pkey,
                None,
            );
        }

        if let Some(nid) = target.as_native_fn_id() {
            if let Some(extra) = self.native_fn(nid).extra_props
                && self.has_own_object_prop(extra, key)
            {
                return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
            }
            if self.is_builtin_fn_prop(target, key) {
                return Ok(self.builtin_fn_prop_value(target, key));
            }
            if let Some(proto) = self.native_fn(nid).proto_override {
                return self.get_inherited_prop(invoker, proto, pkey, receiver);
            }
            if let Some(value) = self.proto_own_data_prop(self.protos.function_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.function_proto,
                receiver,
                pkey,
                None,
            );
        }

        if let Some(mid) = target.as_map_id() {
            if let Some(extra) = self.get_map(mid).extra_props
                && self.has_own_object_prop(extra, key)
            {
                return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
            }
            if let Some(proto) = self.collection_proto_override(self.get_map(mid).extra_props) {
                return self.get_inherited_prop(invoker, proto, pkey, receiver);
            }
            if let Some(value) = self.proto_own_data_prop(self.protos.map_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.map_proto,
                receiver,
                pkey,
                None,
            );
        }

        if let Some(sid) = target.as_set_id() {
            if let Some(extra) = self.get_set(sid).extra_props
                && self.has_own_object_prop(extra, key)
            {
                return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
            }
            if let Some(proto) = self.collection_proto_override(self.get_set(sid).extra_props) {
                return self.get_inherited_prop(invoker, proto, pkey, receiver);
            }
            if let Some(value) = self.proto_own_data_prop(self.protos.set_proto, key) {
                return Ok(value);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.set_proto,
                receiver,
                pkey,
                None,
            );
        }

        if let Some(eid) = target.as_err_id() {
            if let Some(extra) = self.get_error(eid).extra_props
                && self.has_own_object_prop(extra, key)
            {
                return self.get_object_prop_invoker(invoker, extra, receiver, pkey, None);
            }
            let err = self.get_error(eid);
            if key == self.well_known.name {
                return Ok(JsValue::from_str_id(err.name));
            }
            if key == self.well_known.message {
                return Ok(JsValue::from_str_id(err.message));
            }
            if key == self.well_known.stack {
                let s = err.stack.join("\n");
                return Ok(JsValue::from_str_id(self.alloc_string(s)));
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.error_proto,
                receiver,
                pkey,
                None,
            );
        }

        self.get_object_prop_invoker(invoker, self.protos.object_proto, receiver, pkey, None)
    }

    /// The `TypeError` for a `[[Set]]` of the property `key` that returns `false`, which
    /// strict mode code (ECMA-262 PutValue) and `Set(O, P, V, true)` throw.
    #[cold]
    #[inline(never)]
    pub fn failed_assignment_error(&self, key: PropKey) -> JsError {
        JsError::type_error(format!(
            "Cannot assign to property '{}'",
            self.prop_key_display(key)
        ))
    }

    /// Returns the property key `key` as text for an error message.
    fn prop_key_display(&self, key: PropKey) -> String {
        match key {
            PropKey::Str(s) => self.get_str(s).to_owned(),
            PropKey::Sym(sym) => {
                let d = self
                    .get_symbol(sym)
                    .description
                    .map(|id| self.get_str(id))
                    .unwrap_or("");
                format!("Symbol({d})")
            }
        }
    }

    /// The `TypeError` for a `delete` of the property key value `key` that
    /// `[[Delete]]` rejects in strict mode code (ECMA-262 `delete` operator).
    #[cold]
    #[inline(never)]
    pub fn failed_delete_error_val(&mut self, key: JsValue) -> JsError {
        if key.is_object_like() {
            return JsError::type_error("Cannot delete property");
        }
        let pkey = self.to_prop_key(key);
        JsError::type_error(format!(
            "Cannot delete property '{}'",
            self.prop_key_display(pkey)
        ))
    }

    /// [`Self::failed_assignment_error`] for the property key value `key` of a computed
    /// member assignment. It does not convert an object key again.
    #[cold]
    #[inline(never)]
    pub fn failed_assignment_error_val(&mut self, key: JsValue) -> JsError {
        if key.is_object_like() {
            return JsError::type_error("Cannot assign to property");
        }
        let pkey = self.to_prop_key(key);
        self.failed_assignment_error(pkey)
    }

    /// ECMA-262 `Set(target, pkey, value, true)`: a property write that throws a `TypeError`
    /// when `[[Set]]` fails.
    pub fn set_prop_key_or_throw(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        pkey: PropKey,
        value: JsValue,
    ) -> JsResult<()> {
        if self.set_prop_key_invoker(invoker, target, pkey, value)? {
            Ok(())
        } else {
            Err(self.failed_assignment_error(pkey))
        }
    }

    /// Named property write with monomorphic inline cache and accessor setter invocation.
    #[inline]
    pub fn set_property_ic_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: StrId,
        value: JsValue,
        ic: &mut ShapeIc,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id() {
            if self.set_object_prop_ic_fast(oid, value, ic) {
                return Ok(true);
            }
            return self.set_object_prop_invoker(
                invoker,
                oid,
                target,
                PropKey::Str(key),
                value,
                Some(ic),
            );
        }
        self.set_prop_key_invoker(invoker, target, PropKey::Str(key), value)
    }

    /// Named property write with monomorphic inline cache.
    #[inline]
    pub fn set_property_ic(
        &mut self,
        target: JsValue,
        key: StrId,
        value: JsValue,
        ic: &mut ShapeIc,
    ) -> JsResult<bool> {
        self.set_property_ic_invoker(&mut NoopInvoker, target, key, value, ic)
    }

    /// Named property write without an inline cache.
    #[inline]
    pub fn set_property(&mut self, target: JsValue, key: StrId, value: JsValue) -> JsResult<bool> {
        self.set_prop_key_invoker(&mut NoopInvoker, target, PropKey::Str(key), value)
    }

    fn set_object_prop_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        obj_id: ObjId,
        receiver: JsValue,
        pkey: PropKey,
        value: JsValue,
        ic: Option<&mut ShapeIc>,
    ) -> JsResult<bool> {
        if let PropKey::Str(key) = pkey {
            let obj = self.get_object(obj_id);
            if obj.is_fast_shape() {
                let shape_id = obj.shape_id;
                if let Some(slot) = self.shapes.lookup_slot(shape_id, key) {
                    self.get_object_mut(obj_id).set_slot(slot as usize, value);
                    if let Some(cache) = ic {
                        cache.shape_id = shape_id;
                        cache.slot = slot;
                    }
                    return Ok(true);
                }
                let mut cur = obj.prototype;
                while let Some(pid) = cur.as_obj_id() {
                    let proto = self.get_object(pid);
                    if proto.may_intercept_proto_set_of(pkey) {
                        break;
                    }
                    cur = proto.prototype;
                }
                if cur.is_null() {
                    self.set_fast_shape_new_prop(obj_id, shape_id, key, value, ic);
                    return Ok(true);
                }
            }
        }
        if self.is_proxy_obj(obj_id) {
            return self.proxy_set(invoker, obj_id, pkey, value, receiver);
        }
        if self.is_module_namespace(obj_id) {
            // `[[Set]]` of a module namespace object always fails.
            return Ok(false);
        }
        // A mapped index of an arguments object is a writable data property, and its
        // parameter holds its value (ECMA-262 10.4.4.4 [[Set]]).
        if receiver == JsValue::from_obj_id(obj_id)
            && let Some(cell) = self.mapped_argument_cell(obj_id, pkey)
        {
            self.set_upvalue(cell, value);
        }
        if let PropKey::Str(key) = pkey
            && matches!(
                self.get_object(obj_id).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            )
            && let Some(num) = crate::binary::canonical_numeric_index_string(self.get_str(key))
        {
            return self.typed_array_set_canonical_index(invoker, obj_id, num, value);
        }
        if let PropKey::Str(key) = pkey
            && let Some(pid) = self.get_object(obj_id).prototype.as_obj_id()
            && self.typed_array_index_in_chain(pid, key)
        {
            return self.ordinary_set(invoker, JsValue::from_obj_id(obj_id), pkey, value, receiver);
        }
        // Check own or inherited property descriptor (for accessors or non-writable data props).
        if let Some((owner, attrs, _)) = self.lookup_prop_in_chain(obj_id, pkey) {
            match attrs.kind {
                PropKind::Accessor { set, .. } => {
                    if !self.is_callable_val(set) {
                        return Ok(false);
                    }
                    invoker.invoke(self, set, receiver, &[value])?;
                    return Ok(true);
                }
                PropKind::Data { writable: false } => {
                    let _ = owner;
                    return Ok(false);
                }
                PropKind::Data { writable: true } => {}
            }
        } else {
            let mut proto = self.get_object(obj_id).prototype;
            while let Some(pid) = proto.as_obj_id() {
                if self.is_proxy_obj(pid) {
                    // A Proxy prototype handles the write with its `[[Set]]`.
                    return self.ordinary_set(invoker, proto, pkey, value, receiver);
                }
                proto = self.get_object(pid).prototype;
            }
            if !proto.is_null() {
                return self.ordinary_set(invoker, proto, pkey, value, receiver);
            }
        }
        Ok(match pkey {
            PropKey::Str(key) => {
                if let Some(cache) = ic {
                    self.try_set_object_prop_ic(obj_id, key, value, cache)
                } else {
                    self.try_set_object_prop(obj_id, key, value)
                }
            }
            PropKey::Sym(sym) => self.set_object_symbol_prop(obj_id, sym, value),
        })
    }

    /// Returns whether the prototype chain that starts at `proto` holds a
    /// `TypedArray` and `key` is a canonical numeric string. The exotic `[[Set]]` of
    /// that `TypedArray` then handles a write of `key` that reaches it.
    fn typed_array_index_in_chain(&self, proto: ObjId, key: StrId) -> bool {
        let mut cur = Some(proto);
        while let Some(pid) = cur {
            let p = self.get_object(pid);
            if matches!(p.exotic(), Some(crate::exotic::ExoticObject::TypedArray(_))) {
                return crate::binary::canonical_numeric_index_string(self.get_str(key)).is_some();
            }
            cur = p.prototype.as_obj_id();
        }
        false
    }

    /// Unified property write for string or symbol keys with accessor setter support.
    pub fn set_prop_key_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        pkey: PropKey,
        value: JsValue,
    ) -> JsResult<bool> {
        if let Some(oid) = target.as_obj_id() {
            return self.set_object_prop_invoker(invoker, oid, target, pkey, value, None);
        }
        if target.is_nullish() {
            let key_desc = match pkey {
                PropKey::Str(s) => self.get_str(s).to_owned(),
                PropKey::Sym(sym) => {
                    let d = self
                        .get_symbol(sym)
                        .description
                        .map(|id| self.get_str(id))
                        .unwrap_or("");
                    format!("Symbol({d})")
                }
            };
            return Err(JsError::type_error(format!(
                "Cannot set properties of {} (setting '{}')",
                if target.is_null() {
                    "null"
                } else {
                    "undefined"
                },
                key_desc
            )));
        }

        if let Some(aid) = target.as_arr_id() {
            if let PropKey::Str(key) = pkey {
                if key == self.well_known.length {
                    // OrdinarySet rejects a non-writable `length` before it converts the
                    // value. The conversion can run user code that makes `length`
                    // non-writable; ArraySetLength then accepts only the current length.
                    let arr = self.get_array(aid);
                    if !arr.length_writable || arr.frozen {
                        return Ok(false);
                    }
                    let new_len = self.validate_array_length(invoker, value)?;
                    let arr = self.get_array(aid);
                    if !arr.length_writable || arr.frozen {
                        return Ok(new_len == arr.elements.len());
                    }
                    return Ok(self.set_array_length(aid, new_len));
                }
                if let Some(idx) =
                    crate::proxy_reflect::parse_canonical_array_index(self.get_str(key))
                {
                    if let Some(extra) = self.get_array(aid).extra_props
                        && let Some(attrs) = self.get_own_prop_attrs(extra, pkey)
                    {
                        match attrs.kind {
                            PropKind::Accessor { set, .. } => {
                                if !self.is_callable_val(set) {
                                    return Ok(false);
                                }
                                invoker.invoke(self, set, target, &[value])?;
                                return Ok(true);
                            }
                            PropKind::Data { writable: false } => return Ok(false),
                            PropKind::Data { writable: true } => {
                                if self.get_array(aid).frozen {
                                    return Ok(false);
                                }
                                self.force_set_own_raw_value(extra, pkey, value);
                            }
                        }
                    } else if self.get_array(aid).frozen {
                        return Ok(false);
                    }
                    let arr = self.get_array_mut(aid);
                    let grew = idx >= arr.elements.len();
                    if !arr.extensible && (grew || arr.elements[idx].is_empty()) {
                        return Ok(false);
                    }
                    if grew {
                        if !arr.length_writable {
                            return Ok(false);
                        }
                        self.resize_array_elements(aid, idx.saturating_add(1))?;
                    }
                    self.get_array_mut(aid).elements[idx] = value;
                    return Ok(true);
                }
            }
            if let Some(extra) = self.get_array(aid).extra_props
                && let Some(attrs) = self.get_own_prop_attrs(extra, pkey)
                && let PropKind::Accessor { set, .. } = attrs.kind
            {
                if !self.is_callable_val(set) {
                    return Ok(false);
                }
                invoker.invoke(self, set, target, &[value])?;
                return Ok(true);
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
            return self.set_object_prop_invoker(invoker, extra, target, pkey, value, None);
        }

        if let Some(fid) = target.as_func_id() {
            if let PropKey::Str(key) = pkey
                && self.is_builtin_closure_prototype(fid, key)
            {
                if !self.get_closure(fid).prototype_writable {
                    return Ok(false);
                }
                self.set_closure_prototype_value(fid, value);
                return Ok(true);
            }
            if let PropKey::Str(key) = pkey
                && self.is_builtin_fn_prop(target, key)
            {
                return Ok(false);
            }
            let extra = self.get_closure(fid).extra_props;
            if let Some(done) =
                self.set_inherited_function_prop(invoker, extra, target, pkey, value)?
            {
                return Ok(done);
            }
            let extra = match self.get_closure(fid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_closure_mut(fid).extra_props = Some(id);
                    id
                }
            };
            return self.set_object_prop_invoker(invoker, extra, target, pkey, value, None);
        }

        if let Some(mid) = target.as_map_id() {
            let extra = self.get_map(mid).extra_props;
            if let Some(done) = self.set_inherited_collection_prop(
                invoker,
                extra,
                self.protos.map_proto,
                target,
                pkey,
                value,
            )? {
                return Ok(done);
            }
            let extra = match self.get_map(mid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_map_mut(mid).extra_props = Some(id);
                    id
                }
            };
            return self.set_object_prop_invoker(invoker, extra, target, pkey, value, None);
        }

        if let Some(sid) = target.as_set_id() {
            let extra = self.get_set(sid).extra_props;
            if let Some(done) = self.set_inherited_collection_prop(
                invoker,
                extra,
                self.protos.set_proto,
                target,
                pkey,
                value,
            )? {
                return Ok(done);
            }
            let extra = match self.get_set(sid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_set_mut(sid).extra_props = Some(id);
                    id
                }
            };
            return self.set_object_prop_invoker(invoker, extra, target, pkey, value, None);
        }

        if let Some(eid) = target.as_err_id() {
            let extra = match self.get_error(eid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_error_mut(eid).extra_props = Some(id);
                    id
                }
            };
            return self.set_object_prop_invoker(invoker, extra, target, pkey, value, None);
        }

        if let Some(nid) = target.as_native_fn_id() {
            if let PropKey::Str(key) = pkey
                && self.is_builtin_fn_prop(target, key)
            {
                return Ok(false);
            }
            let extra = self.native_fn(nid).extra_props;
            if let Some(done) =
                self.set_inherited_function_prop(invoker, extra, target, pkey, value)?
            {
                return Ok(done);
            }
            let extra = match self.native_fn(nid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.native_fn_mut(nid).extra_props = Some(id);
                    id
                }
            };
            return self.set_object_prop_invoker(invoker, extra, target, pkey, value, None);
        }

        // A primitive base: OrdinarySet on its prototype with the primitive as the
        // receiver. Only an inherited setter can handle the write, because a primitive
        // cannot get own properties.
        let proto = if let Some(sid) = target.as_str_id() {
            if let PropKey::Str(key) = pkey
                && (key == self.well_known.length
                    || crate::proxy_reflect::parse_canonical_array_index(self.get_str(key))
                        .is_some_and(|idx| idx < self.string_utf16_len(sid)))
            {
                // The `length` and index properties of a string are not writable.
                return Ok(false);
            }
            self.protos.string_proto
        } else if target.is_number() {
            self.protos.number_proto
        } else if target.is_bool() {
            self.protos.boolean_proto
        } else if target.is_bigint() {
            self.protos.bigint_proto
        } else if target.is_symbol() {
            self.protos.symbol_proto
        } else {
            return Ok(false);
        };
        self.ordinary_set(invoker, JsValue::from_obj_id(proto), pkey, value, target)
    }

    /// Applies an inherited setter or non-writable data property for a write of `pkey`
    /// to the `Map` or `Set` `receiver`, whose ordinary own properties are in `extra`.
    /// A collection without a prototype override inherits from `proto`, but `extra`
    /// inherits from `Object.prototype`. For example, `map.size = 1` must respect the
    /// setter-less `Map.prototype.size` accessor. Returns the result of the write when it
    /// is done here, and `None` when the caller must write an own property.
    fn set_inherited_collection_prop(
        &mut self,
        invoker: &mut dyn JsInvoker,
        extra: Option<ObjId>,
        proto: ObjId,
        receiver: JsValue,
        pkey: PropKey,
        value: JsValue,
    ) -> JsResult<Option<bool>> {
        if self.collection_proto_override(extra).is_some()
            || extra.is_some_and(|extra| self.get_own_prop_attrs(extra, pkey).is_some())
        {
            return Ok(None);
        }
        let mut cur = Some(proto);
        let mut may_intercept = false;
        while let Some(pid) = cur {
            let obj = self.get_object(pid);
            if obj.may_intercept_proto_set_of(pkey) {
                may_intercept = true;
                break;
            }
            if !obj.prototype.is_object() && !obj.prototype.is_null() {
                may_intercept = true;
                break;
            }
            cur = obj.prototype.as_obj_id();
        }
        if !may_intercept {
            return Ok(None);
        }
        self.ordinary_set(invoker, JsValue::from_obj_id(proto), pkey, value, receiver)
            .map(Some)
    }

    /// Reads `pkey` from `proto`, the prototype override of a function or collection.
    fn get_inherited_prop(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proto: JsValue,
        pkey: PropKey,
        receiver: JsValue,
    ) -> JsResult<JsValue> {
        if proto.is_null() {
            return Ok(JsValue::UNDEFINED);
        }
        self.get_prop_key_with_receiver_invoker(invoker, proto, pkey, receiver)
    }

    /// Applies an inherited setter or non-writable data property for a write of `pkey`
    /// to the closure or native function `receiver`, whose ordinary own properties are
    /// in `extra`. The prototype of a function is `Function.prototype` or its
    /// `[[Prototype]]` override, but `extra` inherits from `Object.prototype`, so the
    /// function prototype chain is checked here.
    /// For example, after `delete f.name`, `f.name = "x"` must respect the
    /// non-writable `Function.prototype.name`. Returns the result of the write when it is
    /// done here, and `None` when the caller must write an own property.
    fn set_inherited_function_prop(
        &mut self,
        invoker: &mut dyn JsInvoker,
        extra: Option<ObjId>,
        receiver: JsValue,
        pkey: PropKey,
        value: JsValue,
    ) -> JsResult<Option<bool>> {
        if extra.is_some_and(|extra| self.get_own_prop_attrs(extra, pkey).is_some()) {
            return Ok(None);
        }
        if let Some(proto) = self.function_proto_override(receiver) {
            // With a null prototype, nothing is inherited. Write an own property
            // directly, because `extra` inherits from `Object.prototype`.
            if proto.is_null() {
                return self
                    .ordinary_set_on_receiver(invoker, receiver, pkey, value)
                    .map(Some);
            }
            return self
                .ordinary_set(invoker, proto, pkey, value, receiver)
                .map(Some);
        }
        let function_proto = self.protos.function_proto;
        let mut cur = Some(function_proto);
        let mut may_intercept = false;
        while let Some(pid) = cur {
            let proto = self.get_object(pid);
            if proto.may_intercept_proto_set_of(pkey) {
                may_intercept = true;
                break;
            }
            if !proto.prototype.is_object() && !proto.prototype.is_null() {
                return self
                    .ordinary_set(
                        invoker,
                        JsValue::from_obj_id(function_proto),
                        pkey,
                        value,
                        receiver,
                    )
                    .map(Some);
            }
            cur = proto.prototype.as_obj_id();
        }
        if !may_intercept {
            return Ok(None);
        }
        let Some((_, attrs, _)) = self.lookup_prop_in_chain(function_proto, pkey) else {
            return Ok(None);
        };
        match attrs.kind {
            PropKind::Accessor { set, .. } => {
                if !self.is_callable_val(set) {
                    return Ok(Some(false));
                }
                invoker.invoke(self, set, receiver, &[value])?;
                Ok(Some(true))
            }
            PropKind::Data { writable: false } => Ok(Some(false)),
            PropKind::Data { writable: true } => Ok(None),
        }
    }

    /// Indexed / computed property read (`target[key]`) with getter/symbol support.
    #[inline]
    pub fn get_element_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: JsValue,
    ) -> JsResult<JsValue> {
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
            && self.get_array(aid).extra_props.is_none()
        {
            let elems = &self.get_array(aid).elements;
            if let Some(&v) = elems.get(idx as usize)
                && !v.is_empty()
            {
                return Ok(v);
            }
            let pkey = self.to_prop_key(key);
            if let PropKey::Str(k) = pkey
                && let Some(extra) = self.get_array(aid).extra_props
                && self.has_own_object_prop(extra, k)
            {
                return self.get_object_prop_invoker(invoker, extra, target, pkey, None);
            }
            return self.get_object_prop_invoker(
                invoker,
                self.protos.array_proto,
                target,
                pkey,
                None,
            );
        }
        if let Some(sid) = target.as_str_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
        {
            return Ok(self.string_char_at_value(sid, idx as usize));
        }
        if let Some(oid) = target.as_obj_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
            && matches!(
                self.get_object(oid).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            )
        {
            return Ok(self.typed_array_get_elem(oid, idx as usize));
        }
        if key.is_object_like() && !target.is_nullish() {
            let key = self.element_key_to_primitive(invoker, key, [target, JsValue::UNDEFINED])?;
            return self.get_element_invoker(invoker, target, key);
        }
        let pkey = self.to_prop_key(key);
        self.get_prop_key_invoker(invoker, target, pkey)
    }

    /// Returns the key of the computed member reference `target[key]` with the
    /// user code of `ToPropertyKey` applied: an object `key` is converted with
    /// `ToPrimitive` when `target` is not `null` or `undefined`. Other keys are
    /// returned unchanged, because a property access converts a primitive key
    /// without running user code.
    pub fn to_elem_key_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: JsValue,
    ) -> JsResult<JsValue> {
        if !key.is_object_like() || target.is_nullish() {
            return Ok(key);
        }
        self.element_key_to_primitive(invoker, key, [target, JsValue::UNDEFINED])
    }

    /// Converts the object key `key` of a computed member access with
    /// `ToPrimitive` (the object step of ECMA-262 ToPropertyKey), rooting the
    /// `roots` values across the user code that the conversion runs.
    #[cold]
    #[inline(never)]
    fn element_key_to_primitive(
        &mut self,
        invoker: &mut dyn JsInvoker,
        key: JsValue,
        roots: [JsValue; 2],
    ) -> JsResult<JsValue> {
        let mark = self.push_gc_roots(&roots);
        let res = self.to_primitive(invoker, key, PrimitiveHint::String);
        self.truncate_gc_roots(mark);
        res
    }

    /// Indexed / computed property read (`target[key]`).
    #[inline]
    pub fn get_element(&mut self, target: JsValue, key: JsValue) -> JsResult<JsValue> {
        self.get_element_invoker(&mut NoopInvoker, target, key)
    }

    /// Indexed / computed property write (`target[key] = value`) with setter/symbol support.
    #[inline]
    pub fn set_element_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: JsValue,
        value: JsValue,
    ) -> JsResult<bool> {
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
            && self.get_array(aid).extra_props.is_none()
        {
            let i = idx as usize;
            let arr = self.get_array_mut(aid);
            if arr.frozen {
                return Ok(false);
            }
            // An array without `extra_props` is extensible.
            if i < arr.elements.len() {
                arr.elements[i] = value;
            } else if arr.length_writable {
                self.resize_array_elements(aid, i + 1)?;
                self.get_array_mut(aid).elements[i] = value;
            } else {
                return Ok(false);
            }
            return Ok(true);
        }
        if let Some(oid) = target.as_obj_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
            && matches!(
                self.get_object(oid).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            )
        {
            return self.typed_array_set_elem(invoker, oid, idx as usize, value);
        }
        if key.is_object_like() && !target.is_nullish() {
            let key = self.element_key_to_primitive(invoker, key, [target, value])?;
            return self.set_element_invoker(invoker, target, key, value);
        }
        let pkey = self.to_prop_key(key);
        self.set_prop_key_invoker(invoker, target, pkey, value)
    }

    /// Indexed / computed property write (`target[key] = value`).
    #[inline]
    pub fn set_element(&mut self, target: JsValue, key: JsValue, value: JsValue) -> JsResult<bool> {
        self.set_element_invoker(&mut NoopInvoker, target, key, value)
    }

    /// Evaluates `key in target`, dispatching through `Proxy` `has` trap when applicable.
    pub fn has_property_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: JsValue,
    ) -> JsResult<bool> {
        if key.is_object_like() && target.is_object_like() {
            let key = self.element_key_to_primitive(invoker, key, [target, JsValue::UNDEFINED])?;
            return self.has_property_invoker(invoker, target, key);
        }
        if let Some(oid) = target.as_obj_id()
            && self.is_proxy_obj(oid)
        {
            let pkey = self.to_prop_key(key);
            return self.proxy_has(invoker, oid, pkey);
        }
        self.ordinary_has_property(invoker, target, key)
    }

    /// Evaluates `key in target` without a host invoker, so a Proxy trap on the
    /// prototype chain of a function cannot run.
    pub fn has_property(&mut self, target: JsValue, key: JsValue) -> JsResult<bool> {
        self.has_property_invoker(&mut crate::heap::NoopInvoker, target, key)
    }

    /// Evaluates `key in target` for a `target` that is not a Proxy. `key` is a
    /// primitive.
    fn ordinary_has_property(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: JsValue,
    ) -> JsResult<bool> {
        if !target.is_object_like() {
            return Err(JsError::type_error(
                "Cannot use 'in' operator to search in non-object",
            ));
        }
        if let Some(sym) = key.as_sym_id() {
            if let Some(oid) = target.as_obj_id() {
                return self.has_object_key(invoker, oid, PropKey::Sym(sym));
            }
            if let Some(aid) = target.as_arr_id() {
                if let Some(extra) = self.get_array(aid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return Ok(true);
                }
                if let Some(proto) = self.collection_proto_override(self.get_array(aid).extra_props)
                {
                    return self.has_inherited_prop(invoker, proto, key);
                }
                return Ok(self.has_object_symbol_prop(self.protos.array_proto, sym));
            }
            if let Some(fid) = target.as_func_id() {
                if let Some(extra) = self.get_closure(fid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return Ok(true);
                }
                if let Some(proto) = self.get_closure(fid).proto_override {
                    return self.has_inherited_prop(invoker, proto, key);
                }
                return Ok(self.has_object_symbol_prop(self.protos.function_proto, sym));
            }
            if let Some(mid) = target.as_map_id() {
                if let Some(extra) = self.get_map(mid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return Ok(true);
                }
                if let Some(proto) = self.collection_proto_override(self.get_map(mid).extra_props) {
                    return self.has_inherited_prop(invoker, proto, key);
                }
                return Ok(self.has_object_symbol_prop(self.protos.map_proto, sym));
            }
            if let Some(sid) = target.as_set_id() {
                if let Some(extra) = self.get_set(sid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return Ok(true);
                }
                if let Some(proto) = self.collection_proto_override(self.get_set(sid).extra_props) {
                    return self.has_inherited_prop(invoker, proto, key);
                }
                return Ok(self.has_object_symbol_prop(self.protos.set_proto, sym));
            }
            if let Some(eid) = target.as_err_id() {
                if let Some(extra) = self.get_error(eid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return Ok(true);
                }
                return Ok(self.has_object_symbol_prop(self.protos.error_proto, sym));
            }
            if let Some(nid) = target.as_native_fn_id() {
                if let Some(extra) = self.native_fn(nid).extra_props
                    && self.has_own_object_symbol_prop(extra, sym)
                {
                    return Ok(true);
                }
                if let Some(proto) = self.native_fn(nid).proto_override {
                    return self.has_inherited_prop(invoker, proto, key);
                }
                return Ok(self.has_object_symbol_prop(self.protos.function_proto, sym));
            }
            return Ok(false);
        }
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
        {
            let elems = &self.get_array(aid).elements;
            if (idx as usize) < elems.len() && !elems[idx as usize].is_empty() {
                return Ok(true);
            }
            let key_id = self.to_property_key(key);
            if let Some(extra) = self.get_array(aid).extra_props
                && self.has_own_object_prop(extra, key_id)
            {
                return Ok(true);
            }
            if let Some(proto) = self.collection_proto_override(self.get_array(aid).extra_props) {
                return self.has_inherited_prop(invoker, proto, key);
            }
            return Ok(self.has_object_prop(self.protos.array_proto, key_id));
        }
        let key_id = self.to_property_key(key);
        if let Some(oid) = target.as_obj_id() {
            if matches!(
                self.get_object(oid).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            ) && let Some(num) =
                crate::binary::canonical_numeric_index_string(self.get_str(key_id))
            {
                let Some(len) = self.typed_array_len_checked(oid) else {
                    return Ok(false);
                };
                return Ok(crate::binary::valid_integer_index(num, len).is_some());
            }
            self.module_namespace_evaluate_chain(invoker, oid, key_id)?;
            return self.has_object_key(invoker, oid, PropKey::Str(key_id));
        }
        if let Some(aid) = target.as_arr_id() {
            if key_id == self.well_known.length {
                return Ok(true);
            }
            if let Some(extra) = self.get_array(aid).extra_props
                && self.has_own_object_prop(extra, key_id)
            {
                return Ok(true);
            }
            if let Some(idx) =
                crate::proxy_reflect::parse_canonical_array_index(self.get_str(key_id))
            {
                let elems = &self.get_array(aid).elements;
                if idx < elems.len() && !elems[idx].is_empty() {
                    return Ok(true);
                }
            }
            if let Some(proto) = self.collection_proto_override(self.get_array(aid).extra_props) {
                return self.has_inherited_prop(invoker, proto, key);
            }
            return Ok(self.has_object_prop(self.protos.array_proto, key_id));
        }
        if let Some(mid) = target.as_map_id() {
            if let Some(extra) = self.get_map(mid).extra_props
                && self.has_own_object_prop(extra, key_id)
            {
                return Ok(true);
            }
            if let Some(proto) = self.collection_proto_override(self.get_map(mid).extra_props) {
                return self.has_inherited_prop(invoker, proto, key);
            }
            return Ok(self.has_object_prop(self.protos.map_proto, key_id));
        }
        if let Some(sid) = target.as_set_id() {
            if let Some(extra) = self.get_set(sid).extra_props
                && self.has_own_object_prop(extra, key_id)
            {
                return Ok(true);
            }
            if let Some(proto) = self.collection_proto_override(self.get_set(sid).extra_props) {
                return self.has_inherited_prop(invoker, proto, key);
            }
            return Ok(self.has_object_prop(self.protos.set_proto, key_id));
        }
        if let Some(eid) = target.as_err_id() {
            if key_id == self.well_known.name
                || key_id == self.well_known.message
                || key_id == self.well_known.stack
            {
                return Ok(true);
            }
            if let Some(extra) = self.get_error(eid).extra_props
                && self.has_own_object_prop(extra, key_id)
            {
                return Ok(true);
            }
            return Ok(self.has_object_prop(self.protos.error_proto, key_id));
        }
        if let Some(fid) = target.as_func_id() {
            if key_id == self.well_known.name
                || key_id == self.well_known.length
                || self.is_builtin_closure_prototype(fid, key_id)
            {
                return Ok(true);
            }
            if let Some(extra) = self.get_closure(fid).extra_props
                && self.has_own_object_prop(extra, key_id)
            {
                return Ok(true);
            }
            if let Some(proto) = self.get_closure(fid).proto_override {
                return self.has_inherited_prop(invoker, proto, JsValue::from_str_id(key_id));
            }
            return Ok(self.has_object_prop(self.protos.function_proto, key_id));
        }
        if let Some(nid) = target.as_native_fn_id() {
            if key_id == self.well_known.name || key_id == self.well_known.length {
                return Ok(true);
            }
            if let Some(extra) = self.native_fn(nid).extra_props
                && self.has_own_object_prop(extra, key_id)
            {
                return Ok(true);
            }
            if let Some(proto) = self.native_fn(nid).proto_override {
                return self.has_inherited_prop(invoker, proto, JsValue::from_str_id(key_id));
            }
            return Ok(self.has_object_prop(self.protos.function_proto, key_id));
        }
        Ok(false)
    }

    fn has_object_key(
        &mut self,
        invoker: &mut dyn JsInvoker,
        mut oid: ObjId,
        key: PropKey,
    ) -> JsResult<bool> {
        loop {
            let found = match key {
                PropKey::Str(s) => self.has_own_object_prop(oid, s),
                PropKey::Sym(s) => self.has_own_object_symbol_prop(oid, s),
            };
            if found {
                return Ok(true);
            }
            let proto = self.get_object(oid).prototype;
            let Some(next) = proto.as_obj_id() else {
                if proto.is_null() {
                    return Ok(false);
                }
                return self.has_property_invoker(invoker, proto, self.prop_key_to_js(key));
            };
            if self.is_proxy_obj(next) {
                return self.proxy_has(invoker, next, key);
            }
            oid = next;
        }
    }

    /// Evaluates `key in proto` for `proto`, the prototype override of a function or collection.
    fn has_inherited_prop(
        &mut self,
        invoker: &mut dyn JsInvoker,
        proto: JsValue,
        key: JsValue,
    ) -> JsResult<bool> {
        if proto.is_null() {
            return Ok(false);
        }
        self.has_property_invoker(invoker, proto, key)
    }

    /// Evaluates `delete target[key]`, dispatching through `Proxy` `deleteProperty` trap.
    pub fn delete_element_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: JsValue,
    ) -> JsResult<bool> {
        if target.is_nullish() {
            // ECMA-262 `delete`: ToObject(base) throws before the key is converted.
            let base = if target.is_null() {
                "null"
            } else {
                "undefined"
            };
            return Err(JsError::type_error(format!(
                "Cannot delete properties of {base}"
            )));
        }
        if key.is_object_like() {
            let key = self.element_key_to_primitive(invoker, key, [target, JsValue::UNDEFINED])?;
            return self.delete_element_invoker(invoker, target, key);
        }
        if let Some(oid) = target.as_obj_id()
            && self.is_proxy_obj(oid)
        {
            let pkey = self.to_prop_key(key);
            return self.proxy_delete(invoker, oid, pkey);
        }
        self.module_namespace_evaluate_key(invoker, target, key)?;
        Ok(self.delete_element(target, key))
    }

    /// Evaluates `delete target[key]`.
    pub fn delete_element(&mut self, target: JsValue, key: JsValue) -> bool {
        if let Some(sym) = key.as_sym_id() {
            if let Some(oid) = target.as_obj_id() {
                return self.delete_object_symbol_prop(oid, sym);
            }
            let extra = if let Some(aid) = target.as_arr_id() {
                if self.get_array(aid).frozen {
                    return false;
                }
                self.get_array(aid).extra_props
            } else if let Some(fid) = target.as_func_id() {
                self.get_closure(fid).extra_props
            } else if let Some(mid) = target.as_map_id() {
                self.get_map(mid).extra_props
            } else if let Some(sid) = target.as_set_id() {
                self.get_set(sid).extra_props
            } else if let Some(eid) = target.as_err_id() {
                self.get_error(eid).extra_props
            } else if let Some(nid) = target.as_native_fn_id() {
                self.native_fn(nid).extra_props
            } else {
                None
            };
            if let Some(extra) = extra {
                return self.delete_object_symbol_prop(extra, sym);
            }
            return true;
        }
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
            && self.get_array(aid).extra_props.is_none()
        {
            if self.get_array(aid).frozen {
                return false;
            }
            let arr = self.get_array_mut(aid);
            if (idx as usize) < arr.elements.len() {
                arr.elements[idx as usize] = JsValue::EMPTY;
            }
            return true;
        }
        let key_id = self.to_property_key(key);
        if let Some(aid) = target.as_arr_id() {
            if self.get_array(aid).frozen || key_id == self.well_known.length {
                return false;
            }
            if let Some(extra) = self.get_array(aid).extra_props
                && self.has_own_object_prop(extra, key_id)
                && !self.delete_object_prop(extra, key_id)
            {
                return false;
            }
            if let Some(idx) =
                crate::proxy_reflect::parse_canonical_array_index(self.get_str(key_id))
            {
                let arr = self.get_array_mut(aid);
                if idx < arr.elements.len() {
                    arr.elements[idx] = JsValue::EMPTY;
                }
            }
            return true;
        }
        if let Some(oid) = target.as_obj_id() {
            if matches!(
                self.get_object(oid).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            ) && let Some(num) =
                crate::binary::canonical_numeric_index_string(self.get_str(key_id))
            {
                let Some(len) = self.typed_array_len_checked(oid) else {
                    return true;
                };
                return crate::binary::valid_integer_index(num, len).is_none();
            }
            return self.delete_object_prop(oid, key_id);
        }
        if let Some(mid) = target.as_map_id() {
            if let Some(extra) = self.get_map(mid).extra_props {
                return self.delete_object_prop(extra, key_id);
            }
            return true;
        }
        if let Some(sid) = target.as_set_id() {
            if let Some(extra) = self.get_set(sid).extra_props {
                return self.delete_object_prop(extra, key_id);
            }
            return true;
        }
        if let Some(eid) = target.as_err_id() {
            if let Some(extra) = self.get_error(eid).extra_props {
                return self.delete_object_prop(extra, key_id);
            }
            return true;
        }
        if let Some(fid) = target.as_func_id() {
            if self.is_builtin_closure_prototype(fid, key_id) {
                // The built-in `prototype` property of a constructor or a generator
                // function is not configurable. Methods, async functions, and arrow
                // functions have no such property, so `prototype` is an ordinary
                // property on them.
                return false;
            }
            if self.fn_prop_slot(target, key_id).is_some() {
                if self.is_builtin_fn_prop(target, key_id) {
                    self.set_fn_prop_slot(target, key_id, FnNameSlot::Removed);
                    return true;
                }
                let deleted = self
                    .get_closure(fid)
                    .extra_props
                    .is_none_or(|extra| self.delete_object_prop(extra, key_id));
                if deleted {
                    self.set_fn_prop_slot(target, key_id, FnNameSlot::Removed);
                }
                return deleted;
            }
            if let Some(extra) = self.get_closure(fid).extra_props {
                return self.delete_object_prop(extra, key_id);
            }
            return true;
        }
        if let Some(nid) = target.as_native_fn_id() {
            if self.fn_prop_slot(target, key_id).is_some() {
                if self.is_builtin_fn_prop(target, key_id) {
                    self.set_fn_prop_slot(target, key_id, FnNameSlot::Removed);
                    return true;
                }
                let deleted = self
                    .native_fn(nid)
                    .extra_props
                    .is_none_or(|extra| self.delete_object_prop(extra, key_id));
                if deleted {
                    self.set_fn_prop_slot(target, key_id, FnNameSlot::Removed);
                }
                return deleted;
            }
            if let Some(extra) = self.native_fn(nid).extra_props {
                return self.delete_object_prop(extra, key_id);
            }
            return true;
        }
        if let Some(sid) = target.as_str_id() {
            // The `length` and index properties of a string are not configurable.
            return key_id != self.well_known.length
                && !crate::proxy_reflect::parse_canonical_array_index(self.get_str(key_id))
                    .is_some_and(|idx| idx < self.string_utf16_len(sid));
        }
        true
    }

    /// Evaluates `lhs instanceof rhs` (ECMA-262 `InstanceofOperator`).
    pub fn instance_of_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        lhs: JsValue,
        rhs: JsValue,
    ) -> JsResult<bool> {
        if !rhs.is_object_like() {
            return Err(JsError::type_error(
                "Right-hand side of 'instanceof' is not an object",
            ));
        }
        let has_inst_sym = self.well_known_symbols.has_instance;
        let has_inst = self.get_prop_key_invoker(invoker, rhs, PropKey::Sym(has_inst_sym))?;
        if has_inst.is_nullish() {
            if !self.is_callable_val(rhs) {
                return Err(JsError::type_error(
                    "Right-hand side of 'instanceof' is not callable",
                ));
            }
        } else if self.function_has_instance.is_none()
            || has_inst.as_native_fn_id() != self.function_has_instance
        {
            if !self.is_callable_val(has_inst) {
                return Err(JsError::type_error("@@hasInstance is not a function"));
            }
            let res = invoker.invoke(self, has_inst, rhs, &[lhs])?;
            return Ok(self.to_boolean(res));
        }
        // `%Function.prototype%[@@hasInstance]` runs `OrdinaryHasInstance`.
        self.ordinary_has_instance(invoker, lhs, rhs)
    }

    /// Evaluates `lhs instanceof rhs`.
    pub fn instance_of(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        self.ordinary_has_instance(&mut crate::heap::NoopInvoker, lhs, rhs)
    }

    /// Runs `OrdinaryHasInstance(rhs, lhs)` (ECMA-262 §7.3.21). The prototype
    /// chain walk runs the `getPrototypeOf` trap of a Proxy on the chain.
    pub(crate) fn ordinary_has_instance(
        &mut self,
        invoker: &mut dyn JsInvoker,
        lhs: JsValue,
        rhs: JsValue,
    ) -> JsResult<bool> {
        if !self.is_callable_val(rhs) {
            return Ok(false);
        }
        if let Some(oid) = rhs.as_obj_id()
            && let Some(crate::exotic::ExoticObject::BoundFunction(bf)) =
                self.get_object(oid).exotic()
        {
            let target = bf.target;
            return self.instance_of_invoker(invoker, lhs, target);
        }
        if !lhs.is_object_like() {
            return Ok(false);
        }
        // A closure without a built-in `prototype` property (a method or an async
        // function) can still have an ordinary `prototype` property.
        let target_proto = if let Some(fid) = rhs.as_func_id()
            && self.get_closure(fid).has_prototype
        {
            match self.get_closure(fid).prototype_value {
                // OrdinaryHasInstance requires an object `prototype`.
                Some(value) if !value.is_object_like() => {
                    return Err(JsError::type_error(
                        "Function has non-object prototype in instanceof check",
                    ));
                }
                // A function or a proxy can be in the chain of another function.
                Some(value) => value,
                None => JsValue::from_obj_id(self.closure_prototype(fid)),
            }
        } else {
            let root_mark = self.push_gc_root(lhs);
            let p = self.get_property_invoker(invoker, rhs, self.well_known.prototype);
            self.truncate_gc_roots(root_mark);
            let p = p?;
            if !p.is_object_like() {
                return Err(JsError::type_error(
                    "Function has non-object prototype in instanceof check",
                ));
            }
            p
        };

        // The chain of a function can hold other functions and proxies before it
        // reaches an ordinary object. Walk without traps until a Proxy appears.
        let mut cur = lhs;
        loop {
            if cur.as_obj_id().is_some_and(|oid| self.is_proxy_obj(oid)) {
                return self.has_instance_through_proxy(invoker, cur, target_proto);
            }
            cur = self.ordinary_prototype_of(cur);
            if cur.is_null() {
                return Ok(false);
            }
            if cur == target_proto {
                return Ok(true);
            }
        }
    }

    /// Continues the `OrdinaryHasInstance` chain walk at `start`, a Proxy, with
    /// `[[GetPrototypeOf]]`.
    #[cold]
    fn has_instance_through_proxy(
        &mut self,
        invoker: &mut dyn JsInvoker,
        start: JsValue,
        target_proto: JsValue,
    ) -> JsResult<bool> {
        let root_mark = self.push_gc_root(target_proto);
        self.push_gc_root(start);
        let res = (|| -> JsResult<bool> {
            let mut cur = start;
            loop {
                cur = self.get_prototype_of_val(invoker, cur)?;
                if cur.is_null() {
                    return Ok(false);
                }
                if cur == target_proto {
                    return Ok(true);
                }
                // A Proxy trap can return an object that nothing else holds.
                self.push_gc_root(cur);
            }
        })();
        self.truncate_gc_roots(root_mark);
        res
    }

    pub(crate) fn string_char_at_value(&mut self, sid: StrId, idx: usize) -> JsValue {
        let s = self.get_string(sid);
        if s.is_ascii() {
            let bytes = s.as_bytes();
            if idx < bytes.len() {
                let ch = bytes[idx] as char;
                let mut buf = [0u8; 4];
                let slice = ch.encode_utf8(&mut buf);
                return JsValue::from_str_id(self.intern(slice));
            }
            return JsValue::UNDEFINED;
        }
        let unit = match self.unpaired_units(sid) {
            Some(units) => units.get(idx).copied(),
            None => self.string_code_unit_at(sid, idx),
        };
        match unit {
            Some(u) => JsValue::from_str_id(self.alloc_utf16(&[u])),
            None => JsValue::UNDEFINED,
        }
    }
}

/// Parses a trimmed JavaScript numeric string per ECMA-262 `StringNumericLiteral`.
pub fn parse_js_number_str(raw: &str) -> f64 {
    let s = raw.trim_matches(crate::string_proto::is_js_whitespace);
    if s.is_empty() {
        return 0.0;
    }
    if s == "Infinity" || s == "+Infinity" {
        return f64::INFINITY;
    }
    if s == "-Infinity" {
        return f64::NEG_INFINITY;
    }
    let radix = match s.as_bytes() {
        [b'0', b'x' | b'X', ..] => 16,
        [b'0', b'b' | b'B', ..] => 2,
        [b'0', b'o' | b'O', ..] => 8,
        _ => {
            // `str::parse` also accepts `inf`, `infinity`, and `nan`, which are not
            // a `StrDecimalLiteral`.
            let unsigned = s.strip_prefix(['+', '-']).unwrap_or(s);
            if !unsigned.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
                return f64::NAN;
            }
            return s.parse::<f64>().unwrap_or(f64::NAN);
        }
    };
    let digits = &s[2..];
    if !digits.chars().all(|c| c.is_digit(radix)) {
        return f64::NAN;
    }
    if let Ok(n) = u64::from_str_radix(digits, radix) {
        return n as f64;
    }
    BigInt::parse_bytes(digits.as_bytes(), radix)
        .and_then(|n| n.to_f64())
        .unwrap_or(f64::NAN)
}

/// Parses a JavaScript string into a `BigInt` per ECMA-262 `StringToBigInt`.
pub fn parse_js_bigint_str(raw: &str) -> Option<BigInt> {
    let s = raw.trim_matches(crate::string_proto::is_js_whitespace);
    if s.is_empty() {
        return Some(BigInt::zero());
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return BigInt::parse_bytes(hex.as_bytes(), 16);
    }
    if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        return BigInt::parse_bytes(bin.as_bytes(), 2);
    }
    if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        return BigInt::parse_bytes(oct.as_bytes(), 8);
    }
    let (neg, digits) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let bi = BigInt::parse_bytes(digits.as_bytes(), 10)?;
    Some(if neg { -bi } else { bi })
}

/// Exact mathematical equality between a `BigInt` and an IEEE-754 `f64`.
pub fn bigint_eq_f64(bi: &BigInt, n: f64) -> bool {
    if !n.is_finite() || n.fract() != 0.0 {
        return false;
    }
    bigint_cmp_f64(bi, n) == Some(Ordering::Equal)
}

/// Exact mathematical comparison between a `BigInt` and an IEEE-754 `f64`.
/// Returns `None` if `n` is `NaN`.
pub fn bigint_cmp_f64(bi: &BigInt, n: f64) -> Option<Ordering> {
    if n.is_nan() {
        return None;
    }
    if n.is_infinite() {
        return Some(if n.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    if n == 0.0 {
        return Some(bi.cmp(&BigInt::zero()));
    }
    let bits = n.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let mant_bits = bits & 0x000f_ffff_ffff_ffff;
    if exp_bits == 0 {
        // Subnormal: |n| < 1
        return Some(if bi.is_zero() {
            if neg {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        } else if bi.is_positive() {
            Ordering::Greater
        } else {
            Ordering::Less
        });
    }
    let exp = exp_bits - 1023 - 52;
    let sig = BigInt::from(mant_bits | (1u64 << 52));
    if exp >= 0 {
        let exact = sig << (exp as usize);
        let target = if neg { -exact } else { exact };
        Some(bi.cmp(&target))
    } else {
        // n = (-1)^neg * sig / 2^(-exp), compare bi * 2^(-exp) with (-1)^neg * sig
        let shift = (-exp) as usize;
        let scaled_bi = bi << shift;
        let target = if neg { -sig } else { sig };
        Some(scaled_bi.cmp(&target))
    }
}
