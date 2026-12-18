//! ECMAScript abstract and runtime value operations on `Heap`.

use sje_value::{JsValue, StrId, format_js_i32, format_js_number, to_int32, to_uint32};

use crate::{
    error::{JsError, JsResult},
    heap::Heap,
    shape::ShapeIc,
};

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
        true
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
        if let Some(aid) = val.as_arr_id() {
            let elems = &self.get_array(aid).elements;
            if elems.is_empty() {
                return 0.0;
            }
            if elems.len() == 1 {
                let first = elems[0];
                if first.is_nullish() {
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

    /// Evaluates ECMAScript `ToString` into an owned Rust `String`.
    pub fn value_to_string(&self, val: JsValue) -> String {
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
            let elems = &self.get_array(aid).elements;
            let mut out = String::new();
            for (idx, &el) in elems.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if !el.is_nullish() && !el.is_empty() {
                    out.push_str(&self.value_to_string(el));
                }
            }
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
        if val.is_map() {
            return "[object Map]".to_owned();
        }
        if val.is_set() {
            return "[object Set]".to_owned();
        }
        "[object Object]".to_owned()
    }

    /// Formats a value for `console.log` readability.
    pub fn format_console_value(&self, val: JsValue, depth: usize) -> String {
        if let Some(sid) = val.as_str_id() {
            return self.get_str(sid).to_owned();
        }
        if depth > 4 {
            return "[Object]".to_owned();
        }
        if let Some(aid) = val.as_arr_id() {
            let elems = &self.get_array(aid).elements;
            let mut out = String::from("[ ");
            for (idx, &el) in elems.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                if let Some(sid) = el.as_str_id() {
                    out.push('\'');
                    out.push_str(self.get_str(sid));
                    out.push('\'');
                } else {
                    out.push_str(&self.format_console_value(el, depth + 1));
                }
            }
            out.push_str(" ]");
            return out;
        }
        if let Some(oid) = val.as_obj_id() {
            let keys = self.object_own_keys(oid);
            if keys.is_empty() {
                return "{}".to_owned();
            }
            let mut out = String::from("{ ");
            for (idx, key) in keys.into_iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(self.get_str(key));
                out.push_str(": ");
                let v = self.get_object_prop(oid, key);
                if let Some(sid) = v.as_str_id() {
                    out.push('\'');
                    out.push_str(self.get_str(sid));
                    out.push('\'');
                } else {
                    out.push_str(&self.format_console_value(v, depth + 1));
                }
            }
            out.push_str(" }");
            return out;
        }
        self.value_to_string(val)
    }

    /// Converts a `JsValue` into an interned property key `StrId`.
    #[inline]
    pub fn to_property_key(&mut self, val: JsValue) -> StrId {
        if let Some(sid) = val.as_str_id() {
            if self.get_string(sid).interned {
                return sid;
            }
            let owned = self.get_str(sid).to_owned();
            return self.intern(&owned);
        }
        let s = self.value_to_string(val);
        self.intern(&s)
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
        false
    }

    /// Abstract equality (`==`).
    pub fn abstract_eq(&self, a: JsValue, b: JsValue) -> bool {
        if let Some(res) = a.strict_eq_fast(b)
            && (a.is_number() && b.is_number()
                || a.is_bool() && b.is_bool()
                || a.is_object_like() && b.is_object_like()
                || a.is_undefined() && b.is_undefined()
                || a.is_null() && b.is_null())
        {
            return res;
        }
        if a.is_nullish() && b.is_nullish() {
            return true;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.strings_eq(sa, sb);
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

    /// Evaluates JavaScript `+` operator (numeric addition or string concatenation).
    #[inline]
    pub fn add(&mut self, a: JsValue, b: JsValue) -> JsValue {
        if a.is_number() && b.is_number() {
            return a.add_numbers(b);
        }
        if a.is_string() || b.is_string() || a.is_object_like() || b.is_object_like() {
            let sa = self.value_to_string(a);
            let sb = self.value_to_string(b);
            let mut out = String::with_capacity(sa.len() + sb.len());
            out.push_str(&sa);
            out.push_str(&sb);
            let id = self.alloc_string(out);
            return JsValue::from_str_id(id);
        }
        let na = self.to_number(a);
        let nb = self.to_number(b);
        JsValue::from_number(na + nb)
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

    /// Evaluates JavaScript `<` relational comparison.
    #[inline]
    pub fn less_than(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_i32() && b.is_i32() {
            return a.as_i32_unchecked() < b.as_i32_unchecked();
        }
        if a.is_number() && b.is_number() {
            return a.as_number().unwrap() < b.as_number().unwrap();
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.get_str(sa) < self.get_str(sb);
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
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.get_str(sa) <= self.get_str(sb);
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

    /// Named property read with monomorphic inline cache.
    #[inline]
    pub fn get_property_ic(
        &mut self,
        target: JsValue,
        key: StrId,
        ic: &mut ShapeIc,
    ) -> JsResult<JsValue> {
        if let Some(oid) = target.as_obj_id() {
            return Ok(self.get_object_prop_ic(oid, key, ic));
        }
        self.get_property_slow(target, key)
    }

    /// Named property read without an inline cache.
    #[inline]
    pub fn get_property(&mut self, target: JsValue, key: StrId) -> JsResult<JsValue> {
        if let Some(oid) = target.as_obj_id() {
            return Ok(self.get_object_prop(oid, key));
        }
        self.get_property_slow(target, key)
    }

    fn get_property_slow(&mut self, target: JsValue, key: StrId) -> JsResult<JsValue> {
        if target.is_nullish() {
            return Err(JsError::type_error(format!(
                "Cannot read properties of {} (reading '{}')",
                if target.is_null() {
                    "null"
                } else {
                    "undefined"
                },
                self.get_str(key)
            )));
        }

        if let Some(aid) = target.as_arr_id() {
            if key == self.well_known.length {
                let len = self.get_array(aid).elements.len();
                return Ok(JsValue::from_number(len as f64));
            }
            if let Some(&method) = self.array_methods.get(&key) {
                return Ok(JsValue::from_native_fn_id(method));
            }
            if let Some(extra) = self.get_array(aid).extra_props {
                let v = self.get_object_prop(extra, key);
                if !v.is_undefined() {
                    return Ok(v);
                }
            }
            if let Ok(idx) = self.get_str(key).parse::<usize>() {
                let elems = &self.get_array(aid).elements;
                return Ok(elems.get(idx).copied().unwrap_or(JsValue::UNDEFINED));
            }
            return Ok(self.get_object_prop(self.protos.array_proto, key));
        }

        if let Some(sid) = target.as_str_id() {
            if key == self.well_known.length {
                let len = self.get_string(sid).utf16_len();
                return Ok(JsValue::from_number(len as f64));
            }
            if let Some(&method) = self.string_methods.get(&key) {
                return Ok(JsValue::from_native_fn_id(method));
            }
            if let Ok(idx) = self.get_str(key).parse::<usize>() {
                return Ok(self.string_char_at_value(sid, idx));
            }
            return Ok(self.get_object_prop(self.protos.string_proto, key));
        }

        if target.is_number() {
            if let Some(&method) = self.number_methods.get(&key) {
                return Ok(JsValue::from_native_fn_id(method));
            }
            return Ok(self.get_object_prop(self.protos.number_proto, key));
        }

        if let Some(fid) = target.as_func_id() {
            if key == self.well_known.prototype {
                let proto = self.closure_prototype(fid);
                return Ok(JsValue::from_obj_id(proto));
            }
            if key == self.well_known.name {
                return Ok(JsValue::from_str_id(self.get_closure(fid).name));
            }
            if key == self.well_known.length {
                return Ok(JsValue::from_i32(self.get_closure(fid).arity as i32));
            }
            if let Some(extra) = self.get_closure(fid).extra_props {
                let v = self.get_object_prop(extra, key);
                if !v.is_undefined() {
                    return Ok(v);
                }
            }
            if let Some(&method) = self.function_methods.get(&key) {
                return Ok(JsValue::from_native_fn_id(method));
            }
            return Ok(self.get_object_prop(self.protos.function_proto, key));
        }

        if let Some(nid) = target.as_native_fn_id() {
            if key == self.well_known.name {
                return Ok(JsValue::from_str_id(self.native_fn(nid).name));
            }
            if key == self.well_known.length {
                return Ok(JsValue::from_i32(self.native_fn(nid).arity as i32));
            }
            if let Some(&method) = self.function_methods.get(&key) {
                return Ok(JsValue::from_native_fn_id(method));
            }
            return Ok(self.get_object_prop(self.protos.function_proto, key));
        }

        if let Some(mid) = target.as_map_id() {
            if key == self.well_known.size {
                return Ok(JsValue::from_number(self.get_map(mid).len as f64));
            }
            if let Some(&method) = self.map_methods.get(&key) {
                return Ok(JsValue::from_native_fn_id(method));
            }
            return Ok(self.get_object_prop(self.protos.map_proto, key));
        }

        if let Some(sid) = target.as_set_id() {
            if key == self.well_known.size {
                return Ok(JsValue::from_number(self.get_set(sid).len as f64));
            }
            if let Some(&method) = self.set_methods.get(&key) {
                return Ok(JsValue::from_native_fn_id(method));
            }
            return Ok(self.get_object_prop(self.protos.set_proto, key));
        }

        if let Some(eid) = target.as_err_id() {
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
            return Ok(self.get_object_prop(self.protos.error_proto, key));
        }

        Ok(self.get_object_prop(self.protos.object_proto, key))
    }

    /// Named property write with monomorphic inline cache.
    #[inline]
    pub fn set_property_ic(
        &mut self,
        target: JsValue,
        key: StrId,
        value: JsValue,
        ic: &mut ShapeIc,
    ) -> JsResult<()> {
        if let Some(oid) = target.as_obj_id() {
            self.set_object_prop_ic(oid, key, value, ic);
            return Ok(());
        }
        self.set_property_slow(target, key, value)
    }

    /// Named property write without an inline cache.
    #[inline]
    pub fn set_property(&mut self, target: JsValue, key: StrId, value: JsValue) -> JsResult<()> {
        if let Some(oid) = target.as_obj_id() {
            self.set_object_prop(oid, key, value);
            return Ok(());
        }
        self.set_property_slow(target, key, value)
    }

    fn set_property_slow(&mut self, target: JsValue, key: StrId, value: JsValue) -> JsResult<()> {
        if target.is_nullish() {
            return Err(JsError::type_error(format!(
                "Cannot set properties of {} (setting '{}')",
                if target.is_null() {
                    "null"
                } else {
                    "undefined"
                },
                self.get_str(key)
            )));
        }

        if let Some(aid) = target.as_arr_id() {
            if key == self.well_known.length {
                let new_len = self.to_uint32_val(value) as usize;
                self.get_array_mut(aid)
                    .elements
                    .resize(new_len, JsValue::UNDEFINED);
                self.sync_array_view(aid);
                return Ok(());
            }
            if let Ok(idx) = self.get_str(key).parse::<usize>() {
                let arr = self.get_array_mut(aid);
                let grew = idx >= arr.elements.len();
                if grew {
                    arr.elements.resize(idx + 1, JsValue::UNDEFINED);
                }
                arr.elements[idx] = value;
                if grew {
                    self.sync_array_view(aid);
                }
                return Ok(());
            }
            let extra = match self.get_array(aid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_array_mut(aid).extra_props = Some(id);
                    id
                }
            };
            self.set_object_prop(extra, key, value);
            return Ok(());
        }

        if let Some(fid) = target.as_func_id() {
            if key == self.well_known.prototype
                && let Some(proto_id) = value.as_obj_id()
            {
                self.get_closure_mut(fid).prototype = Some(proto_id);
                return Ok(());
            }
            let extra = match self.get_closure(fid).extra_props {
                Some(id) => id,
                None => {
                    let id = self.alloc_object();
                    self.get_closure_mut(fid).extra_props = Some(id);
                    id
                }
            };
            self.set_object_prop(extra, key, value);
            return Ok(());
        }

        Ok(())
    }

    /// Indexed / computed property read (`target[key]`).
    #[inline]
    pub fn get_element(&mut self, target: JsValue, key: JsValue) -> JsResult<JsValue> {
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
        {
            let elems = &self.get_array(aid).elements;
            return Ok(elems
                .get(idx as usize)
                .copied()
                .unwrap_or(JsValue::UNDEFINED));
        }
        if let Some(sid) = target.as_str_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
        {
            return Ok(self.string_char_at_value(sid, idx as usize));
        }
        let prop_key = self.to_property_key(key);
        self.get_property(target, prop_key)
    }

    /// Indexed / computed property write (`target[key] = value`).
    #[inline]
    pub fn set_element(&mut self, target: JsValue, key: JsValue, value: JsValue) -> JsResult<()> {
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
        {
            let i = idx as usize;
            let arr = self.get_array_mut(aid);
            if i < arr.elements.len() {
                arr.elements[i] = value;
            } else {
                arr.elements.resize(i + 1, JsValue::UNDEFINED);
                arr.elements[i] = value;
                self.sync_array_view(aid);
            }
            return Ok(());
        }
        let prop_key = self.to_property_key(key);
        self.set_property(target, prop_key, value)
    }

    /// Evaluates `key in target`.
    pub fn has_property(&mut self, target: JsValue, key: JsValue) -> JsResult<bool> {
        if !target.is_object_like() {
            return Err(JsError::type_error(
                "Cannot use 'in' operator to search in non-object",
            ));
        }
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
        {
            return Ok((idx as usize) < self.get_array(aid).elements.len());
        }
        let key_id = self.to_property_key(key);
        if let Some(oid) = target.as_obj_id() {
            return Ok(self.has_object_prop(oid, key_id));
        }
        if let Some(aid) = target.as_arr_id() {
            if key_id == self.well_known.length || self.array_methods.contains_key(&key_id) {
                return Ok(true);
            }
            if let Ok(idx) = self.get_str(key_id).parse::<usize>() {
                return Ok(idx < self.get_array(aid).elements.len());
            }
            return Ok(self.has_object_prop(self.protos.array_proto, key_id));
        }
        Ok(false)
    }

    /// Evaluates `delete target[key]`.
    pub fn delete_element(&mut self, target: JsValue, key: JsValue) -> bool {
        if let Some(aid) = target.as_arr_id()
            && let Some(idx) = key.as_i32()
            && idx >= 0
        {
            let arr = self.get_array_mut(aid);
            if (idx as usize) < arr.elements.len() {
                arr.elements[idx as usize] = JsValue::UNDEFINED;
            }
            return true;
        }
        let key_id = self.to_property_key(key);
        if let Some(oid) = target.as_obj_id() {
            return self.delete_object_prop(oid, key_id);
        }
        true
    }

    /// Evaluates `lhs instanceof rhs`.
    pub fn instance_of(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        if !rhs.is_callable() && !rhs.is_object() {
            return Err(JsError::type_error(
                "Right-hand side of 'instanceof' is not callable",
            ));
        }
        if !lhs.is_object_like() {
            return Ok(false);
        }
        let target_proto = if let Some(fid) = rhs.as_func_id() {
            Some(self.closure_prototype(fid))
        } else {
            let p = self.get_property(rhs, self.well_known.prototype)?;
            p.as_obj_id()
        };
        let Some(target_proto) = target_proto else {
            // Handle built-in constructors (Array, Map, Set, Error)
            if let Some(nid) = rhs.as_native_fn_id() {
                let name = self.get_str(self.native_fn(nid).name);
                return Ok(match name {
                    "Array" => lhs.is_array(),
                    "Map" => lhs.is_map(),
                    "Set" => lhs.is_set(),
                    "Error" | "TypeError" | "ReferenceError" | "RangeError" | "SyntaxError" => {
                        lhs.is_error()
                    }
                    "Object" => lhs.is_object_like(),
                    _ => false,
                });
            }
            return Ok(false);
        };

        let mut cur = if let Some(oid) = lhs.as_obj_id() {
            self.get_object(oid).prototype
        } else if lhs.is_array() {
            Some(self.protos.array_proto)
        } else if lhs.is_map() {
            Some(self.protos.map_proto)
        } else if lhs.is_set() {
            Some(self.protos.set_proto)
        } else if lhs.is_error() {
            Some(self.protos.error_proto)
        } else if lhs.is_callable() {
            Some(self.protos.function_proto)
        } else {
            None
        };

        while let Some(proto) = cur {
            if proto == target_proto {
                return Ok(true);
            }
            cur = self.get_object(proto).prototype;
        }
        Ok(false)
    }

    pub(crate) fn string_char_at_value(&mut self, sid: StrId, idx: usize) -> JsValue {
        let s = self.get_string(sid);
        if s.is_ascii {
            let bytes = s.data.as_bytes();
            if idx < bytes.len() {
                let ch = bytes[idx] as char;
                let mut buf = [0u8; 4];
                let slice = ch.encode_utf8(&mut buf);
                return JsValue::from_str_id(self.intern(slice));
            }
            return JsValue::UNDEFINED;
        }
        let unit = s.data.encode_utf16().nth(idx);
        match unit {
            Some(u) => {
                let out = String::from_utf16_lossy(&[u]);
                JsValue::from_str_id(self.alloc_string(out))
            }
            None => JsValue::UNDEFINED,
        }
    }
}

/// Parses a trimmed JavaScript numeric string per ECMA-262 `StringNumericLiteral`.
pub fn parse_js_number_str(raw: &str) -> f64 {
    let s = raw.trim();
    if s.is_empty() {
        return 0.0;
    }
    if s == "Infinity" || s == "+Infinity" {
        return f64::INFINITY;
    }
    if s == "-Infinity" {
        return f64::NEG_INFINITY;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return i64::from_str_radix(hex, 16)
            .map(|n| n as f64)
            .unwrap_or(f64::NAN);
    }
    if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        return i64::from_str_radix(bin, 2)
            .map(|n| n as f64)
            .unwrap_or(f64::NAN);
    }
    if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        return i64::from_str_radix(oct, 8)
            .map(|n| n as f64)
            .unwrap_or(f64::NAN);
    }
    s.parse::<f64>().unwrap_or(f64::NAN)
}
