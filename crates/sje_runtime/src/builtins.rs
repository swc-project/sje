//! Standard ECMAScript built-in globals, constructors, and prototype methods.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use sje_value::{JsValue, simd_str};

use crate::{
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker, NativeFn},
    json::{json_parse, json_stringify},
};

/// Installs all built-in globals, objects, constructors, and prototype methods onto `heap`.
pub fn install_builtins(heap: &mut Heap) {
    // Global primitive constants
    heap.set_global("undefined", JsValue::UNDEFINED);
    heap.set_global("NaN", JsValue::NAN);
    heap.set_global("Infinity", JsValue::from_f64(f64::INFINITY));
    heap.set_global("globalThis", JsValue::from_obj_id(heap.global_obj));

    // Global functions
    register_global_fn(heap, "isNaN", 1, global_is_nan);
    register_global_fn(heap, "isFinite", 1, global_is_finite);
    register_global_fn(heap, "parseInt", 2, global_parse_int);
    register_global_fn(heap, "parseFloat", 1, global_parse_float);
    register_global_fn(heap, "Boolean", 1, builtin_boolean);
    register_global_fn(heap, "Symbol", 1, builtin_symbol);

    install_console(heap);
    install_math(heap);
    install_number(heap);
    install_string(heap);
    install_array(heap);
    install_object(heap);
    install_json(heap);
    install_map(heap);
    install_set(heap);
    install_date_and_performance(heap);
    install_errors(heap);
    install_function_methods(heap);
}

fn register_global_fn(heap: &mut Heap, name: &str, arity: u16, func: NativeFn) {
    let id = heap.register_native_fn(name, arity, func);
    heap.set_global(name, JsValue::from_native_fn_id(id));
}

fn install_method_on_obj(
    heap: &mut Heap,
    obj: sje_value::ObjId,
    name: &str,
    arity: u16,
    func: NativeFn,
) -> sje_value::NativeFnId {
    let fn_id = heap.register_native_fn(name, arity, func);
    let key = heap.intern(name);
    heap.set_object_prop(obj, key, JsValue::from_native_fn_id(fn_id));
    fn_id
}

fn install_console(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "log", 0, console_log);
    install_method_on_obj(heap, obj, "info", 0, console_log);
    install_method_on_obj(heap, obj, "warn", 0, console_warn);
    install_method_on_obj(heap, obj, "error", 0, console_error);
    install_method_on_obj(heap, obj, "assert", 1, console_assert);
    install_method_on_obj(heap, obj, "time", 1, console_time);
    install_method_on_obj(heap, obj, "timeEnd", 1, console_time_end);
    heap.set_global("console", JsValue::from_obj_id(obj));
}

fn install_math(heap: &mut Heap) {
    let obj = heap.alloc_object();
    let consts = [
        ("PI", std::f64::consts::PI),
        ("E", std::f64::consts::E),
        ("LN2", std::f64::consts::LN_2),
        ("LN10", std::f64::consts::LN_10),
        ("LOG2E", std::f64::consts::LOG2_E),
        ("LOG10E", std::f64::consts::LOG10_E),
        ("SQRT1_2", std::f64::consts::FRAC_1_SQRT_2),
        ("SQRT2", std::f64::consts::SQRT_2),
    ];
    for (name, val) in consts {
        let key = heap.intern(name);
        heap.set_object_prop(obj, key, JsValue::from_f64(val));
    }

    install_method_on_obj(heap, obj, "abs", 1, math_abs);
    install_method_on_obj(heap, obj, "floor", 1, math_floor);
    install_method_on_obj(heap, obj, "ceil", 1, math_ceil);
    install_method_on_obj(heap, obj, "round", 1, math_round);
    install_method_on_obj(heap, obj, "trunc", 1, math_trunc);
    install_method_on_obj(heap, obj, "sqrt", 1, math_sqrt);
    install_method_on_obj(heap, obj, "cbrt", 1, math_cbrt);
    install_method_on_obj(heap, obj, "pow", 2, math_pow);
    install_method_on_obj(heap, obj, "min", 2, math_min);
    install_method_on_obj(heap, obj, "max", 2, math_max);
    install_method_on_obj(heap, obj, "sin", 1, math_sin);
    install_method_on_obj(heap, obj, "cos", 1, math_cos);
    install_method_on_obj(heap, obj, "tan", 1, math_tan);
    install_method_on_obj(heap, obj, "asin", 1, math_asin);
    install_method_on_obj(heap, obj, "acos", 1, math_acos);
    install_method_on_obj(heap, obj, "atan", 1, math_atan);
    install_method_on_obj(heap, obj, "atan2", 2, math_atan2);
    install_method_on_obj(heap, obj, "log", 1, math_log);
    install_method_on_obj(heap, obj, "log2", 1, math_log2);
    install_method_on_obj(heap, obj, "log10", 1, math_log10);
    install_method_on_obj(heap, obj, "exp", 1, math_exp);
    install_method_on_obj(heap, obj, "imul", 2, math_imul);
    install_method_on_obj(heap, obj, "clz32", 1, math_clz32);
    install_method_on_obj(heap, obj, "fround", 1, math_fround);
    install_method_on_obj(heap, obj, "sign", 1, math_sign);
    install_method_on_obj(heap, obj, "hypot", 2, math_hypot);
    install_method_on_obj(heap, obj, "random", 0, math_random);

    heap.set_global("Math", JsValue::from_obj_id(obj));
}

fn install_number(heap: &mut Heap) {
    let obj = heap.alloc_object();
    let consts = [
        (
            "MAX_SAFE_INTEGER",
            JsValue::from_f64(9_007_199_254_740_991.0),
        ),
        (
            "MIN_SAFE_INTEGER",
            JsValue::from_f64(-9_007_199_254_740_991.0),
        ),
        ("MAX_VALUE", JsValue::from_f64(f64::MAX)),
        ("MIN_VALUE", JsValue::from_f64(f64::from_bits(1))),
        ("EPSILON", JsValue::from_f64(f64::EPSILON)),
        ("POSITIVE_INFINITY", JsValue::from_f64(f64::INFINITY)),
        ("NEGATIVE_INFINITY", JsValue::from_f64(f64::NEG_INFINITY)),
        ("NaN", JsValue::NAN),
    ];
    for (name, val) in consts {
        let key = heap.intern(name);
        heap.set_object_prop(obj, key, val);
    }
    install_method_on_obj(heap, obj, "isInteger", 1, number_is_integer);
    install_method_on_obj(heap, obj, "isFinite", 1, number_is_finite);
    install_method_on_obj(heap, obj, "isNaN", 1, number_is_nan);
    install_method_on_obj(heap, obj, "isSafeInteger", 1, number_is_safe_integer);
    install_method_on_obj(heap, obj, "parseInt", 2, global_parse_int);
    install_method_on_obj(heap, obj, "parseFloat", 1, global_parse_float);

    let proto = heap.protos.number_proto;
    let to_fixed = install_method_on_obj(heap, proto, "toFixed", 1, number_to_fixed);
    let to_string = install_method_on_obj(heap, proto, "toString", 1, number_to_string);
    let k_to_fixed = heap.intern("toFixed");
    let k_to_string = heap.intern("toString");
    heap.number_methods.insert(k_to_fixed, to_fixed);
    heap.number_methods.insert(k_to_string, to_string);

    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(proto));
    // Store callable conversion hook under internal call marker or handle via Number(...)
    let call_fn = heap.register_native_fn("Number", 1, builtin_number_call);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(obj, call_key, JsValue::from_native_fn_id(call_fn));
    heap.set_global("Number", JsValue::from_obj_id(obj));
}

fn install_string(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "fromCharCode", 1, string_from_char_code);
    install_method_on_obj(heap, obj, "fromCodePoint", 1, string_from_code_point);

    let proto = heap.protos.string_proto;
    let methods: &[(&str, u16, NativeFn)] = &[
        ("charAt", 1, string_char_at),
        ("charCodeAt", 1, string_char_code_at),
        ("codePointAt", 1, string_code_point_at),
        ("at", 1, string_at),
        ("slice", 2, string_slice),
        ("substring", 2, string_substring),
        ("indexOf", 2, string_index_of),
        ("lastIndexOf", 2, string_last_index_of),
        ("includes", 2, string_includes),
        ("startsWith", 2, string_starts_with),
        ("endsWith", 2, string_ends_with),
        ("toLowerCase", 0, string_to_lower_case),
        ("toUpperCase", 0, string_to_upper_case),
        ("trim", 0, string_trim),
        ("trimStart", 0, string_trim_start),
        ("trimEnd", 0, string_trim_end),
        ("split", 2, string_split),
        ("repeat", 1, string_repeat),
        ("replace", 2, string_replace),
        ("replaceAll", 2, string_replace_all),
        ("concat", 1, string_concat),
        ("padStart", 2, string_pad_start),
        ("padEnd", 2, string_pad_end),
        ("toString", 0, string_to_string),
    ];
    for &(name, arity, func) in methods {
        let id = install_method_on_obj(heap, proto, name, arity, func);
        let key = heap.intern(name);
        heap.string_methods.insert(key, id);
    }

    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("String", 1, builtin_string_call);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(obj, call_key, JsValue::from_native_fn_id(call_fn));
    heap.set_global("String", JsValue::from_obj_id(obj));
}

fn install_array(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "isArray", 1, array_is_array);
    install_method_on_obj(heap, obj, "from", 1, array_from);
    install_method_on_obj(heap, obj, "of", 0, array_of);

    let proto = heap.protos.array_proto;
    let methods: &[(&str, u16, NativeFn)] = &[
        ("push", 1, array_push),
        ("pop", 0, array_pop),
        ("shift", 0, array_shift),
        ("unshift", 1, array_unshift),
        ("at", 1, array_at),
        ("slice", 2, array_slice),
        ("splice", 2, array_splice),
        ("concat", 1, array_concat),
        ("join", 1, array_join),
        ("reverse", 0, array_reverse),
        ("indexOf", 2, array_index_of),
        ("lastIndexOf", 2, array_last_index_of),
        ("includes", 2, array_includes),
        ("forEach", 1, array_for_each),
        ("map", 1, array_map),
        ("filter", 1, array_filter),
        ("reduce", 1, array_reduce),
        ("reduceRight", 1, array_reduce_right),
        ("some", 1, array_some),
        ("every", 1, array_every),
        ("find", 1, array_find),
        ("findIndex", 1, array_find_index),
        ("fill", 3, array_fill),
        ("flat", 1, array_flat),
        ("sort", 1, array_sort),
        ("toString", 0, array_to_string),
    ];
    for &(name, arity, func) in methods {
        let id = install_method_on_obj(heap, proto, name, arity, func);
        let key = heap.intern(name);
        heap.array_methods.insert(key, id);
    }

    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("Array", 1, builtin_array_ctor);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(obj, call_key, JsValue::from_native_fn_id(call_fn));
    heap.set_global("Array", JsValue::from_obj_id(obj));
}

fn install_object(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "keys", 1, object_keys);
    install_method_on_obj(heap, obj, "values", 1, object_values);
    install_method_on_obj(heap, obj, "entries", 1, object_entries);
    install_method_on_obj(heap, obj, "assign", 2, object_assign);
    install_method_on_obj(heap, obj, "create", 1, object_create);
    install_method_on_obj(heap, obj, "fromEntries", 1, object_from_entries);
    install_method_on_obj(heap, obj, "hasOwn", 2, object_has_own);
    install_method_on_obj(heap, obj, "freeze", 1, object_freeze);
    install_method_on_obj(heap, obj, "is", 2, object_is);
    install_method_on_obj(heap, obj, "getPrototypeOf", 1, object_get_prototype_of);
    install_method_on_obj(heap, obj, "setPrototypeOf", 2, object_set_prototype_of);

    let proto = heap.protos.object_proto;
    install_method_on_obj(heap, proto, "hasOwnProperty", 1, object_proto_has_own);
    install_method_on_obj(heap, proto, "toString", 0, object_proto_to_string);

    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("Object", 1, builtin_object_ctor);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(obj, call_key, JsValue::from_native_fn_id(call_fn));
    heap.set_global("Object", JsValue::from_obj_id(obj));
}

fn install_json(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "parse", 1, builtin_json_parse);
    install_method_on_obj(heap, obj, "stringify", 3, builtin_json_stringify);
    heap.set_global("JSON", JsValue::from_obj_id(obj));
}

fn install_map(heap: &mut Heap) {
    let proto = heap.protos.map_proto;
    let methods: &[(&str, u16, NativeFn)] = &[
        ("get", 1, map_get),
        ("set", 2, map_set),
        ("has", 1, map_has),
        ("delete", 1, map_delete),
        ("clear", 0, map_clear),
        ("forEach", 1, map_for_each),
        ("keys", 0, map_keys),
        ("values", 0, map_values),
        ("entries", 0, map_entries),
    ];
    for &(name, arity, func) in methods {
        let id = install_method_on_obj(heap, proto, name, arity, func);
        let key = heap.intern(name);
        heap.map_methods.insert(key, id);
    }
    let ctor = heap.register_native_fn("Map", 0, builtin_map_ctor);
    heap.set_global("Map", JsValue::from_native_fn_id(ctor));
}

fn install_set(heap: &mut Heap) {
    let proto = heap.protos.set_proto;
    let methods: &[(&str, u16, NativeFn)] = &[
        ("add", 1, set_add),
        ("has", 1, set_has),
        ("delete", 1, set_delete),
        ("clear", 0, set_clear),
        ("forEach", 1, set_for_each),
        ("values", 0, set_values),
        ("keys", 0, set_values),
    ];
    for &(name, arity, func) in methods {
        let id = install_method_on_obj(heap, proto, name, arity, func);
        let key = heap.intern(name);
        heap.set_set_method(key, id);
    }
    let ctor = heap.register_native_fn("Set", 0, builtin_set_ctor);
    heap.set_global("Set", JsValue::from_native_fn_id(ctor));
}

trait SetMethodExt {
    fn set_set_method(&mut self, key: sje_value::StrId, id: sje_value::NativeFnId);
}
impl SetMethodExt for Heap {
    fn set_set_method(&mut self, key: sje_value::StrId, id: sje_value::NativeFnId) {
        self.set_methods.insert(key, id);
    }
}

fn install_date_and_performance(heap: &mut Heap) {
    let date_obj = heap.alloc_object();
    install_method_on_obj(heap, date_obj, "now", 0, date_now);
    heap.set_global("Date", JsValue::from_obj_id(date_obj));

    let perf_obj = heap.alloc_object();
    install_method_on_obj(heap, perf_obj, "now", 0, performance_now);
    heap.set_global("performance", JsValue::from_obj_id(perf_obj));
}

fn install_errors(heap: &mut Heap) {
    register_global_fn(heap, "Error", 1, error_ctor);
    register_global_fn(heap, "TypeError", 1, type_error_ctor);
    register_global_fn(heap, "ReferenceError", 1, reference_error_ctor);
    register_global_fn(heap, "RangeError", 1, range_error_ctor);
    register_global_fn(heap, "SyntaxError", 1, syntax_error_ctor);
}

fn install_function_methods(heap: &mut Heap) {
    let proto = heap.protos.function_proto;
    let call_id = install_method_on_obj(heap, proto, "call", 1, function_call);
    let apply_id = install_method_on_obj(heap, proto, "apply", 2, function_apply);
    let bind_id = install_method_on_obj(heap, proto, "bind", 1, function_bind);
    let k_call = heap.intern("call");
    let k_apply = heap.intern("apply");
    let k_bind = heap.intern("bind");
    heap.function_methods.insert(k_call, call_id);
    heap.function_methods.insert(k_apply, apply_id);
    heap.function_methods.insert(k_bind, bind_id);
}

// --- Global functions ---

fn global_is_nan(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    Ok(JsValue::from_bool(n.is_nan()))
}

fn global_is_finite(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    Ok(JsValue::from_bool(n.is_finite()))
}

fn global_parse_int(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let raw = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let mut s = raw.trim_start();
    let neg = if let Some(rest) = s.strip_prefix('-') {
        s = rest;
        true
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
        false
    } else {
        false
    };

    let mut radix = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => heap.to_int32_val(v),
        _ => 0,
    };

    if radix == 0 {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            s = rest;
            radix = 16;
        } else {
            radix = 10;
        }
    } else if radix == 16 {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            s = rest;
        }
    } else if !(2..=36).contains(&radix) {
        return Ok(JsValue::NAN);
    }

    let radix_u32 = radix as u32;
    let mut acc = 0.0f64;
    let mut parsed_any = false;
    for ch in s.chars() {
        match ch.to_digit(radix_u32) {
            Some(d) => {
                acc = acc * (radix_u32 as f64) + (d as f64);
                parsed_any = true;
            }
            None => break,
        }
    }
    if !parsed_any {
        return Ok(JsValue::NAN);
    }
    Ok(JsValue::from_number(if neg { -acc } else { acc }))
}

fn global_parse_float(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let raw = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let s = raw.trim_start();
    if s.starts_with("Infinity") || s.starts_with("+Infinity") {
        return Ok(JsValue::from_f64(f64::INFINITY));
    }
    if s.starts_with("-Infinity") {
        return Ok(JsValue::from_f64(f64::NEG_INFINITY));
    }
    // Parse longest valid float prefix.
    let bytes = s.as_bytes();
    let mut end = 0;
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let mut has_digits = false;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        has_digits = true;
        end += 1;
    }
    if end < bytes.len() && bytes[end] == b'.' {
        end += 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            has_digits = true;
            end += 1;
        }
    }
    if has_digits && end < bytes.len() && (bytes[end] == b'e' || bytes[end] == b'E') {
        let save = end;
        end += 1;
        if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
            end += 1;
        }
        let exp_start = end;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end == exp_start {
            end = save;
        }
    }
    if !has_digits {
        return Ok(JsValue::NAN);
    }
    match s[..end].parse::<f64>() {
        Ok(n) => Ok(JsValue::from_number(n)),
        Err(_) => Ok(JsValue::NAN),
    }
}

fn builtin_boolean(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let b = heap.to_boolean(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    Ok(JsValue::from_bool(b))
}

fn builtin_symbol(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let desc = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_js_string(v));
    Ok(JsValue::from_sym_id(heap.alloc_symbol(desc)))
}

// --- console ---

fn format_console_args(heap: &Heap, args: &[JsValue]) -> String {
    let mut line = String::new();
    for (idx, &arg) in args.iter().enumerate() {
        if idx > 0 {
            line.push(' ');
        }
        line.push_str(&heap.format_console_value(arg, 0));
    }
    line
}

fn console_log(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let line = format_console_args(heap, args);
    if let Some(buf) = &mut heap.captured_output {
        buf.push(line);
    } else {
        println!("{line}");
    }
    Ok(JsValue::UNDEFINED)
}

fn console_warn(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let line = format_console_args(heap, args);
    if let Some(buf) = &mut heap.captured_output {
        buf.push(line);
    } else {
        eprintln!("{line}");
    }
    Ok(JsValue::UNDEFINED)
}

fn console_error(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let line = format_console_args(heap, args);
    if let Some(buf) = &mut heap.captured_output {
        buf.push(line);
    } else {
        eprintln!("{line}");
    }
    Ok(JsValue::UNDEFINED)
}

fn console_assert(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cond = heap.to_boolean(args.first().copied().unwrap_or(JsValue::FALSE));
    if !cond {
        let rest = if args.len() > 1 {
            format!(
                "Assertion failed: {}",
                format_console_args(heap, &args[1..])
            )
        } else {
            "Assertion failed".to_owned()
        };
        if let Some(buf) = &mut heap.captured_output {
            buf.push(rest);
        } else {
            eprintln!("{rest}");
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn console_time(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let label = args
        .first()
        .copied()
        .map(|v| heap.value_to_string(v))
        .unwrap_or_else(|| "default".to_owned());
    heap.timers.insert(label, Instant::now());
    Ok(JsValue::UNDEFINED)
}

fn console_time_end(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let label = args
        .first()
        .copied()
        .map(|v| heap.value_to_string(v))
        .unwrap_or_else(|| "default".to_owned());
    if let Some(start) = heap.timers.remove(&label) {
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let line = format!("{label}: {ms:.3}ms");
        if let Some(buf) = &mut heap.captured_output {
            buf.push(line);
        } else {
            println!("{line}");
        }
    }
    Ok(JsValue::UNDEFINED)
}

// --- Math ---

macro_rules! math_unary {
    ($fn_name:ident, $op:expr) => {
        fn $fn_name(
            heap: &mut Heap,
            _: &mut dyn JsInvoker,
            _: JsValue,
            args: &[JsValue],
        ) -> JsResult<JsValue> {
            let x = heap.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED));
            let f: fn(f64) -> f64 = $op;
            Ok(JsValue::from_number(f(x)))
        }
    };
}

math_unary!(math_abs, f64::abs);
math_unary!(math_floor, f64::floor);
math_unary!(math_ceil, f64::ceil);
math_unary!(math_trunc, f64::trunc);
math_unary!(math_sqrt, f64::sqrt);
math_unary!(math_cbrt, f64::cbrt);
math_unary!(math_sin, f64::sin);
math_unary!(math_cos, f64::cos);
math_unary!(math_tan, f64::tan);
math_unary!(math_asin, f64::asin);
math_unary!(math_acos, f64::acos);
math_unary!(math_atan, f64::atan);
math_unary!(math_log, f64::ln);
math_unary!(math_log2, f64::log2);
math_unary!(math_log10, f64::log10);
math_unary!(math_exp, f64::exp);

fn math_round(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = heap.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return Ok(JsValue::from_number(x));
    }
    // ECMA-262 Math.round rounds ties toward +Infinity.
    let res = (x + 0.5).floor();
    Ok(JsValue::from_number(res))
}

fn math_pow(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let a = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let b = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    Ok(heap.pow(a, b))
}

fn math_min(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut best = f64::INFINITY;
    for &arg in args {
        let n = heap.to_number(arg);
        if n.is_nan() {
            return Ok(JsValue::NAN);
        }
        if n < best || (n == 0.0 && best == 0.0 && n.is_sign_negative()) {
            best = n;
        }
    }
    Ok(JsValue::from_number(best))
}

fn math_max(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut best = f64::NEG_INFINITY;
    for &arg in args {
        let n = heap.to_number(arg);
        if n.is_nan() {
            return Ok(JsValue::NAN);
        }
        if n > best || (n == 0.0 && best == 0.0 && n.is_sign_positive()) {
            best = n;
        }
    }
    Ok(JsValue::from_number(best))
}

fn math_atan2(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let y = heap.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let x = heap.to_number(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    Ok(JsValue::from_number(y.atan2(x)))
}

fn math_imul(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let a = heap.to_int32_val(args.first().copied().unwrap_or(JsValue::ZERO));
    let b = heap.to_int32_val(args.get(1).copied().unwrap_or(JsValue::ZERO));
    Ok(JsValue::from_i32(a.wrapping_mul(b)))
}

fn math_clz32(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = heap.to_uint32_val(args.first().copied().unwrap_or(JsValue::ZERO));
    Ok(JsValue::from_i32(x.leading_zeros() as i32))
}

fn math_fround(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = heap.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    Ok(JsValue::from_number((x as f32) as f64))
}

fn math_sign(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = heap.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    if x.is_nan() || x == 0.0 {
        Ok(JsValue::from_number(x))
    } else if x > 0.0 {
        Ok(JsValue::ONE)
    } else {
        Ok(JsValue::from_i32(-1))
    }
}

fn math_hypot(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut sum = 0.0f64;
    for &a in args {
        let n = heap.to_number(a);
        if n.is_infinite() {
            return Ok(JsValue::from_f64(f64::INFINITY));
        }
        sum += n * n;
    }
    Ok(JsValue::from_number(sum.sqrt()))
}

fn math_random(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(JsValue::from_f64(heap.next_random()))
}

// --- Number ---

fn builtin_number_call(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if args.is_empty() {
        return Ok(JsValue::ZERO);
    }
    Ok(JsValue::from_number(heap.to_number(args[0])))
}

fn number_is_integer(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ok = if v.is_i32() {
        true
    } else if let Some(n) = v.as_f64_only() {
        n.is_finite() && n.trunc() == n
    } else {
        false
    };
    Ok(JsValue::from_bool(ok))
}

fn number_is_finite(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ok = v.as_number().is_some_and(f64::is_finite);
    Ok(JsValue::from_bool(ok))
}

fn number_is_nan(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ok = v.as_f64_only().is_some_and(f64::is_nan);
    Ok(JsValue::from_bool(ok))
}

fn number_is_safe_integer(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ok = if v.is_i32() {
        true
    } else if let Some(n) = v.as_f64_only() {
        n.is_finite() && n.trunc() == n && n.abs() <= 9_007_199_254_740_991.0
    } else {
        false
    };
    Ok(JsValue::from_bool(ok))
}

fn number_to_fixed(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = this_val
        .as_number()
        .ok_or_else(|| JsError::type_error("Number.prototype.toFixed requires a number"))?;
    let digits = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    if !(0..=100).contains(&digits) {
        return Err(JsError::range_error(
            "toFixed() digits argument must be between 0 and 100",
        ));
    }
    let s = format!("{n:.*}", digits as usize);
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn number_to_string(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = this_val
        .as_number()
        .ok_or_else(|| JsError::type_error("Number.prototype.toString requires a number"))?;
    let radix = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(10);
    if !(2..=36).contains(&radix) {
        return Err(JsError::range_error(
            "toString() radix must be between 2 and 36",
        ));
    }
    if radix == 10 {
        let s = heap.value_to_string(this_val);
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
    let i = n as i64;
    let s = format_i64_radix(i, radix as u32);
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn format_i64_radix(mut n: i64, radix: u32) -> String {
    if n == 0 {
        return "0".to_owned();
    }
    let neg = n < 0;
    let mut u = n.unsigned_abs();
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut buf = Vec::new();
    while u > 0 {
        buf.push(digits[(u % (radix as u64)) as usize]);
        u /= radix as u64;
    }
    if neg {
        buf.push(b'-');
    }
    buf.reverse();
    n = buf.len() as i64;
    let _ = n;
    String::from_utf8(buf).unwrap()
}

// --- String ---

fn builtin_string_call(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if args.is_empty() {
        return Ok(JsValue::from_str_id(heap.well_known.empty));
    }
    let id = heap.to_js_string(args[0]);
    Ok(JsValue::from_str_id(id))
}

fn string_from_char_code(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut units = Vec::with_capacity(args.len());
    for &arg in args {
        units.push(heap.to_uint32_val(arg) as u16);
    }
    let s = String::from_utf16_lossy(&units);
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn string_from_code_point(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut out = String::with_capacity(args.len());
    for &arg in args {
        let cp = heap.to_number(arg);
        if !cp.is_finite() || cp.fract() != 0.0 || !(0.0..=0x10_FFFF as f64).contains(&cp) {
            return Err(JsError::range_error("Invalid code point"));
        }
        if let Some(ch) = char::from_u32(cp as u32) {
            out.push(ch);
        }
    }
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn require_string(heap: &mut Heap, this_val: JsValue) -> JsResult<String> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    Ok(heap.value_to_string(this_val))
}

fn string_char_at(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let idx = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    if idx < 0 {
        return Ok(JsValue::from_str_id(heap.well_known.empty));
    }
    let out = s
        .chars()
        .nth(idx as usize)
        .map(|c| c.to_string())
        .unwrap_or_default();
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_char_code_at(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let idx = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    if idx < 0 {
        return Ok(JsValue::NAN);
    }
    let i = idx as usize;
    if simd_str::is_ascii(s.as_bytes()) {
        return Ok(s
            .as_bytes()
            .get(i)
            .map(|&b| JsValue::from_i32(b as i32))
            .unwrap_or(JsValue::NAN));
    }
    Ok(s.encode_utf16()
        .nth(i)
        .map(|u| JsValue::from_i32(u as i32))
        .unwrap_or(JsValue::NAN))
}

fn string_code_point_at(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let idx = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    if idx < 0 {
        return Ok(JsValue::UNDEFINED);
    }
    Ok(s.chars()
        .nth(idx as usize)
        .map(|c| JsValue::from_i32(c as i32))
        .unwrap_or(JsValue::UNDEFINED))
}

fn string_at(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as i32;
    let mut idx = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    if idx < 0 {
        idx += len;
    }
    if idx < 0 || idx >= len {
        return Ok(JsValue::UNDEFINED);
    }
    let out = chars[idx as usize].to_string();
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_slice(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let ascii = simd_str::is_ascii(s.as_bytes());
    let len = if ascii {
        s.len() as i32
    } else {
        s.chars().count() as i32
    };
    let resolve = |v: Option<JsValue>, default: i32| -> i32 {
        match v {
            Some(x) if !x.is_undefined() => {
                let i = heap.to_int32_val(x);
                if i < 0 { (len + i).max(0) } else { i.min(len) }
            }
            _ => default,
        }
    };
    let start = resolve(args.first().copied(), 0) as usize;
    let end = resolve(args.get(1).copied(), len) as usize;
    if start >= end {
        return Ok(JsValue::from_str_id(heap.well_known.empty));
    }
    let out = if ascii {
        s[start..end].to_owned()
    } else {
        s.chars().skip(start).take(end - start).collect()
    };
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_substring(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let ascii = simd_str::is_ascii(s.as_bytes());
    let len = if ascii {
        s.len() as i32
    } else {
        s.chars().count() as i32
    };
    let mut start = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_int32_val(v).clamp(0, len))
        .unwrap_or(0);
    let mut end = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_int32_val(v).clamp(0, len))
        .unwrap_or(len);
    if start > end {
        std::mem::swap(&mut start, &mut end);
    }
    let out = if ascii {
        s[start as usize..end as usize].to_owned()
    } else {
        s.chars()
            .skip(start as usize)
            .take((end - start) as usize)
            .collect()
    };
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_index_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    let from = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_int32_val(v).max(0) as usize)
        .unwrap_or(0);
    let needle_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);

    // Zero-allocation fast path when both receiver and needle are already heap strings.
    if let (Some(hay_id), Some(needle_id)) = (this_val.as_str_id(), needle_arg.as_str_id()) {
        let hay = heap.get_string(hay_id);
        let needle = heap.get_string(needle_id);
        if hay.is_ascii && needle.is_ascii {
            let s = hay.data.as_bytes();
            let n = needle.data.as_bytes();
            if from > s.len() {
                return Ok(JsValue::from_i32(if n.is_empty() {
                    s.len() as i32
                } else {
                    -1
                }));
            }
            let pos = simd_str::find_bytes(&s[from..], n)
                .map(|p| (from + p) as i32)
                .unwrap_or(-1);
            return Ok(JsValue::from_i32(pos));
        }
    }

    let s = heap.value_to_string(this_val);
    let needle = heap.value_to_string(needle_arg);
    if simd_str::is_ascii(s.as_bytes()) && simd_str::is_ascii(needle.as_bytes()) {
        if from > s.len() {
            return Ok(JsValue::from_i32(if needle.is_empty() {
                s.len() as i32
            } else {
                -1
            }));
        }
        let pos = simd_str::find_bytes(&s.as_bytes()[from..], needle.as_bytes())
            .map(|p| (from + p) as i32)
            .unwrap_or(-1);
        return Ok(JsValue::from_i32(pos));
    }
    let byte_start = s
        .char_indices()
        .nth(from)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    let pos = s[byte_start..]
        .find(&needle)
        .map(|bp| (from + s[byte_start..byte_start + bp].chars().count()) as i32)
        .unwrap_or(-1);
    Ok(JsValue::from_i32(pos))
}

fn string_last_index_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let needle = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let pos = s
        .rfind(&needle)
        .map(|bp| s[..bp].chars().count() as i32)
        .unwrap_or(-1);
    Ok(JsValue::from_i32(pos))
}

fn string_includes(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let idx = string_index_of(heap, invoker, this_val, args)?;
    Ok(JsValue::from_bool(idx.as_i32().unwrap_or(-1) >= 0))
}

fn string_starts_with(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let needle = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let from = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_int32_val(v).max(0) as usize)
        .unwrap_or(0);
    if from == 0 {
        return Ok(JsValue::from_bool(s.starts_with(&needle)));
    }
    let byte_start = s
        .char_indices()
        .nth(from)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    Ok(JsValue::from_bool(s[byte_start..].starts_with(&needle)))
}

fn string_ends_with(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let needle = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    Ok(JsValue::from_bool(s.ends_with(&needle)))
}

fn string_to_lower_case(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(sid) = this_val.as_str_id() {
        let js_str = heap.get_string(sid);
        if js_str.is_ascii {
            let lowered = simd_str::to_ascii_lowercase(js_str.data.as_bytes());
            let out = unsafe { String::from_utf8_unchecked(lowered) };
            return Ok(JsValue::from_str_id(
                heap.alloc_string_with_ascii(out, true),
            ));
        }
        let out = js_str.data.to_lowercase();
        return Ok(JsValue::from_str_id(heap.alloc_string(out)));
    }
    let s = require_string(heap, this_val)?;
    let out = if simd_str::is_ascii(s.as_bytes()) {
        let lowered = simd_str::to_ascii_lowercase(s.as_bytes());
        unsafe { String::from_utf8_unchecked(lowered) }
    } else {
        s.to_lowercase()
    };
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_to_upper_case(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(sid) = this_val.as_str_id() {
        let js_str = heap.get_string(sid);
        if js_str.is_ascii {
            let uppered = simd_str::to_ascii_uppercase(js_str.data.as_bytes());
            let out = unsafe { String::from_utf8_unchecked(uppered) };
            return Ok(JsValue::from_str_id(
                heap.alloc_string_with_ascii(out, true),
            ));
        }
        let out = js_str.data.to_uppercase();
        return Ok(JsValue::from_str_id(heap.alloc_string(out)));
    }
    let s = require_string(heap, this_val)?;
    let out = if simd_str::is_ascii(s.as_bytes()) {
        let uppered = simd_str::to_ascii_uppercase(s.as_bytes());
        unsafe { String::from_utf8_unchecked(uppered) }
    } else {
        s.to_uppercase()
    };
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_trim(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let out = s.trim().to_owned();
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_trim_start(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let out = s.trim_start().to_owned();
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_trim_end(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let out = s.trim_end().to_owned();
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_split(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let sep_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let limit = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_uint32_val(v) as usize)
        .unwrap_or(usize::MAX);
    if limit == 0 {
        return Ok(JsValue::from_arr_id(heap.alloc_array(Vec::new())));
    }
    if sep_val.is_undefined() {
        let id = heap.alloc_string(s);
        return Ok(JsValue::from_arr_id(
            heap.alloc_array(vec![JsValue::from_str_id(id)]),
        ));
    }
    let sep = heap.value_to_string(sep_val);
    let parts: Vec<JsValue> = if sep.is_empty() {
        s.chars()
            .take(limit)
            .map(|c| JsValue::from_str_id(heap.alloc_string(c.to_string())))
            .collect()
    } else {
        s.split(&sep)
            .take(limit)
            .map(|part| JsValue::from_str_id(heap.alloc_string(part.to_owned())))
            .collect()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(parts)))
}

fn string_repeat(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let count = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    if count < 0 {
        return Err(JsError::range_error("Invalid count value for repeat()"));
    }
    let out = s.repeat(count as usize);
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_replace(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let search = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let replacement = heap.value_to_string(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let out = s.replacen(&search, &replacement, 1);
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_replace_all(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let search = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let replacement = heap.value_to_string(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let out = s.replace(&search, &replacement);
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_concat(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut out = require_string(heap, this_val)?;
    for &arg in args {
        out.push_str(&heap.value_to_string(arg));
    }
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_pad_start(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let target_len = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v).max(0) as usize)
        .unwrap_or(0);
    let cur_len = s.chars().count();
    if target_len <= cur_len {
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
    let fill = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.value_to_string(v))
        .unwrap_or_else(|| " ".to_owned());
    if fill.is_empty() {
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
    let need = target_len - cur_len;
    let mut out: String = fill.chars().cycle().take(need).collect();
    out.push_str(&s);
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_pad_end(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut s = require_string(heap, this_val)?;
    let target_len = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v).max(0) as usize)
        .unwrap_or(0);
    let cur_len = s.chars().count();
    if target_len <= cur_len {
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
    let fill = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.value_to_string(v))
        .unwrap_or_else(|| " ".to_owned());
    if fill.is_empty() {
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
    let need = target_len - cur_len;
    s.extend(fill.chars().cycle().take(need));
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn string_to_string(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

// --- Array ---

fn builtin_array_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if args.len() == 1 && args[0].is_number() {
        let n = args[0].as_number().unwrap();
        if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > u32::MAX as f64 {
            return Err(JsError::range_error("Invalid array length"));
        }
        let elems = vec![JsValue::UNDEFINED; n as usize];
        return Ok(JsValue::from_arr_id(heap.alloc_array(elems)));
    }
    Ok(JsValue::from_arr_id(heap.alloc_array(args.to_vec())))
}

fn array_is_array(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    Ok(JsValue::from_bool(
        args.first().copied().is_some_and(JsValue::is_array),
    ))
}

fn array_from(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let src = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    let mut items = if let Some(aid) = src.as_arr_id() {
        heap.get_array(aid).elements.clone()
    } else if let Some(sid) = src.as_str_id() {
        let chars: Vec<String> = heap.get_str(sid).chars().map(|c| c.to_string()).collect();
        chars
            .into_iter()
            .map(|c| JsValue::from_str_id(heap.alloc_string(c)))
            .collect()
    } else if let Some(set_id) = src.as_set_id() {
        heap.get_set(set_id)
            .entries
            .iter()
            .flatten()
            .copied()
            .collect()
    } else if let Some(oid) = src.as_obj_id() {
        let len_val = heap.get_object_prop(oid, heap.well_known.length);
        let len = heap.to_uint32_val(len_val) as usize;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let v = heap.get_element(src, JsValue::from_i32(i as i32))?;
            out.push(v);
        }
        out
    } else {
        Vec::new()
    };

    if let Some(cb) = map_fn {
        for (i, item) in items.iter_mut().enumerate() {
            *item = invoker.invoke(
                heap,
                cb,
                JsValue::UNDEFINED,
                &[*item, JsValue::from_i32(i as i32)],
            )?;
        }
    }
    Ok(JsValue::from_arr_id(heap.alloc_array(items)))
}

fn array_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    Ok(JsValue::from_arr_id(heap.alloc_array(args.to_vec())))
}

fn require_array(this_val: JsValue) -> JsResult<sje_value::ArrId> {
    this_val
        .as_arr_id()
        .ok_or_else(|| JsError::type_error("Array method requires an Array receiver"))
}

fn array_push(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let elems = &mut heap.get_array_mut(aid).elements;
    elems.extend_from_slice(args);
    let len = elems.len();
    heap.sync_array_view(aid);
    Ok(JsValue::from_number(len as f64))
}

fn array_pop(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let popped = heap
        .get_array_mut(aid)
        .elements
        .pop()
        .unwrap_or(JsValue::UNDEFINED);
    heap.sync_array_view(aid);
    Ok(popped)
}

fn array_shift(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let elems = &mut heap.get_array_mut(aid).elements;
    let res = if elems.is_empty() {
        JsValue::UNDEFINED
    } else {
        elems.remove(0)
    };
    heap.sync_array_view(aid);
    Ok(res)
}

fn array_unshift(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let elems = &mut heap.get_array_mut(aid).elements;
    elems.splice(0..0, args.iter().copied());
    let len = elems.len();
    heap.sync_array_view(aid);
    Ok(JsValue::from_number(len as f64))
}

fn array_at(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let idx_raw = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    let elems = &heap.get_array(aid).elements;
    let len = elems.len() as i32;
    let idx = if idx_raw < 0 { len + idx_raw } else { idx_raw };
    if idx < 0 || idx >= len {
        Ok(JsValue::UNDEFINED)
    } else {
        Ok(elems[idx as usize])
    }
}

fn array_slice(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let len = heap.get_array(aid).elements.len() as i32;
    let resolve = |v: Option<JsValue>, default: i32| -> usize {
        let i = match v {
            Some(x) if !x.is_undefined() => {
                let n = heap.to_int32_val(x);
                if n < 0 { (len + n).max(0) } else { n.min(len) }
            }
            _ => default,
        };
        i as usize
    };
    let start = resolve(args.first().copied(), 0);
    let end = resolve(args.get(1).copied(), len);
    let slice = if start < end {
        heap.get_array(aid).elements[start..end].to_vec()
    } else {
        Vec::new()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(slice)))
}

fn array_splice(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let len = heap.get_array(aid).elements.len() as i32;
    let start = args
        .first()
        .copied()
        .map(|v| {
            let n = heap.to_int32_val(v);
            if n < 0 { (len + n).max(0) } else { n.min(len) }
        })
        .unwrap_or(0) as usize;
    let delete_count = if args.len() < 2 {
        (len as usize).saturating_sub(start)
    } else {
        heap.to_int32_val(args[1])
            .clamp(0, (len as usize - start) as i32) as usize
    };
    let insert = if args.len() > 2 { &args[2..] } else { &[] };
    let removed: Vec<JsValue> = heap
        .get_array_mut(aid)
        .elements
        .splice(start..start + delete_count, insert.iter().copied())
        .collect();
    heap.sync_array_view(aid);
    Ok(JsValue::from_arr_id(heap.alloc_array(removed)))
}

fn array_concat(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let mut out = heap.get_array(aid).elements.clone();
    for &arg in args {
        if let Some(other) = arg.as_arr_id() {
            out.extend_from_slice(&heap.get_array(other).elements);
        } else {
            out.push(arg);
        }
    }
    Ok(JsValue::from_arr_id(heap.alloc_array(out)))
}

fn array_join(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let sep = match args.first().copied() {
        Some(v) if !v.is_undefined() => heap.value_to_string(v),
        _ => ",".to_owned(),
    };
    let elems = heap.get_array(aid).elements.clone();
    let mut out = String::new();
    for (idx, el) in elems.into_iter().enumerate() {
        if idx > 0 {
            out.push_str(&sep);
        }
        if !el.is_nullish() && !el.is_empty() {
            out.push_str(&heap.value_to_string(el));
        }
    }
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn array_reverse(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    heap.get_array_mut(aid).elements.reverse();
    Ok(this_val)
}

fn array_index_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len() as i32;
    let from = args
        .get(1)
        .copied()
        .map(|v| {
            let i = heap.to_int32_val(v);
            if i < 0 { (len + i).max(0) } else { i }
        })
        .unwrap_or(0) as usize;
    let elems = &heap.get_array(aid).elements;
    for (idx, &el) in elems.iter().enumerate().skip(from) {
        if heap.strict_eq(el, target) {
            return Ok(JsValue::from_i32(idx as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn array_last_index_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let elems = &heap.get_array(aid).elements;
    if elems.is_empty() {
        return Ok(JsValue::from_i32(-1));
    }
    let len = elems.len() as i32;
    let from = args
        .get(1)
        .copied()
        .map(|v| {
            let i = heap.to_int32_val(v);
            if i < 0 { len + i } else { i.min(len - 1) }
        })
        .unwrap_or(len - 1);
    if from < 0 {
        return Ok(JsValue::from_i32(-1));
    }
    for idx in (0..=from as usize).rev() {
        if heap.strict_eq(elems[idx], target) {
            return Ok(JsValue::from_i32(idx as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn array_includes(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let elems = &heap.get_array(aid).elements;
    for &el in elems {
        let eq = match el.same_value_zero_fast(target) {
            Some(b) => b,
            None => heap.strings_eq(el.as_str_id().unwrap(), target.as_str_id().unwrap()),
        };
        if eq {
            return Ok(JsValue::TRUE);
        }
    }
    Ok(JsValue::FALSE)
}

fn array_for_each(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    for i in 0..len {
        let el = heap.get_array(aid).elements[i];
        invoker.invoke(
            heap,
            cb,
            this_arg,
            &[el, JsValue::from_i32(i as i32), this_val],
        )?;
    }
    Ok(JsValue::UNDEFINED)
}

fn array_map(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let el = heap.get_array(aid).elements[i];
        let mapped = invoker.invoke(
            heap,
            cb,
            this_arg,
            &[el, JsValue::from_i32(i as i32), this_val],
        )?;
        out.push(mapped);
    }
    Ok(JsValue::from_arr_id(heap.alloc_array(out)))
}

fn array_filter(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    let mut out = Vec::new();
    for i in 0..len {
        let el = heap.get_array(aid).elements[i];
        let keep = invoker.invoke(
            heap,
            cb,
            this_arg,
            &[el, JsValue::from_i32(i as i32), this_val],
        )?;
        if heap.to_boolean(keep) {
            out.push(el);
        }
    }
    Ok(JsValue::from_arr_id(heap.alloc_array(out)))
}

fn array_reduce(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    let (mut acc, start) = if args.len() >= 2 {
        (args[1], 0)
    } else {
        if len == 0 {
            return Err(JsError::type_error(
                "Reduce of empty array with no initial value",
            ));
        }
        (heap.get_array(aid).elements[0], 1)
    };
    for i in start..len {
        let el = heap.get_array(aid).elements[i];
        acc = invoker.invoke(
            heap,
            cb,
            JsValue::UNDEFINED,
            &[acc, el, JsValue::from_i32(i as i32), this_val],
        )?;
    }
    Ok(acc)
}

fn array_reduce_right(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    let (mut acc, start_rev) = if args.len() >= 2 {
        (args[1], len)
    } else {
        if len == 0 {
            return Err(JsError::type_error(
                "Reduce of empty array with no initial value",
            ));
        }
        (heap.get_array(aid).elements[len - 1], len - 1)
    };
    for i in (0..start_rev).rev() {
        let el = heap.get_array(aid).elements[i];
        acc = invoker.invoke(
            heap,
            cb,
            JsValue::UNDEFINED,
            &[acc, el, JsValue::from_i32(i as i32), this_val],
        )?;
    }
    Ok(acc)
}

fn array_some(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    for i in 0..len {
        let el = heap.get_array(aid).elements[i];
        let res = invoker.invoke(
            heap,
            cb,
            this_arg,
            &[el, JsValue::from_i32(i as i32), this_val],
        )?;
        if heap.to_boolean(res) {
            return Ok(JsValue::TRUE);
        }
    }
    Ok(JsValue::FALSE)
}

fn array_every(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    for i in 0..len {
        let el = heap.get_array(aid).elements[i];
        let res = invoker.invoke(
            heap,
            cb,
            this_arg,
            &[el, JsValue::from_i32(i as i32), this_val],
        )?;
        if !heap.to_boolean(res) {
            return Ok(JsValue::FALSE);
        }
    }
    Ok(JsValue::TRUE)
}

fn array_find(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    for i in 0..len {
        let el = heap.get_array(aid).elements[i];
        let res = invoker.invoke(
            heap,
            cb,
            this_arg,
            &[el, JsValue::from_i32(i as i32), this_val],
        )?;
        if heap.to_boolean(res) {
            return Ok(el);
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn array_find_index(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    for i in 0..len {
        let el = heap.get_array(aid).elements[i];
        let res = invoker.invoke(
            heap,
            cb,
            this_arg,
            &[el, JsValue::from_i32(i as i32), this_val],
        )?;
        if heap.to_boolean(res) {
            return Ok(JsValue::from_i32(i as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn array_fill(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len() as i32;
    let resolve = |v: Option<JsValue>, default: i32| -> usize {
        let i = match v {
            Some(x) if !x.is_undefined() => {
                let n = heap.to_int32_val(x);
                if n < 0 { (len + n).max(0) } else { n.min(len) }
            }
            _ => default,
        };
        i as usize
    };
    let start = resolve(args.get(1).copied(), 0);
    let end = resolve(args.get(2).copied(), len);
    if start < end {
        heap.get_array_mut(aid).elements[start..end].fill(val);
    }
    Ok(this_val)
}

fn array_flat(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let depth = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_int32_val(v).max(0) as usize)
        .unwrap_or(1);
    let mut out = Vec::new();
    let elems = heap.get_array(aid).elements.clone();
    flatten_into(heap, &elems, depth, &mut out);
    Ok(JsValue::from_arr_id(heap.alloc_array(out)))
}

fn flatten_into(heap: &Heap, elems: &[JsValue], depth: usize, out: &mut Vec<JsValue>) {
    for &el in elems {
        if depth > 0
            && let Some(sub) = el.as_arr_id()
        {
            flatten_into(heap, &heap.get_array(sub).elements, depth - 1, out);
        } else {
            out.push(el);
        }
    }
}

fn array_sort(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    let mut elems = heap.get_array(aid).elements.clone();
    if let Some(cmp_fn) = cmp {
        // Stable merge sort with JS comparator.
        merge_sort_js(&mut elems, heap, invoker, cmp_fn)?;
    } else {
        let mut keyed: Vec<(String, JsValue)> = elems
            .into_iter()
            .map(|v| (heap.value_to_string(v), v))
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        elems = keyed.into_iter().map(|(_, v)| v).collect();
    }
    heap.get_array_mut(aid).elements = elems;
    heap.sync_array_view(aid);
    Ok(this_val)
}

fn merge_sort_js(
    slice: &mut [JsValue],
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    cmp_fn: JsValue,
) -> JsResult<()> {
    let n = slice.len();
    if n <= 1 {
        return Ok(());
    }
    let mid = n / 2;
    merge_sort_js(&mut slice[..mid], heap, invoker, cmp_fn)?;
    merge_sort_js(&mut slice[mid..], heap, invoker, cmp_fn)?;
    let mut merged = Vec::with_capacity(n);
    let (mut i, mut j) = (0, mid);
    while i < mid && j < n {
        let ord = invoker.invoke(heap, cmp_fn, JsValue::UNDEFINED, &[slice[i], slice[j]])?;
        if heap.to_number(ord) <= 0.0 {
            merged.push(slice[i]);
            i += 1;
        } else {
            merged.push(slice[j]);
            j += 1;
        }
    }
    merged.extend_from_slice(&slice[i..mid]);
    merged.extend_from_slice(&slice[j..n]);
    slice.copy_from_slice(&merged);
    Ok(())
}

fn array_to_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    array_join(heap, invoker, this_val, &[])
}

// --- Object ---

fn builtin_object_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(&v) = args.first()
        && v.is_object_like()
    {
        return Ok(v);
    }
    Ok(JsValue::from_obj_id(heap.alloc_object()))
}

fn object_keys(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let keys: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
        heap.object_own_keys(oid)
            .into_iter()
            .map(JsValue::from_str_id)
            .collect()
    } else if let Some(aid) = target.as_arr_id() {
        let len = heap.get_array(aid).elements.len();
        (0..len)
            .map(|i| JsValue::from_str_id(heap.alloc_string(i.to_string())))
            .collect()
    } else {
        Vec::new()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(keys)))
}

fn object_values(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let vals: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
        let keys = heap.object_own_keys(oid);
        keys.into_iter()
            .map(|k| heap.get_object_prop(oid, k))
            .collect()
    } else if let Some(aid) = target.as_arr_id() {
        heap.get_array(aid).elements.clone()
    } else {
        Vec::new()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(vals)))
}

fn object_entries(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let pairs: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
        let keys = heap.object_own_keys(oid);
        keys.into_iter()
            .map(|k| {
                let v = heap.get_object_prop(oid, k);
                JsValue::from_arr_id(heap.alloc_array(vec![JsValue::from_str_id(k), v]))
            })
            .collect()
    } else if let Some(aid) = target.as_arr_id() {
        let elems = heap.get_array(aid).elements.clone();
        elems
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let k = JsValue::from_str_id(heap.alloc_string(i.to_string()));
                JsValue::from_arr_id(heap.alloc_array(vec![k, v]))
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(pairs)))
}

fn object_assign(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(target_oid) = target.as_obj_id() else {
        return Err(JsError::type_error(
            "Object.assign target must be an object",
        ));
    };
    for &src in args.iter().skip(1) {
        if let Some(src_oid) = src.as_obj_id() {
            let keys = heap.object_own_keys(src_oid);
            for k in keys {
                let v = heap.get_object_prop(src_oid, k);
                heap.set_object_prop(target_oid, k, v);
            }
        }
    }
    Ok(target)
}

fn object_create(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let proto_arg = args.first().copied().unwrap_or(JsValue::NULL);
    let proto = if proto_arg.is_null() {
        None
    } else if let Some(oid) = proto_arg.as_obj_id() {
        Some(oid)
    } else {
        return Err(JsError::type_error(
            "Object prototype may only be an Object or null",
        ));
    };
    Ok(JsValue::from_obj_id(heap.alloc_object_with_proto(proto)))
}

fn object_from_entries(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let obj_id = heap.alloc_object();
    if let Some(aid) = args.first().copied().and_then(JsValue::as_arr_id) {
        let pairs = heap.get_array(aid).elements.clone();
        for pair in pairs {
            if let Some(pid) = pair.as_arr_id() {
                let elems = heap.get_array(pid).elements.clone();
                let k = elems.first().copied().unwrap_or(JsValue::UNDEFINED);
                let v = elems.get(1).copied().unwrap_or(JsValue::UNDEFINED);
                let key = heap.to_property_key(k);
                heap.set_object_prop(obj_id, key, v);
            }
        }
    }
    Ok(JsValue::from_obj_id(obj_id))
}

fn object_has_own(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let key = heap.to_property_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let has = if let Some(oid) = target.as_obj_id() {
        heap.has_own_object_prop(oid, key)
    } else {
        false
    };
    Ok(JsValue::from_bool(has))
}

fn object_freeze(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        heap.get_object_mut(oid).frozen = true;
        heap.sync_object_view(oid);
    }
    Ok(target)
}

fn object_is(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let a = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let b = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let eq = match a.same_value_fast(b) {
        Some(res) => res,
        None => heap.strings_eq(a.as_str_id().unwrap(), b.as_str_id().unwrap()),
    };
    Ok(JsValue::from_bool(eq))
}

fn object_get_prototype_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        return Ok(heap
            .get_object(oid)
            .prototype
            .map(JsValue::from_obj_id)
            .unwrap_or(JsValue::NULL));
    }
    Ok(JsValue::NULL)
}

fn object_set_prototype_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let proto = args.get(1).copied().unwrap_or(JsValue::NULL);
    if let Some(oid) = target.as_obj_id() {
        heap.get_object_mut(oid).prototype = proto.as_obj_id();
    }
    Ok(target)
}

fn object_proto_has_own(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let key = heap.to_property_key(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let has = this_val
        .as_obj_id()
        .is_some_and(|oid| heap.has_own_object_prop(oid, key));
    Ok(JsValue::from_bool(has))
}

fn object_proto_to_string(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let tag = if this_val.is_undefined() {
        "[object Undefined]"
    } else if this_val.is_null() {
        "[object Null]"
    } else if this_val.is_array() {
        "[object Array]"
    } else if this_val.is_string() {
        "[object String]"
    } else if this_val.is_number() {
        "[object Number]"
    } else if this_val.is_bool() {
        "[object Boolean]"
    } else if this_val.is_callable() {
        "[object Function]"
    } else if this_val.is_map() {
        "[object Map]"
    } else if this_val.is_set() {
        "[object Set]"
    } else if this_val.is_error() {
        "[object Error]"
    } else {
        "[object Object]"
    };
    Ok(JsValue::from_str_id(heap.intern(tag)))
}

// --- JSON ---

fn builtin_json_parse(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let input = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    json_parse(heap, &input)
}

fn builtin_json_stringify(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let space = args.get(2).copied().and_then(|v| {
        if let Some(i) = v.as_i32() {
            let n = i.clamp(0, 10) as usize;
            if n > 0 { Some(" ".repeat(n)) } else { None }
        } else if let Some(sid) = v.as_str_id() {
            let s = heap.get_str(sid);
            if s.is_empty() {
                None
            } else {
                Some(s.chars().take(10).collect())
            }
        } else {
            None
        }
    });
    match json_stringify(heap, val, space.as_deref())? {
        Some(s) => Ok(JsValue::from_str_id(heap.alloc_string(s))),
        None => Ok(JsValue::UNDEFINED),
    }
}

// --- Map & Set ---

fn builtin_map_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = heap.alloc_map();
    if let Some(aid) = args.first().copied().and_then(JsValue::as_arr_id) {
        let pairs = heap.get_array(aid).elements.clone();
        for pair in pairs {
            if let Some(pid) = pair.as_arr_id() {
                let elems = heap.get_array(pid).elements.clone();
                let k = elems.first().copied().unwrap_or(JsValue::UNDEFINED);
                let v = elems.get(1).copied().unwrap_or(JsValue::UNDEFINED);
                let ck = heap.to_collection_key(k);
                let map = heap.get_map_mut(mid);
                if let Some(&slot) = map.index.get(&ck) {
                    map.entries[slot] = Some((k, v));
                } else {
                    let slot = map.entries.len();
                    map.entries.push(Some((k, v)));
                    map.index.insert(ck, slot);
                    map.len += 1;
                }
            }
        }
    }
    Ok(JsValue::from_map_id(mid))
}

fn require_map(this_val: JsValue) -> JsResult<sje_value::MapId> {
    this_val
        .as_map_id()
        .ok_or_else(|| JsError::type_error("Map method requires a Map receiver"))
}

fn map_get(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ck = heap.to_collection_key(key);
    let map = heap.get_map(mid);
    if let Some(&slot) = map.index.get(&ck)
        && let Some((_, v)) = map.entries[slot]
    {
        return Ok(v);
    }
    Ok(JsValue::UNDEFINED)
}

fn map_set(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let ck = heap.to_collection_key(key);
    let map = heap.get_map_mut(mid);
    if let Some(&slot) = map.index.get(&ck) {
        map.entries[slot] = Some((key, val));
    } else {
        let slot = map.entries.len();
        map.entries.push(Some((key, val)));
        map.index.insert(ck, slot);
        map.len += 1;
    }
    Ok(this_val)
}

fn map_has(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ck = heap.to_collection_key(key);
    Ok(JsValue::from_bool(
        heap.get_map(mid).index.contains_key(&ck),
    ))
}

fn map_delete(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let key = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ck = heap.to_collection_key(key);
    let map = heap.get_map_mut(mid);
    if let Some(slot) = map.index.remove(&ck) {
        map.entries[slot] = None;
        map.len -= 1;
        Ok(JsValue::TRUE)
    } else {
        Ok(JsValue::FALSE)
    }
}

fn map_clear(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let map = heap.get_map_mut(mid);
    map.entries.clear();
    map.index.clear();
    map.len = 0;
    Ok(JsValue::UNDEFINED)
}

fn map_for_each(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let entries: Vec<(JsValue, JsValue)> = heap
        .get_map(mid)
        .entries
        .iter()
        .flatten()
        .copied()
        .collect();
    for (k, v) in entries {
        invoker.invoke(heap, cb, JsValue::UNDEFINED, &[v, k, this_val])?;
    }
    Ok(JsValue::UNDEFINED)
}

fn map_keys(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let keys: Vec<JsValue> = heap
        .get_map(mid)
        .entries
        .iter()
        .flatten()
        .map(|&(k, _)| k)
        .collect();
    Ok(JsValue::from_arr_id(heap.alloc_array(keys)))
}

fn map_values(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let vals: Vec<JsValue> = heap
        .get_map(mid)
        .entries
        .iter()
        .flatten()
        .map(|&(_, v)| v)
        .collect();
    Ok(JsValue::from_arr_id(heap.alloc_array(vals)))
}

fn map_entries(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let mid = require_map(this_val)?;
    let pairs: Vec<(JsValue, JsValue)> = heap
        .get_map(mid)
        .entries
        .iter()
        .flatten()
        .copied()
        .collect();
    let arr: Vec<JsValue> = pairs
        .into_iter()
        .map(|(k, v)| JsValue::from_arr_id(heap.alloc_array(vec![k, v])))
        .collect();
    Ok(JsValue::from_arr_id(heap.alloc_array(arr)))
}

fn builtin_set_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid = heap.alloc_set();
    if let Some(aid) = args.first().copied().and_then(JsValue::as_arr_id) {
        let items = heap.get_array(aid).elements.clone();
        for item in items {
            let ck = heap.to_collection_key(item);
            let set = heap.get_set_mut(sid);
            if !set.index.contains_key(&ck) {
                let slot = set.entries.len();
                set.entries.push(Some(item));
                set.index.insert(ck, slot);
                set.len += 1;
            }
        }
    }
    Ok(JsValue::from_set_id(sid))
}

fn require_set(this_val: JsValue) -> JsResult<sje_value::SetId> {
    this_val
        .as_set_id()
        .ok_or_else(|| JsError::type_error("Set method requires a Set receiver"))
}

fn set_add(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid = require_set(this_val)?;
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ck = heap.to_collection_key(val);
    let set = heap.get_set_mut(sid);
    if !set.index.contains_key(&ck) {
        let slot = set.entries.len();
        set.entries.push(Some(val));
        set.index.insert(ck, slot);
        set.len += 1;
    }
    Ok(this_val)
}

fn set_has(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid = require_set(this_val)?;
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ck = heap.to_collection_key(val);
    Ok(JsValue::from_bool(
        heap.get_set(sid).index.contains_key(&ck),
    ))
}

fn set_delete(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid = require_set(this_val)?;
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ck = heap.to_collection_key(val);
    let set = heap.get_set_mut(sid);
    if let Some(slot) = set.index.remove(&ck) {
        set.entries[slot] = None;
        set.len -= 1;
        Ok(JsValue::TRUE)
    } else {
        Ok(JsValue::FALSE)
    }
}

fn set_clear(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let sid = require_set(this_val)?;
    let set = heap.get_set_mut(sid);
    set.entries.clear();
    set.index.clear();
    set.len = 0;
    Ok(JsValue::UNDEFINED)
}

fn set_for_each(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid = require_set(this_val)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let items: Vec<JsValue> = heap
        .get_set(sid)
        .entries
        .iter()
        .flatten()
        .copied()
        .collect();
    for v in items {
        invoker.invoke(heap, cb, JsValue::UNDEFINED, &[v, v, this_val])?;
    }
    Ok(JsValue::UNDEFINED)
}

fn set_values(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let sid = require_set(this_val)?;
    let items: Vec<JsValue> = heap
        .get_set(sid)
        .entries
        .iter()
        .flatten()
        .copied()
        .collect();
    Ok(JsValue::from_arr_id(heap.alloc_array(items)))
}

// --- Date & performance ---

fn date_now(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as f64)
        .unwrap_or(0.0);
    Ok(JsValue::from_number(ms))
}

fn performance_now(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ms = heap.start_time.elapsed().as_secs_f64() * 1000.0;
    Ok(JsValue::from_f64(ms))
}

// --- Errors ---

fn make_error_ctor(heap: &mut Heap, kind: sje_value::StrId, args: &[JsValue]) -> JsValue {
    let msg = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_js_string(v))
        .unwrap_or(heap.well_known.empty);
    JsValue::from_err_id(heap.alloc_error(kind, msg))
}

fn error_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    Ok(make_error_ctor(heap, heap.well_known.error, args))
}

fn type_error_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    Ok(make_error_ctor(heap, heap.well_known.type_error, args))
}

fn reference_error_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    Ok(make_error_ctor(heap, heap.well_known.reference_error, args))
}

fn range_error_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    Ok(make_error_ctor(heap, heap.well_known.range_error, args))
}

fn syntax_error_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    Ok(make_error_ctor(heap, heap.well_known.syntax_error, args))
}

// --- Function.prototype ---

fn function_call(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let recv = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    invoker.invoke(heap, this_val, recv, call_args)
}

fn function_apply(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let recv = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let call_args = match args.get(1).copied().and_then(JsValue::as_arr_id) {
        Some(aid) => heap.get_array(aid).elements.clone(),
        None => Vec::new(),
    };
    invoker.invoke(heap, this_val, recv, &call_args)
}

fn function_bind(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let bound_this = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(fid) = this_val.as_func_id() else {
        return Err(JsError::type_error(
            "Function.prototype.bind requires a function",
        ));
    };
    let mut cloned = heap.get_closure(fid).clone();
    cloned.bound_this = Some(bound_this);
    Ok(JsValue::from_func_id(heap.alloc_closure(cloned)))
}
