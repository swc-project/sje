//! Standard ECMAScript built-in globals, constructors, and prototype methods.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use num_bigint::BigInt;
use num_traits::{FromPrimitive, Signed};
use sje_value::{JsValue, StrId, simd_str};

use crate::{
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker, NativeFn, PropKey, PropKind},
    json::{json_parse, json_stringify},
    ops::{PrimitiveHint, from_usize_len, parse_js_bigint_str},
};

/// Installs all built-in globals, objects, constructors, and prototype methods onto `heap`.
#[cold]
pub fn install_builtins(heap: &mut Heap) {
    // Global primitive constants
    heap.set_global("undefined", JsValue::UNDEFINED);
    heap.set_global("NaN", JsValue::NAN);
    heap.set_global("Infinity", JsValue::from_f64(f64::INFINITY));
    heap.set_global("globalThis", JsValue::from_obj_id(heap.global_obj));

    // Global functions
    heap.register_global_fns(&[
        ("isNaN", 1, global_is_nan),
        ("isFinite", 1, global_is_finite),
        ("parseInt", 2, global_parse_int),
        ("parseFloat", 1, global_parse_float),
        ("eval", 1, global_eval),
        ("Boolean", 1, builtin_boolean),
    ]);

    install_symbol(heap);
    install_bigint(heap);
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
    install_disposable_stacks(heap);
    crate::promise_iter::install_promise_and_iter_builtins(heap);
    crate::regexp::install_regexp_builtins(heap);
    crate::proxy_reflect::install_proxy_and_reflect(heap);
    crate::weak::install_weak_builtins(heap);
    crate::binary::install_binary_builtins(heap);
    crate::builtins_ext::install_extended_builtins(heap);
}

#[inline(always)]
fn install_method_on_obj(
    heap: &mut Heap,
    obj: sje_value::ObjId,
    name: &str,
    arity: u16,
    func: NativeFn,
) -> sje_value::NativeFnId {
    heap.install_method(obj, name, arity, func)
}

fn install_console(heap: &mut Heap) {
    let obj = heap.alloc_object();
    heap.install_methods(
        obj,
        &[
            ("log", 0, console_log),
            ("info", 0, console_log),
            ("warn", 0, console_warn),
            ("error", 0, console_error),
            ("assert", 1, console_assert),
            ("time", 1, console_time),
            ("timeEnd", 1, console_time_end),
        ],
    );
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

    heap.install_methods(
        obj,
        &[
            ("abs", 1, math_abs),
            ("floor", 1, math_floor),
            ("ceil", 1, math_ceil),
            ("round", 1, math_round),
            ("trunc", 1, math_trunc),
            ("sqrt", 1, math_sqrt),
            ("cbrt", 1, math_cbrt),
            ("pow", 2, math_pow),
            ("min", 2, math_min),
            ("max", 2, math_max),
            ("sin", 1, math_sin),
            ("cos", 1, math_cos),
            ("tan", 1, math_tan),
            ("asin", 1, math_asin),
            ("acos", 1, math_acos),
            ("atan", 1, math_atan),
            ("atan2", 2, math_atan2),
            ("log", 1, math_log),
            ("log2", 1, math_log2),
            ("log10", 1, math_log10),
            ("exp", 1, math_exp),
            ("imul", 2, math_imul),
            ("clz32", 1, math_clz32),
            ("fround", 1, math_fround),
            ("sign", 1, math_sign),
            ("hypot", 2, math_hypot),
            ("random", 0, math_random),
        ],
    );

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
    heap.install_methods(
        obj,
        &[
            ("isInteger", 1, number_is_integer),
            ("isFinite", 1, number_is_finite),
            ("isNaN", 1, number_is_nan),
            ("isSafeInteger", 1, number_is_safe_integer),
            ("parseInt", 2, global_parse_int),
            ("parseFloat", 1, global_parse_float),
        ],
    );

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
        ("match", 1, string_match),
        ("matchAll", 1, string_match_all),
        ("search", 1, string_search),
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
    heap.install_methods(
        obj,
        &[
            ("keys", 1, object_keys),
            ("values", 1, object_values),
            ("entries", 1, object_entries),
            ("assign", 2, object_assign),
            ("create", 1, object_create),
            ("fromEntries", 1, object_from_entries),
            ("hasOwn", 2, object_has_own),
            ("defineProperty", 3, object_define_property),
            ("defineProperties", 2, object_define_properties),
            (
                "getOwnPropertyDescriptor",
                2,
                object_get_own_property_descriptor,
            ),
            (
                "getOwnPropertyDescriptors",
                1,
                object_get_own_property_descriptors,
            ),
            ("getOwnPropertyNames", 1, object_get_own_property_names),
            ("getOwnPropertySymbols", 1, object_get_own_property_symbols),
            ("freeze", 1, object_freeze),
            ("isFrozen", 1, object_is_frozen),
            ("seal", 1, object_seal),
            ("isSealed", 1, object_is_sealed),
            ("preventExtensions", 1, object_prevent_extensions),
            ("isExtensible", 1, object_is_extensible),
            ("groupBy", 2, object_group_by),
            ("is", 2, object_is),
            ("getPrototypeOf", 1, object_get_prototype_of),
            ("setPrototypeOf", 2, object_set_prototype_of),
        ],
    );

    let proto = heap.protos.object_proto;
    heap.install_methods(
        proto,
        &[
            ("hasOwnProperty", 1, object_proto_has_own),
            ("isPrototypeOf", 1, object_proto_is_prototype_of),
            (
                "propertyIsEnumerable",
                1,
                object_proto_property_is_enumerable,
            ),
            ("valueOf", 0, object_proto_value_of),
            ("toString", 0, object_proto_to_string),
        ],
    );

    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("Object", 1, builtin_object_ctor);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(obj, call_key, JsValue::from_native_fn_id(call_fn));
    heap.object_ctor = Some(obj);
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
    heap.register_global_fns(&[
        ("Error", 1, error_ctor),
        ("TypeError", 1, type_error_ctor),
        ("ReferenceError", 1, reference_error_ctor),
        ("RangeError", 1, range_error_ctor),
        ("SyntaxError", 1, syntax_error_ctor),
        ("SuppressedError", 3, suppressed_error_ctor),
    ]);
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
    for (key, value) in [
        (heap.well_known.length, JsValue::from_i32(0)),
        (heap.well_known.name, JsValue::from_str_id(heap.intern(""))),
    ] {
        let _ = heap.object_define_own_property(
            proto,
            PropKey::Str(key),
            Some(value),
            Some(false),
            None,
            None,
            Some(false),
            Some(true),
        );
    }

    let fn_ctor_obj = heap.alloc_object();
    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(fn_ctor_obj, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("Function", 1, builtin_function_ctor);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(fn_ctor_obj, call_key, JsValue::from_native_fn_id(call_fn));
    heap.set_global("Function", JsValue::from_obj_id(fn_ctor_obj));
}

fn install_disposable_stacks(heap: &mut Heap) {
    let proto = heap.alloc_object();
    heap.install_methods(
        proto,
        &[
            ("use", 1, disposable_stack_use),
            ("adopt", 2, disposable_stack_adopt),
            ("defer", 1, disposable_stack_defer),
            ("dispose", 0, disposable_stack_dispose),
            ("move", 0, disposable_stack_move),
        ],
    );
    let dispose_sym = heap.well_known_symbols.dispose;
    let k_dispose = heap.intern("dispose");
    let disp_fn = heap.get_object_prop(proto, k_dispose);
    heap.set_object_symbol_prop(proto, dispose_sym, disp_fn);

    let ctor = heap.alloc_object();
    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(ctor, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("DisposableStack", 0, disposable_stack_ctor);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(ctor, call_key, JsValue::from_native_fn_id(call_fn));
    heap.set_global("DisposableStack", JsValue::from_obj_id(ctor));

    // AsyncDisposableStack shares the same stack mechanics with asyncDispose alias.
    let aproto = heap.alloc_object();
    heap.install_methods(
        aproto,
        &[
            ("use", 1, disposable_stack_use),
            ("adopt", 2, disposable_stack_adopt),
            ("defer", 1, disposable_stack_defer),
            ("disposeAsync", 0, disposable_stack_dispose),
            ("move", 0, disposable_stack_move),
        ],
    );
    let adispose_sym = heap.well_known_symbols.async_dispose;
    let k_dispose_async = heap.intern("disposeAsync");
    let adisp_fn = heap.get_object_prop(aproto, k_dispose_async);
    heap.set_object_symbol_prop(aproto, adispose_sym, adisp_fn);

    let actor = heap.alloc_object();
    heap.set_object_prop(actor, proto_key, JsValue::from_obj_id(aproto));
    let acall_fn = heap.register_native_fn("AsyncDisposableStack", 0, async_disposable_stack_ctor);
    heap.set_object_prop(actor, call_key, JsValue::from_native_fn_id(acall_fn));
    heap.set_global("AsyncDisposableStack", JsValue::from_obj_id(actor));
}

fn global_eval(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(sid) = arg.as_str_id() else {
        return Ok(arg);
    };
    let code = heap.get_str(sid).to_owned();
    invoker.eval_source(heap, &code)
}

fn builtin_function_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        let mut p = Vec::with_capacity(args.len() - 1);
        for &a in &args[..args.len() - 1] {
            p.push(heap.value_to_string(a));
        }
        let b = heap.value_to_string(*args.last().unwrap());
        (p.join(","), b)
    };
    let src = format!("(function anonymous({params}\n) {{\n{body}\n}})");
    invoker.eval_source(heap, &src)
}

fn suppressed_error_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let err = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let suppressed = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let msg = args
        .get(2)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.value_to_string(v));
    Ok(heap.alloc_suppressed_error(err, suppressed, msg))
}

fn disposable_stack_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let k_ctor = heap.intern("DisposableStack");
    let ctor_val = heap.get_global(k_ctor).unwrap_or(JsValue::UNDEFINED);
    let proto = ctor_val.as_obj_id().and_then(|c| {
        heap.get_object_prop(c, heap.well_known.prototype)
            .as_obj_id()
    });
    let obj = heap.alloc_object_with_proto(proto);
    let items = heap.alloc_array(Vec::new());
    let k_items = heap.intern("__dispose_items__");
    let k_disposed = heap.intern("disposed");
    heap.set_object_prop(obj, k_items, JsValue::from_arr_id(items));
    heap.set_object_prop(obj, k_disposed, JsValue::FALSE);
    Ok(JsValue::from_obj_id(obj))
}

fn async_disposable_stack_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let k_ctor = heap.intern("AsyncDisposableStack");
    let ctor_val = heap.get_global(k_ctor).unwrap_or(JsValue::UNDEFINED);
    let proto = ctor_val.as_obj_id().and_then(|c| {
        heap.get_object_prop(c, heap.well_known.prototype)
            .as_obj_id()
    });
    let obj = heap.alloc_object_with_proto(proto);
    let items = heap.alloc_array(Vec::new());
    let k_items = heap.intern("__dispose_items__");
    let k_disposed = heap.intern("disposed");
    heap.set_object_prop(obj, k_items, JsValue::from_arr_id(items));
    heap.set_object_prop(obj, k_disposed, JsValue::FALSE);
    Ok(JsValue::from_obj_id(obj))
}

fn disposable_stack_use(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error("Invalid DisposableStack receiver"));
    };
    let k_disposed = heap.intern("disposed");
    if heap.get_object_prop(oid, k_disposed).as_bool() == Some(true) {
        return Err(JsError::reference_error(
            "DisposableStack is already disposed",
        ));
    }
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !val.is_nullish() {
        let k_items = heap.intern("__dispose_items__");
        if let Some(aid) = heap.get_object_prop(oid, k_items).as_arr_id() {
            let entry = heap.alloc_array(vec![JsValue::ZERO, val, JsValue::UNDEFINED]);
            heap.charge_array_growth(1)?;
            heap.get_array_mut(aid)
                .elements
                .push(JsValue::from_arr_id(entry));
            heap.sync_array_view(aid);
        }
    }
    Ok(val)
}

fn disposable_stack_adopt(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error("Invalid DisposableStack receiver"));
    };
    let k_disposed = heap.intern("disposed");
    if heap.get_object_prop(oid, k_disposed).as_bool() == Some(true) {
        return Err(JsError::reference_error(
            "DisposableStack is already disposed",
        ));
    }
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let on_dispose = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(on_dispose) {
        return Err(JsError::type_error("onDispose must be a function"));
    }
    let k_items = heap.intern("__dispose_items__");
    if let Some(aid) = heap.get_object_prop(oid, k_items).as_arr_id() {
        let entry = heap.alloc_array(vec![JsValue::ONE, val, on_dispose]);
        heap.charge_array_growth(1)?;
        heap.get_array_mut(aid)
            .elements
            .push(JsValue::from_arr_id(entry));
        heap.sync_array_view(aid);
    }
    Ok(val)
}

fn disposable_stack_defer(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error("Invalid DisposableStack receiver"));
    };
    let k_disposed = heap.intern("disposed");
    if heap.get_object_prop(oid, k_disposed).as_bool() == Some(true) {
        return Err(JsError::reference_error(
            "DisposableStack is already disposed",
        ));
    }
    let on_dispose = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(on_dispose) {
        return Err(JsError::type_error("onDispose must be a function"));
    }
    let k_items = heap.intern("__dispose_items__");
    if let Some(aid) = heap.get_object_prop(oid, k_items).as_arr_id() {
        let entry = heap.alloc_array(vec![JsValue::from_i32(2), JsValue::UNDEFINED, on_dispose]);
        heap.charge_array_growth(1)?;
        heap.get_array_mut(aid)
            .elements
            .push(JsValue::from_arr_id(entry));
        heap.sync_array_view(aid);
    }
    Ok(JsValue::UNDEFINED)
}

fn disposable_stack_dispose(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error("Invalid DisposableStack receiver"));
    };
    let k_disposed = heap.intern("disposed");
    if heap.get_object_prop(oid, k_disposed).as_bool() == Some(true) {
        return Ok(JsValue::UNDEFINED);
    }
    heap.set_object_prop(oid, k_disposed, JsValue::TRUE);
    let k_items = heap.intern("__dispose_items__");
    let entries = if let Some(aid) = heap.get_object_prop(oid, k_items).as_arr_id() {
        let list = std::mem::take(&mut heap.get_array_mut(aid).elements);
        heap.sync_array_view(aid);
        list
    } else {
        Vec::new()
    };
    for entry in entries.into_iter().rev() {
        let Some(eid) = entry.as_arr_id() else {
            continue;
        };
        let parts = heap.get_array(eid).elements.clone();
        let kind = parts.first().and_then(|v| v.as_i32()).unwrap_or(0);
        let val = parts.get(1).copied().unwrap_or(JsValue::UNDEFINED);
        let cb = parts.get(2).copied().unwrap_or(JsValue::UNDEFINED);
        match kind {
            0 => heap.dispose_resource(invoker, val, false)?,
            1 => {
                invoker.invoke(heap, cb, JsValue::UNDEFINED, &[val])?;
            }
            _ => {
                invoker.invoke(heap, cb, JsValue::UNDEFINED, &[])?;
            }
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn disposable_stack_move(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error("Invalid DisposableStack receiver"));
    };
    let k_disposed = heap.intern("disposed");
    if heap.get_object_prop(oid, k_disposed).as_bool() == Some(true) {
        return Err(JsError::reference_error(
            "DisposableStack is already disposed",
        ));
    }
    let new_stack = disposable_stack_ctor(heap, invoker, JsValue::UNDEFINED, &[])?;
    let k_items = heap.intern("__dispose_items__");
    let items = heap.get_object_prop(oid, k_items);
    if let Some(new_oid) = new_stack.as_obj_id() {
        heap.set_object_prop(new_oid, k_items, items);
    }
    let empty = heap.alloc_array(Vec::new());
    heap.set_object_prop(oid, k_items, JsValue::from_arr_id(empty));
    heap.set_object_prop(oid, k_disposed, JsValue::TRUE);
    Ok(new_stack)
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

fn install_symbol(heap: &mut Heap) {
    let obj = heap.alloc_object();
    let wks = heap.well_known_symbols;
    let well_known_entries = [
        ("iterator", wks.iterator),
        ("asyncIterator", wks.async_iterator),
        ("toStringTag", wks.to_string_tag),
        ("toPrimitive", wks.to_primitive),
        ("hasInstance", wks.has_instance),
        ("isConcatSpreadable", wks.is_concat_spreadable),
        ("species", wks.species),
        ("match", wks.match_sym),
        ("matchAll", wks.match_all),
        ("replace", wks.replace),
        ("search", wks.search),
        ("split", wks.split),
        ("unscopables", wks.unscopables),
        ("dispose", wks.dispose),
        ("asyncDispose", wks.async_dispose),
    ];
    for (name, sym) in well_known_entries {
        let key = heap.intern(name);
        heap.set_object_prop(obj, key, JsValue::from_sym_id(sym));
    }
    install_method_on_obj(heap, obj, "for", 1, symbol_for);
    install_method_on_obj(heap, obj, "keyFor", 1, symbol_key_for);

    let proto = heap.protos.symbol_proto;
    let to_str = install_method_on_obj(heap, proto, "toString", 0, symbol_to_string);
    let val_of = install_method_on_obj(heap, proto, "valueOf", 0, symbol_value_of);
    let k_to_str = heap.intern("toString");
    let k_val_of = heap.intern("valueOf");
    heap.symbol_methods.insert(k_to_str, to_str);
    heap.symbol_methods.insert(k_val_of, val_of);
    let tag_val = JsValue::from_str_id(heap.intern("Symbol"));
    heap.set_object_symbol_prop(proto, wks.to_string_tag, tag_val);
    heap.set_object_symbol_prop(proto, wks.to_primitive, JsValue::from_native_fn_id(val_of));

    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("Symbol", 0, builtin_symbol);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(obj, call_key, JsValue::from_native_fn_id(call_fn));
    let no_ctor_key = heap.intern("__no_construct__");
    heap.set_object_prop(obj, no_ctor_key, JsValue::TRUE);
    heap.set_global("Symbol", JsValue::from_obj_id(obj));
}

fn install_bigint(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "asIntN", 2, bigint_as_int_n);
    install_method_on_obj(heap, obj, "asUintN", 2, bigint_as_uint_n);

    let proto = heap.protos.bigint_proto;
    let to_str = install_method_on_obj(heap, proto, "toString", 0, bigint_to_string);
    let val_of = install_method_on_obj(heap, proto, "valueOf", 0, bigint_value_of);
    let k_to_str = heap.intern("toString");
    let k_val_of = heap.intern("valueOf");
    heap.bigint_methods.insert(k_to_str, to_str);
    heap.bigint_methods.insert(k_val_of, val_of);
    let tag_val = JsValue::from_str_id(heap.intern("BigInt"));
    let to_string_tag = heap.well_known_symbols.to_string_tag;
    heap.set_object_symbol_prop(proto, to_string_tag, tag_val);

    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("BigInt", 1, builtin_bigint_call);
    let call_key = heap.intern("__call__");
    heap.set_object_prop(obj, call_key, JsValue::from_native_fn_id(call_fn));
    let no_ctor_key = heap.intern("__no_construct__");
    heap.set_object_prop(obj, no_ctor_key, JsValue::TRUE);
    heap.set_global("BigInt", JsValue::from_obj_id(obj));
}

fn symbol_for(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let key = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let sym = heap.symbol_for(&key);
    Ok(JsValue::from_sym_id(sym))
}

fn symbol_key_for(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(sym) = arg.as_sym_id() else {
        return Err(JsError::type_error("Symbol.keyFor requires a Symbol"));
    };
    match heap.symbol_key_for(sym) {
        Some(k) => {
            let owned = k.to_owned();
            Ok(JsValue::from_str_id(heap.alloc_string(owned)))
        }
        None => Ok(JsValue::UNDEFINED),
    }
}

fn symbol_to_string(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sym) = this_val.as_sym_id() else {
        return Err(JsError::type_error(
            "Symbol.prototype.toString requires a Symbol",
        ));
    };
    let desc = heap
        .get_symbol(sym)
        .description
        .map(|id| heap.get_str(id))
        .unwrap_or("");
    let s = format!("Symbol({desc})");
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn symbol_value_of(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if !this_val.is_symbol() {
        return Err(JsError::type_error(
            "Symbol.prototype.valueOf requires a Symbol",
        ));
    }
    Ok(this_val)
}

fn builtin_bigint_call(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let raw = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let val = if raw.is_object_like() {
        heap.to_primitive(invoker, raw, PrimitiveHint::Number)?
    } else {
        raw
    };
    if val.is_bigint() {
        return Ok(val);
    }
    if let Some(i) = val.as_i32() {
        return Ok(JsValue::from_bigint_id(heap.alloc_bigint(BigInt::from(i))));
    }
    if let Some(n) = val.as_number() {
        if !n.is_finite() || n.fract() != 0.0 {
            return Err(JsError::range_error(
                "The number cannot be converted to a BigInt because it is not an integer",
            ));
        }
        let bi = BigInt::from_f64(n).ok_or_else(|| {
            JsError::range_error(
                "The number cannot be converted to a BigInt because it is not an integer",
            )
        })?;
        return Ok(JsValue::from_bigint_id(heap.alloc_bigint(bi)));
    }
    if let Some(b) = val.as_bool() {
        return Ok(JsValue::from_bigint_id(
            heap.alloc_bigint(BigInt::from(i32::from(b))),
        ));
    }
    if let Some(sid) = val.as_str_id() {
        let s = heap.get_str(sid);
        let Some(bi) = parse_js_bigint_str(s) else {
            return Err(JsError::syntax_error(format!(
                "Cannot convert {s} to a BigInt"
            )));
        };
        return Ok(JsValue::from_bigint_id(heap.alloc_bigint(bi)));
    }
    Err(JsError::type_error("Cannot convert value to a BigInt"))
}

fn to_bigint_arg(heap: &mut Heap, invoker: &mut dyn JsInvoker, val: JsValue) -> JsResult<BigInt> {
    let prim = if val.is_object_like() {
        heap.to_primitive(invoker, val, PrimitiveHint::Number)?
    } else {
        val
    };
    if let Some(bid) = prim.as_bigint_id() {
        return Ok(heap.get_bigint(bid).clone());
    }
    if let Some(b) = prim.as_bool() {
        return Ok(BigInt::from(i32::from(b)));
    }
    if let Some(sid) = prim.as_str_id() {
        let s = heap.get_str(sid);
        return parse_js_bigint_str(s)
            .ok_or_else(|| JsError::syntax_error(format!("Cannot convert {s} to a BigInt")));
    }
    Err(JsError::type_error("Cannot convert value to a BigInt"))
}

const MAX_SAFE_INTEGER_U64: u64 = (1u64 << 53) - 1;
const MAX_BIGINT_BITS: u64 = 1 << 24;

/// Evaluates ECMAScript `ToIndex(value)`.
fn to_index(heap: &mut Heap, invoker: &mut dyn JsInvoker, val: JsValue) -> JsResult<u64> {
    if val.is_undefined() {
        return Ok(0);
    }
    let num = heap.to_number_checked(invoker, val)?;
    if num.is_nan() {
        return Ok(0);
    }
    if !num.is_finite() {
        return Err(JsError::range_error("Invalid index"));
    }
    let int = num.trunc();
    if int < 0.0 || int > MAX_SAFE_INTEGER_U64 as f64 {
        return Err(JsError::range_error("Invalid index"));
    }
    Ok(int as u64)
}

fn bigint_as_int_n(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let bits = to_index(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let bi = to_bigint_arg(
        heap,
        invoker,
        args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    if bits == 0 {
        return Ok(JsValue::from_bigint_id(heap.alloc_bigint(BigInt::from(0))));
    }
    if bits > bi.bits() {
        return Ok(JsValue::from_bigint_id(heap.alloc_bigint(bi)));
    }
    let bits = bits as usize;
    let modulus = BigInt::from(1u8) << bits;
    let mut r = &bi % &modulus;
    if r.is_negative() {
        r += &modulus;
    }
    let half = BigInt::from(1u8) << (bits - 1);
    if r >= half {
        r -= &modulus;
    }
    Ok(JsValue::from_bigint_id(heap.alloc_bigint(r)))
}

fn bigint_as_uint_n(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let bits = to_index(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let bi = to_bigint_arg(
        heap,
        invoker,
        args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    if bits == 0 {
        return Ok(JsValue::from_bigint_id(heap.alloc_bigint(BigInt::from(0))));
    }
    if bits >= bi.bits() && !bi.is_negative() {
        return Ok(JsValue::from_bigint_id(heap.alloc_bigint(bi)));
    }
    if bits > MAX_BIGINT_BITS && bits > bi.bits() {
        return Err(JsError::range_error("Maximum BigInt size exceeded"));
    }
    let bits = bits as usize;
    let modulus = BigInt::from(1u8) << bits;
    let mut r = &bi % &modulus;
    if r.is_negative() {
        r += &modulus;
    }
    Ok(JsValue::from_bigint_id(heap.alloc_bigint(r)))
}

fn bigint_to_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(bid) = this_val.as_bigint_id() else {
        return Err(JsError::type_error(
            "BigInt.prototype.toString requires a BigInt",
        ));
    };
    let radix = match args.first().copied() {
        None => 10u32,
        Some(v) if v.is_undefined() => 10u32,
        Some(v) => {
            let n = heap.to_number_checked(invoker, v)?.trunc();
            if !(2.0..=36.0).contains(&n) {
                return Err(JsError::range_error(
                    "toString() radix must be between 2 and 36",
                ));
            }
            n as u32
        }
    };
    let s = heap.get_bigint(bid).to_str_radix(radix);
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn bigint_value_of(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if !this_val.is_bigint() {
        return Err(JsError::type_error(
            "BigInt.prototype.valueOf requires a BigInt",
        ));
    }
    Ok(this_val)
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if args.is_empty() {
        return Ok(JsValue::from_str_id(heap.well_known.empty));
    }
    if args[0].is_symbol() {
        let id = heap.to_js_string(args[0]);
        return Ok(JsValue::from_str_id(id));
    }
    let id = heap.to_string_checked(invoker, args[0])?;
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
    // Fast path for the common `str.indexOf(needle)` form with two ASCII heap strings.
    if args.len() == 1
        && let (Some(hay_id), Some(needle_id)) = (this_val.as_str_id(), args[0].as_str_id())
    {
        let hay = heap.get_string(hay_id);
        let needle = heap.get_string(needle_id);
        if hay.is_ascii() && needle.is_ascii() {
            let pos = simd_str::find_bytes(hay.as_bytes(), needle.as_bytes())
                .map(|p| p as i32)
                .unwrap_or(-1);
            return Ok(JsValue::from_i32(pos));
        }
    }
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
        if hay.is_ascii() && needle.is_ascii() {
            let s = hay.as_bytes();
            let n = needle.as_bytes();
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
        if js_str.is_ascii() {
            return Ok(JsValue::from_str_id(heap.alloc_ascii_lowercase(sid)));
        }
        let out = js_str.as_str().to_lowercase();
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
        if js_str.is_ascii() {
            return Ok(JsValue::from_str_id(heap.alloc_ascii_uppercase(sid)));
        }
        let out = js_str.as_str().to_uppercase();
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sep_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let limit_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !sep_val.is_undefined() && !sep_val.is_null() {
        let sym_split = heap.well_known_symbols.split;
        let needs_symbol_lookup = !sep_val.is_string()
            || heap.has_object_symbol_prop(heap.protos.string_proto, sym_split);
        if needs_symbol_lookup {
            let splitter = heap.get_prop_key_invoker(invoker, sep_val, PropKey::Sym(sym_split))?;
            if heap.is_callable_val(splitter) {
                return invoker.invoke(heap, splitter, sep_val, &[this_val, limit_val]);
            }
        }
    }
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    let limit = if limit_val.is_undefined() {
        usize::MAX
    } else {
        heap.to_uint32_val(limit_val) as usize
    };
    if limit == 0 {
        return Ok(JsValue::from_arr_id(heap.alloc_array(Vec::new())));
    }
    if sep_val.is_undefined() {
        let id = if let Some(hay_id) = this_val.as_str_id() {
            hay_id
        } else {
            let s = heap.value_to_string(this_val);
            heap.alloc_string(s)
        };
        return Ok(JsValue::from_arr_id(
            heap.alloc_array(vec![JsValue::from_str_id(id)]),
        ));
    }
    if let (Some(hay_id), Some(sep_id)) = (this_val.as_str_id(), sep_val.as_str_id()) {
        let sep_bytes = heap.get_string(sep_id).as_bytes();
        let parts = if sep_bytes.is_empty() {
            heap.split_string_chars(hay_id, limit)
        } else if sep_bytes.len() == 1 && sep_bytes[0] < 0x80 {
            let delim = sep_bytes[0];
            heap.split_string_by_ascii_byte(hay_id, delim, limit)
        } else if hay_id == sep_id {
            let empty = JsValue::from_str_id(heap.well_known.empty);
            if limit == 1 {
                vec![empty]
            } else {
                vec![empty, empty]
            }
        } else {
            let sep = heap.get_string(sep_id).as_str().to_owned();
            heap.split_string_by_str(hay_id, &sep, limit)
        };
        return Ok(JsValue::from_arr_id(heap.alloc_array(parts)));
    }
    let s = heap.value_to_string(this_val);
    let sep = heap.value_to_string(sep_val);
    let parts: Vec<JsValue> = if sep.is_empty() {
        let mut buf = [0u8; 4];
        s.chars()
            .take(limit)
            .map(|c| {
                let ch = c.encode_utf8(&mut buf);
                JsValue::from_str_id(heap.alloc_str_with_ascii(ch, c.is_ascii()))
            })
            .collect()
    } else {
        s.split(&sep)
            .take(limit)
            .map(|part| JsValue::from_str_id(heap.alloc_str(part)))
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
    heap.check_heap_request(s.len().saturating_mul(count as usize))?;
    let out = s.repeat(count as usize);
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_replace(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let search_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let repl_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !search_val.is_undefined() && !search_val.is_null() {
        let sym_repl = heap.well_known_symbols.replace;
        let replacer = heap.get_prop_key_invoker(invoker, search_val, PropKey::Sym(sym_repl))?;
        if heap.is_callable_val(replacer) {
            return invoker.invoke(heap, replacer, search_val, &[this_val, repl_val]);
        }
    }
    let s = require_string(heap, this_val)?;
    let search = heap.value_to_string(search_val);
    if let Some(pos) = s.find(&search) {
        let replacement = if heap.is_callable_val(repl_val) {
            let m_val = JsValue::from_str_id(heap.alloc_string(search.clone()));
            let s_val = JsValue::from_str_id(heap.alloc_string(s.clone()));
            let r = invoker.invoke(
                heap,
                repl_val,
                JsValue::UNDEFINED,
                &[m_val, from_usize_len(pos), s_val],
            )?;
            let rsid = heap.to_string_checked(invoker, r)?;
            heap.get_str(rsid).to_owned()
        } else {
            heap.value_to_string(repl_val)
        };
        let mut out = String::with_capacity(s.len() + replacement.len());
        out.push_str(&s[..pos]);
        out.push_str(&replacement);
        out.push_str(&s[pos + search.len()..]);
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
    } else {
        Ok(JsValue::from_str_id(heap.alloc_string(s)))
    }
}

fn string_replace_all(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let search_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let repl_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(re) = heap.as_regexp(search_val)
        && !re.flags.global
    {
        return Err(JsError::type_error(
            "String.prototype.replaceAll called with a non-global RegExp argument",
        ));
    }
    if !search_val.is_undefined() && !search_val.is_null() {
        let sym_repl = heap.well_known_symbols.replace;
        let replacer = heap.get_prop_key_invoker(invoker, search_val, PropKey::Sym(sym_repl))?;
        if !replacer.is_undefined() && !replacer.is_null() {
            if !heap.is_callable_val(replacer) {
                return Err(JsError::type_error(
                    "Symbol.replace property is not a function",
                ));
            }
            return invoker.invoke(heap, replacer, search_val, &[this_val, repl_val]);
        }
    }
    let s = require_string(heap, this_val)?;
    let search = heap.value_to_string(search_val);
    if heap.is_callable_val(repl_val) {
        let s_val = JsValue::from_str_id(heap.alloc_string(s.clone()));
        let root_len = heap.temp_roots.len();
        heap.temp_roots.push(s_val);
        let res = (|| -> JsResult<JsValue> {
            let mut out = String::with_capacity(s.len());
            let mut last = 0usize;
            if search.is_empty() {
                for (i, ch) in s.char_indices() {
                    let empty = JsValue::from_str_id(heap.well_known.empty);
                    let r = invoker.invoke(
                        heap,
                        repl_val,
                        JsValue::UNDEFINED,
                        &[empty, from_usize_len(i), s_val],
                    )?;
                    let rsid = heap.to_string_checked(invoker, r)?;
                    out.push_str(heap.get_str(rsid));
                    out.push(ch);
                }
                let empty = JsValue::from_str_id(heap.well_known.empty);
                let r = invoker.invoke(
                    heap,
                    repl_val,
                    JsValue::UNDEFINED,
                    &[empty, from_usize_len(s.len()), s_val],
                )?;
                let rsid = heap.to_string_checked(invoker, r)?;
                out.push_str(heap.get_str(rsid));
            } else {
                while let Some(rel) = s[last..].find(&search) {
                    let pos = last + rel;
                    out.push_str(&s[last..pos]);
                    let m_val = JsValue::from_str_id(heap.alloc_string(search.clone()));
                    let r = invoker.invoke(
                        heap,
                        repl_val,
                        JsValue::UNDEFINED,
                        &[m_val, from_usize_len(pos), s_val],
                    )?;
                    let rsid = heap.to_string_checked(invoker, r)?;
                    out.push_str(heap.get_str(rsid));
                    last = pos + search.len();
                }
                out.push_str(&s[last..]);
            }
            Ok(JsValue::from_str_id(heap.alloc_string(out)))
        })();
        heap.temp_roots.truncate(root_len);
        return res;
    }
    let replacement = heap.value_to_string(repl_val);
    let out = s.replace(&search, &replacement);
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn string_match(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let re_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !re_arg.is_undefined() && !re_arg.is_null() {
        let sym_m = heap.well_known_symbols.match_sym;
        let matcher = heap.get_prop_key_invoker(invoker, re_arg, PropKey::Sym(sym_m))?;
        if heap.is_callable_val(matcher) {
            return invoker.invoke(heap, matcher, re_arg, &[this_val]);
        }
    }
    let pat = if re_arg.is_undefined() {
        String::new()
    } else {
        let sid = heap.to_string_checked(invoker, re_arg)?;
        heap.get_str(sid).to_owned()
    };
    let rx = JsValue::from_obj_id(heap.alloc_regexp(&pat, "")?);
    crate::regexp::regexp_sym_match(heap, invoker, rx, &[this_val])
}

fn string_match_all(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let re_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(re) = heap.as_regexp(re_arg)
        && !re.flags.global
    {
        return Err(JsError::type_error(
            "String.prototype.matchAll called with a non-global RegExp argument",
        ));
    }
    if !re_arg.is_undefined() && !re_arg.is_null() {
        let sym_ma = heap.well_known_symbols.match_all;
        let matcher = heap.get_prop_key_invoker(invoker, re_arg, PropKey::Sym(sym_ma))?;
        if !matcher.is_undefined() && !matcher.is_null() {
            if !heap.is_callable_val(matcher) {
                return Err(JsError::type_error(
                    "Symbol.matchAll property is not a function",
                ));
            }
            return invoker.invoke(heap, matcher, re_arg, &[this_val]);
        }
    }
    let pat = if re_arg.is_undefined() {
        String::new()
    } else {
        let sid = heap.to_string_checked(invoker, re_arg)?;
        heap.get_str(sid).to_owned()
    };
    let rx = JsValue::from_obj_id(heap.alloc_regexp(&pat, "g")?);
    crate::regexp::regexp_sym_match_all(heap, invoker, rx, &[this_val])
}

fn string_search(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let re_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !re_arg.is_undefined() && !re_arg.is_null() {
        let sym_s = heap.well_known_symbols.search;
        let searcher = heap.get_prop_key_invoker(invoker, re_arg, PropKey::Sym(sym_s))?;
        if heap.is_callable_val(searcher) {
            return invoker.invoke(heap, searcher, re_arg, &[this_val]);
        }
    }
    let pat = if re_arg.is_undefined() {
        String::new()
    } else {
        let sid = heap.to_string_checked(invoker, re_arg)?;
        heap.get_str(sid).to_owned()
    };
    let rx = JsValue::from_obj_id(heap.alloc_regexp(&pat, "")?);
    crate::regexp::regexp_sym_search(heap, invoker, rx, &[this_val])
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
    heap.check_heap_request(target_len)?;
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
    heap.check_heap_request(target_len)?;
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
        heap.check_heap_request((n as usize).saturating_mul(size_of::<JsValue>()))?;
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
    let items = if src.is_array() || src.is_string() || src.is_set() || src.is_map() {
        heap.collect_iterable(invoker, src)?
    } else if let Some(oid) = src.as_obj_id() {
        let sym_iter = heap.well_known_symbols.iterator;
        let has_iter = heap.has_object_symbol_prop(oid, sym_iter);
        if has_iter {
            heap.collect_iterable(invoker, src)?
        } else {
            let len_val = heap.get_object_prop(oid, heap.well_known.length);
            let len = heap.to_uint32_val(len_val) as usize;
            heap.check_heap_request(len.saturating_mul(size_of::<JsValue>()))?;
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let v = heap.get_element(src, JsValue::from_i32(i as i32))?;
                out.push(v);
            }
            out
        }
    } else {
        Vec::new()
    };

    let out_id = heap.alloc_array(items);
    if let Some(cb) = map_fn {
        let root_mark = heap.push_gc_root(JsValue::from_arr_id(out_id));
        let res = (|| -> JsResult<()> {
            let len = heap.get_array(out_id).elements.len();
            for i in 0..len {
                let item = heap.get_array(out_id).elements[i];
                let mapped = invoker.invoke(
                    heap,
                    cb,
                    JsValue::UNDEFINED,
                    &[item, JsValue::from_i32(i as i32)],
                )?;
                heap.get_array_mut(out_id).elements[i] = mapped;
            }
            Ok(())
        })();
        heap.truncate_gc_roots(root_mark);
        res?;
    }
    Ok(JsValue::from_arr_id(out_id))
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

#[inline]
fn require_mutable_array(heap: &Heap, this_val: JsValue) -> JsResult<sje_value::ArrId> {
    let aid = require_array(this_val)?;
    if heap.array_is_frozen(aid) {
        return Err(JsError::type_error("Cannot modify frozen array"));
    }
    Ok(aid)
}

#[inline]
fn array_uses_property_ops(heap: &Heap, aid: sje_value::ArrId) -> bool {
    let arr = heap.get_array(aid);
    arr.extra_props.is_some() || !arr.length_writable
}

fn array_push(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_mutable_array(heap, this_val)?;
    if array_uses_property_ops(heap, aid) {
        let mut len = heap.get_array(aid).elements.len();
        for &arg in args {
            heap.array_set_index_strict(invoker, aid, len, arg)?;
            len += 1;
        }
        heap.array_set_length_strict(aid, len)?;
        return Ok(JsValue::from_number(len as f64));
    }
    heap.charge_array_growth(args.len())?;
    let elems = &mut heap.get_array_mut(aid).elements;
    elems.extend_from_slice(args);
    let len = elems.len();
    heap.sync_array_view(aid);
    Ok(from_usize_len(len))
}

fn array_pop(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_mutable_array(heap, this_val)?;
    if array_uses_property_ops(heap, aid) {
        let len = heap.get_array(aid).elements.len();
        if len == 0 {
            heap.array_set_length_strict(aid, 0)?;
            return Ok(JsValue::UNDEFINED);
        }
        let new_len = len - 1;
        let popped = heap.array_get_index(invoker, aid, new_len)?;
        heap.array_delete_index_strict(invoker, aid, new_len)?;
        heap.array_set_length_strict(aid, new_len)?;
        return Ok(popped);
    }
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_mutable_array(heap, this_val)?;
    if array_uses_property_ops(heap, aid) {
        let len = heap.get_array(aid).elements.len();
        if len == 0 {
            heap.array_set_length_strict(aid, 0)?;
            return Ok(JsValue::UNDEFINED);
        }
        let first = heap.array_get_index(invoker, aid, 0)?;
        let root_mark = heap.temp_roots_mark();
        heap.push_temp_root(first);
        let res = (|| -> JsResult<()> {
            for k in 1..len {
                let from_val = heap.array_get_index(invoker, aid, k)?;
                heap.array_set_index_strict(invoker, aid, k - 1, from_val)?;
            }
            heap.array_delete_index_strict(invoker, aid, len - 1)?;
            heap.array_set_length_strict(aid, len - 1)?;
            Ok(())
        })();
        heap.truncate_temp_roots(root_mark);
        res?;
        return Ok(first);
    }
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_mutable_array(heap, this_val)?;
    if array_uses_property_ops(heap, aid) {
        let len = heap.get_array(aid).elements.len();
        let arg_count = args.len();
        if arg_count > 0 {
            for k in (0..len).rev() {
                let from_val = heap.array_get_index(invoker, aid, k)?;
                heap.array_set_index_strict(invoker, aid, k + arg_count, from_val)?;
            }
            for (j, &val) in args.iter().enumerate() {
                heap.array_set_index_strict(invoker, aid, j, val)?;
            }
        }
        heap.array_set_length_strict(aid, len + arg_count)?;
        return Ok(JsValue::from_number((len + arg_count) as f64));
    }
    heap.charge_array_growth(args.len())?;
    let elems = &mut heap.get_array_mut(aid).elements;
    elems.splice(0..0, args.iter().copied());
    let len = elems.len();
    heap.sync_array_view(aid);
    Ok(from_usize_len(len))
}

fn array_at(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let idx_raw = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    let len = heap.get_array(aid).elements.len() as i32;
    let idx = if idx_raw < 0 { len + idx_raw } else { idx_raw };
    if idx < 0 || idx >= len {
        Ok(JsValue::UNDEFINED)
    } else {
        heap.array_read_index(invoker, aid, idx as usize)
    }
}

fn array_slice(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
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
        heap.array_read_range(invoker, aid, start, end)?
    } else {
        Vec::new()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(slice)))
}

fn array_splice(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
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
    if heap.array_is_frozen(aid) {
        return Err(JsError::type_error("Cannot modify frozen array"));
    }
    if array_uses_property_ops(heap, aid) {
        let len = len as usize;
        let item_count = insert.len();
        let root_len = heap.temp_roots.len();
        let res = (|| {
            let mut removed = Vec::with_capacity(delete_count);
            for k in 0..delete_count {
                let val = heap.array_get_index(invoker, aid, start + k)?;
                heap.temp_roots.push(val);
                removed.push(val);
            }
            if item_count < delete_count {
                for k in start..(len - delete_count) {
                    let from_val = heap.array_get_index(invoker, aid, k + delete_count)?;
                    heap.array_set_index_strict(invoker, aid, k + item_count, from_val)?;
                }
                for k in (len - delete_count + item_count..len).rev() {
                    heap.array_delete_index_strict(invoker, aid, k)?;
                }
            } else if item_count > delete_count {
                for k in (start..(len - delete_count)).rev() {
                    let from_val = heap.array_get_index(invoker, aid, k + delete_count)?;
                    heap.array_set_index_strict(invoker, aid, k + item_count, from_val)?;
                }
            }
            for (i, &val) in insert.iter().enumerate() {
                heap.array_set_index_strict(invoker, aid, start + i, val)?;
            }
            heap.array_set_length_strict(aid, len - delete_count + item_count)?;
            Ok(removed)
        })();
        heap.temp_roots.truncate(root_len);
        let removed = res?;
        return Ok(JsValue::from_arr_id(heap.alloc_array(removed)));
    }
    heap.charge_array_growth(insert.len().saturating_sub(delete_count))?;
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let root_len = heap.temp_roots.len();
    let res = (|| {
        let mut out = heap.array_read_all(invoker, aid)?;
        if !args.is_empty() {
            heap.temp_roots.extend_from_slice(&out);
            for &arg in args {
                if let Some(other) = arg.as_arr_id() {
                    let items = heap.array_read_all(invoker, other)?;
                    heap.temp_roots.extend_from_slice(&items);
                    out.extend(items);
                } else {
                    out.push(arg);
                }
            }
        }
        Ok(out)
    })();
    heap.temp_roots.truncate(root_len);
    let out = res?;
    Ok(JsValue::from_arr_id(heap.alloc_array(out)))
}

fn array_join(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    enum JoinSep {
        Comma,
        Str(StrId),
    }

    let len = heap.get_array(aid).elements.len();
    let sep = match args.first().copied() {
        None => JoinSep::Comma,
        Some(v) if v.is_undefined() => JoinSep::Comma,
        Some(v) => {
            if let Some(sid) = v.as_str_id() {
                JoinSep::Str(sid)
            } else {
                let root_mark = heap.temp_roots_mark();
                heap.push_temp_root(this_val);
                let sid_res = heap.to_string_checked(invoker, v);
                heap.truncate_temp_roots(root_mark);
                JoinSep::Str(sid_res?)
            }
        }
    };
    if heap.active_array_joins.contains(&aid) {
        return Ok(JsValue::from_str_id(heap.well_known.empty));
    }
    if len == 0 {
        return Ok(JsValue::from_str_id(heap.well_known.empty));
    }
    if len == 1
        && heap.get_array(aid).extra_props.is_none()
        && let Some(el) = heap.get_array(aid).elements.first().copied()
    {
        if el.is_nullish() {
            return Ok(JsValue::from_str_id(heap.well_known.empty));
        }
        if let Some(sid) = el.as_str_id() {
            return Ok(JsValue::from_str_id(sid));
        }
        if let Some(b) = el.as_bool() {
            return Ok(JsValue::from_str_id(if b {
                heap.well_known.true_str
            } else {
                heap.well_known.false_str
            }));
        }
        if let Some(i) = el.as_i32() {
            let mut buf = [0u8; 12];
            let s = sje_value::format_i32_buf(i, &mut buf);
            return Ok(JsValue::from_str_id(heap.alloc_str_with_ascii(s, true)));
        }
        if el.as_f64_only().is_some() || el.is_bigint() {
            let s = heap.value_to_string(el);
            return Ok(JsValue::from_str_id(heap.alloc_string_with_ascii(s, true)));
        }
    }

    if len >= 2 && heap.get_array(aid).extra_props.is_none() {
        let (sep_str, sep_is_ascii) = match sep {
            JoinSep::Comma => (",", true),
            JoinSep::Str(sid) => {
                let js_str = heap.get_string(sid);
                (js_str.as_str(), js_str.is_ascii())
            }
        };
        let strings = &heap.strings;
        let elems = &heap.get_array(aid).elements;
        if elems.len() >= len {
            let slice = &elems[..len];
            let (mut total_len, mut len_overflow) = sep_str.len().overflowing_mul(len - 1);
            let mut ascii_flags = if sep_is_ascii {
                crate::heap::STR_FLAG_ASCII
            } else {
                0
            };
            let mut all_strings = true;
            let mut has_other = false;
            let mut fast_ok = true;
            for &el in slice {
                if let Some(sid) = el.as_str_id() {
                    let js_str = strings[sid.index()].as_ref().expect("valid StrId");
                    let (next, ovf) = total_len.overflowing_add(js_str.len());
                    total_len = next;
                    len_overflow |= ovf;
                    ascii_flags &= js_str.raw_meta();
                } else {
                    all_strings = false;
                    if let Some(i) = el.as_i32() {
                        let (next, ovf) = total_len.overflowing_add(sje_value::i32_decimal_len(i));
                        total_len = next;
                        len_overflow |= ovf;
                    } else if el.is_nullish() {
                        // Nullish elements contribute an empty string.
                    } else if let Some(b) = el.as_bool() {
                        let (next, ovf) = total_len.overflowing_add(if b { 4 } else { 5 });
                        total_len = next;
                        len_overflow |= ovf;
                    } else if el.as_f64_only().is_some() || el.is_bigint() {
                        has_other = true;
                        let (next, ovf) = total_len.overflowing_add(16);
                        total_len = next;
                        len_overflow |= ovf;
                    } else {
                        fast_ok = false;
                        break;
                    }
                }
            }
            if fast_ok && !len_overflow {
                if !has_other && total_len == 0 {
                    return Ok(JsValue::from_str_id(heap.well_known.empty));
                }
                let all_ascii = (ascii_flags & crate::heap::STR_FLAG_ASCII) != 0;

                if all_strings {
                    let sep_bytes = sep_str.as_bytes();
                    // SAFETY:
                    // - Pass 1 verified every element in `slice` is a valid `StrId` in
                    //   `strings` and summed `sep_bytes.len() * (slice.len() - 1) + sum(elem.len()) == total_len`
                    //   without overflow, and `heap` has not been mutated since Pass 1.
                    // - `dst` has capacity at least `total_len` and never overlaps `strings`
                    //   or `sep_bytes`.
                    // - Every copied slice comes from a valid UTF-8 `&str`.
                    let write_all_strings = |mut dst: *mut u8| unsafe {
                        let first = strings
                            .get_unchecked(slice[0].as_str_id().unwrap_unchecked().index())
                            .as_ref()
                            .unwrap_unchecked()
                            .as_bytes();
                        crate::heap::copy_short_nonoverlapping(first.as_ptr(), dst, first.len());
                        dst = dst.add(first.len());

                        if sep_bytes.is_empty() {
                            for &el in &slice[1..] {
                                let s = strings
                                    .get_unchecked(el.as_str_id().unwrap_unchecked().index())
                                    .as_ref()
                                    .unwrap_unchecked()
                                    .as_bytes();
                                crate::heap::copy_short_nonoverlapping(s.as_ptr(), dst, s.len());
                                dst = dst.add(s.len());
                            }
                        } else if sep_bytes.len() == 1 {
                            let sep_byte = sep_bytes[0];
                            for &el in &slice[1..] {
                                *dst = sep_byte;
                                dst = dst.add(1);
                                let s = strings
                                    .get_unchecked(el.as_str_id().unwrap_unchecked().index())
                                    .as_ref()
                                    .unwrap_unchecked()
                                    .as_bytes();
                                crate::heap::copy_short_nonoverlapping(s.as_ptr(), dst, s.len());
                                dst = dst.add(s.len());
                            }
                        } else {
                            for &el in &slice[1..] {
                                crate::heap::copy_short_nonoverlapping(
                                    sep_bytes.as_ptr(),
                                    dst,
                                    sep_bytes.len(),
                                );
                                dst = dst.add(sep_bytes.len());
                                let s = strings
                                    .get_unchecked(el.as_str_id().unwrap_unchecked().index())
                                    .as_ref()
                                    .unwrap_unchecked()
                                    .as_bytes();
                                crate::heap::copy_short_nonoverlapping(s.as_ptr(), dst, s.len());
                                dst = dst.add(s.len());
                            }
                        }
                        dst
                    };

                    if total_len <= crate::heap::STRING_ARENA_MAX_LEN {
                        let mut stack_buf = [std::mem::MaybeUninit::<u8>::uninit();
                            crate::heap::STRING_ARENA_MAX_LEN];
                        let base_ptr = stack_buf.as_mut_ptr().cast::<u8>();
                        let end_ptr = write_all_strings(base_ptr);
                        debug_assert_eq!(
                            unsafe { end_ptr.offset_from(base_ptr) } as usize,
                            total_len
                        );
                        // SAFETY: `write_all_strings` wrote `total_len` valid UTF-8 bytes into `stack_buf`.
                        let joined = unsafe {
                            std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                                base_ptr, total_len,
                            ))
                        };
                        return Ok(JsValue::from_str_id(
                            heap.alloc_str_with_ascii(joined, all_ascii),
                        ));
                    }

                    let mut buf = Vec::<u8>::with_capacity(total_len);
                    let base_ptr = buf.as_mut_ptr();
                    let end_ptr = write_all_strings(base_ptr);
                    debug_assert_eq!(unsafe { end_ptr.offset_from(base_ptr) } as usize, total_len);
                    // SAFETY: `write_all_strings` wrote `total_len` valid UTF-8 bytes into `buf`.
                    let out = unsafe {
                        buf.set_len(total_len);
                        String::from_utf8_unchecked(buf)
                    };

                    return Ok(JsValue::from_str_id(
                        heap.alloc_string_with_ascii(out, all_ascii),
                    ));
                }

                let mut out = String::with_capacity(total_len);
                let mut i32_buf = [0u8; 12];
                let push_elem = |out: &mut String, i32_buf: &mut [u8; 12], el: JsValue| {
                    if let Some(sid) = el.as_str_id() {
                        out.push_str(heap.get_string(sid).as_str());
                    } else if let Some(i) = el.as_i32() {
                        out.push_str(sje_value::format_i32_buf(i, i32_buf));
                    } else if el.is_nullish() {
                        // Nullish elements contribute an empty string.
                    } else if let Some(b) = el.as_bool() {
                        out.push_str(if b { "true" } else { "false" });
                    } else {
                        let tmp = heap.value_to_string(el);
                        out.push_str(&tmp);
                    }
                };

                push_elem(&mut out, &mut i32_buf, slice[0]);
                if sep_str.is_empty() {
                    for &el in &slice[1..] {
                        push_elem(&mut out, &mut i32_buf, el);
                    }
                } else {
                    for &el in &slice[1..] {
                        out.push_str(sep_str);
                        push_elem(&mut out, &mut i32_buf, el);
                    }
                }

                return Ok(JsValue::from_str_id(
                    heap.alloc_string_with_ascii(out, all_ascii),
                ));
            }
        }
    }

    let sep_owned = match sep {
        JoinSep::Comma => ",".to_owned(),
        JoinSep::Str(sid) => heap.get_str(sid).to_owned(),
    };
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(this_val);
    heap.active_array_joins.push(aid);
    let res = (|| -> JsResult<String> {
        let mut out = String::new();
        for idx in 0..len {
            if idx > 0 {
                out.push_str(&sep_owned);
            }
            let el =
                heap.get_element_invoker(invoker, this_val, JsValue::from_number(idx as f64))?;
            if !el.is_nullish() && !el.is_empty() {
                let el_mark = heap.temp_roots_mark();
                heap.push_temp_root(el);
                let sid_res = heap.to_string_checked(invoker, el);
                heap.truncate_temp_roots(el_mark);
                let sid = sid_res?;
                out.push_str(heap.get_str(sid));
            }
        }
        Ok(out)
    })();
    heap.active_array_joins.pop();
    heap.truncate_temp_roots(root_mark);
    Ok(JsValue::from_str_id(heap.alloc_string(res?)))
}

fn array_reverse(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_mutable_array(heap, this_val)?;
    if heap.get_array(aid).extra_props.is_some() {
        let len = heap.get_array(aid).elements.len();
        for lower in 0..(len / 2) {
            let upper = len - lower - 1;
            let root_mark = heap.temp_roots_mark();
            let step_res = (|| -> JsResult<()> {
                let lower_val = heap.array_get_index(invoker, aid, lower)?;
                heap.push_temp_root(lower_val);
                let upper_val = heap.array_get_index(invoker, aid, upper)?;
                heap.push_temp_root(upper_val);
                heap.array_set_index_strict(invoker, aid, lower, upper_val)?;
                heap.array_set_index_strict(invoker, aid, upper, lower_val)?;
                Ok(())
            })();
            heap.truncate_temp_roots(root_mark);
            step_res?;
        }
        return Ok(this_val);
    }
    heap.get_array_mut(aid).elements.reverse();
    Ok(this_val)
}

fn array_index_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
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
    let len_usize = len as usize;
    for idx in from..len_usize {
        let el = heap.array_read_index(invoker, aid, idx)?;
        if heap.strict_eq(el, target) {
            return Ok(JsValue::from_i32(idx as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn array_last_index_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len() as i32;
    if len == 0 {
        return Ok(JsValue::from_i32(-1));
    }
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
        let el = heap.array_read_index(invoker, aid, idx)?;
        if heap.strict_eq(el, target) {
            return Ok(JsValue::from_i32(idx as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn array_includes(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_array(this_val)?;
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let len = heap.get_array(aid).elements.len();
    for idx in 0..len {
        let el = heap.array_read_index(invoker, aid, idx)?;
        if heap.same_value_zero(el, target) {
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
        let el = heap.array_read_index(invoker, aid, i)?;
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
    let out_id = heap.alloc_array(Vec::with_capacity(len));
    let root_mark = heap.push_gc_root(JsValue::from_arr_id(out_id));
    let res = (|| -> JsResult<()> {
        for i in 0..len {
            let el = heap.array_read_index(invoker, aid, i)?;
            let mapped = invoker.invoke(
                heap,
                cb,
                this_arg,
                &[el, JsValue::from_i32(i as i32), this_val],
            )?;
            heap.charge_array_growth(1)?;
            heap.get_array_mut(out_id).elements.push(mapped);
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    heap.sync_array_view(out_id);
    Ok(JsValue::from_arr_id(out_id))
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
    let out_id = heap.alloc_array(Vec::new());
    let root_mark = heap.push_gc_root(JsValue::from_arr_id(out_id));
    let el_slot = heap.push_gc_root(JsValue::UNDEFINED);
    let res = (|| -> JsResult<()> {
        for i in 0..len {
            let el = heap.array_read_index(invoker, aid, i)?;
            heap.temp_roots[el_slot] = el;
            let keep = invoker.invoke(
                heap,
                cb,
                this_arg,
                &[el, JsValue::from_i32(i as i32), this_val],
            )?;
            if heap.to_boolean(keep) {
                heap.charge_array_growth(1)?;
                heap.get_array_mut(out_id).elements.push(el);
            }
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    heap.sync_array_view(out_id);
    Ok(JsValue::from_arr_id(out_id))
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
        (heap.array_read_index(invoker, aid, 0)?, 1)
    };
    let root_len = heap.temp_roots.len();
    heap.temp_roots.push(acc);
    let res = (|| {
        for i in start..len {
            let el = heap.array_read_index(invoker, aid, i)?;
            acc = invoker.invoke(
                heap,
                cb,
                JsValue::UNDEFINED,
                &[acc, el, JsValue::from_i32(i as i32), this_val],
            )?;
            heap.temp_roots[root_len] = acc;
        }
        Ok(acc)
    })();
    heap.temp_roots.truncate(root_len);
    res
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
        (heap.array_read_index(invoker, aid, len - 1)?, len - 1)
    };
    let root_len = heap.temp_roots.len();
    heap.temp_roots.push(acc);
    let res = (|| {
        for i in (0..start_rev).rev() {
            let el = heap.array_read_index(invoker, aid, i)?;
            acc = invoker.invoke(
                heap,
                cb,
                JsValue::UNDEFINED,
                &[acc, el, JsValue::from_i32(i as i32), this_val],
            )?;
            heap.temp_roots[root_len] = acc;
        }
        Ok(acc)
    })();
    heap.temp_roots.truncate(root_len);
    res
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
        let el = heap.array_read_index(invoker, aid, i)?;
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
        let el = heap.array_read_index(invoker, aid, i)?;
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
    let el_slot = heap.push_gc_root(JsValue::UNDEFINED);
    let found = (|| -> JsResult<JsValue> {
        for i in 0..len {
            let el = heap.array_read_index(invoker, aid, i)?;
            heap.temp_roots[el_slot] = el;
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
    })();
    heap.truncate_gc_roots(el_slot);
    found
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
        let el = heap.array_read_index(invoker, aid, i)?;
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
    invoker: &mut dyn JsInvoker,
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
    if heap.array_is_frozen(aid) {
        return Err(JsError::type_error("Cannot modify frozen array"));
    }
    if start < end {
        if heap.get_array(aid).extra_props.is_some() {
            for k in start..end {
                heap.array_set_index_strict(invoker, aid, k, val)?;
            }
        } else {
            heap.get_array_mut(aid).elements[start..end].fill(val);
        }
    }
    Ok(this_val)
}

fn array_flat(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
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
    let source_len = heap.get_array(aid).elements.len();
    let root_mark = heap.temp_roots_mark();
    let res = (|| -> JsResult<Vec<JsValue>> {
        let mut out = Vec::new();
        flatten_into(heap, invoker, aid, source_len, depth, &mut out)?;
        Ok(out)
    })();
    let out = res.map(|vals| JsValue::from_arr_id(heap.alloc_array(vals)));
    heap.truncate_temp_roots(root_mark);
    out
}

fn flatten_into(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    aid: sje_value::ArrId,
    source_len: usize,
    depth: usize,
    out: &mut Vec<JsValue>,
) -> JsResult<()> {
    for idx in 0..source_len {
        let Some(raw) = heap.get_array(aid).elements.get(idx).copied() else {
            continue;
        };
        if raw.is_empty() {
            let has_extra = heap.get_array(aid).extra_props.is_some_and(|extra| {
                let key = heap.intern(&idx.to_string());
                heap.has_own_object_prop(extra, key)
            });
            if !has_extra {
                continue;
            }
        }
        let el = heap.array_read_index(invoker, aid, idx)?;
        heap.push_temp_root(el);
        if depth > 0
            && let Some(sub) = el.as_arr_id()
        {
            let sub_len = heap.get_array(sub).elements.len();
            flatten_into(heap, invoker, sub, sub_len, depth - 1, out)?;
        } else {
            out.push(el);
        }
    }
    Ok(())
}

fn array_sort(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_mutable_array(heap, this_val)?;
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    let mut elems = heap.array_read_all(invoker, aid)?;
    let root_mark = heap.push_gc_roots(&elems);
    if let Some(cmp_fn) = cmp {
        heap.push_gc_root(cmp_fn);
    }
    let sort_res = (|| {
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
        if heap.array_is_frozen(aid) {
            return Err(JsError::type_error("Cannot modify frozen array"));
        }
        if heap.get_array(aid).extra_props.is_some() {
            for (i, v) in elems.into_iter().enumerate() {
                heap.array_set_index_strict(invoker, aid, i, v)?;
            }
        } else {
            heap.get_array_mut(aid).elements = elems;
            heap.sync_array_view(aid);
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    sort_res?;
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

fn proxy_is_key_enumerable(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    oid: sje_value::ObjId,
    key: sje_value::StrId,
    k_enum: sje_value::StrId,
) -> JsResult<bool> {
    let desc = heap.proxy_get_own_property_descriptor(invoker, oid, PropKey::Str(key))?;
    if desc.is_undefined() {
        return Ok(false);
    }
    let is_enum = heap.get_property_invoker(invoker, desc, k_enum)?;
    Ok(heap.to_boolean(is_enum))
}

fn object_keys(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = heap.temp_roots_mark();
    let res = (|| -> JsResult<Vec<JsValue>> {
        if let Some(oid) = target.as_obj_id() {
            if heap.is_proxy_obj(oid) {
                let own_keys = heap.proxy_own_keys(invoker, oid)?;
                for &k in &own_keys {
                    if let PropKey::Str(s) = k {
                        heap.push_temp_root(JsValue::from_str_id(s));
                    }
                }
                let k_enum = heap.intern("enumerable");
                let mut out = Vec::new();
                for k in own_keys {
                    if let PropKey::Str(s) = k
                        && proxy_is_key_enumerable(heap, invoker, oid, s, k_enum)?
                    {
                        out.push(JsValue::from_str_id(s));
                    }
                }
                Ok(out)
            } else {
                Ok(heap
                    .object_own_keys_mut(oid)
                    .into_iter()
                    .map(JsValue::from_str_id)
                    .collect())
            }
        } else if let Some(aid) = target.as_arr_id() {
            let len = heap.get_array(aid).elements.len();
            let extra = heap.get_array(aid).extra_props;
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let s = heap.intern(&i.to_string());
                if let Some(e) = extra
                    && let Some(attrs) = heap.get_own_prop_attrs(e, PropKey::Str(s))
                    && !attrs.enumerable
                {
                    continue;
                }
                out.push(JsValue::from_str_id(s));
            }
            Ok(out)
        } else {
            Ok(Vec::new())
        }
    })();
    let out = res.map(|keys| JsValue::from_arr_id(heap.alloc_array(keys)));
    heap.truncate_temp_roots(root_mark);
    out
}

fn object_values(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = heap.temp_roots_mark();
    let res = (|| -> JsResult<Vec<JsValue>> {
        let mut vals = Vec::new();
        if let Some(oid) = target.as_obj_id() {
            if heap.is_proxy_obj(oid) {
                let own_keys = heap.proxy_own_keys(invoker, oid)?;
                for &k in &own_keys {
                    if let PropKey::Str(s) = k {
                        heap.push_temp_root(JsValue::from_str_id(s));
                    }
                }
                let k_enum = heap.intern("enumerable");
                for k in own_keys {
                    if let PropKey::Str(s) = k
                        && proxy_is_key_enumerable(heap, invoker, oid, s, k_enum)?
                    {
                        let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(s))?;
                        heap.push_temp_root(v);
                        vals.push(v);
                    }
                }
            } else {
                let keys = heap.object_own_keys_mut(oid);
                for &k in &keys {
                    heap.push_temp_root(JsValue::from_str_id(k));
                }
                for k in keys {
                    let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                    heap.push_temp_root(v);
                    vals.push(v);
                }
            }
        } else if let Some(aid) = target.as_arr_id() {
            if heap.get_array(aid).extra_props.is_some() {
                let len = heap.get_array(aid).elements.len();
                for i in 0..len {
                    let Some(elem) = heap.get_array(aid).elements.get(i).copied() else {
                        continue;
                    };
                    let s = heap.intern(&i.to_string());
                    let v = if let Some(e) = heap.get_array(aid).extra_props
                        && let Some(attrs) = heap.get_own_prop_attrs(e, PropKey::Str(s))
                    {
                        if !attrs.enumerable {
                            continue;
                        }
                        heap.get_prop_key_invoker(invoker, target, PropKey::Str(s))?
                    } else {
                        elem
                    };
                    heap.push_temp_root(v);
                    vals.push(v);
                }
            } else {
                vals = heap.get_array(aid).elements.clone();
            }
        }
        Ok(vals)
    })();
    let out = res.map(|vals| JsValue::from_arr_id(heap.alloc_array(vals)));
    heap.truncate_temp_roots(root_mark);
    out
}

fn object_entries(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = heap.temp_roots_mark();
    let res = (|| -> JsResult<Vec<JsValue>> {
        let mut pairs = Vec::new();
        if let Some(oid) = target.as_obj_id() {
            if heap.is_proxy_obj(oid) {
                let own_keys = heap.proxy_own_keys(invoker, oid)?;
                for &k in &own_keys {
                    if let PropKey::Str(s) = k {
                        heap.push_temp_root(JsValue::from_str_id(s));
                    }
                }
                let k_enum = heap.intern("enumerable");
                for k in own_keys {
                    if let PropKey::Str(s) = k
                        && proxy_is_key_enumerable(heap, invoker, oid, s, k_enum)?
                    {
                        let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(s))?;
                        let pair = JsValue::from_arr_id(
                            heap.alloc_array(vec![JsValue::from_str_id(s), v]),
                        );
                        heap.push_temp_root(pair);
                        pairs.push(pair);
                    }
                }
            } else {
                let keys = heap.object_own_keys_mut(oid);
                for &k in &keys {
                    heap.push_temp_root(JsValue::from_str_id(k));
                }
                for k in keys {
                    let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                    let pair =
                        JsValue::from_arr_id(heap.alloc_array(vec![JsValue::from_str_id(k), v]));
                    heap.push_temp_root(pair);
                    pairs.push(pair);
                }
            }
        } else if let Some(aid) = target.as_arr_id() {
            if heap.get_array(aid).extra_props.is_some() {
                let len = heap.get_array(aid).elements.len();
                for i in 0..len {
                    let Some(elem) = heap.get_array(aid).elements.get(i).copied() else {
                        continue;
                    };
                    let s = heap.intern(&i.to_string());
                    let v = if let Some(e) = heap.get_array(aid).extra_props
                        && let Some(attrs) = heap.get_own_prop_attrs(e, PropKey::Str(s))
                    {
                        if !attrs.enumerable {
                            continue;
                        }
                        heap.get_prop_key_invoker(invoker, target, PropKey::Str(s))?
                    } else {
                        elem
                    };
                    let pair =
                        JsValue::from_arr_id(heap.alloc_array(vec![JsValue::from_str_id(s), v]));
                    heap.push_temp_root(pair);
                    pairs.push(pair);
                }
            } else {
                let elems = heap.get_array(aid).elements.clone();
                for (i, v) in elems.into_iter().enumerate() {
                    let k = JsValue::from_str_id(heap.alloc_string(i.to_string()));
                    pairs.push(JsValue::from_arr_id(heap.alloc_array(vec![k, v])));
                }
            }
        }
        Ok(pairs)
    })();
    let out = res.map(|pairs| JsValue::from_arr_id(heap.alloc_array(pairs)));
    heap.truncate_temp_roots(root_mark);
    out
}

fn object_assign(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if target.is_nullish() {
        return Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        ));
    }
    for &src in args.iter().skip(1) {
        if let Some(src_oid) = src.as_obj_id() {
            let keys = heap.object_own_keys_mut(src_oid);
            for k in keys {
                let v = heap.get_prop_key_invoker(invoker, src, PropKey::Str(k))?;
                heap.set_prop_key_invoker(invoker, target, PropKey::Str(k), v)?;
            }
            let syms = heap.object_own_symbols(src_oid);
            for s in syms {
                let is_enum = heap
                    .get_own_prop_attrs(src_oid, PropKey::Sym(s))
                    .is_some_and(|a| a.enumerable);
                if is_enum {
                    let v = heap.get_prop_key_invoker(invoker, src, PropKey::Sym(s))?;
                    heap.set_prop_key_invoker(invoker, target, PropKey::Sym(s), v)?;
                }
            }
        }
    }
    Ok(target)
}

fn object_create(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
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
    let obj_id = heap.alloc_object_with_proto(proto);
    let obj_val = JsValue::from_obj_id(obj_id);
    if let Some(&props) = args.get(1)
        && !props.is_undefined()
    {
        object_define_properties(heap, invoker, JsValue::UNDEFINED, &[obj_val, props])?;
    }
    Ok(obj_val)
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
                let pkey = heap.to_prop_key(k);
                heap.force_set_own_raw_value(obj_id, pkey, v);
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
    let pkey = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let has = if let Some(oid) = target.as_obj_id() {
        match pkey {
            PropKey::Str(s) => heap.has_own_object_prop(oid, s),
            PropKey::Sym(sym) => heap.has_own_object_symbol_prop(oid, sym),
        }
    } else if let Some(aid) = target.as_arr_id() {
        match pkey {
            PropKey::Str(s) => {
                s == heap.well_known.length
                    || heap
                        .get_str(s)
                        .parse::<usize>()
                        .is_ok_and(|i| i < heap.get_array(aid).elements.len())
            }
            PropKey::Sym(sym) => heap
                .get_array(aid)
                .extra_props
                .is_some_and(|e| heap.has_own_object_symbol_prop(e, sym)),
        }
    } else {
        false
    };
    Ok(JsValue::from_bool(has))
}

struct ParsedPropertyDescriptor {
    value: Option<JsValue>,
    writable: Option<bool>,
    get: Option<JsValue>,
    set: Option<JsValue>,
    enumerable: Option<bool>,
    configurable: Option<bool>,
}

fn parse_property_descriptor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    desc: JsValue,
) -> JsResult<ParsedPropertyDescriptor> {
    if !desc.is_object_like() {
        return Err(JsError::type_error(
            "Property description must be an object",
        ));
    }
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(desc);
    let result = (|| {
        let k_enumerable = heap.intern("enumerable");
        let k_configurable = heap.intern("configurable");
        let k_value = heap.intern("value");
        let k_writable = heap.intern("writable");
        let k_get = heap.intern("get");
        let k_set = heap.intern("set");

        let enumerable = if heap.has_property(desc, JsValue::from_str_id(k_enumerable))? {
            let v = heap.get_prop_key_invoker(invoker, desc, PropKey::Str(k_enumerable))?;
            Some(heap.to_boolean(v))
        } else {
            None
        };
        let configurable = if heap.has_property(desc, JsValue::from_str_id(k_configurable))? {
            let v = heap.get_prop_key_invoker(invoker, desc, PropKey::Str(k_configurable))?;
            Some(heap.to_boolean(v))
        } else {
            None
        };
        let value = if heap.has_property(desc, JsValue::from_str_id(k_value))? {
            let v = heap.get_prop_key_invoker(invoker, desc, PropKey::Str(k_value))?;
            heap.push_temp_root(v);
            Some(v)
        } else {
            None
        };
        let writable = if heap.has_property(desc, JsValue::from_str_id(k_writable))? {
            let v = heap.get_prop_key_invoker(invoker, desc, PropKey::Str(k_writable))?;
            Some(heap.to_boolean(v))
        } else {
            None
        };
        let get = if heap.has_property(desc, JsValue::from_str_id(k_get))? {
            let g = heap.get_prop_key_invoker(invoker, desc, PropKey::Str(k_get))?;
            if !g.is_undefined() && !heap.is_callable_val(g) {
                return Err(JsError::type_error("Getter must be a function"));
            }
            heap.push_temp_root(g);
            Some(g)
        } else {
            None
        };
        let set = if heap.has_property(desc, JsValue::from_str_id(k_set))? {
            let s = heap.get_prop_key_invoker(invoker, desc, PropKey::Str(k_set))?;
            if !s.is_undefined() && !heap.is_callable_val(s) {
                return Err(JsError::type_error("Setter must be a function"));
            }
            heap.push_temp_root(s);
            Some(s)
        } else {
            None
        };
        if (get.is_some() || set.is_some()) && (value.is_some() || writable.is_some()) {
            return Err(JsError::type_error(
                "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
            ));
        }
        Ok(ParsedPropertyDescriptor {
            value,
            writable,
            get,
            set,
            enumerable,
            configurable,
        })
    })();
    heap.truncate_temp_roots(root_mark);
    result
}

fn apply_parsed_property_descriptor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    oid: sje_value::ObjId,
    pkey: PropKey,
    desc: ParsedPropertyDescriptor,
) -> JsResult<()> {
    let root_mark = heap.temp_roots_mark();
    if let Some(v) = desc.value {
        heap.push_temp_root(v);
    }
    if let Some(g) = desc.get {
        heap.push_temp_root(g);
    }
    if let Some(s) = desc.set {
        heap.push_temp_root(s);
    }
    let defined = heap.object_define_own_property_invoker(
        invoker,
        oid,
        pkey,
        desc.value,
        desc.writable,
        desc.get,
        desc.set,
        desc.enumerable,
        desc.configurable,
    );
    heap.truncate_temp_roots(root_mark);
    if !defined? {
        return Err(JsError::type_error("Cannot define property"));
    }
    Ok(())
}

/// Returns whether `val` is a closure or native function, whose own properties the
/// `Object` reflection built-ins read through the generic exotic-object paths.
fn is_function_value(val: JsValue) -> bool {
    val.is_function() || val.is_native_fn()
}

fn object_define_property(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(oid) = target.as_obj_id() else {
        if !is_function_value(target) {
            return Err(JsError::type_error(
                "Object.defineProperty called on non-object",
            ));
        }
        let pkey = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
        let desc = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
        if !heap.define_property_from_desc(invoker, target, pkey, desc)? {
            return Err(JsError::type_error("Cannot redefine property"));
        }
        return Ok(target);
    };
    let pkey = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let desc = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    if heap.is_proxy_obj(oid) {
        if !heap.proxy_define_property(invoker, oid, pkey, desc)? {
            return Err(JsError::type_error(
                "'defineProperty' on proxy: trap returned falsish",
            ));
        }
        return Ok(target);
    }
    let parsed = parse_property_descriptor(heap, invoker, desc)?;
    apply_parsed_property_descriptor(heap, invoker, oid, pkey, parsed)?;
    Ok(target)
}

fn object_define_properties(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(oid) = target.as_obj_id() else {
        return Err(JsError::type_error(
            "Object.defineProperties called on non-object",
        ));
    };
    let props = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if props.is_nullish() {
        return Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        ));
    }
    if let Some(props_oid) = props.as_obj_id() {
        let root_mark = heap.temp_roots_mark();
        heap.push_temp_root(target);
        heap.push_temp_root(props);
        let result = (|| -> JsResult<()> {
            let keys = heap.object_own_all_keys(props_oid);
            let syms = heap.object_own_symbols(props_oid);
            let mut descriptors = Vec::with_capacity(keys.len() + syms.len());
            for k in keys {
                let pkey = PropKey::Str(k);
                if heap
                    .get_own_prop_attrs(props_oid, pkey)
                    .is_some_and(|a| a.enumerable)
                {
                    let desc = heap.get_prop_key_invoker(invoker, props, pkey)?;
                    let parsed = parse_property_descriptor(heap, invoker, desc)?;
                    if let Some(v) = parsed.value {
                        heap.push_temp_root(v);
                    }
                    if let Some(g) = parsed.get {
                        heap.push_temp_root(g);
                    }
                    if let Some(s) = parsed.set {
                        heap.push_temp_root(s);
                    }
                    descriptors.push((pkey, parsed));
                }
            }
            for s in syms {
                let pkey = PropKey::Sym(s);
                if heap
                    .get_own_prop_attrs(props_oid, pkey)
                    .is_some_and(|a| a.enumerable)
                {
                    let desc = heap.get_prop_key_invoker(invoker, props, pkey)?;
                    let parsed = parse_property_descriptor(heap, invoker, desc)?;
                    if let Some(v) = parsed.value {
                        heap.push_temp_root(v);
                    }
                    if let Some(g) = parsed.get {
                        heap.push_temp_root(g);
                    }
                    if let Some(s) = parsed.set {
                        heap.push_temp_root(s);
                    }
                    descriptors.push((pkey, parsed));
                }
            }
            for (pkey, parsed) in descriptors {
                apply_parsed_property_descriptor(heap, invoker, oid, pkey, parsed)?;
            }
            Ok(())
        })();
        heap.truncate_temp_roots(root_mark);
        result?;
    }
    Ok(target)
}

fn build_descriptor_obj(heap: &mut Heap, oid: sje_value::ObjId, pkey: PropKey) -> Option<JsValue> {
    if let PropKey::Str(k) = pkey
        && matches!(
            heap.get_object(oid).exotic(),
            Some(crate::exotic::ExoticObject::TypedArray(_))
        )
        && let Some(num) = crate::binary::canonical_numeric_index_string(heap.get_str(k))
    {
        let len = heap.typed_array_len_checked(oid)?;
        let idx = crate::binary::valid_integer_index(num, len)?;
        let val = heap.typed_array_get_elem(oid, idx);
        let desc_obj = heap.alloc_object();
        let k_value = heap.intern("value");
        let k_writable = heap.intern("writable");
        let k_enum = heap.intern("enumerable");
        let k_conf = heap.intern("configurable");
        heap.set_object_prop(desc_obj, k_value, val);
        heap.set_object_prop(desc_obj, k_writable, JsValue::TRUE);
        heap.set_object_prop(desc_obj, k_enum, JsValue::TRUE);
        heap.set_object_prop(desc_obj, k_conf, JsValue::TRUE);
        return Some(JsValue::from_obj_id(desc_obj));
    }
    let attrs = heap.get_own_prop_attrs(oid, pkey)?;
    let desc_obj = heap.alloc_object();
    match attrs.kind {
        PropKind::Data { writable } => {
            let val = heap
                .get_own_raw_value(oid, pkey)
                .unwrap_or(JsValue::UNDEFINED);
            let k_value = heap.intern("value");
            let k_writable = heap.intern("writable");
            heap.set_object_prop(desc_obj, k_value, val);
            heap.set_object_prop(desc_obj, k_writable, JsValue::from_bool(writable));
        }
        PropKind::Accessor { get, set } => {
            let k_get = heap.intern("get");
            let k_set = heap.intern("set");
            heap.set_object_prop(desc_obj, k_get, get);
            heap.set_object_prop(desc_obj, k_set, set);
        }
    }
    let k_enum = heap.intern("enumerable");
    let k_conf = heap.intern("configurable");
    heap.set_object_prop(desc_obj, k_enum, JsValue::from_bool(attrs.enumerable));
    heap.set_object_prop(desc_obj, k_conf, JsValue::from_bool(attrs.configurable));
    Some(JsValue::from_obj_id(desc_obj))
}

fn object_get_own_property_descriptor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let pkey = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    if let Some(oid) = target.as_obj_id() {
        return Ok(build_descriptor_obj(heap, oid, pkey).unwrap_or(JsValue::UNDEFINED));
    }
    if is_function_value(target) {
        return heap.get_own_property_descriptor_val(invoker, target, pkey);
    }
    Ok(JsValue::UNDEFINED)
}

fn object_get_own_property_descriptors(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let result = heap.alloc_object();
    if let Some(oid) = target.as_obj_id() {
        for k in heap.object_own_all_keys_mut(oid) {
            if let Some(desc) = build_descriptor_obj(heap, oid, PropKey::Str(k)) {
                heap.set_object_prop(result, k, desc);
            }
        }
        for s in heap.object_own_symbols(oid) {
            if let Some(desc) = build_descriptor_obj(heap, oid, PropKey::Sym(s)) {
                heap.set_object_symbol_prop(result, s, desc);
            }
        }
    }
    Ok(JsValue::from_obj_id(result))
}

fn object_get_own_property_names(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let keys: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
        heap.object_own_all_keys_mut(oid)
            .into_iter()
            .map(JsValue::from_str_id)
            .collect()
    } else if let Some(aid) = target.as_arr_id() {
        let len = heap.get_array(aid).elements.len();
        let mut out: Vec<JsValue> = (0..len)
            .map(|i| JsValue::from_str_id(heap.alloc_string(i.to_string())))
            .collect();
        out.push(JsValue::from_str_id(heap.well_known.length));
        out
    } else if is_function_value(target) {
        heap.ordinary_own_keys(target)?
            .into_iter()
            .filter_map(|k| match k {
                PropKey::Str(s) => Some(JsValue::from_str_id(s)),
                PropKey::Sym(_) => None,
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(keys)))
}

fn object_get_own_property_symbols(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let syms: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
        heap.object_own_symbols(oid)
            .into_iter()
            .map(JsValue::from_sym_id)
            .collect()
    } else {
        Vec::new()
    };
    Ok(JsValue::from_arr_id(heap.alloc_array(syms)))
}

fn object_freeze(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        heap.object_freeze(oid);
    } else if let Some(aid) = target.as_arr_id() {
        heap.array_freeze(aid);
    }
    Ok(target)
}

fn object_is_frozen(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let frozen = if let Some(oid) = target.as_obj_id() {
        heap.object_is_frozen(oid)
    } else if let Some(aid) = target.as_arr_id() {
        heap.array_is_frozen(aid)
    } else {
        true
    };
    Ok(JsValue::from_bool(frozen))
}

fn object_seal(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        heap.object_seal(oid);
    }
    Ok(target)
}

fn object_is_sealed(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let sealed = if let Some(oid) = target.as_obj_id() {
        heap.object_is_sealed(oid)
    } else if let Some(aid) = target.as_arr_id() {
        heap.array_is_frozen(aid)
    } else {
        true
    };
    Ok(JsValue::from_bool(sealed))
}

fn object_prevent_extensions(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        if heap.is_proxy_obj(oid) {
            if !heap.proxy_prevent_extensions(invoker, oid)? {
                return Err(JsError::type_error(
                    "'preventExtensions' on proxy: trap returned falsish",
                ));
            }
        } else {
            heap.object_prevent_extensions(oid);
        }
    }
    Ok(target)
}

fn object_is_extensible(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ext = if let Some(oid) = target.as_obj_id() {
        if heap.is_proxy_obj(oid) {
            heap.proxy_is_extensible(invoker, oid)?
        } else {
            heap.get_object(oid).is_extensible()
        }
    } else if let Some(aid) = target.as_arr_id() {
        !heap.array_is_frozen(aid)
    } else {
        false
    };
    Ok(JsValue::from_bool(ext))
}

fn object_group_by(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let items = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if items.is_nullish() {
        return Err(JsError::type_error(
            "Object.groupBy requires an iterable object",
        ));
    }
    let cb = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "Object.groupBy callback must be a function",
        ));
    }
    let record = heap.get_iterator_record(invoker, items, false)?;
    let result = heap.alloc_object_with_proto(None);
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(record.iterator);
    if let Some(next_fn) = record.next_method {
        heap.push_temp_root(next_fn);
    }
    heap.push_temp_root(JsValue::from_obj_id(result));
    let loop_res = (|| -> JsResult<()> {
        let mut i: u64 = 0;
        loop {
            let (item, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                break;
            }
            let item_mark = heap.temp_roots_mark();
            heap.push_temp_root(item);
            let step_res = (|| -> JsResult<()> {
                let key_val = match invoker.invoke(
                    heap,
                    cb,
                    JsValue::UNDEFINED,
                    &[item, JsValue::from_number(i as f64)],
                ) {
                    Ok(v) => v,
                    Err(err) => {
                        heap.iterator_close_on_error(invoker, record.iterator, &err);
                        return Err(err);
                    }
                };
                let key_prim = if key_val.is_object_like() {
                    heap.push_temp_root(key_val);
                    match heap.to_primitive(invoker, key_val, PrimitiveHint::String) {
                        Ok(v) => v,
                        Err(err) => {
                            heap.iterator_close_on_error(invoker, record.iterator, &err);
                            return Err(err);
                        }
                    }
                } else {
                    key_val
                };
                let pkey = heap.to_prop_key(key_prim);
                let existing = heap.get_own_raw_value(result, pkey);
                if let Some(arr_id) = existing.and_then(JsValue::as_arr_id) {
                    heap.charge_array_growth(1)?;
                    heap.get_array_mut(arr_id).elements.push(item);
                    heap.sync_array_view(arr_id);
                } else {
                    let arr_id = heap.alloc_array(vec![item]);
                    heap.force_set_own_raw_value(result, pkey, JsValue::from_arr_id(arr_id));
                }
                Ok(())
            })();
            heap.truncate_temp_roots(item_mark);
            step_res?;
            i += 1;
        }
        Ok(())
    })();
    heap.truncate_temp_roots(root_mark);
    loop_res?;
    Ok(JsValue::from_obj_id(result))
}

fn object_is(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let a = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let b = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    Ok(JsValue::from_bool(heap.same_value(a, b)))
}

fn object_get_prototype_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        if heap.is_proxy_obj(oid) {
            return heap.proxy_get_prototype_of(invoker, oid);
        }
        return Ok(heap
            .get_object(oid)
            .prototype
            .map(JsValue::from_obj_id)
            .unwrap_or(JsValue::NULL));
    }
    if target.is_array() {
        return Ok(JsValue::from_obj_id(heap.protos.array_proto));
    }
    if target.is_callable() {
        return Ok(JsValue::from_obj_id(heap.protos.function_proto));
    }
    if target.is_map() {
        return Ok(JsValue::from_obj_id(heap.protos.map_proto));
    }
    if target.is_set() {
        return Ok(JsValue::from_obj_id(heap.protos.set_proto));
    }
    if target.is_error() {
        return Ok(JsValue::from_obj_id(heap.protos.error_proto));
    }
    if target.is_string() {
        return Ok(JsValue::from_obj_id(heap.protos.string_proto));
    }
    if target.is_number() {
        return Ok(JsValue::from_obj_id(heap.protos.number_proto));
    }
    if target.is_bool() {
        return Ok(JsValue::from_obj_id(heap.protos.boolean_proto));
    }
    if target.is_bigint() {
        return Ok(JsValue::from_obj_id(heap.protos.bigint_proto));
    }
    if target.is_symbol() {
        return Ok(JsValue::from_obj_id(heap.protos.symbol_proto));
    }
    Ok(JsValue::NULL)
}

fn object_set_prototype_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let proto = args.get(1).copied().unwrap_or(JsValue::NULL);
    if let Some(oid) = target.as_obj_id() {
        if heap.is_proxy_obj(oid) {
            if !heap.proxy_set_prototype_of(invoker, oid, proto)? {
                return Err(JsError::type_error(
                    "'setPrototypeOf' on proxy: trap returned falsish",
                ));
            }
            return Ok(target);
        }
        if !heap.get_object(oid).is_extensible() {
            return Err(JsError::type_error(
                "Cannot set prototype of non-extensible object",
            ));
        }
        heap.set_object_prototype(oid, proto.as_obj_id());
    }
    Ok(target)
}

fn object_proto_has_own(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pkey = heap.to_prop_key(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let has = match this_val.as_obj_id() {
        Some(oid) => match pkey {
            PropKey::Str(s) => heap.has_own_object_prop(oid, s),
            PropKey::Sym(sym) => heap.has_own_object_symbol_prop(oid, sym),
        },
        None if is_function_value(this_val) => {
            heap.get_own_prop_attrs_val(this_val, pkey).is_some()
        }
        None => false,
    };
    Ok(JsValue::from_bool(has))
}

fn object_proto_is_prototype_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(target_proto) = this_val.as_obj_id() else {
        return Ok(JsValue::FALSE);
    };
    let mut cur = args
        .first()
        .copied()
        .and_then(JsValue::as_obj_id)
        .and_then(|o| heap.get_object(o).prototype);
    while let Some(p) = cur {
        if p == target_proto {
            return Ok(JsValue::TRUE);
        }
        cur = heap.get_object(p).prototype;
    }
    Ok(JsValue::FALSE)
}

fn object_proto_property_is_enumerable(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pkey = heap.to_prop_key(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let res = match this_val.as_obj_id() {
        Some(oid) => heap.get_own_prop_attrs(oid, pkey),
        None if is_function_value(this_val) => heap.get_own_prop_attrs_val(this_val, pkey),
        None => None,
    }
    .is_some_and(|a| a.enumerable);
    Ok(JsValue::from_bool(res))
}

fn object_proto_value_of(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(this_val)
}

fn object_proto_to_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if this_val.is_undefined() {
        return Ok(JsValue::from_str_id(heap.intern("[object Undefined]")));
    }
    if this_val.is_null() {
        return Ok(JsValue::from_str_id(heap.intern("[object Null]")));
    }
    let tag_sym = heap.well_known_symbols.to_string_tag;
    let tag_val = heap.get_prop_key_invoker(invoker, this_val, PropKey::Sym(tag_sym))?;
    if let Some(sid) = tag_val.as_str_id() {
        let s = format!("[object {}]", heap.get_str(sid));
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
    let tag = if this_val.is_array() {
        "[object Array]"
    } else if this_val.is_string() {
        "[object String]"
    } else if this_val.is_number() {
        "[object Number]"
    } else if this_val.is_bool() {
        "[object Boolean]"
    } else if this_val.is_bigint() {
        "[object BigInt]"
    } else if this_val.is_symbol() {
        "[object Symbol]"
    } else if this_val.is_callable() {
        "[object Function]"
    } else if this_val.is_map() {
        "[object Map]"
    } else if this_val.is_set() {
        "[object Set]"
    } else if this_val.is_error()
        || this_val
            .as_obj_id()
            .is_some_and(|oid| heap.is_branded_error(oid))
    {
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = heap.alloc_map();
    if let Some(&src) = args.first()
        && !src.is_undefined()
        && !src.is_null()
    {
        let root_mark = heap.push_gc_root(JsValue::from_map_id(mid));
        let res = (|| -> JsResult<()> {
            let pairs = heap.collect_iterable(invoker, src)?;
            for &pair in &pairs {
                heap.push_temp_root(pair);
            }
            for pair in pairs {
                if !pair.is_object_like() {
                    return Err(JsError::type_error("Iterator value is not an entry object"));
                }
                let k = heap.get_element_invoker(invoker, pair, JsValue::from_i32(0))?;
                let pair_mark = heap.push_gc_root(k);
                let v_res = heap.get_element_invoker(invoker, pair, JsValue::from_i32(1));
                heap.truncate_gc_roots(pair_mark);
                let v = v_res?;
                let ck = heap.to_collection_key(k);
                let map = heap.get_map_mut(mid);
                if let Some(&slot) = map.index.get(&ck) {
                    map.entries[slot] = Some((k, v));
                } else {
                    let slot = map.entries.len();
                    map.entries.push(Some((k, v)));
                    map.index.insert(ck, slot);
                    map.len += 1;
                    heap.charge_heap(size_of::<Option<(JsValue, JsValue)>>());
                }
            }
            Ok(())
        })();
        heap.truncate_gc_roots(root_mark);
        res?;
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
        heap.charge_heap(size_of::<Option<(JsValue, JsValue)>>());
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
    let root_mark = heap.temp_roots_mark();
    for &(k, v) in &entries {
        heap.push_temp_root(k);
        heap.push_temp_root(v);
    }
    let res = (|| -> JsResult<()> {
        for (k, v) in entries {
            invoker.invoke(heap, cb, JsValue::UNDEFINED, &[v, k, this_val])?;
        }
        Ok(())
    })();
    heap.truncate_temp_roots(root_mark);
    res?;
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid = heap.alloc_set();
    if let Some(&src) = args.first()
        && !src.is_undefined()
        && !src.is_null()
    {
        let root_mark = heap.push_gc_root(JsValue::from_set_id(sid));
        let items_res = heap.collect_iterable(invoker, src);
        heap.truncate_gc_roots(root_mark);
        let items = items_res?;
        for item in items {
            let ck = heap.to_collection_key(item);
            let set = heap.get_set_mut(sid);
            if !set.index.contains_key(&ck) {
                let slot = set.entries.len();
                set.entries.push(Some(item));
                set.index.insert(ck, slot);
                set.len += 1;
                heap.charge_heap(size_of::<Option<JsValue>>());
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
        heap.charge_heap(size_of::<Option<JsValue>>());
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
    let root_mark = heap.push_gc_roots(&items);
    let res = (|| -> JsResult<()> {
        for v in items {
            invoker.invoke(heap, cb, JsValue::UNDEFINED, &[v, v, this_val])?;
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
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
        Some(aid) => heap.array_read_all(invoker, aid)?,
        None => Vec::new(),
    };
    let root_len = heap.temp_roots.len();
    heap.temp_roots.extend_from_slice(&call_args);
    let res = invoker.invoke(heap, this_val, recv, &call_args);
    heap.temp_roots.truncate(root_len);
    res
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
