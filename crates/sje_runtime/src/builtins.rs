//! Standard ECMAScript built-in globals, constructors, and prototype methods.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use num_bigint::BigInt;
use num_traits::{FromPrimitive, Signed};
use sje_value::{JsValue, StrId, simd_str};

use crate::{
    array_proto,
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker, NativeCallSlots, NativeFn, PropKey, PropKind},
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
    ]);
    let eval_key = heap.intern("eval");
    heap.eval_fn = heap.get_global(eval_key).and_then(JsValue::as_native_fn_id);
    install_boolean(heap);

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
    install_function_methods(heap);
    install_disposable_stacks(heap);
    crate::promise_iter::install_promise_and_iter_builtins(heap);
    crate::regexp::install_regexp_builtins(heap);
    crate::proxy_reflect::install_proxy_and_reflect(heap);
    crate::weak::install_weak_builtins(heap);
    crate::binary::install_binary_builtins(heap);
    crate::builtins_ext::install_extended_builtins(heap);
    crate::temporal::install_temporal(heap);
    crate::annex_b::install_annex_b_builtins(heap);
    // ECMA-262 defines every property of the built-in objects as non-enumerable.
    heap.make_all_props_non_enumerable();
    crate::wrapper::install_primitive_wrappers(heap);
    install_array_unscopables(heap);
}

/// Installs `Array.prototype[@@unscopables]`: a null-prototype object whose
/// own enumerable properties name the methods that a `with` statement does
/// not bind. It runs after `make_all_props_non_enumerable`, because ECMA-262
/// makes these properties enumerable.
fn install_array_unscopables(heap: &mut Heap) {
    let proto = heap.protos.array_proto;
    let unscopables = heap.alloc_object_with_proto(None);
    for name in [
        "at",
        "copyWithin",
        "entries",
        "fill",
        "find",
        "findIndex",
        "findLast",
        "findLastIndex",
        "flat",
        "flatMap",
        "includes",
        "keys",
        "toReversed",
        "toSorted",
        "toSpliced",
        "values",
    ] {
        let key = PropKey::Str(heap.intern(name));
        let _ = heap.object_define_own_property(
            unscopables,
            key,
            Some(JsValue::TRUE),
            Some(true),
            None,
            None,
            Some(true),
            Some(true),
        );
    }
    let unscopables_key = PropKey::Sym(heap.well_known_symbols.unscopables);
    let _ = heap.object_define_own_property(
        proto,
        unscopables_key,
        Some(JsValue::from_obj_id(unscopables)),
        Some(false),
        None,
        None,
        Some(false),
        Some(true),
    );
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
        heap.define_constant_prop(obj, key, JsValue::from_f64(val));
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
    crate::temporal::define_to_string_tag(heap, obj, "Math");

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
        heap.define_constant_prop(obj, key, val);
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

    let call_fn = heap.register_native_fn("Number", 1, builtin_number_call);
    let construct_fn = heap.register_native_fn("Number", 1, crate::wrapper::number_construct);
    let slots = NativeCallSlots {
        call: call_fn,
        construct: Some(construct_fn),
        is_constructor: true,
    };
    heap.init_builtin_function(obj, slots, Some(proto));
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

    let call_fn = heap.register_native_fn("String", 1, builtin_string_call);
    let construct_fn = heap.register_native_fn("String", 1, crate::wrapper::string_construct);
    let slots = NativeCallSlots {
        call: call_fn,
        construct: Some(construct_fn),
        is_constructor: true,
    };
    heap.init_builtin_function(obj, slots, Some(proto));
    heap.set_global("String", JsValue::from_obj_id(obj));
}

fn install_array(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "isArray", 1, array_is_array);
    install_method_on_obj(heap, obj, "from", 1, array_proto::from);
    install_method_on_obj(heap, obj, "of", 0, array_proto::of);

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
        ("indexOf", 1, array_proto::index_of),
        ("lastIndexOf", 1, array_proto::last_index_of),
        ("includes", 1, array_proto::includes),
        ("forEach", 1, array_proto::for_each),
        ("map", 1, array_proto::map),
        ("filter", 1, array_proto::filter),
        ("reduce", 1, array_proto::reduce),
        ("reduceRight", 1, array_proto::reduce_right),
        ("some", 1, array_proto::some),
        ("every", 1, array_proto::every),
        ("find", 1, array_proto::find),
        ("findIndex", 1, array_proto::find_index),
        ("fill", 1, array_proto::fill),
        ("flat", 0, array_proto::flat),
        ("sort", 1, array_proto::sort),
        ("toString", 0, array_proto::to_string),
    ];
    for &(name, arity, func) in methods {
        let id = install_method_on_obj(heap, proto, name, arity, func);
        let key = heap.intern(name);
        heap.array_methods.insert(key, id);
    }

    let call_fn = heap.register_native_fn("Array", 1, builtin_array_ctor);
    heap.init_builtin_function(obj, NativeCallSlots::constructor(call_fn), Some(proto));
    heap.set_global("Array", JsValue::from_obj_id(obj));

    // The `Array[@@species]` accessor, which `ArraySpeciesCreate` reads.
    let getter = heap.register_native_fn("get [Symbol.species]", 0, array_proto::species_getter);
    let species_key = PropKey::Sym(heap.well_known_symbols.species);
    let _ = heap.object_define_own_property(
        obj,
        species_key,
        None,
        None,
        Some(JsValue::from_native_fn_id(getter)),
        Some(JsValue::UNDEFINED),
        Some(false),
        Some(true),
    );
    heap.array_ctor = Some(obj);
    heap.array_species_getter = Some(getter);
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
            ("toLocaleString", 0, object_proto_to_locale_string),
        ],
    );

    let call_fn = heap.register_native_fn("Object", 1, builtin_object_ctor);
    heap.init_builtin_function(obj, NativeCallSlots::constructor(call_fn), Some(proto));
    heap.object_ctor = Some(obj);
    heap.set_global("Object", JsValue::from_obj_id(obj));
}

fn install_json(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "parse", 1, builtin_json_parse);
    install_method_on_obj(heap, obj, "stringify", 3, builtin_json_stringify);
    crate::temporal::define_to_string_tag(heap, obj, "JSON");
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
    let call = heap.register_native_fn("", 0, |_, _, _, _| Ok(JsValue::UNDEFINED));
    heap.init_builtin_function(
        proto,
        NativeCallSlots {
            call,
            construct: None,
            is_constructor: false,
        },
        None,
    );

    let fn_ctor_obj = heap.alloc_object();
    let call_fn = heap.register_native_fn("Function", 1, builtin_function_ctor);
    heap.init_builtin_function(
        fn_ctor_obj,
        NativeCallSlots::constructor(call_fn),
        Some(proto),
    );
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
    let call_fn = heap.register_native_fn("DisposableStack", 0, disposable_stack_ctor);
    heap.init_builtin_function(ctor, NativeCallSlots::constructor(call_fn), Some(proto));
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
    let acall_fn = heap.register_native_fn("AsyncDisposableStack", 0, async_disposable_stack_ctor);
    heap.init_builtin_function(actor, NativeCallSlots::constructor(acall_fn), Some(aproto));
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

fn install_boolean(heap: &mut Heap) {
    let obj = heap.alloc_object();
    let call_fn = heap.register_native_fn("Boolean", 1, builtin_boolean);
    let construct_fn = heap.register_native_fn("Boolean", 1, crate::wrapper::boolean_construct);
    let slots = NativeCallSlots {
        call: call_fn,
        construct: Some(construct_fn),
        is_constructor: true,
    };
    heap.init_builtin_function(obj, slots, Some(heap.protos.boolean_proto));
    heap.set_global("Boolean", JsValue::from_obj_id(obj));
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
        heap.define_constant_prop(obj, key, JsValue::from_sym_id(sym));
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

    let call_fn = heap.register_native_fn("Symbol", 0, builtin_symbol);
    // `new Symbol()` throws, but `Symbol` is a constructor that subclasses can name.
    let construct_fn = heap.register_native_fn("Symbol", 0, throw_not_new_constructible);
    let slots = NativeCallSlots {
        call: call_fn,
        construct: Some(construct_fn),
        is_constructor: true,
    };
    heap.init_builtin_function(obj, slots, Some(proto));
    heap.set_global("Symbol", JsValue::from_obj_id(obj));
}

fn install_bigint(heap: &mut Heap) {
    let obj = heap.alloc_object();
    install_method_on_obj(heap, obj, "asIntN", 2, bigint_as_int_n);
    install_method_on_obj(heap, obj, "asUintN", 2, bigint_as_uint_n);

    let proto = heap.protos.bigint_proto;
    let to_str = install_method_on_obj(heap, proto, "toString", 0, bigint_to_string);
    let val_of = install_method_on_obj(heap, proto, "valueOf", 0, bigint_value_of);
    // Not added to `bigint_methods`, so a user override on `BigInt.prototype` stays visible.
    install_method_on_obj(heap, proto, "toLocaleString", 0, bigint_to_locale_string);
    let k_to_str = heap.intern("toString");
    let k_val_of = heap.intern("valueOf");
    heap.bigint_methods.insert(k_to_str, to_str);
    heap.bigint_methods.insert(k_val_of, val_of);
    let tag_val = JsValue::from_str_id(heap.intern("BigInt"));
    let to_string_tag = heap.well_known_symbols.to_string_tag;
    heap.set_object_symbol_prop(proto, to_string_tag, tag_val);

    let call_fn = heap.register_native_fn("BigInt", 1, builtin_bigint_call);
    let construct_fn = heap.register_native_fn("BigInt", 1, throw_not_new_constructible);
    let slots = NativeCallSlots {
        call: call_fn,
        construct: Some(construct_fn),
        is_constructor: true,
    };
    heap.init_builtin_function(obj, slots, Some(proto));
    heap.set_global("BigInt", JsValue::from_obj_id(obj));
}

fn throw_not_new_constructible(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error("Target is not a constructor"))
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
    let Some(sym) = heap
        .this_symbol_value(this_val, "Symbol.prototype.toString")?
        .as_sym_id()
    else {
        unreachable!("thisSymbolValue returns a Symbol");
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
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    heap.this_symbol_value(this_val, "Symbol.prototype.valueOf")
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
    let Some(bid) = heap
        .this_bigint_value(this_val, "BigInt.prototype.toString")?
        .as_bigint_id()
    else {
        unreachable!("thisBigIntValue returns a BigInt");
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

/// ECMA-262 21.2.3.2 `BigInt.prototype.toLocaleString()` without ECMA-402: the result
/// is the same as `toString()` with radix 10.
fn bigint_to_locale_string(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(bid) = heap
        .this_bigint_value(this_val, "BigInt.prototype.toLocaleString")?
        .as_bigint_id()
    else {
        unreachable!("thisBigIntValue returns a BigInt");
    };
    let s = heap.get_bigint(bid).to_str_radix(10);
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn bigint_value_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    heap.this_bigint_value(this_val, "BigInt.prototype.valueOf")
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    // Rust rounds ties away from zero. JavaScript rounds them toward +Infinity.
    let rounded = if x.fract() == -0.5 {
        x.ceil()
    } else {
        x.round()
    };
    Ok(JsValue::from_number(rounded))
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut norm = 0.0_f64;
    let mut has_infinity = false;
    let mut has_nan = false;
    for &arg in args {
        let n = heap.to_number_checked(invoker, arg)?;
        if n.is_infinite() {
            has_infinity = true;
        } else if n.is_nan() {
            has_nan = true;
        } else {
            norm = norm.hypot(n);
        }
    }
    // Only an infinite argument takes precedence over NaN. The norm itself can overflow.
    Ok(JsValue::from_number(if has_infinity {
        f64::INFINITY
    } else if has_nan {
        f64::NAN
    } else {
        norm
    }))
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    crate::wrapper::number_ctor_value(heap, invoker, args)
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
    let n = heap.this_number_value(this_val, "Number.prototype.toFixed")?;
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.this_number_value(this_val, "Number.prototype.toString")?;
    let radix = match args.first().copied() {
        Some(v) if !v.is_undefined() => heap.to_number_checked(invoker, v)?.trunc() as u32,
        _ => 10,
    };
    if !(2..=36).contains(&radix) {
        return Err(JsError::range_error(
            "toString() radix must be between 2 and 36",
        ));
    }
    let s = if radix == 10 || !n.is_finite() || n == 0.0 {
        heap.value_to_string(JsValue::from_number(n))
    } else {
        format_radix(n, radix)
    };
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn format_radix(n: f64, radix: u32) -> String {
    let magnitude = n.abs();
    let mut digits = BigInt::from_f64(magnitude).unwrap();
    let mut places = 0;
    if magnitude.fract() != 0.0 {
        // Scale the exact binary fraction until a radix digit sequence rounds
        // back to the input. At a power of two the lower gap can be smaller.
        let bits = magnitude.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let shift = 1075 - exponent.max(1);
        let significand = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        let unit = BigInt::from(1) << (shift + 2);
        let mut remainder = (BigInt::from(significand) << 2usize) % &unit;
        let mut lower = BigInt::from(if exponent > 1 && significand == 1 << 52 {
            1
        } else {
            2
        });
        let mut upper = BigInt::from(2);
        let even = bits & 1 == 0;
        loop {
            places += 1;
            remainder *= radix;
            lower *= radix;
            upper *= radix;
            digits *= radix;
            digits += &remainder / &unit;
            remainder %= &unit;
            let gap = &unit - &remainder;
            let down = remainder < lower || (even && remainder == lower);
            let up = gap < upper || (even && gap == upper);
            if up || down {
                if up && (!down || gap < remainder || (gap == remainder && digits.bit(0))) {
                    digits += 1;
                }
                break;
            }
        }
    }
    let mut result = digits.to_str_radix(radix);
    if places > 0 {
        if result.len() <= places {
            result.insert_str(0, &"0".repeat(places + 1 - result.len()));
        }
        result.insert(result.len() - places, '.');
    }
    if n.is_sign_negative() {
        result.insert(0, '-');
    }
    result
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
    let from = args.get(1).map_or(0, |&v| heap.to_number(v) as usize);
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
    Ok(search_utf16(&s, &needle, from, false))
}

fn search_utf16(s: &str, needle: &str, position: usize, reverse: bool) -> JsValue {
    let units: Vec<_> = s.encode_utf16().collect();
    let needle: Vec<_> = needle.encode_utf16().collect();
    let start = position.min(units.len());
    if needle.is_empty() {
        return from_usize_len(start);
    }
    let index = if reverse {
        let end = (start + needle.len()).min(units.len());
        units[..end]
            .windows(needle.len())
            .rposition(|w| w == needle)
    } else {
        units[start..]
            .windows(needle.len())
            .position(|w| w == needle)
            .map(|i| i + start)
    };
    index.map_or(JsValue::from_i32(-1), from_usize_len)
}

fn string_last_index_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let s = require_string(heap, this_val)?;
    let needle = heap.value_to_string(args.first().copied().unwrap_or(JsValue::UNDEFINED));
    let pos = args.get(1).map_or(f64::NAN, |&v| heap.to_number(v));
    let from = if pos.is_nan() {
        usize::MAX
    } else {
        pos as usize
    };
    if s.is_ascii() && needle.is_ascii() {
        let end = from.saturating_add(needle.len()).min(s.len());
        return Ok(s[..end]
            .rfind(&needle)
            .map_or(JsValue::from_i32(-1), from_usize_len));
    }
    Ok(search_utf16(&s, &needle, from, true))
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    trim_this_string(heap, invoker, this_val, str::trim)
}

fn string_trim_start(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    trim_this_string(heap, invoker, this_val, str::trim_start)
}

fn string_trim_end(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    trim_this_string(heap, invoker, this_val, str::trim_end)
}

/// Applies `trim` to `ToString(RequireObjectCoercible(this))`.
///
/// Object receivers go through their user-defined `toString` / `valueOf`, so that
/// `trimLeft` / `trimRight` (the same function objects as `trimStart` / `trimEnd`)
/// keep generic receiver behavior. A primitive string receiver needs no conversion,
/// and an untrimmed string is returned without a copy.
fn trim_this_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    trim: fn(&str) -> &str,
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    let sid = heap.to_string_checked(invoker, this_val)?;
    let s = heap.get_str(sid);
    let trimmed = trim(s);
    if trimmed.len() == s.len() {
        return Ok(JsValue::from_str_id(sid));
    }
    let out = trimmed.to_owned();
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
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    if sep_val.is_object_like() {
        let sym_split = heap.well_known_symbols.split;
        if let Some(res) =
            call_symbol_method(heap, invoker, sep_val, sym_split, &[this_val, limit_val])?
        {
            return Ok(res);
        }
    }
    let mark = heap.push_gc_roots(&[sep_val, limit_val]);
    let res = (|| -> JsResult<JsValue> {
        let hay_id = heap.to_string_checked(invoker, this_val)?;
        heap.temp_roots.push(JsValue::from_str_id(hay_id));
        let limit = if limit_val.is_undefined() {
            usize::MAX
        } else {
            let n = heap.to_number_checked(invoker, limit_val)?;
            heap.to_uint32_val(JsValue::from_number(n)) as usize
        };
        let sep_id = if sep_val.is_undefined() {
            None
        } else {
            Some(heap.to_string_checked(invoker, sep_val)?)
        };
        if limit == 0 {
            return Ok(JsValue::from_arr_id(heap.alloc_array(Vec::new())));
        }
        let Some(sep_id) = sep_id else {
            return Ok(JsValue::from_arr_id(
                heap.alloc_array(vec![JsValue::from_str_id(hay_id)]),
            ));
        };
        heap.temp_roots.push(JsValue::from_str_id(sep_id));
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
        Ok(JsValue::from_arr_id(heap.alloc_array(parts)))
    })();
    heap.truncate_gc_roots(mark);
    res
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
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    if search_val.is_object_like() {
        let sym_repl = heap.well_known_symbols.replace;
        if let Some(res) =
            call_symbol_method(heap, invoker, search_val, sym_repl, &[this_val, repl_val])?
        {
            return Ok(res);
        }
    }
    string_replace_string(heap, invoker, this_val, search_val, repl_val, false)
}

fn string_replace_all(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let search_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let repl_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    if search_val.is_object_like() {
        require_global_flags(heap, invoker, search_val, "replaceAll")?;
        let sym_repl = heap.well_known_symbols.replace;
        if let Some(res) =
            call_symbol_method(heap, invoker, search_val, sym_repl, &[this_val, repl_val])?
        {
            return Ok(res);
        }
    }
    string_replace_string(heap, invoker, this_val, search_val, repl_val, true)
}

/// The steps of `String.prototype.replace` and `replaceAll` after the
/// `Symbol.replace` lookup: replaces the first or every occurrence of
/// `ToString(search_val)` in `ToString(this_val)`.
fn string_replace_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    search_val: JsValue,
    repl_val: JsValue,
    all: bool,
) -> JsResult<JsValue> {
    let mark = heap.push_gc_roots(&[this_val, search_val, repl_val]);
    let res = (|| -> JsResult<JsValue> {
        let s_id = heap.to_string_checked(invoker, this_val)?;
        heap.temp_roots.push(JsValue::from_str_id(s_id));
        let search_id = heap.to_string_checked(invoker, search_val)?;
        heap.temp_roots.push(JsValue::from_str_id(search_id));
        let template_id = if heap.is_callable_val(repl_val) {
            None
        } else {
            let id = heap.to_string_checked(invoker, repl_val)?;
            heap.temp_roots.push(JsValue::from_str_id(id));
            Some(id)
        };
        // Without `$` patterns the template is the replacement, and a search in
        // UTF-8 finds the same matches as a search in UTF-16 code units, except
        // for the empty string, which `replaceAll` matches between surrogates.
        if let Some(template_id) = template_id {
            let template = heap.get_str(template_id);
            let search = heap.get_str(search_id);
            if !template.contains('$') && (!all || !search.is_empty()) {
                let s = heap.get_str(s_id);
                if !s.contains(search) {
                    return Ok(JsValue::from_str_id(s_id));
                }
                let out = if all {
                    s.replace(search, template)
                } else {
                    s.replacen(search, template, 1)
                };
                return Ok(JsValue::from_str_id(heap.alloc_string(out)));
            }
        }
        let units: Vec<u16> = heap.get_str(s_id).encode_utf16().collect();
        let search: Vec<u16> = heap.get_str(search_id).encode_utf16().collect();
        let mut positions = Vec::new();
        let mut from = 0;
        while let Some(p) = find_units(&units, &search, from) {
            positions.push(p);
            if !all {
                break;
            }
            from = p + search.len().max(1);
        }
        if positions.is_empty() {
            return Ok(JsValue::from_str_id(s_id));
        }
        let template: Option<Vec<u16>> =
            template_id.map(|id| heap.get_str(id).encode_utf16().collect());
        let mut out = Vec::with_capacity(units.len());
        let mut end_of_last = 0;
        for p in positions {
            out.extend_from_slice(&units[end_of_last..p]);
            match &template {
                Some(template) => out.extend(crate::regexp_protocol::get_substitution(
                    heap,
                    invoker,
                    &search,
                    &units,
                    p,
                    &[],
                    JsValue::UNDEFINED,
                    template,
                )?),
                None => {
                    let args = [
                        JsValue::from_str_id(search_id),
                        JsValue::from_number(p as f64),
                        JsValue::from_str_id(s_id),
                    ];
                    let r = invoker.invoke(heap, repl_val, JsValue::UNDEFINED, &args)?;
                    let r_id = heap.to_string_checked(invoker, r)?;
                    out.extend(heap.get_str(r_id).encode_utf16());
                }
            }
            end_of_last = p + search.len();
        }
        out.extend_from_slice(&units[end_of_last..]);
        Ok(JsValue::from_str_id(
            heap.alloc_string(String::from_utf16_lossy(&out)),
        ))
    })();
    heap.truncate_gc_roots(mark);
    res
}

/// `StringIndexOf(string, search, from)` on UTF-16 code units.
fn find_units(string: &[u16], search: &[u16], from: usize) -> Option<usize> {
    if search.is_empty() {
        return (from <= string.len()).then_some(from);
    }
    if from >= string.len() {
        return None;
    }
    string[from..]
        .windows(search.len())
        .position(|w| w == search)
        .map(|i| from + i)
}

/// Throws a `TypeError` if `IsRegExp(v)` is `true` and `ToString(Get(v, "flags"))`
/// has no `g`, as `String.prototype.matchAll` and `replaceAll` require.
fn require_global_flags(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    v: JsValue,
    method: &str,
) -> JsResult<()> {
    if !crate::regexp_protocol::is_regexp(heap, invoker, v)? {
        return Ok(());
    }
    let k_flags = heap.intern("flags");
    let flags = heap.get_property_invoker(invoker, v, k_flags)?;
    if flags.is_nullish() {
        return Err(JsError::type_error(format!(
            "String.prototype.{method} called with a RegExp whose flags are null or undefined"
        )));
    }
    let sid = heap.to_string_checked(invoker, flags)?;
    if !heap.get_str(sid).contains('g') {
        return Err(JsError::type_error(format!(
            "String.prototype.{method} called with a non-global RegExp argument"
        )));
    }
    Ok(())
}

/// `GetMethod(v, key)` followed by a call with `this = v`. Returns `None` if
/// the method is `undefined` or `null`.
fn call_symbol_method(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    v: JsValue,
    key: sje_value::SymId,
    args: &[JsValue],
) -> JsResult<Option<JsValue>> {
    let method = heap.get_prop_key_invoker(invoker, v, PropKey::Sym(key))?;
    if method.is_nullish() {
        return Ok(None);
    }
    if !heap.is_callable_val(method) {
        return Err(JsError::type_error("Symbol method is not a function"));
    }
    invoker.invoke(heap, method, v, args).map(Some)
}

/// The shared body of `String.prototype.match`, `matchAll`, and `search`.
fn string_regexp_method(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    re_arg: JsValue,
    key: sje_value::SymId,
    flags: &str,
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    if re_arg.is_object_like()
        && let Some(res) = call_symbol_method(heap, invoker, re_arg, key, &[this_val])?
    {
        return Ok(res);
    }
    let s = heap.to_string_checked(invoker, this_val)?;
    let mark = heap.push_gc_root(JsValue::from_str_id(s));
    let res = (|| -> JsResult<JsValue> {
        let pat = if re_arg.is_undefined() {
            String::new()
        } else {
            let sid = heap.to_string_checked(invoker, re_arg)?;
            heap.get_str(sid).to_owned()
        };
        let rx = JsValue::from_obj_id(heap.alloc_regexp(&pat, flags)?);
        heap.temp_roots.push(rx);
        let method = heap.get_prop_key_invoker(invoker, rx, PropKey::Sym(key))?;
        invoker.invoke(heap, method, rx, &[JsValue::from_str_id(s)])
    })();
    heap.truncate_gc_roots(mark);
    res
}

fn string_match(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let re_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let key = heap.well_known_symbols.match_sym;
    string_regexp_method(heap, invoker, this_val, re_arg, key, "")
}

fn string_match_all(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let re_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "String method called on null or undefined",
        ));
    }
    require_global_flags(heap, invoker, re_arg, "matchAll")?;
    let key = heap.well_known_symbols.match_all;
    string_regexp_method(heap, invoker, this_val, re_arg, key, "g")
}

fn string_search(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let re_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let key = heap.well_known_symbols.search;
    string_regexp_method(heap, invoker, this_val, re_arg, key, "")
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
    Ok(JsValue::from_str_id(heap.this_string_value(
        this_val,
        "String.prototype.toString",
    )?))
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
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    Ok(JsValue::from_bool(array_proto::is_array(heap, v)?))
}

fn array_push(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val) else {
        return array_proto::push(heap, invoker, this_val, args);
    };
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
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val) else {
        return array_proto::pop(heap, invoker, this_val, args);
    };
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
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val) else {
        return array_proto::shift(heap, invoker, this_val, args);
    };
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
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val) else {
        return array_proto::unshift(heap, invoker, this_val, args);
    };
    heap.charge_array_growth(args.len())?;
    let elems = &mut heap.get_array_mut(aid).elements;
    elems.splice(0..0, args.iter().copied());
    let len = elems.len();
    heap.sync_array_view(aid);
    Ok(from_usize_len(len))
}

/// Returns `true` if every argument in `args[..n]` is absent, `undefined`, or an
/// `i32`, so `to_int32_val` gives the same result as `ToIntegerOrInfinity`.
#[inline]
fn int_args_are_simple(args: &[JsValue], n: usize) -> bool {
    args.iter()
        .take(n)
        .all(|v| v.is_undefined() || v.as_i32().is_some())
}

fn array_at(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(aid) =
        array_proto::plain_array(heap, this_val).filter(|_| int_args_are_simple(args, 1))
    else {
        return array_proto::at(heap, invoker, this_val, args);
    };
    let idx_raw = args
        .first()
        .copied()
        .map(|v| heap.to_int32_val(v))
        .unwrap_or(0);
    let len = heap.get_array(aid).elements.len() as i64;
    let idx = if idx_raw < 0 {
        len + idx_raw as i64
    } else {
        idx_raw as i64
    };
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
    let Some(aid) = array_proto::plain_array(heap, this_val)
        .filter(|&aid| int_args_are_simple(args, 2) && array_proto::species_is_default(heap, aid))
    else {
        return array_proto::slice(heap, invoker, this_val, args);
    };
    let len = heap.get_array(aid).elements.len() as i64;
    let resolve = |v: Option<JsValue>, default: i64| -> usize {
        let i = match v {
            Some(x) if !x.is_undefined() => {
                let n = heap.to_int32_val(x) as i64;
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
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val)
        .filter(|&aid| int_args_are_simple(args, 2) && array_proto::species_is_default(heap, aid))
    else {
        return array_proto::splice(heap, invoker, this_val, args);
    };
    let len = heap.get_array(aid).elements.len() as i64;
    let start = args
        .first()
        .copied()
        .map(|v| {
            let n = heap.to_int32_val(v) as i64;
            if n < 0 { (len + n).max(0) } else { n.min(len) }
        })
        .unwrap_or(0) as usize;
    let delete_count = match args.len() {
        0 => 0,
        1 => (len as usize).saturating_sub(start),
        _ => heap
            .to_int32_val(args[1])
            .clamp(0, (len as usize - start) as i32) as usize,
    };
    let insert = if args.len() > 2 { &args[2..] } else { &[] };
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
    let fast = array_proto::plain_array(heap, this_val).filter(|&aid| {
        let spreadable = heap.well_known_symbols.is_concat_spreadable;
        array_proto::species_is_default(heap, aid)
            && !heap.has_object_symbol_prop(heap.protos.array_proto, spreadable)
            && args
                .iter()
                .all(|&arg| !arg.is_object_like() || array_proto::plain_array(heap, arg).is_some())
    });
    let Some(aid) = fast else {
        return array_proto::concat(heap, invoker, this_val, args);
    };
    let mut out = heap.get_array(aid).elements.clone();
    for &arg in args {
        match arg.as_arr_id() {
            Some(other) => out.extend_from_slice(&heap.get_array(other).elements),
            None => out.push(arg),
        }
    }
    Ok(JsValue::from_arr_id(heap.alloc_array(out)))
}

fn array_join(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(aid) = this_val.as_arr_id() else {
        return array_proto::join(heap, invoker, this_val, args);
    };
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
    if heap.active_array_joins.contains(&this_val) {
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
    heap.active_array_joins.push(this_val);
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
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val) else {
        return array_proto::reverse(heap, invoker, this_val, args);
    };
    heap.get_array_mut(aid).elements.reverse();
    Ok(this_val)
}

// --- Object ---

fn builtin_object_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    match args.first() {
        Some(&v) if !v.is_nullish() => heap.to_object(v),
        _ => Ok(JsValue::from_obj_id(heap.alloc_object())),
    }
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
            Ok(heap
                .extra_props_enumerable_keys(target)?
                .into_iter()
                .map(JsValue::from_str_id)
                .collect())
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
        } else {
            // ECMA-262 EnumerableOwnProperties checks each property when it reaches it, so
            // a getter can remove or hide a later property.
            let keys = heap.extra_props_own_str_keys(target)?;
            for &k in &keys {
                heap.push_temp_root(JsValue::from_str_id(k));
            }
            for k in keys {
                if !heap.extra_prop_is_enumerable(target, k) {
                    continue;
                }
                let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                heap.push_temp_root(v);
                vals.push(v);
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
        } else {
            // ECMA-262 EnumerableOwnProperties checks each property when it reaches it.
            let keys = heap.extra_props_own_str_keys(target)?;
            for &k in &keys {
                heap.push_temp_root(JsValue::from_str_id(k));
            }
            for k in keys {
                if !heap.extra_prop_is_enumerable(target, k) {
                    continue;
                }
                let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                let pair = JsValue::from_arr_id(heap.alloc_array(vec![JsValue::from_str_id(k), v]));
                heap.push_temp_root(pair);
                pairs.push(pair);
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
                heap.set_prop_key_or_throw(invoker, target, PropKey::Str(k), v)?;
            }
            let syms = heap.object_own_symbols(src_oid);
            for s in syms {
                let is_enum = heap
                    .get_own_prop_attrs(src_oid, PropKey::Sym(s))
                    .is_some_and(|a| a.enumerable);
                if is_enum {
                    let v = heap.get_prop_key_invoker(invoker, src, PropKey::Sym(s))?;
                    heap.set_prop_key_or_throw(invoker, target, PropKey::Sym(s), v)?;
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
                    || crate::proxy_reflect::parse_canonical_array_index(heap.get_str(s))
                        .is_some_and(|i| i < heap.get_array(aid).elements.len())
                    || heap
                        .get_array(aid)
                        .extra_props
                        .is_some_and(|e| heap.has_own_object_prop(e, s))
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
    if !target.is_object_like() {
        return Err(JsError::type_error(
            "Object.defineProperty called on non-object",
        ));
    }
    let pkey = heap.to_prop_key(args.get(1).copied().unwrap_or(JsValue::UNDEFINED));
    let desc = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(oid) = target.as_obj_id()
        && heap.is_proxy_obj(oid)
    {
        if !heap.proxy_define_property(invoker, oid, pkey, desc)? {
            return Err(JsError::type_error(
                "'defineProperty' on proxy: trap returned falsish",
            ));
        }
        return Ok(target);
    }
    let desc = heap.to_property_descriptor(invoker, desc)?;
    if !heap.define_own_property_with_descriptor(invoker, target, pkey, desc)? {
        return Err(JsError::type_error("Cannot redefine property"));
    }
    Ok(target)
}

/// Implements ECMA-262 `ObjectDefineProperties`: reads every descriptor from the
/// enumerable own properties of `props` before it defines any of them.
fn object_define_properties(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !target.is_object_like() {
        return Err(JsError::type_error(
            "Object.defineProperties called on non-object",
        ));
    }
    let props = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if props.is_nullish() {
        return Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        ));
    }
    if !props.is_object_like() {
        // The only primitives with enumerable own properties are non-empty
        // strings, whose character values are not descriptor objects.
        if props
            .as_str_id()
            .is_some_and(|s| !heap.get_str(s).is_empty())
        {
            return Err(JsError::type_error(
                "Property description must be an object",
            ));
        }
        return Ok(target);
    }
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
    heap.push_temp_root(props);
    let result = (|| -> JsResult<()> {
        let props_proxy = props.as_obj_id().filter(|&oid| heap.is_proxy_obj(oid));
        let keys = match props_proxy {
            Some(oid) => heap.proxy_own_keys(invoker, oid)?,
            None => heap.ordinary_own_keys(props)?,
        };
        let mut descriptors = Vec::with_capacity(keys.len());
        for pkey in keys {
            let enumerable = match props_proxy {
                Some(oid) => {
                    let desc = heap.proxy_get_own_property_descriptor(invoker, oid, pkey)?;
                    if desc.is_undefined() {
                        false
                    } else {
                        heap.push_temp_root(desc);
                        heap.to_property_descriptor(invoker, desc)?.enumerable == Some(true)
                    }
                }
                None => heap
                    .get_own_prop_attrs_val(props, pkey)
                    .is_some_and(|a| a.enumerable),
            };
            if !enumerable {
                continue;
            }
            let desc = heap.get_prop_key_invoker(invoker, props, pkey)?;
            let desc = heap.to_property_descriptor(invoker, desc)?;
            for v in [desc.value, desc.get, desc.set].into_iter().flatten() {
                heap.push_temp_root(v);
            }
            descriptors.push((pkey, desc));
        }
        for (pkey, desc) in descriptors {
            if !heap.define_own_property_with_descriptor(invoker, target, pkey, desc)? {
                return Err(JsError::type_error("Cannot redefine property"));
            }
        }
        Ok(())
    })();
    heap.truncate_temp_roots(root_mark);
    result?;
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
                .string_wrapper_index_value(oid, pkey)
                .or_else(|| heap.get_own_raw_value(oid, pkey))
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if target.is_object_like() && !heap.set_integrity_level(invoker, target, true)? {
        return Err(JsError::type_error("Cannot freeze object"));
    }
    Ok(target)
}

fn object_is_frozen(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let frozen = !target.is_object_like() || heap.test_integrity_level(invoker, target, true)?;
    Ok(JsValue::from_bool(frozen))
}

fn object_seal(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if target.is_object_like() && !heap.set_integrity_level(invoker, target, false)? {
        return Err(JsError::type_error("Cannot seal object"));
    }
    Ok(target)
}

fn object_is_sealed(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let sealed = !target.is_object_like() || heap.test_integrity_level(invoker, target, false)?;
    Ok(JsValue::from_bool(sealed))
}

fn object_prevent_extensions(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if target.is_object_like() && !heap.prevent_extensions_val(invoker, target)? {
        return Err(JsError::type_error("Cannot prevent extensions"));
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
    let ext = target.is_object_like() && heap.is_extensible_val(invoker, target)?;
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

pub(crate) fn object_get_prototype_of(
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
    if target.is_object_like() {
        return Ok(heap.ordinary_prototype_of(target));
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
    let proto = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if target.is_nullish() {
        return Err(JsError::type_error(
            "Object.setPrototypeOf called on null or undefined",
        ));
    }
    if !proto.is_null() && !proto.is_object_like() {
        return Err(JsError::type_error(
            "Object prototype may only be an Object or null",
        ));
    }
    if let Some(oid) = target.as_obj_id()
        && !heap.set_prototype_of_val(invoker, target, proto)?
    {
        return Err(JsError::type_error(if heap.is_proxy_obj(oid) {
            "'setPrototypeOf' on proxy: trap returned falsish"
        } else {
            "Cannot set the prototype of this object"
        }));
    }
    if target.is_callable() && !heap.set_prototype_of_val(invoker, target, proto)? {
        return Err(JsError::type_error(
            "Cannot set the prototype of this object",
        ));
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
        None => match (this_val.as_arr_id(), pkey) {
            (Some(aid), PropKey::Str(s)) => {
                let arr = heap.get_array(aid);
                s == heap.well_known.length
                    || crate::proxy_reflect::parse_canonical_array_index(heap.get_str(s))
                        .and_then(|i| arr.elements.get(i))
                        .is_some_and(|v| !v.is_empty())
                    || arr
                        .extra_props
                        .is_some_and(|e| heap.has_own_object_prop(e, s))
            }
            (Some(aid), PropKey::Sym(sym)) => heap
                .get_array(aid)
                .extra_props
                .is_some_and(|e| heap.has_own_object_symbol_prop(e, sym)),
            (None, _) => false,
        },
    };
    Ok(JsValue::from_bool(has))
}

fn object_proto_is_prototype_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut cur = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !cur.is_object_like() {
        return Ok(JsValue::FALSE);
    }
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "Object.prototype.isPrototypeOf called on null or undefined",
        ));
    }
    // `ToObject(this)` of a primitive is a new wrapper that no chain contains.
    if !this_val.is_object_like() {
        return Ok(JsValue::FALSE);
    }
    let root_mark = heap.push_gc_root(cur);
    let res = (|| -> JsResult<JsValue> {
        loop {
            cur = heap.get_prototype_of_val(invoker, cur)?;
            if cur.is_null() {
                return Ok(JsValue::FALSE);
            }
            if cur == this_val {
                return Ok(JsValue::TRUE);
            }
            // A Proxy trap can return an object that nothing else holds.
            heap.push_gc_root(cur);
        }
    })();
    heap.truncate_gc_roots(root_mark);
    res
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

/// `Object.prototype.toLocaleString`: `Invoke(this, "toString")`.
fn object_proto_to_locale_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "Object.prototype.toLocaleString called on null or undefined",
        ));
    }
    let k_to_string = heap.well_known.to_string;
    let f = heap.get_property_invoker(invoker, this_val, k_to_string)?;
    if !heap.is_callable_val(f) {
        return Err(JsError::type_error("toString is not a function"));
    }
    invoker.invoke(heap, f, this_val, &[])
}

pub(crate) fn object_proto_to_string(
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
    let wrapped = heap.primitive_wrapper_value(this_val);
    let this_val = match wrapped {
        Some(prim) if prim.is_string() || prim.is_number() || prim.is_bool() => prim,
        _ => this_val,
    };
    let tag = if array_proto::is_array(heap, this_val)? {
        "[object Array]"
    } else if this_val
        .as_obj_id()
        .is_some_and(|oid| heap.get_object(oid).is_arguments)
    {
        "[object Arguments]"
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
    } else if heap.is_callable_val(this_val) {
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

/// Reads the adder method `name` (`set` or `add`) of the new collection `collection` from
/// its prototype `proto` and checks that it is callable. Returns `None` when it is the
/// built-in method, whose calls the constructor can skip.
fn collection_adder(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    collection: JsValue,
    proto: sje_value::ObjId,
    name: &str,
    builtin: Option<sje_value::NativeFnId>,
) -> JsResult<Option<JsValue>> {
    let key = PropKey::Str(heap.intern(name));
    let adder = heap.get_prop_key_with_receiver_invoker(
        invoker,
        JsValue::from_obj_id(proto),
        key,
        collection,
    )?;
    if !heap.is_callable_val(adder) {
        return Err(JsError::type_error(format!(
            "'{name}' of the new collection is not a function"
        )));
    }
    if adder.as_native_fn_id().is_some_and(|f| Some(f) == builtin) {
        return Ok(None);
    }
    heap.push_temp_root(adder);
    Ok(Some(adder))
}

fn builtin_map_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mid = heap.alloc_map();
    let map = JsValue::from_map_id(mid);
    let Some(&src) = args.first().filter(|v| !v.is_nullish()) else {
        return Ok(map);
    };
    let root_mark = heap.push_gc_root(map);
    let res = (|| {
        let k_set = heap.intern("set");
        let builtin = heap.map_methods.get(&k_set).copied();
        let proto = heap.protos.map_proto;
        let adder = collection_adder(heap, invoker, map, proto, "set", builtin)?;
        heap.add_entries_from_iterable(invoker, src, &mut |heap, invoker, k, v| {
            if let Some(adder) = adder {
                return invoker.invoke(heap, adder, map, &[k, v]).map(|_| ());
            }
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
            Ok(())
        })
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    Ok(map)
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
    map.cleared_slots += map.entries.len();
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
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "Map.prototype.forEach callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    // `idx` is an index into the spec's `[[MapData]]` list, so entries that the callback
    // adds, also after `clear()`, are visited.
    let mut idx: usize = 0;
    loop {
        let map = heap.get_map(mid);
        let pos = idx.saturating_sub(map.cleared_slots);
        let Some(&entry) = map.entries.get(pos) else {
            break;
        };
        idx = map.cleared_slots + pos + 1;
        if let Some((k, v)) = entry {
            invoker.invoke(heap, cb, this_arg, &[v, k, this_val])?;
        }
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid = heap.alloc_set();
    let set = JsValue::from_set_id(sid);
    let Some(&src) = args.first().filter(|v| !v.is_nullish()) else {
        return Ok(set);
    };
    let root_mark = heap.push_gc_root(set);
    let res = (|| {
        let k_add = heap.intern("add");
        let builtin = heap.set_methods.get(&k_add).copied();
        let proto = heap.protos.set_proto;
        let Some(adder) = collection_adder(heap, invoker, set, proto, "add", builtin)? else {
            // The built-in `add` runs no user code and the new set is not reachable from
            // the iterator, so collecting the values first is not observable.
            for item in heap.collect_iterable(invoker, src)? {
                insert_set_value(heap, sid, item);
            }
            return Ok(());
        };
        let record = heap.get_iterator_record(invoker, src, false)?;
        heap.push_temp_root(record.iterator);
        if let Some(next) = record.next_method {
            heap.push_temp_root(next);
        }
        while let (item, false) = heap.iterator_record_step(invoker, record)? {
            let item_mark = heap.push_gc_root(item);
            let added = invoker.invoke(heap, adder, set, &[item]);
            heap.truncate_gc_roots(item_mark);
            if let Err(err) = added {
                heap.iterator_close_on_error(invoker, record.iterator, &err);
                return Err(err);
            }
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    Ok(set)
}

/// Appends `item` to the set `sid` unless the set has it.
fn insert_set_value(heap: &mut Heap, sid: sje_value::SetId, item: JsValue) {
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
    set.cleared_slots += set.entries.len();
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
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "Set.prototype.forEach callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    // `idx` is an index into the spec's `[[SetData]]` list, so elements that the callback
    // adds, also after `clear()`, are visited.
    let mut idx: usize = 0;
    loop {
        let set = heap.get_set(sid);
        let pos = idx.saturating_sub(set.cleared_slots);
        let Some(&entry) = set.entries.get(pos) else {
            break;
        };
        idx = set.cleared_slots + pos + 1;
        if let Some(v) = entry {
            invoker.invoke(heap, cb, this_arg, &[v, v, this_val])?;
        }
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
