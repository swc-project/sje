//! Standard ECMAScript built-in globals, constructors, and prototype methods.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use num_bigint::BigInt;
use num_traits::{FromPrimitive, Signed, ToPrimitive};
use sje_value::{JsValue, StrId};

use crate::{
    array_proto,
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker, NativeCallSlots, NativeFn, PropKey, PropKind},
    json::{json_parse, json_stringify},
    ops::{PrimitiveHint, from_usize_len, parse_js_bigint_str},
    string_proto,
};

/// Installs all built-in globals, objects, constructors, and prototype methods onto `heap`.
#[cold]
pub fn install_builtins(heap: &mut Heap) {
    // The global object never uses the shape-mode fast paths, so every change to it goes
    // through `Heap::get_object_mut`, which invalidates the cached values of global bindings.
    heap.convert_object_to_dict(heap.global_obj);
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
    crate::disposable::install_disposable_stacks(heap);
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
    // ECMA-262 19.1: the value properties of the global object are read-only.
    let global = heap.global_obj;
    for name in ["undefined", "NaN", "Infinity"] {
        let key = heap.intern(name);
        heap.object_define_own_property(
            global,
            PropKey::Str(key),
            None,
            Some(false),
            None,
            None,
            None,
            Some(false),
        )
        .expect("the global object is extensible");
    }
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
            ("clear", 0, console_clear),
            ("count", 0, console_count),
            ("countReset", 0, console_count_reset),
            ("debug", 0, console_log),
            ("dir", 1, console_dir),
            ("dirxml", 0, console_log),
            ("group", 0, console_group),
            ("groupCollapsed", 0, console_group),
            ("groupEnd", 0, console_group_end),
            ("table", 1, console_table),
            ("timeLog", 0, console_time_log),
            ("trace", 0, console_trace),
            ("log", 0, console_log),
            ("info", 0, console_log),
            ("warn", 0, console_warn),
            ("error", 0, console_warn),
            ("assert", 1, console_assert),
            ("time", 1, console_time),
            ("timeEnd", 1, console_time_end),
        ],
    );
    crate::temporal::define_to_string_tag(heap, obj, "console");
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
        ("charAt", 1, string_proto::char_at),
        ("charCodeAt", 1, string_proto::char_code_at),
        ("codePointAt", 1, string_proto::code_point_at),
        ("at", 1, string_proto::at),
        ("slice", 2, string_proto::slice),
        ("substring", 2, string_proto::substring),
        ("indexOf", 1, string_proto::index_of_method),
        ("lastIndexOf", 1, string_proto::last_index_of_method),
        ("includes", 1, string_proto::includes),
        ("startsWith", 1, string_proto::starts_with),
        ("endsWith", 1, string_proto::ends_with),
        ("toLowerCase", 0, string_proto::to_lower_case),
        ("toUpperCase", 0, string_proto::to_upper_case),
        ("toLocaleLowerCase", 0, string_proto::to_locale_lower_case),
        ("toLocaleUpperCase", 0, string_proto::to_locale_upper_case),
        ("trim", 0, string_proto::trim),
        ("trimStart", 0, string_proto::trim_start),
        ("trimEnd", 0, string_proto::trim_end),
        ("split", 2, string_split),
        ("repeat", 1, string_proto::repeat),
        ("replace", 2, string_replace),
        ("replaceAll", 2, string_replace_all),
        ("match", 1, string_match),
        ("matchAll", 1, string_match_all),
        ("search", 1, string_search),
        ("concat", 1, string_proto::concat),
        ("padStart", 1, string_proto::pad_start),
        ("padEnd", 1, string_proto::pad_end),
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
        if name == "push" {
            heap.array_push_fn = Some(id);
        }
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
            ("create", 2, object_create),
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
    heap.collection_construct_fns[0] = Some(ctor);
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
    heap.collection_construct_fns[1] = Some(ctor);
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

    let kinds: [(&str, _, _, NativeFn); 3] = [
        (
            "AsyncFunction",
            heap.protos.async_function_proto,
            None,
            |h, inv, _, args| dynamic_function(h, inv, args, "async function"),
        ),
        (
            "GeneratorFunction",
            heap.protos.generator_function_proto,
            Some(heap.protos.generator_proto),
            |h, inv, _, args| dynamic_function(h, inv, args, "function*"),
        ),
        (
            "AsyncGeneratorFunction",
            heap.protos.async_generator_function_proto,
            Some(heap.protos.async_generator_proto),
            |h, inv, _, args| dynamic_function(h, inv, args, "async function*"),
        ),
    ];
    for (name, proto, iterator, create) in kinds {
        let ctor = heap.alloc_object();
        let call = heap.register_native_fn(name, 1, create);
        heap.init_builtin_function(ctor, NativeCallSlots::constructor(call), Some(proto));
        heap.set_object_prototype(ctor, Some(fn_ctor_obj));
        heap.object_define_own_property(
            proto,
            PropKey::Str(heap.well_known.constructor),
            None,
            Some(false),
            None,
            None,
            None,
            None,
        )
        .expect("intrinsic constructor");
        crate::temporal::define_to_string_tag(heap, proto, name);
        if let Some(iterator) = iterator {
            heap.object_define_own_property(
                proto,
                PropKey::Str(heap.well_known.prototype),
                Some(JsValue::from_obj_id(iterator)),
                Some(false),
                None,
                None,
                Some(false),
                Some(true),
            )
            .expect("generator prototype");
            heap.object_define_own_property(
                iterator,
                PropKey::Str(heap.well_known.constructor),
                Some(JsValue::from_obj_id(proto)),
                Some(false),
                None,
                None,
                Some(false),
                Some(true),
            )
            .expect("generator constructor");
        }
    }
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
    invoker.indirect_eval_string(heap, sid)
}

fn builtin_function_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    dynamic_function(heap, invoker, args, "function")
}

fn dynamic_function(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    prefix: &str,
) -> JsResult<JsValue> {
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        // ToString runs in argument order and can call user code.
        let mut p = Vec::with_capacity(args.len() - 1);
        for &a in &args[..args.len() - 1] {
            let sid = heap.to_string_checked(invoker, a)?;
            p.push(heap.get_str(sid).to_owned());
        }
        let sid = heap.to_string_checked(invoker, *args.last().unwrap())?;
        (p.join(","), heap.get_str(sid).to_owned())
    };
    let src = format!("({prefix} anonymous({params}\n) {{\n{body}\n}})");
    invoker.eval_source(heap, &src)
}

// --- Global functions ---

fn global_is_nan(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    Ok(JsValue::from_bool(n.is_nan()))
}

fn global_is_finite(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    Ok(JsValue::from_bool(n.is_finite()))
}

fn global_parse_int(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    // ToString(string) runs before ToInt32(radix), and both can call user code.
    let raw =
        heap.to_string_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let mut radix = match args.get(1).copied() {
        Some(v) => {
            // The radix conversion can run user code and GC; keep `raw` alive across it.
            let root_mark = heap.push_gc_root(JsValue::from_str_id(raw));
            let radix = heap.to_number_checked(invoker, v);
            heap.truncate_gc_roots(root_mark);
            sje_value::to_int32(radix?)
        }
        None => 0,
    };
    let mut s = heap
        .get_str(raw)
        .trim_start_matches(crate::string_proto::is_js_whitespace);
    let neg = if let Some(rest) = s.strip_prefix('-') {
        s = rest;
        true
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
        false
    } else {
        false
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
    let end = s
        .find(|c: char| c.to_digit(radix_u32).is_none())
        .unwrap_or(s.len());
    let digits = &s[..end];
    if digits.is_empty() {
        return Ok(JsValue::NAN);
    }
    let acc = if radix == 10 {
        // `str::parse` rounds correctly; per-digit `f64` arithmetic accumulates errors.
        digits.parse::<f64>().unwrap_or(f64::NAN)
    } else if radix_u32.is_power_of_two() {
        // The specification requires the exact value for radix 2, 4, 8, 16 and 32.
        BigInt::parse_bytes(digits.as_bytes(), radix_u32)
            .and_then(|n| n.to_f64())
            .unwrap_or(f64::NAN)
    } else {
        digits.chars().fold(0.0f64, |acc, ch| {
            acc * f64::from(radix_u32) + f64::from(ch.to_digit(radix_u32).unwrap_or(0))
        })
    };
    Ok(JsValue::from_number(if neg { -acc } else { acc }))
}

fn global_parse_float(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let raw =
        heap.to_string_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let s = heap
        .get_str(raw)
        .trim_start_matches(crate::string_proto::is_js_whitespace);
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

fn format_console_args(heap: &mut Heap, invoker: &mut dyn JsInvoker, args: &[JsValue]) -> String {
    let mut line = String::new();
    for (idx, &arg) in args.iter().enumerate() {
        if idx > 0 {
            line.push(' ');
        }
        line.push_str(&heap.format_console_value_invoking(invoker, arg));
    }
    line
}

fn console_line(heap: &mut Heap, mut line: String, stderr: bool) {
    if heap.console_groups > 0 {
        let indent = "  ".repeat(heap.console_groups);
        if line.contains('\n') {
            line = line.replace('\n', &format!("\n{indent}"));
        }
        line.insert_str(0, &indent);
    }
    if let Some(buf) = &mut heap.captured_output {
        buf.push(line);
    } else if stderr {
        write_console_line(&mut std::io::stderr().lock(), &line);
    } else {
        write_console_line(&mut std::io::stdout().lock(), &line);
    }
}

/// Writes `line` and a newline to `out`. A failed write, such as one to a pipe whose
/// reader has exited, is ignored so that console output never aborts the script.
fn write_console_line(out: &mut dyn std::io::Write, line: &str) {
    let _ = writeln!(out, "{line}");
}

fn console_label(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
) -> JsResult<String> {
    let Some(&value) = args.first().filter(|v| !v.is_undefined()) else {
        return Ok("default".to_owned());
    };
    let id = heap.to_string_checked(invoker, value)?;
    Ok(heap.get_str(id).to_owned())
}

fn console_log(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let line = format_console_args(heap, invoker, args);
    console_line(heap, line, false);
    Ok(JsValue::UNDEFINED)
}

fn console_warn(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let line = format_console_args(heap, invoker, args);
    console_line(heap, line, true);
    Ok(JsValue::UNDEFINED)
}

fn console_dir(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let line = heap.format_console_value_invoking(invoker, value);
    console_line(heap, line, false);
    Ok(JsValue::UNDEFINED)
}

fn console_trace(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let line = if args.is_empty() {
        "Trace".to_owned()
    } else {
        format!("Trace: {}", format_console_args(heap, invoker, args))
    };
    console_line(heap, line, true);
    Ok(JsValue::UNDEFINED)
}

fn console_group(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if !args.is_empty() {
        let line = format_console_args(heap, invoker, args);
        console_line(heap, line, false);
    }
    heap.console_groups += 1;
    Ok(JsValue::UNDEFINED)
}

fn console_group_end(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    heap.console_groups = heap.console_groups.saturating_sub(1);
    Ok(JsValue::UNDEFINED)
}

fn console_clear(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    use std::io::IsTerminal;
    heap.console_groups = 0;
    if heap.captured_output.is_none() && std::io::stdout().is_terminal() {
        print!("\x1b[2J\x1b[H");
    }
    Ok(JsValue::UNDEFINED)
}

fn console_count(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let label = console_label(heap, invoker, args)?;
    let count = heap.console_counts.entry(label.clone()).or_default();
    *count += 1;
    let line = format!("{label}: {count}");
    console_line(heap, line, false);
    Ok(JsValue::UNDEFINED)
}

fn console_count_reset(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let label = console_label(heap, invoker, args)?;
    heap.console_counts.remove(&label);
    Ok(JsValue::UNDEFINED)
}

fn console_assert(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if !heap.to_boolean(args.first().copied().unwrap_or(JsValue::FALSE)) {
        let line = if args.len() > 1 {
            format!(
                "Assertion failed: {}",
                format_console_args(heap, invoker, &args[1..])
            )
        } else {
            "Assertion failed".to_owned()
        };
        console_line(heap, line, true);
    }
    Ok(JsValue::UNDEFINED)
}

fn console_time(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let label = console_label(heap, invoker, args)?;
    heap.timers.entry(label).or_insert_with(Instant::now);
    Ok(JsValue::UNDEFINED)
}

fn print_timer(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    end: bool,
) -> JsResult<JsValue> {
    let label = console_label(heap, invoker, args)?;
    let start = if end {
        heap.timers.remove(&label)
    } else {
        heap.timers.get(&label).copied()
    };
    if let Some(start) = start {
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut line = format!("{label}: {ms:.3}ms");
        if !end && args.len() > 1 {
            line.push(' ');
            line.push_str(&format_console_args(heap, invoker, &args[1..]));
        }
        console_line(heap, line, false);
    }
    Ok(JsValue::UNDEFINED)
}

fn console_time_log(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    print_timer(heap, invoker, args, false)
}

fn console_time_end(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    print_timer(heap, invoker, args, true)
}

fn console_table_columns(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    properties: JsValue,
) -> JsResult<Vec<StrId>> {
    if !properties.is_object_like() {
        return Err(JsError::type_error("Table properties must be a sequence"));
    }
    let record = heap.get_iterator_record(invoker, properties, false)?;
    heap.push_temp_root(record.iterator);
    if let Some(next) = record.next_method {
        heap.push_temp_root(next);
    }
    let mut columns = Vec::new();
    let mut seen = rustc_hash::FxHashSet::default();
    while let (item, false) = heap.iterator_record_step(invoker, record)? {
        let mark = heap.push_gc_root(item);
        let converted = heap.to_string_checked(invoker, item);
        heap.truncate_gc_roots(mark);
        let key = match converted {
            Ok(id) => heap.intern_str_id(id),
            Err(err) => {
                heap.iterator_close_on_error(invoker, record.iterator, &err);
                return Err(err);
            }
        };
        if seen.insert(key) {
            heap.push_temp_root(JsValue::from_str_id(key));
            columns.push(key);
        }
    }
    Ok(columns)
}

fn console_table(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let mark = heap.push_gc_roots(args);
    let result = (|| {
        let columns = args
            .get(1)
            .filter(|v| !v.is_undefined())
            .map(|&v| console_table_columns(heap, invoker, v))
            .transpose()?;
        if value.as_obj_id().is_none() && value.as_arr_id().is_none() {
            console_line(heap, heap.format_console_value(value, 0), false);
            return Ok(JsValue::UNDEFINED);
        }

        let mut header = "(index)".to_owned();
        if let Some(columns) = &columns {
            for &key in columns {
                header.push_str(" | ");
                header.push_str(heap.get_str(key));
            }
        } else {
            header.push_str(" | Values");
        }
        let keys = object_keys(heap, invoker, JsValue::UNDEFINED, args)?;
        heap.push_temp_root(keys);
        let id = keys.as_arr_id().unwrap();
        let mut rows = Vec::new();
        for i in 0..heap.get_array(id).elements.len() {
            let key = heap.get_array(id).elements[i].as_str_id().unwrap();
            // A getter may remove or hide a subsequent row.
            if !heap
                .get_own_prop_attrs_invoker(invoker, value, PropKey::Str(key))?
                .is_some_and(|attrs| attrs.enumerable)
            {
                continue;
            }
            let element = heap.get_property_invoker(invoker, value, key)?;
            let mut line = heap.get_str(key).to_owned();
            if let Some(columns) = &columns {
                let row_mark = heap.push_gc_root(element);
                for &column in columns {
                    line.push_str(" | ");
                    if heap
                        .get_own_prop_attrs_invoker(invoker, element, PropKey::Str(column))?
                        .is_some()
                    {
                        let cell = heap.get_property_invoker(invoker, element, column)?;
                        line.push_str(&heap.format_console_value(cell, 0));
                    }
                }
                heap.truncate_gc_roots(row_mark);
            } else {
                line.push_str(" | ");
                line.push_str(&heap.format_console_value(element, 0));
            }
            rows.push(line);
        }
        console_line(heap, header, false);
        for row in rows {
            console_line(heap, row, false);
        }
        Ok(JsValue::UNDEFINED)
    })();
    heap.truncate_gc_roots(mark);
    result
}

// --- Math ---

macro_rules! math_unary {
    ($fn_name:ident, $op:expr) => {
        fn $fn_name(
            heap: &mut Heap,
            invoker: &mut dyn JsInvoker,
            _: JsValue,
            args: &[JsValue],
        ) -> JsResult<JsValue> {
            let x = heap
                .to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let a = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let b = heap.to_number_checked(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    Ok(heap.pow(JsValue::from_number(a), JsValue::from_number(b)))
}

fn math_min(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut best = f64::INFINITY;
    for &arg in args {
        let n = heap.to_number_checked(invoker, arg)?;
        if n.is_nan() || n < best || (n == 0.0 && best == 0.0 && n.is_sign_negative()) {
            best = n;
        }
    }
    Ok(JsValue::from_number(best))
}

fn math_max(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut best = f64::NEG_INFINITY;
    for &arg in args {
        let n = heap.to_number_checked(invoker, arg)?;
        if n.is_nan() || n > best || (n == 0.0 && best == 0.0 && n.is_sign_positive()) {
            best = n;
        }
    }
    Ok(JsValue::from_number(best))
}

fn math_atan2(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let y = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let x = heap.to_number_checked(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    Ok(JsValue::from_number(y.atan2(x)))
}

fn math_imul(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let a = sje_value::to_int32(
        heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::ZERO))?,
    );
    let b = sje_value::to_int32(
        heap.to_number_checked(invoker, args.get(1).copied().unwrap_or(JsValue::ZERO))?,
    );
    Ok(JsValue::from_i32(a.wrapping_mul(b)))
}

fn math_clz32(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = sje_value::to_uint32(
        heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::ZERO))?,
    );
    Ok(JsValue::from_i32(x.leading_zeros() as i32))
}

fn math_fround(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    Ok(JsValue::from_number((x as f32) as f64))
}

fn math_sign(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let x = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.this_number_value(this_val, "Number.prototype.toFixed")?;
    let fd = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let digits = heap.to_number_checked(invoker, fd)?;
    let digits = if digits.is_nan() { 0.0 } else { digits.trunc() };
    if !(0.0..=100.0).contains(&digits) {
        return Err(JsError::range_error(
            "toFixed() digits argument must be between 0 and 100",
        ));
    }
    if !n.is_finite() || n.abs() >= 1e21 {
        let s = heap.value_to_string(JsValue::from_f64(n));
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
    let s = crate::builtins_ext::format_js_fixed(n, digits as usize);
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut units = Vec::with_capacity(args.len());
    for &arg in args {
        let unit = match arg.as_i32() {
            Some(i) => i as u16,
            None => {
                let n = heap.to_number_checked(invoker, arg)?;
                heap.to_uint32_val(JsValue::from_number(n)) as u16
            }
        };
        units.push(unit);
    }
    Ok(JsValue::from_str_id(heap.alloc_utf16(&units)))
}

fn string_from_code_point(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut units = Vec::with_capacity(args.len());
    for &arg in args {
        let cp = heap.to_number_checked(invoker, arg)?;
        if !cp.is_finite() || cp.fract() != 0.0 || !(0.0..=0x10_FFFF as f64).contains(&cp) {
            return Err(JsError::range_error("Invalid code point"));
        }
        // A surrogate code point is its own code unit, so adjacent halves pair up.
        let cp = cp as u32;
        match char::from_u32(cp) {
            Some(ch) => units.extend_from_slice(ch.encode_utf16(&mut [0; 2])),
            None => units.push(cp as u16),
        }
    }
    Ok(JsValue::from_str_id(heap.alloc_utf16(&units)))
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
                crate::string_proto::check_string_bytes(heap, out.len())?;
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
        let out = String::from_utf16_lossy(&out);
        crate::string_proto::check_string_bytes(heap, out.len())?;
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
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
            heap.well_known.empty
        } else {
            heap.to_string_checked(invoker, re_arg)?
        };
        let rx = JsValue::from_obj_id(heap.alloc_regexp_string(pat, flags)?);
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
        // `Array(n)` only sets `length`, so every index starts as a hole.
        let elems = vec![JsValue::EMPTY; n as usize];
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
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val).filter(|&aid| {
        !heap
            .get_array(aid)
            .elements
            .last()
            .is_some_and(|v| v.is_empty())
    }) else {
        // A trailing hole reads through the prototype chain.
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
    let Some(aid) = array_proto::plain_mutable_array(heap, this_val).filter(|&aid| {
        !heap
            .get_array(aid)
            .elements
            .first()
            .is_some_and(|v| v.is_empty())
    }) else {
        // A leading hole reads through the prototype chain.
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
    if start >= end {
        return Ok(JsValue::from_arr_id(heap.alloc_array(Vec::new())));
    }
    let arr = heap.get_array(aid);
    let elems = &arr.elements[start..end];
    if elems.iter().any(|v| v.is_empty()) {
        // A hole stays a hole unless the prototype chain has the index.
        return array_proto::slice(heap, invoker, this_val, args);
    }
    let slice = if arr.extra_props.is_none() {
        elems.to_vec()
    } else {
        heap.array_read_range(invoker, aid, start, end)?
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
        // A string with an unpaired surrogate needs its exact UTF-16 units, which only
        // the general path keeps.
        let sep_unpaired =
            matches!(sep, JoinSep::Str(sid) if !sep_is_ascii && heap.unpaired_units(sid).is_some());
        let strings = &heap.strings;
        let elems = &heap.get_array(aid).elements;
        if elems.len() >= len {
            let slice = &elems[..len];
            let (mut total_len, mut len_overflow) = sep_str.len().overflowing_mul(len - 1);
            // `total_len` estimates 16 bytes for a number or a BigInt that is not an
            // `Int32`, which only gives a capacity: its text has one byte at least.
            let mut estimated = 0usize;
            let mut ascii_flags = if sep_is_ascii {
                crate::heap::STR_FLAG_ASCII
            } else {
                0
            };
            let mut all_strings = true;
            let mut has_other = false;
            let mut fast_ok = !sep_unpaired;
            for &el in slice {
                if !fast_ok {
                    break;
                }
                if let Some(sid) = el.as_str_id() {
                    let js_str = strings[sid.index()].as_ref().expect("valid StrId");
                    if !js_str.is_ascii() && heap.unpaired_units(sid).is_some() {
                        fast_ok = false;
                        break;
                    }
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
                        estimated += 1;
                        let (next, ovf) = total_len.overflowing_add(16);
                        total_len = next;
                        len_overflow |= ovf;
                    } else {
                        fast_ok = false;
                        break;
                    }
                }
            }
            if fast_ok
                && (len_overflow || total_len - 15 * estimated > crate::heap::MAX_STRING_BYTES)
            {
                return Err(JsError::range_error("Invalid string length"));
            }
            if fast_ok {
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

                let mut out = String::with_capacity(total_len.min(crate::heap::MAX_STRING_BYTES));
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
                // The estimate for a non-integer number can be too small.
                if out.len() > crate::heap::MAX_STRING_BYTES {
                    return Err(JsError::range_error("Invalid string length"));
                }

                return Ok(JsValue::from_str_id(
                    heap.alloc_string_with_ascii(out, all_ascii),
                ));
            }
        }
    }

    let sep_sid = match sep {
        JoinSep::Comma => None,
        JoinSep::Str(sid) => Some(sid),
    };
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(this_val);
    if let Some(sid) = sep_sid {
        // A converted separator is reachable only through this local, so an
        // element getter or `toString()` that collects garbage must not free it.
        heap.push_temp_root(JsValue::from_str_id(sid));
    }
    heap.active_array_joins.push(this_val);
    let res = (|| -> JsResult<array_proto::JoinBuf> {
        let mut out = array_proto::JoinBuf::default();
        for idx in 0..len {
            if idx > 0 {
                out.push_sep(heap, sep_sid);
            }
            if out.len() > crate::heap::MAX_STRING_BYTES {
                return Err(JsError::range_error("Invalid string length"));
            }
            let el =
                heap.get_element_invoker(invoker, this_val, JsValue::from_number(idx as f64))?;
            if !el.is_nullish() && !el.is_empty() {
                let el_mark = heap.temp_roots_mark();
                heap.push_temp_root(el);
                let sid_res = heap.to_string_checked(invoker, el);
                heap.truncate_temp_roots(el_mark);
                let sid = sid_res?;
                out.push(heap, sid);
            }
        }
        if out.len() > crate::heap::MAX_STRING_BYTES {
            return Err(JsError::range_error("Invalid string length"));
        }
        Ok(out)
    })();
    heap.active_array_joins.pop();
    heap.truncate_temp_roots(root_mark);
    let out = res?.finish(heap);
    Ok(JsValue::from_str_id(out))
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

/// Returns the own enumerable string keys of the object `target` (the keys that
/// `Object.keys` lists), as string values. The keys of a proxy are pushed as temporary roots
/// onto the caller's root stack.
pub fn enumerable_own_string_keys(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    target: JsValue,
) -> JsResult<Vec<JsValue>> {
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
            if heap.is_module_namespace(oid) {
                heap.check_module_exports_initialized(oid)?;
            }
            Ok(heap
                .object_own_keys_mut(oid)
                .into_iter()
                .map(JsValue::from_str_id)
                .collect())
        }
    } else if let Some(aid) = target.as_arr_id() {
        heap.array_enumerable_own_keys(aid)
    } else {
        Ok(heap
            .extra_props_enumerable_keys(target)?
            .into_iter()
            .map(JsValue::from_str_id)
            .collect())
    }
}

fn object_keys(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    heap.module_namespace_evaluate_val(invoker, target, None)?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
    let res = enumerable_own_string_keys(heap, invoker, target);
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
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    heap.module_namespace_evaluate_val(invoker, target, None)?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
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
                    // A getter can remove or hide a later property.
                    if !heap
                        .get_own_prop_attrs_invoker(invoker, target, PropKey::Str(k))?
                        .is_some_and(|a| a.enumerable)
                    {
                        continue;
                    }
                    let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                    heap.push_temp_root(v);
                    vals.push(v);
                }
            }
        } else if let Some(aid) = target.as_arr_id() {
            if heap.get_array(aid).extra_props.is_some() {
                let keys = heap.array_own_str_keys(aid)?;
                for &k in &keys {
                    heap.push_temp_root(JsValue::from_str_id(k));
                }
                for k in keys {
                    // A getter can remove or hide a later property.
                    if !heap
                        .get_own_prop_attrs_val(target, PropKey::Str(k))
                        .is_some_and(|a| a.enumerable)
                    {
                        continue;
                    }
                    let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                    heap.push_temp_root(v);
                    vals.push(v);
                }
            } else {
                vals = heap.get_array(aid).elements.clone();
                vals.retain(|v| !v.is_empty());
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
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    heap.module_namespace_evaluate_val(invoker, target, None)?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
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
                    // A getter can remove or hide a later property.
                    if !heap
                        .get_own_prop_attrs_invoker(invoker, target, PropKey::Str(k))?
                        .is_some_and(|a| a.enumerable)
                    {
                        continue;
                    }
                    let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                    let pair =
                        JsValue::from_arr_id(heap.alloc_array(vec![JsValue::from_str_id(k), v]));
                    heap.push_temp_root(pair);
                    pairs.push(pair);
                }
            }
        } else if let Some(aid) = target.as_arr_id() {
            if heap.get_array(aid).extra_props.is_some() {
                let keys = heap.array_own_str_keys(aid)?;
                for &k in &keys {
                    heap.push_temp_root(JsValue::from_str_id(k));
                }
                for k in keys {
                    // A getter can remove or hide a later property.
                    if !heap
                        .get_own_prop_attrs_val(target, PropKey::Str(k))
                        .is_some_and(|a| a.enumerable)
                    {
                        continue;
                    }
                    let v = heap.get_prop_key_invoker(invoker, target, PropKey::Str(k))?;
                    let pair =
                        JsValue::from_arr_id(heap.alloc_array(vec![JsValue::from_str_id(k), v]));
                    heap.push_temp_root(pair);
                    pairs.push(pair);
                }
            } else {
                let elems = heap.get_array(aid).elements.clone();
                for (i, v) in elems.into_iter().enumerate() {
                    if v.is_empty() {
                        continue;
                    }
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
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
    let res = (|| -> JsResult<()> {
        for &src in args.iter().skip(1) {
            if src.is_nullish() {
                continue;
            }
            let from = heap.to_object(src)?;
            heap.push_temp_root(from);
            assign_from_source(heap, invoker, target, from)?;
        }
        Ok(())
    })();
    heap.truncate_temp_roots(root_mark);
    res.map(|()| target)
}

/// Copies the enumerable own properties of the object `from` onto `target` for
/// `Object.assign`. Each property is checked for enumerability right before it is
/// read, because an earlier getter can change it.
fn assign_from_source(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    target: JsValue,
    from: JsValue,
) -> JsResult<()> {
    let keys = heap.own_property_keys_val(invoker, from)?;
    for &key in &keys {
        heap.push_temp_root(match key {
            PropKey::Str(s) => JsValue::from_str_id(s),
            PropKey::Sym(s) => JsValue::from_sym_id(s),
        });
    }
    for key in keys {
        let enumerable = heap
            .get_own_prop_attrs_invoker(invoker, from, key)?
            .is_some_and(|a| a.enumerable);
        if enumerable {
            let v = heap.get_prop_key_invoker(invoker, from, key)?;
            heap.set_prop_key_or_throw(invoker, target, key, v)?;
        }
    }
    Ok(())
}

fn object_create(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let proto = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !proto.is_null() && !proto.is_object_like() {
        return Err(JsError::type_error(
            "Object prototype may only be an Object or null",
        ));
    }
    let obj_id = heap.alloc_object_with_proto_value(proto);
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
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let iterable = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if iterable.is_nullish() {
        return Err(JsError::type_error(
            "Object.fromEntries requires an iterable argument",
        ));
    }
    let obj_id = heap.alloc_object();
    let obj_val = JsValue::from_obj_id(obj_id);
    let root_mark = heap.push_gc_root(obj_val);
    // Each entry is read when the iterator yields it, so getters on an entry
    // see the entries as they are at that point.
    let res = heap.add_entries_from_iterable(invoker, iterable, &mut |heap, invoker, k, v| {
        let pkey = heap.to_prop_key_invoker(invoker, k)?;
        heap.force_set_own_raw_value(obj_id, pkey, v);
        Ok(())
    });
    heap.truncate_gc_roots(root_mark);
    res.map(|()| obj_val)
}

fn object_has_own(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
    let res = heap
        .to_prop_key_invoker(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))
        .and_then(|key| heap.get_own_prop_attrs_invoker(invoker, target, key));
    heap.truncate_temp_roots(root_mark);
    Ok(JsValue::from_bool(res?.is_some()))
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
    let pkey =
        heap.to_prop_key_invoker(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let root_mark = heap.temp_roots_mark();
    if let PropKey::Str(s) = pkey {
        heap.push_temp_root(JsValue::from_str_id(s));
    }
    let desc = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let res = define_property_with_key(heap, invoker, target, pkey, desc);
    heap.truncate_temp_roots(root_mark);
    res
}

/// Defines the property `pkey` of the object `target` from the descriptor object
/// `desc` for `Object.defineProperty`.
fn define_property_with_key(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    target: JsValue,
    pkey: PropKey,
    desc: JsValue,
) -> JsResult<JsValue> {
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
        let keys = heap.own_property_keys_val(invoker, props)?;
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
        // An element of a TypedArray on an immutable buffer is non-writable and
        // non-configurable.
        let mutable = JsValue::from_bool(!heap.typed_array_is_immutable(oid));
        let desc_obj = heap.alloc_object();
        let k_value = heap.intern("value");
        let k_writable = heap.intern("writable");
        let k_enum = heap.intern("enumerable");
        let k_conf = heap.intern("configurable");
        heap.set_object_prop(desc_obj, k_value, val);
        heap.set_object_prop(desc_obj, k_writable, mutable);
        heap.set_object_prop(desc_obj, k_enum, JsValue::TRUE);
        heap.set_object_prop(desc_obj, k_conf, mutable);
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
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
    let res = (|| {
        let pkey =
            heap.to_prop_key_invoker(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
        if let Some(oid) = target.as_obj_id()
            && !heap.is_proxy_obj(oid)
        {
            heap.module_namespace_evaluate(invoker, oid, Some(pkey))?;
            heap.check_module_export_initialized(oid, pkey)?;
            return Ok(build_descriptor_obj(heap, oid, pkey).unwrap_or(JsValue::UNDEFINED));
        }
        heap.get_own_property_descriptor_val(invoker, target, pkey)
    })();
    heap.truncate_temp_roots(root_mark);
    res
}

fn object_get_own_property_descriptors(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    heap.module_namespace_evaluate_val(invoker, target, None)?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
    let result = heap.alloc_object();
    heap.push_temp_root(JsValue::from_obj_id(result));
    let res = (|| -> JsResult<()> {
        if let Some(oid) = target.as_obj_id()
            && heap.is_module_namespace(oid)
        {
            heap.check_module_exports_initialized(oid)?;
        }
        let keys = heap.own_property_keys_val(invoker, target)?;
        for &key in &keys {
            heap.push_temp_root(match key {
                PropKey::Str(s) => JsValue::from_str_id(s),
                PropKey::Sym(s) => JsValue::from_sym_id(s),
            });
        }
        for key in keys {
            let desc = heap.get_own_property_descriptor_val(invoker, target, key)?;
            if desc.is_undefined() {
                continue;
            }
            match key {
                PropKey::Str(s) => heap.set_object_prop(result, s, desc),
                PropKey::Sym(s) => {
                    heap.set_object_symbol_prop(result, s, desc);
                }
            }
        }
        Ok(())
    })();
    heap.truncate_temp_roots(root_mark);
    res.map(|()| JsValue::from_obj_id(result))
}

fn object_get_own_property_names(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    get_own_property_keys(heap, invoker, args, false)
}

fn object_get_own_property_symbols(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    get_own_property_keys(heap, invoker, args, true)
}

/// Implements ECMA-262 `GetOwnPropertyKeys`: returns the own string keys of
/// `ToObject(args[0])`, or its own symbol keys when `symbols` is `true`.
fn get_own_property_keys(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    symbols: bool,
) -> JsResult<JsValue> {
    let target = heap.to_object(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(target);
    let res = heap.own_property_keys_val(invoker, target).map(|keys| {
        let keys: Vec<JsValue> = keys
            .into_iter()
            .filter_map(|k| match k {
                PropKey::Str(s) if !symbols => Some(JsValue::from_str_id(s)),
                PropKey::Sym(s) if symbols => Some(JsValue::from_sym_id(s)),
                _ => None,
            })
            .collect();
        for &k in &keys {
            heap.push_temp_root(k);
        }
        JsValue::from_arr_id(heap.alloc_array(keys))
    });
    heap.truncate_temp_roots(root_mark);
    res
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
    if target.is_nullish() {
        return Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        ));
    }
    if target.is_object_like() {
        return heap.get_prototype_of_val(invoker, target);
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
    if (target.is_callable() || target.is_array() || target.is_map() || target.is_set())
        && !heap.set_prototype_of_val(invoker, target, proto)?
    {
        return Err(JsError::type_error(
            "Cannot set the prototype of this object",
        ));
    }
    Ok(target)
}

fn object_proto_has_own(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let key =
        heap.to_prop_key_invoker(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let root_mark = heap.temp_roots_mark();
    if let PropKey::Str(s) = key {
        heap.push_temp_root(JsValue::from_str_id(s));
    }
    let res = heap
        .to_object(this_val)
        .and_then(|target| heap.get_own_prop_attrs_invoker(invoker, target, key));
    heap.truncate_temp_roots(root_mark);
    Ok(JsValue::from_bool(res?.is_some()))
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
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pkey =
        heap.to_prop_key_invoker(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "Object.prototype.propertyIsEnumerable called on null or undefined",
        ));
    }
    let root_mark = heap.temp_roots_mark();
    if let PropKey::Str(s) = pkey {
        heap.push_temp_root(JsValue::from_str_id(s));
    }
    let res = heap
        .to_object(this_val)
        .and_then(|target| heap.get_own_prop_attrs_invoker(invoker, target, pkey));
    heap.truncate_temp_roots(root_mark);
    Ok(JsValue::from_bool(res?.is_some_and(|a| a.enumerable)))
}

fn object_proto_value_of(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    heap.to_object(this_val)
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
    // The built-in tag comes first: `IsArray` throws for a revoked proxy before
    // the `@@toStringTag` getter runs.
    let wrapped = heap.primitive_wrapper_value(this_val);
    let tag_target = this_val;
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
    } else if heap.is_callable_val(this_val) {
        "[object Function]"
    } else if heap.as_regexp(this_val).is_some() {
        "[object RegExp]"
    } else if this_val.is_error()
        || this_val
            .as_obj_id()
            .is_some_and(|oid| heap.is_branded_error(oid))
    {
        "[object Error]"
    } else {
        "[object Object]"
    };
    let tag_sym = heap.well_known_symbols.to_string_tag;
    let tag_val = heap.get_prop_key_invoker(invoker, tag_target, PropKey::Sym(tag_sym))?;
    if let Some(sid) = tag_val.as_str_id() {
        let s = format!("[object {}]", heap.get_str(sid));
        return Ok(JsValue::from_str_id(heap.alloc_string(s)));
    }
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
    proto: JsValue,
    name: &str,
    builtin: Option<sje_value::NativeFnId>,
) -> JsResult<Option<JsValue>> {
    let key = PropKey::Str(heap.intern(name));
    let adder = heap.get_prop_key_with_receiver_invoker(invoker, proto, key, collection)?;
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

/// Returns the `[[Prototype]]` of a collection that the constructor creates for
/// `new_target`: its `prototype` property when that is an object, and `intrinsic`
/// otherwise (`OrdinaryCreateFromConstructor`). The constructor reads the adder method
/// through this prototype, so a subclass override of `set` or `add` runs for the entries
/// of the iterable.
pub(crate) fn collection_prototype(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    new_target: Option<JsValue>,
    intrinsic: sje_value::ObjId,
) -> JsResult<JsValue> {
    if let Some(new_target) = new_target {
        let proto_key = heap.well_known.prototype;
        let proto = heap.get_property_invoker(invoker, new_target, proto_key)?;
        if proto.is_object_like() {
            return Ok(proto);
        }
    }
    Ok(JsValue::from_obj_id(intrinsic))
}

/// The collection constructors that `Reflect.construct` and `super()` run with a
/// `new.target`, which determines the prototype of the new collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectionKind {
    Map,
    Set,
    WeakMap,
    WeakSet,
}

impl Heap {
    /// Returns which collection constructor the native function `construct` is.
    pub fn collection_kind(&self, construct: sje_value::NativeFnId) -> Option<CollectionKind> {
        self.collection_construct_fns
            .iter()
            .position(|f| *f == Some(construct))
            .map(|i| {
                [
                    CollectionKind::Map,
                    CollectionKind::Set,
                    CollectionKind::WeakMap,
                    CollectionKind::WeakSet,
                ][i]
            })
    }

    /// Constructs a `Map`, `Set`, `WeakMap` or `WeakSet` for `new_target`.
    pub fn construct_collection(
        &mut self,
        invoker: &mut dyn JsInvoker,
        kind: CollectionKind,
        args: &[JsValue],
        new_target: Option<JsValue>,
    ) -> JsResult<JsValue> {
        match kind {
            CollectionKind::Map => construct_map(self, invoker, args, new_target),
            CollectionKind::Set => construct_set(self, invoker, args, new_target),
            CollectionKind::WeakMap => {
                crate::weak::construct_weak_map(self, invoker, args, new_target)
            }
            CollectionKind::WeakSet => {
                crate::weak::construct_weak_set(self, invoker, args, new_target)
            }
        }
    }
}

fn builtin_map_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    construct_map(heap, invoker, args, None)
}

fn construct_map(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    new_target: Option<JsValue>,
) -> JsResult<JsValue> {
    let intrinsic = heap.protos.map_proto;
    let proto = collection_prototype(heap, invoker, new_target, intrinsic)?;
    let mid = heap.alloc_map();
    let map = JsValue::from_map_id(mid);
    let root_mark = heap.push_gc_root(map);
    if proto != JsValue::from_obj_id(intrinsic) {
        heap.push_gc_root(proto);
        if let Err(err) = heap.set_prototype_of_val(invoker, map, proto) {
            heap.truncate_gc_roots(root_mark);
            return Err(err);
        }
    }
    let Some(&src) = args.first().filter(|v| !v.is_nullish()) else {
        heap.truncate_gc_roots(root_mark);
        return Ok(map);
    };
    let res = (|| {
        let k_set = heap.intern("set");
        let builtin = heap.map_methods.get(&k_set).copied();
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
                heap.charge_map_entry();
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
        heap.charge_map_entry();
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
        map.order.compact(&mut map.entries, &mut map.index);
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
    map.order.clear(map.entries.len());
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
        let pos = map.order.position(idx);
        let Some(&entry) = map.entries.get(pos) else {
            break;
        };
        idx = map.order.cursor(pos) + 1;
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
    construct_set(heap, invoker, args, None)
}

fn construct_set(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    new_target: Option<JsValue>,
) -> JsResult<JsValue> {
    let intrinsic = heap.protos.set_proto;
    let proto = collection_prototype(heap, invoker, new_target, intrinsic)?;
    let sid = heap.alloc_set();
    let set = JsValue::from_set_id(sid);
    let root_mark = heap.push_gc_root(set);
    if proto != JsValue::from_obj_id(intrinsic) {
        heap.push_gc_root(proto);
        if let Err(err) = heap.set_prototype_of_val(invoker, set, proto) {
            heap.truncate_gc_roots(root_mark);
            return Err(err);
        }
    }
    let Some(&src) = args.first().filter(|v| !v.is_nullish()) else {
        heap.truncate_gc_roots(root_mark);
        return Ok(set);
    };
    let res = (|| {
        let k_add = heap.intern("add");
        let builtin = heap.set_methods.get(&k_add).copied();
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
        heap.charge_set_entry();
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
        heap.charge_set_entry();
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
        set.order.compact(&mut set.entries, &mut set.index);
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
    set.order.clear(set.entries.len());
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
        let pos = set.order.position(idx);
        let Some(&entry) = set.entries.get(pos) else {
            break;
        };
        idx = set.order.cursor(pos) + 1;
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
    if !heap.is_callable_val(this_val) {
        return Err(JsError::type_error(
            "Function.prototype.apply was called on a value that is not a function",
        ));
    }
    let recv = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let arg_array = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let call_args = if let Some(aid) = arg_array.as_arr_id() {
        heap.array_read_all(invoker, aid)?
    } else if arg_array.is_nullish() {
        Vec::new()
    } else {
        crate::proxy_reflect::extract_array_like(heap, invoker, arg_array)?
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
