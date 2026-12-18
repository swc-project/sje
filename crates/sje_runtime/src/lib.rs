//! Heap, hidden-class shapes, garbage collector, and ECMAScript built-ins for SJE.

pub mod binary;
pub mod builtins;
pub mod builtins_ext;
pub mod error;
pub mod exotic;
pub mod heap;
pub mod json;
pub mod ops;
pub mod promise_iter;
pub mod proxy_reflect;
pub mod regexp;
pub mod shape;
pub mod weak;

pub use binary::{ArrayBufferState, DataViewState, TypedArrayKind, TypedArrayState};

pub use error::{JsError, JsResult};
pub use exotic::{
    AsyncGenRequest, BoundFunctionState, ExoticObject, GeneratorResumeKind, GeneratorState,
    GeneratorStatus, IterKind, IteratorHelperState, Microtask, ModuleNamespaceState,
    PromiseReaction, PromiseState, PromiseStatus,
};
pub use heap::{
    BuiltinPrototypes, FastArrayView, FastObjectView, Heap, JsArray, JsClosure, JsErrorObj,
    JsInvoker, JsMap, JsObject, JsSet, JsString, JsSymbol, NativeFn, NativeFnEntry,
    NativeRootFrame, NoopInvoker, ObjectRareData, PrivateSlot, PropAttrs, PropKey, PropKind,
    UpvalueCell, UpvalueId, WellKnownStrings, WellKnownSymbols,
};
pub use ops::PrimitiveHint;
pub use proxy_reflect::ProxyState;
pub use regexp::{CompiledRegExp, RegExpFlags, RegExpMatch, RegExpState};
pub use shape::{IC_UNINITIALIZED, Shape, ShapeIc, ShapeTable};
pub use weak::{
    FinalizationCell, FinalizationRegistryState, WeakMapState, WeakRefState, WeakSetState,
};

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use sje_value::{JsValue, ObjId};

    use super::*;

    fn alloc_weak_map(heap: &mut Heap) -> ObjId {
        heap.alloc_exotic_object(
            Some(heap.protos.weak_map_proto),
            ExoticObject::WeakMap(Box::default()),
        )
    }

    fn weak_map_set(heap: &mut Heap, wm: ObjId, key: JsValue, val: JsValue) {
        if let Some(ExoticObject::WeakMap(m)) = heap.get_object_mut(wm).exotic_mut() {
            m.entries.insert(key.raw_bits(), val);
        }
    }

    fn weak_map_get(heap: &Heap, wm: ObjId, key: JsValue) -> Option<JsValue> {
        match heap.get_object(wm).exotic() {
            Some(ExoticObject::WeakMap(m)) => m.entries.get(&key.raw_bits()).copied(),
            _ => None,
        }
    }

    #[test]
    fn shape_transitions_and_inline_cache() {
        let mut heap = Heap::new();
        let kx = heap.intern("x");
        let ky = heap.intern("y");

        let o1 = heap.alloc_object();
        heap.set_object_prop(o1, kx, JsValue::from_i32(10));
        heap.set_object_prop(o1, ky, JsValue::from_i32(20));

        let o2 = heap.alloc_object();
        heap.set_object_prop(o2, kx, JsValue::from_i32(30));
        heap.set_object_prop(o2, ky, JsValue::from_i32(40));

        assert_eq!(heap.get_object(o1).shape_id, heap.get_object(o2).shape_id);

        let mut ic = ShapeIc::new();
        assert_eq!(
            heap.get_object_prop_ic(o1, ky, &mut ic),
            JsValue::from_i32(20)
        );
        assert_eq!(ic.shape_id, heap.get_object(o1).shape_id);
        assert_eq!(
            heap.get_object_prop_ic(o2, ky, &mut ic),
            JsValue::from_i32(40)
        );

        heap.set_object_prop_ic(o2, ky, JsValue::from_i32(99), &mut ic);
        assert_eq!(heap.get_object_prop(o2, ky), JsValue::from_i32(99));
    }

    #[test]
    fn json_roundtrip_and_gc() {
        let mut heap = Heap::new();
        let parsed = json::json_parse(&mut heap, r#"{"a":1,"b":[true,"hello"],"c":null}"#).unwrap();
        let out = json::json_stringify(&heap, parsed, None).unwrap().unwrap();
        assert_eq!(out, r#"{"a":1,"b":[true,"hello"],"c":null}"#);

        let temp = heap.alloc_object();
        let kept = heap.alloc_object();
        let k = heap.intern("alive");
        heap.set_object_prop(kept, k, JsValue::from_i32(7));
        let _ = temp;

        let freed = heap.collect_garbage(&[JsValue::from_obj_id(kept)]);
        assert!(freed >= 2);
        assert_eq!(heap.get_object_prop(kept, k), JsValue::from_i32(7));
    }

    #[test]
    fn weak_collections_and_gc_reclamation() {
        let mut heap = Heap::new();
        let target = heap.alloc_object();
        let target_val = JsValue::from_obj_id(target);
        let wr = heap.alloc_exotic_object(
            Some(heap.protos.weak_ref_proto),
            ExoticObject::WeakRef(Box::new(WeakRefState {
                target: Some(target_val),
            })),
        );
        let wm = alloc_weak_map(&mut heap);
        weak_map_set(&mut heap, wm, target_val, JsValue::from_i32(42));

        // Collect with only `wr` and `wm` rooted (not `target`): both must drop `target`.
        heap.collect_garbage(&[JsValue::from_obj_id(wr), JsValue::from_obj_id(wm)]);
        match heap.get_object(wr).exotic() {
            Some(ExoticObject::WeakRef(r)) => assert!(r.target.is_none()),
            _ => panic!("expected WeakRef"),
        }
        assert!(weak_map_get(&heap, wm, target_val).is_none());

        // Non-interned string and BigInt values for live WeakMap keys survive GC and slot reuse.
        let live_key = JsValue::from_obj_id(heap.alloc_object());
        let dead_key = JsValue::from_obj_id(heap.alloc_object());
        let live_str = heap.alloc_string("non-interned-weakmap-live-string".to_string());
        let dead_str = heap.alloc_string("non-interned-weakmap-dead-string".to_string());
        let live_bi = heap.alloc_bigint(BigInt::from(9_007_199_254_740_993i64));
        let dead_bi = heap.alloc_bigint(BigInt::from(12_345_678_901_234_567i64));
        assert!(!heap.get_string(live_str).interned);
        assert!(!heap.get_string(dead_str).interned);
        let wm_str = alloc_weak_map(&mut heap);
        let wm_bi = alloc_weak_map(&mut heap);
        weak_map_set(&mut heap, wm_str, live_key, JsValue::from_str_id(live_str));
        weak_map_set(&mut heap, wm_str, dead_key, JsValue::from_str_id(dead_str));
        weak_map_set(&mut heap, wm_bi, live_key, JsValue::from_bigint_id(live_bi));
        weak_map_set(&mut heap, wm_bi, dead_key, JsValue::from_bigint_id(dead_bi));

        heap.collect_garbage(&[
            live_key,
            JsValue::from_obj_id(wm_str),
            JsValue::from_obj_id(wm_bi),
        ]);
        let reused_str = heap.alloc_string("overwritten-reclaimed-string-slot".to_string());
        let reused_bi = heap.alloc_bigint(BigInt::from(42));
        assert_eq!(reused_str, dead_str);
        assert_eq!(reused_bi, dead_bi);
        assert_eq!(
            weak_map_get(&heap, wm_str, live_key),
            Some(JsValue::from_str_id(live_str))
        );
        assert_eq!(heap.get_str(live_str), "non-interned-weakmap-live-string");
        assert!(weak_map_get(&heap, wm_str, dead_key).is_none());
        assert_eq!(
            weak_map_get(&heap, wm_bi, live_key),
            Some(JsValue::from_bigint_id(live_bi))
        );
        assert_eq!(
            heap.get_bigint(live_bi),
            &BigInt::from(9_007_199_254_740_993i64)
        );
        assert!(weak_map_get(&heap, wm_bi, dead_key).is_none());
    }

    #[test]
    fn weak_map_ephemeron_tracing() {
        let mut heap = Heap::new();
        let live_key = JsValue::from_obj_id(heap.alloc_object());
        let dead_key = JsValue::from_obj_id(heap.alloc_object());
        let wm = alloc_weak_map(&mut heap);

        // Object with rare data (accessors, private fields, symbol props, dict) and an Error.
        let holder = heap.alloc_object();
        let getter_uv = heap.alloc_upvalue(JsValue::from_i32(77));
        let getter_name = heap.alloc_string("ephemeron-getter-closure-name".to_string());
        let getter = heap.alloc_closure(JsClosure {
            proto_id: 0,
            upvalues: smallvec::smallvec![getter_uv],
            name: getter_name,
            arity: 0,
            prototype: None,
            bound_this: None,
            is_arrow: false,
            extra_props: None,
            home_object: None,
            super_ctor: None,
            field_init: None,
            module_exports: None,
        });
        let priv_val = heap.alloc_string("ephemeron-private-field-value".to_string());
        let sym_val = heap.alloc_string("ephemeron-symbol-prop-value".to_string());
        let dict_key = heap.alloc_string("ephemeron-dict-key-non-interned".to_string());
        let dict_val = heap.alloc_string("ephemeron-dict-val-non-interned".to_string());
        let sym = heap.alloc_symbol(None);
        let acc_key = heap.intern("acc");
        heap.set_object_symbol_prop(holder, sym, JsValue::from_str_id(sym_val));
        {
            let rare = heap.get_object_mut(holder).rare_mut();
            rare.attrs.get_or_insert_default().insert(
                PropKey::Str(acc_key),
                PropAttrs {
                    kind: PropKind::Accessor {
                        get: JsValue::from_func_id(getter),
                        set: JsValue::UNDEFINED,
                    },
                    enumerable: true,
                    configurable: true,
                },
            );
            rare.private_fields
                .get_or_insert_default()
                .insert(1, PrivateSlot::Data(JsValue::from_str_id(priv_val)));
            rare.dict
                .get_or_insert_default()
                .insert(dict_key, JsValue::from_str_id(dict_val));
        }
        weak_map_set(&mut heap, wm, live_key, JsValue::from_obj_id(holder));

        // Array with extra_props, Map, Set, Error, and nested WeakMap + WeakRef chains.
        let arr_key = JsValue::from_obj_id(heap.alloc_object());
        let arr_extra = heap.alloc_object();
        let tag_prop = heap.intern("tag");
        let arr_extra_str = heap.alloc_string("ephemeron-array-extra-prop-str".to_string());
        heap.set_object_prop(arr_extra, tag_prop, JsValue::from_str_id(arr_extra_str));
        let arr = heap.alloc_array(vec![JsValue::from_i32(1)]);
        heap.get_array_mut(arr).extra_props = Some(arr_extra);
        weak_map_set(&mut heap, wm, arr_key, JsValue::from_arr_id(arr));

        let err_key = JsValue::from_obj_id(heap.alloc_object());
        let err_name = heap.alloc_string("EphemeronCustomErrorName".to_string());
        let err_msg = heap.alloc_string("ephemeron-custom-error-message".to_string());
        let err_id = heap.alloc_error(err_name, err_msg);
        weak_map_set(&mut heap, wm, err_key, JsValue::from_err_id(err_id));

        // Nested WeakMap discovered only through `wm`, plus a WeakRef whose target is dead.
        let chain_k1 = JsValue::from_obj_id(heap.alloc_object());
        let chain_k2 = JsValue::from_obj_id(heap.alloc_object());
        let nested_wm = alloc_weak_map(&mut heap);
        let nested_payload = heap.alloc_string("nested-ephemeron-payload-value".to_string());
        weak_map_set(&mut heap, wm, chain_k1, JsValue::from_obj_id(nested_wm));
        weak_map_set(
            &mut heap,
            nested_wm,
            chain_k1,
            JsValue::from_str_id(nested_payload),
        );
        // Multi-hop ephemeron chain: wm1(hop_k1) -> hop_k2, wm2(hop_k2) -> hop_payload.
        let hop_k1 = JsValue::from_obj_id(heap.alloc_object());
        let hop_k2 = JsValue::from_obj_id(heap.alloc_object());
        let wm2 = alloc_weak_map(&mut heap);
        let hop_payload = heap.alloc_string("multi-hop-ephemeron-payload-value".to_string());
        weak_map_set(&mut heap, wm, hop_k1, hop_k2);
        weak_map_set(&mut heap, wm2, hop_k2, JsValue::from_str_id(hop_payload));

        let wr_key = JsValue::from_obj_id(heap.alloc_object());
        let dead_wr_target = JsValue::from_obj_id(heap.alloc_object());
        let nested_wr = heap.alloc_exotic_object(
            Some(heap.protos.weak_ref_proto),
            ExoticObject::WeakRef(Box::new(WeakRefState {
                target: Some(dead_wr_target),
            })),
        );
        weak_map_set(&mut heap, wm, wr_key, JsValue::from_obj_id(nested_wr));
        weak_map_set(&mut heap, nested_wm, chain_k2, JsValue::from_i32(99));

        // Dead key holding an unreachable payload must still be collected.
        let dead_payload = heap.alloc_object();
        let dead_payload_str = heap.alloc_string("unreachable-dead-key-payload-str".to_string());
        heap.set_object_prop(
            dead_payload,
            tag_prop,
            JsValue::from_str_id(dead_payload_str),
        );
        weak_map_set(&mut heap, wm, dead_key, JsValue::from_obj_id(dead_payload));

        heap.collect_garbage(&[
            JsValue::from_obj_id(wm),
            JsValue::from_obj_id(wm2),
            live_key,
            arr_key,
            err_key,
            chain_k1,
            hop_k1,
            wr_key,
        ]);

        // Reallocate to ensure dead slots were reclaimed and live slots were not overwritten.
        let reused_dead_str = heap.alloc_string("overwrite-freed-string-slot-00001".to_string());
        assert_eq!(reused_dead_str, dead_payload_str);
        let _ = heap.alloc_upvalue(JsValue::from_i32(-1));
        let _ = heap.alloc_object();

        assert_eq!(heap.get_upvalue(getter_uv), JsValue::from_i32(77));
        assert_eq!(heap.get_str(getter_name), "ephemeron-getter-closure-name");
        assert_eq!(heap.get_str(priv_val), "ephemeron-private-field-value");
        assert_eq!(heap.get_str(sym_val), "ephemeron-symbol-prop-value");
        assert_eq!(heap.get_str(dict_key), "ephemeron-dict-key-non-interned");
        assert_eq!(heap.get_str(dict_val), "ephemeron-dict-val-non-interned");
        assert_eq!(
            heap.get_object_prop(arr_extra, tag_prop),
            JsValue::from_str_id(arr_extra_str)
        );
        assert_eq!(
            heap.get_str(arr_extra_str),
            "ephemeron-array-extra-prop-str"
        );
        assert_eq!(
            heap.get_str(heap.get_error(err_id).name),
            "EphemeronCustomErrorName"
        );
        assert_eq!(
            heap.get_str(heap.get_error(err_id).message),
            "ephemeron-custom-error-message"
        );
        assert_eq!(
            weak_map_get(&heap, nested_wm, chain_k1),
            Some(JsValue::from_str_id(nested_payload))
        );
        assert_eq!(
            heap.get_str(nested_payload),
            "nested-ephemeron-payload-value"
        );
        assert!(weak_map_get(&heap, nested_wm, chain_k2).is_none());
        assert_eq!(
            weak_map_get(&heap, wm2, hop_k2),
            Some(JsValue::from_str_id(hop_payload))
        );
        assert_eq!(
            heap.get_str(hop_payload),
            "multi-hop-ephemeron-payload-value"
        );
        match heap.get_object(nested_wr).exotic() {
            Some(ExoticObject::WeakRef(r)) => assert!(r.target.is_none()),
            _ => panic!("expected WeakRef"),
        }
        assert!(weak_map_get(&heap, wm, dead_key).is_none());
    }

    #[test]
    fn string_allocation_equality_and_gc() {
        let mut heap = Heap::new();

        let empty = heap.alloc_string(String::new());
        assert_eq!(empty, heap.well_known.empty);

        let a = heap.alloc_string("item42".to_string());
        let b = heap.alloc_string("item42".to_string());
        let interned = heap.intern("item42");
        assert_ne!(a, b);
        assert!(!heap.get_string(a).interned);
        assert!(!heap.get_string(b).interned);
        assert!(heap.get_string(interned).interned);
        assert!(heap.strings_eq(a, b));
        assert!(heap.strings_eq(a, interned));
        assert!(!heap.strings_eq(a, heap.well_known.empty));

        let key_from_dyn = heap.to_property_key(JsValue::from_str_id(a));
        assert_eq!(key_from_dyn, interned);

        let fresh_dyn = heap.alloc_string("freshKey".to_string());
        let promoted = heap.to_property_key(JsValue::from_str_id(fresh_dyn));
        assert_eq!(promoted, fresh_dyn);
        assert!(heap.get_string(promoted).interned);
        assert_eq!(heap.intern("freshKey"), promoted);

        let num_key = heap.to_property_key(JsValue::from_i32(-7));
        assert_eq!(num_key, heap.intern("-7"));

        heap.collect_garbage(&[JsValue::from_str_id(a)]);
        let reused = heap.alloc_string("reused".to_string());
        assert_eq!(reused, b);
        assert_eq!(heap.get_str(a), "item42");
        assert_eq!(heap.get_str(interned), "item42");
        assert_eq!(heap.get_str(promoted), "freshKey");
    }

    #[test]
    fn string_concatenation_fast_paths() {
        fn add_str(heap: &mut Heap, a: JsValue, b: JsValue) -> sje_value::StrId {
            let mut invoker = NoopInvoker;
            heap.add_checked(&mut invoker, a, b)
                .unwrap()
                .as_str_id()
                .unwrap()
        }

        let mut heap = Heap::new();
        let prefix = heap.intern("item");
        let utf8 = heap.intern("café");
        let empty = heap.well_known.empty;

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(prefix),
            JsValue::from_i32(42),
        );
        assert_eq!(heap.get_str(sid), "item42");
        assert!(heap.get_string(sid).is_ascii);
        assert!(!heap.get_string(sid).interned);

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(utf8),
            JsValue::from_i32(i32::MIN),
        );
        assert_eq!(heap.get_str(sid), "café-2147483648");
        assert!(!heap.get_string(sid).is_ascii);

        let sid = add_str(
            &mut heap,
            JsValue::from_i32(-123),
            JsValue::from_str_id(prefix),
        );
        assert_eq!(heap.get_str(sid), "-123item");
        assert!(heap.get_string(sid).is_ascii);

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(empty),
            JsValue::from_str_id(prefix),
        );
        assert_eq!(sid, prefix);

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(prefix),
            JsValue::from_str_id(empty),
        );
        assert_eq!(sid, prefix);

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(prefix),
            JsValue::from_str_id(utf8),
        );
        assert_eq!(heap.get_str(sid), "itemcafé");
        assert!(!heap.get_string(sid).is_ascii);

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(prefix),
            JsValue::from_str_id(prefix),
        );
        assert_eq!(heap.get_str(sid), "itemitem");
        assert!(heap.get_string(sid).is_ascii);
    }

    #[test]
    fn array_hole_inherited_property() {
        let mut heap = Heap::new();
        let arr = JsValue::from_arr_id(heap.alloc_array(vec![JsValue::EMPTY]));
        assert!(!heap.has_property(arr, JsValue::from_i32(0)).unwrap());
        assert_eq!(
            heap.get_element(arr, JsValue::from_i32(0)).unwrap(),
            JsValue::UNDEFINED
        );

        let k0 = heap.intern("0");
        heap.set_object_prop(heap.protos.array_proto, k0, JsValue::from_i32(42));
        assert!(heap.has_property(arr, JsValue::from_i32(0)).unwrap());
        assert_eq!(
            heap.get_element(arr, JsValue::from_i32(0)).unwrap(),
            JsValue::from_i32(42)
        );

        struct ReceiverInvoker;
        impl JsInvoker for ReceiverInvoker {
            fn invoke(
                &mut self,
                _heap: &mut Heap,
                _callee: JsValue,
                this_val: JsValue,
                _args: &[JsValue],
            ) -> JsResult<JsValue> {
                Ok(this_val)
            }
        }
        let getter =
            JsValue::from_native_fn_id(heap.register_native_fn("get", 0, |_, _, t, _| Ok(t)));
        let k1 = heap.intern("1");
        heap.object_define_accessor(heap.protos.array_proto, PropKey::Str(k1), getter, false);
        let hole_aid = heap.alloc_array(vec![JsValue::EMPTY, JsValue::EMPTY]);
        let hole_arr = JsValue::from_arr_id(hole_aid);
        let mut inv = ReceiverInvoker;
        assert_eq!(
            heap.get_element_invoker(&mut inv, hole_arr, JsValue::from_i32(1))
                .unwrap(),
            hole_arr
        );
        assert_eq!(
            heap.get_prop_key_invoker(&mut inv, hole_arr, PropKey::Str(k1))
                .unwrap(),
            hole_arr
        );

        let extra = heap.alloc_object();
        heap.object_define_accessor(extra, PropKey::Str(k0), getter, false);
        heap.get_array_mut(hole_aid).extra_props = Some(extra);
        assert_eq!(
            heap.get_element_invoker(&mut inv, hole_arr, JsValue::from_i32(0))
                .unwrap(),
            hole_arr
        );
        assert_eq!(
            heap.get_prop_key_invoker(&mut inv, hole_arr, PropKey::Str(k0))
                .unwrap(),
            hole_arr
        );
    }

    #[test]
    fn cyclic_value_to_string_guards_stack() {
        let mut heap = Heap::new();
        let err_oid = heap.alloc_object_with_proto(Some(heap.protos.error_proto));
        heap.get_object_mut(err_oid).is_error = true;
        let err_val = JsValue::from_obj_id(err_oid);
        let k_name = heap.well_known.name;
        let k_msg = heap.well_known.message;
        let err_name = JsValue::from_str_id(heap.well_known.error);
        heap.set_object_prop(err_oid, k_name, err_name);
        heap.set_object_prop(err_oid, k_msg, err_val);
        assert_eq!(heap.value_to_string(err_val), "Error: [object Error]");

        heap.set_object_prop(err_oid, k_name, err_val);
        heap.set_object_prop(err_oid, k_msg, JsValue::UNDEFINED);
        assert_eq!(heap.value_to_string(err_val), "[object Error]");

        let arr_id = heap.alloc_array(vec![JsValue::UNDEFINED]);
        let arr_val = JsValue::from_arr_id(arr_id);
        heap.get_array_mut(arr_id).elements[0] = arr_val;
        assert_eq!(heap.value_to_string(arr_val), "");
    }
}
