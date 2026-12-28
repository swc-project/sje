//! Heap, hidden-class shapes, garbage collector, and ECMAScript built-ins for SJE.

pub mod annex_b;
pub mod arguments;
mod array_proto;
pub mod binary;
pub mod builtins;
pub mod builtins_ext;
pub mod decorators;
pub mod disposable;
pub mod error;
pub mod exotic;
mod for_in;
pub mod global_env;
pub mod heap;
pub mod json;
mod limits;
mod module_namespace;
pub mod ops;
pub mod promise_iter;
pub mod proxy_reflect;
pub mod regexp;
mod regexp_protocol;
#[rustfmt::skip]
mod regexp_unicode_tables;
pub mod shape;
mod shared_string;
mod string_proto;
pub mod temporal;
mod utf16_index;
pub mod weak;
pub mod wrapper;

pub use binary::{ArrayBufferState, DataViewState, TypedArrayKind, TypedArrayState};

pub use error::{JsError, JsResult};
pub use exotic::{
    AsyncGenRequest, BoundFunctionState, DynamicImport, ExoticObject, GeneratorResumeKind,
    GeneratorState, GeneratorStatus, IterKind, IteratorHelperState, IteratorRecord, Microtask,
    PromiseReaction, PromiseState, PromiseStatus,
};
pub use for_in::FOR_IN_DENSE_ARRAY;
pub use global_env::{GlobalDeclarationNames, GlobalLexical};
pub use heap::{
    BuiltinPrototypes, FastArrayView, FastObjectView, FnNameSlot, GeneratorKind, Heap, JsArray,
    JsClosure, JsErrorObj, JsInvoker, JsMap, JsObject, JsSet, JsString, JsSymbol, NativeCallSlots,
    NativeFn, NativeFnEntry, NativeRootFrame, NoopInvoker, ObjectRareData, PrivateSlot, PropAttrs,
    PropKey, PropKind, UpvalueCell, UpvalueId, WellKnownStrings, WellKnownSymbols,
};
pub use limits::{CancellationToken, ExecutionLimits, TerminationReason};
pub use module_namespace::{DeferredNamespace, ModuleBinding, ModuleNamespaceState};
pub use ops::{PrimitiveHint, from_usize_len};
pub use proxy_reflect::{MethodKind, ProxyState};
pub use regexp::{CompiledRegExp, RegExpFlags, RegExpMatch, RegExpState};
pub use shape::{IC_UNINITIALIZED, Shape, ShapeIc, ShapeTable};
pub use weak::{
    FinalizationCell, FinalizationRegistryState, WeakMapState, WeakRefState, WeakSetState,
};

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use sje_value::{JsValue, ObjId, StrId};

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
    fn random_sequences() {
        let mut first = Heap::new();
        let mut second = Heap::new();
        let a = std::array::from_fn::<_, 8, _>(|_| first.next_random());
        let b = std::array::from_fn::<_, 8, _>(|_| second.next_random());
        assert_ne!(a, b);
        assert!(a.windows(2).any(|pair| pair[0] != pair[1]));
        for value in a.into_iter().chain(b) {
            assert!(value.is_sign_positive() && value < 1.0);
        }
    }

    #[test]
    fn shape_transitions_and_inline_cache() {
        let mut heap = Heap::new();
        let kx = heap.intern("x");
        let ky = heap.intern("y");

        let o1 = heap.alloc_object();
        heap.set_object_prop(o1, kx, JsValue::from_i32(10));
        let shape_x = heap.get_object(o1).shape_id;
        heap.set_object_prop(o1, ky, JsValue::from_i32(20));
        let shape_xy = heap.get_object(o1).shape_id;
        assert_eq!(heap.shapes.lookup_transition(shape_x, ky), Some(shape_xy));
        assert_eq!(heap.shapes.lookup_transition(shape_x, kx), None);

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

        // Transition past the 8-key small-shape linear scan threshold and verify slot lookups.
        let wide = heap.alloc_object();
        let mut keys = Vec::new();
        for i in 0..12 {
            let k = heap.intern(&format!("k{i}"));
            keys.push(k);
            heap.set_object_prop(wide, k, JsValue::from_i32(i));
        }
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(
                heap.shapes.lookup_slot(heap.get_object(wide).shape_id, k),
                Some(i as u32)
            );
            assert_eq!(heap.get_object_prop(wide, k), JsValue::from_i32(i as i32));
        }

        // Branching transitions from a single shape spill inline transitions into the map
        // while keeping repeated transitions consistent across objects.
        let ka = heap.intern("branch_a");
        let kb = heap.intern("branch_b");
        let kc = heap.intern("branch_c");
        let kd = heap.intern("branch_d");
        let mut branch_shapes = Vec::new();
        for &k in &[ka, kb, kc, kd] {
            let obj = heap.alloc_object();
            heap.set_object_prop(obj, k, JsValue::from_i32(1));
            branch_shapes.push(heap.get_object(obj).shape_id);
        }
        for (&k, &expected_shape) in [ka, kb, kc, kd].iter().zip(branch_shapes.iter()) {
            assert_eq!(
                heap.shapes.lookup_transition(ShapeTable::EMPTY_SHAPE_ID, k),
                Some(expected_shape)
            );
            let obj = heap.alloc_object();
            heap.set_object_prop(obj, k, JsValue::from_i32(2));
            assert_eq!(heap.get_object(obj).shape_id, expected_shape);
            assert_eq!(heap.get_object_prop(obj, k), JsValue::from_i32(2));
        }

        // Error objects remain fast-shape until integrity/rare-data flags are set.
        let err_obj = heap.alloc_object();
        heap.get_object_mut(err_obj).is_error = true;
        assert!(heap.get_object(err_obj).is_fast_shape());

        // Fast-shape prototype set check must respect frozen/readonly ancestors and shadowing.
        let grand = heap.alloc_object();
        let kp = heap.intern("ro");
        heap.set_object_prop(grand, kp, JsValue::from_i32(1));
        heap.object_freeze(grand);
        assert!(!heap.get_object(grand).is_fast_shape());

        let child = heap.alloc_object_with_proto(Some(grand));
        assert!(heap.get_object(child).is_fast_shape());
        let mut ro_ic = ShapeIc::new();
        heap.set_property_ic(
            JsValue::from_obj_id(child),
            kp,
            JsValue::from_i32(9),
            &mut ro_ic,
        )
        .unwrap();
        assert!(!heap.has_own_object_prop(child, kp));
        assert_eq!(heap.get_object_prop(child, kp), JsValue::from_i32(1));

        // Intermediate prototype with a writable data property shadows the frozen ancestor.
        let mid = heap.alloc_object_with_proto(Some(grand));
        heap.create_data_property_str(
            &mut NoopInvoker,
            JsValue::from_obj_id(mid),
            kp,
            JsValue::from_i32(2),
        )
        .unwrap();
        let leaf = heap.alloc_object_with_proto(Some(mid));
        let mut leaf_ic = ShapeIc::new();
        heap.set_property_ic(
            JsValue::from_obj_id(leaf),
            kp,
            JsValue::from_i32(7),
            &mut leaf_ic,
        )
        .unwrap();
        assert!(heap.has_own_object_prop(leaf, kp));
        assert_eq!(heap.get_object_prop(leaf, kp), JsValue::from_i32(7));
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
        assert!(!heap.get_string(live_str).is_interned());
        assert!(!heap.get_string(dead_str).is_interned());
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
            name_slot: FnNameSlot::Builtin,
            length_slot: FnNameSlot::Builtin,
            arity: 0,
            prototype: None,
            prototype_value: None,
            prototype_writable: true,
            bound_this: None,
            is_arrow: false,
            is_constructor: true,
            is_class_constructor: false,
            has_prototype: true,
            generator: GeneratorKind::None,
            extra_props: None,
            home_object: None,
            proto_override: None,
            is_derived: false,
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
            let obj = heap.get_object_mut(holder);
            obj.attrs_mut().insert(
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
            obj.rare_mut()
                .private_fields
                .get_or_insert_default()
                .insert(1, PrivateSlot::Data(JsValue::from_str_id(priv_val)));
            obj.dict_mut_or_insert()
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

    fn call_array_join(heap: &mut Heap, elems: Vec<JsValue>, args: &[JsValue]) -> StrId {
        let arr = heap.alloc_array(elems);
        let key = heap.intern("join");
        let nid = *heap.array_methods.get(&key).expect("Array.prototype.join");
        let res = NoopInvoker
            .invoke(
                heap,
                JsValue::from_native_fn_id(nid),
                JsValue::from_arr_id(arr),
                args,
            )
            .expect("join succeeds");
        res.as_str_id().expect("join returns string")
    }

    fn call_string_split(
        heap: &mut Heap,
        this_val: JsValue,
        args: &[JsValue],
    ) -> JsResult<Vec<StrId>> {
        let key = heap.intern("split");
        let nid = *heap
            .string_methods
            .get(&key)
            .expect("String.prototype.split");
        let res = NoopInvoker.invoke(heap, JsValue::from_native_fn_id(nid), this_val, args)?;
        let aid = res.as_arr_id().expect("split returns array");
        Ok(heap
            .get_array(aid)
            .elements
            .iter()
            .map(|v| v.as_str_id().expect("split element is string"))
            .collect())
    }

    fn strs_of<'a>(heap: &'a Heap, ids: &[StrId]) -> Vec<&'a str> {
        ids.iter().map(|&id| heap.get_str(id)).collect()
    }

    #[test]
    fn array_push_intrinsic_tracking() {
        let mut heap = Heap::new();
        let push = heap.well_known.push;
        let proto = heap.protos.array_proto;
        assert!(heap.array_push_is_intrinsic());

        let extra = heap.intern("extra");
        heap.set_object_prop(proto, extra, JsValue::from_i32(1));
        assert!(heap.array_push_is_intrinsic());

        let original = heap.get_object_prop(proto, push);
        heap.set_object_prop(proto, push, JsValue::from_i32(2));
        assert!(!heap.array_push_is_intrinsic());

        heap.set_object_prop(proto, push, original);
        assert!(heap.array_push_is_intrinsic());

        heap.delete_object_prop(proto, push);
        assert!(!heap.array_push_is_intrinsic());
    }

    #[test]
    fn array_join_behavior() {
        let mut heap = Heap::new();

        let empty = call_array_join(&mut heap, vec![], &[]);
        assert_eq!(empty, heap.well_known.empty);

        let hello = heap.alloc_string("hello".to_owned());
        let dash = heap.alloc_string("—".to_owned());
        let single_str = call_array_join(
            &mut heap,
            vec![JsValue::from_str_id(hello)],
            &[JsValue::from_str_id(dash)],
        );
        assert_eq!(single_str, hello);
        assert!(heap.get_string(single_str).is_ascii());

        let single_null = call_array_join(&mut heap, vec![JsValue::NULL], &[]);
        assert_eq!(single_null, heap.well_known.empty);

        let single_empty = call_array_join(&mut heap, vec![JsValue::EMPTY], &[]);
        assert_eq!(single_empty, heap.well_known.empty);

        let single_bool = call_array_join(&mut heap, vec![JsValue::TRUE], &[]);
        assert_eq!(single_bool, heap.well_known.true_str);

        let single_int = call_array_join(&mut heap, vec![JsValue::from_i32(i32::MIN)], &[]);
        assert_eq!(heap.get_str(single_int), "-2147483648");
        assert!(heap.get_string(single_int).is_ascii());

        let ints = call_array_join(
            &mut heap,
            vec![
                JsValue::from_i32(0),
                JsValue::from_i32(-1),
                JsValue::from_i32(42),
                JsValue::from_i32(i32::MIN),
                JsValue::from_i32(i32::MAX),
            ],
            &[],
        );
        assert_eq!(heap.get_str(ints), "0,-1,42,-2147483648,2147483647");
        assert!(heap.get_string(ints).is_ascii());

        let with_holes = call_array_join(
            &mut heap,
            vec![
                JsValue::from_str_id(hello),
                JsValue::NULL,
                JsValue::UNDEFINED,
                JsValue::EMPTY,
                JsValue::FALSE,
                JsValue::from_f64(1.5),
            ],
            &[],
        );
        assert_eq!(heap.get_str(with_holes), "hello,,,,false,1.5");
        assert!(heap.get_string(with_holes).is_ascii());

        let empty_str = JsValue::from_str_id(heap.well_known.empty);
        let all_nullish_empty_sep = call_array_join(
            &mut heap,
            vec![JsValue::NULL, JsValue::UNDEFINED, JsValue::EMPTY],
            &[empty_str],
        );
        assert_eq!(all_nullish_empty_sep, heap.well_known.empty);

        let sep_pipe = heap.alloc_string(" | ".to_owned());
        let world = heap.alloc_string("world".to_owned());
        let custom_sep = call_array_join(
            &mut heap,
            vec![JsValue::from_str_id(hello), JsValue::from_str_id(world)],
            &[JsValue::from_str_id(sep_pipe)],
        );
        assert_eq!(heap.get_str(custom_sep), "hello | world");
        assert!(heap.get_string(custom_sep).is_ascii());

        let undef_sep = call_array_join(
            &mut heap,
            vec![JsValue::from_str_id(hello), JsValue::from_str_id(world)],
            &[JsValue::UNDEFINED],
        );
        assert_eq!(heap.get_str(undef_sep), "hello,world");

        let non_str_sep = call_array_join(
            &mut heap,
            vec![JsValue::from_i32(1), JsValue::from_i32(2)],
            &[JsValue::NULL],
        );
        assert_eq!(heap.get_str(non_str_sep), "1null2");

        let non_ascii_sep = call_array_join(
            &mut heap,
            vec![JsValue::from_str_id(hello), JsValue::from_str_id(world)],
            &[JsValue::from_str_id(dash)],
        );
        assert_eq!(heap.get_str(non_ascii_sep), "hello—world");
        assert!(!heap.get_string(non_ascii_sep).is_ascii());

        let cafe = heap.alloc_string("café".to_owned());
        let non_ascii_elem = call_array_join(
            &mut heap,
            vec![JsValue::from_str_id(hello), JsValue::from_str_id(cafe)],
            &[],
        );
        assert_eq!(heap.get_str(non_ascii_elem), "hello,café");
        assert!(!heap.get_string(non_ascii_elem).is_ascii());

        let all_empty_strs = call_array_join(
            &mut heap,
            vec![empty_str, empty_str, empty_str],
            &[empty_str],
        );
        assert_eq!(all_empty_strs, heap.well_known.empty);

        let all_empty_with_comma =
            call_array_join(&mut heap, vec![empty_str, empty_str, empty_str], &[]);
        assert_eq!(heap.get_str(all_empty_with_comma), ",,");
        assert!(heap.get_string(all_empty_with_comma).is_ascii());

        let str_empty_sep = call_array_join(
            &mut heap,
            vec![
                JsValue::from_str_id(hello),
                empty_str,
                JsValue::from_str_id(world),
            ],
            &[empty_str],
        );
        assert_eq!(heap.get_str(str_empty_sep), "helloworld");
        assert!(heap.get_string(str_empty_sep).is_ascii());

        let non_ascii_empty_sep = call_array_join(
            &mut heap,
            vec![JsValue::from_str_id(cafe), JsValue::from_str_id(world)],
            &[empty_str],
        );
        assert_eq!(heap.get_str(non_ascii_empty_sep), "caféworld");
        assert!(!heap.get_string(non_ascii_empty_sep).is_ascii());

        let multi_with_empty = call_array_join(
            &mut heap,
            vec![
                JsValue::from_str_id(hello),
                empty_str,
                JsValue::from_str_id(cafe),
            ],
            &[JsValue::from_str_id(dash)],
        );
        assert_eq!(heap.get_str(multi_with_empty), "hello——café");
        assert!(!heap.get_string(multi_with_empty).is_ascii());

        let mixed_empty_sep = call_array_join(
            &mut heap,
            vec![
                JsValue::from_str_id(hello),
                JsValue::from_i32(42),
                JsValue::NULL,
                JsValue::UNDEFINED,
                JsValue::TRUE,
            ],
            &[empty_str],
        );
        assert_eq!(heap.get_str(mixed_empty_sep), "hello42true");
        assert!(heap.get_string(mixed_empty_sep).is_ascii());
    }

    #[test]
    fn string_split_behavior() {
        let mut heap = Heap::new();
        let comma = JsValue::from_str_id(heap.alloc_string(",".to_owned()));
        let empty_str = JsValue::from_str_id(heap.well_known.empty);

        let short = JsValue::from_str_id(heap.alloc_string("a,b,,c,".to_owned()));
        let parts = call_string_split(&mut heap, short, &[comma]).unwrap();
        assert_eq!(strs_of(&heap, &parts), vec!["a", "b", "", "c", ""]);

        let long_text: String = (0..64)
            .map(|i| format!("token-{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let long_val = JsValue::from_str_id(heap.alloc_string(long_text));
        let long_parts = call_string_split(&mut heap, long_val, &[comma]).unwrap();
        assert_eq!(long_parts.len(), 64);
        assert_eq!(heap.get_str(long_parts[0]), "token-0");
        assert_eq!(heap.get_str(long_parts[63]), "token-63");
        assert!(heap.get_string(long_parts[0]).is_ascii());

        let limit_zero = call_string_split(&mut heap, short, &[comma, JsValue::ZERO]).unwrap();
        assert!(limit_zero.is_empty());

        let limit_one = call_string_split(&mut heap, short, &[comma, JsValue::ONE]).unwrap();
        assert_eq!(strs_of(&heap, &limit_one), vec!["a"]);

        let leading = JsValue::from_str_id(heap.alloc_string(",x,y".to_owned()));
        let limit_one_lead = call_string_split(&mut heap, leading, &[comma, JsValue::ONE]).unwrap();
        assert_eq!(strs_of(&heap, &limit_one_lead), vec![""]);

        let limit_partial =
            call_string_split(&mut heap, long_val, &[comma, JsValue::from_i32(3)]).unwrap();
        assert_eq!(
            strs_of(&heap, &limit_partial),
            vec!["token-0", "token-1", "token-2"]
        );

        let limit_large =
            call_string_split(&mut heap, short, &[comma, JsValue::from_i32(999)]).unwrap();
        assert_eq!(strs_of(&heap, &limit_large), vec!["a", "b", "", "c", ""]);

        let no_match_id = heap.alloc_string("no-delimiters-at-all-over-16-bytes".to_owned());
        let no_match =
            call_string_split(&mut heap, JsValue::from_str_id(no_match_id), &[comma]).unwrap();
        assert_eq!(no_match, vec![no_match_id]);

        let no_match_lim1 = call_string_split(
            &mut heap,
            JsValue::from_str_id(no_match_id),
            &[comma, JsValue::ONE],
        )
        .unwrap();
        assert_eq!(no_match_lim1, vec![no_match_id]);

        let undef_sep = call_string_split(&mut heap, short, &[JsValue::UNDEFINED]).unwrap();
        assert_eq!(strs_of(&heap, &undef_sep), vec!["a,b,,c,"]);

        let multi_hay = JsValue::from_str_id(heap.alloc_string("a::b::c".to_owned()));
        let multi_sep = JsValue::from_str_id(heap.alloc_string("::".to_owned()));
        let multi_parts = call_string_split(&mut heap, multi_hay, &[multi_sep]).unwrap();
        assert_eq!(strs_of(&heap, &multi_parts), vec!["a", "b", "c"]);

        let same_sep = call_string_split(&mut heap, multi_sep, &[multi_sep]).unwrap();
        assert_eq!(strs_of(&heap, &same_sep), vec!["", ""]);

        let same_sep_lim1 =
            call_string_split(&mut heap, multi_sep, &[multi_sep, JsValue::ONE]).unwrap();
        assert_eq!(strs_of(&heap, &same_sep_lim1), vec![""]);

        let empty_on_empty = call_string_split(&mut heap, empty_str, &[empty_str]).unwrap();
        assert!(empty_on_empty.is_empty());

        let abc = JsValue::from_str_id(heap.alloc_string("abc".to_owned()));
        let chars_all = call_string_split(&mut heap, abc, &[empty_str]).unwrap();
        assert_eq!(strs_of(&heap, &chars_all), vec!["a", "b", "c"]);

        let chars_lim =
            call_string_split(&mut heap, abc, &[empty_str, JsValue::from_i32(2)]).unwrap();
        assert_eq!(strs_of(&heap, &chars_lim), vec!["a", "b"]);

        let utf8_hay = JsValue::from_str_id(heap.alloc_string("café,world,über—end".to_owned()));
        let utf8_by_ascii = call_string_split(&mut heap, utf8_hay, &[comma]).unwrap();
        assert_eq!(
            strs_of(&heap, &utf8_by_ascii),
            vec!["café", "world", "über—end"]
        );
        assert!(!heap.get_string(utf8_by_ascii[0]).is_ascii());
        assert!(heap.get_string(utf8_by_ascii[1]).is_ascii());
        assert!(!heap.get_string(utf8_by_ascii[2]).is_ascii());

        let em_dash = JsValue::from_str_id(heap.alloc_string("—".to_owned()));
        let utf8_by_utf8 = call_string_split(&mut heap, utf8_hay, &[em_dash]).unwrap();
        assert_eq!(
            strs_of(&heap, &utf8_by_utf8),
            vec!["café,world,über", "end"]
        );
        assert!(!heap.get_string(utf8_by_utf8[0]).is_ascii());
        assert!(heap.get_string(utf8_by_utf8[1]).is_ascii());

        let utf8_sample = JsValue::from_str_id(heap.alloc_string("aé😀".to_owned()));
        let utf8_chars = call_string_split(&mut heap, utf8_sample, &[empty_str]).unwrap();
        assert_eq!(utf8_chars.len(), 4);
        assert_eq!(strs_of(&heap, &utf8_chars[..2]), vec!["a", "é"]);
        assert_eq!(heap.string_units(utf8_chars[2]), [0xd83d]);
        assert_eq!(heap.string_units(utf8_chars[3]), [0xde00]);

        assert!(call_string_split(&mut heap, JsValue::NULL, &[comma]).is_err());

        // String.prototype[Symbol.split] is not looked up for string separators.
        fn custom_splitter(
            heap: &mut Heap,
            _: &mut dyn JsInvoker,
            _: JsValue,
            _: &[JsValue],
        ) -> JsResult<JsValue> {
            let tag = heap.alloc_string("custom".to_owned());
            Ok(JsValue::from_arr_id(
                heap.alloc_array(vec![JsValue::from_str_id(tag)]),
            ))
        }
        let custom_fn = heap.register_native_fn("customSplit", 2, custom_splitter);
        let sym_split = heap.well_known_symbols.split;
        heap.set_object_symbol_prop(
            heap.protos.string_proto,
            sym_split,
            JsValue::from_native_fn_id(custom_fn),
        );
        let custom_res = call_string_split(&mut heap, short, &[comma]).unwrap();
        assert_eq!(strs_of(&heap, &custom_res), vec!["a", "b", "", "c", ""]);
        heap.delete_object_symbol_prop(heap.protos.string_proto, sym_split);

        let all_delims_id = heap.alloc_string(",".repeat(300));
        let allocs_before = heap.alloc_since_gc;
        let all_delims_parts = heap.split_string_by_ascii_byte(all_delims_id, b',', usize::MAX);
        assert_eq!(all_delims_parts.len(), 301);
        assert!(
            all_delims_parts
                .iter()
                .all(|v| v.as_str_id() == Some(heap.well_known.empty))
        );
        assert_eq!(heap.alloc_since_gc, allocs_before);

        let short_many: String = (0..320)
            .map(|i| format!("t{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let short_many_copied_bytes = short_many.len() - 319;
        let short_many_id = heap.alloc_string(short_many);
        let allocs_before = heap.alloc_since_gc;
        let short_many_parts = heap.split_string_by_ascii_byte(short_many_id, b',', usize::MAX);
        assert_eq!(short_many_parts.len(), 320);
        assert_eq!(heap.get_str(short_many_parts[0].as_str_id().unwrap()), "t0");
        assert_eq!(
            heap.get_str(short_many_parts[319].as_str_id().unwrap()),
            "t319"
        );
        assert!(
            heap.get_string(short_many_parts[319].as_str_id().unwrap())
                .is_ascii()
        );
        assert_eq!(
            heap.alloc_since_gc,
            allocs_before + 320 + short_many_copied_bytes / heap::GC_BYTES_PER_UNIT
        );

        let capped_parts = heap.split_string_by_ascii_byte(short_many_id, b',', 270);
        assert_eq!(capped_parts.len(), 270);
        assert_eq!(heap.get_str(capped_parts[269].as_str_id().unwrap()), "t269");

        let exact_batch_128 = heap.split_string_by_ascii_byte(short_many_id, b',', 128);
        assert_eq!(exact_batch_128.len(), 128);
        assert_eq!(
            heap.get_str(exact_batch_128[127].as_str_id().unwrap()),
            "t127"
        );

        let over_batch_129 = heap.split_string_by_ascii_byte(short_many_id, b',', 129);
        assert_eq!(over_batch_129.len(), 129);
        assert_eq!(
            heap.get_str(over_batch_129[128].as_str_id().unwrap()),
            "t128"
        );

        let exact_128_delims: String = (0..129)
            .map(|i| format!("b{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let exact_128_id = heap.alloc_string(exact_128_delims);
        let exact_128_all = heap.split_string_by_ascii_byte(exact_128_id, b',', usize::MAX);
        assert_eq!(exact_128_all.len(), 129);
        assert_eq!(heap.get_str(exact_128_all[0].as_str_id().unwrap()), "b0");
        assert_eq!(
            heap.get_str(exact_128_all[128].as_str_id().unwrap()),
            "b128"
        );

        let sparse_delims_id = heap.alloc_string(",x,,".repeat(70));
        let sparse_parts = heap.split_string_by_ascii_byte(sparse_delims_id, b',', 200);
        assert_eq!(sparse_parts.len(), 200);
        assert_eq!(sparse_parts[0].as_str_id(), Some(heap.well_known.empty));
        assert_eq!(heap.get_str(sparse_parts[1].as_str_id().unwrap()), "x");
        assert_eq!(sparse_parts[2].as_str_id(), Some(heap.well_known.empty));

        let no_match_small_lim = heap.split_string_by_ascii_byte(no_match_id, b',', 10);
        assert_eq!(no_match_small_lim, vec![JsValue::from_str_id(no_match_id)]);

        let _garbage = heap.alloc_string("temporary-for-gc".to_owned());
        heap.collect_garbage(&[JsValue::from_str_id(short_many_id), exact_128_all[128]]);
        assert_eq!(
            heap.get_str(exact_128_all[128].as_str_id().unwrap()),
            "b128"
        );
        let after_gc_parts = heap.split_string_by_ascii_byte(short_many_id, b',', usize::MAX);
        assert_eq!(after_gc_parts.len(), 320);
        assert_eq!(heap.get_str(after_gc_parts[0].as_str_id().unwrap()), "t0");
        assert_eq!(
            heap.get_str(after_gc_parts[319].as_str_id().unwrap()),
            "t319"
        );
    }

    fn set_weak_prop(heap: &mut Heap, obj: ObjId, name: &str) -> StrId {
        let key = heap.intern_weak(name);
        heap.set_object_prop(obj, key, JsValue::from_i32(1));
        key
    }

    #[test]
    fn weak_interned_keys_gc() {
        let mut heap = Heap::new();
        heap.collect_garbage(&[]);
        let base_shapes = heap.shapes.live_len();

        let dead = heap.alloc_object();
        let dead_key = set_weak_prop(&mut heap, dead, "weak-dead");
        heap.collect_garbage(&[]);
        assert!(heap.strings[dead_key.index()].is_none());
        assert_eq!(heap.shapes.live_len(), base_shapes);

        let live = heap.alloc_object();
        let live_key = set_weak_prop(&mut heap, live, "weak-live");
        heap.collect_garbage(&[JsValue::from_obj_id(live)]);
        assert_eq!(heap.get_str(live_key), "weak-live");
        assert_eq!(heap.intern_weak("weak-live"), live_key);
        assert_eq!(heap.get_object_prop(live, live_key), JsValue::from_i32(1));
        assert_eq!(heap.shapes.live_len(), base_shapes + 1);
    }

    #[test]
    fn weak_interned_key_pinning() {
        let mut heap = Heap::new();
        let obj = heap.alloc_object();
        let weak = set_weak_prop(&mut heap, obj, "weak-then-pinned");
        let pinned = heap.intern("weak-then-pinned");
        assert_eq!(pinned, weak);
        heap.collect_garbage(&[]);
        assert_eq!(heap.get_str(pinned), "weak-then-pinned");
        assert_eq!(heap.intern("weak-then-pinned"), pinned);

        let again = heap.alloc_object();
        heap.set_object_prop(again, pinned, JsValue::from_i32(2));
        assert_eq!(heap.get_object_prop(again, pinned), JsValue::from_i32(2));
    }

    #[test]
    fn weak_interned_shape_chain_gc() {
        let mut heap = Heap::new();
        heap.collect_garbage(&[]);
        let base_shapes = heap.shapes.live_len();
        let fixed = heap.intern("fixed-first");

        let parent = heap.alloc_object();
        heap.set_object_prop(parent, fixed, JsValue::from_i32(0));
        let child = heap.alloc_object();
        heap.set_object_prop(child, fixed, JsValue::from_i32(0));
        let weak = set_weak_prop(&mut heap, child, "weak-second");
        let both = [JsValue::from_obj_id(parent), JsValue::from_obj_id(child)];
        heap.collect_garbage(&both);
        assert_eq!(heap.get_object_prop(child, weak), JsValue::from_i32(1));
        assert_eq!(heap.shapes.live_len(), base_shapes + 2);

        heap.collect_garbage(&[JsValue::from_obj_id(parent)]);
        assert_eq!(heap.shapes.live_len(), base_shapes + 1);
        let rebuilt = set_weak_prop(&mut heap, parent, "weak-second");
        assert_eq!(heap.get_object_prop(parent, rebuilt), JsValue::from_i32(1));
        assert_eq!(heap.get_object_prop(parent, fixed), JsValue::from_i32(0));
    }

    #[test]
    fn weak_interned_keys_stay_while_unswept() {
        let mut heap = Heap::new();
        heap.collect_garbage(&[]);
        let base_shapes = heap.shapes.live_len();
        let obj = heap.alloc_object();
        let key = set_weak_prop(&mut heap, obj, "weak-nested");
        heap.set_weak_intern_sweep(false);
        heap.collect_garbage(&[]);
        assert_eq!(heap.get_str(key), "weak-nested");
        assert_eq!(heap.shapes.live_len(), base_shapes + 1);

        heap.set_weak_intern_sweep(true);
        heap.collect_garbage(&[]);
        assert!(heap.strings[key.index()].is_none());
        assert_eq!(heap.shapes.live_len(), base_shapes);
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
        assert!(!heap.get_string(a).is_interned());
        assert!(!heap.get_string(b).is_interned());
        assert!(heap.get_string(interned).is_interned());
        assert!(heap.strings_eq(a, b));
        assert!(heap.strings_eq(a, interned));
        assert!(!heap.strings_eq(a, heap.well_known.empty));

        let key_from_dyn = heap.to_property_key(JsValue::from_str_id(a));
        assert_eq!(key_from_dyn, interned);

        let fresh_dyn = heap.alloc_string("freshKey".to_string());
        let promoted = heap.to_property_key(JsValue::from_str_id(fresh_dyn));
        assert_eq!(promoted, fresh_dyn);
        assert!(heap.get_string(promoted).is_interned());
        assert_eq!(heap.intern("freshKey"), promoted);

        let num_key = heap.to_property_key(JsValue::from_i32(-7));
        assert_eq!(num_key, heap.intern("-7"));

        heap.collect_garbage(&[JsValue::from_str_id(a)]);
        let reused = heap.alloc_string("reused".to_string());
        assert_eq!(reused, b);
        assert_eq!(heap.get_str(a), "item42");
        assert_eq!(heap.get_str(interned), "item42");
        assert_eq!(heap.get_str(promoted), "freshKey");

        let sym_desc = heap.alloc_string("symDesc".to_string());
        let sym = heap.alloc_symbol(Some(sym_desc));
        heap.collect_garbage(&[]);
        let _ = heap.alloc_string("overwrite".to_string());
        assert_eq!(
            heap.get_str(heap.get_symbol(sym).description.unwrap()),
            "symDesc"
        );
    }

    #[test]
    fn heap_allocation_budget() {
        let mut heap = Heap::with_limits(ExecutionLimits {
            heap_bytes: Some(size_of::<JsObject>() + 64),
            ..Default::default()
        });
        assert!(heap.alloc_array_buffer(64, None, false).is_ok());
        assert_eq!(heap.termination_reason(), None);
        heap.collect_garbage(&[]);
        assert!(heap.alloc_array_buffer(1, None, false).is_err());
        assert_eq!(
            heap.termination_reason(),
            Some(TerminationReason::HeapBytes)
        );

        let mut heap = Heap::with_limits(ExecutionLimits {
            heap_bytes: Some(1024),
            ..Default::default()
        });
        let id = heap.alloc_array(Vec::new());
        assert!(heap.resize_array_elements(id, 4096).is_err());
        assert!(heap.get_array(id).elements.is_empty());
    }

    #[test]
    fn gc_allocation_size_accounting() {
        let mut heap = Heap::new();

        let before = heap.alloc_since_gc;
        let _small = heap.alloc_string("small".to_owned());
        assert_eq!(heap.alloc_since_gc - before, 1);

        let before = heap.alloc_since_gc;
        let _large_str = heap.alloc_string("a".repeat(1024 * 1024));
        assert!(heap.alloc_since_gc - before > 1);

        let before = heap.alloc_since_gc;
        let _large_buf = heap.alloc_array_buffer(1024 * 1024, None, false).unwrap();
        assert!(heap.alloc_since_gc - before > 1);

        let before = heap.alloc_since_gc;
        let _large_arr = heap.alloc_array(vec![JsValue::from_i32(0); 1024]);
        assert!(heap.alloc_since_gc - before > 1);

        let large_split_id =
            heap.alloc_string(format!("{},{}", "a".repeat(8192), "b".repeat(8192)));
        let before = heap.alloc_since_gc;
        let parts = heap.split_string_by_ascii_byte(large_split_id, b',', usize::MAX);
        assert_eq!(parts.len(), 2);
        assert!(heap.alloc_since_gc - before > 2);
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
        assert!(heap.get_string(sid).is_ascii());
        assert!(!heap.get_string(sid).is_interned());

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(utf8),
            JsValue::from_i32(i32::MIN),
        );
        assert_eq!(heap.get_str(sid), "café-2147483648");
        assert!(!heap.get_string(sid).is_ascii());

        let sid = add_str(
            &mut heap,
            JsValue::from_i32(-123),
            JsValue::from_str_id(prefix),
        );
        assert_eq!(heap.get_str(sid), "-123item");
        assert!(heap.get_string(sid).is_ascii());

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
        assert!(!heap.get_string(sid).is_ascii());

        let sid = add_str(
            &mut heap,
            JsValue::from_str_id(prefix),
            JsValue::from_str_id(prefix),
        );
        assert_eq!(heap.get_str(sid), "itemitem");
        assert!(heap.get_string(sid).is_ascii());

        let sid = add_str(&mut heap, JsValue::from_str_id(empty), JsValue::from_i32(0));
        assert_eq!(heap.get_str(sid), "0");
        assert!(heap.get_string(sid).is_ascii());

        let sid = add_str(&mut heap, JsValue::from_i32(7), JsValue::from_str_id(utf8));
        assert_eq!(heap.get_str(sid), "7café");
        assert!(!heap.get_string(sid).is_ascii());

        let sym = JsValue::from_sym_id(heap.alloc_symbol(Some(prefix)));
        let sym_err = heap.add_checked(&mut NoopInvoker, JsValue::from_str_id(prefix), sym);
        assert!(sym_err.is_err());

        struct ValueOfInvoker;
        impl JsInvoker for ValueOfInvoker {
            fn invoke(
                &mut self,
                _heap: &mut Heap,
                _callee: JsValue,
                _this_val: JsValue,
                _args: &[JsValue],
            ) -> JsResult<JsValue> {
                Ok(JsValue::from_i32(99))
            }
        }
        let obj = heap.alloc_object();
        let k_vo = heap.well_known.value_of;
        let vo_fn =
            JsValue::from_native_fn_id(
                heap.register_native_fn("valueOf", 0, |_, _, _, _| Ok(JsValue::from_i32(99))),
            );
        heap.set_object_prop(obj, k_vo, vo_fn);
        let obj_res = heap
            .add_checked(
                &mut ValueOfInvoker,
                JsValue::from_str_id(prefix),
                JsValue::from_obj_id(obj),
            )
            .unwrap()
            .as_str_id()
            .unwrap();
        assert_eq!(heap.get_str(obj_res), "item99");

        heap.globals_version = u64::MAX;
        heap.set_global("wrap_test", JsValue::from_i32(1));
        assert_eq!(heap.globals_version, 1);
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

    #[test]
    fn object_slot_pool_inline_spill_and_capacity() {
        let mut heap = Heap::new();
        let keys: Vec<StrId> = ["p0", "p1", "p2", "p3", "p4", "p5"]
            .into_iter()
            .map(|k| heap.intern(k))
            .collect();

        // 0..=4 properties stay in the fixed-address inline block without rare data.
        let obj = heap.alloc_object();
        let initial_ptr = heap.fast_objects[obj.index()].slots;
        assert!(heap.get_object(obj).is_inline_slots());
        assert!(heap.get_object(obj).rare().is_none());
        assert_eq!(heap.get_object(obj).slots().len(), 0);
        assert_eq!(initial_ptr, heap.get_object(obj).slots_ptr_u64());

        for (i, &k) in keys[..4].iter().enumerate() {
            heap.define_fast_shape_prop(obj, k, JsValue::from_i32(i as i32 * 10));
            assert!(heap.get_object(obj).is_inline_slots());
            assert!(heap.get_object(obj).rare().is_none());
            assert_eq!(heap.fast_objects[obj.index()].slots, initial_ptr);
            assert_eq!(
                heap.fast_objects[obj.index()].shape_id,
                heap.get_object(obj).shape_id
            );
            assert_eq!(heap.fast_objects[obj.index()].flags, 0);
        }

        // 5th property spills to `rare.overflow_slots`, recycles the inline block, and updates FastObjectView.
        let (_, _, free_before_spill) = heap.slot_pool_stats();
        heap.define_fast_shape_prop(obj, keys[4], JsValue::from_i32(40));
        let (_, _, free_after_spill) = heap.slot_pool_stats();
        assert!(!heap.get_object(obj).is_inline_slots());
        assert_eq!(free_after_spill, free_before_spill + 1);
        assert_ne!(heap.fast_objects[obj.index()].slots, initial_ptr);
        assert_eq!(
            heap.fast_objects[obj.index()].slots,
            heap.get_object(obj).slots_ptr_u64()
        );
        assert_eq!(heap.fast_objects[obj.index()].flags, 0);

        heap.set_object_prop(obj, keys[5], JsValue::from_i32(50));
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(
                heap.get_object_prop(obj, k),
                JsValue::from_i32(i as i32 * 10)
            );
        }
        assert_eq!(
            heap.fast_objects[obj.index()].slots,
            heap.get_object(obj).slots_ptr_u64()
        );

        // Pre-sized capacity <= 4 uses the inline pool; > 4 allocates overflow directly.
        let small = heap.alloc_object_with_capacity(4);
        assert!(heap.get_object(small).is_inline_slots());
        let large = heap.alloc_object_with_capacity(6);
        assert!(!heap.get_object(large).is_inline_slots());
        for (i, &k) in keys.iter().enumerate() {
            heap.define_fast_shape_prop(large, k, JsValue::from_i32(100 + i as i32));
        }
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(
                heap.get_object_prop(large, k),
                JsValue::from_i32(100 + i as i32)
            );
        }
        assert_eq!(
            heap.fast_objects[large.index()].slots,
            heap.get_object(large).slots_ptr_u64()
        );
    }

    #[test]
    fn object_slot_pool_pointer_stability_across_growth() {
        let mut heap = Heap::new();
        let kx = heap.intern("x");
        let ky = heap.intern("y");

        let anchor = heap.alloc_object();
        heap.set_object_prop(anchor, kx, JsValue::from_i32(11));
        heap.set_object_prop(anchor, ky, JsValue::from_i32(22));
        let saved_ptr = heap.fast_objects[anchor.index()].slots;
        let initial_objects_cap = heap.objects_capacity();

        // Allocate > 2 chunks worth of objects to grow both `Heap::objects` and `slot_pool.chunks`.
        let mut created = Vec::with_capacity(2500);
        for i in 0..2500 {
            let oid = heap.alloc_object();
            heap.define_fast_shape_prop(oid, kx, JsValue::from_i32(i));
            heap.define_fast_shape_prop(oid, ky, JsValue::from_i32(i * 2));
            created.push(oid);
        }
        let (chunks, _, _) = heap.slot_pool_stats();
        assert!(chunks >= 3);
        assert!(heap.objects_capacity() > initial_objects_cap);
        assert_eq!(heap.fast_objects[anchor.index()].slots, saved_ptr);

        // Mutating `anchor` via `set_object_prop` writes through the exact same fixed-address block.
        heap.set_object_prop(anchor, kx, JsValue::from_i32(99));
        // SAFETY: `saved_ptr` points into a fixed-address chunk owned by `heap` that stays live.
        unsafe {
            assert_eq!(*saved_ptr, JsValue::from_i32(99).raw_bits());
            assert_eq!(*saved_ptr.add(1), JsValue::from_i32(22).raw_bits());
        }
        assert_eq!(
            heap.get_object_prop(created[2499], ky),
            JsValue::from_i32(4998)
        );
    }

    #[test]
    fn gc_threshold_scales_with_live_heap() {
        let mut heap = Heap::new();
        heap.collect_garbage(&[]);
        assert_eq!(heap.gc_threshold, 100_000);

        let live: Vec<JsValue> = (0..300_000)
            .map(|_| JsValue::from_obj_id(heap.alloc_object()))
            .collect();
        let holder = JsValue::from_arr_id(heap.alloc_array(live));
        heap.collect_garbage(&[holder]);
        assert!(heap.gc_threshold >= 300_000);

        heap.collect_garbage(&[]);
        assert_eq!(heap.gc_threshold, 100_000);

        heap.set_gc_threshold(8);
        heap.collect_garbage(&[]);
        assert_eq!(heap.gc_threshold, 8);
    }

    #[test]
    fn container_growth_counts_toward_gc_trigger() {
        let mut heap = Heap::new();
        let before = heap.alloc_since_gc;
        for _ in 0..100 {
            heap.charge_map_entry();
        }
        assert!(heap.alloc_since_gc > before);

        let before = heap.alloc_since_gc;
        for _ in 0..1000 {
            heap.charge_array_growth(1).unwrap();
        }
        assert!(heap.alloc_since_gc > before);
    }

    #[test]
    fn object_slot_pool_delete_and_gc_recycling() {
        let mut heap = Heap::new();
        let keys: Vec<StrId> = ["a", "b", "c", "d", "e"]
            .into_iter()
            .map(|k| heap.intern(k))
            .collect();

        // Property deletion converts to dictionary mode, recycles the inline block, and marks view slow.
        let dict_obj = heap.alloc_object();
        heap.set_object_prop(dict_obj, keys[0], JsValue::from_i32(1));
        heap.set_object_prop(dict_obj, keys[1], JsValue::from_i32(2));
        let (_, _, free_before_del) = heap.slot_pool_stats();
        assert!(heap.delete_object_prop(dict_obj, keys[0]));
        let (_, _, free_after_del) = heap.slot_pool_stats();
        assert!(!heap.get_object(dict_obj).is_inline_slots());
        assert_eq!(free_after_del, free_before_del + 1);
        assert_ne!(heap.fast_objects[dict_obj.index()].flags, 0);
        assert_eq!(heap.get_object_prop(dict_obj, keys[0]), JsValue::UNDEFINED);
        assert_eq!(
            heap.get_object_prop(dict_obj, keys[1]),
            JsValue::from_i32(2)
        );

        // GC must trace heap refs in both inline-block and spilled-Vec objects.
        let inline_holder = heap.alloc_object();
        let inline_str = heap.alloc_string("gc-inline-slot-live".to_string());
        heap.set_object_prop(inline_holder, keys[0], JsValue::from_str_id(inline_str));

        let spilled_holder = heap.alloc_object();
        let spilled_str = heap.alloc_string("gc-spilled-slot-live".to_string());
        for (i, &k) in keys[..4].iter().enumerate() {
            heap.set_object_prop(spilled_holder, k, JsValue::from_i32(i as i32));
        }
        heap.set_object_prop(spilled_holder, keys[4], JsValue::from_str_id(spilled_str));
        assert!(!heap.get_object(spilled_holder).is_inline_slots());

        // Allocate dead inline objects and confirm GC sweeps and recycles their blocks.
        let mut dead_ptrs = Vec::new();
        for i in 0..32 {
            let dead = heap.alloc_object();
            heap.set_object_prop(dead, keys[0], JsValue::from_i32(1000 + i));
            heap.set_object_prop(dead, keys[1], JsValue::from_i32(2000 + i));
            dead_ptrs.push(heap.fast_objects[dead.index()].slots);
        }
        let (_, next_before_gc, free_before_gc) = heap.slot_pool_stats();

        heap.collect_garbage(&[
            JsValue::from_obj_id(dict_obj),
            JsValue::from_obj_id(inline_holder),
            JsValue::from_obj_id(spilled_holder),
        ]);
        let (_, next_after_gc, free_after_gc) = heap.slot_pool_stats();
        assert_eq!(next_after_gc, next_before_gc);
        assert!(free_after_gc >= free_before_gc + 32);

        // Reallocating 32 objects reuses recycled blocks without advancing `next_block`
        // and does not expose stale slot data from collected objects.
        let mut reused_objs = Vec::with_capacity(32);
        for i in 0..32 {
            let reused = heap.alloc_object();
            assert!(heap.get_object(reused).is_inline_slots());
            assert_eq!(heap.get_object(reused).slots().len(), 0);
            assert!(dead_ptrs.contains(&heap.fast_objects[reused.index()].slots));
            assert_eq!(heap.get_object_prop(reused, keys[0]), JsValue::UNDEFINED);
            assert_eq!(heap.get_object_prop(reused, keys[1]), JsValue::UNDEFINED);
            heap.define_fast_shape_prop(reused, keys[0], JsValue::from_i32(3000 + i));
            assert_eq!(
                heap.get_object_prop(reused, keys[0]),
                JsValue::from_i32(3000 + i)
            );
            reused_objs.push(reused);
        }
        let (_, next_after_reuse, _) = heap.slot_pool_stats();
        assert_eq!(next_after_reuse, next_after_gc);

        // Once the free list drains, bump allocation resumes cleanly across chunk boundaries.
        let extra = heap.alloc_object();
        assert!(heap.get_object(extra).is_inline_slots());
        heap.define_fast_shape_prop(extra, keys[0], JsValue::from_i32(42));
        assert_eq!(heap.get_object_prop(extra, keys[0]), JsValue::from_i32(42));

        assert_eq!(heap.get_str(inline_str), "gc-inline-slot-live");
        assert_eq!(heap.get_str(spilled_str), "gc-spilled-slot-live");
    }

    #[test]
    fn object_slot_pool_fast_shape_multichunk_and_lockstep_growth() {
        let mut heap = Heap::new();
        let k0 = heap.intern("x");
        let k1 = heap.intern("y");
        let k2 = heap.intern("z");
        let k3 = heap.intern("w");
        let k4 = heap.intern("v");
        let shape2 = heap.resolve_shape_chain(&[k0, k1]).unwrap();
        let shape3 = heap.resolve_shape_chain(&[k0, k1, k2]).unwrap();
        let proto = heap.protos.object_proto;

        // Allocate > 2048 objects across multiple pool chunks and slab growths via all fast paths.
        let mut ids = Vec::with_capacity(2600);
        let mut saw_grew = false;
        for i in 0..2600i32 {
            let at_cap = heap.fast_objects.len() == heap.fast_objects.capacity();
            let id = if at_cap || i % 4 == 0 {
                let (oid, grew) = heap.alloc_object_with_shape_inline_fixed_no_limits(
                    Some(proto),
                    shape2,
                    [JsValue::from_i32(i), JsValue::from_i32(i + 1)],
                );
                assert_eq!(grew, at_cap);
                saw_grew |= grew;
                oid
            } else if i % 4 == 1 {
                heap.alloc_object_with_shape_inline(
                    Some(proto),
                    shape3,
                    &[
                        JsValue::from_i32(i),
                        JsValue::from_i32(i + 1),
                        JsValue::from_i32(i + 2),
                    ],
                )
            } else if i % 4 == 2 {
                heap.alloc_object_inline_lit(
                    [k0, k1, k2],
                    [
                        JsValue::from_i32(i),
                        JsValue::from_i32(i + 1),
                        JsValue::from_i32(i + 2),
                    ],
                )
            } else {
                let oid = heap.alloc_object_with_capacity(4);
                heap.define_fast_shape_prop(oid, k0, JsValue::from_i32(i));
                heap.define_fast_shape_prop(oid, k1, JsValue::from_i32(i + 1));
                oid
            };
            assert_eq!(heap.objects_len(), heap.fast_objects.len());
            assert_eq!(
                heap.fast_objects[id.index()].slots,
                heap.get_object(id).slots_ptr_u64()
            );
            assert_eq!(
                heap.fast_objects[id.index()].shape_id,
                heap.get_object(id).shape_id
            );
            ids.push(id);
        }

        let (chunks, _, _) = heap.slot_pool_stats();
        assert!(chunks >= 3);
        assert!(saw_grew);
        assert_eq!(heap.objects_len(), heap.fast_objects.len());

        // Verify values survive across chunk boundaries and inline-to-overflow spill.
        for (idx, &id) in ids.iter().enumerate() {
            let i = idx as i32;
            assert_eq!(heap.get_object_prop(id, k0), JsValue::from_i32(i));
            assert_eq!(heap.get_object_prop(id, k1), JsValue::from_i32(i + 1));
        }

        let spilled = ids[1024];
        heap.define_fast_shape_prop(spilled, k2, JsValue::from_i32(10));
        heap.define_fast_shape_prop(spilled, k3, JsValue::from_i32(20));
        heap.define_fast_shape_prop(spilled, k4, JsValue::from_i32(30));
        assert!(!heap.get_object(spilled).is_inline_slots());
        assert_eq!(heap.get_object_prop(spilled, k4), JsValue::from_i32(30));

        // Collect all except `spilled`, then allocate again across free-list drain into bump.
        heap.collect_garbage(&[JsValue::from_obj_id(spilled)]);
        let (_, next_after_gc, free_after_gc) = heap.slot_pool_stats();
        assert!(free_after_gc >= 2500);

        for i in 0..(free_after_gc as i32 + 128) {
            let (oid, _) = heap.alloc_object_with_shape_inline_fixed_no_limits(
                Some(proto),
                shape2,
                [JsValue::from_i32(i * 3), JsValue::from_i32(i * 5)],
            );
            assert_eq!(heap.objects_len(), heap.fast_objects.len());
            assert_eq!(heap.get_object_prop(oid, k0), JsValue::from_i32(i * 3));
            assert_eq!(heap.get_object_prop(oid, k1), JsValue::from_i32(i * 5));
        }
        let (_, next_after_drain, free_after_drain) = heap.slot_pool_stats();
        assert_eq!(free_after_drain, 0);
        assert_eq!(next_after_drain, next_after_gc + 128);
        assert_eq!(heap.get_object_prop(spilled, k4), JsValue::from_i32(30));
    }

    #[test]
    fn global_builtin_functions_on_global_object() {
        let mut heap = Heap::new();
        builtins::install_builtins(&mut heap);

        let parse_int = heap.intern("parseInt");
        let parse_int_val = heap.get_global(parse_int).unwrap();
        assert!(parse_int_val.is_native_fn());
        assert_eq!(
            heap.get_object_prop(heap.global_obj, parse_int),
            parse_int_val
        );

        let is_nan = heap.intern("isNaN");
        let is_nan_val = heap.get_global(is_nan).unwrap();
        assert!(is_nan_val.is_native_fn());
        assert_eq!(heap.get_object_prop(heap.global_obj, is_nan), is_nan_val);

        let suppressed_error = heap.intern("SuppressedError");
        let suppressed_error_val = heap.get_global(suppressed_error).unwrap();
        assert!(heap.is_callable_val(suppressed_error_val));
        assert_eq!(
            heap.get_object_prop(heap.global_obj, suppressed_error),
            suppressed_error_val
        );
    }

    fn regexp_matches(pattern: &str, flags: &str, input: &str) -> bool {
        CompiledRegExp::compile(pattern, flags)
            .unwrap()
            .exec_at(input, 0)
            .is_some()
    }

    fn regexp_match_end(pattern: &str, flags: &str, input: &str) -> usize {
        let m = CompiledRegExp::compile(pattern, flags)
            .unwrap()
            .exec_at(input, 0)
            .unwrap();
        m.captures[0].unwrap().1
    }

    fn regexp_match_span(pattern: &str, input: &str) -> Option<(usize, usize)> {
        let m = CompiledRegExp::compile(pattern, "")
            .unwrap()
            .exec_at(input, 0)?;
        m.captures[0]
    }

    fn regexp_rejects(pattern: &str, flags: &str) -> bool {
        CompiledRegExp::compile(pattern, flags).is_err()
    }

    #[test]
    fn regexp_ignore_case_canonicalize() {
        assert!(regexp_matches("b", "i", "B"));
        assert!(regexp_matches("\u{e9}", "i", "\u{c9}"));
        assert!(regexp_matches("[\u{430}-\u{44f}]", "i", "\u{416}"));

        assert!(!regexp_matches("k", "i", "\u{212A}"));
        assert!(!regexp_matches("[a-z]", "i", "\u{212A}"));
        assert!(regexp_matches("k", "iu", "\u{212A}"));

        assert!(!regexp_matches("s", "i", "\u{17F}"));
        assert!(regexp_matches("s", "iu", "\u{17F}"));

        assert!(regexp_matches("\u{3c3}", "i", "\u{3c2}"));
        assert!(regexp_matches("\u{3a3}", "i", "\u{3c2}"));
        assert!(regexp_matches("[\u{3b1}-\u{3c9}]", "i", "\u{3a3}"));
        assert!(regexp_matches("(\u{3c3})\\1", "i", "\u{3c3}\u{3c2}"));
        assert!(regexp_matches("\u{b5}", "i", "\u{3bc}"));

        assert!(!regexp_matches("\u{df}", "i", "\u{1E9E}"));
        assert!(regexp_matches("\u{df}", "iu", "\u{1E9E}"));

        assert!(regexp_matches("\\w", "iu", "\u{212A}"));
        assert!(!regexp_matches("\\W", "iu", "\u{212A}"));
        assert!(!regexp_matches("\\w", "i", "\u{212A}"));
        assert!(regexp_matches("\\W", "i", "\u{212A}"));
        assert!(regexp_matches("\\b", "iu", "\u{17F}"));
        assert!(!regexp_matches("\\b", "i", "\u{17F}"));
    }

    #[test]
    fn regexp_long_input_step_budget() {
        let long = "a".repeat(3_000_000);
        assert_eq!(regexp_match_end("\\w+", "", &long), 3_000_000);
        assert!(regexp_matches("^a*$", "", &long));
        assert!(regexp_matches("^[\\s\\S]*$", "", &long));
        assert_eq!(
            regexp_match_end("[^x]*x", "", &(long.clone() + "x")),
            3_000_001
        );

        let pairs = "ab".repeat(300_000);
        assert_eq!(regexp_match_end("(?:a|b)*", "", &pairs), 600_000);
        assert!(regexp_matches("^(?:a|b)*$", "", &pairs));

        assert!(!regexp_matches("^(a+)+$", "", &("a".repeat(30) + "b")));
        assert!(!regexp_matches("(a+)+b", "", &"a".repeat(30)));
    }

    #[test]
    fn regexp_nested_quantifier_backtracking() {
        assert_eq!(regexp_match_span("(a+)+b|a", &"a".repeat(18)), Some((0, 1)));
        assert_eq!(regexp_match_span("(a+)+b|a", &"a".repeat(20)), Some((0, 1)));

        let input = "lorem ipsum dolor sit amet";
        assert_eq!(
            regexp_match_span("^(\\w+\\s?)*!$|\\w+$", input),
            Some((22, 26))
        );

        let input = "?lorem ipsum dolor sit amet?!";
        assert_eq!(regexp_match_span("(\\w+\\s?)*!", input), Some((28, 29)));

        let input = "the quick brown fox jumps over dog!! warn";
        assert_eq!(
            regexp_match_span("(\\w+\\s?)*(error|warn)", input),
            Some((37, 41))
        );

        let input = "users/abcdefghijklmn#f?x=1";
        assert_eq!(
            regexp_match_span("(\\w+\\/?)*\\?x=1", input),
            Some((21, 26))
        );

        assert_eq!(regexp_match_span("(a+)+b", &"a".repeat(40)), None);
    }

    #[test]
    fn regexp_unicode_property_escapes() {
        assert!(regexp_matches(r"^\p{Script=Greek}$", "u", "α"));
        assert!(!regexp_matches(r"^\p{sc=Grek}$", "u", "a"));

        assert!(regexp_matches(r"^\p{scx=Deva}$", "u", "\u{0964}"));
        assert!(!regexp_matches(r"^\p{sc=Deva}$", "u", "\u{0964}"));

        assert!(regexp_matches(r"^\p{L}$", "u", "\u{10400}"));
        let matched = regexp_matches(r"^\p{General_Category=Decimal_Number}$", "u", "٣");
        assert!(matched);
        assert!(!regexp_matches(r"^\p{Lu}$", "u", "a"));

        assert!(regexp_matches(r"^\P{ASCII}$", "u", "é"));
        assert!(!regexp_matches(r"^[\P{Any}]$", "u", "a"));

        assert!(regexp_matches(r"^\p{space}$", "u", "\u{3000}"));
        assert!(regexp_matches(r"^\p{Emoji_Presentation}$", "u", "⌚"));

        assert!(regexp_matches(r"^\p{Lu}$", "iu", "a"));
        assert!(regexp_matches(r"^\p{ASCII}$", "iv", "\u{017F}"));
        assert!(!regexp_matches(r"^\P{ASCII}$", "iv", "\u{212A}"));

        assert!(!regexp_matches(r"^\p{ASCII}$", "iu", "\u{0131}"));
        assert!(regexp_matches(r"^\P{ASCII}$", "iv", "\u{0131}"));

        assert!(regexp_matches(r"^\p{L}$", "", "p{L}"));
    }

    #[test]
    fn regexp_unicode_property_escape_errors() {
        assert!(regexp_rejects(r"\p{Foo}", "u"));

        assert!(regexp_rejects(r"\p{ascii}", "u"));

        assert!(regexp_rejects(r"\p{Script=Foo}", "u"));

        assert!(regexp_rejects(r"\p{Block=Basic_Latin}", "u"));

        assert!(regexp_rejects(r"\p{Greek}", "u"));

        assert!(regexp_rejects(r"\p{ASCII=Y}", "u"));

        assert!(regexp_rejects(r"\p{RGI_Emoji}", "u"));

        assert!(regexp_rejects(r"\P{RGI_Emoji}", "v"));
    }

    #[test]
    fn regexp_unicode_properties_of_strings() {
        assert_eq!(regexp_match_end(r"\p{RGI_Emoji}", "v", "👨‍👩‍👧x"), 8);

        let end = regexp_match_end(r"\p{Emoji_Keycap_Sequence}", "v", "#\u{FE0F}\u{20E3}");
        assert_eq!(end, 3);

        assert!(regexp_matches(r"^\p{RGI_Emoji_Flag_Sequence}$", "v", "🇯🇵"));
        assert!(!regexp_matches(r"^\p{RGI_Emoji_Flag_Sequence}$", "v", "🇯"));

        assert!(regexp_matches(r"^\p{RGI_Emoji}+$", "v", &"😀".repeat(400)));

        assert!(regexp_matches(r"(?<=^[\q{ab|b}]+)c", "v", "abbc"));

        let matched = regexp_matches(r"^[\p{Emoji_Keycap_Sequence}a]$", "v", "#\u{FE0F}\u{20E3}");
        assert!(matched);
    }

    #[test]
    fn regexp_unicode_sets_class_expressions() {
        assert!(regexp_matches(r"^[\q{abc|d}]$", "v", "abc"));
        assert!(!regexp_matches(r"^[\q{abc|d}]$", "v", "ab"));

        assert_eq!(regexp_match_end(r"[\q{a|ab|abc}]", "v", "abcd"), 3);

        assert!(regexp_matches(r"^[\q{}]$", "v", ""));

        assert!(regexp_matches(r"^[[a-z]--[aeiou]]$", "v", "b"));
        assert!(!regexp_matches(r"^[[a-z]--[aeiou]]$", "v", "e"));

        assert!(regexp_matches(r"^[\w&&\d]$", "v", "5"));
        assert!(!regexp_matches(r"^[\w&&\d]$", "v", "x"));

        assert!(regexp_matches(r"^[\q{ab|c}--\q{ab}]$", "v", "c"));
        assert!(!regexp_matches(r"^[\q{ab|c}--\q{ab}]$", "v", "ab"));

        assert!(regexp_matches(r"^[^[^a]]$", "v", "a"));

        assert!(!regexp_matches(r"^[\q{sk}--\q{ſK}]$", "iv", "sk"));

        assert!(regexp_matches(r"^[\q{sk}]$", "iv", "ſK"));

        assert!(regexp_matches(r"^[\q{ſ}]$", "iv", "s"));

        assert!(regexp_matches(r"^[\q{ſ}&&\p{ASCII}]$", "iv", "s"));

        assert!(!regexp_matches(r"^[\q{ſ}]$", "v", "s"));
    }

    #[test]
    fn regexp_unicode_sets_class_errors() {
        assert!(regexp_rejects(r"[^\q{ab}]", "v"));

        assert!(regexp_rejects(r"[^\p{RGI_Emoji}]", "v"));

        assert!(regexp_rejects(r"[a&&b--c]", "v"));

        assert!(regexp_rejects(r"[a-z&&b]", "v"));

        assert!(regexp_rejects(r"[a&&&b]", "v"));

        assert!(regexp_rejects(r"[(]", "v"));

        assert!(regexp_rejects(r"[a!!b]", "v"));
    }

    #[test]
    fn regexp_class_ranges_with_class_escapes() {
        assert_eq!(regexp_match_end(r"[--\d]+", "", "-0-"), 3);

        assert_eq!(regexp_match_end(r"[%-\d]+", "", "%1-"), 3);

        assert_eq!(regexp_match_end(r"[\d-%]+", "", "1%-"), 3);

        assert!(regexp_rejects(r"[\d-a]", "u"));

        assert!(regexp_rejects(r"[a-\d]", "u"));
    }

    #[test]
    fn regexp_unicode_mode_backreferences() {
        assert!(regexp_rejects(r"\2", "u"));

        assert!(regexp_rejects(r"(a)\2", "v"));

        assert!(regexp_matches(r"^(a)\1$", "u", "aa"));

        assert!(regexp_matches(r"^\1(a)$", "u", "a"));

        assert!(regexp_matches(r"^\2$", "", "\u{2}"));
    }

    #[test]
    fn regexp_duplicate_named_groups() {
        assert!(regexp_rejects(r"(?<x>a)(?<x>b)", ""));

        assert!(regexp_rejects(r"((?<x>a)|(?<x>b))(?<x>c)", ""));

        assert!(regexp_rejects(r"(?<x>(?<x>a)|b)|c", ""));

        assert!(regexp_matches(r"^(?<x>a)|(?<x>b)$", "", "b"));

        assert!(regexp_matches(r"^(?:(?<x>a)|(?<x>b))|(?<x>c)$", "", "c"));
    }

    #[test]
    fn regexp_original_builtins_survive_gc() {
        let mut heap = Heap::new();
        let k_ctor = heap.well_known.constructor;
        heap.set_object_prop(heap.protos.regexp_proto, k_ctor, JsValue::UNDEFINED);
        heap.set_global("RegExp", JsValue::UNDEFINED);
        heap.collect_garbage(&[]);
        assert!(!heap.regexp_species_is_pristine());
        assert!(heap.regexp_pristine_constructor().is_some());
    }

    #[test]
    fn unpaired_string_storage() {
        let mut heap = Heap::new();
        let high = heap.alloc_utf16(&[0xd83d]);
        let low = heap.alloc_utf16(&[0xde00]);
        assert!(!heap.strings_eq(high, low));

        heap.collect_garbage(&[JsValue::from_str_id(high)]);
        assert_eq!(heap.unpaired_units(high), Some(&[0xd83d][..]));
        assert_eq!(heap.unpaired_units(low), None);
    }

    #[test]
    fn regexp_cached_non_ascii_execution_and_gc() {
        fn match_index(heap: &mut Heap, val: JsValue) -> usize {
            let aid = val.as_arr_id().unwrap();
            let extra = heap.get_array(aid).extra_props.unwrap();
            let k_index = heap.intern("index");
            heap.to_number(heap.get_object_prop(extra, k_index)) as usize
        }

        fn exec_indices(
            heap: &mut Heap,
            pattern: &str,
            flags: &str,
            input: StrId,
            initial_last_index: Option<i32>,
        ) -> (Vec<usize>, f64) {
            let re_oid = heap.alloc_regexp(pattern, flags).unwrap();
            let k_last = heap.intern("lastIndex");
            if let Some(li) = initial_last_index {
                heap.set_object_prop(re_oid, k_last, JsValue::from_i32(li));
            }
            let re_val = JsValue::from_obj_id(re_oid);
            let input_val = JsValue::from_str_id(input);
            let mut indices = Vec::new();
            loop {
                let res =
                    regexp::regexp_exec(heap, &mut NoopInvoker, re_val, &[input_val]).unwrap();
                if res.is_null() {
                    break;
                }
                indices.push(match_index(heap, res));
            }
            let final_last = heap.to_number(heap.get_object_prop(re_oid, k_last));
            (indices, final_last)
        }

        let mut heap = Heap::new();
        builtins::install_builtins(&mut heap);

        let repeated = format!("é{}", "ab".repeat(1000));
        let input_sid = heap.alloc_string(repeated);
        let expected_b: Vec<usize> = (0..1000).map(|i| 2 + 2 * i).collect();

        let (indices, final_last) = exec_indices(&mut heap, "b", "g", input_sid, None);
        assert_eq!(indices.len(), 1000);
        assert_eq!(indices, expected_b);
        assert_eq!(final_last, 0.0);

        let (indices, final_last) = exec_indices(&mut heap, "b", "gu", input_sid, None);
        assert_eq!(indices.len(), 1000);
        assert_eq!(indices, expected_b);
        assert_eq!(final_last, 0.0);

        let (indices, final_last) = exec_indices(&mut heap, "b", "gy", input_sid, Some(2));
        assert_eq!(indices, vec![2]);
        assert_eq!(final_last, 0.0);

        let (indices, final_last) = exec_indices(&mut heap, "ab", "gy", input_sid, Some(1));
        let expected_ab: Vec<usize> = (0..1000).map(|i| 1 + 2 * i).collect();
        assert_eq!(indices.len(), 1000);
        assert_eq!(indices, expected_ab);
        assert_eq!(final_last, 0.0);

        let astral_sid = heap.alloc_string(format!("😀{}", "ab".repeat(100)));
        let (indices, final_last) = exec_indices(&mut heap, "b", "gu", astral_sid, None);
        let expected_astral: Vec<usize> = (0..100).map(|i| 3 + 2 * i).collect();
        assert_eq!(indices, expected_astral);
        assert_eq!(final_last, 0.0);

        let input_val = JsValue::from_str_id(input_sid);
        let re_rep = JsValue::from_obj_id(heap.alloc_regexp("b", "gu").unwrap());
        let repl_c = JsValue::from_str_id(heap.alloc_string("c".to_owned()));
        let replaced =
            regexp::regexp_sym_replace(&mut heap, &mut NoopInvoker, re_rep, &[input_val, repl_c])
                .unwrap();
        assert_eq!(
            heap.get_str(replaced.as_str_id().unwrap()),
            format!("é{}", "ac".repeat(1000))
        );

        let re_match = JsValue::from_obj_id(heap.alloc_regexp("b", "gu").unwrap());
        let matched =
            regexp::regexp_sym_match(&mut heap, &mut NoopInvoker, re_match, &[input_val]).unwrap();
        assert_eq!(
            heap.get_array(matched.as_arr_id().unwrap()).elements.len(),
            1000
        );

        let re_match_all = JsValue::from_obj_id(heap.alloc_regexp("b", "gu").unwrap());
        let iter_val =
            regexp::regexp_sym_match_all(&mut heap, &mut NoopInvoker, re_match_all, &[input_val])
                .unwrap();
        let iter_oid = iter_val.as_obj_id().unwrap();
        let mut match_all_len = 0;
        while !regexp_protocol::step_iterator(&mut heap, &mut NoopInvoker, iter_oid)
            .unwrap()
            .1
        {
            match_all_len += 1;
        }
        assert_eq!(match_all_len, 1000);

        let re_split = JsValue::from_obj_id(heap.alloc_regexp("b", "u").unwrap());
        let split_val =
            regexp::regexp_sym_split(&mut heap, &mut NoopInvoker, re_split, &[input_val]).unwrap();
        let split_arr = heap.get_array(split_val.as_arr_id().unwrap());
        assert_eq!(split_arr.elements.len(), 1001);
        assert_eq!(
            heap.get_str(split_arr.elements[0].as_str_id().unwrap()),
            "éa"
        );
        assert_eq!(
            heap.get_str(split_arr.elements[1].as_str_id().unwrap()),
            "a"
        );
        assert_eq!(
            heap.get_str(split_arr.elements[1000].as_str_id().unwrap()),
            ""
        );

        // Reading `lastIndex` can execute user code and trigger GC before the match borrows input.
        struct GcValueOfInvoker {
            collections: usize,
        }
        impl JsInvoker for GcValueOfInvoker {
            fn invoke(
                &mut self,
                heap: &mut Heap,
                _callee: JsValue,
                _this_val: JsValue,
                _args: &[JsValue],
            ) -> JsResult<JsValue> {
                for i in 0..8 {
                    let _ = heap.alloc_string(format!("étemp{i}"));
                    if heap.alloc_since_gc >= heap.gc_threshold {
                        heap.collect_garbage(&[]);
                        self.collections += 1;
                    }
                }
                Ok(JsValue::from_i32(2))
            }
        }
        let mut gc_heap = Heap::new();
        builtins::install_builtins(&mut gc_heap);
        gc_heap.set_gc_threshold(1);
        let gc_input = gc_heap.alloc_string(format!("é{}", "ab".repeat(10)));
        let gc_re = gc_heap.alloc_regexp("b", "g").unwrap();
        let li_obj = gc_heap.alloc_object();
        let k_vo = gc_heap.well_known.value_of;
        let vo_fn =
            JsValue::from_native_fn_id(
                gc_heap.register_native_fn("valueOf", 0, |_, _, _, _| Ok(JsValue::from_i32(2))),
            );
        gc_heap.set_object_prop(li_obj, k_vo, vo_fn);
        let k_last = gc_heap.intern("lastIndex");
        gc_heap.set_object_prop(gc_re, k_last, JsValue::from_obj_id(li_obj));
        let mut invoker = GcValueOfInvoker { collections: 0 };
        let res = regexp::regexp_exec(
            &mut gc_heap,
            &mut invoker,
            JsValue::from_obj_id(gc_re),
            &[JsValue::from_str_id(gc_input)],
        )
        .unwrap();
        assert!(invoker.collections > 0);
        assert_eq!(match_index(&mut gc_heap, res), 2);

        // Sweeping a cached non-ASCII string invalidates the cache before its StrId slot is reused.
        let mut reuse_heap = Heap::new();
        builtins::install_builtins(&mut reuse_heap);
        let re_g = reuse_heap.alloc_regexp("b", "g").unwrap();
        let re_gu = reuse_heap.alloc_regexp("b", "gu").unwrap();
        let s1 = reuse_heap.alloc_string("😀b".to_owned());
        let r1_g = regexp::regexp_exec(
            &mut reuse_heap,
            &mut NoopInvoker,
            JsValue::from_obj_id(re_g),
            &[JsValue::from_str_id(s1)],
        )
        .unwrap();
        assert_eq!(match_index(&mut reuse_heap, r1_g), 2);
        let r1_gu = regexp::regexp_exec(
            &mut reuse_heap,
            &mut NoopInvoker,
            JsValue::from_obj_id(re_gu),
            &[JsValue::from_str_id(s1)],
        )
        .unwrap();
        assert_eq!(match_index(&mut reuse_heap, r1_gu), 2);

        // The legacy static properties of `RegExp` keep the input of the last
        // match alive, so match another string before the collection.
        let re_plain = reuse_heap.alloc_regexp("b", "").unwrap();
        let other = reuse_heap.alloc_string("b".to_owned());
        regexp::regexp_exec(
            &mut reuse_heap,
            &mut NoopInvoker,
            JsValue::from_obj_id(re_plain),
            &[JsValue::from_str_id(other)],
        )
        .unwrap();
        let k_last = reuse_heap.intern("lastIndex");
        reuse_heap.set_object_prop(re_g, k_last, JsValue::from_i32(0));
        reuse_heap.set_object_prop(re_gu, k_last, JsValue::from_i32(0));
        let roots = [JsValue::from_obj_id(re_g), JsValue::from_obj_id(re_gu)];
        reuse_heap.collect_garbage(&roots);
        let mut s2 = None;
        for _ in 0..64 {
            let cand = reuse_heap.alloc_string("😀xxxxb".to_owned());
            if cand == s1 {
                s2 = Some(cand);
                break;
            }
        }
        let s2 = s2.expect("expected StrId slot reuse after GC");
        let r2_g = regexp::regexp_exec(
            &mut reuse_heap,
            &mut NoopInvoker,
            JsValue::from_obj_id(re_g),
            &[JsValue::from_str_id(s2)],
        )
        .unwrap();
        assert_eq!(match_index(&mut reuse_heap, r2_g), 6);
        let r2_gu = regexp::regexp_exec(
            &mut reuse_heap,
            &mut NoopInvoker,
            JsValue::from_obj_id(re_gu),
            &[JsValue::from_str_id(s2)],
        )
        .unwrap();
        assert_eq!(match_index(&mut reuse_heap, r2_gu), 6);
    }

    #[test]
    fn string_arena_gc_compaction_and_edge_cases() {
        fn call_str_method(
            heap: &mut Heap,
            method: &str,
            this_val: JsValue,
            args: &[JsValue],
        ) -> JsResult<JsValue> {
            let key = heap.intern(method);
            let nid = *heap.string_methods.get(&key).expect("string method");
            let func = heap.native_fn(nid).func;
            let mut invoker = NoopInvoker;
            func(heap, &mut invoker, this_val, args)
        }

        fn call_str_method_id(
            heap: &mut Heap,
            method: &str,
            this_id: StrId,
            args: &[JsValue],
        ) -> StrId {
            call_str_method(heap, method, JsValue::from_str_id(this_id), args)
                .unwrap()
                .as_str_id()
                .unwrap()
        }

        fn add_str_id(heap: &mut Heap, lhs: JsValue, rhs: JsValue) -> StrId {
            let mut invoker = NoopInvoker;
            heap.add_checked(&mut invoker, lhs, rhs)
                .unwrap()
                .as_str_id()
                .unwrap()
        }

        fn call_index_of(heap: &mut Heap, hay: JsValue, args: &[JsValue]) -> JsValue {
            call_str_method(heap, "indexOf", hay, args).unwrap()
        }

        fn call_join_ids(heap: &mut Heap, parts: &[StrId], sep: JsValue) -> StrId {
            let vals = parts.iter().map(|&id| JsValue::from_str_id(id)).collect();
            call_array_join(heap, vals, &[sep])
        }

        fn call_split_id(heap: &mut Heap, src: StrId, sep: JsValue) -> Vec<StrId> {
            call_string_split(heap, JsValue::from_str_id(src), &[sep]).unwrap()
        }

        // Verify `copy_short_nonoverlapping` across every length from 0 to 64.
        let src: Vec<u8> = (0u8..64).map(|i| b'a' + (i % 26)).collect();
        for len in 0..=64 {
            let mut dst = vec![0xFFu8; len + 4];
            unsafe {
                heap::copy_short_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), len);
            }
            assert_eq!(&dst[..len], &src[..len]);
            assert_eq!(&dst[len..], &[0xFFu8; 4]);
        }

        // Multi-chunk arena allocation, full reclamation, and sparse compaction.
        let mut heap = Heap::new();
        let prefix = heap.intern("token-");
        let mut survivors = Vec::new();
        for i in 0..20_000i32 {
            let sid = add_str_id(
                &mut heap,
                JsValue::from_str_id(prefix),
                JsValue::from_i32(i),
            );
            if i == 0 || i == 7_000 || i == 14_000 || i == 19_999 {
                survivors.push((i, JsValue::from_str_id(sid)));
            }
        }
        assert!(heap.string_arena_active_chunks() >= 3);

        let roots: Vec<JsValue> = survivors.iter().map(|&(_, v)| v).collect();
        heap.collect_garbage(&roots);
        assert!(heap.string_arena_active_chunks() <= 2);
        for &(i, v) in &survivors {
            let sid = v.as_str_id().unwrap();
            assert_eq!(heap.get_str(sid), format!("token-{i}"));
            assert!(heap.get_string(sid).is_ascii());
        }

        // Dropping all arena roots resets or frees all chunks down to the current one.
        heap.collect_garbage(&[]);
        assert!(heap.string_arena_active_chunks() <= 1);

        // A promoted arena string survives GC while a root uses it.
        let dyn_arena = heap.alloc_str("arena-promoted-key");
        let promoted = heap.intern_str_id(dyn_arena);
        assert_eq!(promoted, dyn_arena);
        assert!(heap.get_string(promoted).is_interned());
        heap.collect_garbage(&[JsValue::from_str_id(promoted)]);
        assert_eq!(heap.get_str(promoted), "arena-promoted-key");

        // Promoting every string across multiple chunks must reclaim empty chunks on GC.
        for i in 0..16_000usize {
            let sid = heap.alloc_str(&format!("promoted-key-{i}"));
            let interned = heap.intern_str_id(sid);
            assert_eq!(interned, sid);
        }
        assert!(heap.string_arena_active_chunks() >= 3);
        heap.collect_garbage(&[]);
        assert!(heap.string_arena_active_chunks() <= 1);

        // Long (> 256 byte) concat, case conversion, split (mixed arena + owned), and join.
        let long_a = "a".repeat(300);
        let long_prefix = heap.alloc_string(long_a.clone());
        let long_val = JsValue::from_str_id(long_prefix);

        let long_concat = add_str_id(&mut heap, long_val, JsValue::from_i32(-42));
        assert_eq!(heap.get_str(long_concat), format!("{long_a}-42"));
        assert!(heap.get_string(long_concat).is_ascii());

        let long_i32_concat = add_str_id(&mut heap, JsValue::from_i32(i32::MIN), long_val);
        assert_eq!(
            heap.get_str(long_i32_concat),
            format!("-2147483648{long_a}")
        );

        let short_mixed = heap.alloc_str("HeLLo-123");
        let short_up = call_str_method_id(&mut heap, "toUpperCase", short_mixed, &[]);
        assert_eq!(heap.get_str(short_up), "HELLO-123");

        let short_lo = call_str_method_id(&mut heap, "toLowerCase", short_up, &[]);
        assert_eq!(heap.get_str(short_lo), "hello-123");

        let long_up = call_str_method_id(&mut heap, "toUpperCase", long_prefix, &[]);
        assert_eq!(heap.get_str(long_up), "A".repeat(300));

        let long_lo = call_str_method_id(&mut heap, "toLowerCase", long_up, &[]);
        assert_eq!(heap.get_str(long_lo), long_a);

        let long_x = "x".repeat(300);
        let mixed_src = heap.alloc_string(format!("short,{long_x},tail"));
        let comma = JsValue::from_str_id(heap.intern(","));
        let mixed_parts = call_split_id(&mut heap, mixed_src, comma);
        assert_eq!(mixed_parts.len(), 3);
        assert_eq!(heap.get_str(mixed_parts[0]), "short");
        assert_eq!(heap.get_str(mixed_parts[1]), long_x);
        assert_eq!(heap.get_str(mixed_parts[2]), "tail");

        let joined_long = call_join_ids(&mut heap, &mixed_parts, comma);
        assert_eq!(heap.get_str(joined_long), format!("short,{long_x},tail"));

        // `indexOf` fast path (`argc == 1`) and `fromIndex` / non-ASCII edge cases.
        let hay = JsValue::from_str_id(heap.alloc_str("token-0,token-1,token-2"));
        let needle_hit = JsValue::from_str_id(heap.alloc_str("token-2"));
        let needle_miss = JsValue::from_str_id(heap.alloc_str("token-9"));
        let empty = JsValue::from_str_id(heap.well_known.empty);

        let res = call_index_of(&mut heap, hay, &[needle_hit]);
        assert_eq!(res, JsValue::from_i32(16));

        let res = call_index_of(&mut heap, hay, &[needle_miss]);
        assert_eq!(res, JsValue::from_i32(-1));

        let res = call_index_of(&mut heap, hay, &[empty]);
        assert_eq!(res, JsValue::from_i32(0));

        let res = call_index_of(&mut heap, hay, &[empty, JsValue::from_i32(999)]);
        assert_eq!(res, JsValue::from_i32(23));

        let res = call_index_of(&mut heap, hay, &[needle_hit, JsValue::from_i32(-10)]);
        assert_eq!(res, JsValue::from_i32(16));

        let utf8_hay = JsValue::from_str_id(heap.alloc_str("café-token"));
        let utf8_needle = JsValue::from_str_id(heap.alloc_str("token"));
        let res = call_index_of(&mut heap, utf8_hay, &[utf8_needle]);
        assert_eq!(res, JsValue::from_i32(5));
    }

    #[test]
    fn string_concat_i32_unpaired() {
        let mut heap = Heap::new();
        let high = heap.alloc_utf16(&[0xd83d]);
        let right = heap.alloc_concat_str_i32(high, -1).unwrap();
        assert_eq!(heap.string_units(right), [0xd83d, 45, 49]);

        let right_fast = heap.alloc_concat_str_i32_no_limits(high, -1).unwrap();
        assert!(heap.strings_eq(right, right_fast));

        let left = heap.alloc_concat_i32_str(-1, high).unwrap();
        assert_eq!(heap.string_units(left), [45, 49, 0xd83d]);

        let left_fast = heap.alloc_concat_i32_str_no_limits(-1, high).unwrap();
        assert!(heap.strings_eq(left, left_fast));
    }

    #[test]
    fn string_concat_i32_arena_boundaries() {
        fn assert_concat_both(heap: &mut Heap, s_id: StrId, expected_str: &str, n: i32) {
            let expected_ascii = expected_str.is_ascii();

            let before = heap.alloc_since_gc;
            let right = heap.alloc_concat_str_i32(s_id, n).unwrap();
            let right_delta = heap.alloc_since_gc - before;
            assert_eq!(heap.get_str(right), format!("{expected_str}{n}"));
            assert_eq!(heap.get_string(right).is_ascii(), expected_ascii);

            let before_nl = heap.alloc_since_gc;
            let right_nl = heap.alloc_concat_str_i32_no_limits(s_id, n).unwrap();
            assert_eq!(heap.alloc_since_gc - before_nl, right_delta);
            assert_eq!(heap.get_str(right_nl), format!("{expected_str}{n}"));
            assert_eq!(heap.get_string(right_nl).is_ascii(), expected_ascii);

            let before = heap.alloc_since_gc;
            let left = heap.alloc_concat_i32_str(n, s_id).unwrap();
            let left_delta = heap.alloc_since_gc - before;
            assert_eq!(heap.get_str(left), format!("{n}{expected_str}"));
            assert_eq!(heap.get_string(left).is_ascii(), expected_ascii);

            let before_nl = heap.alloc_since_gc;
            let left_nl = heap.alloc_concat_i32_str_no_limits(n, s_id).unwrap();
            assert_eq!(heap.alloc_since_gc - before_nl, left_delta);
            assert_eq!(heap.get_str(left_nl), format!("{n}{expected_str}"));
            assert_eq!(heap.get_string(left_nl).is_ascii(), expected_ascii);
        }

        // Fresh heap starts with `cur_rem == 0`, so the first concat hits the slow
        // path to allocate chunk 0 and subsequent concats take the fused fast path.
        let mut heap = Heap::new();
        let prefix = heap.intern("item-");
        assert_concat_both(&mut heap, prefix, "item-", 0);
        assert_concat_both(&mut heap, prefix, "item-", 9);
        assert_concat_both(&mut heap, prefix, "item-", 10);
        assert_concat_both(&mut heap, prefix, "item-", 99);
        assert_concat_both(&mut heap, prefix, "item-", 100);
        assert_concat_both(&mut heap, prefix, "item-", 999);
        assert_concat_both(&mut heap, prefix, "item-", 1_000);
        assert_concat_both(&mut heap, prefix, "item-", 9_999);
        assert_concat_both(&mut heap, prefix, "item-", 10_000);
        assert_concat_both(&mut heap, prefix, "item-", -1);
        assert_concat_both(&mut heap, prefix, "item-", -10);
        assert_concat_both(&mut heap, prefix, "item-", i32::MAX);
        assert_concat_both(&mut heap, prefix, "item-", i32::MIN);

        // Empty and non-ASCII strings through both fast and slow paths.
        let empty = heap.well_known.empty;
        assert_concat_both(&mut heap, empty, "", 0);
        assert_concat_both(&mut heap, empty, "", 42);
        assert_concat_both(&mut heap, empty, "", i32::MIN);

        let non_ascii = heap.alloc_str("café-");
        assert_concat_both(&mut heap, non_ascii, "café-", 7);
        assert_concat_both(&mut heap, non_ascii, "café-", 1_234);
        assert_concat_both(&mut heap, non_ascii, "café-", i32::MIN);

        fn assert_boundary_len(heap: &mut Heap, len: usize) {
            let text = "p".repeat(len);
            let sid = heap.alloc_string(text.clone());
            assert_concat_both(heap, sid, &text, 0);
            assert_concat_both(heap, sid, &text, 9_999);
            assert_concat_both(heap, sid, &text, i32::MAX);
            assert_concat_both(heap, sid, &text, i32::MIN);
        }

        // Boundary lengths around `STRING_ARENA_MAX_LEN - 11` (245) and
        // `STRING_ARENA_MAX_LEN` (256), transitioning between fused arena fast path,
        // slow arena path, and owned `Vec` fallback.
        assert_boundary_len(&mut heap, heap::STRING_ARENA_MAX_LEN - 12);
        assert_boundary_len(&mut heap, heap::STRING_ARENA_MAX_LEN - 11);
        assert_boundary_len(&mut heap, heap::STRING_ARENA_MAX_LEN - 10);
        assert_boundary_len(&mut heap, heap::STRING_ARENA_MAX_LEN - 1);
        assert_boundary_len(&mut heap, heap::STRING_ARENA_MAX_LEN);
        assert_boundary_len(&mut heap, heap::STRING_ARENA_MAX_LEN + 1);

        // Sweep across multiple 64 KiB arena chunk boundaries with varying lengths
        // so `cur_rem` crosses `< a_len + 11` and rolls into fresh chunks cleanly.
        let mut rooted = Vec::new();
        let long_arena_prefix_text = "k".repeat(200);
        let long_arena_prefix = heap.alloc_string(long_arena_prefix_text.clone());
        for i in 0..800i32 {
            let n = if i % 7 == 0 {
                i32::MIN
            } else if i % 5 == 0 {
                -i
            } else {
                i * 17
            };
            let s1 = heap.alloc_concat_str_i32(long_arena_prefix, n).unwrap();
            let s2 = heap.alloc_concat_i32_str(n, prefix).unwrap();
            assert_eq!(heap.get_str(s1), format!("{long_arena_prefix_text}{n}"));
            assert_eq!(heap.get_str(s2), format!("{n}item-"));
            if i % 50 == 0 {
                rooted.push((s1, format!("{long_arena_prefix_text}{n}")));
                rooted.push((s2, format!("{n}item-")));
            }
        }
        assert!(heap.string_arena_active_chunks() >= 3);

        let roots: Vec<JsValue> = rooted
            .iter()
            .map(|&(sid, _)| JsValue::from_str_id(sid))
            .collect();
        heap.collect_garbage(&roots);
        for &(sid, ref expected) in &rooted {
            assert_eq!(heap.get_str(sid), expected);
        }
        heap.collect_garbage(&[]);
        assert!(heap.string_arena_active_chunks() <= 1);
    }

    #[test]
    fn string_append_shares_buffers() {
        let mut heap = Heap::new();
        let piece = JsValue::from_str_id(heap.alloc_str("b"));
        let mut s = JsValue::from_str_id(heap.alloc_str(&"a".repeat(300)));
        for _ in 0..1000 {
            s = heap.add_str_fast(s, piece).unwrap();
        }
        let expected = format!("{}{}", "a".repeat(300), "b".repeat(1000));
        assert_eq!(heap.get_str(s.as_str_id().unwrap()), expected);
        assert!(heap.shared_string_buffers() <= 8);

        heap.collect_garbage(&[s]);
        assert_eq!(heap.shared_string_buffers(), 1);
        assert_eq!(heap.get_str(s.as_str_id().unwrap()), expected);

        heap.collect_garbage(&[]);
        assert_eq!(heap.shared_string_buffers(), 0);
    }

    #[test]
    fn utf16_index_lookups() {
        let mut heap = Heap::new();
        let text = format!("é{}😀{}", "a".repeat(500), "한".repeat(500));
        let units: Vec<u16> = text.encode_utf16().collect();
        let sid = heap.alloc_string(text);
        assert_eq!(heap.string_utf16_len(sid), units.len());
        assert_eq!(heap.string_code_unit_at(sid, 128), Some(units[128]));
        assert_eq!(heap.string_code_unit_at(sid, 501), Some(units[501]));
        assert_eq!(heap.string_code_unit_at(sid, 502), Some(units[502]));
        assert_eq!(heap.string_code_unit_at(sid, units.len()), None);
        assert_eq!(heap.string_utf16_to_byte(sid, 501), (502, false));
        assert_eq!(heap.string_utf16_to_byte(sid, 502), (502, true));
        assert_eq!(heap.string_utf16_to_byte(sid, 503), (506, false));
        assert_eq!(
            heap.string_utf16_to_byte(sid, units.len() + 9),
            (heap.get_string(sid).len(), false)
        );
        assert_eq!(heap.string_byte_to_utf16(sid, 506), 503);
        assert_eq!(
            heap.string_byte_to_utf16(sid, heap.get_string(sid).len()),
            units.len()
        );
    }

    #[test]
    fn utf16_index_cache_replacement() {
        let mut heap = Heap::new();
        let ids: Vec<_> = (0..12)
            .map(|i| heap.alloc_string(format!("é{}", "a".repeat(400 + i))))
            .collect();
        for (i, &sid) in ids.iter().enumerate() {
            assert_eq!(heap.string_utf16_len(sid), 401 + i);
        }
        assert_eq!(heap.string_utf16_len(ids[0]), 401);

        let first = heap.alloc_string(format!("é{}", "a".repeat(400)));
        assert_eq!(heap.string_utf16_len(first), 401);
        heap.collect_garbage(&[]);
        let second = heap.alloc_string(format!("éé{}", "a".repeat(398)));
        assert_eq!(heap.string_utf16_len(second), 400);
    }
}
