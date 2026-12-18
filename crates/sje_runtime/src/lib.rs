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
    ExoticObject, GeneratorResumeKind, GeneratorState, GeneratorStatus, IterKind,
    IteratorHelperState, Microtask, PromiseReaction, PromiseState, PromiseStatus,
};
pub use heap::{
    BuiltinPrototypes, FastArrayView, FastObjectView, Heap, JsArray, JsClosure, JsErrorObj,
    JsInvoker, JsMap, JsObject, JsSet, JsString, JsSymbol, NativeFn, NativeFnEntry, NoopInvoker,
    ObjectRareData, PrivateSlot, PropAttrs, PropKey, PropKind, UpvalueCell, UpvalueId,
    WellKnownStrings, WellKnownSymbols,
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
}
