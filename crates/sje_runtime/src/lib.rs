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
    AsyncGenRequest, ExoticObject, GeneratorResumeKind, GeneratorState, GeneratorStatus, IterKind,
    IteratorHelperState, Microtask, PromiseReaction, PromiseState, PromiseStatus,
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
    use sje_value::JsValue;

    use super::*;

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
        let wm = heap.alloc_exotic_object(
            Some(heap.protos.weak_map_proto),
            ExoticObject::WeakMap(Box::default()),
        );
        if let Some(ExoticObject::WeakMap(m)) = heap.get_object_mut(wm).exotic_mut() {
            m.entries
                .insert(target_val.raw_bits(), JsValue::from_i32(42));
        }

        // Collect with only `wr` and `wm` rooted (not `target`): both must drop `target`.
        heap.collect_garbage(&[JsValue::from_obj_id(wr), JsValue::from_obj_id(wm)]);
        match heap.get_object(wr).exotic() {
            Some(ExoticObject::WeakRef(r)) => assert!(r.target.is_none()),
            _ => panic!("expected WeakRef"),
        }
        match heap.get_object(wm).exotic() {
            Some(ExoticObject::WeakMap(m)) => assert!(m.entries.is_empty()),
            _ => panic!("expected WeakMap"),
        }
    }
}
