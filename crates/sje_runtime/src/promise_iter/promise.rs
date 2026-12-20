//! `Promise` constructor, `Promise.prototype` methods, and the `Promise` combinators.

use sje_value::{JsValue, ObjId};

use super::{error_to_js_value, install_method};
use crate::{
    error::{JsError, JsResult},
    exotic::{ExoticObject, PromiseReaction},
    heap::{Heap, JsInvoker, NativeCallSlots},
};

/// Installs `Promise`, its static methods, and `Promise.prototype`.
pub(super) fn install_promise(heap: &mut Heap) {
    let promise_proto = heap.protos.promise_proto;
    install_method(heap, promise_proto, "then", 2, promise_proto_then);
    install_method(heap, promise_proto, "catch", 1, promise_proto_catch);
    install_method(heap, promise_proto, "finally", 1, promise_proto_finally);
    let sym_tag = heap.well_known_symbols.to_string_tag;
    let promise_tag = JsValue::from_str_id(heap.intern("Promise"));
    heap.set_object_symbol_prop(promise_proto, sym_tag, promise_tag);

    let promise_ctor = heap.alloc_object();
    let ctor_fn = heap.register_native_fn("Promise", 1, promise_ctor_fn);
    heap.init_builtin_function(
        promise_ctor,
        NativeCallSlots::constructor(ctor_fn),
        Some(promise_proto),
    );
    heap.install_methods(
        promise_ctor,
        &[
            ("resolve", 1, promise_static_resolve),
            ("reject", 1, promise_static_reject),
            ("all", 1, promise_static_all),
            ("allSettled", 1, promise_static_all_settled),
            ("race", 1, promise_static_race),
            ("any", 1, promise_static_any),
            ("withResolvers", 0, promise_static_with_resolvers),
            ("try", 1, promise_static_try),
        ],
    );
    heap.set_global("Promise", JsValue::from_obj_id(promise_ctor));
}

/// Invokes a `PromiseResolver` exotic object directly (called by VM/invoker when calling an object).
pub fn invoke_promise_resolver(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    oid: ObjId,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(ExoticObject::PromiseResolver {
        promise_id,
        is_reject,
        already_resolved,
    }) = heap.get_object(oid).exotic().cloned()
    else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_done = heap.intern("done");
    if heap.get_object_prop(already_resolved, k_done).as_bool() == Some(true) {
        return Ok(JsValue::UNDEFINED);
    }
    heap.set_object_prop(already_resolved, k_done, JsValue::TRUE);
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if is_reject {
        heap.reject_promise(promise_id, val);
    } else {
        heap.resolve_promise(invoker, promise_id, val)?;
    }
    Ok(JsValue::UNDEFINED)
}

fn promise_ctor_fn(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let executor = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(executor) {
        return Err(JsError::type_error("Promise resolver is not a function"));
    }
    let promise_id = heap.alloc_promise();
    let (res_fn, rej_fn) = heap.create_promise_resolvers(promise_id);
    if let Err(e) = invoker.invoke(heap, executor, JsValue::UNDEFINED, &[res_fn, rej_fn]) {
        let ev = error_to_js_value(heap, e);
        let _ = invoker.invoke(heap, rej_fn, JsValue::UNDEFINED, &[ev]);
    }
    Ok(JsValue::from_obj_id(promise_id))
}

fn promise_proto_then(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(pid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "Promise.prototype.then called on non-Promise",
        ));
    };
    if !matches!(
        heap.get_object(pid).exotic(),
        Some(ExoticObject::Promise(_))
    ) {
        return Err(JsError::type_error(
            "Promise.prototype.then called on non-Promise",
        ));
    }
    let on_fulfilled = args.first().copied().filter(|&v| heap.is_callable_val(v));
    let on_rejected = args.get(1).copied().filter(|&v| heap.is_callable_val(v));
    let target_promise = heap.alloc_promise();
    heap.attach_promise_reaction(
        pid,
        PromiseReaction::Then {
            on_fulfilled,
            on_rejected,
            target_promise,
        },
    );
    Ok(JsValue::from_obj_id(target_promise))
}

fn promise_proto_catch(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let on_rejected = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let k_then = heap.intern("then");
    let then_fn = heap.get_property_invoker(invoker, this_val, k_then)?;
    invoker.invoke(heap, then_fn, this_val, &[JsValue::UNDEFINED, on_rejected])
}

fn promise_proto_finally(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let on_finally = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(on_finally) {
        return promise_proto_then(heap, invoker, this_val, &[on_finally, on_finally]);
    }
    let Some(pid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "Promise.prototype.finally called on non-Promise",
        ));
    };
    let target = heap.alloc_promise();
    let make_wrapper = |heap: &mut Heap, is_reject: bool| -> JsValue {
        let state = heap.alloc_object();
        let k_cb = heap.intern("__finally_cb__");
        let k_rej = heap.intern("__finally_rej__");
        heap.set_object_prop(state, k_cb, on_finally);
        heap.set_object_prop(state, k_rej, JsValue::from_bool(is_reject));
        let bound = heap.alloc_exotic_object(
            Some(heap.protos.function_proto),
            ExoticObject::BoundNative {
                func: promise_finally_wrapper,
                state,
                is_constructor: false,
            },
        );
        JsValue::from_obj_id(bound)
    };
    let on_f = make_wrapper(heap, false);
    let on_r = make_wrapper(heap, true);
    heap.attach_promise_reaction(
        pid,
        PromiseReaction::Then {
            on_fulfilled: Some(on_f),
            on_rejected: Some(on_r),
            target_promise: target,
        },
    );
    Ok(JsValue::from_obj_id(target))
}

fn promise_finally_wrapper(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_cb = heap.intern("__finally_cb__");
    let k_rej = heap.intern("__finally_rej__");
    let cb = heap.get_object_prop(oid, k_cb);
    let is_rej = heap.get_object_prop(oid, k_rej).as_bool() == Some(true);
    let orig = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = heap.push_gc_root(orig);
    let p_res = (|| -> JsResult<ObjId> {
        let res = invoker.invoke(heap, cb, JsValue::UNDEFINED, &[])?;
        heap.promise_resolve_value(invoker, res)
    })();
    heap.truncate_gc_roots(root_mark);
    let p = p_res?;
    let out = heap.alloc_promise();
    // After `p` settles, pass through `orig` (or re-reject with `orig`).
    let pass_state = heap.alloc_object();
    let k_orig = heap.intern("__orig__");
    heap.set_object_prop(pass_state, k_orig, orig);
    heap.set_object_prop(pass_state, k_rej, JsValue::from_bool(is_rej));
    let pass = heap.alloc_exotic_object(
        Some(heap.protos.function_proto),
        ExoticObject::BoundNative {
            func: promise_finally_passthrough,
            state: pass_state,
            is_constructor: false,
        },
    );
    heap.attach_promise_reaction(
        p,
        PromiseReaction::Then {
            on_fulfilled: Some(JsValue::from_obj_id(pass)),
            on_rejected: None,
            target_promise: out,
        },
    );
    Ok(JsValue::from_obj_id(out))
}

fn promise_finally_passthrough(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_orig = heap.intern("__orig__");
    let k_rej = heap.intern("__finally_rej__");
    let orig = heap.get_object_prop(oid, k_orig);
    let is_rej = heap.get_object_prop(oid, k_rej).as_bool() == Some(true);
    if is_rej {
        Err(JsError::Thrown(orig))
    } else {
        Ok(orig)
    }
}

fn promise_static_resolve(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let pid = heap.promise_resolve_value(invoker, val)?;
    Ok(JsValue::from_obj_id(pid))
}

fn promise_static_reject(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let reason = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let pid = heap.alloc_promise();
    heap.reject_promise(pid, reason);
    Ok(JsValue::from_obj_id(pid))
}

fn promise_static_with_resolvers(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let pid = heap.alloc_promise();
    let (res, rej) = heap.create_promise_resolvers(pid);
    let obj = heap.alloc_object_with_capacity(3);
    let k_p = heap.intern("promise");
    let k_res = heap.intern("resolve");
    let k_rej = heap.intern("reject");
    heap.set_object_prop(obj, k_p, JsValue::from_obj_id(pid));
    heap.set_object_prop(obj, k_res, res);
    heap.set_object_prop(obj, k_rej, rej);
    Ok(JsValue::from_obj_id(obj))
}

fn promise_static_try(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let func = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    let pid = heap.alloc_promise();
    let root_mark = heap.push_gc_root(JsValue::from_obj_id(pid));
    let res = match invoker.invoke(heap, func, JsValue::UNDEFINED, call_args) {
        Ok(v) => heap.resolve_promise(invoker, pid, v),
        Err(e) => {
            let ev = error_to_js_value(heap, e);
            heap.reject_promise(pid, ev);
            Ok(())
        }
    };
    heap.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(pid))
}

fn promise_static_all(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let result_pid = heap.alloc_promise();
    let root_mark = heap.push_gc_root(JsValue::from_obj_id(result_pid));
    let res = (|| -> JsResult<()> {
        let items = match heap
            .collect_iterable(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))
        {
            Ok(v) => v,
            Err(e) => {
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(result_pid, ev);
                return Ok(());
            }
        };
        if items.is_empty() {
            let arr = heap.alloc_array(Vec::new());
            heap.fulfill_promise_direct(result_pid, JsValue::from_arr_id(arr));
            return Ok(());
        }

        let results_arr = heap.alloc_array(vec![JsValue::UNDEFINED; items.len()]);
        let state = heap.alloc_object();
        let k_rem = heap.intern("__rem__");
        let k_arr = heap.intern("__arr__");
        let k_pid = heap.intern("__pid__");
        let k_idx = heap.intern("__idx__");
        let k_state = heap.intern("__state__");
        heap.set_object_prop(state, k_rem, JsValue::from_i32(items.len() as i32));
        heap.set_object_prop(state, k_arr, JsValue::from_arr_id(results_arr));
        heap.set_object_prop(state, k_pid, JsValue::from_obj_id(result_pid));

        let (_res, rej_fn) = heap.create_promise_resolvers(result_pid);
        heap.push_gc_root(JsValue::from_obj_id(state));
        heap.push_gc_root(rej_fn);
        heap.push_gc_roots(&items);
        for (i, item) in items.into_iter().enumerate() {
            let p = heap.promise_resolve_value(invoker, item)?;
            let h_state = heap.alloc_object();
            heap.set_object_prop(h_state, k_state, JsValue::from_obj_id(state));
            heap.set_object_prop(h_state, k_idx, JsValue::from_i32(i as i32));
            let handler = heap.alloc_exotic_object(
                Some(heap.protos.function_proto),
                ExoticObject::BoundNative {
                    func: promise_all_step,
                    state: h_state,
                    is_constructor: false,
                },
            );
            let dummy = heap.alloc_promise();
            heap.attach_promise_reaction(
                p,
                PromiseReaction::Then {
                    on_fulfilled: Some(JsValue::from_obj_id(handler)),
                    on_rejected: Some(rej_fn),
                    target_promise: dummy,
                },
            );
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(result_pid))
}

fn promise_all_step(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_state = heap.intern("__state__");
    let k_idx = heap.intern("__idx__");
    let k_rem = heap.intern("__rem__");
    let k_arr = heap.intern("__arr__");
    let k_pid = heap.intern("__pid__");
    let Some(state) = heap.get_object_prop(oid, k_state).as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let idx = heap.to_number(heap.get_object_prop(oid, k_idx)) as usize;
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(aid) = heap.get_object_prop(state, k_arr).as_arr_id() {
        if idx < heap.get_array(aid).elements.len() {
            heap.get_array_mut(aid).elements[idx] = val;
        }
        let rem = (heap.to_number(heap.get_object_prop(state, k_rem)) as i32) - 1;
        heap.set_object_prop(state, k_rem, JsValue::from_i32(rem));
        if rem == 0
            && let Some(pid) = heap.get_object_prop(state, k_pid).as_obj_id()
        {
            heap.fulfill_promise_direct(pid, JsValue::from_arr_id(aid));
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn promise_static_all_settled(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let result_pid = heap.alloc_promise();
    let root_mark = heap.push_gc_root(JsValue::from_obj_id(result_pid));
    let res = (|| -> JsResult<()> {
        let items = match heap
            .collect_iterable(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))
        {
            Ok(v) => v,
            Err(e) => {
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(result_pid, ev);
                return Ok(());
            }
        };
        if items.is_empty() {
            let arr = heap.alloc_array(Vec::new());
            heap.fulfill_promise_direct(result_pid, JsValue::from_arr_id(arr));
            return Ok(());
        }

        let results_arr = heap.alloc_array(vec![JsValue::UNDEFINED; items.len()]);
        let state = heap.alloc_object();
        let k_rem = heap.intern("__rem__");
        let k_arr = heap.intern("__arr__");
        let k_pid = heap.intern("__pid__");
        let k_idx = heap.intern("__idx__");
        let k_state = heap.intern("__state__");
        let k_rej = heap.intern("__is_rej__");
        heap.set_object_prop(state, k_rem, JsValue::from_i32(items.len() as i32));
        heap.set_object_prop(state, k_arr, JsValue::from_arr_id(results_arr));
        heap.set_object_prop(state, k_pid, JsValue::from_obj_id(result_pid));

        heap.push_gc_root(JsValue::from_obj_id(state));
        heap.push_gc_roots(&items);
        for (i, item) in items.into_iter().enumerate() {
            let p = heap.promise_resolve_value(invoker, item)?;
            let make_h = |heap: &mut Heap, is_rej: bool| -> JsValue {
                let h_state = heap.alloc_object();
                heap.set_object_prop(h_state, k_state, JsValue::from_obj_id(state));
                heap.set_object_prop(h_state, k_idx, JsValue::from_i32(i as i32));
                heap.set_object_prop(h_state, k_rej, JsValue::from_bool(is_rej));
                let bound = heap.alloc_exotic_object(
                    Some(heap.protos.function_proto),
                    ExoticObject::BoundNative {
                        func: promise_all_settled_step,
                        state: h_state,
                        is_constructor: false,
                    },
                );
                JsValue::from_obj_id(bound)
            };
            let on_f = make_h(heap, false);
            let on_r = make_h(heap, true);
            let dummy = heap.alloc_promise();
            heap.attach_promise_reaction(
                p,
                PromiseReaction::Then {
                    on_fulfilled: Some(on_f),
                    on_rejected: Some(on_r),
                    target_promise: dummy,
                },
            );
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(result_pid))
}

fn promise_all_settled_step(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_state = heap.intern("__state__");
    let k_idx = heap.intern("__idx__");
    let k_rej = heap.intern("__is_rej__");
    let k_rem = heap.intern("__rem__");
    let k_arr = heap.intern("__arr__");
    let k_pid = heap.intern("__pid__");
    let Some(state) = heap.get_object_prop(oid, k_state).as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let idx = heap.to_number(heap.get_object_prop(oid, k_idx)) as usize;
    let is_rej = heap.get_object_prop(oid, k_rej).as_bool() == Some(true);
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);

    let entry = heap.alloc_object_with_capacity(2);
    let k_status = heap.intern("status");
    if is_rej {
        let s = JsValue::from_str_id(heap.intern("rejected"));
        let k_reason = heap.intern("reason");
        heap.set_object_prop(entry, k_status, s);
        heap.set_object_prop(entry, k_reason, val);
    } else {
        let s = JsValue::from_str_id(heap.intern("fulfilled"));
        let k_value = heap.intern("value");
        heap.set_object_prop(entry, k_status, s);
        heap.set_object_prop(entry, k_value, val);
    }

    if let Some(aid) = heap.get_object_prop(state, k_arr).as_arr_id() {
        if idx < heap.get_array(aid).elements.len() {
            heap.get_array_mut(aid).elements[idx] = JsValue::from_obj_id(entry);
        }
        let rem = (heap.to_number(heap.get_object_prop(state, k_rem)) as i32) - 1;
        heap.set_object_prop(state, k_rem, JsValue::from_i32(rem));
        if rem == 0
            && let Some(pid) = heap.get_object_prop(state, k_pid).as_obj_id()
        {
            heap.fulfill_promise_direct(pid, JsValue::from_arr_id(aid));
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn promise_static_race(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let result_pid = heap.alloc_promise();
    let root_mark = heap.push_gc_root(JsValue::from_obj_id(result_pid));
    let res = (|| -> JsResult<()> {
        let items = match heap
            .collect_iterable(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))
        {
            Ok(v) => v,
            Err(e) => {
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(result_pid, ev);
                return Ok(());
            }
        };
        let (res_fn, rej_fn) = heap.create_promise_resolvers(result_pid);
        heap.push_gc_root(res_fn);
        heap.push_gc_root(rej_fn);
        heap.push_gc_roots(&items);
        for item in items {
            let p = heap.promise_resolve_value(invoker, item)?;
            let dummy = heap.alloc_promise();
            heap.attach_promise_reaction(
                p,
                PromiseReaction::Then {
                    on_fulfilled: Some(res_fn),
                    on_rejected: Some(rej_fn),
                    target_promise: dummy,
                },
            );
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(result_pid))
}

fn promise_static_any(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let result_pid = heap.alloc_promise();
    let root_mark = heap.push_gc_root(JsValue::from_obj_id(result_pid));
    let res = (|| -> JsResult<()> {
        let items = match heap
            .collect_iterable(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))
        {
            Ok(v) => v,
            Err(e) => {
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(result_pid, ev);
                return Ok(());
            }
        };
        if items.is_empty() {
            let empty = heap.alloc_array(Vec::new());
            let agg = make_aggregate_error(
                heap,
                JsValue::from_arr_id(empty),
                "All promises were rejected",
            );
            heap.reject_promise(result_pid, agg);
            return Ok(());
        }

        let errors_arr = heap.alloc_array(vec![JsValue::UNDEFINED; items.len()]);
        let state = heap.alloc_object();
        let k_rem = heap.intern("__rem__");
        let k_arr = heap.intern("__arr__");
        let k_pid = heap.intern("__pid__");
        let k_idx = heap.intern("__idx__");
        let k_state = heap.intern("__state__");
        heap.set_object_prop(state, k_rem, JsValue::from_i32(items.len() as i32));
        heap.set_object_prop(state, k_arr, JsValue::from_arr_id(errors_arr));
        heap.set_object_prop(state, k_pid, JsValue::from_obj_id(result_pid));

        let (res_fn, _rej) = heap.create_promise_resolvers(result_pid);
        heap.push_gc_root(JsValue::from_obj_id(state));
        heap.push_gc_root(res_fn);
        heap.push_gc_roots(&items);
        for (i, item) in items.into_iter().enumerate() {
            let p = heap.promise_resolve_value(invoker, item)?;
            let h_state = heap.alloc_object();
            heap.set_object_prop(h_state, k_state, JsValue::from_obj_id(state));
            heap.set_object_prop(h_state, k_idx, JsValue::from_i32(i as i32));
            let handler = heap.alloc_exotic_object(
                Some(heap.protos.function_proto),
                ExoticObject::BoundNative {
                    func: promise_any_reject_step,
                    state: h_state,
                    is_constructor: false,
                },
            );
            let dummy = heap.alloc_promise();
            heap.attach_promise_reaction(
                p,
                PromiseReaction::Then {
                    on_fulfilled: Some(res_fn),
                    on_rejected: Some(JsValue::from_obj_id(handler)),
                    target_promise: dummy,
                },
            );
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(result_pid))
}

fn promise_any_reject_step(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_state = heap.intern("__state__");
    let k_idx = heap.intern("__idx__");
    let k_rem = heap.intern("__rem__");
    let k_arr = heap.intern("__arr__");
    let k_pid = heap.intern("__pid__");
    let Some(state) = heap.get_object_prop(oid, k_state).as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let idx = heap.to_number(heap.get_object_prop(oid, k_idx)) as usize;
    let reason = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(aid) = heap.get_object_prop(state, k_arr).as_arr_id() {
        if idx < heap.get_array(aid).elements.len() {
            heap.get_array_mut(aid).elements[idx] = reason;
        }
        let rem = (heap.to_number(heap.get_object_prop(state, k_rem)) as i32) - 1;
        heap.set_object_prop(state, k_rem, JsValue::from_i32(rem));
        if rem == 0
            && let Some(pid) = heap.get_object_prop(state, k_pid).as_obj_id()
        {
            let agg = make_aggregate_error(
                heap,
                JsValue::from_arr_id(aid),
                "All promises were rejected",
            );
            heap.reject_promise(pid, agg);
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn make_aggregate_error(heap: &mut Heap, errors: JsValue, msg: &str) -> JsValue {
    let msg = heap.alloc_string(msg.to_owned());
    let obj = heap.alloc_error_object("AggregateError", Some(msg));
    let k_errors = heap.intern("errors");
    heap.define_non_enumerable_prop(obj, k_errors, errors);
    JsValue::from_obj_id(obj)
}
