//! `Promise` constructor, `Promise.prototype` methods, the `Promise` combinators,
//! and the abstract operations they share (`NewPromiseCapability`,
//! `PromiseResolve`, `SpeciesConstructor`).

use sje_value::{JsValue, ObjId};

use super::{error_to_js_value, return_this};
use crate::{
    error::{JsError, JsResult},
    exotic::{ExoticObject, IteratorRecord, PromiseReaction},
    heap::{Heap, JsInvoker, NativeCallSlots, NativeFn, PropKey, PropKind},
};

/// ECMA-262 PromiseCapability Record.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PromiseCapability {
    pub promise: JsValue,
    pub resolve: JsValue,
    pub reject: JsValue,
}

impl PromiseCapability {
    fn root(self, heap: &mut Heap) -> usize {
        heap.push_gc_roots(&[self.promise, self.resolve, self.reject])
    }
}

/// Installs `Promise`, its static methods, and `Promise.prototype`.
pub(super) fn install_promise(heap: &mut Heap) {
    let promise_proto = heap.protos.promise_proto;
    let then_id = heap.install_method(promise_proto, "then", 2, promise_proto_then);
    heap.promise_then_fn = Some(then_id);
    heap.install_method(promise_proto, "catch", 1, promise_proto_catch);
    heap.install_method(promise_proto, "finally", 1, promise_proto_finally);
    let sym_tag = heap.well_known_symbols.to_string_tag;
    let promise_tag = JsValue::from_str_id(heap.intern("Promise"));
    define_data(
        heap,
        promise_proto,
        PropKey::Sym(sym_tag),
        promise_tag,
        false,
    );

    let promise_ctor = heap.alloc_object();
    let call_fn = heap.register_native_fn("Promise", 1, promise_call);
    let ctor_fn = heap.register_native_fn("Promise", 1, promise_construct);
    heap.init_builtin_function(
        promise_ctor,
        NativeCallSlots {
            call: call_fn,
            construct: Some(ctor_fn),
            is_constructor: true,
        },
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
            ("allKeyed", 1, promise_static_all_keyed),
            ("allSettledKeyed", 1, promise_static_all_settled_keyed),
            ("withResolvers", 0, promise_static_with_resolvers),
            ("try", 1, promise_static_try),
        ],
    );
    let getter = heap.register_native_fn("get [Symbol.species]", 0, return_this);
    let sym_species = heap.well_known_symbols.species;
    heap.object_define_own_property(
        promise_ctor,
        PropKey::Sym(sym_species),
        None,
        None,
        Some(JsValue::from_native_fn_id(getter)),
        Some(JsValue::UNDEFINED),
        Some(false),
        Some(true),
    )
    .expect("built-in accessor can be defined");
    heap.promise_species_getter = Some(getter);
    heap.promise_ctor = Some(promise_ctor);
    heap.set_global("Promise", JsValue::from_obj_id(promise_ctor));
}

/// Defines a non-enumerable, configurable built-in data property.
fn define_data(heap: &mut Heap, obj: ObjId, key: PropKey, value: JsValue, writable: bool) {
    heap.object_define_own_property(
        obj,
        key,
        Some(value),
        Some(writable),
        None,
        None,
        Some(false),
        Some(true),
    )
    .expect("built-in property can be defined");
}

/// Gives a built-in closure function its own `length` and empty `name` properties, in
/// the order of built-in function properties.
pub(crate) fn define_anonymous_fn_props(heap: &mut Heap, func: ObjId, length: i32) {
    let k_len = heap.well_known.length;
    define_data(
        heap,
        func,
        PropKey::Str(k_len),
        JsValue::from_i32(length),
        false,
    );
    let k_name = heap.well_known.name;
    let empty = JsValue::from_str_id(heap.well_known.empty);
    define_data(heap, func, PropKey::Str(k_name), empty, false);
}

/// Allocates an anonymous built-in closure function: calling it runs `func` with `state`
/// as the `this` value.
pub(crate) fn alloc_closure(heap: &mut Heap, func: NativeFn, state: ObjId, length: i32) -> JsValue {
    let f = heap.alloc_exotic_object(
        Some(heap.protos.function_proto),
        ExoticObject::BoundNative {
            func,
            state,
            is_constructor: false,
        },
    );
    define_anonymous_fn_props(heap, f, length);
    JsValue::from_obj_id(f)
}

pub(super) fn arg(args: &[JsValue], i: usize) -> JsValue {
    args.get(i).copied().unwrap_or(JsValue::UNDEFINED)
}

pub(super) fn state_get(heap: &mut Heap, state: JsValue, key: &str) -> JsValue {
    let k = heap.intern(key);
    state
        .as_obj_id()
        .map_or(JsValue::UNDEFINED, |oid| heap.get_object_prop(oid, k))
}

pub(super) fn state_set(heap: &mut Heap, state: ObjId, key: &str, value: JsValue) {
    let k = heap.intern(key);
    heap.set_object_prop(state, k, value);
}

/// Returns `true` if `c` is the intrinsic `%Promise%` constructor.
#[inline]
pub(crate) fn is_intrinsic_promise_ctor(heap: &Heap, c: JsValue) -> bool {
    heap.promise_ctor
        .is_some_and(|p| c == JsValue::from_obj_id(p))
}

/// ECMA-262 `SpeciesConstructor(O, %Promise%)`.
pub(crate) fn promise_species_constructor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    o: JsValue,
) -> JsResult<JsValue> {
    let default = JsValue::from_obj_id(heap.promise_ctor.expect("Promise is installed"));
    let k_ctor = heap.well_known.constructor;
    let c = heap.get_property_invoker(invoker, o, k_ctor)?;
    if c.is_undefined() {
        return Ok(default);
    }
    if !c.is_object_like() {
        return Err(JsError::type_error("object.constructor is not an object"));
    }
    let k_species = PropKey::Sym(heap.well_known_symbols.species);
    if c == default
        && let Some(getter) = heap.promise_species_getter
        && matches!(
            heap.get_own_prop_attrs(default.as_obj_id().expect("object"), k_species)
                .map(|a| a.kind),
            Some(PropKind::Accessor { get, .. }) if get == JsValue::from_native_fn_id(getter)
        )
    {
        return Ok(default);
    }
    let mark = heap.push_gc_root(c);
    let s = heap.get_prop_key_invoker(invoker, c, k_species);
    heap.truncate_gc_roots(mark);
    let s = s?;
    if s.is_nullish() {
        return Ok(default);
    }
    if heap.is_constructor_val(s) {
        return Ok(s);
    }
    Err(JsError::type_error(
        "object.constructor[Symbol.species] is not a constructor",
    ))
}

/// ECMA-262 `NewPromiseCapability(C)`.
pub(crate) fn new_promise_capability(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    c: JsValue,
) -> JsResult<PromiseCapability> {
    if is_intrinsic_promise_ctor(heap, c) {
        let pid = heap.alloc_promise();
        let (resolve, reject) = heap.create_promise_resolvers(pid);
        return Ok(PromiseCapability {
            promise: JsValue::from_obj_id(pid),
            resolve,
            reject,
        });
    }
    if !heap.is_constructor_val(c) {
        return Err(JsError::type_error(
            "Promise capability target is not a constructor",
        ));
    }
    let state = heap.alloc_object();
    let executor = alloc_closure(heap, capability_executor, state, 2);
    let mark = heap.push_gc_roots(&[c, JsValue::from_obj_id(state), executor]);
    let res = (|| {
        let promise = invoker.construct_value(heap, c, &[executor])?;
        let resolve = state_get(heap, JsValue::from_obj_id(state), "__resolve__");
        if !heap.is_callable_val(resolve) {
            return Err(JsError::type_error(
                "Promise resolve function is not callable",
            ));
        }
        let reject = state_get(heap, JsValue::from_obj_id(state), "__reject__");
        if !heap.is_callable_val(reject) {
            return Err(JsError::type_error(
                "Promise reject function is not callable",
            ));
        }
        Ok(PromiseCapability {
            promise,
            resolve,
            reject,
        })
    })();
    heap.truncate_gc_roots(mark);
    res
}

/// `GetCapabilitiesExecutor` closure of `NewPromiseCapability`.
fn capability_executor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(soid) = state.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    if !state_get(heap, state, "__resolve__").is_undefined() {
        return Err(JsError::type_error(
            "Promise executor has already been invoked",
        ));
    }
    if !state_get(heap, state, "__reject__").is_undefined() {
        return Err(JsError::type_error(
            "Promise executor has already been invoked",
        ));
    }
    state_set(heap, soid, "__resolve__", arg(args, 0));
    state_set(heap, soid, "__reject__", arg(args, 1));
    Ok(JsValue::UNDEFINED)
}

/// ECMA-262 `PromiseResolve(C, x)`.
///
/// Keeps `c` and `x` rooted, because the `constructor` getter of `x` and the
/// constructor `c` run JavaScript before `x` reaches a resolve function.
pub(crate) fn promise_resolve(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    c: JsValue,
    x: JsValue,
) -> JsResult<JsValue> {
    let mark = heap.push_gc_roots(&[c, x]);
    let res = promise_resolve_rooted(heap, invoker, c, x);
    heap.truncate_gc_roots(mark);
    res
}

fn promise_resolve_rooted(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    c: JsValue,
    x: JsValue,
) -> JsResult<JsValue> {
    if heap.is_promise(x) {
        let k_ctor = heap.well_known.constructor;
        let x_ctor = heap.get_property_invoker(invoker, x, k_ctor)?;
        if x_ctor == c {
            return Ok(x);
        }
    }
    if is_intrinsic_promise_ctor(heap, c) {
        let pid = heap.alloc_promise();
        let mark = heap.push_gc_root(JsValue::from_obj_id(pid));
        let res = heap.resolve_promise(invoker, pid, x);
        heap.truncate_gc_roots(mark);
        res?;
        return Ok(JsValue::from_obj_id(pid));
    }
    let cap = new_promise_capability(heap, invoker, c)?;
    let mark = cap.root(heap);
    let res = invoker.invoke(heap, cap.resolve, JsValue::UNDEFINED, &[x]);
    heap.truncate_gc_roots(mark);
    res?;
    Ok(cap.promise)
}

/// ECMA-262 `PerformPromiseThen(promise, onFulfilled, onRejected, resultCapability)` where
/// `c` is the constructor of the derived promise.
pub(crate) fn promise_then_with_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    pid: ObjId,
    c: JsValue,
    on_fulfilled: JsValue,
    on_rejected: JsValue,
) -> JsResult<JsValue> {
    let on_fulfilled = Some(on_fulfilled).filter(|&v| heap.is_callable_val(v));
    let on_rejected = Some(on_rejected).filter(|&v| heap.is_callable_val(v));
    if is_intrinsic_promise_ctor(heap, c) {
        let target_promise = heap.alloc_promise();
        heap.attach_promise_reaction(
            pid,
            PromiseReaction::Then {
                on_fulfilled,
                on_rejected,
                target_promise,
            },
        );
        return Ok(JsValue::from_obj_id(target_promise));
    }
    let mark = heap.push_gc_roots(&[
        JsValue::from_obj_id(pid),
        on_fulfilled.unwrap_or(JsValue::UNDEFINED),
        on_rejected.unwrap_or(JsValue::UNDEFINED),
    ]);
    let cap = new_promise_capability(heap, invoker, c);
    heap.truncate_gc_roots(mark);
    let cap = cap?;
    heap.attach_promise_reaction(
        pid,
        PromiseReaction::ThenCapability {
            on_fulfilled,
            on_rejected,
            resolve: cap.resolve,
            reject: cap.reject,
        },
    );
    Ok(cap.promise)
}

/// `Invoke(v, "then", args)`.
fn invoke_then(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    v: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let k_then = heap.intern("then");
    let mark = heap.push_gc_root(v);
    let then_fn = heap.get_property_invoker(invoker, v, k_then);
    heap.truncate_gc_roots(mark);
    let then_fn = then_fn?;
    if !heap.is_callable_val(then_fn) {
        return Err(JsError::type_error("then is not a function"));
    }
    invoker.invoke(heap, then_fn, v, args)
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
    let val = arg(args, 0);
    if is_reject {
        heap.reject_promise(promise_id, val);
    } else {
        heap.resolve_promise(invoker, promise_id, val)?;
    }
    Ok(JsValue::UNDEFINED)
}

fn promise_call(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "Promise constructor cannot be invoked without 'new'",
    ))
}

fn promise_construct(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let executor = arg(args, 0);
    if !heap.is_callable_val(executor) {
        return Err(JsError::type_error("Promise resolver is not a function"));
    }
    let promise_id = heap.alloc_promise();
    let (res_fn, rej_fn) = heap.create_promise_resolvers(promise_id);
    let mark = heap.push_gc_roots(&[JsValue::from_obj_id(promise_id), res_fn, rej_fn]);
    let res = match invoker.invoke(heap, executor, JsValue::UNDEFINED, &[res_fn, rej_fn]) {
        Ok(_) => Ok(()),
        Err(e) => {
            let ev = error_to_js_value(heap, e);
            invoker
                .invoke(heap, rej_fn, JsValue::UNDEFINED, &[ev])
                .map(drop)
        }
    };
    heap.truncate_gc_roots(mark);
    res?;
    Ok(JsValue::from_obj_id(promise_id))
}

fn require_promise(heap: &Heap, this_val: JsValue, method: &str) -> JsResult<ObjId> {
    match this_val.as_obj_id() {
        Some(pid) if heap.is_promise(this_val) => Ok(pid),
        _ => Err(JsError::type_error(format!(
            "Promise.prototype.{method} called on incompatible receiver"
        ))),
    }
}

fn promise_proto_then(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pid = require_promise(heap, this_val, "then")?;
    let c = promise_species_constructor(heap, invoker, this_val)?;
    promise_then_with_ctor(heap, invoker, pid, c, arg(args, 0), arg(args, 1))
}

fn promise_proto_catch(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    invoke_then(heap, invoker, this_val, &[JsValue::UNDEFINED, arg(args, 0)])
}

fn promise_proto_finally(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if !this_val.is_object_like() {
        return Err(JsError::type_error(
            "Promise.prototype.finally called on a non-object",
        ));
    }
    let on_finally = arg(args, 0);
    let c = promise_species_constructor(heap, invoker, this_val)?;
    if !heap.is_callable_val(on_finally) {
        return invoke_then(heap, invoker, this_val, &[on_finally, on_finally]);
    }
    let state = heap.alloc_object();
    state_set(heap, state, "__cb__", on_finally);
    state_set(heap, state, "__ctor__", c);
    let then_finally = alloc_closure(heap, promise_then_finally, state, 1);
    let mark = heap.push_gc_root(then_finally);
    let catch_finally = alloc_closure(heap, promise_catch_finally, state, 1);
    heap.push_gc_root(catch_finally);
    let res = invoke_then(heap, invoker, this_val, &[then_finally, catch_finally]);
    heap.truncate_gc_roots(mark);
    res
}

/// Shared body of the `thenFinally` and `catchFinally` closures of `finally`.
fn finally_step(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    value: JsValue,
    thunk: NativeFn,
) -> JsResult<JsValue> {
    let on_finally = state_get(heap, state, "__cb__");
    let c = state_get(heap, state, "__ctor__");
    let mark = heap.push_gc_root(value);
    let res = (|| {
        let result = invoker.invoke(heap, on_finally, JsValue::UNDEFINED, &[])?;
        let p = promise_resolve(heap, invoker, c, result)?;
        heap.push_gc_root(p);
        let thunk_state = heap.alloc_object();
        state_set(heap, thunk_state, "__value__", value);
        let thunk = alloc_closure(heap, thunk, thunk_state, 0);
        // A `then` getter on `p` runs JavaScript before `thunk` reaches `then`.
        heap.push_gc_root(thunk);
        invoke_then(heap, invoker, p, &[thunk])
    })();
    heap.truncate_gc_roots(mark);
    res
}

fn promise_then_finally(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    finally_step(heap, invoker, state, arg(args, 0), finally_value_thunk)
}

fn promise_catch_finally(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    finally_step(heap, invoker, state, arg(args, 0), finally_thrower)
}

fn finally_value_thunk(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    state: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(state_get(heap, state, "__value__"))
}

fn finally_thrower(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    state: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::Thrown(state_get(heap, state, "__value__")))
}

fn require_object_this(this_val: JsValue, method: &str) -> JsResult<()> {
    if this_val.is_object_like() {
        Ok(())
    } else {
        Err(JsError::type_error(format!(
            "Promise.{method} called on a non-object"
        )))
    }
}

fn promise_static_resolve(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_object_this(this_val, "resolve")?;
    promise_resolve(heap, invoker, this_val, arg(args, 0))
}

fn promise_static_reject(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let reason = arg(args, 0);
    if is_intrinsic_promise_ctor(heap, this_val) {
        let pid = heap.alloc_promise();
        heap.reject_promise(pid, reason);
        return Ok(JsValue::from_obj_id(pid));
    }
    let cap = new_promise_capability(heap, invoker, this_val)?;
    let mark = cap.root(heap);
    let res = invoker.invoke(heap, cap.reject, JsValue::UNDEFINED, &[reason]);
    heap.truncate_gc_roots(mark);
    res?;
    Ok(cap.promise)
}

fn promise_static_with_resolvers(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let cap = new_promise_capability(heap, invoker, this_val)?;
    let obj = heap.alloc_object_with_capacity(3);
    let k_p = heap.intern("promise");
    let k_res = heap.intern("resolve");
    let k_rej = heap.intern("reject");
    heap.set_object_prop(obj, k_p, cap.promise);
    heap.set_object_prop(obj, k_res, cap.resolve);
    heap.set_object_prop(obj, k_rej, cap.reject);
    Ok(JsValue::from_obj_id(obj))
}

fn promise_static_try(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_object_this(this_val, "try")?;
    let func = arg(args, 0);
    let call_args = args.get(1..).unwrap_or(&[]);
    match invoker.invoke(heap, func, JsValue::UNDEFINED, call_args) {
        Ok(v) => promise_resolve(heap, invoker, this_val, v),
        Err(e) => {
            let ev = error_to_js_value(heap, e);
            let mark = heap.push_gc_root(ev);
            let res = (|| {
                let cap = new_promise_capability(heap, invoker, this_val)?;
                cap.root(heap);
                invoker.invoke(heap, cap.reject, JsValue::UNDEFINED, &[ev])?;
                Ok(cap.promise)
            })();
            heap.truncate_gc_roots(mark);
            res
        }
    }
}

// ----------------------------------------------------------------------------
// Promise.all, Promise.allSettled, Promise.any, Promise.race
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Combinator {
    All,
    AllSettled,
    Any,
    Race,
}

fn promise_static_all(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    promise_combinator(heap, invoker, this_val, arg(args, 0), Combinator::All)
}

fn promise_static_all_settled(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    promise_combinator(
        heap,
        invoker,
        this_val,
        arg(args, 0),
        Combinator::AllSettled,
    )
}

fn promise_static_any(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    promise_combinator(heap, invoker, this_val, arg(args, 0), Combinator::Any)
}

fn promise_static_race(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    promise_combinator(heap, invoker, this_val, arg(args, 0), Combinator::Race)
}

/// `IfAbruptRejectPromise(err, capability)`.
fn reject_capability(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    cap: PromiseCapability,
    err: JsError,
) -> JsResult<JsValue> {
    let ev = error_to_js_value(heap, err);
    invoker.invoke(heap, cap.reject, JsValue::UNDEFINED, &[ev])?;
    Ok(cap.promise)
}

/// Shared steps of `Promise.all`, `Promise.allSettled`, `Promise.any`, and `Promise.race`.
fn promise_combinator(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    c: JsValue,
    iterable: JsValue,
    kind: Combinator,
) -> JsResult<JsValue> {
    let cap = new_promise_capability(heap, invoker, c)?;
    let mark = cap.root(heap);
    heap.push_gc_roots(&[c, iterable]);
    let res = (|| {
        let promise_resolve = match get_promise_resolve(heap, invoker, c) {
            Ok(f) => f,
            Err(e) => return reject_capability(heap, invoker, cap, e),
        };
        heap.push_gc_root(promise_resolve);
        let record = match heap.get_iterator_record(invoker, iterable, false) {
            Ok(r) => r,
            Err(e) => return reject_capability(heap, invoker, cap, e),
        };
        heap.push_gc_roots(&[
            record.iterator,
            record.next_method.unwrap_or(JsValue::UNDEFINED),
        ]);
        let mut done = false;
        match perform_combinator(
            heap,
            invoker,
            record,
            &mut done,
            c,
            cap,
            promise_resolve,
            kind,
        ) {
            Ok(v) => Ok(v),
            Err(e) => {
                if !done {
                    heap.iterator_close_on_error(invoker, record.iterator, &e);
                }
                reject_capability(heap, invoker, cap, e)
            }
        }
    })();
    heap.truncate_gc_roots(mark);
    res
}

/// `GetPromiseResolve(C)`.
fn get_promise_resolve(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    c: JsValue,
) -> JsResult<JsValue> {
    let k_resolve = heap.intern("resolve");
    let f = heap.get_property_invoker(invoker, c, k_resolve)?;
    if !heap.is_callable_val(f) {
        return Err(JsError::type_error("Promise resolve is not a function"));
    }
    Ok(f)
}

/// `PerformPromiseAll`, `PerformPromiseAllSettled`, `PerformPromiseAny`, and
/// `PerformPromiseRace`. Sets `done` when the iterator must not be closed.
#[allow(clippy::too_many_arguments)]
fn perform_combinator(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    record: IteratorRecord,
    done: &mut bool,
    c: JsValue,
    cap: PromiseCapability,
    promise_resolve: JsValue,
    kind: Combinator,
) -> JsResult<JsValue> {
    // Shared state of the element functions: the values (or errors) list, the remaining
    // element count, and the capability.
    let state = heap.alloc_object();
    let list = heap.alloc_array(Vec::new());
    state_set(heap, state, "__list__", JsValue::from_arr_id(list));
    state_set(heap, state, "__rem__", JsValue::from_i32(1));
    state_set(heap, state, "__resolve__", cap.resolve);
    state_set(heap, state, "__reject__", cap.reject);
    heap.push_gc_root(JsValue::from_obj_id(state));
    let mut index: i32 = 0;
    loop {
        let (next, is_done) = match heap.iterator_record_step(invoker, record) {
            Ok(step) => step,
            Err(e) => {
                *done = true;
                return Err(e);
            }
        };
        if is_done {
            *done = true;
            if kind == Combinator::Race {
                return Ok(cap.promise);
            }
            let rem = remaining_add(heap, state, -1);
            if rem == 0 {
                let values = JsValue::from_arr_id(copy_list(heap, list));
                if kind == Combinator::Any {
                    return Err(JsError::Thrown(make_aggregate_error(heap, values)));
                }
                invoker.invoke(heap, cap.resolve, JsValue::UNDEFINED, &[values])?;
            }
            return Ok(cap.promise);
        }
        let iter_mark = heap.push_gc_root(next);
        let step = (|| {
            if kind != Combinator::Race {
                heap.get_array_mut(list).elements.push(JsValue::UNDEFINED);
                heap.sync_array_view(list);
            }
            let next_promise = invoker.invoke(heap, promise_resolve, c, &[next])?;
            heap.push_gc_root(next_promise);
            let then_args = element_then_args(heap, state, index, cap, kind);
            heap.push_gc_roots(&then_args);
            if kind != Combinator::Race {
                remaining_add(heap, state, 1);
            }
            invoke_then(heap, invoker, next_promise, &then_args).map(drop)
        })();
        heap.truncate_gc_roots(iter_mark);
        step?;
        index += 1;
    }
}

/// The `onFulfilled` and `onRejected` arguments of `then` for the element at `index`.
fn element_then_args(
    heap: &mut Heap,
    state: ObjId,
    index: i32,
    cap: PromiseCapability,
    kind: Combinator,
) -> [JsValue; 2] {
    match kind {
        Combinator::Race => [cap.resolve, cap.reject],
        Combinator::All => {
            let f = alloc_element_fn(heap, state, index, None, element_all_resolve);
            [f, cap.reject]
        }
        Combinator::Any => {
            let f = alloc_element_fn(heap, state, index, None, element_any_reject);
            [cap.resolve, f]
        }
        Combinator::AllSettled => {
            let called = heap.alloc_object();
            let on_f = alloc_element_fn(heap, state, index, Some(called), element_settled_fulfill);
            let on_r = alloc_element_fn(heap, state, index, Some(called), element_settled_reject);
            [on_f, on_r]
        }
    }
}

fn promise_static_all_keyed(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    promise_keyed_combinator(heap, invoker, this_val, arg(args, 0), Combinator::All)
}

fn promise_static_all_settled_keyed(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    promise_keyed_combinator(
        heap,
        invoker,
        this_val,
        arg(args, 0),
        Combinator::AllSettled,
    )
}

/// Shared steps of `Promise.allKeyed` and `Promise.allSettledKeyed`.
fn promise_keyed_combinator(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    c: JsValue,
    promises: JsValue,
    kind: Combinator,
) -> JsResult<JsValue> {
    let cap = new_promise_capability(heap, invoker, c)?;
    let mark = cap.root(heap);
    heap.push_gc_roots(&[c, promises]);
    let res = (|| {
        let promise_resolve = match get_promise_resolve(heap, invoker, c) {
            Ok(f) => f,
            Err(e) => return reject_capability(heap, invoker, cap, e),
        };
        heap.push_gc_root(promise_resolve);
        if !promises.is_object_like() {
            let err = JsError::type_error("Promise keyed combinator argument is not an object");
            return reject_capability(heap, invoker, cap, err);
        }
        match perform_keyed_combinator(heap, invoker, promises, c, cap, promise_resolve, kind) {
            Ok(v) => Ok(v),
            Err(e) => reject_capability(heap, invoker, cap, e),
        }
    })();
    heap.truncate_gc_roots(mark);
    res
}

/// `PerformPromiseAllKeyed(variant, promises, constructor, resultCapability,
/// promiseResolve)`.
fn perform_keyed_combinator(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    promises: JsValue,
    c: JsValue,
    cap: PromiseCapability,
    promise_resolve: JsValue,
    kind: Combinator,
) -> JsResult<JsValue> {
    let all_keys = match promises.as_obj_id() {
        Some(oid) if heap.is_proxy_obj(oid) => heap.proxy_own_keys(invoker, oid)?,
        _ => {
            heap.module_namespace_evaluate_val(invoker, promises, None)?;
            heap.ordinary_own_keys(promises)?
        }
    };
    let all_keys: Vec<JsValue> = all_keys.into_iter().map(prop_key_value).collect();
    let all_keys_arr = heap.alloc_array(all_keys.clone());
    heap.push_gc_root(JsValue::from_arr_id(all_keys_arr));

    let state = heap.alloc_object();
    let list = heap.alloc_array(Vec::new());
    let keys = heap.alloc_array(Vec::new());
    state_set(heap, state, "__list__", JsValue::from_arr_id(list));
    state_set(heap, state, "__keys__", JsValue::from_arr_id(keys));
    state_set(heap, state, "__rem__", JsValue::from_i32(1));
    state_set(heap, state, "__resolve__", cap.resolve);
    state_set(heap, state, "__reject__", cap.reject);
    heap.push_gc_root(JsValue::from_obj_id(state));
    let k_enumerable = heap.intern("enumerable");
    let mut index: i32 = 0;
    for key_val in all_keys {
        let key = heap.to_prop_key(key_val);
        let desc = heap.get_own_property_descriptor_val(invoker, promises, key)?;
        let Some(desc) = desc.as_obj_id() else {
            continue;
        };
        let enumerable = heap.get_object_prop(desc, k_enumerable);
        if !heap.to_boolean(enumerable) {
            continue;
        }
        let value = heap.get_prop_key_invoker(invoker, promises, key)?;
        for (arr, v) in [(keys, key_val), (list, JsValue::UNDEFINED)] {
            heap.get_array_mut(arr).elements.push(v);
            heap.sync_array_view(arr);
        }
        let iter_mark = heap.push_gc_root(value);
        let step = (|| {
            let next_promise = invoker.invoke(heap, promise_resolve, c, &[value])?;
            heap.push_gc_root(next_promise);
            let then_args = element_then_args(heap, state, index, cap, kind);
            heap.push_gc_roots(&then_args);
            remaining_add(heap, state, 1);
            invoke_then(heap, invoker, next_promise, &then_args).map(drop)
        })();
        heap.truncate_gc_roots(iter_mark);
        step?;
        index += 1;
    }
    if remaining_add(heap, state, -1) == 0 {
        let result = keyed_result(heap, invoker, keys, list)?;
        invoker.invoke(heap, cap.resolve, JsValue::UNDEFINED, &[result])?;
    }
    Ok(cap.promise)
}

fn prop_key_value(key: PropKey) -> JsValue {
    match key {
        PropKey::Str(s) => JsValue::from_str_id(s),
        PropKey::Sym(s) => JsValue::from_sym_id(s),
    }
}

/// `CreateKeyedPromiseCombinatorResultObject(keys, values)`.
fn keyed_result(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    keys: sje_value::ArrId,
    list: sje_value::ArrId,
) -> JsResult<JsValue> {
    let obj = JsValue::from_obj_id(heap.alloc_object_with_proto(None));
    let keys = heap.get_array(keys).elements.clone();
    let values = heap.get_array(list).elements.clone();
    for (key, value) in keys.into_iter().zip(values) {
        let key = heap.to_prop_key(key);
        heap.create_data_property(invoker, obj, key, value)?;
    }
    Ok(obj)
}

fn remaining_add(heap: &mut Heap, state: ObjId, delta: i32) -> i32 {
    let rem = state_get(heap, JsValue::from_obj_id(state), "__rem__")
        .as_i32()
        .unwrap_or(0)
        + delta;
    state_set(heap, state, "__rem__", JsValue::from_i32(rem));
    rem
}

/// `CreateArrayFromList` of the internal values list.
fn copy_list(heap: &mut Heap, list: sje_value::ArrId) -> sje_value::ArrId {
    let elements = heap.get_array(list).elements.clone();
    heap.alloc_array(elements)
}

/// Allocates a resolve or reject element function for the element at `index`. The two
/// functions of `Promise.allSettled` share the `called` record.
fn alloc_element_fn(
    heap: &mut Heap,
    state: ObjId,
    index: i32,
    called: Option<ObjId>,
    func: NativeFn,
) -> JsValue {
    let fn_state = heap.alloc_object();
    let called = called.unwrap_or(fn_state);
    state_set(heap, fn_state, "__state__", JsValue::from_obj_id(state));
    state_set(heap, fn_state, "__idx__", JsValue::from_i32(index));
    state_set(
        heap,
        fn_state,
        "__called_rec__",
        JsValue::from_obj_id(called),
    );
    alloc_closure(heap, func, fn_state, 1)
}

/// Records `value` for an element function call. Returns the shared state and whether
/// all elements have settled, or `None` when the function was already called.
fn record_element(heap: &mut Heap, fn_state: JsValue, value: JsValue) -> Option<(ObjId, bool)> {
    let called = state_get(heap, fn_state, "__called_rec__").as_obj_id()?;
    if state_get(heap, JsValue::from_obj_id(called), "__called__") == JsValue::TRUE {
        return None;
    }
    state_set(heap, called, "__called__", JsValue::TRUE);
    let state = state_get(heap, fn_state, "__state__").as_obj_id()?;
    let idx = state_get(heap, fn_state, "__idx__").as_i32()? as usize;
    let list = state_get(heap, JsValue::from_obj_id(state), "__list__").as_arr_id()?;
    if let Some(slot) = heap.get_array_mut(list).elements.get_mut(idx) {
        *slot = value;
    }
    heap.sync_array_view(list);
    Some((state, remaining_add(heap, state, -1) == 0))
}

fn finish_elements(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state: ObjId,
    is_any: bool,
) -> JsResult<JsValue> {
    let state_v = JsValue::from_obj_id(state);
    let Some(list) = state_get(heap, state_v, "__list__").as_arr_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let values = match state_get(heap, state_v, "__keys__").as_arr_id() {
        Some(keys) => keyed_result(heap, invoker, keys, list)?,
        None => JsValue::from_arr_id(copy_list(heap, list)),
    };
    if is_any {
        let err = make_aggregate_error(heap, values);
        let reject = state_get(heap, state_v, "__reject__");
        invoker.invoke(heap, reject, JsValue::UNDEFINED, &[err])
    } else {
        let resolve = state_get(heap, state_v, "__resolve__");
        invoker.invoke(heap, resolve, JsValue::UNDEFINED, &[values])
    }
}

fn element_all_resolve(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    fn_state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    match record_element(heap, fn_state, arg(args, 0)) {
        Some((state, true)) => finish_elements(heap, invoker, state, false),
        _ => Ok(JsValue::UNDEFINED),
    }
}

fn element_any_reject(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    fn_state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    match record_element(heap, fn_state, arg(args, 0)) {
        Some((state, true)) => finish_elements(heap, invoker, state, true),
        _ => Ok(JsValue::UNDEFINED),
    }
}

fn settled_entry(heap: &mut Heap, fulfilled: bool, value: JsValue) -> JsValue {
    let entry = heap.alloc_object_with_capacity(2);
    let k_status = heap.intern("status");
    let (status, key) = if fulfilled {
        ("fulfilled", "value")
    } else {
        ("rejected", "reason")
    };
    let status = JsValue::from_str_id(heap.intern(status));
    heap.set_object_prop(entry, k_status, status);
    let k = heap.intern(key);
    heap.set_object_prop(entry, k, value);
    JsValue::from_obj_id(entry)
}

fn element_settled(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    fn_state: JsValue,
    args: &[JsValue],
    fulfilled: bool,
) -> JsResult<JsValue> {
    let called = state_get(heap, fn_state, "__called_rec__");
    if state_get(heap, called, "__called__") == JsValue::TRUE {
        return Ok(JsValue::UNDEFINED);
    }
    let entry = settled_entry(heap, fulfilled, arg(args, 0));
    match record_element(heap, fn_state, entry) {
        Some((state, true)) => finish_elements(heap, invoker, state, false),
        _ => Ok(JsValue::UNDEFINED),
    }
}

fn element_settled_fulfill(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    fn_state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    element_settled(heap, invoker, fn_state, args, true)
}

fn element_settled_reject(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    fn_state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    element_settled(heap, invoker, fn_state, args, false)
}

/// Creates an `AggregateError` whose own `errors` property is `errors`.
pub(crate) fn make_aggregate_error(heap: &mut Heap, errors: JsValue) -> JsValue {
    let msg = heap.alloc_string("All promises were rejected".to_owned());
    let obj = heap.alloc_error_object("AggregateError", Some(msg));
    let k_errors = heap.intern("errors");
    heap.define_non_enumerable_prop(obj, k_errors, errors);
    JsValue::from_obj_id(obj)
}
