//! `DisposableStack` and `AsyncDisposableStack` (ECMAScript explicit resource management).
//!
//! A stack is an exotic object with a [`DisposableStackState`]. `disposeAsync` runs
//! `DisposeResources` with native continuations: each `Await` attaches closures to a
//! promise, and the closures keep the loop state in a hidden state object.

use sje_value::{JsValue, ObjId};

use crate::{
    error::{JsError, JsResult},
    exotic::{ExoticObject, PromiseReaction},
    heap::{Heap, JsInvoker, NativeCallSlots, NativeFn, PropKey},
    promise_iter::{alloc_closure, error_to_js_value},
};

/// A `DisposableResource` Record of a stack.
#[derive(Clone, Copy, Debug)]
pub struct DisposableResource {
    /// The `this` value of the call of `method`.
    pub value: JsValue,
    /// The dispose method. It is `undefined` for a `null` or `undefined` value that `use()`
    /// adds to an `AsyncDisposableStack`.
    pub method: JsValue,
    /// The argument of the call of `method`: the value of `adopt()`.
    pub arg: Option<JsValue>,
    /// Whether `method` is a `Symbol.dispose` method that an `AsyncDisposableStack` uses in
    /// place of a missing `Symbol.asyncDispose` method. Its result is not awaited.
    pub sync_in_async: bool,
}

/// The internal slots of a `DisposableStack` or an `AsyncDisposableStack`.
#[derive(Clone, Debug, Default)]
pub struct DisposableStackState {
    /// Whether the stack is an `AsyncDisposableStack`.
    pub is_async: bool,
    /// Whether the state is `disposed`.
    pub disposed: bool,
    /// `[[DisposeCapability]].[[DisposableResourceStack]]`.
    pub resources: Vec<DisposableResource>,
}

/// Installs `DisposableStack` and `AsyncDisposableStack`.
#[cold]
pub fn install_disposable_stacks(heap: &mut Heap) {
    install_stack(heap, false);
    install_stack(heap, true);
}

fn install_stack(heap: &mut Heap, is_async: bool) {
    let (name, proto, dispose_name, dispose_sym) = if is_async {
        (
            "AsyncDisposableStack",
            heap.protos.async_disposable_stack_proto,
            "disposeAsync",
            heap.well_known_symbols.async_dispose,
        )
    } else {
        (
            "DisposableStack",
            heap.protos.disposable_stack_proto,
            "dispose",
            heap.well_known_symbols.dispose,
        )
    };
    let (adopt, defer, dispose, move_fn, use_fn, ctor): (
        NativeFn,
        NativeFn,
        NativeFn,
        NativeFn,
        NativeFn,
        NativeFn,
    ) = if is_async {
        (
            async_stack_adopt,
            async_stack_defer,
            async_stack_dispose_async,
            async_stack_move,
            async_stack_use,
            async_stack_ctor,
        )
    } else {
        (
            stack_adopt,
            stack_defer,
            stack_dispose,
            stack_move,
            stack_use,
            stack_ctor,
        )
    };
    heap.install_methods(
        proto,
        &[
            ("adopt", 2, adopt),
            ("defer", 1, defer),
            (dispose_name, 0, dispose),
            ("move", 0, move_fn),
            ("use", 1, use_fn),
        ],
    );
    let k_dispose = heap.intern(dispose_name);
    let dispose_fn = heap.get_object_prop(proto, k_dispose);
    heap.set_object_symbol_prop(proto, dispose_sym, dispose_fn);

    let getter: NativeFn = if is_async {
        async_stack_disposed
    } else {
        stack_disposed
    };
    let getter = JsValue::from_native_fn_id(heap.register_native_fn("get disposed", 0, getter));
    let k_disposed = PropKey::Str(heap.intern("disposed"));
    heap.object_define_own_property(
        proto,
        k_disposed,
        None,
        None,
        Some(getter),
        Some(JsValue::UNDEFINED),
        Some(false),
        Some(true),
    )
    .expect("built-in accessor property definition");
    let tag_key = PropKey::Sym(heap.well_known_symbols.to_string_tag);
    let tag = JsValue::from_str_id(heap.intern(name));
    heap.object_define_own_property(
        proto,
        tag_key,
        Some(tag),
        Some(false),
        None,
        None,
        Some(false),
        Some(true),
    )
    .expect("built-in data property definition");

    let ctor_obj = heap.alloc_object();
    let slots = NativeCallSlots {
        call: heap.register_native_fn(name, 0, throw_requires_new),
        construct: Some(heap.register_native_fn(name, 0, ctor)),
        is_constructor: true,
    };
    heap.init_builtin_function(ctor_obj, slots, Some(proto));
    heap.set_global(name, JsValue::from_obj_id(ctor_obj));
}

fn throw_requires_new(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error("Constructor requires 'new'"))
}

/// Allocates a stack in the `pending` state with the intrinsic prototype. The construct
/// path replaces the prototype with the one of `NewTarget`.
fn new_stack(heap: &mut Heap, is_async: bool) -> ObjId {
    let proto = if is_async {
        heap.protos.async_disposable_stack_proto
    } else {
        heap.protos.disposable_stack_proto
    };
    heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::DisposableStack(Box::new(DisposableStackState {
            is_async,
            ..DisposableStackState::default()
        })),
    )
}

fn stack_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(JsValue::from_obj_id(new_stack(heap, false)))
}

fn async_stack_ctor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(JsValue::from_obj_id(new_stack(heap, true)))
}

fn arg(args: &[JsValue], i: usize) -> JsValue {
    args.get(i).copied().unwrap_or(JsValue::UNDEFINED)
}

/// `RequireInternalSlot(this, [[DisposableState]])` or
/// `RequireInternalSlot(this, [[AsyncDisposableState]])`.
fn stack_state(
    heap: &mut Heap,
    this_val: JsValue,
    is_async: bool,
) -> JsResult<&mut DisposableStackState> {
    match this_val
        .as_obj_id()
        .and_then(|oid| heap.get_object_mut(oid).exotic_mut())
    {
        Some(ExoticObject::DisposableStack(state)) if state.is_async == is_async => Ok(state),
        _ => Err(JsError::type_error(if is_async {
            "Receiver is not an AsyncDisposableStack"
        } else {
            "Receiver is not a DisposableStack"
        })),
    }
}

/// Checks that `this_val` is a stack of the right kind in the `pending` state.
fn pending_stack_state(
    heap: &mut Heap,
    this_val: JsValue,
    is_async: bool,
) -> JsResult<&mut DisposableStackState> {
    let state = stack_state(heap, this_val, is_async)?;
    if state.disposed {
        return Err(JsError::reference_error(if is_async {
            "AsyncDisposableStack is already disposed"
        } else {
            "DisposableStack is already disposed"
        }));
    }
    Ok(state)
}

fn push_resource(
    heap: &mut Heap,
    this_val: JsValue,
    is_async: bool,
    resource: DisposableResource,
) -> JsResult<()> {
    stack_state(heap, this_val, is_async)?
        .resources
        .push(resource);
    heap.charge_heap(size_of::<DisposableResource>());
    Ok(())
}

/// `GetMethod(value, key)`.
fn get_method(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    value: JsValue,
    key: sje_value::SymId,
) -> JsResult<Option<JsValue>> {
    let method = heap.get_prop_key_invoker(invoker, value, PropKey::Sym(key))?;
    if method.is_nullish() {
        return Ok(None);
    }
    if !heap.is_callable_val(method) {
        return Err(JsError::type_error("Dispose method is not a function"));
    }
    Ok(Some(method))
}

/// `CreateDisposableResource(value, hint)` for a value that is not `null` or `undefined`.
fn create_resource(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    value: JsValue,
    is_async: bool,
) -> JsResult<DisposableResource> {
    if !value.is_object_like() {
        return Err(JsError::type_error("Disposable resource is not an object"));
    }
    // `GetDisposeMethod(value, hint)`.
    let mut sync_in_async = false;
    let mut method = None;
    if is_async {
        let sym = heap.well_known_symbols.async_dispose;
        method = get_method(heap, invoker, value, sym)?;
        sync_in_async = method.is_none();
    }
    if method.is_none() {
        let sym = heap.well_known_symbols.dispose;
        method = get_method(heap, invoker, value, sym)?;
    }
    let Some(method) = method else {
        return Err(JsError::type_error(if is_async {
            "Object is not disposable (missing Symbol.asyncDispose and Symbol.dispose methods)"
        } else {
            "Object is not disposable (missing Symbol.dispose method)"
        }));
    };
    Ok(DisposableResource {
        value,
        method,
        arg: None,
        sync_in_async,
    })
}

impl Heap {
    /// `AddDisposableResource` of a `using` or `await using` declaration: validates `value`,
    /// reads its dispose method once, and returns the record that [`Heap::dispose_resource`]
    /// takes. A `null` or `undefined` value has no record, so the result is `undefined`.
    pub fn add_disposable_resource(
        &mut self,
        invoker: &mut dyn JsInvoker,
        value: JsValue,
        is_async: bool,
    ) -> JsResult<JsValue> {
        if value.is_nullish() {
            return Ok(JsValue::UNDEFINED);
        }
        let resource = create_resource(self, invoker, value, is_async)?;
        let record = self.alloc_exotic_object(
            None,
            ExoticObject::DisposableStack(Box::new(DisposableStackState {
                is_async,
                disposed: false,
                resources: vec![resource],
            })),
        );
        self.charge_heap(size_of::<DisposableResource>());
        Ok(JsValue::from_obj_id(record))
    }

    /// Calls the dispose method that [`Heap::add_disposable_resource`] recorded and returns
    /// the value that an `await using` declaration awaits. A missing record, the record of
    /// a `null` or `undefined` value, gives `undefined`, and so does a synchronous
    /// `Symbol.dispose` method that stands in for a missing `Symbol.asyncDispose` method.
    pub fn dispose_resource(
        &mut self,
        invoker: &mut dyn JsInvoker,
        record: JsValue,
    ) -> JsResult<JsValue> {
        let resource = record
            .as_obj_id()
            .and_then(|oid| match self.get_object(oid).exotic() {
                Some(ExoticObject::DisposableStack(state)) => state.resources.first().copied(),
                _ => None,
            });
        let Some(resource) = resource else {
            return Ok(JsValue::UNDEFINED);
        };
        let result = call_resource(self, invoker, resource)?;
        Ok(if resource.sync_in_async {
            JsValue::UNDEFINED
        } else {
            result
        })
    }
}

fn use_impl(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    is_async: bool,
) -> JsResult<JsValue> {
    pending_stack_state(heap, this_val, is_async)?;
    let value = arg(args, 0);
    let resource = if value.is_nullish() {
        if !is_async {
            return Ok(value);
        }
        // An async stack keeps the resource, so that disposal awaits once.
        DisposableResource {
            value: JsValue::UNDEFINED,
            method: JsValue::UNDEFINED,
            arg: None,
            sync_in_async: false,
        }
    } else {
        create_resource(heap, invoker, value, is_async)?
    };
    push_resource(heap, this_val, is_async, resource)?;
    Ok(value)
}

fn adopt_impl(
    heap: &mut Heap,
    this_val: JsValue,
    args: &[JsValue],
    is_async: bool,
) -> JsResult<JsValue> {
    pending_stack_state(heap, this_val, is_async)?;
    let value = arg(args, 0);
    let on_dispose = arg(args, 1);
    if !heap.is_callable_val(on_dispose) {
        return Err(JsError::type_error("onDispose is not a function"));
    }
    let resource = DisposableResource {
        value: JsValue::UNDEFINED,
        method: on_dispose,
        arg: Some(value),
        sync_in_async: false,
    };
    push_resource(heap, this_val, is_async, resource)?;
    Ok(value)
}

fn defer_impl(
    heap: &mut Heap,
    this_val: JsValue,
    args: &[JsValue],
    is_async: bool,
) -> JsResult<JsValue> {
    pending_stack_state(heap, this_val, is_async)?;
    let on_dispose = arg(args, 0);
    if !heap.is_callable_val(on_dispose) {
        return Err(JsError::type_error("onDispose is not a function"));
    }
    let resource = DisposableResource {
        value: JsValue::UNDEFINED,
        method: on_dispose,
        arg: None,
        sync_in_async: false,
    };
    push_resource(heap, this_val, is_async, resource)?;
    Ok(JsValue::UNDEFINED)
}

fn move_impl(heap: &mut Heap, this_val: JsValue, is_async: bool) -> JsResult<JsValue> {
    pending_stack_state(heap, this_val, is_async)?;
    let new_oid = new_stack(heap, is_async);
    let state = stack_state(heap, this_val, is_async)?;
    let resources = std::mem::take(&mut state.resources);
    state.disposed = true;
    if let Some(ExoticObject::DisposableStack(new_state)) =
        heap.get_object_mut(new_oid).exotic_mut()
    {
        new_state.resources = resources;
    }
    Ok(JsValue::from_obj_id(new_oid))
}

fn disposed_impl(heap: &mut Heap, this_val: JsValue, is_async: bool) -> JsResult<JsValue> {
    Ok(JsValue::from_bool(
        stack_state(heap, this_val, is_async)?.disposed,
    ))
}

/// Calls the dispose method of `resource`, keeping its values rooted during the call.
fn call_resource(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    resource: DisposableResource,
) -> JsResult<JsValue> {
    let mark = heap.temp_roots_mark();
    heap.push_temp_root(resource.value);
    heap.push_temp_root(resource.method);
    let res = match resource.arg {
        Some(a) => {
            heap.push_temp_root(a);
            invoker.invoke(heap, resource.method, resource.value, &[a])
        }
        None => invoker.invoke(heap, resource.method, resource.value, &[]),
    };
    heap.truncate_temp_roots(mark);
    res
}

/// Combines the error `err` of a disposal with the error `prev` of the earlier
/// completion into a `SuppressedError`, as in `DisposeResources`.
fn chain_error(heap: &mut Heap, err: JsValue, prev: Option<JsValue>) -> JsValue {
    match prev {
        Some(prev) => heap.alloc_suppressed_error(err, prev, None),
        None => err,
    }
}

fn pop_resource(heap: &mut Heap, stack: JsValue, is_async: bool) -> Option<DisposableResource> {
    stack_state(heap, stack, is_async).ok()?.resources.pop()
}

/// `DisposableStack.prototype.dispose()`: `DisposeResources` with sync-dispose hints.
fn stack_dispose(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let state = stack_state(heap, this_val, false)?;
    if state.disposed {
        return Ok(JsValue::UNDEFINED);
    }
    state.disposed = true;
    let mark = heap.temp_roots_mark();
    let mut completion = None;
    // The stack is disposed, so no resource is added during the loop.
    while let Some(resource) = pop_resource(heap, this_val, false) {
        if let Err(e) = call_resource(heap, invoker, resource) {
            let err = error_to_js_value(heap, e);
            let err = chain_error(heap, err, completion);
            heap.push_temp_root(err);
            completion = Some(err);
        }
    }
    heap.truncate_temp_roots(mark);
    match completion {
        Some(err) => Err(JsError::Thrown(err)),
        None => Ok(JsValue::UNDEFINED),
    }
}

fn stack_use(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    use_impl(h, inv, t, a, false)
}

fn async_stack_use(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    use_impl(h, inv, t, a, true)
}

fn stack_adopt(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    adopt_impl(h, t, a, false)
}

fn async_stack_adopt(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    adopt_impl(h, t, a, true)
}

fn stack_defer(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    defer_impl(h, t, a, false)
}

fn async_stack_defer(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    defer_impl(h, t, a, true)
}

fn stack_move(h: &mut Heap, _: &mut dyn JsInvoker, t: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    move_impl(h, t, false)
}

fn async_stack_move(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    move_impl(h, t, true)
}

fn stack_disposed(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    disposed_impl(h, t, false)
}

fn async_stack_disposed(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    disposed_impl(h, t, true)
}

// ----------------------------------------------------------------------------
// AsyncDisposableStack.prototype.disposeAsync
// ----------------------------------------------------------------------------

const K_PROMISE: &str = "__promise__";
const K_STACK: &str = "__stack__";
const K_ERROR: &str = "__error__";
const K_HAS_ERROR: &str = "__has_error__";
const K_NEEDS_AWAIT: &str = "__needs_await__";
const K_HAS_AWAITED: &str = "__has_awaited__";

fn state_get(heap: &mut Heap, state: ObjId, key: &str) -> JsValue {
    let k = heap.intern(key);
    heap.get_object_prop(state, k)
}

fn state_set(heap: &mut Heap, state: ObjId, key: &str, value: JsValue) {
    let k = heap.intern(key);
    heap.set_object_prop(state, k, value);
}

fn state_flag(heap: &mut Heap, state: ObjId, key: &str) -> bool {
    state_get(heap, state, key) == JsValue::TRUE
}

/// `AsyncDisposableStack.prototype.disposeAsync()`. Returns a promise and never throws.
fn async_stack_dispose_async(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let pid = heap.alloc_promise();
    let mark = heap.push_gc_root(JsValue::from_obj_id(pid));
    match stack_state(heap, this_val, true) {
        Err(e) => {
            let reason = error_to_js_value(heap, e);
            heap.reject_promise(pid, reason);
        }
        Ok(state) if state.disposed => heap.fulfill_promise_direct(pid, JsValue::UNDEFINED),
        Ok(state) => {
            state.disposed = true;
            let st = heap.alloc_object_with_proto(None);
            heap.push_gc_root(JsValue::from_obj_id(st));
            state_set(heap, st, K_PROMISE, JsValue::from_obj_id(pid));
            state_set(heap, st, K_STACK, this_val);
            if let Err(e) = dispose_step(heap, invoker, st) {
                let reason = error_to_js_value(heap, e);
                heap.reject_promise(pid, reason);
            }
        }
    }
    heap.truncate_gc_roots(mark);
    Ok(JsValue::from_obj_id(pid))
}

/// Records the error `err` of a disposal in the completion of the state `st`.
fn record_error(heap: &mut Heap, st: ObjId, err: JsValue) {
    let prev = state_flag(heap, st, K_HAS_ERROR).then(|| state_get(heap, st, K_ERROR));
    let mark = heap.push_gc_root(err);
    let err = chain_error(heap, err, prev);
    state_set(heap, st, K_ERROR, err);
    state_set(heap, st, K_HAS_ERROR, JsValue::TRUE);
    heap.truncate_gc_roots(mark);
}

/// Runs the loop of `DisposeResources` until the next `Await` or the end.
fn dispose_step(heap: &mut Heap, invoker: &mut dyn JsInvoker, st: ObjId) -> JsResult<()> {
    let stack = state_get(heap, st, K_STACK);
    while let Some(resource) = pop_resource(heap, stack, true) {
        if resource.method.is_undefined() {
            state_set(heap, st, K_NEEDS_AWAIT, JsValue::TRUE);
            continue;
        }
        let awaited = match call_resource(heap, invoker, resource) {
            // The result of a `Symbol.dispose` method is not awaited, but the promise of
            // the function that wraps the method is.
            Ok(_) if resource.sync_in_async => Ok(JsValue::UNDEFINED),
            Ok(result) => Ok(result),
            Err(e) if resource.sync_in_async => {
                let reason = error_to_js_value(heap, e);
                let mark = heap.push_gc_root(reason);
                let rejected = heap.alloc_promise();
                heap.reject_promise(rejected, reason);
                heap.truncate_gc_roots(mark);
                Ok(JsValue::from_obj_id(rejected))
            }
            Err(e) => Err(e),
        };
        let res = awaited.and_then(|v| {
            state_set(heap, st, K_HAS_AWAITED, JsValue::TRUE);
            let mark = heap.push_gc_root(v);
            let res = await_value(heap, invoker, st, v, on_disposed, on_dispose_rejected);
            heap.truncate_gc_roots(mark);
            res
        });
        match res {
            Ok(()) => return Ok(()),
            Err(e) => {
                let err = error_to_js_value(heap, e);
                record_error(heap, st, err);
            }
        }
    }
    if state_flag(heap, st, K_NEEDS_AWAIT) && !state_flag(heap, st, K_HAS_AWAITED) {
        state_set(heap, st, K_HAS_AWAITED, JsValue::TRUE);
        return await_value(
            heap,
            invoker,
            st,
            JsValue::UNDEFINED,
            on_finished,
            on_finished,
        );
    }
    finish(heap, invoker, st)
}

/// Settles the promise of `disposeAsync` with the completion of the state `st`.
fn finish(heap: &mut Heap, invoker: &mut dyn JsInvoker, st: ObjId) -> JsResult<()> {
    let Some(pid) = state_get(heap, st, K_PROMISE).as_obj_id() else {
        return Ok(());
    };
    if state_flag(heap, st, K_HAS_ERROR) {
        let err = state_get(heap, st, K_ERROR);
        heap.reject_promise(pid, err);
        return Ok(());
    }
    heap.resolve_promise(invoker, pid, JsValue::UNDEFINED)
}

/// `Await(v)`: continues with `on_fulfilled` or `on_rejected` and the settled value.
fn await_value(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    st: ObjId,
    v: JsValue,
    on_fulfilled: NativeFn,
    on_rejected: NativeFn,
) -> JsResult<()> {
    let p = heap.promise_resolve_value(invoker, v)?;
    let mark = heap.push_gc_root(JsValue::from_obj_id(p));
    let on_fulfilled = alloc_closure(heap, on_fulfilled, st, 1);
    heap.push_gc_root(on_fulfilled);
    let on_rejected = alloc_closure(heap, on_rejected, st, 1);
    heap.push_gc_root(on_rejected);
    let target_promise = heap.alloc_promise();
    heap.attach_promise_reaction(
        p,
        PromiseReaction::Then {
            on_fulfilled: Some(on_fulfilled),
            on_rejected: Some(on_rejected),
            target_promise,
        },
    );
    heap.truncate_gc_roots(mark);
    Ok(())
}

/// Runs a continuation of `disposeAsync`. An abrupt completion rejects its promise.
fn continue_with(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    st: JsValue,
    f: impl FnOnce(&mut Heap, &mut dyn JsInvoker, ObjId) -> JsResult<()>,
) -> JsResult<JsValue> {
    let Some(st) = st.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let mark = heap.push_gc_root(JsValue::from_obj_id(st));
    if let Err(e) = f(heap, invoker, st) {
        let reason = error_to_js_value(heap, e);
        if let Some(pid) = state_get(heap, st, K_PROMISE).as_obj_id() {
            heap.reject_promise(pid, reason);
        }
    }
    heap.truncate_gc_roots(mark);
    Ok(JsValue::UNDEFINED)
}

fn on_disposed(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    st: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    continue_with(heap, invoker, st, dispose_step)
}

fn on_dispose_rejected(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    st: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let reason = arg(args, 0);
    continue_with(heap, invoker, st, |heap, invoker, st| {
        record_error(heap, st, reason);
        dispose_step(heap, invoker, st)
    })
}

fn on_finished(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    st: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    continue_with(heap, invoker, st, finish)
}
