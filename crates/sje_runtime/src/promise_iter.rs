//! ECMAScript Iteration protocol, ES2025 Iterator helpers, Generators,
//! Promises, AggregateError, and FIFO microtask queue.

use std::collections::VecDeque;
use std::rc::Rc;

use sje_value::{ArrId, JsValue, MapId, NativeFnId, ObjId, SetId, StrId, SymId};

use crate::{
    error::{JsError, JsResult},
    exotic::{
        ExoticObject, GeneratorResumeKind, GeneratorStatus, IterKind, IteratorHelperState,
        Microtask, PromiseReaction, PromiseState, PromiseStatus,
    },
    heap::{Heap, IteratorKindNextFns, JsInvoker, NativeCallSlots, NativeFn, PropKey, PropKind},
};

mod join;

/// Adds one key and value entry to a collection for
/// [`Heap::add_entries_from_iterable`].
pub type AddEntry<'a> =
    dyn FnMut(&mut Heap, &mut dyn JsInvoker, JsValue, JsValue) -> JsResult<()> + 'a;

pub use crate::exotic::IteratorRecord;

mod chunking;
mod concat;
mod includes;
mod zip;

/// Creates an `{ value, done }` IteratorResult object.
fn to_length_f64(n: f64) -> u64 {
    const MAX_SAFE_INTEGER: u64 = (1u64 << 53) - 1;
    if n.is_nan() || n <= 0.0 {
        0
    } else if n >= MAX_SAFE_INTEGER as f64 {
        MAX_SAFE_INTEGER
    } else {
        n.trunc() as u64
    }
}

pub fn make_iter_result(heap: &mut Heap, value: JsValue, done: bool) -> JsValue {
    let obj = heap.alloc_object_with_capacity(2);
    let k_val = heap.intern("value");
    let k_done = heap.intern("done");
    heap.set_object_prop(obj, k_val, value);
    heap.set_object_prop(obj, k_done, JsValue::from_bool(done));
    JsValue::from_obj_id(obj)
}

/// Converts a `JsError` into the JavaScript error value to pass to rejection / catch handlers.
pub fn error_to_js_value(heap: &mut Heap, err: JsError) -> JsValue {
    match err {
        JsError::Thrown(v) => v,
        JsError::Runtime { kind, message } => heap.runtime_error_value(kind, message),
    }
}

/// Installs `Promise`, `queueMicrotask`, `Iterator`, `Generator.prototype`,
/// `AsyncGenerator.prototype`, and `[Symbol.iterator]` on built-in prototypes.
#[cold]
pub fn install_promise_and_iter_builtins(heap: &mut Heap) {
    // --- Iterator, Iterator.prototype & the built-in iterator prototypes ---
    install_iterator_builtins(heap);
    let sym_iter = heap.well_known_symbols.iterator;

    // AsyncIterator.prototype
    let async_iter_proto = heap.protos.async_iterator_proto;
    let sym_async_iter = heap.well_known_symbols.async_iterator;
    let async_self_fn = heap.register_native_fn("[Symbol.asyncIterator]", 0, return_this);
    heap.set_object_symbol_prop(
        async_iter_proto,
        sym_async_iter,
        JsValue::from_native_fn_id(async_self_fn),
    );

    // %AsyncFromSyncIteratorPrototype% (inherits from AsyncIterator.prototype)
    let afs_proto = heap.protos.async_from_sync_iterator_proto;
    install_method(heap, afs_proto, "next", 1, async_from_sync_iterator_next);
    install_method(
        heap,
        afs_proto,
        "return",
        1,
        async_from_sync_iterator_return,
    );
    install_method(heap, afs_proto, "throw", 1, async_from_sync_iterator_throw);

    // Generator.prototype (inherits from Iterator.prototype)
    let gen_proto = heap.protos.generator_proto;
    install_method(heap, gen_proto, "next", 1, generator_next);
    install_method(heap, gen_proto, "return", 1, generator_return);
    install_method(heap, gen_proto, "throw", 1, generator_throw);
    let gen_tag = JsValue::from_str_id(heap.intern("Generator"));
    let tag_key = PropKey::Sym(heap.well_known_symbols.to_string_tag);
    define_builtin_data(heap, gen_proto, tag_key, gen_tag, false, true);

    // AsyncGenerator.prototype (inherits from AsyncIterator.prototype)
    let agen_proto = heap.protos.async_generator_proto;
    install_method(heap, agen_proto, "next", 1, async_generator_next);
    install_method(heap, agen_proto, "return", 1, async_generator_return);
    install_method(heap, agen_proto, "throw", 1, async_generator_throw);

    // Built-in collection iterators on prototypes & fast method tables
    let arr_values = heap.register_native_fn("values", 0, array_values);
    let arr_keys = heap.register_native_fn("keys", 0, array_keys);
    let arr_entries = heap.register_native_fn("entries", 0, array_entries);
    let k_values = heap.intern("values");
    let k_keys = heap.intern("keys");
    let k_entries = heap.intern("entries");
    heap.array_methods.insert(k_values, arr_values);
    heap.array_methods.insert(k_keys, arr_keys);
    heap.array_methods.insert(k_entries, arr_entries);
    let arr_proto = heap.protos.array_proto;
    heap.set_object_prop(arr_proto, k_values, JsValue::from_native_fn_id(arr_values));
    heap.set_object_prop(arr_proto, k_keys, JsValue::from_native_fn_id(arr_keys));
    heap.set_object_prop(
        arr_proto,
        k_entries,
        JsValue::from_native_fn_id(arr_entries),
    );
    heap.set_object_symbol_prop(arr_proto, sym_iter, JsValue::from_native_fn_id(arr_values));
    heap.builtin_iter_fns.arr_values = Some(arr_values);

    let str_iter = heap.register_native_fn("[Symbol.iterator]", 0, string_iterator);
    let str_proto = heap.protos.string_proto;
    heap.set_object_symbol_prop(str_proto, sym_iter, JsValue::from_native_fn_id(str_iter));
    heap.builtin_iter_fns.str_iter = Some(str_iter);

    let map_entries = heap.register_native_fn("entries", 0, map_entries_iter);
    let map_keys = heap.register_native_fn("keys", 0, map_keys_iter);
    let map_values = heap.register_native_fn("values", 0, map_values_iter);
    heap.map_methods.insert(k_entries, map_entries);
    heap.map_methods.insert(k_keys, map_keys);
    heap.map_methods.insert(k_values, map_values);
    let map_proto = heap.protos.map_proto;
    heap.set_object_prop(
        map_proto,
        k_entries,
        JsValue::from_native_fn_id(map_entries),
    );
    heap.set_object_prop(map_proto, k_keys, JsValue::from_native_fn_id(map_keys));
    heap.set_object_prop(map_proto, k_values, JsValue::from_native_fn_id(map_values));
    heap.set_object_symbol_prop(map_proto, sym_iter, JsValue::from_native_fn_id(map_entries));
    heap.builtin_iter_fns.map_entries = Some(map_entries);

    let set_values = heap.register_native_fn("values", 0, set_values_iter);
    let set_entries = heap.register_native_fn("entries", 0, set_entries_iter);
    heap.set_methods.insert(k_values, set_values);
    heap.set_methods.insert(k_keys, set_values);
    heap.set_methods.insert(k_entries, set_entries);
    let set_proto = heap.protos.set_proto;
    heap.set_object_prop(set_proto, k_values, JsValue::from_native_fn_id(set_values));
    heap.set_object_prop(set_proto, k_keys, JsValue::from_native_fn_id(set_values));
    heap.set_object_prop(
        set_proto,
        k_entries,
        JsValue::from_native_fn_id(set_entries),
    );
    heap.set_object_symbol_prop(set_proto, sym_iter, JsValue::from_native_fn_id(set_values));
    heap.builtin_iter_fns.set_values = Some(set_values);

    // --- Promise & Promise.prototype ---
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

    // --- queueMicrotask ---
    let qm_fn = heap.register_native_fn("queueMicrotask", 1, builtin_queue_microtask);
    heap.set_global("queueMicrotask", JsValue::from_native_fn_id(qm_fn));
}

#[inline(always)]
fn install_method(
    heap: &mut Heap,
    obj: ObjId,
    name: &str,
    arity: u16,
    func: crate::heap::NativeFn,
) {
    heap.install_method(obj, name, arity, func);
}

fn return_this(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(this_val)
}

// ============================================================================
// Core Promise Runtime & Microtask Queue
// ============================================================================

impl Heap {
    /// Allocates a new pending `Promise` exotic object.
    pub fn alloc_promise(&mut self) -> ObjId {
        let proto = self.protos.promise_proto;
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::Promise(Box::new(PromiseState::pending())),
        )
    }

    /// Creates a `(resolve, reject)` pair of callable exotic resolver objects for `promise_id`.
    pub fn create_promise_resolvers(&mut self, promise_id: ObjId) -> (JsValue, JsValue) {
        let flag = self.alloc_object();
        let k_done = self.intern("done");
        self.set_object_prop(flag, k_done, JsValue::FALSE);

        let res_obj = self.alloc_exotic_object(
            Some(self.protos.function_proto),
            ExoticObject::PromiseResolver {
                promise_id,
                is_reject: false,
                already_resolved: flag,
            },
        );

        let rej_obj = self.alloc_exotic_object(
            Some(self.protos.function_proto),
            ExoticObject::PromiseResolver {
                promise_id,
                is_reject: true,
                already_resolved: flag,
            },
        );

        (JsValue::from_obj_id(res_obj), JsValue::from_obj_id(rej_obj))
    }

    /// Returns `true` if `val` is a `Promise` exotic object.
    #[inline]
    pub fn is_promise(&self, val: JsValue) -> bool {
        val.as_obj_id().is_some_and(|oid| {
            matches!(
                self.get_object(oid).exotic(),
                Some(ExoticObject::Promise(_))
            )
        })
    }

    /// Resolves `promise_id` with `value`, unwrapping native promises and thenables per ECMA-262.
    pub fn resolve_promise(
        &mut self,
        invoker: &mut dyn JsInvoker,
        promise_id: ObjId,
        value: JsValue,
    ) -> JsResult<()> {
        if value == JsValue::from_obj_id(promise_id) {
            let err = JsError::type_error("Chaining cycle detected for promise");
            let err_val = error_to_js_value(self, err);
            self.reject_promise(promise_id, err_val);
            return Ok(());
        }

        // Fast path: resolving with another native Promise.
        if let Some(other_oid) = value.as_obj_id()
            && matches!(
                self.get_object(other_oid).exotic(),
                Some(ExoticObject::Promise(_))
            )
        {
            let (res_fn, rej_fn) = self.create_promise_resolvers(promise_id);
            let dummy = self.alloc_promise();
            self.attach_promise_reaction(
                other_oid,
                PromiseReaction::Then {
                    on_fulfilled: Some(res_fn),
                    on_rejected: Some(rej_fn),
                    target_promise: dummy,
                },
            );
            return Ok(());
        }

        // Generic thenable check for non-Promise objects.
        if value.is_object_like() {
            let k_then = self.intern("then");
            let root_mark = self.temp_roots_mark();
            self.push_temp_root(JsValue::from_obj_id(promise_id));
            self.push_temp_root(value);
            let then_res = self.get_property_invoker(invoker, value, k_then);
            self.truncate_temp_roots(root_mark);
            match then_res {
                Ok(then_fn) if self.is_callable_val(then_fn) => {
                    let (res_fn, rej_fn) = self.create_promise_resolvers(promise_id);
                    self.enqueue_microtask(Microtask::Invoke {
                        callee: then_fn,
                        this_val: value,
                        args: vec![res_fn, rej_fn],
                    });
                    return Ok(());
                }
                Ok(_) => {}
                Err(e) => {
                    let err_val = error_to_js_value(self, e);
                    self.reject_promise(promise_id, err_val);
                    return Ok(());
                }
            }
        }

        self.fulfill_promise_direct(promise_id, value);
        Ok(())
    }

    /// Directly fulfills a pending `promise_id` with non-thenable `value` and schedules reactions.
    pub fn fulfill_promise_direct(&mut self, promise_id: ObjId, value: JsValue) {
        let reactions = {
            let Some(ExoticObject::Promise(p)) = self.get_object_mut(promise_id).exotic_mut()
            else {
                return;
            };
            if !matches!(p.status, PromiseStatus::Pending) {
                return;
            }
            p.status = PromiseStatus::Fulfilled(value);
            std::mem::take(&mut p.reactions)
        };
        for reaction in reactions {
            self.enqueue_microtask(Microtask::PromiseReaction {
                promise_id,
                reaction,
            });
        }
    }

    /// Rejects a pending `promise_id` with `reason` and schedules reactions.
    pub fn reject_promise(&mut self, promise_id: ObjId, reason: JsValue) {
        let reactions = {
            let Some(ExoticObject::Promise(p)) = self.get_object_mut(promise_id).exotic_mut()
            else {
                return;
            };
            if !matches!(p.status, PromiseStatus::Pending) {
                return;
            }
            p.status = PromiseStatus::Rejected(reason);
            std::mem::take(&mut p.reactions)
        };
        for reaction in reactions {
            self.enqueue_microtask(Microtask::PromiseReaction {
                promise_id,
                reaction,
            });
        }
    }

    /// Attaches a reaction to `promise_id`, enqueueing immediately if already settled.
    pub fn attach_promise_reaction(&mut self, promise_id: ObjId, reaction: PromiseReaction) {
        let is_pending = {
            let Some(ExoticObject::Promise(p)) = self.get_object_mut(promise_id).exotic_mut()
            else {
                return;
            };
            p.handled = true;
            if matches!(p.status, PromiseStatus::Pending) {
                p.reactions.push(reaction);
                return;
            }
            false
        };
        if !is_pending {
            self.enqueue_microtask(Microtask::PromiseReaction {
                promise_id,
                reaction,
            });
        }
    }

    /// Wraps `val` in a resolved Promise (`Promise.resolve(val)` semantics).
    pub fn promise_resolve_value(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> JsResult<ObjId> {
        if let Some(oid) = val.as_obj_id()
            && matches!(
                self.get_object(oid).exotic(),
                Some(ExoticObject::Promise(_))
            )
        {
            return Ok(oid);
        }
        let p = self.alloc_promise();
        self.resolve_promise(invoker, p, val)?;
        Ok(p)
    }

    /// Settles any `Atomics.waitAsync` waiters whose deadline has expired with `"timed-out"`.
    pub fn sweep_expired_atomic_waiters(&mut self) {
        if self.atomic_waiters.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        let mut expired = Vec::new();
        self.atomic_waiters.retain(|w| {
            if w.deadline.is_some_and(|d| d <= now) {
                expired.push(w.promise);
                false
            } else {
                true
            }
        });
        if !expired.is_empty() {
            let timed_out = JsValue::from_str_id(self.intern("timed-out"));
            for p in expired {
                self.fulfill_promise_direct(p, timed_out);
            }
        }
    }

    pub(crate) fn enqueue_microtask(&mut self, task: Microtask) {
        self.charge_heap(size_of::<Microtask>());
        self.microtasks.push_back(task);
    }

    /// Returns `true` if queued microtasks or pending `Atomics.waitAsync` waiters
    /// require checkpoint processing.
    #[inline]
    pub fn has_pending_microtask_work(&self) -> bool {
        !self.microtasks.is_empty() || !self.atomic_waiters.is_empty()
    }

    /// Drains all queued microtasks in strict FIFO order.
    pub fn drain_microtasks(&mut self, invoker: &mut dyn JsInvoker) -> JsResult<()> {
        self.check_execution()?;
        self.sweep_expired_atomic_waiters();
        loop {
            let Some(task) = self.microtasks.pop_front() else {
                self.sweep_expired_atomic_waiters();
                if self.microtasks.is_empty() {
                    break;
                }
                continue;
            };
            self.before_microtask()?;
            let root_mark = self.root_microtask(&task);
            let res = self.run_microtask(invoker, task);
            self.truncate_gc_roots(root_mark);
            self.check_execution()?;
            res?;
        }
        self.check_execution()
    }

    fn root_microtask(&mut self, task: &Microtask) -> usize {
        match task {
            Microtask::Invoke {
                callee,
                this_val,
                args,
            } => {
                let mark = self.push_gc_roots(&[*callee, *this_val]);
                self.push_gc_roots(args);
                mark
            }
            Microtask::PromiseReaction {
                promise_id,
                reaction,
            } => {
                let mark = self.push_gc_root(JsValue::from_obj_id(*promise_id));
                match reaction {
                    PromiseReaction::Then {
                        on_fulfilled,
                        on_rejected,
                        target_promise,
                    } => {
                        if let Some(f) = on_fulfilled {
                            self.push_gc_root(*f);
                        }
                        if let Some(f) = on_rejected {
                            self.push_gc_root(*f);
                        }
                        self.push_gc_root(JsValue::from_obj_id(*target_promise));
                    }
                    PromiseReaction::ResumeAsync {
                        gen_obj,
                        promise_id: target_promise,
                    }
                    | PromiseReaction::AsyncGenReturn {
                        gen_obj,
                        promise_id: target_promise,
                    } => {
                        self.push_gc_roots(&[
                            JsValue::from_obj_id(*gen_obj),
                            JsValue::from_obj_id(*target_promise),
                        ]);
                    }
                }
                mark
            }
        }
    }

    fn run_microtask(&mut self, invoker: &mut dyn JsInvoker, task: Microtask) -> JsResult<()> {
        match task {
            Microtask::Invoke {
                callee,
                this_val,
                args,
            } => {
                // For thenable calls (`then(resolve, reject)`), synchronous throw rejects via args[1].
                if let Err(e) = invoker.invoke(self, callee, this_val, &args)
                    && args.len() >= 2
                    && self.is_callable_val(args[1])
                {
                    let ev = error_to_js_value(self, e);
                    let _ = invoker.invoke(self, args[1], JsValue::UNDEFINED, &[ev]);
                }
            }
            Microtask::PromiseReaction {
                promise_id,
                reaction,
            } => {
                let status = match self.get_object(promise_id).exotic() {
                    Some(ExoticObject::Promise(p)) => p.status,
                    _ => return Ok(()),
                };
                match reaction {
                    PromiseReaction::Then {
                        on_fulfilled,
                        on_rejected,
                        target_promise,
                    } => match status {
                        PromiseStatus::Fulfilled(val) => {
                            if let Some(handler) = on_fulfilled {
                                match invoker.invoke(self, handler, JsValue::UNDEFINED, &[val]) {
                                    Ok(res) => {
                                        self.resolve_promise(invoker, target_promise, res)?
                                    }
                                    Err(e) => {
                                        let ev = error_to_js_value(self, e);
                                        self.reject_promise(target_promise, ev);
                                    }
                                }
                            } else {
                                self.resolve_promise(invoker, target_promise, val)?;
                            }
                        }
                        PromiseStatus::Rejected(reason) => {
                            if let Some(handler) = on_rejected {
                                match invoker.invoke(self, handler, JsValue::UNDEFINED, &[reason]) {
                                    Ok(res) => {
                                        self.resolve_promise(invoker, target_promise, res)?
                                    }
                                    Err(e) => {
                                        let ev = error_to_js_value(self, e);
                                        self.reject_promise(target_promise, ev);
                                    }
                                }
                            } else {
                                self.reject_promise(target_promise, reason);
                            }
                        }
                        PromiseStatus::Pending => {}
                    },
                    PromiseReaction::ResumeAsync {
                        gen_obj,
                        promise_id: target_promise,
                    } => match status {
                        PromiseStatus::Fulfilled(val) => {
                            invoker.resume_async(self, gen_obj, target_promise, val, false)?;
                        }
                        PromiseStatus::Rejected(reason) => {
                            invoker.resume_async(self, gen_obj, target_promise, reason, true)?;
                        }
                        PromiseStatus::Pending => {}
                    },
                    PromiseReaction::AsyncGenReturn {
                        gen_obj,
                        promise_id: target_promise,
                    } => match status {
                        PromiseStatus::Fulfilled(val) => {
                            invoker.finish_async_gen_return(
                                self,
                                gen_obj,
                                target_promise,
                                val,
                                false,
                            )?;
                        }
                        PromiseStatus::Rejected(reason) => {
                            invoker.finish_async_gen_return(
                                self,
                                gen_obj,
                                target_promise,
                                reason,
                                true,
                            )?;
                        }
                        PromiseStatus::Pending => {}
                    },
                }
            }
        }
        Ok(())
    }

    // ========================================================================
    // Core Iteration Protocol Helpers
    // ========================================================================

    /// Allocates an array/array-like iterator.
    pub fn alloc_array_iterator(&mut self, target: JsValue, kind: IterKind) -> ObjId {
        let proto = self.protos.iterator_kind_protos.array;
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::ArrayIterator {
                target,
                index: 0,
                kind,
            },
        )
    }

    /// Allocates a RegExp String Iterator over the already collected `matches` array.
    pub fn alloc_regexp_string_iterator(&mut self, matches: JsValue) -> ObjId {
        let proto = self.protos.iterator_kind_protos.regexp_string;
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::ArrayIterator {
                target: matches,
                index: 0,
                kind: IterKind::Values,
            },
        )
    }

    /// Allocates a Unicode code-point string iterator.
    pub fn alloc_string_iterator(&mut self, target: StrId) -> ObjId {
        let proto = self.protos.iterator_kind_protos.string;
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::StringIterator {
                target,
                byte_offset: 0,
            },
        )
    }

    /// Allocates a Map iterator.
    pub fn alloc_map_iterator(&mut self, target: MapId, kind: IterKind) -> ObjId {
        let proto = self.protos.iterator_kind_protos.map;
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::MapIterator {
                target,
                index: 0,
                kind,
            },
        )
    }

    /// Allocates a Set iterator.
    pub fn alloc_set_iterator(&mut self, target: SetId, kind: IterKind) -> ObjId {
        let proto = self.protos.iterator_kind_protos.set;
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::SetIterator {
                target,
                index: 0,
                kind,
            },
        )
    }

    /// Obtains an iterator for `iterable` per ECMA-262 `GetIterator`.
    pub fn get_iterator(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iterable: JsValue,
        is_async: bool,
    ) -> JsResult<JsValue> {
        if is_async {
            let sym_async = self.well_known_symbols.async_iterator;
            let async_method = self.get_symbol_method(invoker, iterable, sym_async)?;
            if !async_method.is_undefined() && !async_method.is_null() {
                if !self.is_callable_val(async_method) {
                    return Err(JsError::type_error("@@asyncIterator is not a function"));
                }
                let iter = invoker.invoke(self, async_method, iterable, &[])?;
                if !iter.is_object_like() {
                    return Err(JsError::type_error("Async iterator must be an object"));
                }
                return Ok(iter);
            }
            // Fall back to a sync iterator wrapped by `CreateAsyncFromSyncIterator`.
            let sync_iter = self.get_iterator(invoker, iterable, false)?;
            return self.create_async_from_sync_iterator(invoker, sync_iter);
        }

        // Fast paths for built-in iterables when neither instance nor prototype
        // has overridden `Symbol.iterator`.
        let sym_iter = self.well_known_symbols.iterator;
        if let Some(aid) = iterable.as_arr_id() {
            let has_own = self
                .get_array(aid)
                .extra_props
                .is_some_and(|e| self.has_own_object_symbol_prop(e, sym_iter));
            if !has_own
                && self.is_builtin_proto_symbol_fn(
                    self.protos.array_proto,
                    sym_iter,
                    self.builtin_iter_fns.arr_values,
                )
            {
                let it = self.alloc_array_iterator(iterable, IterKind::Values);
                return Ok(JsValue::from_obj_id(it));
            }
        } else if let Some(sid) = iterable.as_str_id() {
            if self.is_builtin_proto_symbol_fn(
                self.protos.string_proto,
                sym_iter,
                self.builtin_iter_fns.str_iter,
            ) {
                let it = self.alloc_string_iterator(sid);
                return Ok(JsValue::from_obj_id(it));
            }
        } else if let Some(mid) = iterable.as_map_id() {
            if self.is_builtin_proto_symbol_fn(
                self.protos.map_proto,
                sym_iter,
                self.builtin_iter_fns.map_entries,
            ) {
                let it = self.alloc_map_iterator(mid, IterKind::Entries);
                return Ok(JsValue::from_obj_id(it));
            }
        } else if let Some(set_id) = iterable.as_set_id()
            && self.is_builtin_proto_symbol_fn(
                self.protos.set_proto,
                sym_iter,
                self.builtin_iter_fns.set_values,
            )
        {
            let it = self.alloc_set_iterator(set_id, IterKind::Values);
            return Ok(JsValue::from_obj_id(it));
        }

        let method = self.get_symbol_method(invoker, iterable, sym_iter)?;
        if !self.is_callable_val(method) {
            return Err(JsError::type_error("Value is not iterable"));
        }
        let iter = invoker.invoke(self, method, iterable, &[])?;
        if !iter.is_object_like() {
            return Err(JsError::type_error("Iterator result is not an object"));
        }
        Ok(iter)
    }

    /// Wraps `sync_iter` per ECMA-262 `CreateAsyncFromSyncIterator`, reading its
    /// `next` method once.
    fn create_async_from_sync_iterator(
        &mut self,
        invoker: &mut dyn JsInvoker,
        sync_iter: JsValue,
    ) -> JsResult<JsValue> {
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(sync_iter);
        let k_next = self.intern("next");
        let next_res = self.get_property_invoker(invoker, sync_iter, k_next);
        self.truncate_temp_roots(root_mark);
        let next_method = next_res?;
        let proto = self.protos.async_from_sync_iterator_proto;
        let oid = self.alloc_exotic_object(
            Some(proto),
            ExoticObject::AsyncFromSyncIterator {
                iterator: sync_iter,
                next_method,
            },
        );
        Ok(JsValue::from_obj_id(oid))
    }

    #[inline]
    fn is_builtin_proto_symbol_fn(
        &self,
        proto: ObjId,
        sym: SymId,
        expected: Option<NativeFnId>,
    ) -> bool {
        let Some(expected_id) = expected else {
            return false;
        };
        let Some(rare) = self.get_object(proto).rare() else {
            return false;
        };
        let Some(&val) = rare.symbol_props.as_ref().and_then(|m| m.get(&sym)) else {
            return false;
        };
        if val != JsValue::from_native_fn_id(expected_id) {
            return false;
        }
        rare.attrs
            .as_ref()
            .and_then(|a| a.get(&PropKey::Sym(sym)))
            .is_none_or(|attrs| matches!(attrs.kind, PropKind::Data { .. }))
    }

    #[inline]
    fn is_builtin_proto_str_fn(
        &self,
        proto: ObjId,
        key: Option<StrId>,
        expected: Option<NativeFnId>,
    ) -> bool {
        let (Some(key), Some(expected_id)) = (key, expected) else {
            return false;
        };
        let obj = self.get_object(proto);
        let val = if let Some(dict) = obj.dict() {
            let Some(&v) = dict.get(&key) else {
                return false;
            };
            v
        } else if let Some(slot) = self.shapes.lookup_slot(obj.shape_id, key) {
            obj.get_slot(slot as usize)
        } else {
            return false;
        };
        if val != JsValue::from_native_fn_id(expected_id) {
            return false;
        }
        obj.attrs()
            .and_then(|a| a.get(&PropKey::Str(key)))
            .is_none_or(|attrs| matches!(attrs.kind, PropKind::Data { .. }))
    }

    /// Returns the prototype that a built-in iterator object `oid` gets at creation and
    /// the original `next` method of that prototype.
    fn builtin_iter_kind(&self, oid: ObjId) -> Option<(ObjId, Option<NativeFnId>)> {
        let protos = self.protos.iterator_kind_protos;
        let fns = self.builtin_iter_fns.next_fns;
        let obj = self.get_object(oid);
        Some(match obj.exotic()? {
            ExoticObject::ArrayIterator { .. } if obj.prototype == Some(protos.regexp_string) => {
                (protos.regexp_string, fns.regexp_string)
            }
            ExoticObject::ArrayIterator { .. } => (protos.array, fns.array),
            ExoticObject::StringIterator { .. } => (protos.string, fns.string),
            ExoticObject::MapIterator { .. } => (protos.map, fns.map),
            ExoticObject::SetIterator { .. } => (protos.set, fns.set),
            ExoticObject::IteratorHelper(h) if matches!(**h, IteratorHelperState::Wrap { .. }) => {
                (protos.wrap, fns.wrap)
            }
            ExoticObject::IteratorHelper(_) => (protos.helper, fns.helper),
            _ => return None,
        })
    }

    /// Returns `true` when `oid` is a built-in iterator whose `next` lookup resolves to the
    /// original built-in method, so that it can be stepped without a property lookup.
    #[inline]
    fn can_fast_step_builtin_iter(&self, oid: ObjId) -> bool {
        let Some(next_key) = self.builtin_iter_fns.next_key else {
            return false;
        };
        let Some((proto, next_fn)) = self.builtin_iter_kind(oid) else {
            return false;
        };
        self.get_object(oid).prototype == Some(proto)
            && !self.has_own_object_prop(oid, next_key)
            && self.is_builtin_proto_str_fn(proto, Some(next_key), next_fn)
    }

    fn get_symbol_method(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
        sym: SymId,
    ) -> JsResult<JsValue> {
        self.get_prop_key_invoker(invoker, val, PropKey::Sym(sym))
    }

    fn is_fast_builtin_iterator(&self, iter: JsValue) -> bool {
        iter.as_obj_id()
            .is_some_and(|oid| self.can_fast_step_builtin_iter(oid))
    }

    fn step_fast_builtin_iterator(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        preserve_done_value: bool,
    ) -> Option<JsResult<(JsValue, bool)>> {
        match self.get_object(oid).exotic() {
            Some(ExoticObject::ArrayIterator { .. }) => {
                Some(self.step_array_iterator(invoker, oid))
            }
            Some(ExoticObject::StringIterator { .. }) => Some(Ok(self.step_string_iterator(oid))),
            Some(ExoticObject::MapIterator { .. }) => Some(Ok(self.step_map_iterator(oid))),
            Some(ExoticObject::SetIterator { .. }) => Some(Ok(self.step_set_iterator(oid))),
            Some(ExoticObject::IteratorHelper(_)) => {
                Some(self.step_iterator_helper(invoker, oid, preserve_done_value))
            }
            _ => None,
        }
    }

    /// Obtains an iterator record for `iterable`, caching `iterator.next` once up front
    /// for custom iterators per ECMA-262 `GetIterator`.
    pub fn get_iterator_record(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iterable: JsValue,
        is_async: bool,
    ) -> JsResult<IteratorRecord> {
        let iterator = self.get_iterator(invoker, iterable, is_async)?;
        self.get_iterator_direct(invoker, iterator)
    }

    /// ECMA-262 `GetIteratorDirect(obj)`: reads `obj.next` once and caches it.
    pub fn get_iterator_direct(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iterator: JsValue,
    ) -> JsResult<IteratorRecord> {
        let next_method = if self.is_fast_builtin_iterator(iterator) {
            None
        } else {
            let root_mark = self.temp_roots_mark();
            self.push_temp_root(iterator);
            let k_next = self.intern("next");
            let next_res = self.get_property_invoker(invoker, iterator, k_next);
            self.truncate_temp_roots(root_mark);
            Some(next_res?)
        };
        Ok(IteratorRecord {
            iterator,
            next_method,
        })
    }

    /// Steps an [`IteratorRecord`] once using its cached `next` method (or built-in fast path).
    pub fn iterator_record_step(
        &mut self,
        invoker: &mut dyn JsInvoker,
        record: IteratorRecord,
    ) -> JsResult<(JsValue, bool)> {
        if let Some(next_fn) = record.next_method {
            return self.iterator_step_with_next(invoker, record.iterator, next_fn, false);
        }
        if let Some(oid) = record.iterator.as_obj_id()
            && let Some(step) = self.step_fast_builtin_iterator(invoker, oid, false)
        {
            return step;
        }
        self.iterator_step(invoker, record.iterator)
    }

    /// ECMA-262 `IteratorStep(record)`: steps once and returns only `done`, without reading
    /// the `value` of the result.
    pub fn iterator_record_step_done(
        &mut self,
        invoker: &mut dyn JsInvoker,
        record: IteratorRecord,
    ) -> JsResult<bool> {
        let Some(next_fn) = record.next_method else {
            return Ok(self.iterator_record_step(invoker, record)?.1);
        };
        if !self.is_callable_val(next_fn) {
            return Err(JsError::type_error("Iterator next is not a function"));
        }
        let result = invoker.invoke(self, next_fn, record.iterator, &[])?;
        if !result.is_object_like() {
            return Err(JsError::type_error("Iterator result is not an object"));
        }
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(result);
        let k_done = self.intern("done");
        let done = self.get_property_invoker(invoker, result, k_done);
        self.truncate_temp_roots(root_mark);
        Ok(self.to_boolean(done?))
    }

    fn iterator_step_with_next(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iter: JsValue,
        next_fn: JsValue,
        preserve_done_value: bool,
    ) -> JsResult<(JsValue, bool)> {
        if !self.is_callable_val(next_fn) {
            return Err(JsError::type_error("Iterator next is not a function"));
        }
        let result = invoker.invoke(self, next_fn, iter, &[])?;
        if !result.is_object_like() {
            return Err(JsError::type_error("Iterator result is not an object"));
        }
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(result);
        let step = (|| {
            let k_done = self.intern("done");
            let done_val = self.get_property_invoker(invoker, result, k_done)?;
            let done = self.to_boolean(done_val);
            if done && !preserve_done_value {
                return Ok((JsValue::UNDEFINED, true));
            }
            let k_val = self.intern("value");
            let value = self.get_property_invoker(invoker, result, k_val)?;
            Ok((value, done))
        })();
        self.truncate_temp_roots(root_mark);
        step
    }

    fn iterator_step_inner(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iter: JsValue,
        preserve_done_value: bool,
    ) -> JsResult<(JsValue, bool)> {
        if let Some(oid) = iter.as_obj_id()
            && self.can_fast_step_builtin_iter(oid)
            && let Some(step) = self.step_fast_builtin_iterator(invoker, oid, preserve_done_value)
        {
            return step;
        }
        let k_next = self.intern("next");
        let next_fn = self.get_property_invoker(invoker, iter, k_next)?;
        self.iterator_step_with_next(invoker, iter, next_fn, preserve_done_value)
    }

    /// Steps an iterator once, returning `(value, done)` without allocating an
    /// intermediate `{ value, done }` object on built-in fast paths.
    pub fn iterator_step(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iter: JsValue,
    ) -> JsResult<(JsValue, bool)> {
        self.iterator_step_inner(invoker, iter, false)
    }

    /// Calls `iter.return()` when closing an iterator early (`break`, `return`, `throw`).
    pub fn iterator_close(&mut self, invoker: &mut dyn JsInvoker, iter: JsValue) -> JsResult<()> {
        if !iter.is_object_like() {
            return Ok(());
        }
        // Built-in collection iterators have no custom close side effects.
        if let Some(oid) = iter.as_obj_id()
            && matches!(
                self.get_object(oid).exotic(),
                Some(
                    ExoticObject::ArrayIterator { .. }
                        | ExoticObject::StringIterator { .. }
                        | ExoticObject::MapIterator { .. }
                        | ExoticObject::SetIterator { .. }
                )
            )
        {
            return Ok(());
        }
        let k_ret = self.intern("return");
        let ret_fn = self.get_property_invoker(invoker, iter, k_ret)?;
        if ret_fn.is_undefined() || ret_fn.is_null() {
            return Ok(());
        }
        if !self.is_callable_val(ret_fn) {
            return Err(JsError::type_error("Iterator return is not a function"));
        }
        invoker.invoke(self, ret_fn, iter, &[])?;
        Ok(())
    }

    /// ECMA-262 `IteratorClose(iter, NormalCompletion)`: like [`Heap::iterator_close`], but
    /// also throws a `TypeError` when `return()` returns a non-object.
    pub fn iterator_close_normal(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iter: JsValue,
    ) -> JsResult<()> {
        if !iter.is_object_like() {
            return Ok(());
        }
        let k_ret = self.intern("return");
        let ret_fn = self.get_property_invoker(invoker, iter, k_ret)?;
        if ret_fn.is_nullish() {
            return Ok(());
        }
        if !self.is_callable_val(ret_fn) {
            return Err(JsError::type_error("Iterator return is not a function"));
        }
        let result = invoker.invoke(self, ret_fn, iter, &[])?;
        if !result.is_object_like() {
            return Err(JsError::type_error(
                "Iterator return result is not an object",
            ));
        }
        Ok(())
    }

    /// Closes `iter` after an abrupt completion while keeping any thrown value rooted across GC.
    pub fn iterator_close_on_error(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iter: JsValue,
        err: &JsError,
    ) {
        let root_mark = self.temp_roots_mark();
        if let JsError::Thrown(val) = *err {
            self.push_temp_root(val);
        }
        let _ = self.iterator_close(invoker, iter);
        self.truncate_temp_roots(root_mark);
    }

    /// Reads the key and value of each entry of `iterable` and passes them to `add`,
    /// one entry at a time, per ECMA-262 `AddEntriesFromIterable`.
    ///
    /// Closes the iterator when an entry is not an object, reading an entry
    /// throws, or `add` throws.
    pub fn add_entries_from_iterable(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iterable: JsValue,
        add: &mut AddEntry<'_>,
    ) -> JsResult<()> {
        let record = self.get_iterator_record(invoker, iterable, false)?;
        let root_mark = self.temp_roots_mark();
        self.push_temp_root(record.iterator);
        if let Some(next) = record.next_method {
            self.push_temp_root(next);
        }
        let res = loop {
            let item = match self.iterator_record_step(invoker, record) {
                Ok((_, true)) => break Ok(()),
                Ok((item, false)) => item,
                Err(e) => break Err(e),
            };
            let entry_mark = self.temp_roots_mark();
            self.push_temp_root(item);
            let added = self.add_entry(invoker, item, add);
            self.truncate_temp_roots(entry_mark);
            if let Err(e) = added {
                self.iterator_close_on_error(invoker, record.iterator, &e);
                break Err(e);
            }
        };
        self.truncate_temp_roots(root_mark);
        res
    }

    fn add_entry(
        &mut self,
        invoker: &mut dyn JsInvoker,
        item: JsValue,
        add: &mut AddEntry<'_>,
    ) -> JsResult<()> {
        if !item.is_object_like() {
            return Err(JsError::type_error("Iterator value is not an entry object"));
        }
        let k = self.get_element_invoker(invoker, item, JsValue::from_i32(0))?;
        self.push_temp_root(k);
        let v = self.get_element_invoker(invoker, item, JsValue::from_i32(1))?;
        self.push_temp_root(v);
        add(self, invoker, k, v)
    }

    /// Returns `true` if iterating the array `aid` runs the built-in array
    /// iterator without user code: the array has no own properties other than
    /// its elements, and neither `Array.prototype[@@iterator]` nor
    /// `%ArrayIteratorPrototype%.next` is replaced.
    pub(crate) fn array_iterates_by_default(&self, aid: ArrId) -> bool {
        self.get_array(aid).extra_props.is_none()
            && self.is_builtin_proto_symbol_fn(
                self.protos.array_proto,
                self.well_known_symbols.iterator,
                self.builtin_iter_fns.arr_values,
            )
            && self.is_builtin_proto_str_fn(
                self.protos.iterator_kind_protos.array,
                self.builtin_iter_fns.next_key,
                self.builtin_iter_fns.next_fns.array,
            )
    }

    /// Collects all items from any ECMAScript iterable into a `Vec<JsValue>`.
    pub fn collect_iterable(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iterable: JsValue,
    ) -> JsResult<Vec<JsValue>> {
        // Fast path for plain arrays without auxiliary descriptors, custom @@iterator,
        // or overridden Iterator.prototype.next.
        if let Some(aid) = iterable.as_arr_id()
            && self.array_iterates_by_default(aid)
        {
            return Ok(self.get_array(aid).elements.clone());
        }
        let iter = self.get_iterator(invoker, iterable, false)?;
        let root_mark = self.push_gc_root(iter);
        let res = (|| -> JsResult<Vec<JsValue>> {
            let mut out = Vec::new();
            loop {
                let (val, done) = self.iterator_step(invoker, iter)?;
                if done {
                    break;
                }
                self.push_gc_root(val);
                out.push(val);
            }
            Ok(out)
        })();
        self.truncate_gc_roots(root_mark);
        res
    }

    fn step_array_iterator(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
    ) -> JsResult<(JsValue, bool)> {
        let (target, idx, kind) = match self.get_object(oid).exotic() {
            Some(ExoticObject::ArrayIterator {
                target,
                index,
                kind,
            }) => (*target, *index, *kind),
            _ => return Ok((JsValue::UNDEFINED, true)),
        };
        if target.is_undefined() {
            return Ok((JsValue::UNDEFINED, true));
        }
        if let Some(toid) = target.as_obj_id()
            && matches!(
                self.get_object(toid).exotic(),
                Some(ExoticObject::TypedArray(_))
            )
        {
            let Some(len) = self.typed_array_len_checked(toid) else {
                return Err(JsError::type_error(
                    "TypedArray buffer is detached or out of bounds",
                ));
            };
            if idx >= len {
                if let Some(ExoticObject::ArrayIterator { target, .. }) =
                    self.get_object_mut(oid).exotic_mut()
                {
                    *target = JsValue::UNDEFINED;
                }
                return Ok((JsValue::UNDEFINED, true));
            }
            if let Some(ExoticObject::ArrayIterator { index, .. }) =
                self.get_object_mut(oid).exotic_mut()
            {
                *index = idx + 1;
            }
            let val = match kind {
                IterKind::Keys => JsValue::from_number(idx as f64),
                IterKind::Values => self.typed_array_get_elem(toid, idx),
                IterKind::Entries => {
                    let elem = self.typed_array_get_elem(toid, idx);
                    let pair = self.alloc_array(vec![JsValue::from_number(idx as f64), elem]);
                    JsValue::from_arr_id(pair)
                }
            };
            return Ok((val, false));
        }
        let len: u64 = if let Some(aid) = target.as_arr_id() {
            self.get_array(aid).elements.len() as u64
        } else {
            let k_len = self.well_known.length;
            let root_mark = self.push_gc_root(target);
            let len_res = (|| -> JsResult<u64> {
                let len_val = self.get_property_invoker(invoker, target, k_len)?;
                self.push_gc_root(len_val);
                let n = self.to_number_checked(invoker, len_val)?;
                Ok(to_length_f64(n))
            })();
            self.truncate_gc_roots(root_mark);
            len_res?
        };
        if (idx as u64) >= len {
            if let Some(ExoticObject::ArrayIterator { target, .. }) =
                self.get_object_mut(oid).exotic_mut()
            {
                *target = JsValue::UNDEFINED;
            }
            return Ok((JsValue::UNDEFINED, true));
        }
        if let Some(ExoticObject::ArrayIterator { index, .. }) =
            self.get_object_mut(oid).exotic_mut()
        {
            *index = idx + 1;
        }
        let val = match kind {
            IterKind::Keys => JsValue::from_number(idx as f64),
            IterKind::Values | IterKind::Entries => {
                let elem = if let Some(aid) = target.as_arr_id() {
                    self.array_read_index(invoker, aid, idx)?
                } else {
                    self.get_element_invoker(invoker, target, JsValue::from_number(idx as f64))?
                };
                if matches!(kind, IterKind::Entries) {
                    let pair = self.alloc_array(vec![JsValue::from_number(idx as f64), elem]);
                    JsValue::from_arr_id(pair)
                } else {
                    elem
                }
            }
        };
        Ok((val, false))
    }

    fn step_string_iterator(&mut self, oid: ObjId) -> (JsValue, bool) {
        let (sid, offset) = match self.get_object(oid).exotic() {
            Some(ExoticObject::StringIterator {
                target,
                byte_offset,
            }) => (*target, *byte_offset),
            _ => return (JsValue::UNDEFINED, true),
        };
        let ch = {
            let s = self.get_str(sid);
            if offset >= s.len() {
                return (JsValue::UNDEFINED, true);
            }
            s[offset..].chars().next()
        };
        let Some(c) = ch else {
            return (JsValue::UNDEFINED, true);
        };
        if let Some(ExoticObject::StringIterator { byte_offset, .. }) =
            self.get_object_mut(oid).exotic_mut()
        {
            *byte_offset = offset + c.len_utf8();
        }
        let mut buf = [0u8; 4];
        let cs = c.encode_utf8(&mut buf);
        let id = self.alloc_string(cs.to_owned());
        (JsValue::from_str_id(id), false)
    }

    fn step_map_iterator(&mut self, oid: ObjId) -> (JsValue, bool) {
        let (mid, mut idx, kind) = match self.get_object(oid).exotic() {
            Some(ExoticObject::MapIterator {
                target,
                index,
                kind,
            }) => (*target, *index, *kind),
            _ => return (JsValue::UNDEFINED, true),
        };
        let entry = {
            let entries = &self.get_map(mid).entries;
            let mut found = None;
            while idx < entries.len() {
                if let Some((k, v)) = entries[idx] {
                    idx += 1;
                    found = Some((k, v));
                    break;
                }
                idx += 1;
            }
            found
        };
        if let Some(ExoticObject::MapIterator { index, .. }) = self.get_object_mut(oid).exotic_mut()
        {
            *index = idx;
        }
        let Some((k, v)) = entry else {
            return (JsValue::UNDEFINED, true);
        };
        let val = match kind {
            IterKind::Keys => k,
            IterKind::Values => v,
            IterKind::Entries => {
                let pair = self.alloc_array(vec![k, v]);
                JsValue::from_arr_id(pair)
            }
        };
        (val, false)
    }

    fn step_set_iterator(&mut self, oid: ObjId) -> (JsValue, bool) {
        let (set_id, mut idx, kind) = match self.get_object(oid).exotic() {
            Some(ExoticObject::SetIterator {
                target,
                index,
                kind,
            }) => (*target, *index, *kind),
            _ => return (JsValue::UNDEFINED, true),
        };
        let entry = {
            let entries = &self.get_set(set_id).entries;
            let mut found = None;
            while idx < entries.len() {
                if let Some(v) = entries[idx] {
                    idx += 1;
                    found = Some(v);
                    break;
                }
                idx += 1;
            }
            found
        };
        if let Some(ExoticObject::SetIterator { index, .. }) = self.get_object_mut(oid).exotic_mut()
        {
            *index = idx;
        }
        let Some(v) = entry else {
            return (JsValue::UNDEFINED, true);
        };
        let val = match kind {
            IterKind::Keys | IterKind::Values => v,
            IterKind::Entries => {
                let pair = self.alloc_array(vec![v, v]);
                JsValue::from_arr_id(pair)
            }
        };
        (val, false)
    }

    fn step_iterator_helper(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        preserve_done_value: bool,
    ) -> JsResult<(JsValue, bool)> {
        let Some(ExoticObject::IteratorHelper(helper)) = self.get_object_mut(oid).exotic_mut()
        else {
            return Ok((JsValue::UNDEFINED, true));
        };
        // Iterator.from wrappers forward next to the cached next method of the source.
        if let IteratorHelperState::Wrap { inner } = **helper {
            return match inner.next_method {
                Some(next) => {
                    self.iterator_step_with_next(invoker, inner.iterator, next, preserve_done_value)
                }
                None => {
                    let Some(inner_oid) = inner.iterator.as_obj_id() else {
                        return Ok((JsValue::UNDEFINED, true));
                    };
                    self.step_fast_builtin_iterator(invoker, inner_oid, preserve_done_value)
                        .unwrap_or(Ok((JsValue::UNDEFINED, true)))
                }
            };
        }
        if !helper.resume(GeneratorResumeKind::Next)? {
            return Ok((JsValue::UNDEFINED, true));
        }
        let state = (**helper).clone();
        let result = self.run_iterator_helper(invoker, oid, state);
        if let Some(ExoticObject::IteratorHelper(helper)) = self.get_object_mut(oid).exotic_mut() {
            if matches!(result, Ok((_, false))) {
                *helper.status_mut() = GeneratorStatus::SuspendedYield;
            } else {
                helper.complete();
            }
        }
        result
    }

    /// Returns the state of the iterator helper `oid` for in-place updates.
    fn helper_state_mut(&mut self, oid: ObjId) -> Option<&mut IteratorHelperState> {
        match self.get_object_mut(oid).exotic_mut() {
            Some(ExoticObject::IteratorHelper(h)) => Some(h.as_mut()),
            _ => None,
        }
    }

    /// Calls a helper callback with `(value, counter)`, closing `inner` when it throws.
    fn call_helper_callback(
        &mut self,
        invoker: &mut dyn JsInvoker,
        inner: IteratorRecord,
        callback: JsValue,
        value: JsValue,
        counter: usize,
    ) -> JsResult<JsValue> {
        let mark = self.push_gc_root(value);
        let result = invoker.invoke(
            self,
            callback,
            JsValue::UNDEFINED,
            &[value, JsValue::from_number(counter as f64)],
        );
        self.truncate_gc_roots(mark);
        result.inspect_err(|err| self.iterator_close_on_error(invoker, inner.iterator, err))
    }

    fn run_iterator_helper(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        state: IteratorHelperState,
    ) -> JsResult<(JsValue, bool)> {
        match state {
            IteratorHelperState::Wrap { .. } => unreachable!(),
            IteratorHelperState::Zip {
                iters,
                mode,
                padding,
                keys,
                ..
            } => self.run_zip(invoker, oid, iters, mode, &padding, keys.as_deref()),
            IteratorHelperState::Map {
                inner,
                callback,
                counter,
                ..
            } => {
                let (value, done) = self.iterator_record_step(invoker, inner)?;
                if done {
                    return Ok((JsValue::UNDEFINED, true));
                }
                let mapped = self.call_helper_callback(invoker, inner, callback, value, counter)?;
                if let Some(IteratorHelperState::Map { counter: c, .. }) =
                    self.helper_state_mut(oid)
                {
                    *c = counter + 1;
                }
                Ok((mapped, false))
            }
            IteratorHelperState::Filter {
                inner,
                callback,
                mut counter,
                ..
            } => loop {
                let (value, done) = self.iterator_record_step(invoker, inner)?;
                if done {
                    return Ok((JsValue::UNDEFINED, true));
                }
                let selected =
                    self.call_helper_callback(invoker, inner, callback, value, counter)?;
                counter += 1;
                if let Some(IteratorHelperState::Filter { counter: c, .. }) =
                    self.helper_state_mut(oid)
                {
                    *c = counter;
                }
                if self.to_boolean(selected) {
                    return Ok((value, false));
                }
            },
            IteratorHelperState::Take {
                inner, remaining, ..
            } => {
                if remaining == 0.0 {
                    self.iterator_close_normal(invoker, inner.iterator)?;
                    return Ok((JsValue::UNDEFINED, true));
                }
                if remaining != f64::INFINITY
                    && let Some(IteratorHelperState::Take { remaining: r, .. }) =
                        self.helper_state_mut(oid)
                {
                    *r = remaining - 1.0;
                }
                self.iterator_record_step(invoker, inner)
            }
            IteratorHelperState::Drop {
                inner,
                mut remaining,
                ..
            } => {
                while remaining > 0.0 {
                    if remaining != f64::INFINITY {
                        remaining -= 1.0;
                        if let Some(IteratorHelperState::Drop { remaining: r, .. }) =
                            self.helper_state_mut(oid)
                        {
                            *r = remaining;
                        }
                    }
                    if self.iterator_record_step_done(invoker, inner)? {
                        return Ok((JsValue::UNDEFINED, true));
                    }
                }
                self.iterator_record_step(invoker, inner)
            }
            IteratorHelperState::Chunks {
                inner,
                size,
                exhausted,
                ..
            } => self.run_chunks(invoker, oid, inner, size, exhausted),
            IteratorHelperState::Windows { .. } => self.run_windows(invoker, oid),
            IteratorHelperState::FlatMap {
                inner,
                callback,
                mut counter,
                mut current_inner,
                ..
            } => loop {
                if let Some(ci) = current_inner {
                    let (value, done) =
                        self.iterator_record_step(invoker, ci).inspect_err(|err| {
                            self.iterator_close_on_error(invoker, inner.iterator, err)
                        })?;
                    if !done {
                        return Ok((value, false));
                    }
                    if let Some(IteratorHelperState::FlatMap {
                        current_inner: slot,
                        ..
                    }) = self.helper_state_mut(oid)
                    {
                        *slot = None;
                    }
                }
                let (value, done) = self.iterator_record_step(invoker, inner)?;
                if done {
                    return Ok((JsValue::UNDEFINED, true));
                }
                let mapped = self.call_helper_callback(invoker, inner, callback, value, counter)?;
                let mark = self.push_gc_root(mapped);
                let next = self
                    .get_iterator_flattenable(invoker, mapped, false)
                    .inspect_err(|err| self.iterator_close_on_error(invoker, inner.iterator, err));
                self.truncate_gc_roots(mark);
                let next = next?;
                counter += 1;
                current_inner = Some(next);
                // Keep the inner iterator reachable while its next method runs.
                if let Some(IteratorHelperState::FlatMap {
                    counter: c,
                    current_inner: slot,
                    ..
                }) = self.helper_state_mut(oid)
                {
                    *c = counter;
                    *slot = current_inner;
                }
            },
            IteratorHelperState::Concat { .. } => self.run_concat(invoker, oid),
        }
    }

    /// ECMA-262 `GetIteratorFlattenable(obj, primitiveHandling)`.
    ///
    /// When `iterate_strings` is `true`, string primitives are iterated; all other
    /// primitives are rejected.
    pub fn get_iterator_flattenable(
        &mut self,
        invoker: &mut dyn JsInvoker,
        obj: JsValue,
        iterate_strings: bool,
    ) -> JsResult<IteratorRecord> {
        if !obj.is_object_like() && !(iterate_strings && obj.is_string()) {
            return Err(JsError::type_error("Iterator source is not an object"));
        }
        let sym = self.well_known_symbols.iterator;
        let method = self.get_symbol_method(invoker, obj, sym)?;
        let iterator = if method.is_nullish() {
            obj
        } else if !self.is_callable_val(method) {
            return Err(JsError::type_error("Symbol.iterator is not a function"));
        } else {
            invoker.invoke(self, method, obj, &[])?
        };
        if !iterator.is_object_like() {
            return Err(JsError::type_error("Iterator is not an object"));
        }
        let mark = self.push_gc_root(iterator);
        let record = self.get_iterator_direct(invoker, iterator);
        self.truncate_gc_roots(mark);
        record
    }
}

impl IteratorHelperState {
    fn status_mut(&mut self) -> &mut GeneratorStatus {
        match self {
            Self::Zip { status, .. }
            | Self::Map { status, .. }
            | Self::Filter { status, .. }
            | Self::Take { status, .. }
            | Self::Drop { status, .. }
            | Self::Chunks { status, .. }
            | Self::Windows { status, .. }
            | Self::FlatMap { status, .. }
            | Self::Concat { status, .. } => status,
            Self::Wrap { .. } => unreachable!(),
        }
    }

    fn complete(&mut self) {
        *self.status_mut() = GeneratorStatus::Completed;
        // Keep the inner iterator rooted until all close callbacks have returned.
        match self {
            Self::FlatMap { current_inner, .. } => *current_inner = None,
            Self::Windows { buffer, .. } => *buffer = VecDeque::new(),
            Self::Concat {
                iterables, current, ..
            } => {
                *iterables = Rc::from([]);
                *current = None;
            }
            Self::Zip { iters, .. } => iters.clear(),
            _ => {}
        }
    }

    fn resume(&mut self, kind: GeneratorResumeKind) -> JsResult<bool> {
        let status = self.status_mut();
        match *status {
            GeneratorStatus::Executing => {
                return Err(JsError::type_error("Iterator helper is already running"));
            }
            GeneratorStatus::Completed => return Ok(false),
            // A return before the first next completes the helper before calling user code.
            GeneratorStatus::SuspendedStart if kind == GeneratorResumeKind::Return => {
                *status = GeneratorStatus::Completed
            }
            _ => *status = GeneratorStatus::Executing,
        }
        Ok(true)
    }
}

// ============================================================================
// Native Built-in Callbacks: Iterators & Generators
// ============================================================================

fn array_values(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "Array.prototype.values called on null or undefined",
        ));
    }
    let it = heap.alloc_array_iterator(this_val, IterKind::Values);
    Ok(JsValue::from_obj_id(it))
}

fn array_keys(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "Array.prototype.keys called on null or undefined",
        ));
    }
    let it = heap.alloc_array_iterator(this_val, IterKind::Keys);
    Ok(JsValue::from_obj_id(it))
}

fn array_entries(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if this_val.is_nullish() {
        return Err(JsError::type_error(
            "Array.prototype.entries called on null or undefined",
        ));
    }
    let it = heap.alloc_array_iterator(this_val, IterKind::Entries);
    Ok(JsValue::from_obj_id(it))
}

fn string_iterator(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let sid = heap.to_string_checked(invoker, this_val)?;
    let it = heap.alloc_string_iterator(sid);
    Ok(JsValue::from_obj_id(it))
}

fn map_entries_iter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(mid) = this_val.as_map_id() else {
        return Err(JsError::type_error("Map iterator requires a Map receiver"));
    };
    Ok(JsValue::from_obj_id(
        heap.alloc_map_iterator(mid, IterKind::Entries),
    ))
}

fn map_keys_iter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(mid) = this_val.as_map_id() else {
        return Err(JsError::type_error("Map iterator requires a Map receiver"));
    };
    Ok(JsValue::from_obj_id(
        heap.alloc_map_iterator(mid, IterKind::Keys),
    ))
}

fn map_values_iter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(mid) = this_val.as_map_id() else {
        return Err(JsError::type_error("Map iterator requires a Map receiver"));
    };
    Ok(JsValue::from_obj_id(
        heap.alloc_map_iterator(mid, IterKind::Values),
    ))
}

fn set_values_iter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = this_val.as_set_id() else {
        return Err(JsError::type_error("Set iterator requires a Set receiver"));
    };
    Ok(JsValue::from_obj_id(
        heap.alloc_set_iterator(sid, IterKind::Values),
    ))
}

fn set_entries_iter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = this_val.as_set_id() else {
        return Err(JsError::type_error("Set iterator requires a Set receiver"));
    };
    Ok(JsValue::from_obj_id(
        heap.alloc_set_iterator(sid, IterKind::Entries),
    ))
}

// ----------------------------------------------------------------------------
// Iterator constructor, Iterator.prototype, and the built-in iterator prototypes
// ----------------------------------------------------------------------------

/// Defines a data property with the given attributes on a built-in object.
fn define_builtin_data(
    heap: &mut Heap,
    obj: ObjId,
    key: PropKey,
    value: JsValue,
    writable: bool,
    configurable: bool,
) {
    heap.object_define_own_property(
        obj,
        key,
        Some(value),
        Some(writable),
        None,
        None,
        Some(false),
        Some(configurable),
    )
    .expect("built-in property can be defined");
}

/// Defines a writable, non-enumerable, configurable built-in method.
fn define_builtin_method(
    heap: &mut Heap,
    obj: ObjId,
    name: &str,
    arity: u16,
    func: NativeFn,
) -> NativeFnId {
    let id = heap.install_method(obj, name, arity, func);
    let key = PropKey::Str(heap.intern(name));
    define_builtin_data(heap, obj, key, JsValue::from_native_fn_id(id), true, true);
    id
}

/// Defines a writable, non-enumerable, configurable built-in method with a symbol key.
fn define_builtin_symbol_method(
    heap: &mut Heap,
    obj: ObjId,
    sym: SymId,
    name: &str,
    arity: u16,
    func: NativeFn,
) {
    let id = heap.register_native_fn(name, arity, func);
    define_builtin_data(
        heap,
        obj,
        PropKey::Sym(sym),
        JsValue::from_native_fn_id(id),
        true,
        true,
    );
}

/// Defines a non-enumerable, configurable accessor with native `get` and `set` functions.
fn define_builtin_accessor(
    heap: &mut Heap,
    obj: ObjId,
    key: PropKey,
    name: &str,
    get: NativeFn,
    set: NativeFn,
) {
    let getter = heap.register_native_fn(&format!("get {name}"), 0, get);
    let setter = heap.register_native_fn(&format!("set {name}"), 1, set);
    heap.object_define_own_property(
        obj,
        key,
        None,
        None,
        Some(JsValue::from_native_fn_id(getter)),
        Some(JsValue::from_native_fn_id(setter)),
        Some(false),
        Some(true),
    )
    .expect("built-in accessor can be defined");
}

/// Installs `Iterator`, `Iterator.prototype`, and the prototypes of the built-in
/// iterators (`%ArrayIteratorPrototype%`, `%IteratorHelperPrototype%`, and so on).
#[cold]
fn install_iterator_builtins(heap: &mut Heap) {
    let iter_proto = heap.protos.iterator_proto;
    let sym_iter = heap.well_known_symbols.iterator;
    let sym_dispose = heap.well_known_symbols.dispose;
    let sym_tag = heap.well_known_symbols.to_string_tag;
    define_builtin_symbol_method(
        heap,
        iter_proto,
        sym_iter,
        "[Symbol.iterator]",
        0,
        return_this,
    );
    define_builtin_symbol_method(
        heap,
        iter_proto,
        sym_dispose,
        "[Symbol.dispose]",
        0,
        iterator_proto_dispose,
    );
    let methods: &[(&str, u16, NativeFn)] = &[
        ("map", 1, iter_helper_map),
        ("filter", 1, iter_helper_filter),
        ("take", 1, iter_helper_take),
        ("drop", 1, iter_helper_drop),
        ("flatMap", 1, iter_helper_flat_map),
        ("reduce", 1, iter_helper_reduce),
        ("toArray", 0, iter_helper_to_array),
        ("join", 1, join::iter_helper_join),
        ("forEach", 1, iter_helper_for_each),
        ("some", 1, iter_helper_some),
        ("includes", 1, includes::iter_helper_includes),
        ("every", 1, iter_helper_every),
        ("find", 1, iter_helper_find),
        ("chunks", 1, chunking::iter_helper_chunks),
        ("windows", 1, chunking::iter_helper_windows),
    ];
    for &(name, arity, func) in methods {
        define_builtin_method(heap, iter_proto, name, arity, func);
    }
    let k_ctor = PropKey::Str(heap.well_known.constructor);
    define_builtin_accessor(
        heap,
        iter_proto,
        k_ctor,
        "constructor",
        iterator_proto_get_constructor,
        iterator_proto_set_constructor,
    );
    define_builtin_accessor(
        heap,
        iter_proto,
        PropKey::Sym(sym_tag),
        "[Symbol.toStringTag]",
        iterator_proto_get_to_string_tag,
        iterator_proto_set_to_string_tag,
    );

    let kinds = heap.protos.iterator_kind_protos;
    let next_fns = IteratorKindNextFns {
        array: Some(define_builtin_method(
            heap,
            kinds.array,
            "next",
            0,
            array_iterator_next,
        )),
        string: Some(define_builtin_method(
            heap,
            kinds.string,
            "next",
            0,
            string_iterator_next,
        )),
        map: Some(define_builtin_method(
            heap,
            kinds.map,
            "next",
            0,
            map_iterator_next,
        )),
        set: Some(define_builtin_method(
            heap,
            kinds.set,
            "next",
            0,
            set_iterator_next,
        )),
        regexp_string: Some(define_builtin_method(
            heap,
            kinds.regexp_string,
            "next",
            0,
            regexp_string_iterator_next,
        )),
        helper: Some(define_builtin_method(
            heap,
            kinds.helper,
            "next",
            0,
            iterator_helper_next,
        )),
        wrap: Some(define_builtin_method(
            heap,
            kinds.wrap,
            "next",
            0,
            wrap_iterator_next,
        )),
    };
    heap.builtin_iter_fns.next_fns = next_fns;
    heap.builtin_iter_fns.next_key = Some(heap.intern("next"));
    define_builtin_method(heap, kinds.helper, "return", 0, iterator_helper_return);
    define_builtin_method(heap, kinds.wrap, "return", 0, wrap_iterator_return);
    for (proto, tag) in [
        (kinds.array, "Array Iterator"),
        (kinds.string, "String Iterator"),
        (kinds.map, "Map Iterator"),
        (kinds.set, "Set Iterator"),
        (kinds.regexp_string, "RegExp String Iterator"),
        (kinds.helper, "Iterator Helper"),
    ] {
        let tag = JsValue::from_str_id(heap.intern(tag));
        define_builtin_data(heap, proto, PropKey::Sym(sym_tag), tag, false, true);
    }

    // The abstract `Iterator` constructor.
    let state = heap.alloc_object();
    let function_proto = heap.protos.function_proto;
    let ctor = heap.alloc_exotic_object(
        Some(function_proto),
        ExoticObject::BoundNative {
            func: iterator_ctor,
            state,
            is_constructor: true,
        },
    );
    let k_length = PropKey::Str(heap.well_known.length);
    define_builtin_data(heap, ctor, k_length, JsValue::from_i32(0), false, true);
    let k_name = PropKey::Str(heap.well_known.name);
    let name = JsValue::from_str_id(heap.intern("Iterator"));
    define_builtin_data(heap, ctor, k_name, name, false, true);
    let k_proto = PropKey::Str(heap.well_known.prototype);
    let proto_val = JsValue::from_obj_id(iter_proto);
    define_builtin_data(heap, ctor, k_proto, proto_val, false, false);
    define_builtin_method(heap, ctor, "from", 1, iterator_from);
    define_builtin_method(heap, ctor, "concat", 0, concat::iterator_concat);
    define_builtin_method(heap, ctor, "zip", 1, zip::iterator_zip);
    define_builtin_method(heap, ctor, "zipKeyed", 1, zip::iterator_zip_keyed);
    heap.iterator_ctor = Some(ctor);

    let ctor_val = JsValue::from_obj_id(ctor);
    heap.set_global("Iterator", ctor_val);
    let global = heap.global_obj;
    let k_global = PropKey::Str(heap.intern("Iterator"));
    define_builtin_data(heap, global, k_global, ctor_val, true, true);
}

/// Behavior of `Iterator` when called or constructed directly (ECMA-262 27.1.3.1).
/// The VM constructs subclass instances without calling this function.
fn iterator_ctor(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "Iterator is abstract and cannot be called or constructed directly",
    ))
}

fn iterator_proto_get_constructor(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(heap
        .iterator_ctor
        .map_or(JsValue::UNDEFINED, JsValue::from_obj_id))
}

fn iterator_proto_get_to_string_tag(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(JsValue::from_str_id(heap.intern("Iterator")))
}

/// ECMA-262 `SetterThatIgnoresPrototypeProperties(this, %Iterator.prototype%, key, value)`.
fn set_ignoring_iterator_proto(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    key: PropKey,
    value: JsValue,
) -> JsResult<JsValue> {
    if !this_val.is_object_like() {
        return Err(JsError::type_error("Receiver is not an object"));
    }
    if this_val == JsValue::from_obj_id(heap.protos.iterator_proto) {
        return Err(JsError::type_error(
            "Cannot assign to a read-only property of Iterator.prototype",
        ));
    }
    let desc = heap.get_own_property_descriptor_val(invoker, this_val, key)?;
    if desc.is_undefined() {
        heap.create_data_property(invoker, this_val, key, value)?;
    } else {
        heap.set_prop_key_invoker(invoker, this_val, key, value)?;
    }
    Ok(JsValue::UNDEFINED)
}

fn iterator_proto_set_constructor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let key = PropKey::Str(heap.well_known.constructor);
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    set_ignoring_iterator_proto(heap, invoker, this_val, key, value)
}

fn iterator_proto_set_to_string_tag(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let key = PropKey::Sym(heap.well_known_symbols.to_string_tag);
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    set_ignoring_iterator_proto(heap, invoker, this_val, key, value)
}

/// `Iterator.prototype[Symbol.dispose]()`: calls `this.return()` when it exists.
fn iterator_proto_dispose(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let k_ret = heap.intern("return");
    let method = heap.get_property_invoker(invoker, this_val, k_ret)?;
    if !method.is_nullish() {
        if !heap.is_callable_val(method) {
            return Err(JsError::type_error("Iterator return is not a function"));
        }
        invoker.invoke(heap, method, this_val, &[])?;
    }
    Ok(JsValue::UNDEFINED)
}

/// Returns `this_val` as an object when it carries an exotic payload accepted by `accepts`.
fn require_iterator_kind(
    heap: &Heap,
    this_val: JsValue,
    accepts: fn(&ExoticObject) -> bool,
    kind: &str,
) -> JsResult<ObjId> {
    this_val
        .as_obj_id()
        .filter(|&oid| heap.get_object(oid).exotic().is_some_and(accepts))
        .ok_or_else(|| {
            JsError::type_error(format!(
                "next method called on incompatible receiver; expected {kind}"
            ))
        })
}

fn array_iterator_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let accepts = |e: &ExoticObject| matches!(e, ExoticObject::ArrayIterator { .. });
    let oid = require_iterator_kind(heap, this_val, accepts, "Array Iterator")?;
    let (val, done) = heap.step_array_iterator(invoker, oid)?;
    Ok(make_iter_result(heap, val, done))
}

fn regexp_string_iterator_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let accepts = |e: &ExoticObject| matches!(e, ExoticObject::ArrayIterator { .. });
    let oid = require_iterator_kind(heap, this_val, accepts, "RegExp String Iterator")?;
    let (val, done) = heap.step_array_iterator(invoker, oid)?;
    Ok(make_iter_result(heap, val, done))
}

fn string_iterator_next(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let accepts = |e: &ExoticObject| matches!(e, ExoticObject::StringIterator { .. });
    let oid = require_iterator_kind(heap, this_val, accepts, "String Iterator")?;
    let (val, done) = heap.step_string_iterator(oid);
    Ok(make_iter_result(heap, val, done))
}

fn map_iterator_next(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let accepts = |e: &ExoticObject| matches!(e, ExoticObject::MapIterator { .. });
    let oid = require_iterator_kind(heap, this_val, accepts, "Map Iterator")?;
    let (val, done) = heap.step_map_iterator(oid);
    Ok(make_iter_result(heap, val, done))
}

fn set_iterator_next(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let accepts = |e: &ExoticObject| matches!(e, ExoticObject::SetIterator { .. });
    let oid = require_iterator_kind(heap, this_val, accepts, "Set Iterator")?;
    let (val, done) = heap.step_set_iterator(oid);
    Ok(make_iter_result(heap, val, done))
}

fn is_helper(e: &ExoticObject) -> bool {
    matches!(e, ExoticObject::IteratorHelper(h) if !matches!(**h, IteratorHelperState::Wrap { .. }))
}

fn is_wrap(e: &ExoticObject) -> bool {
    matches!(e, ExoticObject::IteratorHelper(h) if matches!(**h, IteratorHelperState::Wrap { .. }))
}

/// `%IteratorHelperPrototype%.next()`.
fn iterator_helper_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let oid = require_iterator_kind(heap, this_val, is_helper, "Iterator Helper")?;
    let (val, done) = heap.step_iterator_helper(invoker, oid, true)?;
    Ok(make_iter_result(heap, val, done))
}

/// `%IteratorHelperPrototype%.return()`.
fn iterator_helper_return(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let oid = require_iterator_kind(heap, this_val, is_helper, "Iterator Helper")?;
    let Some(helper) = heap.helper_state_mut(oid) else {
        unreachable!("receiver was checked to be an iterator helper");
    };
    if helper.resume(GeneratorResumeKind::Return)? {
        if let IteratorHelperState::Zip { iters, .. } = helper {
            let iters = iters.clone();
            let result = heap.close_zip_iters(invoker, &iters);
            if let Some(helper) = heap.helper_state_mut(oid) {
                helper.complete();
            }
            result?;
            return Ok(make_iter_result(heap, JsValue::UNDEFINED, true));
        }
        let (inner, current) = match *helper {
            IteratorHelperState::Map { inner, .. }
            | IteratorHelperState::Filter { inner, .. }
            | IteratorHelperState::Take { inner, .. }
            | IteratorHelperState::Drop { inner, .. } => (Some(inner), None),
            // An exhausted helper has no underlying iterator left to close.
            IteratorHelperState::Chunks {
                inner, exhausted, ..
            }
            | IteratorHelperState::Windows {
                inner, exhausted, ..
            } => ((!exhausted).then_some(inner), None),
            IteratorHelperState::FlatMap {
                inner,
                current_inner,
                ..
            } => (Some(inner), current_inner),
            IteratorHelperState::Concat { current, .. } => (None, current),
            IteratorHelperState::Zip { .. } | IteratorHelperState::Wrap { .. } => unreachable!(),
        };
        let result = if let Some(current) = current
            && let Err(err) = heap.iterator_close_normal(invoker, current.iterator)
        {
            if let Some(inner) = inner {
                heap.iterator_close_on_error(invoker, inner.iterator, &err);
            }
            Err(err)
        } else if let Some(inner) = inner {
            heap.iterator_close_normal(invoker, inner.iterator)
        } else {
            Ok(())
        };
        if let Some(helper) = heap.helper_state_mut(oid) {
            helper.complete();
        }
        result?;
    }
    Ok(make_iter_result(heap, JsValue::UNDEFINED, true))
}

/// `%WrapForValidIteratorPrototype%.next()`: returns the result of the wrapped `next`.
fn wrap_iterator_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let oid = require_iterator_kind(heap, this_val, is_wrap, "wrapped iterator")?;
    let Some(IteratorHelperState::Wrap { inner }) = heap.helper_state_mut(oid).cloned() else {
        unreachable!("receiver was checked to be a wrapped iterator");
    };
    match inner.next_method {
        Some(next) => invoker.invoke(heap, next, inner.iterator, &[]),
        None => {
            let (val, done) = heap.iterator_record_step(invoker, inner)?;
            Ok(make_iter_result(heap, val, done))
        }
    }
}

/// `%WrapForValidIteratorPrototype%.return()`: forwards to the wrapped `return`.
fn wrap_iterator_return(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let oid = require_iterator_kind(heap, this_val, is_wrap, "wrapped iterator")?;
    let Some(IteratorHelperState::Wrap { inner }) = heap.helper_state_mut(oid).cloned() else {
        unreachable!("receiver was checked to be a wrapped iterator");
    };
    let key = heap.intern("return");
    let method = heap.get_property_invoker(invoker, inner.iterator, key)?;
    if method.is_nullish() {
        return Ok(make_iter_result(heap, JsValue::UNDEFINED, true));
    }
    if !heap.is_callable_val(method) {
        return Err(JsError::type_error("Iterator return is not a function"));
    }
    invoker.invoke(heap, method, inner.iterator, &[])
}

/// `Iterator.from(O)`.
fn iterator_from(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let record = heap.get_iterator_flattenable(invoker, arg, true)?;
    let mark = heap.push_gc_root(record.iterator);
    if let Some(next) = record.next_method {
        heap.push_gc_root(next);
    }
    let has_instance = heap.inherits_from_iterator_proto(invoker, record.iterator);
    heap.truncate_gc_roots(mark);
    if has_instance? {
        return Ok(record.iterator);
    }
    let proto = heap.protos.iterator_kind_protos.wrap;
    let wrapped = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::IteratorHelper(Box::new(IteratorHelperState::Wrap { inner: record })),
    );
    Ok(JsValue::from_obj_id(wrapped))
}

impl Heap {
    /// Returns whether `%Iterator.prototype%` is on the prototype chain of `value`
    /// (`OrdinaryHasInstance(%Iterator%, value)`).
    fn inherits_from_iterator_proto(
        &mut self,
        invoker: &mut dyn JsInvoker,
        value: JsValue,
    ) -> JsResult<bool> {
        let target = JsValue::from_obj_id(self.protos.iterator_proto);
        let mut cur = value;
        loop {
            cur = self.get_prototype_of_val(invoker, cur)?;
            if cur.is_null() || cur.is_undefined() {
                return Ok(false);
            }
            if cur == target {
                return Ok(true);
            }
        }
    }
}

/// Checks that the receiver of an `Iterator.prototype` method is an object.
fn require_iterator_this(this_val: JsValue, method: &str) -> JsResult<()> {
    if this_val.is_object_like() {
        Ok(())
    } else {
        Err(JsError::type_error(format!(
            "Iterator.prototype.{method} called on non-object"
        )))
    }
}

/// Closes `iter` for an argument validation failure and returns `err`
/// (`IfAbruptCloseIterator` with a record whose `next` is not read yet).
fn close_for_invalid_argument<T>(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    iter: JsValue,
    err: JsError,
) -> JsResult<T> {
    heap.iterator_close_on_error(invoker, iter, &err);
    Err(err)
}

/// Validates the receiver and callback of a callback-taking `Iterator.prototype` method
/// and returns the receiver's iterator record.
fn iterator_with_callback(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    method: &str,
) -> JsResult<(IteratorRecord, JsValue)> {
    require_iterator_this(this_val, method)?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        let err = JsError::type_error(format!(
            "Iterator.prototype.{method} callback is not a function"
        ));
        return close_for_invalid_argument(heap, invoker, this_val, err);
    }
    Ok((heap.get_iterator_direct(invoker, this_val)?, cb))
}

/// Validates the `limit` argument of `take` and `drop` and returns the receiver's record.
fn iterator_with_limit(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    method: &str,
) -> JsResult<(IteratorRecord, f64)> {
    require_iterator_this(this_val, method)?;
    let limit = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let n = match heap.to_number_checked(invoker, limit) {
        Ok(n) => n,
        Err(err) => return close_for_invalid_argument(heap, invoker, this_val, err),
    };
    if n.is_nan() {
        let err = JsError::range_error(format!("Iterator.prototype.{method} limit is NaN"));
        return close_for_invalid_argument(heap, invoker, this_val, err);
    }
    let n = n.trunc();
    const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
    if n < 0.0 || (n > MAX_SAFE_INTEGER && n != f64::INFINITY) {
        let err = JsError::range_error(format!(
            "Iterator.prototype.{method} limit must be between 0 and 2^53 - 1, or Infinity"
        ));
        return close_for_invalid_argument(heap, invoker, this_val, err);
    }
    Ok((heap.get_iterator_direct(invoker, this_val)?, n + 0.0))
}

fn alloc_iterator_helper(heap: &mut Heap, state: IteratorHelperState) -> JsValue {
    let proto = heap.protos.iterator_kind_protos.helper;
    let id = heap.alloc_exotic_object(Some(proto), ExoticObject::IteratorHelper(Box::new(state)));
    JsValue::from_obj_id(id)
}

fn iter_helper_map(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (inner, callback) = iterator_with_callback(heap, invoker, this_val, args, "map")?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::Map {
            inner,
            callback,
            counter: 0,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

fn iter_helper_filter(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (inner, callback) = iterator_with_callback(heap, invoker, this_val, args, "filter")?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::Filter {
            inner,
            callback,
            counter: 0,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

fn iter_helper_take(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (inner, remaining) = iterator_with_limit(heap, invoker, this_val, args, "take")?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::Take {
            inner,
            remaining,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

fn iter_helper_drop(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (inner, remaining) = iterator_with_limit(heap, invoker, this_val, args, "drop")?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::Drop {
            inner,
            remaining,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

fn iter_helper_flat_map(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (inner, callback) = iterator_with_callback(heap, invoker, this_val, args, "flatMap")?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::FlatMap {
            inner,
            callback,
            counter: 0,
            current_inner: None,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

/// Roots the cached `next` method of `record` and returns the previous root mark.
fn root_record(heap: &mut Heap, record: IteratorRecord) -> usize {
    let mark = heap.push_gc_root(record.iterator);
    if let Some(next) = record.next_method {
        heap.push_gc_root(next);
    }
    mark
}

fn iter_helper_to_array(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    require_iterator_this(this_val, "toArray")?;
    let record = heap.get_iterator_direct(invoker, this_val)?;
    let out_id = heap.alloc_array(Vec::new());
    let root_mark = root_record(heap, record);
    heap.push_gc_root(JsValue::from_arr_id(out_id));
    let res = (|| -> JsResult<()> {
        loop {
            let (v, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                break;
            }
            heap.charge_array_growth(1)?;
            heap.get_array_mut(out_id).elements.push(v);
        }
        Ok(())
    })();
    heap.truncate_gc_roots(root_mark);
    res?;
    heap.sync_array_view(out_id);
    Ok(JsValue::from_arr_id(out_id))
}

/// Runs `step` for each value of `record` with its index, closing the iterator when the
/// callback throws. `step` returns `Some(result)` to stop early after closing the iterator.
fn for_each_iterator_value(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    record: IteratorRecord,
    callback: JsValue,
    mut step: impl FnMut(&mut Heap, JsValue, JsValue) -> Option<JsValue>,
) -> JsResult<Option<JsValue>> {
    let root_mark = root_record(heap, record);
    let res = (|| -> JsResult<Option<JsValue>> {
        let mut idx = 0usize;
        loop {
            let (v, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                return Ok(None);
            }
            let result = heap.call_helper_callback(invoker, record, callback, v, idx)?;
            if let Some(out) = step(heap, v, result) {
                let mark = heap.push_gc_root(out);
                let closed = heap.iterator_close_normal(invoker, record.iterator);
                heap.truncate_gc_roots(mark);
                closed?;
                return Ok(Some(out));
            }
            idx += 1;
        }
    })();
    heap.truncate_gc_roots(root_mark);
    res
}

fn iter_helper_for_each(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (record, cb) = iterator_with_callback(heap, invoker, this_val, args, "forEach")?;
    for_each_iterator_value(heap, invoker, record, cb, |_, _, _| None)?;
    Ok(JsValue::UNDEFINED)
}

fn iter_helper_some(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (record, cb) = iterator_with_callback(heap, invoker, this_val, args, "some")?;
    let found = for_each_iterator_value(heap, invoker, record, cb, |h, _, r| {
        h.to_boolean(r).then_some(JsValue::TRUE)
    })?;
    Ok(found.unwrap_or(JsValue::FALSE))
}

fn iter_helper_every(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (record, cb) = iterator_with_callback(heap, invoker, this_val, args, "every")?;
    let found = for_each_iterator_value(heap, invoker, record, cb, |h, _, r| {
        (!h.to_boolean(r)).then_some(JsValue::FALSE)
    })?;
    Ok(found.unwrap_or(JsValue::TRUE))
}

fn iter_helper_find(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (record, cb) = iterator_with_callback(heap, invoker, this_val, args, "find")?;
    let found = for_each_iterator_value(heap, invoker, record, cb, |h, v, r| {
        h.to_boolean(r).then_some(v)
    })?;
    Ok(found.unwrap_or(JsValue::UNDEFINED))
}

fn iter_helper_reduce(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (record, cb) = iterator_with_callback(heap, invoker, this_val, args, "reduce")?;
    let root_mark = root_record(heap, record);
    let res = (|| -> JsResult<JsValue> {
        let mut idx = 0usize;
        let mut acc = if args.len() >= 2 {
            args[1]
        } else {
            let (first, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                return Err(JsError::type_error(
                    "Reduce of empty iterator with no initial value",
                ));
            }
            idx = 1;
            first
        };
        let acc_slot = heap.push_gc_root(acc);
        loop {
            let (v, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                return Ok(acc);
            }
            let mark = heap.push_gc_root(v);
            let next = invoker
                .invoke(
                    heap,
                    cb,
                    JsValue::UNDEFINED,
                    &[acc, v, JsValue::from_number(idx as f64)],
                )
                .inspect_err(|err| heap.iterator_close_on_error(invoker, record.iterator, err));
            heap.truncate_gc_roots(mark);
            acc = next?;
            heap.temp_roots[acc_slot] = acc;
            idx += 1;
        }
    })();
    heap.truncate_gc_roots(root_mark);
    res
}

fn generator_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "Generator.prototype.next called on non-generator",
        ));
    };
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    invoker.resume_generator(heap, oid, arg, GeneratorResumeKind::Next)
}

fn generator_return(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "Generator.prototype.return called on non-generator",
        ));
    };
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    invoker.resume_generator(heap, oid, arg, GeneratorResumeKind::Return)
}

fn generator_throw(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "Generator.prototype.throw called on non-generator",
        ));
    };
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    invoker.resume_generator(heap, oid, arg, GeneratorResumeKind::Throw)
}

/// Returns the sync iterator and its cached `next` method of an
/// `AsyncFromSyncIterator` receiver.
fn async_from_sync_record(heap: &Heap, this_val: JsValue) -> Option<(JsValue, JsValue)> {
    match heap.get_object(this_val.as_obj_id()?).exotic() {
        Some(ExoticObject::AsyncFromSyncIterator {
            iterator,
            next_method,
        }) => Some((*iterator, *next_method)),
        _ => None,
    }
}

/// Runs one `%AsyncFromSyncIteratorPrototype%` method body, rejecting the returned
/// promise with any abrupt completion per `IfAbruptRejectPromise`.
fn async_from_sync_method(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    body: impl FnOnce(&mut Heap, &mut dyn JsInvoker, JsValue, ObjId) -> JsResult<()>,
) -> JsResult<JsValue> {
    let promise = heap.alloc_promise();
    let Some((sync_iter, _)) = async_from_sync_record(heap, this_val) else {
        let err = error_to_js_value(heap, JsError::type_error("not an async-from-sync iterator"));
        heap.reject_promise(promise, err);
        return Ok(JsValue::from_obj_id(promise));
    };
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(JsValue::from_obj_id(promise));
    heap.push_temp_root(this_val);
    let res = body(heap, invoker, sync_iter, promise);
    heap.truncate_temp_roots(root_mark);
    if let Err(e) = res {
        heap.check_execution()?;
        let ev = error_to_js_value(heap, e);
        heap.reject_promise(promise, ev);
    }
    Ok(JsValue::from_obj_id(promise))
}

fn async_from_sync_iterator_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    async_from_sync_method(
        heap,
        invoker,
        this_val,
        |heap, invoker, sync_iter, promise| {
            let (_, next_method) =
                async_from_sync_record(heap, this_val).expect("receiver was checked");
            if !heap.is_callable_val(next_method) {
                return Err(JsError::type_error("Iterator next is not a function"));
            }
            let call_args = args.get(..1).unwrap_or(&[]);
            let result = invoker.invoke(heap, next_method, sync_iter, call_args)?;
            if !result.is_object_like() {
                return Err(JsError::type_error("Iterator result is not an object"));
            }
            async_from_sync_continuation(heap, invoker, result, promise, sync_iter, true)
        },
    )
}

fn async_from_sync_iterator_return(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    async_from_sync_method(
        heap,
        invoker,
        this_val,
        |heap, invoker, sync_iter, promise| {
            let k_return = heap.intern("return");
            let method = heap.get_property_invoker(invoker, sync_iter, k_return)?;
            if method.is_undefined() || method.is_null() {
                let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                let result = make_iter_result(heap, value, true);
                heap.fulfill_promise_direct(promise, result);
                return Ok(());
            }
            if !heap.is_callable_val(method) {
                return Err(JsError::type_error("Iterator return is not a function"));
            }
            let call_args = args.get(..1).unwrap_or(&[]);
            let result = invoker.invoke(heap, method, sync_iter, call_args)?;
            if !result.is_object_like() {
                return Err(JsError::type_error("Iterator result is not an object"));
            }
            async_from_sync_continuation(heap, invoker, result, promise, sync_iter, false)
        },
    )
}

fn async_from_sync_iterator_throw(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    async_from_sync_method(
        heap,
        invoker,
        this_val,
        |heap, invoker, sync_iter, promise| {
            let k_throw = heap.intern("throw");
            let method = heap.get_property_invoker(invoker, sync_iter, k_throw)?;
            if method.is_undefined() || method.is_null() {
                // The delegating code cannot forward the throw, so close the sync iterator
                // and report the protocol violation.
                sync_iterator_close_normal(heap, invoker, sync_iter)?;
                return Err(JsError::type_error(
                    "The iterator does not provide a 'throw' method",
                ));
            }
            if !heap.is_callable_val(method) {
                return Err(JsError::type_error("Iterator throw is not a function"));
            }
            let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
            let result = invoker.invoke(heap, method, sync_iter, &[value])?;
            if !result.is_object_like() {
                return Err(JsError::type_error("Iterator result is not an object"));
            }
            async_from_sync_continuation(heap, invoker, result, promise, sync_iter, true)
        },
    )
}

/// `IteratorClose(iteratorRecord, NormalCompletion)`: calls `return` and requires
/// its result to be an object.
fn sync_iterator_close_normal(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    iter: JsValue,
) -> JsResult<()> {
    let k_return = heap.intern("return");
    let method = heap.get_property_invoker(invoker, iter, k_return)?;
    if method.is_undefined() || method.is_null() {
        return Ok(());
    }
    if !heap.is_callable_val(method) {
        return Err(JsError::type_error("Iterator return is not a function"));
    }
    let result = invoker.invoke(heap, method, iter, &[])?;
    if !result.is_object_like() {
        return Err(JsError::type_error("Iterator result is not an object"));
    }
    Ok(())
}

/// `AsyncFromSyncIteratorContinuation`: settles `promise` with the sync `result`
/// after awaiting its value, closing the sync iterator when that value rejects.
fn async_from_sync_continuation(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    result: JsValue,
    promise: ObjId,
    sync_iter: JsValue,
    close_on_rejection: bool,
) -> JsResult<()> {
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(result);
    let res = (|| -> JsResult<()> {
        let k_done = heap.intern("done");
        let done_val = heap.get_property_invoker(invoker, result, k_done)?;
        let done = heap.to_boolean(done_val);
        let k_value = heap.intern("value");
        let value = heap.get_property_invoker(invoker, result, k_value)?;
        heap.push_temp_root(value);
        let wrapper = match heap.promise_resolve_value(invoker, value) {
            Ok(p) => p,
            Err(e) => {
                if !done && close_on_rejection {
                    heap.iterator_close_on_error(invoker, sync_iter, &e);
                }
                return Err(e);
            }
        };
        heap.push_temp_root(JsValue::from_obj_id(wrapper));
        let unwrap_state = heap.alloc_object();
        let k_state_done = heap.intern("__done__");
        heap.set_object_prop(unwrap_state, k_state_done, JsValue::from_bool(done));
        let on_fulfilled = heap.alloc_exotic_object(
            Some(heap.protos.function_proto),
            ExoticObject::BoundNative {
                func: async_from_sync_unwrap,
                state: unwrap_state,
                is_constructor: false,
            },
        );
        heap.push_temp_root(JsValue::from_obj_id(on_fulfilled));
        let on_rejected = if done || !close_on_rejection {
            None
        } else {
            let close_state = heap.alloc_object();
            let k_iter = heap.intern("__iter__");
            heap.set_object_prop(close_state, k_iter, sync_iter);
            let f = heap.alloc_exotic_object(
                Some(heap.protos.function_proto),
                ExoticObject::BoundNative {
                    func: async_from_sync_close_on_rejection,
                    state: close_state,
                    is_constructor: false,
                },
            );
            Some(JsValue::from_obj_id(f))
        };
        heap.attach_promise_reaction(
            wrapper,
            PromiseReaction::Then {
                on_fulfilled: Some(JsValue::from_obj_id(on_fulfilled)),
                on_rejected,
                target_promise: promise,
            },
        );
        Ok(())
    })();
    heap.truncate_temp_roots(root_mark);
    res
}

/// Fulfillment step of `AsyncFromSyncIteratorContinuation`: builds the iterator result
/// for the awaited value.
fn async_from_sync_unwrap(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let k_done = heap.intern("__done__");
    let done = this_val
        .as_obj_id()
        .is_some_and(|oid| heap.get_object_prop(oid, k_done).as_bool() == Some(true));
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    Ok(make_iter_result(heap, value, done))
}

/// Rejection step of `AsyncFromSyncIteratorContinuation`: closes the sync iterator and
/// rethrows the rejection reason.
fn async_from_sync_close_on_rejection(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let reason = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let err = JsError::Thrown(reason);
    if let Some(oid) = this_val.as_obj_id() {
        let k_iter = heap.intern("__iter__");
        let iter = heap.get_object_prop(oid, k_iter);
        heap.iterator_close_on_error(invoker, iter, &err);
    }
    Err(err)
}

fn async_generator_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "AsyncGenerator.prototype.next called on non-generator",
        ));
    };
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    invoker.resume_async_generator(heap, oid, arg, GeneratorResumeKind::Next)
}

fn async_generator_return(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "AsyncGenerator.prototype.return called on non-generator",
        ));
    };
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    invoker.resume_async_generator(heap, oid, arg, GeneratorResumeKind::Return)
}

fn async_generator_throw(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "AsyncGenerator.prototype.throw called on non-generator",
        ));
    };
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    invoker.resume_async_generator(heap, oid, arg, GeneratorResumeKind::Throw)
}

// ============================================================================
// Native Built-in Callbacks: Promise, queueMicrotask
// ============================================================================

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

fn builtin_queue_microtask(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "queueMicrotask callback is not a function",
        ));
    }
    heap.enqueue_microtask(Microtask::Invoke {
        callee: cb,
        this_val: JsValue::UNDEFINED,
        args: Vec::new(),
    });
    Ok(JsValue::UNDEFINED)
}
