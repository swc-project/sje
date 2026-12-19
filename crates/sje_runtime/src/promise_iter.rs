//! ECMAScript Iteration protocol, ES2025 Iterator helpers, Generators,
//! Promises, AggregateError, and FIFO microtask queue.

use sje_value::{JsValue, MapId, NativeFnId, ObjId, SetId, StrId, SymId};

use crate::{
    error::{JsError, JsResult},
    exotic::{
        ExoticObject, GeneratorResumeKind, GeneratorStatus, IterKind, IteratorHelperState,
        Microtask, PromiseReaction, PromiseState, PromiseStatus,
    },
    heap::{Heap, JsInvoker, PropKey, PropKind},
};

/// ECMAScript iterator record retaining an iterator object and its cached `next` method.
#[derive(Clone, Copy, Debug)]
pub struct IteratorRecord {
    pub iterator: JsValue,
    /// Cached `iterator.next` method for non-fast-path iterators (`None` for built-in exotic iterators).
    pub next_method: Option<JsValue>,
}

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
    // --- Iterator.prototype & AsyncIterator.prototype ---
    let iter_proto = heap.protos.iterator_proto;
    let sym_iter = heap.well_known_symbols.iterator;
    let self_fn = heap.register_native_fn("[Symbol.iterator]", 0, return_this);
    heap.set_object_symbol_prop(iter_proto, sym_iter, JsValue::from_native_fn_id(self_fn));

    heap.install_methods(
        iter_proto,
        &[
            ("map", 1, iter_helper_map),
            ("filter", 1, iter_helper_filter),
            ("take", 1, iter_helper_take),
            ("drop", 1, iter_helper_drop),
            ("flatMap", 1, iter_helper_flat_map),
            ("reduce", 1, iter_helper_reduce),
            ("toArray", 0, iter_helper_to_array),
            ("forEach", 1, iter_helper_for_each),
            ("some", 1, iter_helper_some),
            ("every", 1, iter_helper_every),
            ("find", 1, iter_helper_find),
        ],
    );
    let next_key = heap.intern("next");
    let builtin_next_id = heap.register_native_fn("next", 0, builtin_iter_next);
    heap.set_object_prop(
        iter_proto,
        next_key,
        JsValue::from_native_fn_id(builtin_next_id),
    );
    heap.builtin_iter_fns.next_key = Some(next_key);
    heap.builtin_iter_fns.builtin_iter_next = Some(builtin_next_id);
    install_method(heap, iter_proto, "return", 1, builtin_iter_return);

    // Iterator global object with Iterator.from
    let iter_ctor = heap.alloc_object();
    let proto_key = heap.well_known.prototype;
    heap.set_object_prop(iter_ctor, proto_key, JsValue::from_obj_id(iter_proto));
    install_method(heap, iter_ctor, "from", 1, iterator_from);
    heap.set_global("Iterator", JsValue::from_obj_id(iter_ctor));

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
    heap.set_object_prop(promise_ctor, proto_key, JsValue::from_obj_id(promise_proto));
    let call_key = heap.intern("__call__");
    let ctor_fn = heap.register_native_fn("Promise", 1, promise_ctor_fn);
    heap.set_object_prop(promise_ctor, call_key, JsValue::from_native_fn_id(ctor_fn));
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
    let k_ctor = heap.well_known.constructor;
    heap.set_object_prop(promise_proto, k_ctor, JsValue::from_obj_id(promise_ctor));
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
        let call_key = self.intern("__call__");
        let res_fn = self.register_native_fn("resolve", 1, promise_resolver_invoke);
        let rej_fn = self.register_native_fn("reject", 1, promise_resolver_invoke);

        let res_obj = self.alloc_exotic_object(
            Some(self.protos.function_proto),
            ExoticObject::PromiseResolver {
                promise_id,
                is_reject: false,
                already_resolved: flag,
            },
        );
        self.set_object_prop(res_obj, call_key, JsValue::from_native_fn_id(res_fn));

        let rej_obj = self.alloc_exotic_object(
            Some(self.protos.function_proto),
            ExoticObject::PromiseResolver {
                promise_id,
                is_reject: true,
                already_resolved: flag,
            },
        );
        self.set_object_prop(rej_obj, call_key, JsValue::from_native_fn_id(rej_fn));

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
        let proto = self.protos.iterator_proto;
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::ArrayIterator {
                target,
                index: 0,
                kind,
            },
        )
    }

    /// Allocates a Unicode code-point string iterator.
    pub fn alloc_string_iterator(&mut self, target: StrId) -> ObjId {
        let proto = self.protos.iterator_proto;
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
        let proto = self.protos.iterator_proto;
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
        let proto = self.protos.iterator_proto;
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

    #[inline]
    fn can_fast_step_builtin_iter(&self, oid: ObjId) -> bool {
        let Some(next_key) = self.builtin_iter_fns.next_key else {
            return false;
        };
        let obj = self.get_object(oid);
        obj.prototype == Some(self.protos.iterator_proto)
            && !self.has_own_object_prop(oid, next_key)
            && self.is_builtin_proto_str_fn(
                self.protos.iterator_proto,
                Some(next_key),
                self.builtin_iter_fns.builtin_iter_next,
            )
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
        iter.as_obj_id().is_some_and(|oid| {
            self.can_fast_step_builtin_iter(oid)
                && matches!(
                    self.get_object(oid).exotic(),
                    Some(
                        ExoticObject::ArrayIterator { .. }
                            | ExoticObject::StringIterator { .. }
                            | ExoticObject::MapIterator { .. }
                            | ExoticObject::SetIterator { .. }
                            | ExoticObject::IteratorHelper(_)
                    )
                )
        })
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

    /// Collects all items from any ECMAScript iterable into a `Vec<JsValue>`.
    pub fn collect_iterable(
        &mut self,
        invoker: &mut dyn JsInvoker,
        iterable: JsValue,
    ) -> JsResult<Vec<JsValue>> {
        // Fast path for plain arrays without auxiliary descriptors, custom @@iterator,
        // or overridden Iterator.prototype.next.
        if let Some(aid) = iterable.as_arr_id()
            && self.get_array(aid).extra_props.is_none()
            && self.is_builtin_proto_symbol_fn(
                self.protos.array_proto,
                self.well_known_symbols.iterator,
                self.builtin_iter_fns.arr_values,
            )
            && self.is_builtin_proto_str_fn(
                self.protos.iterator_proto,
                self.builtin_iter_fns.next_key,
                self.builtin_iter_fns.builtin_iter_next,
            )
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
        // Iterator.from wrappers forward next without a generator frame.
        if let IteratorHelperState::Wrap { inner, done } = helper.as_ref() {
            if *done {
                return Ok((JsValue::UNDEFINED, true));
            }
            let inner = *inner;
            let result = self.iterator_step_inner(invoker, inner, preserve_done_value)?;
            if result.1
                && let Some(ExoticObject::IteratorHelper(h)) = self.get_object_mut(oid).exotic_mut()
                && let IteratorHelperState::Wrap { done, .. } = h.as_mut()
            {
                *done = true;
            }
            return Ok(result);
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

    fn run_iterator_helper(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        state: IteratorHelperState,
    ) -> JsResult<(JsValue, bool)> {
        let (inner, callback, counter, filter) = match state {
            IteratorHelperState::Wrap { .. } => unreachable!(),
            IteratorHelperState::Map {
                inner,
                callback,
                counter,
                ..
            } => (inner, callback, counter, false),
            IteratorHelperState::Filter {
                inner,
                callback,
                counter,
                ..
            } => (inner, callback, counter, true),
            IteratorHelperState::Take {
                inner, remaining, ..
            } => {
                if remaining == 0 {
                    self.iterator_close(invoker, inner)?;
                    return Ok((JsValue::UNDEFINED, true));
                }
                let result = self.iterator_step(invoker, inner)?;
                if let Some(ExoticObject::IteratorHelper(h)) = self.get_object_mut(oid).exotic_mut()
                    && let IteratorHelperState::Take { remaining, .. } = h.as_mut()
                {
                    *remaining -= 1;
                }
                return Ok(result);
            }
            IteratorHelperState::Drop {
                inner, remaining, ..
            } => {
                for _ in 0..remaining {
                    if self.iterator_step(invoker, inner)?.1 {
                        return Ok((JsValue::UNDEFINED, true));
                    }
                }
                if let Some(ExoticObject::IteratorHelper(h)) = self.get_object_mut(oid).exotic_mut()
                    && let IteratorHelperState::Drop { remaining, .. } = h.as_mut()
                {
                    *remaining = 0;
                }
                return self.iterator_step(invoker, inner);
            }
            IteratorHelperState::FlatMap {
                inner,
                callback,
                mut counter,
                mut current_inner,
                ..
            } => loop {
                if let Some(ci) = current_inner {
                    let result = self
                        .iterator_step(invoker, ci)
                        .inspect_err(|err| self.iterator_close_on_error(invoker, inner, err))?;
                    if !result.1 {
                        return Ok(result);
                    }
                }
                let (value, done) = self.iterator_step(invoker, inner)?;
                if done {
                    return Ok((JsValue::UNDEFINED, true));
                }
                let mapped = invoker
                    .invoke(
                        self,
                        callback,
                        JsValue::UNDEFINED,
                        &[value, JsValue::from_number(counter as f64)],
                    )
                    .inspect_err(|err| self.iterator_close_on_error(invoker, inner, err))?;
                let next = self
                    .get_iterator(invoker, mapped, false)
                    .inspect_err(|err| self.iterator_close_on_error(invoker, inner, err))?;
                counter += 1;
                current_inner = Some(next);
                // Keep the inner iterator reachable while its next method runs.
                if let Some(ExoticObject::IteratorHelper(h)) = self.get_object_mut(oid).exotic_mut()
                    && let IteratorHelperState::FlatMap {
                        counter: c,
                        current_inner: slot,
                        ..
                    } = h.as_mut()
                {
                    *c = counter;
                    *slot = current_inner;
                }
            },
        };
        let mut counter = counter;
        loop {
            let (value, done) = self.iterator_step(invoker, inner)?;
            if done {
                return Ok((JsValue::UNDEFINED, true));
            }
            let mark = self.push_gc_root(value);
            let result = invoker.invoke(
                self,
                callback,
                JsValue::UNDEFINED,
                &[value, JsValue::from_number(counter as f64)],
            );
            self.truncate_gc_roots(mark);
            let mapped =
                result.inspect_err(|err| self.iterator_close_on_error(invoker, inner, err))?;
            counter += 1;
            if !filter || self.to_boolean(mapped) {
                if let Some(ExoticObject::IteratorHelper(h)) = self.get_object_mut(oid).exotic_mut()
                    && let IteratorHelperState::Map { counter: c, .. }
                    | IteratorHelperState::Filter { counter: c, .. } = h.as_mut()
                {
                    *c = counter;
                }
                return Ok((if filter { value } else { mapped }, false));
            }
        }
    }
}

impl IteratorHelperState {
    fn status_mut(&mut self) -> &mut GeneratorStatus {
        match self {
            Self::Map { status, .. }
            | Self::Filter { status, .. }
            | Self::Take { status, .. }
            | Self::Drop { status, .. }
            | Self::FlatMap { status, .. } => status,
            Self::Wrap { .. } => unreachable!(),
        }
    }

    fn complete(&mut self) {
        *self.status_mut() = GeneratorStatus::Completed;
        // Keep the inner iterator rooted until all close callbacks have returned.
        if let Self::FlatMap { current_inner, .. } = self {
            *current_inner = None;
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

fn builtin_iter_next(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "Iterator.prototype.next called on non-object",
        ));
    };
    let (val, done) = match heap.get_object(oid).exotic() {
        Some(ExoticObject::ArrayIterator { .. }) => heap.step_array_iterator(invoker, oid)?,
        Some(ExoticObject::StringIterator { .. }) => heap.step_string_iterator(oid),
        Some(ExoticObject::MapIterator { .. }) => heap.step_map_iterator(oid),
        Some(ExoticObject::SetIterator { .. }) => heap.step_set_iterator(oid),
        Some(ExoticObject::IteratorHelper(_)) => heap.step_iterator_helper(invoker, oid, true)?,
        _ => return Err(JsError::type_error("Incompatible iterator receiver")),
    };
    Ok(make_iter_result(heap, val, done))
}

fn builtin_iter_return(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let Some(oid) = this_val.as_obj_id() else {
        return Ok(make_iter_result(heap, val, true));
    };
    let Some(ExoticObject::IteratorHelper(helper)) = heap.get_object_mut(oid).exotic_mut() else {
        return Ok(make_iter_result(heap, val, true));
    };
    if let IteratorHelperState::Wrap { inner, .. } = helper.as_ref() {
        // A wrapper looks up the source's return method on every call, even after exhaustion.
        let inner = *inner;
        let key = heap.intern("return");
        let method = heap.get_property_invoker(invoker, inner, key)?;
        if method.is_nullish() {
            return Ok(make_iter_result(heap, JsValue::UNDEFINED, true));
        }
        return invoker.invoke(heap, method, inner, &[]);
    }
    if helper.resume(GeneratorResumeKind::Return)? {
        let (inner, current) = match **helper {
            IteratorHelperState::Map { inner, .. }
            | IteratorHelperState::Filter { inner, .. }
            | IteratorHelperState::Take { inner, .. }
            | IteratorHelperState::Drop { inner, .. } => (inner, None),
            IteratorHelperState::FlatMap {
                inner,
                current_inner,
                ..
            } => (inner, current_inner),
            IteratorHelperState::Wrap { .. } => unreachable!(),
        };
        let result = if let Some(current) = current
            && let Err(err) = heap.iterator_close(invoker, current)
        {
            heap.iterator_close_on_error(invoker, inner, &err);
            Err(err)
        } else {
            heap.iterator_close(invoker, inner)
        };
        if let Some(ExoticObject::IteratorHelper(helper)) = heap.get_object_mut(oid).exotic_mut() {
            helper.complete();
        }
        result?;
    }
    Ok(make_iter_result(heap, JsValue::UNDEFINED, true))
}

fn iterator_from(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let iter = if arg.is_string() || arg.is_array() || arg.is_map() || arg.is_set() {
        heap.get_iterator(invoker, arg, false)?
    } else if arg.is_object_like() {
        let sym = heap.well_known_symbols.iterator;
        let method = heap.get_prop_key_invoker(invoker, arg, crate::heap::PropKey::Sym(sym))?;
        if heap.is_callable_val(method) {
            invoker.invoke(heap, method, arg, &[])?
        } else {
            arg
        }
    } else {
        return Err(JsError::type_error(
            "Iterator.from requires an object or string",
        ));
    };
    // If already inherits from Iterator.prototype, return directly.
    if let Some(oid) = iter.as_obj_id() {
        let mut cur = heap.get_object(oid).prototype;
        while let Some(p) = cur {
            if p == heap.protos.iterator_proto {
                return Ok(iter);
            }
            cur = heap.get_object(p).prototype;
        }
    }
    let proto = heap.protos.iterator_proto;
    let wrapped = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::IteratorHelper(Box::new(IteratorHelperState::Wrap {
            inner: iter,
            done: false,
        })),
    );
    Ok(JsValue::from_obj_id(wrapped))
}

fn iter_helper_map(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "Iterator.prototype.map callback is not a function",
        ));
    }
    let proto = heap.protos.iterator_proto;
    let id = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::IteratorHelper(Box::new(IteratorHelperState::Map {
            inner: this_val,
            callback: cb,
            counter: 0,
            status: GeneratorStatus::SuspendedStart,
        })),
    );
    Ok(JsValue::from_obj_id(id))
}

fn iter_helper_filter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "Iterator.prototype.filter predicate is not a function",
        ));
    }
    let proto = heap.protos.iterator_proto;
    let id = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::IteratorHelper(Box::new(IteratorHelperState::Filter {
            inner: this_val,
            callback: cb,
            counter: 0,
            status: GeneratorStatus::SuspendedStart,
        })),
    );
    Ok(JsValue::from_obj_id(id))
}

fn iter_helper_take(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    if n.is_nan() || n < 0.0 {
        return Err(JsError::range_error(
            "Iterator.prototype.take limit must be >= 0",
        ));
    }
    let remaining = if n.is_infinite() {
        usize::MAX
    } else {
        n.trunc() as usize
    };
    let proto = heap.protos.iterator_proto;
    let id = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::IteratorHelper(Box::new(IteratorHelperState::Take {
            inner: this_val,
            remaining,
            status: GeneratorStatus::SuspendedStart,
        })),
    );
    Ok(JsValue::from_obj_id(id))
}

fn iter_helper_drop(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    if n.is_nan() || n < 0.0 {
        return Err(JsError::range_error(
            "Iterator.prototype.drop limit must be >= 0",
        ));
    }
    let remaining = if n.is_infinite() {
        usize::MAX
    } else {
        n.trunc() as usize
    };
    let proto = heap.protos.iterator_proto;
    let id = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::IteratorHelper(Box::new(IteratorHelperState::Drop {
            inner: this_val,
            remaining,
            status: GeneratorStatus::SuspendedStart,
        })),
    );
    Ok(JsValue::from_obj_id(id))
}

fn iter_helper_flat_map(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error(
            "Iterator.prototype.flatMap mapper is not a function",
        ));
    }
    let proto = heap.protos.iterator_proto;
    let id = heap.alloc_exotic_object(
        Some(proto),
        ExoticObject::IteratorHelper(Box::new(IteratorHelperState::FlatMap {
            inner: this_val,
            callback: cb,
            counter: 0,
            current_inner: None,
            status: GeneratorStatus::SuspendedStart,
        })),
    );
    Ok(JsValue::from_obj_id(id))
}

fn iter_helper_to_array(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let out_id = heap.alloc_array(Vec::new());
    let root_mark = heap.push_gc_root(JsValue::from_arr_id(out_id));
    let res = (|| -> JsResult<()> {
        loop {
            let (v, done) = heap.iterator_step(invoker, this_val)?;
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

fn iter_helper_for_each(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error("forEach callback is not a function"));
    }
    let mut idx = 0usize;
    loop {
        let (v, done) = heap.iterator_step(invoker, this_val)?;
        if done {
            break;
        }
        if let Err(e) = invoker.invoke(
            heap,
            cb,
            JsValue::UNDEFINED,
            &[v, JsValue::from_number(idx as f64)],
        ) {
            let _ = heap.iterator_close(invoker, this_val);
            return Err(e);
        }
        idx += 1;
    }
    Ok(JsValue::UNDEFINED)
}

fn iter_helper_reduce(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error("reduce callback is not a function"));
    }
    let mut idx = 0usize;
    let mut acc = if args.len() >= 2 {
        args[1]
    } else {
        let (first, done) = heap.iterator_step(invoker, this_val)?;
        if done {
            return Err(JsError::type_error(
                "Reduce of empty iterator with no initial value",
            ));
        }
        idx = 1;
        first
    };
    let acc_slot = heap.push_gc_root(acc);
    let res = (|| -> JsResult<JsValue> {
        loop {
            let (v, done) = heap.iterator_step(invoker, this_val)?;
            if done {
                break;
            }
            match invoker.invoke(
                heap,
                cb,
                JsValue::UNDEFINED,
                &[acc, v, JsValue::from_number(idx as f64)],
            ) {
                Ok(next) => {
                    acc = next;
                    heap.temp_roots[acc_slot] = acc;
                }
                Err(e) => {
                    let _ = heap.iterator_close(invoker, this_val);
                    return Err(e);
                }
            }
            idx += 1;
        }
        Ok(acc)
    })();
    heap.truncate_gc_roots(acc_slot);
    res
}

fn iter_helper_some(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error("some predicate is not a function"));
    }
    let mut idx = 0usize;
    loop {
        let (v, done) = heap.iterator_step(invoker, this_val)?;
        if done {
            return Ok(JsValue::FALSE);
        }
        match invoker.invoke(
            heap,
            cb,
            JsValue::UNDEFINED,
            &[v, JsValue::from_number(idx as f64)],
        ) {
            Ok(res) if heap.to_boolean(res) => {
                heap.iterator_close(invoker, this_val)?;
                return Ok(JsValue::TRUE);
            }
            Ok(_) => {}
            Err(e) => {
                let _ = heap.iterator_close(invoker, this_val);
                return Err(e);
            }
        }
        idx += 1;
    }
}

fn iter_helper_every(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error("every predicate is not a function"));
    }
    let mut idx = 0usize;
    loop {
        let (v, done) = heap.iterator_step(invoker, this_val)?;
        if done {
            return Ok(JsValue::TRUE);
        }
        match invoker.invoke(
            heap,
            cb,
            JsValue::UNDEFINED,
            &[v, JsValue::from_number(idx as f64)],
        ) {
            Ok(res) if !heap.to_boolean(res) => {
                heap.iterator_close(invoker, this_val)?;
                return Ok(JsValue::FALSE);
            }
            Ok(_) => {}
            Err(e) => {
                let _ = heap.iterator_close(invoker, this_val);
                return Err(e);
            }
        }
        idx += 1;
    }
}

fn iter_helper_find(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(cb) {
        return Err(JsError::type_error("find predicate is not a function"));
    }
    let mut idx = 0usize;
    let val_slot = heap.push_gc_root(JsValue::UNDEFINED);
    let found = (|| -> JsResult<JsValue> {
        loop {
            let (v, done) = heap.iterator_step(invoker, this_val)?;
            if done {
                return Ok(JsValue::UNDEFINED);
            }
            heap.temp_roots[val_slot] = v;
            match invoker.invoke(
                heap,
                cb,
                JsValue::UNDEFINED,
                &[v, JsValue::from_number(idx as f64)],
            ) {
                Ok(res) if heap.to_boolean(res) => {
                    heap.iterator_close(invoker, this_val)?;
                    return Ok(v);
                }
                Ok(_) => {}
                Err(e) => {
                    let _ = heap.iterator_close(invoker, this_val);
                    return Err(e);
                }
            }
            idx += 1;
        }
    })();
    heap.truncate_gc_roots(val_slot);
    found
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

fn promise_resolver_invoke(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    // Note: when called via `resolve(x)` from JS, `this_val` is the resolver object
    // because `__call__` dispatch passes the callable object as `this_val` (wait — let's check!).
    // Wait: if `Vm::dispatch_call_from_regs` passes `recv` (`UNDEFINED`) for `callee.is_obj_id()`,
    // we also support invoking `ExoticObject::PromiseResolver` directly in `Vm`!
    let Some(oid) = this_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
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

/// Invokes a `PromiseResolver` exotic object directly (called by VM/invoker when calling an object).
pub fn invoke_promise_resolver(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    resolver_oid: ObjId,
    args: &[JsValue],
) -> JsResult<JsValue> {
    promise_resolver_invoke(heap, invoker, JsValue::from_obj_id(resolver_oid), args)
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
