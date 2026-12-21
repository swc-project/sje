//! Exotic object payloads (Generators, Promises, Iterators, and future built-ins)
//! stored inside [`crate::heap::ObjectRareData`] so plain JS objects pay zero overhead.

use std::{collections::VecDeque, rc::Rc};

use sje_value::{FuncId, JsValue, MapId, ObjId, SetId, StrId};
use smallvec::SmallVec;

use crate::heap::UpvalueId;

/// Resume mode for `Generator.prototype.{next,return,throw}` and async generators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratorResumeKind {
    Next,
    Return,
    Throw,
}

/// Lifecycle status of a JS generator or async function frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratorStatus {
    SuspendedStart,
    SuspendedYield,
    SuspendedAwait,
    Executing,
    Completed,
}

/// Queued `.next()` / `.return()` / `.throw()` request for an `async function*`.
#[derive(Clone, Copy, Debug)]
pub struct AsyncGenRequest {
    pub kind: GeneratorResumeKind,
    pub val: JsValue,
    pub promise_id: ObjId,
}

/// Suspended VM frame owned by a `Generator`, `AsyncFunction`, or `AsyncGenerator`.
#[derive(Clone, Debug)]
pub struct GeneratorState {
    pub proto_id: u32,
    pub closure_id: Option<FuncId>,
    pub this_val: JsValue,
    pub regs: Vec<JsValue>,
    pub pc: usize,
    pub local_cells: SmallVec<[UpvalueId; 4]>,
    pub arguments_obj: Option<ObjId>,
    pub status: GeneratorStatus,
    pub is_async: bool,
    pub is_generator: bool,
    pub yield_dst: u16,
    /// When an `async` function or `async function*` executes or suspends on an
    /// internal `await`, stores the active result Promise so GC keeps it alive.
    pub pending_promise: Option<ObjId>,
    /// FIFO request queue for `async function*` `.next()`/`.return()`/`.throw()` calls.
    pub async_queue: VecDeque<AsyncGenRequest>,
    /// True while awaiting an external `asyncGen.return(val)` argument that must
    /// resume the suspended generator frame to run active cleanup handlers.
    pub awaiting_return_resume: bool,
}

/// Lifecycle state of an ECMAScript `Promise`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromiseStatus {
    Pending,
    Fulfilled(JsValue),
    Rejected(JsValue),
}

/// A reaction registered via `.then()` or an internal `await` suspension.
#[derive(Clone, Debug)]
pub enum PromiseReaction {
    /// Standard `.then(onFulfilled, onRejected)` chaining into `target_promise`.
    Then {
        on_fulfilled: Option<JsValue>,
        on_rejected: Option<JsValue>,
        target_promise: ObjId,
    },
    /// `.then(onFulfilled, onRejected)` whose derived promise comes from a
    /// `PromiseCapability` of a constructor other than the intrinsic `%Promise%`.
    ThenCapability {
        on_fulfilled: Option<JsValue>,
        on_rejected: Option<JsValue>,
        resolve: JsValue,
        reject: JsValue,
    },
    /// Internal `await` continuation resuming an `async` function or `async function*`.
    ResumeAsync { gen_obj: ObjId, promise_id: ObjId },
    /// Awaits the argument of an external `asyncGen.return(val)` call before
    /// settling the queued request and draining subsequent requests.
    AsyncGenReturn { gen_obj: ObjId, promise_id: ObjId },
    /// Settles the asynchronous evaluation of the module with namespace object `namespace`
    /// (ECMA-262 AsyncModuleExecutionFulfilled and AsyncModuleExecutionRejected) when the
    /// promise of its body settles.
    ModuleAsync { namespace: ObjId },
}

impl PromiseReaction {
    /// Calls `f` with every heap value that the reaction keeps alive.
    pub fn for_each_value(&self, mut f: impl FnMut(JsValue)) {
        match *self {
            Self::Then {
                on_fulfilled,
                on_rejected,
                target_promise,
            } => {
                on_fulfilled.into_iter().for_each(&mut f);
                on_rejected.into_iter().for_each(&mut f);
                f(JsValue::from_obj_id(target_promise));
            }
            Self::ThenCapability {
                on_fulfilled,
                on_rejected,
                resolve,
                reject,
            } => {
                on_fulfilled.into_iter().for_each(&mut f);
                on_rejected.into_iter().for_each(&mut f);
                f(resolve);
                f(reject);
            }
            Self::ResumeAsync {
                gen_obj,
                promise_id,
            }
            | Self::AsyncGenReturn {
                gen_obj,
                promise_id,
            } => {
                f(JsValue::from_obj_id(gen_obj));
                f(JsValue::from_obj_id(promise_id));
            }
            Self::ModuleAsync { namespace } => f(JsValue::from_obj_id(namespace)),
        }
    }
}

/// Internal slots of an ECMAScript `Promise` object.
#[derive(Clone, Debug)]
pub struct PromiseState {
    pub status: PromiseStatus,
    pub reactions: Vec<PromiseReaction>,
    pub handled: bool,
}

impl PromiseState {
    pub fn pending() -> Self {
        Self {
            status: PromiseStatus::Pending,
            reactions: Vec::new(),
            handled: false,
        }
    }
}

/// Kind of built-in collection iterator (`values`, `keys`, `entries`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterKind {
    Values,
    Keys,
    Entries,
}

/// ECMAScript Iterator Record: an iterator object and its cached `next` method.
#[derive(Clone, Copy, Debug)]
pub struct IteratorRecord {
    pub iterator: JsValue,
    /// Cached `iterator.next` method, or `None` for a built-in iterator whose `next` is
    /// the original built-in method.
    pub next_method: Option<JsValue>,
}

/// How `Iterator.zip` and `Iterator.zipKeyed` handle iterators of different lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZipMode {
    /// Stop when any iterator is done.
    Shortest,
    /// Continue until all iterators are done, using padding values for done iterators.
    Longest,
    /// Throw a `TypeError` when the iterators are not done at the same time.
    Strict,
}

/// State of a lazy ES2025 `Iterator.prototype` helper iterator.
#[derive(Clone, Debug)]
pub enum IteratorHelperState {
    /// `Iterator.zip` and `Iterator.zipKeyed` helper.
    Zip {
        /// Underlying iterators. `None` marks an iterator that is no longer open.
        iters: Vec<Option<IteratorRecord>>,
        mode: ZipMode,
        /// Values that `ZipMode::Longest` uses for done iterators.
        padding: Rc<[JsValue]>,
        /// Property keys of `Iterator.zipKeyed` results, or `None` for `Iterator.zip`.
        keys: Option<Rc<[JsValue]>>,
        status: GeneratorStatus,
    },
    Map {
        inner: IteratorRecord,
        callback: JsValue,
        counter: usize,
        status: GeneratorStatus,
    },
    Filter {
        inner: IteratorRecord,
        callback: JsValue,
        counter: usize,
        status: GeneratorStatus,
    },
    Take {
        inner: IteratorRecord,
        remaining: f64,
        status: GeneratorStatus,
    },
    Drop {
        inner: IteratorRecord,
        remaining: f64,
        status: GeneratorStatus,
    },
    /// `Iterator.prototype.chunks` helper.
    Chunks {
        inner: IteratorRecord,
        size: u32,
        /// Whether `inner` is done and the helper yielded its last, partial chunk.
        exhausted: bool,
        status: GeneratorStatus,
    },
    /// `Iterator.prototype.windows` helper.
    Windows {
        inner: IteratorRecord,
        size: u32,
        /// Whether the helper yields a last window shorter than `size` (`"allow-partial"`).
        allow_partial: bool,
        /// Values of the current window.
        buffer: VecDeque<JsValue>,
        /// Whether `inner` is done and the helper yielded its last, partial window.
        exhausted: bool,
        status: GeneratorStatus,
    },
    FlatMap {
        inner: IteratorRecord,
        callback: JsValue,
        counter: usize,
        current_inner: Option<IteratorRecord>,
        status: GeneratorStatus,
    },
    /// `Iterator.concat` helper.
    Concat {
        /// `[[OpenMethod]]` and `[[Iterable]]` of each argument, stored as pairs.
        iterables: Rc<[JsValue]>,
        /// Index of the next pair in `iterables` to open.
        next_pair: usize,
        /// Iterator of the iterable that the helper currently reads.
        current: Option<IteratorRecord>,
        status: GeneratorStatus,
    },
    /// `Iterator.from` wrapper (`%WrapForValidIteratorPrototype%` object).
    Wrap { inner: IteratorRecord },
}

impl IteratorRecord {
    /// Pushes the GC-visible values of this record onto `worklist`.
    pub fn trace(&self, worklist: &mut Vec<JsValue>) {
        worklist.push(self.iterator);
        if let Some(next) = self.next_method {
            worklist.push(next);
        }
    }
}

impl IteratorHelperState {
    /// Pushes the GC-visible values of this helper onto `worklist`.
    pub fn trace(&self, worklist: &mut Vec<JsValue>) {
        match self {
            Self::Map {
                inner, callback, ..
            }
            | Self::Filter {
                inner, callback, ..
            } => {
                inner.trace(worklist);
                worklist.push(*callback);
            }
            Self::Take { inner, .. }
            | Self::Drop { inner, .. }
            | Self::Chunks { inner, .. }
            | Self::Wrap { inner } => {
                inner.trace(worklist);
            }
            Self::Windows { inner, buffer, .. } => {
                inner.trace(worklist);
                worklist.extend(buffer.iter().copied());
            }
            Self::Zip {
                iters,
                padding,
                keys,
                ..
            } => {
                for iter in iters.iter().flatten() {
                    iter.trace(worklist);
                }
                worklist.extend_from_slice(padding);
                if let Some(keys) = keys {
                    worklist.extend_from_slice(keys);
                }
            }
            Self::FlatMap {
                inner,
                callback,
                current_inner,
                ..
            } => {
                inner.trace(worklist);
                worklist.push(*callback);
                if let Some(ci) = current_inner {
                    ci.trace(worklist);
                }
            }
            Self::Concat {
                iterables, current, ..
            } => {
                worklist.extend_from_slice(iterables);
                if let Some(cur) = current {
                    cur.trace(worklist);
                }
            }
        }
    }
}

/// State of a bound function exotic object created by `Function.prototype.bind`.
#[derive(Clone, Debug)]
pub struct BoundFunctionState {
    pub target: JsValue,
    pub bound_this: JsValue,
    pub bound_args: Vec<JsValue>,
}

/// State of a RegExp String Iterator created by the generic
/// `RegExp.prototype[Symbol.matchAll]`.
#[derive(Clone, Debug)]
pub struct RegExpStringIteratorState {
    /// The RegExp object that `CreateRegExpStringIterator` received as `R`.
    pub matcher: JsValue,
    /// The string to match.
    pub string: StrId,
    pub global: bool,
    pub full_unicode: bool,
    pub done: bool,
}

/// Exotic internal slots attached to specialized ECMAScript objects.
///
/// Any object carrying `ExoticObject` sets `FastObjectView.flags = 1`, keeping
/// plain object inline-cache paths completely branch-free.
#[derive(Clone, Debug)]
pub enum ExoticObject {
    Generator(Box<GeneratorState>),
    Promise(Box<PromiseState>),
    ArrayIterator {
        target: JsValue,
        index: usize,
        kind: IterKind,
    },
    StringIterator {
        target: StrId,
        /// UTF-16 unit offset for unpaired strings, UTF-8 byte offset otherwise.
        offset: usize,
    },
    /// A RegExp String Iterator that calls the `exec` method of `matcher` on
    /// each step, for a matcher whose `exec` may be user code.
    RegExpStringIterator(Box<RegExpStringIteratorState>),
    MapIterator {
        target: MapId,
        index: usize,
        kind: IterKind,
    },
    SetIterator {
        target: SetId,
        index: usize,
        kind: IterKind,
    },
    IteratorHelper(Box<IteratorHelperState>),
    /// `CreateAsyncFromSyncIterator` wrapper around a sync iterator record.
    AsyncFromSyncIterator {
        iterator: JsValue,
        next_method: JsValue,
    },
    /// Bound `resolve` or `reject` closure function created for a `Promise`.
    PromiseResolver {
        promise_id: ObjId,
        is_reject: bool,
        already_resolved: ObjId,
    },
    /// Bound native callback with a state object passed as `this_val` when called.
    BoundNative {
        func: crate::heap::NativeFn,
        state: ObjId,
        is_constructor: bool,
    },
    /// Bound function exotic object created by `Function.prototype.bind`.
    BoundFunction(Box<BoundFunctionState>),
    /// Compiled ECMAScript `RegExp` object.
    RegExp(Box<crate::regexp::RegExpState>),
    /// ECMAScript `Proxy` exotic object.
    Proxy(Box<crate::proxy_reflect::ProxyState>),
    /// ECMAScript `WeakMap` collection.
    WeakMap(Box<crate::weak::WeakMapState>),
    /// ECMAScript `WeakSet` collection.
    WeakSet(Box<crate::weak::WeakSetState>),
    /// ECMAScript `WeakRef` weak reference.
    WeakRef(Box<crate::weak::WeakRefState>),
    /// ECMAScript `FinalizationRegistry` cleanup registry.
    FinalizationRegistry(Box<crate::weak::FinalizationRegistryState>),
    /// `[[DisposableState]]` and `[[DisposeCapability]]` of a `DisposableStack`, or
    /// `[[AsyncDisposableState]]` and `[[DisposeCapability]]` of an `AsyncDisposableStack`.
    DisposableStack(Box<crate::disposable::DisposableStackState>),
    /// ECMAScript `ArrayBuffer` or `SharedArrayBuffer`.
    ArrayBuffer(Box<crate::binary::ArrayBufferState>),
    /// ECMAScript `DataView`.
    DataView(Box<crate::binary::DataViewState>),
    /// ECMAScript `TypedArray` (all 12 element types).
    TypedArray(Box<crate::binary::TypedArrayState>),
    /// ECMAScript `Date` storing UTC epoch milliseconds (`f64::NAN` for Invalid Date).
    Date(f64),
    /// ECMAScript module namespace exotic object.
    ModuleNamespace(Box<crate::module_namespace::ModuleNamespaceState>),
    /// A `Temporal` object (`Temporal.Duration`, `Temporal.PlainDate`, and so on).
    Temporal(Box<crate::temporal::Temporal>),
    /// A `Boolean`, `Number`, `String`, `Symbol`, or `BigInt` wrapper object. The value is
    /// the primitive in its `[[BooleanData]]`, `[[NumberData]]`, `[[StringData]]`,
    /// `[[SymbolData]]`, or `[[BigIntData]]` internal slot. A `String` wrapper is also a
    /// String exotic object (ECMA-262 10.4.3) with read-only own index properties.
    PrimitiveWrapper(JsValue),
    /// The `[[ParameterMap]]` of a mapped arguments object (ECMA-262 10.4.4).
    MappedArguments(Box<crate::arguments::MappedArgumentsState>),
    /// A frozen object created by `JSON.rawJSON` (ECMA-262 `[[IsRawJSON]]` internal slot).
    /// Its `rawJSON` own property holds the text that `JSON.stringify` writes.
    RawJson,
}

/// A dynamic `import()` whose module the host loads, links, and evaluates once the
/// microtask queue is empty, as the completion of an asynchronous host load does.
#[derive(Clone, Debug)]
pub struct DynamicImport {
    /// The promise that `import()` returned.
    pub promise: ObjId,
    pub specifier: String,
    /// The key of the module or script that called `import()`, which resolves `specifier`.
    pub referrer: Option<String>,
    /// Whether the import has the attribute `type: "json"`.
    pub is_json: bool,
    /// Whether the import is `import.defer()`.
    pub is_defer: bool,
}

/// FIFO microtask job executed during `Heap::drain_microtasks`.
#[derive(Clone, Debug)]
pub enum Microtask {
    PromiseReaction {
        promise_id: ObjId,
        reaction: PromiseReaction,
    },
    Invoke {
        callee: JsValue,
        this_val: JsValue,
        args: Vec<JsValue>,
    },
    /// `NewPromiseResolveThenableJob` for a native `thenable` promise whose `then` is the
    /// intrinsic `%Promise.prototype.then%`. It resolves `promise_id` without allocating
    /// resolving functions when `thenable` uses the intrinsic `%Promise%` species.
    ResolveThenable { promise_id: ObjId, thenable: ObjId },
}

impl Microtask {
    /// Calls `f` with every heap value that the job keeps alive.
    pub fn for_each_value(&self, mut f: impl FnMut(JsValue)) {
        match self {
            Self::PromiseReaction {
                promise_id,
                reaction,
            } => {
                f(JsValue::from_obj_id(*promise_id));
                reaction.for_each_value(f);
            }
            Self::Invoke {
                callee,
                this_val,
                args,
            } => {
                f(*callee);
                f(*this_val);
                args.iter().copied().for_each(f);
            }
            Self::ResolveThenable {
                promise_id,
                thenable,
            } => {
                f(JsValue::from_obj_id(*promise_id));
                f(JsValue::from_obj_id(*thenable));
            }
        }
    }
}
