//! Run JavaScript in isolated, reusable VM contexts.
//!
//! ```
//! use sje_embed::Engine;
//!
//! let mut cx = Engine::new().context();
//! let double = cx.eval("x => x * 2")?;
//! let input = cx.eval("21")?;
//! let output = cx.call(&double, &[input])?;
//! assert_eq!(cx.display(&output)?, "42");
//! # Ok::<_, sje_embed::Error>(())
//! ```

mod bindings;
mod convert;
mod jobs;

pub use bindings::{Host, HostFunction};
pub use sje_runtime::{CancellationToken, ExecutionLimits, TerminationReason};

#[cfg(feature = "serde")]
pub use convert::Json;
pub use convert::{FromJs, IntoJs, Scope};

use std::fmt;

use sje_compiler::{CompiledModule, compile_source};
use sje_runtime::{Heap, JsError, JsInvoker, JsResult, heap::Persistent};
use sje_value::JsValue;
use sje_vm::Vm;

/// The result of a host operation.
pub type Result<T> = std::result::Result<T, Error>;

/// A failure at the Rust or JavaScript boundary.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The value belongs to another context, possibly one that has been dropped.
    WrongContext,
    /// A value has the wrong type or cannot be represented in the target type.
    Conversion(String),
    /// A Rust callback failed.
    Host(String),
    /// JavaScript failed to compile.
    Syntax(String),
    /// The VM reported a runtime error.
    Runtime { kind: &'static str, message: String },
    /// JavaScript threw a value. The handle preserves its identity.
    Exception { value: Value, message: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongContext => f.write_str("value belongs to another context"),
            Self::Conversion(message) => write!(f, "conversion failed: {message}"),
            Self::Host(message) => f.write_str(message),
            Self::Syntax(message) => write!(f, "SyntaxError: {message}"),
            Self::Runtime { kind, message } => write!(f, "{kind}: {message}"),
            Self::Exception { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

/// A rooted JavaScript value. Clones share one root. Dropping the last clone
/// releases it. A handle does not keep its context alive.
#[derive(Clone)]
pub struct Value(Persistent);

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Value").finish_non_exhaustive()
    }
}

impl Value {
    fn raw(&self, heap: &Heap) -> Result<JsValue> {
        self.0.get(heap).ok_or(Error::WrongContext)
    }
}

fn finish(heap: &mut Heap, result: JsResult<JsValue>) -> Result<Value> {
    match result {
        Ok(v) => Ok(Value(heap.persist(v))),
        Err(JsError::Thrown(v)) => Err(Error::Exception {
            message: heap.value_to_string(v),
            value: Value(heap.persist(v)),
        }),
        Err(JsError::Runtime { kind, message }) => Err(Error::Runtime { kind, message }),
    }
}

/// A factory for independent contexts. Only the initial script is shared.
pub struct Engine {
    initial: CompiledModule,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Prepares an empty script for new contexts.
    pub fn new() -> Self {
        Self {
            initial: compile_source("", "<init>").expect("empty script must compile"),
        }
    }

    /// Creates a fresh global environment and heap.
    pub fn context(&self) -> Context {
        self.context_with_limits(ExecutionLimits::default())
    }

    /// Creates a context with cooperative execution limits. All calls, scripts
    /// and microtasks share the budgets for the lifetime of this context.
    /// After termination, discard the context. Other contexts are independent.
    ///
    /// These limits do not bound compilation, host callbacks or process memory.
    /// A cancellation request does not wake a sleeping Rust future.
    ///
    /// ```
    /// use sje_embed::{Engine, ExecutionLimits, TerminationReason};
    /// let mut cx = Engine::new().context_with_limits(ExecutionLimits {
    ///     instructions: Some(1000),
    ///     ..Default::default()
    /// });
    /// assert!(cx.eval("while (true) {}").is_err());
    /// assert_eq!(cx.termination_reason(), Some(TerminationReason::Instructions));
    /// ```
    pub fn context_with_limits(&self, limits: ExecutionLimits) -> Context {
        let mut heap = Heap::with_limits(limits);
        let vm = Vm::new(self.initial.clone(), &mut heap);
        Context {
            heap,
            vm,
            jobs: jobs::Jobs::default(),
        }
    }
}

/// A single-threaded JavaScript environment. Scripts share globals and can
/// refer to functions from earlier evaluations. The context retains compiled
/// scripts until drop, so keep and call a function handle for repeated work.
/// Evaluation and function calls drain queued JavaScript microtasks before returning.
/// Drive pending Rust futures with
/// [`Self::await_promise`], [`Self::run_jobs`] or [`Self::poll_jobs`].
///
/// By default, a context expects a thread with at least 8 MiB of stack. Call
/// [`Self::set_native_stack_limit`] on a thread with a smaller stack, such as a
/// [`std::thread::spawn`] thread, which has 2 MiB.
pub struct Context {
    heap: Heap,
    vm: Vm,
    jobs: jobs::Jobs,
}

impl Context {
    /// Returns the first host limit that stopped execution. JavaScript
    /// exceptions cannot set or clear the reason.
    pub fn termination_reason(&self) -> Option<TerminationReason> {
        self.heap.termination_reason()
    }

    /// Sets how many bytes of the thread stack JavaScript may use when it re-enters the
    /// interpreter from native code, for example in a getter, a `map` callback or a Proxy
    /// trap. A call above the limit throws a `RangeError`. The default is 7 MiB.
    ///
    /// The limit counts from the outermost JavaScript call. Runaway recursion overflows the
    /// stack and aborts the process if the thread has less stack left than the limit. Set
    /// the limit below the stack size, with room for the frames of the host and for native
    /// functions. Half of the stack size is a safe start.
    ///
    /// ```
    /// use sje_embed::Engine;
    ///
    /// // A spawned thread has 2 MiB of stack by default.
    /// std::thread::spawn(|| {
    ///     let mut cx = Engine::new().context();
    ///     cx.set_native_stack_limit(1024 * 1024);
    ///     let name = cx.eval("function f() { [1].map(f) } try { f() } catch (e) { e.name }").unwrap();
    ///     assert_eq!(cx.display(&name).unwrap(), "RangeError");
    /// })
    /// .join()
    /// .unwrap();
    /// ```
    pub fn set_native_stack_limit(&mut self, bytes: usize) {
        self.vm.set_native_stack_limit(bytes);
    }

    fn check_execution(&mut self) -> Result<()> {
        if let Err(error) = self.heap.check_execution() {
            finish(&mut self.heap, Err(error))?;
        }
        Ok(())
    }

    /// Evaluates a JavaScript script and returns its completion value.
    pub fn eval(&mut self, source: &str) -> Result<Value> {
        self.eval_named(source, "<eval>")
    }

    /// Evaluates a script with a file name for compiler diagnostics. A compile error
    /// returns [`Error::Syntax`] whose text ends with the position as `(filename:line:column)`.
    /// The file name does not appear in thrown errors or `Error.prototype.stack`.
    pub fn eval_named(&mut self, source: &str, filename: &str) -> Result<Value> {
        self.check_execution()?;
        let module = compile_source(source, filename).map_err(|e| Error::Syntax(e.to_string()))?;
        self.run_script(module)
    }

    /// Runs a trusted script from `sje compile` and returns its completion
    /// value. The script shares globals and host bindings with [`Self::eval`].
    ///
    /// Use bytecode from the same SJE version. The decoder checks the format,
    /// but does not validate all instruction operands. Only load artifacts
    /// from a trusted compiler. ES module evaluation is not supported here.
    ///
    /// ```ignore
    /// let result = cx.eval_bytecode(include_bytes!("plugin.sjec"))?;
    /// ```
    pub fn eval_bytecode(&mut self, bytes: &[u8]) -> Result<Value> {
        let module = sje_compiler::decode_module(bytes).map_err(Error::Syntax)?;
        if module.functions.is_empty() {
            return Err(Error::Syntax("missing script entry point".into()));
        }
        if !module.module_deps.is_empty() || !module.module_record.is_empty() {
            return Err(Error::Syntax("expected script bytecode".into()));
        }
        self.run_script(module)
    }

    fn run_script(&mut self, module: CompiledModule) -> Result<Value> {
        let entry = self.vm.append_module(module, &mut self.heap);
        let global = JsValue::from_obj_id(self.heap.global_obj);
        let result = self
            .vm
            .call_proto(&mut self.heap, entry, None, global, &[], None);
        self.finish_execution(result)
    }

    /// Imports a JavaScript or TypeScript module from the file system.
    /// Relative entry paths start at the process working directory. Imports
    /// inside the module resolve relative to that file. The context caches the
    /// module and returns its namespace. Read exports with [`Self::get`].
    pub fn import_module(&mut self, path: &str) -> Result<Value> {
        let loaded = self.vm.import_module(&mut self.heap, path);
        let namespace = loaded.as_ref().ok().copied();
        let value = self.finish_execution(loaded.map(JsValue::from_obj_id))?;
        // A module with a top-level `await` can fail while the checkpoint drains jobs.
        match namespace.and_then(|ns| self.vm.module_evaluation_error(ns)) {
            Some(error) => finish(&mut self.heap, Err(error)),
            None => Ok(value),
        }
    }

    /// Calls a function with an undefined receiver.
    pub fn call(&mut self, function: &Value, args: &[Value]) -> Result<Value> {
        self.call_with_this(function, None, args)
    }

    /// Calls a function with the supplied `this` value.
    pub fn call_with_this(
        &mut self,
        function: &Value,
        this: Option<&Value>,
        args: &[Value],
    ) -> Result<Value> {
        self.check_execution()?;
        let callee = function.raw(&self.heap)?;
        let receiver = this
            .map(|v| v.raw(&self.heap))
            .transpose()?
            .unwrap_or(JsValue::UNDEFINED);
        let args = args
            .iter()
            .map(|v| v.raw(&self.heap))
            .collect::<Result<Vec<_>>>()?;
        let result = self.vm.invoke(&mut self.heap, callee, receiver, &args);
        self.finish_execution(result)
    }

    fn finish_execution(&mut self, result: JsResult<JsValue>) -> Result<Value> {
        // Root the completion (including a thrown value) before callbacks can run GC.
        let completion = finish(&mut self.heap, result);
        self.checkpoint(completion)
    }

    fn checkpoint<T>(&mut self, completion: Result<T>) -> Result<T> {
        if self.heap.has_pending_microtask_work()
            && let Err(error) = self.heap.drain_microtasks(&mut self.vm)
            && completion.is_ok()
        {
            finish(&mut self.heap, Err(error))?;
        }
        self.check_execution()?;
        completion
    }

    /// Formats a value for diagnostics without invoking JavaScript.
    pub fn display(&self, value: &Value) -> Result<String> {
        Ok(self.heap.value_to_string(value.raw(&self.heap)?))
    }

    /// Collects unreachable values while preserving host handles.
    pub fn collect_garbage(&mut self) {
        self.vm.maybe_gc(&mut self.heap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        Engine::new().context()
    }

    fn eval_on_stack(stack_size: usize, limit: Option<usize>, source: &'static str) -> String {
        std::thread::Builder::new()
            .stack_size(stack_size)
            .spawn(move || {
                let mut cx = context();
                if let Some(limit) = limit {
                    cx.set_native_stack_limit(limit);
                }
                let value = cx.eval(source).unwrap();
                cx.display(&value).unwrap()
            })
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn native_stack_limit() {
        const MIB: usize = 1024 * 1024;
        let small = |source| eval_on_stack(2 * MIB, Some(MIB), source);

        let map = "function f() { [1].map(f) } try { f() } catch (e) { e.name }";
        assert_eq!(small(map), "RangeError");
        assert_eq!(eval_on_stack(16 * MIB, None, map), "RangeError");

        let getter = "var o = { get a() { return this.a } }; try { o.a } catch (e) { e.name }";
        assert_eq!(small(getter), "RangeError");

        let proxy = "var p = new Proxy({}, { get(t, k, r) { return r[k] } }); try { p.a } catch (e) { e.name }";
        assert_eq!(small(proxy), "RangeError");

        let bounded = "function f(n) { return n === 0 ? 0 : [n].map(() => f(n - 1))[0] + 1 } f(20)";
        assert_eq!(small(bounded), "20");
    }

    #[test]
    fn modules() -> Result<()> {
        let mut cx = context();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/app.config.ts");
        let module = cx.import_module(path)?;
        let config = cx.get(&module, "default")?;
        let port = cx.get(&config, "port")?;
        assert_eq!(cx.read::<i32>(&port)?, 8080);

        cx.collect_garbage();
        let again = cx.import_module(path)?;
        assert_eq!(module.raw(&cx.heap)?, again.raw(&cx.heap)?);

        let result = cx.import_module(&format!("{path}.missing"));
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn async_modules() -> Result<()> {
        let mut cx = context();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/async-value.mjs");
        let module = cx.import_module(path)?;
        let value = cx.get(&module, "default")?;
        assert_eq!(cx.read::<i32>(&value)?, 7);

        let mut cx = context();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/async-failure.mjs");
        let result = cx.import_module(path);
        assert!(matches!(result, Err(Error::Exception { .. })));

        let result = cx.import_module(path);
        assert!(matches!(result, Err(Error::Exception { .. })));
        Ok(())
    }

    #[test]
    fn evaluation() -> Result<()> {
        let mut cx = context();
        cx.eval("function add(x) { return x + 1 }")?;
        let result = cx.eval("add(41)")?;
        assert_eq!(cx.display(&result)?, "42");

        let counter = cx.eval("(() => { let n = 0; return () => ++n })()")?;
        let first = cx.call(&counter, &[])?;
        assert_eq!(cx.display(&first)?, "1");

        cx.collect_garbage();
        let next = cx.call(&counter, &[])?;
        assert_eq!(cx.display(&next)?, "2");
        Ok(())
    }

    #[test]
    fn bytecode() -> Result<()> {
        fn script(source: &str) -> Vec<u8> {
            sje_compiler::encode_module(&compile_source(source, "plugin.js").unwrap())
        }

        let mut cx = context();
        cx.register("double", |x: i32| x * 2)?;
        cx.eval("var n = 21")?;
        let result = cx.eval_bytecode(&script("double(n)"))?;
        assert_eq!(cx.read::<i32>(&result)?, 42);

        let closure = cx.eval_bytecode(&script("x => double(x)"))?;
        cx.eval_bytecode(&script("queueMicrotask(() => { n++ })"))?;
        let input = cx.eval("n")?;
        let result = cx.call(&closure, &[input])?;
        assert_eq!(cx.read::<i32>(&result)?, 44);

        let result = cx.eval_bytecode(&script("throw 42"));
        assert!(matches!(result, Err(Error::Exception { .. })));

        let result = cx.eval_bytecode(b"invalid");
        assert!(matches!(result, Err(Error::Syntax(_))));

        let module =
            sje_compiler::compile_module_source("export default 42", "plugin.mjs").unwrap();
        let result = cx.eval_bytecode(&sje_compiler::encode_module(&module));
        assert!(matches!(result, Err(Error::Syntax(_))));
        Ok(())
    }

    #[test]
    fn microtasks() -> Result<()> {
        let mut cx = context();
        cx.eval("var n = 0")?;
        cx.eval("Promise.resolve().then(() => { n = 1 })")?;
        let n = cx.eval("n")?;
        assert_eq!(cx.display(&n)?, "1");

        let start = cx.eval("() => { queueMicrotask(() => { n++ }); return () => n }")?;
        cx.heap.set_gc_threshold(1);
        let read = cx.call(&start, &[])?;
        let n = cx.call(&read, &[])?;
        assert_eq!(cx.display(&n)?, "2");

        let result = cx.eval("(() => { queueMicrotask(() => { n++ }); throw 42 })()");
        assert!(matches!(result, Err(Error::Exception { .. })));
        let n = cx.eval("n")?;
        assert_eq!(cx.display(&n)?, "3");
        Ok(())
    }

    #[test]
    fn execution_limits() -> Result<()> {
        let engine = Engine::new();
        let mut cx = engine.context_with_limits(ExecutionLimits {
            instructions: Some(100),
            ..Default::default()
        });
        let spin = cx.eval("() => { while (true) {} }")?;
        assert!(cx.call(&spin, &[]).is_err());
        assert_eq!(
            cx.termination_reason(),
            Some(TerminationReason::Instructions)
        );
        assert!(cx.eval("1").is_err());

        let mut cx = engine.context_with_limits(ExecutionLimits {
            call_depth: Some(2),
            ..Default::default()
        });
        assert!(cx.eval("(function recur() { recur() })()").is_err());
        assert_eq!(cx.termination_reason(), Some(TerminationReason::CallDepth));

        let mut cx = engine.context_with_limits(ExecutionLimits {
            microtasks: Some(0),
            ..Default::default()
        });
        assert!(cx.eval("queueMicrotask(() => {})").is_err());
        assert_eq!(cx.termination_reason(), Some(TerminationReason::Microtasks));

        let mut cx = engine.context_with_limits(ExecutionLimits {
            heap_bytes: Some(1024),
            ..Default::default()
        });
        assert!(cx.eval("new ArrayBuffer(4096)").is_err());
        assert_eq!(cx.termination_reason(), Some(TerminationReason::HeapBytes));

        let token = CancellationToken::default();
        let mut cx = engine.context_with_limits(ExecutionLimits {
            cancellation: Some(token.clone()),
            ..Default::default()
        });
        std::thread::spawn(move || token.cancel()).join().unwrap();
        assert!(cx.eval("42").is_err());
        assert_eq!(cx.termination_reason(), Some(TerminationReason::Cancelled));

        let mut cx = engine.context();
        assert!(cx.eval("throw 'TerminationError'").is_err());
        assert_eq!(cx.termination_reason(), None);
        assert!(cx.eval("42").is_ok());
        Ok(())
    }

    #[test]
    fn isolation() -> Result<()> {
        let engine = Engine::new();
        let mut first = engine.context();
        let mut second = engine.context();
        first.eval("var secret = 42")?;
        let result = second.eval("typeof secret")?;
        assert_eq!(second.display(&result)?, "undefined");

        let local = second.eval("x => x")?;
        let foreign = first.eval("() => secret")?;
        assert!(matches!(
            second.call(&foreign, &[]),
            Err(Error::WrongContext)
        ));
        assert!(matches!(
            second.call_with_this(&local, Some(&foreign), &[]),
            Err(Error::WrongContext)
        ));
        drop(first);
        assert!(matches!(
            second.call(&local, &[foreign]),
            Err(Error::WrongContext)
        ));
        Ok(())
    }

    #[test]
    fn roots() -> Result<()> {
        let mut cx = context();
        let object = cx.eval("({ n: 42 })")?;
        let copy = object.clone();
        drop(object);
        cx.heap.set_gc_threshold(1);
        let read = cx.eval("o => { for (let i = 0; i < 64; ++i) ({}); return o.n }")?;
        let result = cx.call(&read, std::slice::from_ref(&copy))?;
        assert!(cx.heap.gc_collections > 0);
        assert_eq!(cx.display(&result)?, "42");

        let reject = cx.eval("x => Promise.reject(x)")?;
        cx.call(&reject, std::slice::from_ref(&copy))?;

        let weak = cx.eval("x => new WeakRef(x)")?;
        let reference = cx.call(&weak, &[copy])?;
        cx.collect_garbage();
        let check = cx.eval("ref => ref.deref()")?;
        let result = cx.call(&check, &[reference])?;
        assert_eq!(cx.display(&result)?, "undefined");
        Ok(())
    }

    #[test]
    fn conversions() -> Result<()> {
        let mut cx = context();
        let value = cx.value("你好")?;
        assert_eq!(cx.read::<String>(&value)?, "你好");
        assert!(cx.read::<bool>(&value).is_err());

        let value = cx.value(u32::MAX)?;
        assert_eq!(cx.read::<u32>(&value)?, u32::MAX);
        assert!(cx.read::<i32>(&value).is_err());

        let value = cx.value(1.5)?;
        assert!(cx.read::<i32>(&value).is_err());

        let value = cx.value(None::<bool>)?;
        assert_eq!(cx.read::<Option<bool>>(&value)?, None);
        assert!(matches!(context().value(&value), Err(Error::WrongContext)));

        let value = cx.value(-0.0)?;
        assert!(cx.read::<f64>(&value)?.is_sign_negative());
        Ok(())
    }

    #[cfg(feature = "serde")]
    #[test]
    fn json() -> Result<()> {
        use std::collections::BTreeMap;

        let mut cx = context();
        let data = BTreeMap::from([("scores".to_owned(), vec![1, 2])]);
        let value = cx.value(Json(&data))?;
        let update = cx.eval("o => ({ scores: o.scores.map(x => x * 2) })")?;
        let output = cx.call(&update, &[value])?;
        let Json(result) = cx.read::<Json<BTreeMap<String, Vec<i32>>>>(&output)?;
        assert_eq!(result["scores"], [2, 4]);

        let cycle = cx.eval("(() => { const o = {}; return o.self = o })()")?;
        assert!(cx.read::<Json<serde_json::Value>>(&cycle).is_err());

        let object = cx.eval("({ get x() { throw 42 } })")?;
        assert!(matches!(
            cx.read::<Json<serde_json::Value>>(&object),
            Err(Error::Exception { .. })
        ));

        cx.eval("var n = 0")?;
        let object = cx.eval("({ get x() { queueMicrotask(() => n++); return 1 } })")?;
        cx.read::<Json<serde_json::Value>>(&object)?;
        let n = cx.eval("n")?;
        assert_eq!(cx.read::<i32>(&n)?, 1);

        let object = cx.eval("({ toJSON() { queueMicrotask(() => n++); throw 42 } })")?;
        assert!(cx.read::<Json<serde_json::Value>>(&object).is_err());
        let n = cx.eval("n")?;
        assert_eq!(cx.read::<i32>(&n)?, 2);

        let missing = cx.eval("undefined")?;
        assert!(cx.read::<Json<serde_json::Value>>(&missing).is_err());
        Ok(())
    }

    #[test]
    fn bindings() -> Result<()> {
        fn double(x: i32) -> i32 {
            x * 2
        }

        let mut cx = context();
        cx.register("double", double)?;
        let result = cx.eval("double(21)")?;
        assert_eq!(cx.read::<i32>(&result)?, 42);

        let mut total = 0;
        cx.register("add", move |x: i32, y: Option<i32>| {
            total += x + y.unwrap_or_default();
            total
        })?;
        let first = cx.eval("add(1, 2)")?;
        assert_eq!(cx.read::<i32>(&first)?, 3);

        cx.collect_garbage();
        let next = cx.eval("add(39)")?;
        assert_eq!(cx.read::<i32>(&next)?, 42);

        let caught = cx.eval("try { double('21') } catch (e) { e.name }")?;
        assert_eq!(cx.read::<String>(&caught)?, "TypeError");

        cx.register("fail", || Err::<(), _>("unavailable"))?;
        let caught = cx.eval("try { fail() } catch (e) { e.message }")?;
        assert_eq!(cx.read::<String>(&caught)?, "unavailable");

        let foreign = context().eval("({})")?;
        cx.register("foreign", move || foreign.clone())?;
        assert!(cx.eval("foreign()").is_err());
        Ok(())
    }

    #[test]
    fn primitive_conversion() -> Result<()> {
        let mut cx = context();
        cx.register("read", || 42)?;

        let value = cx.eval("+({ valueOf: read })")?;
        assert_eq!(cx.read::<f64>(&value)?, 42.0);

        let value = cx.eval("String({ toString: read })")?;
        assert_eq!(cx.read::<String>(&value)?, "42");

        cx.register("hint", |hint: String| hint)?;
        let value = cx.eval("String({ [Symbol.toPrimitive]: hint })")?;
        assert_eq!(cx.read::<String>(&value)?, "string");
        Ok(())
    }

    #[test]
    fn iterator_callbacks() -> Result<()> {
        let mut cx = context();
        cx.register("double", |n: i32| n * 2)?;
        let value = cx.eval("[1, 2].values().map(double).toArray().join(',')")?;
        assert_eq!(cx.read::<String>(&value)?, "2,4");

        cx.register("sum", |a: i32, b: i32| a + b)?;
        let value = cx.eval("[1, 2].values().reduce(sum, 0)")?;
        assert_eq!(cx.read::<i32>(&value)?, 3);

        let iter = cx.eval("[42].values()")?;
        cx.register("values", move || iter.clone())?;
        let value = cx.eval("Iterator.from({ [Symbol.iterator]: values }).next().value")?;
        assert_eq!(cx.read::<i32>(&value)?, 42);
        Ok(())
    }

    #[test]
    fn disposal_callbacks() -> Result<()> {
        use std::{cell::Cell, rc::Rc};

        let mut cx = context();
        let total = Rc::new(Cell::new(0));
        let deferred = total.clone();
        cx.register("release", move || deferred.set(deferred.get() + 1))?;
        let adopted = total.clone();
        cx.register("add", move |n: i32| adopted.set(adopted.get() + n))?;

        cx.eval("var stack = new DisposableStack()")?;
        cx.eval("stack.defer(release)")?;
        cx.eval("stack.adopt(41, add)")?;
        cx.eval("stack.dispose()")?;
        assert_eq!(total.get(), 42);

        cx.eval("{ using x = { [Symbol.dispose]: release }; }")?;
        assert_eq!(total.get(), 43);
        Ok(())
    }

    #[test]
    fn instance_checks() -> Result<()> {
        let mut cx = context();
        cx.register("matches", |n: i32| n == 42)?;
        let value = cx.eval("42 instanceof { [Symbol.hasInstance]: matches }")?;
        assert!(cx.read::<bool>(&value)?);
        Ok(())
    }

    #[test]
    fn accessors() -> Result<()> {
        use std::{cell::Cell, rc::Rc};

        let mut cx = context();
        let state = Rc::new(Cell::new(21));
        let reader = state.clone();
        cx.register("read", move || reader.get())?;
        cx.register("write", move |n: i32| state.set(n))?;

        cx.eval("var obj = Object.defineProperty({}, 'x', {get: read, set: write})")?;
        let value = cx.eval("obj.x")?;
        assert_eq!(cx.read::<i32>(&value)?, 21);

        cx.eval("obj.x = 42")?;
        let value = cx.eval("obj.x")?;
        assert_eq!(cx.read::<i32>(&value)?, 42);

        cx.eval("class Base {}")?;
        cx.eval("Object.defineProperty(Base.prototype, 'x', { get: read })")?;
        let value = cx.eval("new (class extends Base { getX() { return super.x } })().getX()")?;
        assert_eq!(cx.read::<i32>(&value)?, 42);
        Ok(())
    }

    #[test]
    fn property_microtasks() -> Result<()> {
        use std::{cell::Cell, rc::Rc};

        let mut cx = context();
        let count = Rc::new(Cell::new(0));
        let notified = count.clone();
        cx.register("notify", move || notified.set(notified.get() + 1))?;

        let obj = cx.eval("({ get x() { Promise.resolve().then(notify); return 1 } })")?;
        let value = cx.get(&obj, "x")?;
        assert_eq!(count.get(), 1);
        assert_eq!(cx.read::<i32>(&value)?, 1);

        let obj = cx.eval("({ get x() { queueMicrotask(notify); throw 42 } })")?;
        let result = cx.get(&obj, "x");
        assert!(matches!(result, Err(Error::Exception { .. })));
        assert_eq!(count.get(), 2);

        let src = "new Proxy({}, { defineProperty() { queueMicrotask(notify); return true } })";
        let obj = cx.eval(src)?;
        cx.define(&obj, "x", 1)?;
        assert_eq!(count.get(), 3);
        Ok(())
    }

    #[test]
    fn objects() -> Result<()> {
        use std::{cell::Cell, rc::Rc};

        let mut cx = context();
        let state = Rc::new(Cell::new(0));
        let weak = Rc::downgrade(&state);
        let counter = cx.value(Host(state.clone()))?;
        let add = cx.function("add", move |n: i32| state.set(state.get() + n));
        cx.define(&counter, "add", add)?;
        cx.define(&counter, "name", "counter")?;
        cx.set_global("counter", &counter)?;
        cx.register("read", |counter: Host<Cell<i32>>| counter.0.get())?;
        cx.eval("counter.add(42)")?;
        cx.collect_garbage();
        let result = cx.eval("read(counter)")?;
        assert_eq!(cx.read::<i32>(&result)?, 42);

        let name = cx.get(&counter, "name")?;
        assert_eq!(cx.read::<String>(&name)?, "counter");

        assert!(cx.eval("read({ name: 'counter' })").is_err());
        drop(counter);
        cx.set_global("counter", ())?;
        cx.collect_garbage();
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[cfg(feature = "serde")]
    #[test]
    fn callback_conversions() -> Result<()> {
        let mut cx = context();
        cx.register("echo", |v: Json<serde_json::Value>| v)?;
        let result = cx.eval("echo({n: 42}).n")?;
        assert_eq!(cx.read::<i32>(&result)?, 42);

        let result = cx.eval("try { echo({get n() { return echo(1) }}) } catch (e) { e.name }")?;
        assert_eq!(cx.read::<String>(&result)?, "TypeError");
        Ok(())
    }

    fn poll_once<F: Future>(future: F) -> std::task::Poll<F::Output> {
        let mut task = std::task::Context::from_waker(std::task::Waker::noop());
        std::pin::pin!(future).as_mut().poll(&mut task)
    }

    fn ready<F: Future>(future: F) -> F::Output {
        let std::task::Poll::Ready(result) = poll_once(future) else {
            panic!()
        };
        result
    }

    #[test]
    fn progress() -> Result<()> {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering},
            },
            task::{Poll, Wake, Waker},
        };

        #[derive(Default)]
        struct Counter(AtomicUsize);

        impl Wake for Counter {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let counter = Arc::new(Counter::default());
        let waker = Waker::from(counter.clone());
        let mut task = std::task::Context::from_waker(&waker);
        let mut cx = context();
        cx.register_async("double", |x: i32| {
            let mut ready = false;
            std::future::poll_fn(move |task| {
                if ready {
                    Poll::Ready(x * 2)
                } else {
                    ready = true;
                    task.waker().wake_by_ref();
                    Poll::Pending
                }
            })
        })?;
        let promise = cx.eval("(async () => (await double(20)) + 2)()")?;
        assert!(cx.poll_jobs(&mut task).is_pending());
        assert_eq!(counter.0.load(Ordering::Relaxed), 1);
        cx.collect_garbage();
        let result = ready(cx.await_promise(&promise))?;
        assert_eq!(cx.read::<i32>(&result)?, 42);

        cx.register_async("addOne", |x: i32| async move { x + 1 })?;
        let promise = cx.eval("addOne(40).then(addOne)")?;
        assert!(cx.poll_jobs(&mut task).is_pending());
        assert_eq!(counter.0.load(Ordering::Relaxed), 2);
        let result = ready(cx.await_promise(&promise))?;
        assert_eq!(cx.read::<i32>(&result)?, 42);

        let promise = cx.promise(async { "ok" });
        cx.set_global("ready", &promise)?;
        let upper = cx.eval("ready.then(x => x.toUpperCase())")?;
        ready(cx.run_jobs())?;
        let result = ready(cx.await_promise(&upper))?;
        assert_eq!(cx.read::<String>(&result)?, "OK");
        Ok(())
    }

    #[test]
    fn rejections() -> Result<()> {
        let mut cx = context();
        cx.track_rejections();
        let promise = cx.eval("Promise.reject({ code: 42 })")?;
        let Err(Error::Exception { value, .. }) = ready(cx.await_promise(&promise)) else {
            panic!()
        };
        let code = cx.get(&value, "code")?;
        assert_eq!(cx.read::<i32>(&code)?, 42);

        ready(cx.run_jobs())?;
        cx.eval("Promise.reject(42)")?;
        cx.collect_garbage();
        assert!(matches!(ready(cx.run_jobs()), Err(Error::Exception { .. })));
        ready(cx.run_jobs())?;

        cx.register_async("fail", |_: i32| async { Err::<(), _>("offline") })?;
        let promise = cx.eval("fail(1).catch(e => e.message)")?;
        let result = ready(cx.await_promise(&promise))?;
        assert_eq!(cx.read::<String>(&result)?, "offline");

        let promise = cx.eval("fail(false).catch(e => e.name)")?;
        let result = ready(cx.await_promise(&promise))?;
        assert_eq!(cx.read::<String>(&result)?, "TypeError");

        assert!(matches!(
            ready(context().await_promise(&promise)),
            Err(Error::WrongContext)
        ));
        Ok(())
    }

    #[test]
    fn cleanup() -> Result<()> {
        use std::rc::Rc;

        let mut cx = context();
        let resource = Rc::new(());
        let weak = Rc::downgrade(&resource);
        let pending = cx.promise(async move {
            std::future::pending::<()>().await;
            drop(resource);
        });
        assert!(poll_once(cx.await_promise(&pending)).is_pending());
        assert!(weak.upgrade().is_some());

        let ready = cx.eval("Promise.resolve(42)")?;
        assert!(matches!(
            poll_once(cx.await_promise(&ready)),
            std::task::Poll::Ready(Ok(_))
        ));
        drop(cx);
        assert!(weak.upgrade().is_none());
        drop(pending);
        Ok(())
    }

    #[test]
    fn host_function_properties() -> Result<()> {
        fn show(cx: &mut Context, source: &str) -> Result<String> {
            let value = cx.eval(source)?;
            cx.display(&value)
        }

        let mut cx = context();
        cx.register("double", |n: i32| n * 2)?;
        cx.register("add", |a: i32, b: i32| a + b)?;
        cx.register_async("doubleAsync", |n: i32| async move { n * 2 })?;

        for (name, length) in [("double", 1), ("add", 2), ("doubleAsync", 1)] {
            let source = format!(
                "JSON.stringify([Object.getOwnPropertyDescriptor({name}, 'name'), Object.getOwnPropertyDescriptor({name}, 'length')])"
            );
            let expected = format!(
                r#"[{{"value":"{name}","writable":false,"enumerable":false,"configurable":true}},{{"value":{length},"writable":false,"enumerable":false,"configurable":true}}]"#
            );
            assert_eq!(show(&mut cx, &source)?, expected);
        }

        assert_eq!(show(&mut cx, "Object.keys(double).length")?, "0");
        assert_eq!(show(&mut cx, "Object.keys({...double}).length")?, "0");
        assert_eq!(
            show(
                &mut cx,
                "var keys = []; for (var k in add) keys.push(k); keys.length"
            )?,
            "0"
        );
        assert_eq!(show(&mut cx, "double.length = 99; double.length")?, "1");
        assert_eq!(
            show(&mut cx, "double.name = 'other'; double.name")?,
            "double"
        );
        let strict =
            "'use strict'; try { double.length = 99; 'no throw' } catch (e) { e.constructor.name }";
        assert_eq!(show(&mut cx, strict)?, "TypeError");

        let source = "Object.defineProperty(double, 'name', { value: 'renamed' }); delete double.length; double.name + double.hasOwnProperty('length')";
        assert_eq!(show(&mut cx, source)?, "renamedfalse");
        assert_eq!(show(&mut cx, "add(20, 22)")?, "42");
        Ok(())
    }

    #[test]
    fn named_diagnostics() -> Result<()> {
        fn syntax_error(cx: &mut Context, source: &str, filename: &str) -> String {
            match cx.eval_named(source, filename) {
                Err(Error::Syntax(text)) => text,
                _ => panic!("expected a syntax error"),
            }
        }

        let mut cx = context();
        let a = syntax_error(&mut cx, "let = ;", "a.js");
        let b = syntax_error(&mut cx, "let = ;", "b.js");
        assert!(a.contains("a.js") && b.contains("b.js") && a != b);

        let text = syntax_error(&mut cx, "\n\nlet = ;", "bad.js");
        assert!(text.ends_with("(bad.js:3:7)"));

        let text = syntax_error(&mut cx, "\r\n'é😀'; let = ;", "bad.js");
        assert!(text.ends_with("(bad.js:2:14)"));

        assert!(matches!(cx.eval("let = ;"), Err(Error::Syntax(text)) if text.contains("<eval>")));
        let sum = cx.eval("1 + 1")?;
        assert_eq!(cx.display(&sum)?, "2");
        Ok(())
    }

    #[test]
    fn errors() -> Result<()> {
        let mut cx = context();
        assert!(matches!(cx.eval("let = ;"), Err(Error::Syntax(_))));

        let fail = cx.eval("() => { throw {code: 42} }")?;
        let Err(Error::Exception { value, .. }) = cx.call(&fail, &[]) else {
            panic!()
        };
        cx.collect_garbage();
        let read = cx.eval("e => e.code")?;
        let result = cx.call(&read, &[value])?;
        assert_eq!(cx.display(&result)?, "42");

        assert!(cx.call(&result, &[]).is_err());
        Ok(())
    }
}
