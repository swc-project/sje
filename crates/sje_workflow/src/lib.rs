//! In-memory workflows. Each run owns a VM and suspends at host promises.
//! The host supplies JSON results and decides when to complete each operation.
//! Runs require trusted code. They cannot yet move between processes.
//!
//! ```
//! use serde_json::json;
//! use sje_workflow::{Kind, Poll, Workflow};
//!
//! let workflow = Workflow::compile(
//!     "export default async function order(input) { return await call('charge', input) }",
//!     "order.mjs",
//! )?;
//! let mut run = workflow.start(json!({"amount": 42}))?;
//! let Poll::Pending(ops) = run.poll()? else { panic!("expected a request") };
//! assert_eq!(ops[0].kind, Kind::Call("charge".into()));
//! run.complete(ops[0].id, Ok(json!("paid")))?;
//! assert_eq!(run.poll()?, Poll::Done(json!("paid")));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::{cell::RefCell, collections::BTreeMap, fmt, rc::Rc};

use serde_json::Value as Json;
use sje_compiler::{CompileError, CompiledModule, compile_module_source, compile_source};
use sje_runtime::{
    ExoticObject, Heap, JsError, JsInvoker, JsResult, PromiseStatus,
    builtins_ext::json_stringify_full,
    heap::{NATIVE_ERROR_NAMES, Persistent},
    json::json_parse,
};
use sje_value::JsValue;
use sje_vm::{MemoryLoader, Vm};

pub use sje_runtime::{CancellationToken, ExecutionLimits, TerminationReason};

/// The result of driving a workflow.
pub type Result<T> = std::result::Result<T, Error>;

/// A failure to drive a workflow. A workflow that throws reports
/// [`Poll::Failed`] instead.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Error {
    /// A host limit or a cancellation stopped the run. JavaScript cannot catch
    /// or forge it.
    Terminated(TerminationReason),
    /// The engine or the workflow module reported an error.
    Runtime(JsError),
}

impl Error {
    fn new(heap: &Heap, error: JsError) -> Self {
        match heap.termination_reason() {
            Some(reason) => Self::Terminated(reason),
            None => Self::Runtime(error),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Terminated(reason) => write!(f, "workflow terminated: {reason:?}"),
            Self::Runtime(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

/// A host request. IDs are unique within one run.
#[derive(Clone, Debug, PartialEq)]
pub struct HostOp {
    pub id: u64,
    pub kind: Kind,
    pub payload: Json,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Call(String),
    /// The payload is the delay in milliseconds.
    Sleep,
    WaitForEvent(String),
    Checkpoint(String),
}

/// The result of running all queued JavaScript jobs.
#[derive(Clone, Debug, PartialEq)]
pub enum Poll {
    Pending(Vec<HostOp>),
    Done(Json),
    Failed(Json),
}

#[derive(Default)]
struct Requests {
    next_id: u64,
    pending: BTreeMap<u64, (HostOp, Persistent)>,
}

fn to_json(heap: &mut Heap, vm: &mut dyn JsInvoker, value: JsValue) -> JsResult<Json> {
    if value.is_undefined() {
        return Ok(Json::Null);
    }
    let text = json_stringify_full(heap, vm, JsValue::UNDEFINED, &[value])?;
    let id = text
        .as_str_id()
        .ok_or_else(|| JsError::type_error("expected a JSON value"))?;
    serde_json::from_str(heap.get_str(id)).map_err(|e| JsError::type_error(e.to_string()))
}

/// Converts a rejection reason. An `Error` object has no enumerable `name` or
/// `message`, so it becomes an object with both and its enumerable properties.
fn failure_json(heap: &mut Heap, vm: &mut dyn JsInvoker, reason: JsValue) -> JsResult<Json> {
    let Some((name, message)) = error_details(heap, vm, reason)? else {
        return to_json(heap, vm, reason);
    };
    let mut fields = match to_json(heap, vm, reason)? {
        Json::Object(fields) => fields,
        _ => Default::default(),
    };
    fields.insert("name".into(), name.into());
    fields.insert("message".into(), message.into());
    Ok(Json::Object(fields))
}

/// Reads the `name` and `message` of an `Error` object.
fn error_details(
    heap: &mut Heap,
    vm: &mut dyn JsInvoker,
    value: JsValue,
) -> JsResult<Option<(String, String)>> {
    if !value.as_obj_id().is_some_and(|id| heap.is_error_object(id)) {
        return Ok(None);
    }
    let mut read = |field: &str, default: &str| {
        let key = heap.intern(field);
        let value = heap.get_property_invoker(vm, value, key)?;
        Ok::<_, JsError>(if value.is_undefined() {
            default.to_owned()
        } else {
            heap.value_to_string(value)
        })
    };
    let name = read("name", "Error")?;
    let message = read("message", "")?;
    Ok(Some((name, message)))
}

/// Makes a module evaluation failure readable after its heap is dropped.
fn detach(heap: &mut Heap, vm: &mut dyn JsInvoker, error: JsError) -> JsError {
    let JsError::Thrown(value) = error else {
        return error;
    };
    let (name, message) = match error_details(heap, vm, value) {
        Ok(Some(details)) => details,
        _ => ("Error".into(), heap.value_to_string(value)),
    };
    let kind = NATIVE_ERROR_NAMES
        .into_iter()
        .find(|kind| *kind == name)
        .unwrap_or("Error");
    JsError::Runtime { kind, message }
}

fn emit(
    heap: &mut Heap,
    vm: &mut dyn JsInvoker,
    state: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let requests = heap
        .host_data::<RefCell<Requests>>(state)
        .ok_or_else(|| JsError::type_error("missing host operation table"))?;
    let [tag, name, payload] = args else {
        return Err(JsError::type_error("invalid host request"));
    };
    let name = name
        .as_str_id()
        .ok_or_else(|| JsError::type_error("expected an operation name"))?;
    let kind = match tag.as_str_id().map(|id| heap.get_str(id)) {
        Some("call") => Kind::Call(heap.get_str(name).into()),
        Some("event") => Kind::WaitForEvent(heap.get_str(name).into()),
        Some("checkpoint") => Kind::Checkpoint(heap.get_str(name).into()),
        Some("sleep") => Kind::Sleep,
        _ => return Err(JsError::type_error("unknown host operation")),
    };
    // A getter or toJSON hook can issue another request.
    let payload = to_json(heap, vm, *payload)?;
    if kind == Kind::Sleep && !payload.as_f64().is_some_and(|n| n >= 0.0) {
        return Err(JsError::type_error("expected a nonnegative delay"));
    }
    let mut requests = requests.borrow_mut();
    let id = requests.next_id;
    requests.next_id = id
        .checked_add(1)
        .ok_or_else(|| JsError::error("operation ID overflow"))?;
    let promise = JsValue::from_obj_id(heap.alloc_promise());
    requests
        .pending
        .insert(id, (HostOp { id, kind, payload }, heap.persist(promise)));
    Ok(promise)
}

/// A reusable, single-module workflow with an async default export.
pub struct Workflow {
    filename: String,
    module: CompiledModule,
    prelude: CompiledModule,
}

impl Workflow {
    pub fn compile(source: &str, filename: &str) -> std::result::Result<Self, CompileError> {
        Ok(Self {
            filename: filename.into(),
            module: compile_module_source(source, filename)?,
            prelude: compile_source(include_str!("prelude.js"), "<workflow>")?,
        })
    }

    /// Starts a fresh VM without a file system module loader or execution limits.
    ///
    /// A module that throws reports `JsError::Runtime` with the error kind and
    /// message, because a thrown value cannot outlive the failed start.
    pub fn start(&self, input: Json) -> Result<Run> {
        self.start_with_limits(input, ExecutionLimits::default())
    }

    /// Starts a run with cooperative execution limits. The budgets cover the
    /// whole run: this call, which runs the workflow until its first `await`,
    /// and all later polls. The time that a run waits for the host costs nothing.
    ///
    /// After [`Error::Terminated`], discard the run. Other runs are independent.
    /// To apply a timeout, cancel the token from another thread. The host must
    /// also stop the work of pending operations itself.
    ///
    /// ```
    /// use serde_json::json;
    /// use sje_workflow::{Error, ExecutionLimits, TerminationReason, Workflow};
    ///
    /// let workflow = Workflow::compile(
    ///     "export default async function spin() { while (true) {} }",
    ///     "spin.mjs",
    /// )?;
    /// let limits = ExecutionLimits { instructions: Some(10_000), ..Default::default() };
    /// assert!(matches!(
    ///     workflow.start_with_limits(json!(null), limits),
    ///     Err(Error::Terminated(TerminationReason::Instructions))
    /// ));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn start_with_limits(&self, input: Json, limits: ExecutionLimits) -> Result<Run> {
        let mut heap = Heap::with_limits(limits);
        let mut vm =
            Vm::with_module_loader(self.module.clone(), &mut heap, MemoryLoader::default());
        self.start_in(&mut heap, &mut vm, input)
            .map_err(|error| {
                let error = detach(&mut heap, &mut vm, error);
                Error::new(&heap, error)
            })
            .map(|(result, requests)| Run {
                result: heap.persist(result),
                heap,
                vm,
                requests,
                terminal: None,
            })
    }

    fn start_in(
        &self,
        heap: &mut Heap,
        vm: &mut Vm,
        input: Json,
    ) -> JsResult<(JsValue, Rc<RefCell<Requests>>)> {
        let requests = Rc::new(RefCell::new(Requests::default()));
        let entry = vm.append_module(self.prelude.clone(), heap);
        let install = vm.call_proto(heap, entry, None, JsValue::UNDEFINED, &[], None)?;
        let state = heap.alloc_host_object(requests.clone());
        let callback = heap.alloc_exotic_object(
            Some(heap.protos.function_proto),
            ExoticObject::BoundNative {
                func: emit,
                state,
                is_constructor: false,
            },
        );
        vm.invoke(
            heap,
            install,
            JsValue::UNDEFINED,
            &[JsValue::from_obj_id(callback)],
        )?;
        let namespace = vm.run_module(heap, &self.filename)?;
        let key = heap.intern("default");
        let function = heap.get_property_invoker(vm, JsValue::from_obj_id(namespace), key)?;
        let input = json_parse(heap, &input.to_string())?;
        let result = vm.invoke(heap, function, JsValue::UNDEFINED, &[input])?;
        if !heap.is_promise(result) {
            return Err(JsError::type_error("workflow must return a Promise"));
        }
        Ok((result, requests))
    }
}

/// A suspended workflow. Keep the run alive until the host has its result.
pub struct Run {
    heap: Heap,
    vm: Vm,
    requests: Rc<RefCell<Requests>>,
    result: Persistent,
    terminal: Option<Poll>,
}

impl Run {
    /// Drain reactions and report outstanding operations in creation order.
    /// Once the workflow settles, discard any operations it did not await.
    /// An absent result (`undefined`) becomes JSON null. A thrown `Error`
    /// becomes `Failed` with its `name`, `message` and enumerable properties.
    /// A settled run keeps its result, even if the host cancels it later.
    pub fn poll(&mut self) -> Result<Poll> {
        if let Some(result) = &self.terminal {
            return Ok(result.clone());
        }
        self.advance()
            .map_err(|error| Error::new(&self.heap, error))
    }

    fn advance(&mut self) -> JsResult<Poll> {
        self.heap.drain_microtasks(&mut self.vm)?;
        let id = self
            .result
            .get(&self.heap)
            .and_then(JsValue::as_obj_id)
            .ok_or_else(|| JsError::error("missing workflow promise"))?;
        let Some(ExoticObject::Promise(promise)) = self.heap.get_object(id).exotic() else {
            return Err(JsError::error("invalid workflow promise"));
        };
        let result = match promise.status {
            PromiseStatus::Pending => {
                let requests = self.requests.borrow();
                if requests.pending.is_empty() {
                    return Err(JsError::error("workflow stalled without a host operation"));
                }
                return Ok(Poll::Pending(
                    requests
                        .pending
                        .values()
                        .map(|(op, _)| op.clone())
                        .collect(),
                ));
            }
            PromiseStatus::Fulfilled(value) => {
                Poll::Done(to_json(&mut self.heap, &mut self.vm, value)?)
            }
            PromiseStatus::Rejected(reason) => {
                Poll::Failed(failure_json(&mut self.heap, &mut self.vm, reason)?)
            }
        };
        // The conversion can exhaust a budget without an error.
        self.heap.check_execution()?;
        self.requests.borrow_mut().pending.clear();
        self.terminal = Some(result.clone());
        Ok(result)
    }

    /// Settle an operation once. The next poll runs the waiting JavaScript.
    pub fn complete(&mut self, id: u64, result: std::result::Result<Json, Json>) -> Result<()> {
        self.settle(id, result)
            .map_err(|error| Error::new(&self.heap, error))
    }

    fn settle(&mut self, id: u64, result: std::result::Result<Json, Json>) -> JsResult<()> {
        let (Ok(value) | Err(value)) = &result;
        let value = json_parse(&mut self.heap, &value.to_string())?;
        self.heap.check_execution()?;
        let (_, root) = self
            .requests
            .borrow_mut()
            .pending
            .remove(&id)
            .ok_or_else(|| JsError::error("unknown or completed host operation"))?;
        let promise = root
            .get(&self.heap)
            .and_then(JsValue::as_obj_id)
            .ok_or_else(|| JsError::error("missing operation promise"))?;
        if result.is_ok() {
            self.heap.resolve_promise(&mut self.vm, promise, value)?;
        } else {
            self.heap.reject_promise(promise, value);
        }
        // Settling a promise can stop the run without an error.
        self.heap.check_execution()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn start(body: &str) -> Run {
        let source = format!("export default async function order(input) {{ {body} }}");
        let workflow = Workflow::compile(&source, "order.mjs").unwrap();
        workflow.start(json!({"amount": 42})).unwrap()
    }

    fn pending(run: &mut Run) -> Vec<HostOp> {
        let Poll::Pending(ops) = run.poll().unwrap() else {
            panic!("expected pending operations")
        };
        ops
    }

    #[test]
    fn steps() {
        let mut run = start(
            "const charge = await step('pay', async () => call('charge', input)); await sleep(10); const ok = await waitForEvent('approved'); return {charge, ok}",
        );
        let charge = pending(&mut run).remove(0);
        assert_eq!(charge.kind, Kind::Call("charge".into()));
        assert_eq!(charge.payload, json!({"amount": 42}));
        run.complete(charge.id, Ok(json!(17))).unwrap();
        assert!(run.complete(charge.id, Ok(Json::Null)).is_err());

        let checkpoint = pending(&mut run).remove(0);
        assert_eq!(checkpoint.kind, Kind::Checkpoint("pay".into()));
        assert_eq!(checkpoint.payload, json!(17));
        run.complete(checkpoint.id, Ok(Json::Null)).unwrap();

        let sleep = pending(&mut run).remove(0);
        assert_eq!(sleep.kind, Kind::Sleep);
        assert_eq!(sleep.payload, json!(10));
        run.complete(sleep.id, Ok(Json::Null)).unwrap();

        let event = pending(&mut run).remove(0);
        assert_eq!(event.kind, Kind::WaitForEvent("approved".into()));
        run.complete(event.id, Ok(json!(true))).unwrap();
        assert_eq!(
            run.poll().unwrap(),
            Poll::Done(json!({"charge":17, "ok":true}))
        );
    }

    #[test]
    fn concurrent_operations() {
        let mut run = start("return Promise.all([call('a'), call('b')])");
        let ops = pending(&mut run);
        assert_eq!(ops.len(), 2);
        assert_eq!(pending(&mut run), ops);
        run.heap.set_gc_threshold(1);
        run.vm.maybe_gc(&mut run.heap);
        run.complete(ops[1].id, Ok(json!(2))).unwrap();
        assert_eq!(pending(&mut run), ops[..1]);
        run.complete(ops[0].id, Ok(json!(1))).unwrap();
        assert_eq!(run.poll().unwrap(), Poll::Done(json!([1, 2])));
    }

    #[test]
    fn failures() {
        let mut run =
            start("try { await call('a') } catch (e) { return e.code } finally { await sleep(1) }");
        let request = pending(&mut run).remove(0);
        run.complete(request.id, Err(json!({"code": 404}))).unwrap();
        let cleanup = pending(&mut run).remove(0);
        run.complete(cleanup.id, Ok(Json::Null)).unwrap();
        assert_eq!(run.poll().unwrap(), Poll::Done(json!(404)));

        let mut run = start("return call('a')");
        let request = pending(&mut run).remove(0);
        run.complete(request.id, Err(json!("denied"))).unwrap();
        assert_eq!(run.poll().unwrap(), Poll::Failed(json!("denied")));

        let mut run = start("await sleep(1)");
        let sleep = pending(&mut run).remove(0);
        run.complete(sleep.id, Ok(Json::Null)).unwrap();
        assert_eq!(run.poll().unwrap(), Poll::Done(Json::Null));

        let mut run = start("await new Promise(() => {})");
        assert!(run.poll().is_err());
    }

    fn failed(body: &str) -> Json {
        let Poll::Failed(value) = start(body).poll().unwrap() else {
            panic!("expected a failure")
        };
        value
    }

    fn module_error(body: &str) -> (&'static str, String) {
        let source = format!("{body}; export default async function w() {{}}");
        match Workflow::compile(&source, "w.mjs")
            .unwrap()
            .start(json!({}))
        {
            Err(Error::Runtime(JsError::Runtime { kind, message })) => (kind, message),
            _ => panic!("expected a runtime error"),
        }
    }

    #[test]
    fn thrown_errors() {
        let error = failed("throw new Error('boom')");
        assert_eq!(error, json!({"name": "Error", "message": "boom"}));

        let error = failed("throw new TypeError('bad')");
        assert_eq!(error, json!({"name": "TypeError", "message": "bad"}));

        assert_eq!(failed("null.x")["name"], json!("TypeError"));

        let call_error = failed("await call(5)");
        assert_eq!(call_error["name"], json!("TypeError"));

        let sleep_error = failed("await sleep(-1)");
        assert_eq!(sleep_error["name"], json!("TypeError"));

        assert_ne!(call_error, sleep_error);

        let error = failed("const e = new Error('boom'); e.code = 7; throw e");
        assert_eq!(error["code"], json!(7));
        assert_eq!(error["message"], json!("boom"));

        assert_eq!(failed("throw 'plain'"), json!("plain"));

        assert_eq!(failed("throw {code: 7}"), json!({"code": 7}));
    }

    #[test]
    fn module_errors() {
        let error = module_error("throw new Error('top')");
        assert_eq!(error, ("Error", "top".to_string()));

        let error = module_error("await Promise.reject(new TypeError('tla'))");
        assert_eq!(error, ("TypeError", "tla".to_string()));

        let error = module_error("throw new AggregateError([], 'agg')");
        assert_eq!(error, ("AggregateError", "agg".to_string()));

        let error = module_error("throw new SuppressedError(1, 2, 'sup')");
        assert_eq!(error, ("SuppressedError", "sup".to_string()));

        let error = module_error("throw 'plain'");
        assert_eq!(error, ("Error", "plain".to_string()));

        let error = module_error("undefinedFn()");
        assert_eq!(error.0, "ReferenceError");
    }

    fn limited(body: &str, limits: ExecutionLimits) -> Result<Run> {
        let source = format!("export default async function w(input) {{ {body} }}");
        let workflow = Workflow::compile(&source, "w.mjs").unwrap();
        workflow.start_with_limits(json!({}), limits)
    }

    fn reason<T>(result: Result<T>) -> TerminationReason {
        match result {
            Err(Error::Terminated(reason)) => reason,
            Err(error) => panic!("expected a termination, got {error}"),
            Ok(_) => panic!("expected a termination"),
        }
    }

    #[test]
    fn execution_limits() {
        let instructions = || ExecutionLimits {
            instructions: Some(10_000),
            ..Default::default()
        };

        let result = limited("try { while (true) {} } catch { return 1 }", instructions());
        assert_eq!(reason(result), TerminationReason::Instructions);

        let mut run = limited(
            "await sleep(1); try { while (true) {} } finally { return 1 }",
            instructions(),
        )
        .unwrap();
        let sleep = pending(&mut run).remove(0);
        run.complete(sleep.id, Ok(Json::Null)).unwrap();
        assert_eq!(reason(run.poll()), TerminationReason::Instructions);
        assert_eq!(reason(run.poll()), TerminationReason::Instructions);

        let mut run = limited("return { toJSON() { while (true) {} } }", instructions()).unwrap();
        assert_eq!(reason(run.poll()), TerminationReason::Instructions);

        let mut run = limited(
            "Object.defineProperty(Object.prototype, 'then', { get() { while (true) {} } }); await call('a')",
            instructions(),
        )
        .unwrap();
        let request = pending(&mut run).remove(0);
        let result = run.complete(request.id, Ok(json!({})));
        assert_eq!(reason(result), TerminationReason::Instructions);

        let mut run = limited("return call('a')", instructions()).unwrap();
        let request = pending(&mut run).remove(0);
        run.complete(request.id, Ok(json!(1))).unwrap();
        assert_eq!(run.poll().unwrap(), Poll::Done(json!(1)));

        let limits = ExecutionLimits {
            heap_bytes: Some(1 << 20),
            ..Default::default()
        };
        let mut run = limited("return call('a')", limits).unwrap();
        let request = pending(&mut run).remove(0);
        let result = run.complete(request.id, Ok(json!("x".repeat(1 << 21))));
        assert_eq!(reason(result), TerminationReason::HeapBytes);

        let limits = ExecutionLimits {
            heap_bytes: Some(1 << 20),
            ..Default::default()
        };
        let mut run = limited("return 'x'.repeat(600000)", limits).unwrap();
        assert_eq!(reason(run.poll()), TerminationReason::HeapBytes);

        let result = limited("throw { name: 'TerminationError' }", instructions())
            .unwrap()
            .poll();
        assert_eq!(
            result.unwrap(),
            Poll::Failed(json!({"name": "TerminationError"}))
        );
    }

    #[test]
    fn cancellation() {
        let token = CancellationToken::default();
        let limits = || ExecutionLimits {
            cancellation: Some(token.clone()),
            ..Default::default()
        };

        let mut done = limited("return 1", limits()).unwrap();
        assert_eq!(done.poll().unwrap(), Poll::Done(json!(1)));

        let mut suspended =
            limited("try { await call('a') } catch { return 1 }", limits()).unwrap();
        let request = pending(&mut suspended).remove(0);

        let mut spinning = limited("await null; while (true) {}", limits()).unwrap();
        let host = token.clone();
        let timeout = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            host.cancel();
        });
        assert_eq!(reason(spinning.poll()), TerminationReason::Cancelled);
        timeout.join().unwrap();

        assert_eq!(
            reason(suspended.complete(request.id, Ok(Json::Null))),
            TerminationReason::Cancelled
        );
        assert_eq!(reason(suspended.poll()), TerminationReason::Cancelled);

        assert_eq!(
            reason(limited("return 1", limits())),
            TerminationReason::Cancelled
        );

        assert_eq!(done.poll().unwrap(), Poll::Done(json!(1)));
    }

    #[test]
    fn suspended_state() {
        let mut run = start(
            "class Counter { value = 1 } const c = new Counter(); const f = () => c.value++; const m = new Map(); const s = new Set(); for(let i=0; i<2; i++){ m.set(i,f()); s.add(await call('next',i)) } return [m.get(1), s.size, f()]",
        );
        let first = pending(&mut run).remove(0);
        run.complete(first.id, Ok(json!(1))).unwrap();
        let second = pending(&mut run).remove(0);
        run.complete(second.id, Ok(json!(2))).unwrap();
        assert_eq!(run.poll().unwrap(), Poll::Done(json!([2, 2, 3])));

        let mut run = start(
            "function* gen(){ yield 1; yield 2 } const g = gen(); g.next(); await sleep(1); return g.next().value",
        );
        let sleep = pending(&mut run).remove(0);
        run.complete(sleep.id, Ok(Json::Null)).unwrap();
        assert_eq!(run.poll().unwrap(), Poll::Done(json!(2)));
    }
}
