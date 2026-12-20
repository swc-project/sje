use std::{
    cell::RefCell,
    collections::VecDeque,
    future::poll_fn,
    rc::Rc,
    task::{self, Poll},
};

use sje_runtime::{ExoticObject, JsError, PromiseStatus, promise_iter::error_to_js_value};
use sje_value::JsValue;

use crate::{Context, Error, HostFunction, IntoJs, Result, Scope, Value, finish};

type PollFuture = dyn FnMut(&mut task::Context<'_>, &mut Scope<'_>) -> Poll<Result<Value>>;

struct Job {
    promise: Value,
    poll: Box<PollFuture>,
}

#[derive(Clone, Default)]
pub(crate) struct Jobs(Rc<RefCell<VecDeque<Job>>>);

impl Jobs {
    fn start<F>(&self, scope: &mut Scope<'_>, future: Result<F>) -> Value
    where
        F: Future<Output: IntoJs> + 'static,
    {
        let id = scope.heap.alloc_promise();
        let promise = Value(scope.heap.persist(JsValue::from_obj_id(id)));
        match future {
            Ok(future) => {
                let mut future = Box::pin(future);
                self.0.borrow_mut().push_back(Job {
                    promise: promise.clone(),
                    poll: Box::new(move |cx, scope| {
                        future.as_mut().poll(cx).map(|output| output.into_js(scope))
                    }),
                });
            }
            Err(error) => {
                let err = error.into_exception(scope.heap);
                let reason = error_to_js_value(scope.heap, err);
                scope.heap.reject_promise(id, reason);
            }
        }
        promise
    }
}

impl Context {
    /// Exposes a typed async Rust function as a Promise-returning function.
    /// Argument errors and errors returned by the future reject the Promise.
    ///
    /// ```
    /// # async fn run() -> sje_embed::Result<()> {
    /// let mut cx = sje_embed::Engine::new().context();
    /// cx.register_async("double", |n: i32| async move { n * 2 })?;
    /// let promise = cx.eval("double(21)")?;
    /// let value = cx.await_promise(&promise).await?;
    /// assert_eq!(cx.read::<i32>(&value)?, 42);
    /// # Ok(())
    /// # }
    /// ```
    pub fn register_async<Args, F>(&mut self, name: &str, mut function: F) -> Result<()>
    where
        F: HostFunction<Args> + 'static,
        F::Output: Future<Output: IntoJs> + 'static,
    {
        let jobs = self.jobs.clone();
        let callback = self.callback(
            name,
            F::ARITY,
            Box::new(move |scope, args| {
                let future = function.invoke(scope, args);
                Ok(jobs.start(scope, future))
            }),
        );
        self.set_global(name, callback)
    }

    /// Converts a local future to a JavaScript Promise. The context owns
    /// pending futures and drops them on shutdown, even if handles survive.
    pub fn promise(&mut self, future: impl Future<Output: IntoJs> + 'static) -> Value {
        self.jobs.clone().start(&mut self.scope(), Ok(future))
    }

    fn drain_microtasks(&mut self) -> Result<()> {
        if self.heap.has_pending_microtask_work() {
            let result = self.heap.drain_microtasks(&mut self.vm);
            finish(&mut self.heap, result.map(|()| JsValue::UNDEFINED))?;
        }
        Ok(())
    }

    /// Enables reporting unhandled Promise rejections during job polling.
    /// Call this before evaluating scripts or calling functions to track their
    /// rejections. Tracking is off by default. When enabled, the context keeps
    /// rejected Promises alive until they are handled or reported, so drive
    /// [`Self::run_jobs`] or [`Self::poll_jobs`] regularly.
    pub fn track_rejections(&mut self) {
        self.heap.track_rejections();
    }

    /// Runs queued JS microtasks and polls each scheduled Rust future once
    /// with the caller's waker. Returns `Ready` when no Rust jobs remain.
    /// A bare pending JavaScript Promise does not count as a Rust job.
    /// With [`Self::track_rejections`] enabled, each poll consumes any rejections
    /// still unhandled after draining microtasks and returns one as an exception.
    pub fn poll_jobs(&mut self, cx: &mut task::Context<'_>) -> Poll<Result<()>> {
        self.check_execution()?;
        self.drain_microtasks()?;
        let count = self.jobs.0.borrow().len();
        let mut pending = 0;
        for _ in 0..count {
            self.check_execution()?;
            // No queue borrow may cross a poll or a JS invocation. Either can
            // run conversions and reactions that enqueue additional work.
            let mut job = self.jobs.0.borrow_mut().pop_front().unwrap();
            let Poll::Ready(result) = (job.poll)(cx, &mut self.scope()) else {
                self.jobs.0.borrow_mut().push_back(job);
                pending += 1;
                continue;
            };
            let id = job.promise.raw(&self.heap)?.as_obj_id().unwrap();
            match result.and_then(|value| value.raw(&self.heap)) {
                Ok(raw) => {
                    let result = self.heap.resolve_promise(&mut self.vm, id, raw);
                    finish(&mut self.heap, result.map(|()| JsValue::UNDEFINED))?;
                }
                Err(error) => {
                    let err = error.into_exception(&self.heap);
                    let reason = error_to_js_value(&mut self.heap, err);
                    self.heap.reject_promise(id, reason);
                }
            }
            self.drain_microtasks()?;
        }
        self.check_execution()?;
        let remaining = self.jobs.0.borrow().len();
        if remaining > pending {
            // Jobs submitted by a reaction have not received a waker yet.
            cx.waker().wake_by_ref();
        }
        if let Some(reason) = self.heap.take_unhandled_rejection() {
            return Poll::Ready(finish(&mut self.heap, Err(JsError::Thrown(reason))).map(|_| ()));
        }
        if remaining == 0 {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }

    /// Drives microtasks and Rust jobs until the queue is empty or
    /// [`Self::poll_jobs`] reports an error, including a tracked rejection.
    pub async fn run_jobs(&mut self) -> Result<()> {
        poll_fn(|cx| self.poll_jobs(cx)).await
    }

    /// Waits for one Promise and returns its value or rejection. Other jobs
    /// remain in the context when the wait finishes or is cancelled.
    ///
    /// Progress requires a queued microtask or a host future that wakes the
    /// executor. For promises that need another call from the host, use
    /// [`Self::poll_jobs`] between calls and await once the host has signalled.
    pub async fn await_promise(&mut self, promise: &Value) -> Result<Value> {
        let raw = promise.raw(&self.heap)?;
        if !self.heap.is_promise(raw) {
            return Err(Error::Conversion("expected a Promise".into()));
        }
        let id = raw.as_obj_id().unwrap();
        self.heap.handle_rejection(id);
        poll_fn(|cx| {
            if let Poll::Ready(result) = self.poll_jobs(cx) {
                result?;
            }
            let Some(ExoticObject::Promise(state)) = self.heap.get_object(id).exotic() else {
                unreachable!("the handle roots the Promise throughout the wait")
            };
            let result = match state.status {
                PromiseStatus::Pending => return Poll::Pending,
                PromiseStatus::Fulfilled(value) => Ok(value),
                PromiseStatus::Rejected(reason) => Err(JsError::Thrown(reason)),
            };
            Poll::Ready(finish(&mut self.heap, result))
        })
        .await
    }
}
