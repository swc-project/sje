//! Cooperative execution limits for a VM and its heap.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use crate::{Heap, JsError, JsResult};

/// A one-way cancellation request. Send a clone to another thread.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    /// Requests termination at the next execution checkpoint.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Optional host limits. Each budget covers the lifetime of one [`Heap`],
/// including nested calls, subsequent runs, and microtask drains. The default
/// keeps the engine's existing behavior.
///
/// The VM checks cancellation and allocation charges at instruction and job
/// boundaries. A built-in or host callback can run and allocate until it
/// returns to a checkpoint. These limits do not provide a sandbox, a deadline,
/// or a bound on process memory.
#[derive(Clone, Debug, Default)]
pub struct ExecutionLimits {
    /// Number of packed VM instructions. A fused instruction costs one unit.
    pub instructions: Option<u64>,
    /// Maximum simultaneous VM frames, including the entry frame. The engine's
    /// existing stack guard still applies. This does not measure Rust stack use.
    pub call_depth: Option<usize>,
    /// Number of microtasks that may start, including promise reactions.
    pub microtasks: Option<u64>,
    /// Cumulative managed allocation budget after built-in initialization.
    /// The heap charges the Rust size of each managed record, including
    /// records created during module preparation and queued microtasks.
    /// It also charges string bytes, dense array elements, Map and Set entries,
    /// and buffer bytes. Growth adds charges. Shrinking and GC give no refunds.
    /// Buffer growth, array construction by length, and indexed array growth
    /// check the request first. Other operations can overshoot the budget
    /// before the next checkpoint.
    ///
    /// This estimate excludes allocator overhead, spare capacity, much of the
    /// storage behind object properties and built-ins, compiler data, VM
    /// registers, and host allocations.
    pub heap_bytes: Option<usize>,
    /// A token shared with the host. Cancellation is checked even in loops
    /// that allocate nothing.
    pub cancellation: Option<CancellationToken>,
}

/// The first host limit that stopped execution on a heap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerminationReason {
    Cancelled,
    Instructions,
    CallDepth,
    Microtasks,
    HeapBytes,
}

impl TerminationReason {
    #[cold]
    fn error(self) -> JsError {
        JsError::runtime(
            "TerminationError",
            match self {
                Self::Cancelled => "Execution cancelled",
                Self::Instructions => "Instruction budget exhausted",
                Self::CallDepth => "Call depth limit exceeded",
                Self::Microtasks => "Microtask budget exhausted",
                Self::HeapBytes => "Heap allocation budget exhausted",
            },
        )
    }
}

pub(crate) struct ExecutionState {
    remaining: ExecutionLimits,
    reason: Option<TerminationReason>,
}

impl ExecutionState {
    #[cold]
    fn terminate(&mut self, reason: TerminationReason) -> JsError {
        self.reason.get_or_insert(reason).error()
    }

    #[inline]
    fn poll(&mut self) -> JsResult<()> {
        if let Some(reason) = self.reason {
            return Err(reason.error());
        }
        if let Some(token) = &self.remaining.cancellation
            && token.0.load(Ordering::Relaxed)
        {
            return Err(self.terminate(TerminationReason::Cancelled));
        }
        Ok(())
    }
}

impl Heap {
    /// Installs limits after the standard built-ins are ready. After termination
    /// discard both the heap and its VM. Effects before termination remain, and
    /// subsequent execution on this heap returns the same termination error.
    pub fn with_limits(limits: ExecutionLimits) -> Self {
        let mut heap = Self::new();
        if limits.instructions.is_some()
            || limits.call_depth.is_some()
            || limits.microtasks.is_some()
            || limits.heap_bytes.is_some()
            || limits.cancellation.is_some()
        {
            heap.execution = Some(Box::new(ExecutionState {
                remaining: limits,
                reason: None,
            }));
        }
        heap
    }

    /// Returns whether the host configured any execution limit.
    #[inline]
    pub fn has_execution_limits(&self) -> bool {
        self.execution.is_some()
    }

    /// Identifies a host termination independently of JavaScript errors.
    #[inline]
    pub fn termination_reason(&self) -> Option<TerminationReason> {
        self.execution.as_ref().and_then(|state| state.reason)
    }

    /// Checks for cancellation or a previous termination at a host boundary.
    #[inline]
    pub fn check_execution(&mut self) -> JsResult<()> {
        if let Some(state) = &mut self.execution {
            state.poll()?;
        }
        Ok(())
    }

    /// Charges the next packed instruction before dispatch.
    #[inline]
    pub fn before_instruction(&mut self) -> JsResult<()> {
        if let Some(state) = &mut self.execution {
            state.poll()?;
            if let Some(left) = &mut state.remaining.instructions {
                if *left == 0 {
                    return Err(state.terminate(TerminationReason::Instructions));
                }
                *left -= 1;
            }
        }
        Ok(())
    }

    /// Checks whether the VM can push a frame at the current depth.
    #[inline]
    pub fn before_push_frame(&mut self, depth: usize) -> JsResult<()> {
        if let Some(state) = &mut self.execution {
            state.poll()?;
            if state
                .remaining
                .call_depth
                .is_some_and(|limit| depth >= limit)
            {
                return Err(state.terminate(TerminationReason::CallDepth));
            }
        }
        Ok(())
    }

    pub(crate) fn before_microtask(&mut self) -> JsResult<()> {
        if let Some(state) = &mut self.execution {
            state.poll()?;
            if let Some(left) = &mut state.remaining.microtasks {
                if *left == 0 {
                    return Err(state.terminate(TerminationReason::Microtasks));
                }
                *left -= 1;
            }
        }
        Ok(())
    }

    // Infallible slab allocators must return valid handles. Record the failure
    // here so the VM stops before it can dispatch the next instruction.
    #[inline]
    pub(crate) fn charge_heap(&mut self, bytes: usize) {
        if let Some(state) = &mut self.execution
            && let Some(left) = &mut state.remaining.heap_bytes
        {
            if let Some(rest) = left.checked_sub(bytes) {
                *left = rest;
            } else {
                state.reason.get_or_insert(TerminationReason::HeapBytes);
            }
        }
    }

    pub(crate) fn check_heap_request(&mut self, bytes: usize) -> JsResult<()> {
        if let Some(state) = &mut self.execution {
            state.poll()?;
            if state.remaining.heap_bytes.is_some_and(|left| bytes > left) {
                return Err(state.terminate(TerminationReason::HeapBytes));
            }
        }
        Ok(())
    }
}
