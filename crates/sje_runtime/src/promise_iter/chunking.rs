//! `Iterator.prototype.chunks` and `Iterator.prototype.windows` (iterator chunking proposal).

use std::collections::VecDeque;

use sje_value::{JsValue, ObjId};

use super::{alloc_iterator_helper, close_for_invalid_argument, require_iterator_this};
use crate::{
    error::{JsError, JsResult},
    exotic::{GeneratorStatus, IteratorHelperState, IteratorRecord},
    heap::{Heap, JsInvoker},
};

/// Validates the size argument of `chunks` and `windows`: it must be an integral Number
/// from 1 to 2^32 - 1. Closes `this_val` when the validation fails.
fn validate_size(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    size: JsValue,
    method: &str,
) -> JsResult<u32> {
    let err = match size.as_number() {
        None => JsError::type_error(format!("Iterator.prototype.{method} size is not a number")),
        Some(n) if !n.is_finite() || n.trunc() != n => JsError::type_error(format!(
            "Iterator.prototype.{method} size is not an integer"
        )),
        Some(n) if (1.0..=f64::from(u32::MAX)).contains(&n) => return Ok(n as u32),
        Some(_) => JsError::range_error(format!(
            "Iterator.prototype.{method} size must be between 1 and 2^32 - 1"
        )),
    };
    close_for_invalid_argument(heap, invoker, this_val, err)
}

/// `Iterator.prototype.chunks(chunkSize)`.
pub(super) fn iter_helper_chunks(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_iterator_this(this_val, "chunks")?;
    let size = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let size = validate_size(heap, invoker, this_val, size, "chunks")?;
    let inner = heap.get_iterator_direct(invoker, this_val)?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::Chunks {
            inner,
            size,
            exhausted: false,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

/// `Iterator.prototype.windows(windowSize, undersized)`.
pub(super) fn iter_helper_windows(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_iterator_this(this_val, "windows")?;
    let size = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let size = validate_size(heap, invoker, this_val, size, "windows")?;
    let undersized = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let allow_partial = if undersized.is_undefined() {
        false
    } else {
        match undersized.as_str_id().map(|s| heap.get_str(s)) {
            Some("only-full") => false,
            Some("allow-partial") => true,
            _ => {
                let err = JsError::type_error(
                    "Iterator.prototype.windows undersized must be \"only-full\" or \"allow-partial\"",
                );
                return close_for_invalid_argument(heap, invoker, this_val, err);
            }
        }
    };
    let inner = heap.get_iterator_direct(invoker, this_val)?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::Windows {
            inner,
            size,
            allow_partial,
            buffer: VecDeque::new(),
            exhausted: false,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

impl Heap {
    /// Runs the `chunks` closure until it yields the next chunk or completes.
    pub(super) fn run_chunks(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
        inner: IteratorRecord,
        size: u32,
        exhausted: bool,
    ) -> JsResult<(JsValue, bool)> {
        if exhausted {
            return Ok((JsValue::UNDEFINED, true));
        }
        let mark = self.temp_roots_mark();
        let mut buffer = Vec::new();
        let result = loop {
            let (value, done) = match self.iterator_record_step(invoker, inner) {
                Ok(step) => step,
                Err(err) => break Err(err),
            };
            if done {
                if buffer.is_empty() {
                    break Ok((JsValue::UNDEFINED, true));
                }
                if let Some(IteratorHelperState::Chunks { exhausted, .. }) =
                    self.helper_state_mut(oid)
                {
                    *exhausted = true;
                }
                break Ok((JsValue::UNDEFINED, false));
            }
            self.push_gc_root(value);
            buffer.push(value);
            if buffer.len() == size as usize {
                break Ok((JsValue::UNDEFINED, false));
            }
        };
        self.truncate_gc_roots(mark);
        match result? {
            (_, true) => Ok((JsValue::UNDEFINED, true)),
            (_, false) => Ok((JsValue::from_arr_id(self.alloc_array(buffer)), false)),
        }
    }

    /// Runs the `windows` closure until it yields the next window or completes.
    pub(super) fn run_windows(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
    ) -> JsResult<(JsValue, bool)> {
        let Some(&mut IteratorHelperState::Windows {
            inner,
            size,
            allow_partial,
            exhausted,
            ..
        }) = self.helper_state_mut(oid)
        else {
            unreachable!("receiver is a windows helper");
        };
        if exhausted {
            return Ok((JsValue::UNDEFINED, true));
        }
        loop {
            let (value, done) = self.iterator_record_step(invoker, inner)?;
            let Some(IteratorHelperState::Windows {
                buffer, exhausted, ..
            }) = self.helper_state_mut(oid)
            else {
                unreachable!("receiver is a windows helper");
            };
            if done {
                if !allow_partial || buffer.is_empty() || buffer.len() == size as usize {
                    return Ok((JsValue::UNDEFINED, true));
                }
                *exhausted = true;
            } else {
                if buffer.len() == size as usize {
                    buffer.pop_front();
                }
                buffer.push_back(value);
                if buffer.len() < size as usize {
                    continue;
                }
            }
            let window = buffer.iter().copied().collect();
            return Ok((JsValue::from_arr_id(self.alloc_array(window)), false));
        }
    }
}
