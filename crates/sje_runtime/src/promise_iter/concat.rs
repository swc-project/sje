//! `Iterator.concat` (ECMA-262 27.1.3.2.2).

use std::rc::Rc;

use sje_value::{JsValue, ObjId};

use super::alloc_iterator_helper;
use crate::{
    error::{JsError, JsResult},
    exotic::{GeneratorStatus, IteratorHelperState},
    heap::{Heap, JsInvoker},
};

/// `Iterator.concat(...items)`.
pub(super) fn iterator_concat(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut iterables = Vec::with_capacity(args.len() * 2);
    let mark = heap.temp_roots_mark();
    let collected = collect_iterables(heap, invoker, args, &mut iterables);
    heap.truncate_gc_roots(mark);
    collected?;
    Ok(alloc_iterator_helper(
        heap,
        IteratorHelperState::Concat {
            iterables: Rc::from(iterables),
            next_pair: 0,
            current: None,
            status: GeneratorStatus::SuspendedStart,
        },
    ))
}

/// Reads the `Symbol.iterator` method of each item into `iterables` as
/// `[method, item]` pairs, and roots each method until the caller truncates the roots.
fn collect_iterables(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    iterables: &mut Vec<JsValue>,
) -> JsResult<()> {
    let sym = heap.well_known_symbols.iterator;
    for &item in args {
        if !item.is_object_like() {
            return Err(JsError::type_error(
                "Iterator.concat argument is not an object",
            ));
        }
        let method = heap.get_symbol_method(invoker, item, sym)?;
        if method.is_nullish() {
            return Err(JsError::type_error(
                "Iterator.concat argument is not iterable",
            ));
        }
        if !heap.is_callable_val(method) {
            return Err(JsError::type_error("Symbol.iterator is not a function"));
        }
        heap.push_gc_root(method);
        iterables.push(method);
        iterables.push(item);
    }
    Ok(())
}

impl Heap {
    /// Runs the `Iterator.concat` closure until it yields the next value or completes.
    pub(super) fn run_concat(
        &mut self,
        invoker: &mut dyn JsInvoker,
        oid: ObjId,
    ) -> JsResult<(JsValue, bool)> {
        loop {
            let Some(IteratorHelperState::Concat {
                iterables,
                next_pair,
                current,
                ..
            }) = self.helper_state_mut(oid)
            else {
                unreachable!("receiver is an Iterator.concat helper");
            };
            if let Some(cur) = *current {
                let (value, done) = self.iterator_record_step(invoker, cur)?;
                if !done {
                    return Ok((value, false));
                }
                if let Some(IteratorHelperState::Concat { current, .. }) =
                    self.helper_state_mut(oid)
                {
                    *current = None;
                }
                continue;
            }
            let Some(pair) = iterables.get(*next_pair * 2..*next_pair * 2 + 2) else {
                return Ok((JsValue::UNDEFINED, true));
            };
            let (method, iterable) = (pair[0], pair[1]);
            *next_pair += 1;
            let iterator = invoker.invoke(self, method, iterable, &[])?;
            if !iterator.is_object_like() {
                return Err(JsError::type_error("Iterator is not an object"));
            }
            let mark = self.push_gc_root(iterator);
            let record = self.get_iterator_direct(invoker, iterator);
            self.truncate_gc_roots(mark);
            let record = record?;
            if let Some(IteratorHelperState::Concat { current, .. }) = self.helper_state_mut(oid) {
                *current = Some(record);
            }
        }
    }
}
