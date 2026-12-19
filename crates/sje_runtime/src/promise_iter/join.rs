//! `Iterator.prototype.join` (iterator join proposal).

use sje_value::JsValue;

use super::{close_for_invalid_argument, require_iterator_this, root_record};
use crate::{
    error::JsResult,
    heap::{Heap, JsInvoker},
};

/// `Iterator.prototype.join(separator)`.
pub(super) fn iter_helper_join(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_iterator_this(this_val, "join")?;
    let separator = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let separator = if separator.is_undefined() {
        ",".to_owned()
    } else {
        match heap.to_string_checked(invoker, separator) {
            Ok(sid) => heap.get_str(sid).to_owned(),
            Err(err) => return close_for_invalid_argument(heap, invoker, this_val, err),
        }
    };
    let record = heap.get_iterator_direct(invoker, this_val)?;
    let mark = root_record(heap, record);
    let result = (|| -> JsResult<String> {
        let mut out = String::new();
        let mut first = true;
        loop {
            let (value, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                return Ok(out);
            }
            if !first {
                out.push_str(&separator);
            }
            first = false;
            if value.is_nullish() {
                continue;
            }
            let sid = heap
                .to_string_checked(invoker, value)
                .inspect_err(|err| heap.iterator_close_on_error(invoker, record.iterator, err))?;
            out.push_str(heap.get_str(sid));
        }
    })();
    heap.truncate_gc_roots(mark);
    Ok(JsValue::from_str_id(heap.alloc_string(result?)))
}
