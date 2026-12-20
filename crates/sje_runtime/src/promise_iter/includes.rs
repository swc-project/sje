//! `Iterator.prototype.includes` (iterator includes proposal).

use sje_value::JsValue;

use super::{close_for_invalid_argument, require_iterator_this, root_record};
use crate::{
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker},
};

/// Validates `skippedElements`: it must be undefined, an integral Number from 0 to
/// 2^53 - 1, or +Infinity. Returns the number of values to skip, or the error to throw.
fn validate_skipped(skipped: JsValue) -> Result<f64, JsError> {
    const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
    if skipped.is_undefined() {
        return Ok(0.0);
    }
    match skipped.as_number() {
        None => Err(JsError::type_error(
            "Iterator.prototype.includes skippedElements is not a number",
        )),
        Some(n) if n.is_nan() || (n.is_finite() && n.trunc() != n) => Err(JsError::type_error(
            "Iterator.prototype.includes skippedElements is not an integer",
        )),
        Some(n) if n < 0.0 || (n.is_finite() && n > MAX_SAFE_INTEGER) => Err(JsError::range_error(
            "Iterator.prototype.includes skippedElements must be between 0 and 2^53 - 1, or Infinity",
        )),
        Some(n) => Ok(n),
    }
}

/// `Iterator.prototype.includes(searchElement, skippedElements)`.
pub(super) fn iter_helper_includes(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_iterator_this(this_val, "includes")?;
    let search = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let skipped = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let to_skip = match validate_skipped(skipped) {
        Ok(n) => n,
        Err(err) => return close_for_invalid_argument(heap, invoker, this_val, err),
    };
    let record = heap.get_iterator_direct(invoker, this_val)?;
    let mark = root_record(heap, record);
    let result = (|| -> JsResult<bool> {
        let mut skipped = 0.0;
        loop {
            let (value, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                return Ok(false);
            }
            if skipped < to_skip {
                skipped += 1.0;
            } else if heap.same_value_zero(value, search) {
                heap.iterator_close_normal(invoker, record.iterator)?;
                return Ok(true);
            }
        }
    })();
    heap.truncate_gc_roots(mark);
    result.map(JsValue::from_bool)
}
