//! `Temporal.Now`.

use std::time::{SystemTime, UNIX_EPOCH};

use sje_value::{JsValue, ObjId};

use super::math::{self, NS_MAX_INSTANT};
use super::tz::TimeZone;
use super::{Temporal, alloc, string_value};
use crate::error::JsResult;
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let now = heap.alloc_object();
    super::define_to_string_tag(heap, now, "Temporal.Now");
    super::define_methods(
        heap,
        now,
        &[("timeZoneId", 0, time_zone_id), ("instant", 0, instant)],
    );
    let key = heap.intern("Now");
    super::define_hidden(heap, ns, key, JsValue::from_obj_id(now));
}

/// `SystemUTCEpochNanoseconds`.
pub fn system_epoch_ns() -> i128 {
    let ns = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(e) => -(e.duration().as_nanos() as i128),
    };
    ns.clamp(-NS_MAX_INSTANT, NS_MAX_INSTANT)
}

/// `SystemTimeZoneIdentifier`: SJE has no time zone data, so this is UTC.
pub fn system_time_zone() -> TimeZone {
    TimeZone::UTC
}

fn time_zone_id(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(string_value(heap, system_time_zone().id()))
}

fn instant(heap: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    let ns = system_epoch_ns();
    debug_assert!(math::is_valid_epoch_ns(ns));
    Ok(alloc(heap, Temporal::Instant(ns)))
}
