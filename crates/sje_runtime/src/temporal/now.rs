//! `Temporal.Now`.

use std::time::{SystemTime, UNIX_EPOCH};

use sje_value::{JsValue, ObjId};

use super::math::IsoDateTime;
use super::math::{self, NS_MAX_INSTANT};
use super::tz::TimeZone;
use super::{Temporal, alloc, arg, string_value, to_time_zone_identifier};
use crate::error::JsResult;
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let now = heap.alloc_object();
    super::define_to_string_tag(heap, now, "Temporal.Now");
    super::define_methods(
        heap,
        now,
        &[
            ("timeZoneId", 0, time_zone_id),
            ("instant", 0, instant),
            ("plainDateTimeISO", 0, plain_date_time_iso),
            ("zonedDateTimeISO", 0, super::zoned::now_zoned_date_time_iso),
            ("plainDateISO", 0, plain_date_iso),
            ("plainTimeISO", 0, plain_time_iso),
        ],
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

/// Resolves the optional time zone argument of the `Temporal.Now` methods.
pub fn time_zone_or_system(heap: &mut Heap, v: JsValue) -> JsResult<TimeZone> {
    if v.is_undefined() {
        Ok(system_time_zone())
    } else {
        to_time_zone_identifier(heap, v)
    }
}

/// `SystemDateTime`.
fn system_date_time(heap: &mut Heap, v: JsValue) -> JsResult<IsoDateTime> {
    let tz = time_zone_or_system(heap, v)?;
    Ok(tz.date_time_for(system_epoch_ns()))
}

fn plain_date_time_iso(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = system_date_time(heap, arg(args, 0))?;
    Ok(alloc(heap, Temporal::PlainDateTime(dt)))
}

fn plain_date_iso(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = system_date_time(heap, arg(args, 0))?;
    Ok(alloc(heap, Temporal::PlainDate(dt.date)))
}

fn plain_time_iso(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = system_date_time(heap, arg(args, 0))?;
    Ok(alloc(heap, Temporal::PlainTime(dt.time)))
}
