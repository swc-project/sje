//! `Temporal.PlainTime`.

use sje_value::{JsValue, ObjId};

use super::getters::field_getters;
use super::math::{self, DateDuration, InternalDuration, Overflow, RoundingMode, Time, Unit};
use super::parse::{self, Format};
use super::{
    Kind, Temporal, UnitGroup, UnitOption, alloc, arg, brand_error, duration,
    get_difference_settings, get_fractional_second_digits, get_options_object, get_overflow,
    get_prop, get_required_unit_option, get_rounding_increment, get_rounding_mode, get_unit_option,
    install_constructor, seconds_precision, string_or_options, string_value,
    to_integer_with_truncation, validate_rounding_increment, validate_unit,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) = install_constructor(heap, ns, Kind::PlainTime, "PlainTime", 0, construct);
    super::define_methods(heap, ctor, &[("from", 1, from), ("compare", 2, compare)]);
    super::define_getters(
        heap,
        proto,
        &[
            ("hour", get_hour),
            ("minute", get_minute),
            ("second", get_second),
            ("millisecond", get_millisecond),
            ("microsecond", get_microsecond),
            ("nanosecond", get_nanosecond),
        ],
    );
    super::define_methods(
        heap,
        proto,
        &[
            ("add", 1, add),
            ("subtract", 1, subtract),
            ("with", 1, with),
            ("until", 1, until),
            ("since", 1, since),
            ("round", 1, round),
            ("equals", 1, equals),
            ("toString", 0, to_string),
            ("toLocaleString", 0, to_json),
            ("toJSON", 0, to_json),
            ("valueOf", 0, value_of),
        ],
    );
}

field_getters!(
    Kind::PlainTime,
    get_hour => Hour,
    get_minute => Minute,
    get_second => Second,
    get_millisecond => Millisecond,
    get_microsecond => Microsecond,
    get_nanosecond => Nanosecond,
);

fn this_time(heap: &Heap, this: JsValue) -> JsResult<Time> {
    match super::get(heap, this) {
        Some(Temporal::PlainTime(t)) => Ok(*t),
        _ => brand_error("PlainTime"),
    }
}

fn construct(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut values = [0.0; 6];
    for (i, v) in values.iter_mut().enumerate() {
        let a = arg(args, i);
        if !a.is_undefined() {
            *v = to_integer_with_truncation(heap, inv, a)?;
        }
    }
    let time = math::regulate_time(values, Overflow::Reject)?;
    Ok(alloc(heap, Temporal::PlainTime(time)))
}

/// `ToTemporalTimeRecord`: returns the six fields, unset fields as `None`.
pub fn to_time_record(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    obj: JsValue,
) -> JsResult<[Option<f64>; 6]> {
    // hour, microsecond, millisecond, minute, nanosecond, second
    const ORDER: [(&str, usize); 6] = [
        ("hour", 0),
        ("microsecond", 4),
        ("millisecond", 3),
        ("minute", 1),
        ("nanosecond", 5),
        ("second", 2),
    ];
    let mut out = [None; 6];
    for (name, i) in ORDER {
        let v = get_prop(heap, inv, obj, name)?;
        if !v.is_undefined() {
            out[i] = Some(to_integer_with_truncation(heap, inv, v)?);
        }
    }
    if out.iter().all(Option::is_none) {
        return Err(JsError::type_error("object has no time properties"));
    }
    Ok(out)
}

/// `ToTemporalTime`.
pub fn to_time(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
    options: JsValue,
) -> JsResult<Time> {
    if item.is_object_like() {
        let existing = match super::get(heap, item) {
            Some(Temporal::PlainTime(t)) => Some(*t),
            Some(Temporal::PlainDateTime(dt)) => Some(dt.time),
            Some(Temporal::ZonedDateTime(ns, tz)) => Some(tz.date_time_for(*ns).time),
            _ => None,
        };
        if let Some(t) = existing {
            let options = get_options_object(options)?;
            get_overflow(heap, inv, options)?;
            return Ok(t);
        }
        let record = to_time_record(heap, inv, item)?;
        let options = get_options_object(options)?;
        let overflow = get_overflow(heap, inv, options)?;
        return math::regulate_time(record.map(|v| v.unwrap_or(0.0)), overflow);
    }
    let Some(s) = super::as_string(heap, item) else {
        return Err(JsError::type_error("time must be a string or object"));
    };
    let r = parse::parse_iso_date_time(&s, &[Format::Time])?;
    let options = get_options_object(options)?;
    get_overflow(heap, inv, options)?;
    Ok(r.time.unwrap_or_default())
}

/// `ToTimeRecordOrMidnight`.
pub fn to_time_or_midnight(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
) -> JsResult<Time> {
    if item.is_undefined() {
        return Ok(Time::MIDNIGHT);
    }
    to_time(heap, inv, item, JsValue::UNDEFINED)
}

/// `IsPartialTemporalObject`.
pub fn is_partial_temporal_object(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<bool> {
    if !v.is_object_like() {
        return Ok(false);
    }
    if super::get(heap, v)
        .is_some_and(|t| !matches!(t, Temporal::Duration(_) | Temporal::Instant(_)))
    {
        return Ok(false);
    }
    if !get_prop(heap, inv, v, "calendar")?.is_undefined() {
        return Ok(false);
    }
    Ok(get_prop(heap, inv, v, "timeZone")?.is_undefined())
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let t = to_time(heap, inv, arg(args, 0), arg(args, 1))?;
    Ok(alloc(heap, Temporal::PlainTime(t)))
}

fn compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let one = to_time(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let two = to_time(heap, inv, arg(args, 1), JsValue::UNDEFINED)?;
    Ok(JsValue::from_i32(math::ordering_sign(one.cmp(&two))))
}

fn add_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    other: JsValue,
    negate: bool,
) -> JsResult<JsValue> {
    let t = this_time(heap, this)?;
    let mut d = duration::to_duration(heap, inv, other)?;
    if negate {
        d = duration::negate(&d);
    }
    let (_, result) = math::add_time(t, math::to_internal(&d).time);
    Ok(alloc(heap, Temporal::PlainTime(result)))
}

fn add(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    add_duration(heap, inv, this, arg(args, 0), false)
}

fn subtract(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    add_duration(heap, inv, this, arg(args, 0), true)
}

fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let t = this_time(heap, this)?;
    let like = arg(args, 0);
    if !is_partial_temporal_object(heap, inv, like)? {
        return Err(JsError::type_error(
            "argument must be a partial time object",
        ));
    }
    let partial = to_time_record(heap, inv, like)?;
    let current = [
        t.hour,
        t.minute,
        t.second,
        t.millisecond,
        t.microsecond,
        t.nanosecond,
    ];
    let mut values = [0.0; 6];
    for i in 0..6 {
        values[i] = partial[i].unwrap_or(f64::from(current[i]));
    }
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let result = math::regulate_time(values, overflow)?;
    Ok(alloc(heap, Temporal::PlainTime(result)))
}

/// `DifferenceTemporalPlainTime`.
fn difference(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    since: bool,
) -> JsResult<JsValue> {
    let t = this_time(heap, this)?;
    let other = to_time(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let options = get_options_object(arg(args, 1))?;
    let s = get_difference_settings(
        heap,
        inv,
        options,
        since,
        UnitGroup::Time,
        &[],
        Unit::Nanosecond,
        Unit::Hour,
    )?;
    let d = math::difference_time(t, other);
    let d = math::round_time_duration(d, i128::from(s.increment), s.smallest, s.mode)?;
    let mut fields = math::duration_from_internal(
        &InternalDuration::new(DateDuration::default(), d),
        s.largest,
    )?;
    if since {
        fields = duration::negate(&fields);
    }
    Ok(duration::alloc_duration(heap, fields))
}

fn until(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    difference(heap, inv, this, args, false)
}

fn since(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    difference(heap, inv, this, args, true)
}

fn round(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let t = this_time(heap, this)?;
    let options = string_or_options(heap, arg(args, 0), "smallestUnit")?;
    let increment = get_rounding_increment(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::HalfExpand)?;
    let smallest = get_required_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(smallest, UnitGroup::Time, &[])?;
    let UnitOption::Unit(unit) = smallest else {
        return Err(JsError::range_error("invalid smallestUnit"));
    };
    let max = unit.max_increment().unwrap_or(1) as i64;
    validate_rounding_increment(increment, max, false)?;
    let (_, result) = math::round_time(t, i128::from(increment), unit, mode);
    Ok(alloc(heap, Temporal::PlainTime(result)))
}

fn equals(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let t = this_time(heap, this)?;
    let other = to_time(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    Ok(JsValue::from_bool(t == other))
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let t = this_time(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let digits = get_fractional_second_digits(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::Trunc)?;
    let smallest = get_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(smallest, UnitGroup::Time, &[])?;
    if smallest == UnitOption::Unit(Unit::Hour) {
        return Err(JsError::range_error("smallestUnit must not be hour"));
    }
    let p = seconds_precision(smallest, digits);
    let (_, rounded) = math::round_time(t, i128::from(p.increment), p.unit, mode);
    let s = math::time_to_string(rounded, p.precision);
    Ok(string_value(heap, s))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let t = this_time(heap, this)?;
    let s = math::time_to_string(t, math::Precision::Auto);
    Ok(string_value(heap, s))
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.PlainTime.compare() to compare Temporal.PlainTime values",
    ))
}
