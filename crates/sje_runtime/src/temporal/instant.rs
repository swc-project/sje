//! `Temporal.Instant`.

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use sje_value::{JsValue, ObjId};

use super::math::{self, IsoDateTime, Precision, RoundingMode, Unit};
use super::parse::{self, Format};
use super::tz::{self, TimeZone};
use super::{
    Kind, Temporal, UnitGroup, UnitOption, alloc, arg, brand_error, duration,
    get_difference_settings, get_fractional_second_digits, get_options_object, get_prop,
    get_required_unit_option, get_rounding_increment, get_rounding_mode, get_unit_option,
    install_constructor, seconds_precision, string_or_options, string_value,
    to_time_zone_identifier, validate_rounding_increment, validate_unit,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) = install_constructor(heap, ns, Kind::Instant, "Instant", 1, construct);
    super::define_methods(
        heap,
        ctor,
        &[
            ("from", 1, from),
            ("fromEpochMilliseconds", 1, from_epoch_milliseconds),
            ("fromEpochNanoseconds", 1, from_epoch_nanoseconds),
            ("compare", 2, compare),
        ],
    );
    super::define_getters(
        heap,
        proto,
        &[
            ("epochMilliseconds", get_epoch_milliseconds),
            ("epochNanoseconds", get_epoch_nanoseconds),
        ],
    );
    super::define_methods(
        heap,
        proto,
        &[
            ("add", 1, add),
            ("subtract", 1, subtract),
            ("until", 1, until),
            ("since", 1, since),
            ("round", 1, round),
            ("equals", 1, equals),
            ("toString", 0, to_string),
            ("toLocaleString", 0, to_json),
            ("toJSON", 0, to_json),
            ("valueOf", 0, value_of),
            (
                "toZonedDateTimeISO",
                1,
                super::zoned::instant_to_zoned_date_time_iso,
            ),
        ],
    );
}

/// Converts epoch nanoseconds to a BigInt value.
pub fn bigint_value(heap: &mut Heap, ns: i128) -> JsValue {
    JsValue::from_bigint_id(heap.alloc_bigint(BigInt::from(ns)))
}

/// `ToBigInt` followed by `IsValidEpochNanoseconds`.
pub fn to_epoch_ns(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<i128> {
    let b = heap.to_bigint_checked(inv, v)?;
    match b.to_i128() {
        Some(ns) if math::is_valid_epoch_ns(ns) => Ok(ns),
        _ => Err(JsError::range_error("epoch nanoseconds out of range")),
    }
}

fn this_instant(heap: &Heap, this: JsValue) -> JsResult<i128> {
    match super::get(heap, this) {
        Some(Temporal::Instant(ns)) => Ok(*ns),
        _ => brand_error("Instant"),
    }
}

fn construct(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ns = to_epoch_ns(heap, inv, arg(args, 0))?;
    Ok(alloc(heap, Temporal::Instant(ns)))
}

/// Parses a `TemporalInstantString` into epoch nanoseconds.
pub fn parse_instant(s: &str) -> JsResult<i128> {
    let r = parse::parse_iso_date_time(s, &[Format::Instant])?;
    let offset = if r.z {
        0
    } else {
        r.offset.map_or(0, |o| i128::from(o.ns))
    };
    let date = math::IsoDate::new(r.year.unwrap_or(0), r.month, r.day);
    let dt = IsoDateTime::new(date, r.time.unwrap_or_default());
    let balanced = math::balance_date_time(dt, -offset);
    math::check_iso_days_range(balanced.date)?;
    let ns = math::utc_epoch_ns(balanced);
    if !math::is_valid_epoch_ns(ns) {
        return Err(JsError::range_error(
            "instant outside of the supported range",
        ));
    }
    Ok(ns)
}

/// `ToTemporalInstant`, returning epoch nanoseconds.
pub fn to_instant(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<i128> {
    let mut item = v;
    if item.is_object_like() {
        if let Some(Temporal::Instant(ns) | Temporal::ZonedDateTime(ns, _)) = super::get(heap, item)
        {
            return Ok(*ns);
        }
        item = heap.to_primitive(inv, item, crate::ops::PrimitiveHint::String)?;
    }
    let Some(s) = super::as_string(heap, item) else {
        return Err(JsError::type_error("instant must be a string or object"));
    };
    parse_instant(&s)
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ns = to_instant(heap, inv, arg(args, 0))?;
    Ok(alloc(heap, Temporal::Instant(ns)))
}

fn from_epoch_milliseconds(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ms = heap.to_number_checked(inv, arg(args, 0))?;
    if !ms.is_finite() || ms.trunc() != ms {
        return Err(JsError::range_error(
            "epoch milliseconds must be an integer",
        ));
    }
    let ns = (ms as i128).saturating_mul(1_000_000);
    if ms.abs() > 1e16 || !math::is_valid_epoch_ns(ns) {
        return Err(JsError::range_error("epoch milliseconds out of range"));
    }
    Ok(alloc(heap, Temporal::Instant(ns)))
}

fn from_epoch_nanoseconds(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    construct(heap, inv, JsValue::UNDEFINED, args)
}

fn compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let one = to_instant(heap, inv, arg(args, 0))?;
    let two = to_instant(heap, inv, arg(args, 1))?;
    Ok(JsValue::from_i32(math::ordering_sign(one.cmp(&two))))
}

fn get_epoch_milliseconds(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    Ok(JsValue::from_number(ns.div_euclid(1_000_000) as f64))
}

fn get_epoch_nanoseconds(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    Ok(bigint_value(heap, ns))
}

/// `AddDurationToInstant`.
fn add_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    other: JsValue,
    negate: bool,
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    let mut d = duration::to_duration(heap, inv, other)?;
    if negate {
        d = duration::negate(&d);
    }
    if math::default_largest_unit(&d).is_date() {
        return Err(JsError::range_error(
            "durations with date units cannot be added to an instant",
        ));
    }
    let result = math::add_instant(ns, math::to_internal_24h(&d).time)?;
    Ok(alloc(heap, Temporal::Instant(result)))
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

/// `DifferenceTemporalInstant`.
fn difference(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    since: bool,
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    let other = to_instant(heap, inv, arg(args, 0))?;
    let options = get_options_object(arg(args, 1))?;
    let s = get_difference_settings(
        heap,
        inv,
        options,
        since,
        UnitGroup::Time,
        &[],
        Unit::Nanosecond,
        Unit::Second,
    )?;
    let internal = math::difference_instant(ns, other, s.increment, s.smallest, s.mode);
    let mut fields = math::duration_from_internal(&internal, s.largest)?;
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

/// The number of `unit` in a day, for `roundingIncrement` validation.
pub fn units_per_day(unit: Unit) -> i64 {
    (math::NS_PER_DAY / unit.nanoseconds()) as i64
}

fn round(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    let options = string_or_options(heap, arg(args, 0), "smallestUnit")?;
    let increment = get_rounding_increment(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::HalfExpand)?;
    let smallest = get_required_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(smallest, UnitGroup::Time, &[])?;
    let UnitOption::Unit(unit) = smallest else {
        return Err(JsError::range_error("invalid smallestUnit"));
    };
    validate_rounding_increment(increment, units_per_day(unit), true)?;
    let rounded = math::round_to_increment_as_if_positive(
        ns,
        unit.nanoseconds() * i128::from(increment),
        mode,
    );
    Ok(alloc(heap, Temporal::Instant(rounded)))
}

fn equals(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    let other = to_instant(heap, inv, arg(args, 0))?;
    Ok(JsValue::from_bool(ns == other))
}

/// `TemporalInstantToString`.
pub fn instant_to_string(ns: i128, tz: Option<TimeZone>, precision: Precision) -> String {
    let zone = tz.unwrap_or(TimeZone::UTC);
    let dt = zone.date_time_for(ns);
    let mut s = math::date_time_to_string(dt, precision);
    match tz {
        None => s.push('Z'),
        Some(tz) => s.push_str(&tz::format_offset_rounded(tz.offset_ns(ns))),
    }
    s
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let digits = get_fractional_second_digits(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::Trunc)?;
    let smallest = get_unit_option(heap, inv, options, "smallestUnit")?;
    let tz_value = match options {
        Some(obj) => get_prop(heap, inv, obj, "timeZone")?,
        None => JsValue::UNDEFINED,
    };
    validate_unit(smallest, UnitGroup::Time, &[])?;
    if smallest == UnitOption::Unit(Unit::Hour) {
        return Err(JsError::range_error("smallestUnit must not be hour"));
    }
    let tz = if tz_value.is_undefined() {
        None
    } else {
        Some(to_time_zone_identifier(heap, tz_value)?)
    };
    let p = seconds_precision(smallest, digits);
    let rounded = math::round_to_increment_as_if_positive(
        ns,
        p.unit.nanoseconds() * i128::from(p.increment),
        mode,
    );
    let s = instant_to_string(rounded, tz, p.precision);
    Ok(string_value(heap, s))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ns = this_instant(heap, this)?;
    let s = instant_to_string(ns, None, Precision::Auto);
    Ok(string_value(heap, s))
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.Instant.compare() to compare Temporal.Instant values",
    ))
}
