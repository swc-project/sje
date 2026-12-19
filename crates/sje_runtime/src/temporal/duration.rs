//! `Temporal.Duration`.

use sje_value::{JsValue, ObjId};

use super::math::{
    self, DateDuration, DurationFields, InternalDuration, IsoDateTime, Overflow, Precision,
    RoundingMode, Time, Unit,
};
use super::{
    Kind, Options, RelativeTo, Temporal, UnitGroup, UnitOption, alloc, arg, brand_error,
    get_fractional_second_digits, get_options_object, get_prop, get_relative_to,
    get_rounding_increment, get_rounding_mode, get_unit_option, install_constructor,
    seconds_precision, string_value, to_integer_if_integral, validate_rounding_increment,
    validate_unit,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) = install_constructor(heap, ns, Kind::Duration, "Duration", 0, construct);
    super::define_methods(heap, ctor, &[("from", 1, from), ("compare", 2, compare)]);
    super::define_getters(
        heap,
        proto,
        &[
            ("years", get_years),
            ("months", get_months),
            ("weeks", get_weeks),
            ("days", get_days),
            ("hours", get_hours),
            ("minutes", get_minutes),
            ("seconds", get_seconds),
            ("milliseconds", get_milliseconds),
            ("microseconds", get_microseconds),
            ("nanoseconds", get_nanoseconds),
            ("sign", get_sign),
            ("blank", get_blank),
        ],
    );
    super::define_methods(
        heap,
        proto,
        &[
            ("with", 1, with),
            ("negated", 0, negated),
            ("abs", 0, abs),
            ("add", 1, add),
            ("subtract", 1, subtract),
            ("round", 1, round),
            ("total", 1, total),
            ("toString", 0, to_string),
            ("toJSON", 0, to_json),
            ("toLocaleString", 0, to_locale_string),
            ("valueOf", 0, value_of),
        ],
    );
}

/// Allocates a `Temporal.Duration` from validated fields.
pub fn alloc_duration(heap: &mut Heap, fields: DurationFields) -> JsValue {
    alloc(heap, Temporal::Duration(fields))
}

/// `CreateTemporalDuration`.
pub fn create_duration(heap: &mut Heap, fields: DurationFields) -> JsResult<JsValue> {
    let fields = math::create_duration_fields(fields)?;
    Ok(alloc_duration(heap, fields))
}

fn this_duration(heap: &Heap, this: JsValue) -> JsResult<DurationFields> {
    match super::get(heap, this) {
        Some(Temporal::Duration(f)) => Ok(*f),
        _ => brand_error("Duration"),
    }
}

/// `CreateNegatedTemporalDuration`.
pub fn negate(f: &DurationFields) -> DurationFields {
    f.map(|v| math::norm(-v))
}

fn construct(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let mut fields = [0.0; 10];
    for (i, field) in fields.iter_mut().enumerate() {
        let v = arg(args, i);
        if !v.is_undefined() {
            *field = to_integer_if_integral(heap, inv, v)?;
        }
    }
    create_duration(heap, fields)
}

const FIELD_NAMES: [&str; 10] = [
    "years",
    "months",
    "weeks",
    "days",
    "hours",
    "minutes",
    "seconds",
    "milliseconds",
    "microseconds",
    "nanoseconds",
];

/// `ToTemporalPartialDurationRecord`.
pub fn to_partial_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<[Option<f64>; 10]> {
    if !v.is_object_like() {
        return Err(JsError::type_error("duration-like value must be an object"));
    }
    // Read in alphabetical order of the property names.
    const ORDER: [usize; 10] = [3, 4, 8, 7, 5, 1, 9, 6, 2, 0];
    let mut out = [None; 10];
    for i in ORDER {
        let value = get_prop(heap, inv, v, FIELD_NAMES[i])?;
        if !value.is_undefined() {
            out[i] = Some(to_integer_if_integral(heap, inv, value)?);
        }
    }
    if out.iter().all(Option::is_none) {
        return Err(JsError::type_error(
            "duration-like object has no duration properties",
        ));
    }
    Ok(out)
}

/// `ToTemporalDuration`, returning the fields of the duration.
pub fn to_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<DurationFields> {
    if let Some(Temporal::Duration(f)) = super::get(heap, v) {
        return Ok(*f);
    }
    if !v.is_object_like() {
        let Some(s) = super::as_string(heap, v) else {
            return Err(JsError::type_error("duration must be a string or object"));
        };
        return super::parse::parse_duration(&s);
    }
    let partial = to_partial_duration(heap, inv, v)?;
    math::create_duration_fields(partial.map(|v| v.unwrap_or(0.0)))
}

macro_rules! getter {
    ($name:ident, $idx:expr) => {
        fn $name(
            heap: &mut Heap,
            _: &mut dyn JsInvoker,
            this: JsValue,
            _: &[JsValue],
        ) -> JsResult<JsValue> {
            let f = this_duration(heap, this)?;
            Ok(JsValue::from_number(f[$idx]))
        }
    };
}

getter!(get_years, 0);
getter!(get_months, 1);
getter!(get_weeks, 2);
getter!(get_days, 3);
getter!(get_hours, 4);
getter!(get_minutes, 5);
getter!(get_seconds, 6);
getter!(get_milliseconds, 7);
getter!(get_microseconds, 8);
getter!(get_nanoseconds, 9);

fn get_sign(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    Ok(JsValue::from_i32(math::duration_sign(&f)))
}

fn get_blank(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    Ok(JsValue::from_bool(math::duration_sign(&f) == 0))
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let f = to_duration(heap, inv, arg(args, 0))?;
    Ok(alloc_duration(heap, f))
}

/// `DateDurationDays`.
fn date_duration_days(d: &DateDuration, relative: math::IsoDate) -> JsResult<i64> {
    let ymw = d.adjust(0, None, None)?;
    if ymw.sign() == 0 {
        return Ok(d.days);
    }
    let later = math::calendar_date_add(relative, &ymw, Overflow::Constrain)?;
    Ok(d.days + math::date_epoch_days(later) - math::date_epoch_days(relative))
}

fn compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let one = to_duration(heap, inv, arg(args, 0))?;
    let two = to_duration(heap, inv, arg(args, 1))?;
    let options = get_options_object(arg(args, 2))?;
    let relative = get_relative_to(heap, inv, options)?;
    if one == two {
        return Ok(JsValue::from_i32(0));
    }
    let largest1 = math::default_largest_unit(&one);
    let largest2 = math::default_largest_unit(&two);
    let d1 = math::to_internal(&one);
    let d2 = math::to_internal(&two);
    if let RelativeTo::Zoned(ns, tz) = relative
        && (largest1.is_date() || largest2.is_date())
    {
        let after1 = math::add_zoned_date_time(ns, &tz, &d1, Overflow::Constrain)?;
        let after2 = math::add_zoned_date_time(ns, &tz, &d2, Overflow::Constrain)?;
        return Ok(JsValue::from_i32(math::ordering_sign(after1.cmp(&after2))));
    }
    let (days1, days2) = if largest1.is_calendar() || largest2.is_calendar() {
        let RelativeTo::Plain(date) = relative else {
            return Err(JsError::range_error(
                "relativeTo is required to compare durations with calendar units",
            ));
        };
        (
            date_duration_days(&d1.date, date)?,
            date_duration_days(&d2.date, date)?,
        )
    } else {
        (one[3] as i64, two[3] as i64)
    };
    let t1 = math::check_time_duration(d1.time + i128::from(days1) * math::NS_PER_DAY)?;
    let t2 = math::check_time_duration(d2.time + i128::from(days2) * math::NS_PER_DAY)?;
    Ok(JsValue::from_i32(math::ordering_sign(t1.cmp(&t2))))
}

fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    let partial = to_partial_duration(heap, inv, arg(args, 0))?;
    let mut out = f;
    for i in 0..10 {
        if let Some(v) = partial[i] {
            out[i] = v;
        }
    }
    create_duration(heap, out)
}

fn negated(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    Ok(alloc_duration(heap, negate(&f)))
}

fn abs(heap: &mut Heap, _: &mut dyn JsInvoker, this: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    Ok(alloc_duration(heap, f.map(f64::abs)))
}

/// `AddDurations`.
fn add_durations(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    other: JsValue,
    negate_other: bool,
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    let mut other = to_duration(heap, inv, other)?;
    if negate_other {
        other = negate(&other);
    }
    let largest = math::default_largest_unit(&f).larger(math::default_largest_unit(&other));
    if largest.is_calendar() {
        return Err(JsError::range_error(
            "cannot add durations with calendar units without a reference date",
        ));
    }
    let d1 = math::to_internal_24h(&f);
    let d2 = math::to_internal_24h(&other);
    let time = math::check_time_duration(d1.time + d2.time)?;
    let fields = math::duration_from_internal(
        &InternalDuration::new(DateDuration::default(), time),
        largest,
    )?;
    Ok(alloc_duration(heap, fields))
}

fn add(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    add_durations(heap, inv, this, arg(args, 0), false)
}

fn subtract(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    add_durations(heap, inv, this, arg(args, 0), true)
}

/// Converts a string argument of `round`/`total` into an options object.
fn string_or_options(heap: &mut Heap, v: JsValue, key: &str) -> JsResult<Options> {
    if v.is_undefined() {
        return Err(JsError::type_error("options argument is required"));
    }
    if v.is_string() {
        let obj = heap.alloc_object_with_proto(None);
        let k = heap.intern(key);
        heap.set_object_prop(obj, k, v);
        return Ok(Some(JsValue::from_obj_id(obj)));
    }
    get_options_object(v)
}

/// The plain-date target of relative rounding of `f` from `date`.
fn plain_relative_target(
    f: &DurationFields,
    date: math::IsoDate,
) -> JsResult<(IsoDateTime, IsoDateTime)> {
    let internal = math::to_internal_24h(f);
    let (days, time) = math::add_time(Time::MIDNIGHT, internal.time);
    let date_duration = internal.date.adjust(days, None, None)?;
    let target = math::calendar_date_add(date, &date_duration, Overflow::Constrain)?;
    Ok((
        IsoDateTime::new(date, Time::MIDNIGHT),
        IsoDateTime::new(target, time),
    ))
}

fn round(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    let options = string_or_options(heap, arg(args, 0), "smallestUnit")?;
    let mut largest = get_unit_option(heap, inv, options, "largestUnit")?;
    let relative = get_relative_to(heap, inv, options)?;
    let increment = get_rounding_increment(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::HalfExpand)?;
    let smallest_opt = get_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(smallest_opt, UnitGroup::DateTime, &[])?;
    let smallest_present = smallest_opt != UnitOption::Unset;
    let smallest = match smallest_opt {
        UnitOption::Unit(u) => u,
        _ => Unit::Nanosecond,
    };
    let existing_largest = math::default_largest_unit(&f);
    let default_largest = existing_largest.larger(smallest);
    let largest_present = largest != UnitOption::Unset;
    if largest == UnitOption::Unset || largest == UnitOption::Auto {
        largest = UnitOption::Unit(default_largest);
    }
    if !smallest_present && !largest_present {
        return Err(JsError::range_error(
            "at least one of smallestUnit or largestUnit is required",
        ));
    }
    let UnitOption::Unit(mut largest) = largest else {
        unreachable!("largestUnit was resolved")
    };
    if largest.larger(smallest) != largest {
        return Err(JsError::range_error(
            "largestUnit is smaller than smallestUnit",
        ));
    }
    if let Some(max) = smallest.max_increment() {
        validate_rounding_increment(increment, max as i64, false)?;
    }
    if increment > 1 && largest != smallest && smallest.is_date() {
        return Err(JsError::range_error(
            "roundingIncrement must be 1 when rounding to a date unit",
        ));
    }
    let internal = match relative {
        RelativeTo::Zoned(ns, tz) => {
            let internal = math::to_internal(&f);
            let target = math::add_zoned_date_time(ns, &tz, &internal, Overflow::Constrain)?;
            let r = math::difference_zoned_date_time_with_rounding(
                ns, target, &tz, largest, increment, smallest, mode,
            )?;
            if largest.is_date() {
                largest = Unit::Hour;
            }
            r
        }
        RelativeTo::Plain(date) => {
            let (start, end) = plain_relative_target(&f, date)?;
            math::difference_plain_date_time_with_rounding(
                start, end, largest, increment, smallest, mode,
            )?
        }
        RelativeTo::None => {
            if existing_largest.is_calendar() || largest.is_calendar() {
                return Err(JsError::range_error(
                    "relativeTo is required to round durations with calendar units",
                ));
            }
            let internal = math::to_internal_24h(&f);
            if smallest == Unit::Day {
                let days = math::round_to_increment(
                    internal.time,
                    math::NS_PER_DAY * i128::from(increment),
                    mode,
                ) / math::NS_PER_DAY;
                let dd = DateDuration::new(0, 0, 0, days as i64)?;
                InternalDuration::new(dd, 0)
            } else {
                let time = math::round_time_duration(
                    internal.time,
                    i128::from(increment),
                    smallest,
                    mode,
                )?;
                InternalDuration::new(DateDuration::default(), time)
            }
        }
    };
    let fields = math::duration_from_internal(&internal, largest)?;
    Ok(alloc_duration(heap, fields))
}

fn total(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    let options = string_or_options(heap, arg(args, 0), "unit")?;
    let relative = get_relative_to(heap, inv, options)?;
    let unit = match get_unit_option(heap, inv, options, "unit")? {
        UnitOption::Unit(u) => u,
        UnitOption::Unset => return Err(JsError::range_error("unit is required")),
        UnitOption::Auto => return Err(JsError::range_error("invalid unit")),
    };
    let total = match relative {
        RelativeTo::Zoned(ns, tz) => {
            let internal = math::to_internal(&f);
            let target = math::add_zoned_date_time(ns, &tz, &internal, Overflow::Constrain)?;
            math::difference_zoned_date_time_with_total(ns, target, &tz, unit)?
        }
        RelativeTo::Plain(date) => {
            let (start, end) = plain_relative_target(&f, date)?;
            math::difference_plain_date_time_with_total(start, end, unit)?
        }
        RelativeTo::None => {
            if math::default_largest_unit(&f).is_calendar() || unit.is_calendar() {
                return Err(JsError::range_error(
                    "relativeTo is required to total durations with calendar units",
                ));
            }
            math::total_time_duration(math::to_internal_24h(&f).time, unit)
        }
    };
    Ok(JsValue::from_number(total))
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let digits = get_fractional_second_digits(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::Trunc)?;
    let smallest = get_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(smallest, UnitGroup::Time, &[])?;
    if matches!(smallest, UnitOption::Unit(Unit::Hour | Unit::Minute)) {
        return Err(JsError::range_error(
            "smallestUnit must be second or smaller",
        ));
    }
    let p = seconds_precision(smallest, digits);
    if p.unit == Unit::Nanosecond && p.increment == 1 {
        let s = math::duration_to_string(&f, p.precision);
        return Ok(string_value(heap, s));
    }
    let largest = math::default_largest_unit(&f);
    let internal = math::to_internal(&f);
    let time = math::round_time_duration(internal.time, i128::from(p.increment), p.unit, mode)?;
    let rounded = math::duration_from_internal(
        &InternalDuration::new(internal.date, time),
        largest.larger(Unit::Second),
    )?;
    let s = math::duration_to_string(&rounded, p.precision);
    Ok(string_value(heap, s))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let f = this_duration(heap, this)?;
    let s = math::duration_to_string(&f, Precision::Auto);
    Ok(string_value(heap, s))
}

fn to_locale_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    to_json(heap, inv, this, args)
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.Duration.compare() to compare Temporal.Duration values",
    ))
}
