//! `Temporal.PlainDateTime`.

use sje_value::{JsValue, ObjId};

use super::fields::{self, Field as F, FieldsType, Required};
use super::getters::field_getters;
use super::math::{self, IsoDate, IsoDateTime, Overflow, Precision, RoundingMode, Time, Unit};
use super::parse::{self, Format};
use super::plain_date::{calendar_argument, valid_date};
use super::plain_time::{is_partial_temporal_object, to_time_or_midnight};
use super::{
    Kind, Temporal, UnitGroup, UnitOption, alloc, arg, brand_error, canonicalize_calendar,
    duration, format_calendar_annotation, get_calendar_with_iso_default, get_difference_settings,
    get_fractional_second_digits, get_options_object, get_overflow, get_required_unit_option,
    get_rounding_increment, get_rounding_mode, get_show_calendar, get_unit_option,
    install_constructor, seconds_precision, string_or_options, string_value,
    to_calendar_identifier, to_integer_with_truncation, validate_rounding_increment, validate_unit,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) =
        install_constructor(heap, ns, Kind::PlainDateTime, "PlainDateTime", 3, construct);
    super::define_methods(heap, ctor, &[("from", 1, from), ("compare", 2, compare)]);
    super::define_getters(
        heap,
        proto,
        &[
            ("calendarId", get_calendar_id),
            ("era", get_era),
            ("eraYear", get_era_year),
            ("year", get_year),
            ("month", get_month),
            ("monthCode", get_month_code),
            ("day", get_day),
            ("hour", get_hour),
            ("minute", get_minute),
            ("second", get_second),
            ("millisecond", get_millisecond),
            ("microsecond", get_microsecond),
            ("nanosecond", get_nanosecond),
            ("dayOfWeek", get_day_of_week),
            ("dayOfYear", get_day_of_year),
            ("weekOfYear", get_week_of_year),
            ("yearOfWeek", get_year_of_week),
            ("daysInWeek", get_days_in_week),
            ("daysInMonth", get_days_in_month),
            ("daysInYear", get_days_in_year),
            ("monthsInYear", get_months_in_year),
            ("inLeapYear", get_in_leap_year),
        ],
    );
    super::define_methods(
        heap,
        proto,
        &[
            ("with", 1, with),
            ("withPlainTime", 0, with_plain_time),
            ("withCalendar", 1, with_calendar),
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
                "toZonedDateTime",
                1,
                super::zoned::plain_date_time_to_zoned_date_time,
            ),
            ("toPlainDate", 0, to_plain_date),
            ("toPlainTime", 0, to_plain_time),
        ],
    );
}

field_getters!(
    Kind::PlainDateTime,
    get_calendar_id => CalendarId,
    get_era => Era,
    get_era_year => EraYear,
    get_year => Year,
    get_month => Month,
    get_month_code => MonthCode,
    get_day => Day,
    get_hour => Hour,
    get_minute => Minute,
    get_second => Second,
    get_millisecond => Millisecond,
    get_microsecond => Microsecond,
    get_nanosecond => Nanosecond,
    get_day_of_week => DayOfWeek,
    get_day_of_year => DayOfYear,
    get_week_of_year => WeekOfYear,
    get_year_of_week => YearOfWeek,
    get_days_in_week => DaysInWeek,
    get_days_in_month => DaysInMonth,
    get_days_in_year => DaysInYear,
    get_months_in_year => MonthsInYear,
    get_in_leap_year => InLeapYear,
);

pub(super) fn this_date_time(heap: &Heap, this: JsValue) -> JsResult<IsoDateTime> {
    match super::get(heap, this) {
        Some(Temporal::PlainDateTime(dt)) => Ok(*dt),
        _ => brand_error("PlainDateTime"),
    }
}

/// `CreateTemporalDateTime` without a new target.
pub fn create_date_time(heap: &mut Heap, dt: IsoDateTime) -> JsResult<JsValue> {
    if !math::date_time_within_limits(dt) {
        return Err(JsError::range_error(
            "date-time outside of the supported range",
        ));
    }
    Ok(alloc(heap, Temporal::PlainDateTime(dt)))
}

fn construct(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let y = to_integer_with_truncation(heap, inv, arg(args, 0))?;
    let m = to_integer_with_truncation(heap, inv, arg(args, 1))?;
    let d = to_integer_with_truncation(heap, inv, arg(args, 2))?;
    let mut time = [0.0; 6];
    for (i, v) in time.iter_mut().enumerate() {
        let a = arg(args, 3 + i);
        if !a.is_undefined() {
            *v = to_integer_with_truncation(heap, inv, a)?;
        }
    }
    calendar_argument(heap, arg(args, 9))?;
    let date = valid_date(y, m, d)?;
    let time = math::regulate_time(time, Overflow::Reject)?;
    create_date_time(heap, IsoDateTime::new(date, time))
}

/// `ToTemporalDateTime`, returning the ISO date-time.
pub fn to_date_time(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
    options: JsValue,
) -> JsResult<IsoDateTime> {
    if item.is_object_like() {
        let existing = match super::get(heap, item) {
            Some(Temporal::PlainDateTime(dt)) => Some(*dt),
            Some(Temporal::ZonedDateTime(ns, tz)) => Some(tz.date_time_for(*ns)),
            Some(Temporal::PlainDate(d)) => Some(IsoDateTime::new(*d, Time::MIDNIGHT)),
            _ => None,
        };
        if let Some(dt) = existing {
            let options = get_options_object(options)?;
            get_overflow(heap, inv, options)?;
            if !math::date_time_within_limits(dt) {
                return Err(JsError::range_error(
                    "date-time outside of the supported range",
                ));
            }
            return Ok(dt);
        }
        get_calendar_with_iso_default(heap, inv, item)?;
        let f = fields::prepare_calendar_fields(
            heap,
            inv,
            item,
            &[
                F::Year,
                F::Month,
                F::MonthCode,
                F::Day,
                F::Hour,
                F::Minute,
                F::Second,
                F::Millisecond,
                F::Microsecond,
                F::Nanosecond,
            ],
            Required::List(&[]),
        )?;
        let options = get_options_object(options)?;
        let overflow = get_overflow(heap, inv, options)?;
        let dt = fields::interpret_date_time_fields(&f, overflow)?;
        if !math::date_time_within_limits(dt) {
            return Err(JsError::range_error(
                "date-time outside of the supported range",
            ));
        }
        return Ok(dt);
    }
    let Some(s) = super::as_string(heap, item) else {
        return Err(JsError::type_error("date-time must be a string or object"));
    };
    let r = parse::parse_iso_date_time(&s, &[Format::DateTime])?;
    canonicalize_calendar(r.calendar.as_deref().unwrap_or("iso8601"))?;
    let options = get_options_object(options)?;
    get_overflow(heap, inv, options)?;
    let dt = IsoDateTime::new(
        IsoDate::new(r.year.unwrap_or(0), r.month, r.day),
        r.time.unwrap_or_default(),
    );
    if !math::date_time_within_limits(dt) {
        return Err(JsError::range_error(
            "date-time outside of the supported range",
        ));
    }
    Ok(dt)
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = to_date_time(heap, inv, arg(args, 0), arg(args, 1))?;
    Ok(alloc(heap, Temporal::PlainDateTime(dt)))
}

fn compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let one = to_date_time(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let two = to_date_time(heap, inv, arg(args, 1), JsValue::UNDEFINED)?;
    Ok(JsValue::from_i32(math::compare_date_time(one, two)))
}

fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let like = arg(args, 0);
    if !is_partial_temporal_object(heap, inv, like)? {
        return Err(JsError::type_error(
            "argument must be a partial date-time object",
        ));
    }
    let mut base = fields::date_to_fields(dt.date, FieldsType::Date);
    fields::set_time_fields(&mut base, dt.time);
    let partial = fields::prepare_calendar_fields(
        heap,
        inv,
        like,
        &[
            F::Year,
            F::Month,
            F::MonthCode,
            F::Day,
            F::Hour,
            F::Minute,
            F::Second,
            F::Millisecond,
            F::Microsecond,
            F::Nanosecond,
        ],
        Required::Partial,
    )?;
    let merged = fields::merge_fields(&base, &partial);
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let result = fields::interpret_date_time_fields(&merged, overflow)?;
    create_date_time(heap, result)
}

fn with_plain_time(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let time = to_time_or_midnight(heap, inv, arg(args, 0))?;
    create_date_time(heap, IsoDateTime::new(dt.date, time))
}

fn with_calendar(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    to_calendar_identifier(heap, arg(args, 0))?;
    Ok(alloc(heap, Temporal::PlainDateTime(dt)))
}

/// `AddDurationToDateTime`.
fn add_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    negate: bool,
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let mut d = duration::to_duration(heap, inv, arg(args, 0))?;
    if negate {
        d = duration::negate(&d);
    }
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let internal = math::to_internal_24h(&d);
    let (days, time) = math::add_time(dt.time, internal.time);
    let dd = internal.date.adjust(days, None, None)?;
    let date = math::calendar_date_add(dt.date, &dd, overflow)?;
    create_date_time(heap, IsoDateTime::new(date, time))
}

fn add(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    add_duration(heap, inv, this, args, false)
}

fn subtract(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    add_duration(heap, inv, this, args, true)
}

/// `DifferenceTemporalPlainDateTime`.
fn difference(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    since: bool,
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let other = to_date_time(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let options = get_options_object(arg(args, 1))?;
    let s = get_difference_settings(
        heap,
        inv,
        options,
        since,
        UnitGroup::DateTime,
        &[],
        Unit::Nanosecond,
        Unit::Day,
    )?;
    if dt == other {
        return Ok(duration::alloc_duration(heap, [0.0; 10]));
    }
    let d = math::difference_plain_date_time_with_rounding(
        dt,
        other,
        s.largest,
        s.increment,
        s.smallest,
        s.mode,
    )?;
    let mut fields = math::duration_from_internal(&d, s.largest)?;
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

/// Reads the options of a `round` method whose smallest unit can be a day,
/// returning `(increment, unit, rounding mode)`.
pub fn day_or_time_rounding_options(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    round_to: JsValue,
) -> JsResult<(i64, Unit, RoundingMode)> {
    let options = string_or_options(heap, round_to, "smallestUnit")?;
    let increment = get_rounding_increment(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::HalfExpand)?;
    let smallest = get_required_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(smallest, UnitGroup::Time, &[UnitOption::Unit(Unit::Day)])?;
    let UnitOption::Unit(unit) = smallest else {
        return Err(JsError::range_error("invalid smallestUnit"));
    };
    if unit == Unit::Day {
        validate_rounding_increment(increment, 1, true)?;
    } else {
        let max = unit.max_increment().unwrap_or(1) as i64;
        validate_rounding_increment(increment, max, false)?;
    }
    Ok((increment, unit, mode))
}

fn round(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let (increment, unit, mode) = day_or_time_rounding_options(heap, inv, arg(args, 0))?;
    if unit == Unit::Nanosecond && increment == 1 {
        return Ok(alloc(heap, Temporal::PlainDateTime(dt)));
    }
    let result = math::round_date_time(dt, i128::from(increment), unit, mode);
    create_date_time(heap, result)
}

fn equals(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let other = to_date_time(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    Ok(JsValue::from_bool(dt == other))
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let show = get_show_calendar(heap, inv, options)?;
    let digits = get_fractional_second_digits(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::Trunc)?;
    let smallest = get_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(smallest, UnitGroup::Time, &[])?;
    if smallest == UnitOption::Unit(Unit::Hour) {
        return Err(JsError::range_error("smallestUnit must not be hour"));
    }
    let p = seconds_precision(smallest, digits);
    let result = math::round_date_time(dt, i128::from(p.increment), p.unit, mode);
    if !math::date_time_within_limits(result) {
        return Err(JsError::range_error(
            "date-time outside of the supported range",
        ));
    }
    let s = math::date_time_to_string(result, p.precision) + format_calendar_annotation(show);
    Ok(string_value(heap, s))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    let s = math::date_time_to_string(dt, Precision::Auto);
    Ok(string_value(heap, s))
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.PlainDateTime.compare() to compare Temporal.PlainDateTime values",
    ))
}

fn to_plain_date(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    Ok(alloc(heap, Temporal::PlainDate(dt.date)))
}

fn to_plain_time(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let dt = this_date_time(heap, this)?;
    Ok(alloc(heap, Temporal::PlainTime(dt.time)))
}
