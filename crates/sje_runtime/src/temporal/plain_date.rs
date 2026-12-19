//! `Temporal.PlainDate`.

use sje_value::{JsValue, ObjId};

use super::fields::{self, Field as F, FieldsType, Required};
use super::getters::field_getters;
use super::math::{self, InternalDuration, IsoDate, IsoDateTime, Time, Unit};
use super::parse::{self, Format};
use super::plain_time::{is_partial_temporal_object, to_time_or_midnight};
use super::{
    Kind, Temporal, UnitGroup, alloc, arg, brand_error, canonicalize_calendar, duration,
    format_calendar_annotation, get_calendar_with_iso_default, get_difference_settings,
    get_options_object, get_overflow, get_show_calendar, install_constructor, string_value,
    to_calendar_identifier, to_integer_with_truncation,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) = install_constructor(heap, ns, Kind::PlainDate, "PlainDate", 3, construct);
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
            ("add", 1, add),
            ("subtract", 1, subtract),
            ("with", 1, with),
            ("withCalendar", 1, with_calendar),
            ("until", 1, until),
            ("since", 1, since),
            ("equals", 1, equals),
            ("toPlainYearMonth", 0, to_plain_year_month),
            ("toPlainMonthDay", 0, to_plain_month_day),
            ("toPlainDateTime", 0, to_plain_date_time),
            (
                "toZonedDateTime",
                1,
                super::zoned::plain_date_to_zoned_date_time,
            ),
            ("toString", 0, to_string),
            ("toLocaleString", 0, to_json),
            ("toJSON", 0, to_json),
            ("valueOf", 0, value_of),
        ],
    );
}

field_getters!(
    Kind::PlainDate,
    get_calendar_id => CalendarId,
    get_era => Era,
    get_era_year => EraYear,
    get_year => Year,
    get_month => Month,
    get_month_code => MonthCode,
    get_day => Day,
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

pub(super) fn this_date(heap: &Heap, this: JsValue) -> JsResult<IsoDate> {
    match super::get(heap, this) {
        Some(Temporal::PlainDate(d)) => Ok(*d),
        _ => brand_error("PlainDate"),
    }
}

/// `CreateTemporalDate` without a new target.
pub fn create_date(heap: &mut Heap, date: IsoDate) -> JsResult<JsValue> {
    if !math::date_within_limits(date) {
        return Err(JsError::range_error("date outside of the supported range"));
    }
    Ok(alloc(heap, Temporal::PlainDate(date)))
}

/// Reads the `calendar` constructor argument.
pub fn calendar_argument(heap: &Heap, v: JsValue) -> JsResult<()> {
    if v.is_undefined() {
        return Ok(());
    }
    let Some(s) = super::as_string(heap, v) else {
        return Err(JsError::type_error("calendar must be a string"));
    };
    canonicalize_calendar(&s)
}

/// Validates integral date components (`IsValidISODate`).
pub fn valid_date(y: f64, m: f64, d: f64) -> JsResult<IsoDate> {
    if [y, m, d].iter().any(|v| v.abs() > 1e9)
        || !math::is_valid_iso_date(y as i64, m as i64, d as i64)
    {
        return Err(JsError::range_error("invalid date"));
    }
    Ok(IsoDate::new(y as i64, m as i32, d as i32))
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
    calendar_argument(heap, arg(args, 3))?;
    let date = valid_date(y, m, d)?;
    create_date(heap, date)
}

/// `ToTemporalDate`, returning the ISO date.
pub fn to_date(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
    options: JsValue,
) -> JsResult<IsoDate> {
    if item.is_object_like() {
        let existing = match super::get(heap, item) {
            Some(Temporal::PlainDate(d)) => Some(*d),
            Some(Temporal::ZonedDateTime(ns, tz)) => Some(tz.date_time_for(*ns).date),
            Some(Temporal::PlainDateTime(dt)) => Some(dt.date),
            _ => None,
        };
        if let Some(d) = existing {
            let options = get_options_object(options)?;
            get_overflow(heap, inv, options)?;
            return Ok(d);
        }
        get_calendar_with_iso_default(heap, inv, item)?;
        let mut f = fields::prepare_calendar_fields(
            heap,
            inv,
            item,
            &[F::Year, F::Month, F::MonthCode, F::Day],
            Required::List(&[]),
        )?;
        let options = get_options_object(options)?;
        let overflow = get_overflow(heap, inv, options)?;
        return fields::date_from_fields(&mut f, overflow);
    }
    let Some(s) = super::as_string(heap, item) else {
        return Err(JsError::type_error("date must be a string or object"));
    };
    let r = parse::parse_iso_date_time(&s, &[Format::DateTime])?;
    canonicalize_calendar(r.calendar.as_deref().unwrap_or("iso8601"))?;
    let options = get_options_object(options)?;
    get_overflow(heap, inv, options)?;
    let date = IsoDate::new(r.year.unwrap_or(0), r.month, r.day);
    if !math::date_within_limits(date) {
        return Err(JsError::range_error("date outside of the supported range"));
    }
    Ok(date)
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let d = to_date(heap, inv, arg(args, 0), arg(args, 1))?;
    Ok(alloc(heap, Temporal::PlainDate(d)))
}

fn compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let one = to_date(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let two = to_date(heap, inv, arg(args, 1), JsValue::UNDEFINED)?;
    Ok(JsValue::from_i32(math::compare_date(one, two)))
}

/// `AddDurationToDate`.
fn add_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    negate: bool,
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let mut d = duration::to_duration(heap, inv, arg(args, 0))?;
    if negate {
        d = duration::negate(&d);
    }
    let dd = math::to_date_duration_without_time(&d);
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let result = math::calendar_date_add(date, &dd, overflow)?;
    Ok(alloc(heap, Temporal::PlainDate(result)))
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

fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let like = arg(args, 0);
    if !is_partial_temporal_object(heap, inv, like)? {
        return Err(JsError::type_error(
            "argument must be a partial date object",
        ));
    }
    let base = fields::date_to_fields(date, FieldsType::Date);
    let partial = fields::prepare_calendar_fields(
        heap,
        inv,
        like,
        &[F::Year, F::Month, F::MonthCode, F::Day],
        Required::Partial,
    )?;
    let mut merged = fields::merge_fields(&base, &partial);
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let result = fields::date_from_fields(&mut merged, overflow)?;
    Ok(alloc(heap, Temporal::PlainDate(result)))
}

fn with_calendar(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    to_calendar_identifier(heap, arg(args, 0))?;
    Ok(alloc(heap, Temporal::PlainDate(date)))
}

/// `DifferenceTemporalPlainDate`.
fn difference(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    since: bool,
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let other = to_date(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let options = get_options_object(arg(args, 1))?;
    let s = get_difference_settings(
        heap,
        inv,
        options,
        since,
        UnitGroup::Date,
        &[],
        Unit::Day,
        Unit::Day,
    )?;
    if date == other {
        return Ok(duration::alloc_duration(heap, [0.0; 10]));
    }
    let dd = math::calendar_date_until(date, other, s.largest);
    let mut d = InternalDuration::new(dd, 0);
    if s.smallest != Unit::Day || s.increment != 1 {
        let start = IsoDateTime::new(date, Time::MIDNIGHT);
        let end = IsoDateTime::new(other, Time::MIDNIGHT);
        d = math::round_relative_duration(
            d,
            math::utc_epoch_ns(start),
            math::utc_epoch_ns(end),
            start,
            None,
            s.largest,
            s.increment,
            s.smallest,
            s.mode,
        )?;
    }
    let mut fields = math::duration_from_internal(&d, Unit::Day)?;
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

fn equals(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let other = to_date(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    Ok(JsValue::from_bool(date == other))
}

fn to_plain_year_month(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let mut f = fields::date_to_fields(date, FieldsType::Date);
    let result = fields::year_month_from_fields(&mut f, math::Overflow::Constrain)?;
    Ok(alloc(heap, Temporal::PlainYearMonth(result)))
}

fn to_plain_month_day(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let mut f = fields::date_to_fields(date, FieldsType::Date);
    let result = fields::month_day_from_fields(&mut f, math::Overflow::Constrain)?;
    Ok(alloc(heap, Temporal::PlainMonthDay(result)))
}

fn to_plain_date_time(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let time = to_time_or_midnight(heap, inv, arg(args, 0))?;
    super::plain_date_time::create_date_time(heap, IsoDateTime::new(date, time))
}

/// `TemporalDateToString`.
pub fn date_to_string(date: IsoDate) -> String {
    format!(
        "{}-{:02}-{:02}",
        math::pad_iso_year(date.year),
        date.month,
        date.day
    )
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let show = get_show_calendar(heap, inv, options)?;
    let s = date_to_string(date) + format_calendar_annotation(show);
    Ok(string_value(heap, s))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_date(heap, this)?;
    Ok(string_value(heap, date_to_string(date)))
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.PlainDate.compare() to compare Temporal.PlainDate values",
    ))
}
