//! `Temporal.PlainYearMonth`.

use sje_value::{JsValue, ObjId};

use super::fields::{self, Field as F, FieldsType, Required};
use super::getters::field_getters;
use super::math::{
    self, DateDuration, InternalDuration, IsoDate, IsoDateTime, Overflow, Time, Unit,
};
use super::parse::{self, Format};
use super::plain_date::calendar_argument;
use super::plain_time::is_partial_temporal_object;
use super::{
    Kind, ShowCalendar, Temporal, UnitGroup, alloc, arg, brand_error, canonicalize_calendar,
    duration, format_calendar_annotation, get_calendar_with_iso_default, get_difference_settings,
    get_options_object, get_overflow, get_show_calendar, install_constructor, string_value,
    to_integer_with_truncation,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) = install_constructor(
        heap,
        ns,
        Kind::PlainYearMonth,
        "PlainYearMonth",
        2,
        construct,
    );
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
            ("daysInYear", get_days_in_year),
            ("daysInMonth", get_days_in_month),
            ("monthsInYear", get_months_in_year),
            ("inLeapYear", get_in_leap_year),
        ],
    );
    super::define_methods(
        heap,
        proto,
        &[
            ("with", 1, with),
            ("add", 1, add),
            ("subtract", 1, subtract),
            ("until", 1, until),
            ("since", 1, since),
            ("equals", 1, equals),
            ("toString", 0, to_string),
            ("toLocaleString", 0, to_json),
            ("toJSON", 0, to_json),
            ("valueOf", 0, value_of),
            ("toPlainDate", 1, to_plain_date),
        ],
    );
}

field_getters!(
    Kind::PlainYearMonth,
    get_calendar_id => CalendarId,
    get_era => Era,
    get_era_year => EraYear,
    get_year => Year,
    get_month => Month,
    get_month_code => MonthCode,
    get_days_in_year => DaysInYear,
    get_days_in_month => DaysInMonth,
    get_months_in_year => MonthsInYear,
    get_in_leap_year => InLeapYear,
);

fn this_year_month(heap: &Heap, this: JsValue) -> JsResult<IsoDate> {
    match super::get(heap, this) {
        Some(Temporal::PlainYearMonth(d)) => Ok(*d),
        _ => brand_error("PlainYearMonth"),
    }
}

/// `CreateTemporalYearMonth` without a new target.
pub fn create_year_month(heap: &mut Heap, date: IsoDate) -> JsResult<JsValue> {
    if !math::year_month_within_limits(date) {
        return Err(JsError::range_error(
            "year-month outside of the supported range",
        ));
    }
    Ok(alloc(heap, Temporal::PlainYearMonth(date)))
}

fn construct(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let y = to_integer_with_truncation(heap, inv, arg(args, 0))?;
    let m = to_integer_with_truncation(heap, inv, arg(args, 1))?;
    calendar_argument(heap, arg(args, 2))?;
    let ref_day = arg(args, 3);
    let d = if ref_day.is_undefined() {
        1.0
    } else {
        to_integer_with_truncation(heap, inv, ref_day)?
    };
    let date = super::plain_date::valid_date(y, m, d)?;
    create_year_month(heap, date)
}

/// `ToTemporalYearMonth`, returning the ISO date with the reference day.
pub fn to_year_month(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
    options: JsValue,
) -> JsResult<IsoDate> {
    if item.is_object_like() {
        if let Some(Temporal::PlainYearMonth(d)) = super::get(heap, item) {
            let d = *d;
            let options = get_options_object(options)?;
            get_overflow(heap, inv, options)?;
            return Ok(d);
        }
        get_calendar_with_iso_default(heap, inv, item)?;
        let mut f = fields::prepare_calendar_fields(
            heap,
            inv,
            item,
            &[F::Year, F::Month, F::MonthCode],
            Required::List(&[]),
        )?;
        let options = get_options_object(options)?;
        let overflow = get_overflow(heap, inv, options)?;
        return fields::year_month_from_fields(&mut f, overflow);
    }
    let Some(s) = super::as_string(heap, item) else {
        return Err(JsError::type_error("year-month must be a string or object"));
    };
    let r = parse::parse_iso_date_time(&s, &[Format::YearMonth])?;
    canonicalize_calendar(r.calendar.as_deref().unwrap_or("iso8601"))?;
    let options = get_options_object(options)?;
    get_overflow(heap, inv, options)?;
    let date = IsoDate::new(r.year.unwrap_or(0), r.month, 1);
    if !math::year_month_within_limits(date) {
        return Err(JsError::range_error(
            "year-month outside of the supported range",
        ));
    }
    Ok(date)
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let d = to_year_month(heap, inv, arg(args, 0), arg(args, 1))?;
    Ok(alloc(heap, Temporal::PlainYearMonth(d)))
}

fn compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let one = to_year_month(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let two = to_year_month(heap, inv, arg(args, 1), JsValue::UNDEFINED)?;
    Ok(JsValue::from_i32(math::compare_date(one, two)))
}

fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_year_month(heap, this)?;
    let like = arg(args, 0);
    if !is_partial_temporal_object(heap, inv, like)? {
        return Err(JsError::type_error(
            "argument must be a partial year-month object",
        ));
    }
    let base = fields::date_to_fields(date, FieldsType::YearMonth);
    let partial = fields::prepare_calendar_fields(
        heap,
        inv,
        like,
        &[F::Year, F::Month, F::MonthCode],
        Required::Partial,
    )?;
    let mut merged = fields::merge_fields(&base, &partial);
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let result = fields::year_month_from_fields(&mut merged, overflow)?;
    Ok(alloc(heap, Temporal::PlainYearMonth(result)))
}

/// The first day of the month of a year-month, through
/// `CalendarDateFromFields`.
fn first_day(date: IsoDate) -> JsResult<IsoDate> {
    let mut f = fields::date_to_fields(date, FieldsType::YearMonth);
    f.day = Some(1.0);
    fields::date_from_fields(&mut f, Overflow::Constrain)
}

/// `AddDurationToYearMonth`.
fn add_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    negate: bool,
) -> JsResult<JsValue> {
    let date = this_year_month(heap, this)?;
    let mut d = duration::to_duration(heap, inv, arg(args, 0))?;
    if negate {
        d = duration::negate(&d);
    }
    let internal = math::to_internal(&d);
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let to_add = internal.date;
    if to_add.weeks != 0 || to_add.days != 0 || internal.time != 0 {
        return Err(JsError::range_error(
            "only years and months can be added to a year-month",
        ));
    }
    let start = first_day(date)?;
    let added = math::calendar_date_add(start, &to_add, overflow)?;
    let mut f = fields::date_to_fields(added, FieldsType::YearMonth);
    let result = fields::year_month_from_fields(&mut f, overflow)?;
    Ok(alloc(heap, Temporal::PlainYearMonth(result)))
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

/// `DifferenceTemporalPlainYearMonth`.
fn difference(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    since: bool,
) -> JsResult<JsValue> {
    let date = this_year_month(heap, this)?;
    let other = to_year_month(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let options = get_options_object(arg(args, 1))?;
    let s = get_difference_settings(
        heap,
        inv,
        options,
        since,
        UnitGroup::Date,
        &[Unit::Week, Unit::Day],
        Unit::Month,
        Unit::Year,
    )?;
    if date == other {
        return Ok(duration::alloc_duration(heap, [0.0; 10]));
    }
    let this_date = first_day(date)?;
    let other_date = first_day(other)?;
    let dd = math::calendar_date_until(this_date, other_date, s.largest);
    let years_months = DateDuration {
        weeks: 0,
        days: 0,
        ..dd
    };
    let mut d = InternalDuration::new(years_months, 0);
    if s.smallest != Unit::Month || s.increment != 1 {
        let start = IsoDateTime::new(this_date, Time::MIDNIGHT);
        let end = IsoDateTime::new(other_date, Time::MIDNIGHT);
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
    let date = this_year_month(heap, this)?;
    let other = to_year_month(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    Ok(JsValue::from_bool(date == other))
}

/// `TemporalYearMonthToString`.
fn year_month_to_string(date: IsoDate, show: ShowCalendar) -> String {
    let mut s = format!("{}-{:02}", math::pad_iso_year(date.year), date.month);
    if matches!(show, ShowCalendar::Always | ShowCalendar::Critical) {
        s.push_str(&format!("-{:02}", date.day));
    }
    s + format_calendar_annotation(show)
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_year_month(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let show = get_show_calendar(heap, inv, options)?;
    Ok(string_value(heap, year_month_to_string(date, show)))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_year_month(heap, this)?;
    Ok(string_value(
        heap,
        year_month_to_string(date, ShowCalendar::Auto),
    ))
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.PlainYearMonth.compare() to compare Temporal.PlainYearMonth values",
    ))
}

fn to_plain_date(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_year_month(heap, this)?;
    let item = arg(args, 0);
    if !item.is_object_like() {
        return Err(JsError::type_error("argument must be an object"));
    }
    let base = fields::date_to_fields(date, FieldsType::YearMonth);
    let input = fields::prepare_calendar_fields(heap, inv, item, &[F::Day], Required::List(&[]))?;
    let mut merged = fields::merge_fields(&base, &input);
    let result = fields::date_from_fields(&mut merged, Overflow::Constrain)?;
    Ok(alloc(heap, Temporal::PlainDate(result)))
}
