//! `Temporal.PlainMonthDay`.

use sje_value::{JsValue, ObjId};

use super::fields::{self, Field as F, FieldsType, Required};
use super::getters::field_getters;
use super::math::{self, IsoDate, Overflow};
use super::parse::{self, Format};
use super::plain_date::calendar_argument;
use super::plain_time::is_partial_temporal_object;
use super::{
    Kind, ShowCalendar, Temporal, alloc, arg, brand_error, canonicalize_calendar,
    format_calendar_annotation, get_calendar_with_iso_default, get_options_object, get_overflow,
    get_show_calendar, install_constructor, string_value, to_integer_with_truncation,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) =
        install_constructor(heap, ns, Kind::PlainMonthDay, "PlainMonthDay", 2, construct);
    super::define_methods(heap, ctor, &[("from", 1, from)]);
    super::define_getters(
        heap,
        proto,
        &[
            ("calendarId", get_calendar_id),
            ("monthCode", get_month_code),
            ("day", get_day),
        ],
    );
    super::define_methods(
        heap,
        proto,
        &[
            ("with", 1, with),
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
    Kind::PlainMonthDay,
    get_calendar_id => CalendarId,
    get_month_code => MonthCode,
    get_day => Day,
);

fn this_month_day(heap: &Heap, this: JsValue) -> JsResult<IsoDate> {
    match super::get(heap, this) {
        Some(Temporal::PlainMonthDay(d)) => Ok(*d),
        _ => brand_error("PlainMonthDay"),
    }
}

fn construct(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let m = to_integer_with_truncation(heap, inv, arg(args, 0))?;
    let d = to_integer_with_truncation(heap, inv, arg(args, 1))?;
    calendar_argument(heap, arg(args, 2))?;
    let ref_year = arg(args, 3);
    let y = if ref_year.is_undefined() {
        1972.0
    } else {
        to_integer_with_truncation(heap, inv, ref_year)?
    };
    let date = super::plain_date::valid_date(y, m, d)?;
    if !math::date_within_limits(date) {
        return Err(JsError::range_error("date outside of the supported range"));
    }
    Ok(alloc(heap, Temporal::PlainMonthDay(date)))
}

/// `ToTemporalMonthDay`, returning the ISO date with the reference year.
pub fn to_month_day(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
    options: JsValue,
) -> JsResult<IsoDate> {
    if item.is_object_like() {
        if let Some(Temporal::PlainMonthDay(d)) = super::get(heap, item) {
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
            &[F::Year, F::Month, F::MonthCode, F::Day],
            Required::List(&[]),
        )?;
        let options = get_options_object(options)?;
        let overflow = get_overflow(heap, inv, options)?;
        return fields::month_day_from_fields(&mut f, overflow);
    }
    let Some(s) = super::as_string(heap, item) else {
        return Err(JsError::type_error("month-day must be a string or object"));
    };
    let r = parse::parse_iso_date_time(&s, &[Format::MonthDay])?;
    canonicalize_calendar(r.calendar.as_deref().unwrap_or("iso8601"))?;
    let options = get_options_object(options)?;
    get_overflow(heap, inv, options)?;
    Ok(IsoDate::new(1972, r.month, r.day))
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let d = to_month_day(heap, inv, arg(args, 0), arg(args, 1))?;
    Ok(alloc(heap, Temporal::PlainMonthDay(d)))
}

fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_month_day(heap, this)?;
    let like = arg(args, 0);
    if !is_partial_temporal_object(heap, inv, like)? {
        return Err(JsError::type_error(
            "argument must be a partial month-day object",
        ));
    }
    let base = fields::date_to_fields(date, FieldsType::MonthDay);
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
    let result = fields::month_day_from_fields(&mut merged, overflow)?;
    Ok(alloc(heap, Temporal::PlainMonthDay(result)))
}

fn equals(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_month_day(heap, this)?;
    let other = to_month_day(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    Ok(JsValue::from_bool(date == other))
}

/// `TemporalMonthDayToString`.
fn month_day_to_string(date: IsoDate, show: ShowCalendar) -> String {
    let mut s = format!("{:02}-{:02}", date.month, date.day);
    if matches!(show, ShowCalendar::Always | ShowCalendar::Critical) {
        s = format!("{}-{s}", math::pad_iso_year(date.year));
    }
    s + format_calendar_annotation(show)
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_month_day(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let show = get_show_calendar(heap, inv, options)?;
    Ok(string_value(heap, month_day_to_string(date, show)))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_month_day(heap, this)?;
    Ok(string_value(
        heap,
        month_day_to_string(date, ShowCalendar::Auto),
    ))
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.PlainMonthDay.prototype.equals() to compare Temporal.PlainMonthDay values",
    ))
}

fn to_plain_date(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = this_month_day(heap, this)?;
    let item = arg(args, 0);
    if !item.is_object_like() {
        return Err(JsError::type_error("argument must be an object"));
    }
    let base = fields::date_to_fields(date, FieldsType::MonthDay);
    let input = fields::prepare_calendar_fields(heap, inv, item, &[F::Year], Required::List(&[]))?;
    let mut merged = fields::merge_fields(&base, &input);
    let result = fields::date_from_fields(&mut merged, Overflow::Constrain)?;
    Ok(alloc(heap, Temporal::PlainDate(result)))
}
