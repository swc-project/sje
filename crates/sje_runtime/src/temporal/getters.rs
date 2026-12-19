//! Calendar and clock field getters shared by the date and time types.

use sje_value::JsValue;

use super::math::{self, IsoDate, Time};
use super::{Kind, Temporal, brand_error, string_value};
use crate::error::JsResult;
use crate::heap::Heap;

/// A calendar or clock field of a Temporal object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    CalendarId,
    Era,
    EraYear,
    Year,
    Month,
    MonthCode,
    Day,
    DayOfWeek,
    DayOfYear,
    WeekOfYear,
    YearOfWeek,
    DaysInWeek,
    DaysInMonth,
    DaysInYear,
    MonthsInYear,
    InLeapYear,
    Hour,
    Minute,
    Second,
    Millisecond,
    Microsecond,
    Nanosecond,
}

fn type_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Duration => "Duration",
        Kind::Instant => "Instant",
        Kind::PlainDate => "PlainDate",
        Kind::PlainTime => "PlainTime",
        Kind::PlainDateTime => "PlainDateTime",
        Kind::PlainYearMonth => "PlainYearMonth",
        Kind::PlainMonthDay => "PlainMonthDay",
        Kind::ZonedDateTime => "ZonedDateTime",
    }
}

/// Returns the ISO date and time of `this` after checking that it is a
/// Temporal object of type `kind`.
pub fn this_date_time(heap: &Heap, this: JsValue, kind: Kind) -> JsResult<(IsoDate, Time)> {
    let Some(t) = super::get(heap, this).filter(|t| t.kind() == kind) else {
        return brand_error(type_name(kind));
    };
    Ok(match t {
        Temporal::PlainDate(d) | Temporal::PlainYearMonth(d) | Temporal::PlainMonthDay(d) => {
            (*d, Time::MIDNIGHT)
        }
        Temporal::PlainTime(t) => (IsoDate::new(1970, 1, 1), *t),
        Temporal::PlainDateTime(dt) => (dt.date, dt.time),
        Temporal::ZonedDateTime(ns, tz) => {
            let dt = tz.date_time_for(*ns);
            (dt.date, dt.time)
        }
        Temporal::Duration(_) | Temporal::Instant(_) => unreachable!("no calendar fields"),
    })
}

/// The month code of an ISO month (`CreateMonthCode`).
pub fn month_code(month: i32) -> String {
    format!("M{month:02}")
}

/// Reads `field` of the Temporal object `this` of type `kind`.
pub fn get_field(heap: &mut Heap, this: JsValue, kind: Kind, field: Field) -> JsResult<JsValue> {
    let (date, time) = this_date_time(heap, this, kind)?;
    let n = |v: i64| JsValue::from_number(v as f64);
    Ok(match field {
        Field::CalendarId => string_value(heap, "iso8601".to_owned()),
        Field::Era | Field::EraYear => JsValue::UNDEFINED,
        Field::Year => n(date.year),
        Field::Month => n(date.month.into()),
        Field::MonthCode => string_value(heap, month_code(date.month)),
        Field::Day => n(date.day.into()),
        Field::DayOfWeek => n(math::day_of_week(date).into()),
        Field::DayOfYear => n(math::day_of_year(date).into()),
        Field::WeekOfYear => n(math::week_of_year(date).0.into()),
        Field::YearOfWeek => n(math::week_of_year(date).1),
        Field::DaysInWeek => n(7),
        Field::DaysInMonth => n(math::days_in_month(date.year, date.month).into()),
        Field::DaysInYear => n(math::days_in_year(date.year).into()),
        Field::MonthsInYear => n(12),
        Field::InLeapYear => JsValue::from_bool(math::is_leap_year(date.year)),
        Field::Hour => n(time.hour.into()),
        Field::Minute => n(time.minute.into()),
        Field::Second => n(time.second.into()),
        Field::Millisecond => n(time.millisecond.into()),
        Field::Microsecond => n(time.microsecond.into()),
        Field::Nanosecond => n(time.nanosecond.into()),
    })
}

/// Defines one native getter function per `name => Field` pair for the
/// Temporal type `kind`.
macro_rules! field_getters {
    ($kind:expr, $( $fname:ident => $field:ident ),* $(,)?) => {
        $(
            fn $fname(
                heap: &mut $crate::heap::Heap,
                _: &mut dyn $crate::heap::JsInvoker,
                this: sje_value::JsValue,
                _: &[sje_value::JsValue],
            ) -> $crate::error::JsResult<sje_value::JsValue> {
                $crate::temporal::getters::get_field(
                    heap,
                    this,
                    $kind,
                    $crate::temporal::getters::Field::$field,
                )
            }
        )*
    };
}

pub(crate) use field_getters;
