//! Calendar Fields Records of the ISO 8601 calendar: reading them from
//! property bags (`PrepareCalendarFields`) and resolving them into dates.

use sje_value::JsValue;

use super::math::{self, IsoDate, IsoDateTime, Overflow, range_error};
use super::parse::{self, ParsedOffset};
use super::tz::TimeZone;
use super::{
    get_prop, to_integer_with_truncation, to_positive_integer_with_truncation, to_primitive_string,
    to_time_zone_identifier,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

/// A field of a Calendar Fields Record, ordered by its property key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Field {
    Day,
    Hour,
    Microsecond,
    Millisecond,
    Minute,
    Month,
    MonthCode,
    Nanosecond,
    Offset,
    Second,
    TimeZone,
    Year,
}

impl Field {
    fn property(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Hour => "hour",
            Self::Microsecond => "microsecond",
            Self::Millisecond => "millisecond",
            Self::Minute => "minute",
            Self::Month => "month",
            Self::MonthCode => "monthCode",
            Self::Nanosecond => "nanosecond",
            Self::Offset => "offset",
            Self::Second => "second",
            Self::TimeZone => "timeZone",
            Self::Year => "year",
        }
    }
}

/// A Calendar Fields Record; `None` is unset.
#[derive(Clone, Debug, Default)]
pub struct Fields {
    pub year: Option<f64>,
    pub month: Option<f64>,
    pub month_code: Option<(u32, bool)>,
    pub day: Option<f64>,
    /// Hour, minute, second, millisecond, microsecond, and nanosecond.
    pub time: [Option<f64>; 6],
    pub offset: Option<ParsedOffset>,
    pub time_zone: Option<TimeZone>,
}

impl Fields {
    /// The time fields, with unset fields as 0.
    pub fn time_values(&self) -> [f64; 6] {
        self.time.map(|v| v.unwrap_or(0.0))
    }
}

/// The `requiredFieldNames` argument of `PrepareCalendarFields`.
#[derive(Clone, Copy, Debug)]
pub enum Required<'a> {
    Partial,
    List(&'a [Field]),
}

fn time_index(f: Field) -> Option<usize> {
    Some(match f {
        Field::Hour => 0,
        Field::Minute => 1,
        Field::Second => 2,
        Field::Millisecond => 3,
        Field::Microsecond => 4,
        Field::Nanosecond => 5,
        _ => return None,
    })
}

/// `ParseMonthCode`.
pub fn parse_month_code_value(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<(u32, bool)> {
    let s = to_primitive_string(heap, inv, v)?;
    parse::parse_month_code(&s).ok_or_else(|| JsError::range_error("invalid monthCode"))
}

/// `PrepareCalendarFields` for the ISO 8601 calendar.
pub fn prepare_calendar_fields(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    obj: JsValue,
    names: &[Field],
    required: Required<'_>,
) -> JsResult<Fields> {
    let mut sorted = names.to_vec();
    sorted.sort();
    let mut out = Fields::default();
    let mut any = false;
    for field in sorted {
        let v = get_prop(heap, inv, obj, field.property())?;
        if v.is_undefined() {
            if let Required::List(list) = required {
                if list.contains(&field) {
                    return Err(JsError::type_error(format!(
                        "required property {} is missing",
                        field.property()
                    )));
                }
                if let Some(i) = time_index(field) {
                    out.time[i] = Some(0.0);
                }
            }
            continue;
        }
        any = true;
        match field {
            Field::Year => out.year = Some(to_integer_with_truncation(heap, inv, v)?),
            Field::Month => out.month = Some(to_positive_integer_with_truncation(heap, inv, v)?),
            Field::Day => out.day = Some(to_positive_integer_with_truncation(heap, inv, v)?),
            Field::MonthCode => out.month_code = Some(parse_month_code_value(heap, inv, v)?),
            Field::Offset => {
                let s = to_primitive_string(heap, inv, v)?;
                out.offset = Some(
                    parse::parse_utc_offset(&s)
                        .ok_or_else(|| JsError::range_error("invalid offset string"))?,
                );
            }
            Field::TimeZone => out.time_zone = Some(to_time_zone_identifier(heap, v)?),
            _ => {
                let i = time_index(field).expect("time field");
                out.time[i] = Some(to_integer_with_truncation(heap, inv, v)?);
            }
        }
    }
    if matches!(required, Required::Partial) && !any {
        return Err(JsError::type_error("object has no recognized properties"));
    }
    Ok(out)
}

/// The `type` argument of `CalendarResolveFields`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldsType {
    Date,
    YearMonth,
    MonthDay,
}

/// `CalendarResolveFields` for the ISO 8601 calendar.
pub fn resolve_fields(f: &mut Fields, ty: FieldsType) -> JsResult<()> {
    if ty != FieldsType::MonthDay && f.year.is_none() {
        return Err(JsError::type_error("year is required"));
    }
    if ty != FieldsType::YearMonth && f.day.is_none() {
        return Err(JsError::type_error("day is required"));
    }
    if f.month.is_none() && f.month_code.is_none() {
        return Err(JsError::type_error("month or monthCode is required"));
    }
    if let Some((number, leap)) = f.month_code {
        if leap || number > 12 {
            return range_error("invalid monthCode for the ISO 8601 calendar");
        }
        let number = f64::from(number);
        if f.month.is_some_and(|m| m != number) {
            return range_error("month and monthCode do not agree");
        }
        f.month = Some(number);
    }
    Ok(())
}

/// Converts a year field to an integer that is safe for date arithmetic, or
/// throws because any date in it is outside the supported range.
pub fn year_in_range(year: f64) -> JsResult<i64> {
    if year.abs() > 1e9 {
        return range_error("year outside of the supported range");
    }
    Ok(year as i64)
}

/// `CalendarDateFromFields`.
pub fn date_from_fields(f: &mut Fields, overflow: Overflow) -> JsResult<IsoDate> {
    resolve_fields(f, FieldsType::Date)?;
    let year = year_in_range(f.year.unwrap_or(0.0))?;
    let date =
        math::regulate_iso_date(year, f.month.unwrap_or(1.0), f.day.unwrap_or(1.0), overflow)?;
    if !math::date_within_limits(date) {
        return range_error("date outside of the supported range");
    }
    Ok(date)
}

/// `InterpretTemporalDateTimeFields`.
pub fn interpret_date_time_fields(f: &Fields, overflow: Overflow) -> JsResult<IsoDateTime> {
    let mut f = f.clone();
    let date = date_from_fields(&mut f, overflow)?;
    let time = math::regulate_time(f.time_values(), overflow)?;
    Ok(IsoDateTime::new(date, time))
}

/// `ISODateToFields`.
pub fn date_to_fields(date: IsoDate, ty: FieldsType) -> Fields {
    let mut f = Fields {
        month_code: Some((date.month as u32, false)),
        ..Fields::default()
    };
    if ty != FieldsType::YearMonth {
        f.day = Some(f64::from(date.day));
    }
    if ty != FieldsType::MonthDay {
        f.year = Some(date.year as f64);
    }
    f
}

/// Sets the time fields of `f` from `time`.
pub fn set_time_fields(f: &mut Fields, time: math::Time) {
    f.time = [
        time.hour,
        time.minute,
        time.second,
        time.millisecond,
        time.microsecond,
        time.nanosecond,
    ]
    .map(|v| Some(f64::from(v)));
}

/// `CalendarMergeFields` for the ISO 8601 calendar.
pub fn merge_fields(fields: &Fields, additional: &Fields) -> Fields {
    let mut merged = fields.clone();
    // A new month or month code overrides both of the existing ones.
    if additional.month.is_some() || additional.month_code.is_some() {
        merged.month = additional.month;
        merged.month_code = additional.month_code;
    }
    if additional.year.is_some() {
        merged.year = additional.year;
    }
    if additional.day.is_some() {
        merged.day = additional.day;
    }
    for i in 0..6 {
        if additional.time[i].is_some() {
            merged.time[i] = additional.time[i];
        }
    }
    if additional.offset.is_some() {
        merged.offset = additional.offset;
    }
    if additional.time_zone.is_some() {
        merged.time_zone = additional.time_zone;
    }
    merged
}

/// `CalendarYearMonthFromFields`.
pub fn year_month_from_fields(f: &mut Fields, overflow: Overflow) -> JsResult<IsoDate> {
    f.day = Some(1.0);
    resolve_fields(f, FieldsType::YearMonth)?;
    let year = year_in_range(f.year.unwrap_or(0.0))?;
    let date = math::regulate_iso_date(year, f.month.unwrap_or(1.0), 1.0, overflow)?;
    if !math::year_month_within_limits(date) {
        return range_error("year-month outside of the supported range");
    }
    Ok(date)
}

fn is_leap_year_f64(year: f64) -> bool {
    year % 4.0 == 0.0 && (year % 100.0 != 0.0 || year % 400.0 == 0.0)
}

/// `CalendarMonthDayFromFields`: the result is in the reference year 1972.
pub fn month_day_from_fields(f: &mut Fields, overflow: Overflow) -> JsResult<IsoDate> {
    resolve_fields(f, FieldsType::MonthDay)?;
    let month = f.month.unwrap_or(1.0);
    let day = f.day.unwrap_or(1.0);
    // The year only decides whether February has 29 days.
    let leap = f.year.is_none_or(is_leap_year_f64);
    let days_in = |m: i32| {
        if m == 2 {
            if leap { 29 } else { 28 }
        } else {
            math::days_in_month(1972, m)
        }
    };
    let (month, day) = match overflow {
        Overflow::Constrain => {
            let m = month.clamp(1.0, 12.0) as i32;
            (m, day.clamp(1.0, f64::from(days_in(m))) as i32)
        }
        Overflow::Reject => {
            if !(1.0..=12.0).contains(&month) {
                return range_error("month out of range");
            }
            let m = month as i32;
            if day < 1.0 || day > f64::from(days_in(m)) {
                return range_error("day out of range");
            }
            (m, day as i32)
        }
    };
    Ok(IsoDate::new(1972, month, day))
}
