//! `Temporal.ZonedDateTime`.

use sje_value::{JsValue, ObjId};

use super::fields::{self, Field as F, FieldsType, Required};
use super::getters::field_getters;
use super::instant::{bigint_value, to_epoch_ns};
use super::math::{self, IsoDate, IsoDateTime, Precision, RoundingMode, Time, Unit};
use super::parse::{self, Format, ParsedOffset};
use super::plain_date::calendar_argument;
use super::plain_date_time::day_or_time_rounding_options;
use super::plain_time::{is_partial_temporal_object, to_time};
use super::tz::{self, TimeZone};
use super::{
    Kind, OffsetBehaviour, OffsetOption, ShowCalendar, Temporal, UnitGroup, UnitOption, alloc, arg,
    brand_error, canonicalize_calendar, duration, format_calendar_annotation,
    get_calendar_with_iso_default, get_difference_settings, get_disambiguation,
    get_fractional_second_digits, get_offset_option, get_options_object, get_overflow,
    get_rounding_mode, get_show_calendar, get_string_option, get_unit_option, install_constructor,
    interpret_iso_date_time_offset, seconds_precision, string_value, to_calendar_identifier,
    to_time_zone_identifier, validate_unit,
};
use crate::error::{JsError, JsResult};
use crate::heap::{Heap, JsInvoker};

pub(super) fn install(heap: &mut Heap, ns: ObjId) {
    let (ctor, proto) =
        install_constructor(heap, ns, Kind::ZonedDateTime, "ZonedDateTime", 2, construct);
    super::define_methods(heap, ctor, &[("from", 1, from), ("compare", 2, compare)]);
    super::define_getters(
        heap,
        proto,
        &[
            ("calendarId", get_calendar_id),
            ("timeZoneId", get_time_zone_id),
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
            ("epochMilliseconds", get_epoch_milliseconds),
            ("epochNanoseconds", get_epoch_nanoseconds),
            ("dayOfWeek", get_day_of_week),
            ("dayOfYear", get_day_of_year),
            ("weekOfYear", get_week_of_year),
            ("yearOfWeek", get_year_of_week),
            ("hoursInDay", get_hours_in_day),
            ("daysInWeek", get_days_in_week),
            ("daysInMonth", get_days_in_month),
            ("daysInYear", get_days_in_year),
            ("monthsInYear", get_months_in_year),
            ("inLeapYear", get_in_leap_year),
            ("offsetNanoseconds", get_offset_nanoseconds),
            ("offset", get_offset),
        ],
    );
    super::define_methods(
        heap,
        proto,
        &[
            ("with", 1, with),
            ("withPlainTime", 0, with_plain_time),
            ("withTimeZone", 1, with_time_zone),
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
            ("startOfDay", 0, start_of_day),
            ("getTimeZoneTransition", 1, get_time_zone_transition),
            ("toInstant", 0, to_instant),
            ("toPlainDate", 0, to_plain_date),
            ("toPlainTime", 0, to_plain_time),
            ("toPlainDateTime", 0, to_plain_date_time),
        ],
    );
}

field_getters!(
    Kind::ZonedDateTime,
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

fn this_zoned(heap: &Heap, this: JsValue) -> JsResult<(i128, TimeZone)> {
    match super::get(heap, this) {
        Some(Temporal::ZonedDateTime(ns, tz)) => Ok((*ns, *tz)),
        _ => brand_error("ZonedDateTime"),
    }
}

fn zoned(heap: &mut Heap, ns: i128, tz: TimeZone) -> JsValue {
    alloc(heap, Temporal::ZonedDateTime(ns, tz))
}

fn construct(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ns = to_epoch_ns(heap, inv, arg(args, 0))?;
    let Some(id) = super::as_string(heap, arg(args, 1)) else {
        return Err(JsError::type_error("time zone must be a string"));
    };
    let tz = TimeZone::from_identifier(&id)?;
    calendar_argument(heap, arg(args, 2))?;
    Ok(zoned(heap, ns, tz))
}

/// `GetStartOfDay`.
fn start_of_day_ns(tz: &TimeZone, date: IsoDate) -> JsResult<i128> {
    tz.epoch_ns_for(IsoDateTime::new(date, Time::MIDNIGHT))
}

/// `ToTemporalZonedDateTime`, returning epoch nanoseconds and time zone.
pub fn to_zoned(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
    options: JsValue,
) -> JsResult<(i128, TimeZone)> {
    let mut behaviour = OffsetBehaviour::Option;
    let mut match_minutes = false;
    let (date, time, tz, offset, offset_option);
    if item.is_object_like() {
        if let Some(Temporal::ZonedDateTime(ns, tz)) = super::get(heap, item) {
            let (ns, tz) = (*ns, *tz);
            let options = get_options_object(options)?;
            get_disambiguation(heap, inv, options)?;
            get_offset_option(heap, inv, options, OffsetOption::Reject)?;
            get_overflow(heap, inv, options)?;
            return Ok((ns, tz));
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
                F::Offset,
                F::TimeZone,
            ],
            Required::List(&[F::TimeZone]),
        )?;
        tz = f.time_zone.expect("timeZone is required");
        offset = f.offset;
        let options = get_options_object(options)?;
        get_disambiguation(heap, inv, options)?;
        offset_option = get_offset_option(heap, inv, options, OffsetOption::Reject)?;
        let overflow = get_overflow(heap, inv, options)?;
        let dt = fields::interpret_date_time_fields(&f, overflow)?;
        date = dt.date;
        time = Some(dt.time);
    } else {
        let Some(s) = super::as_string(heap, item) else {
            return Err(JsError::type_error(
                "zoned date-time must be a string or object",
            ));
        };
        let r = parse::parse_iso_date_time(&s, &[Format::ZonedDateTime])?;
        let annotation = r.tz_annotation.as_deref().unwrap_or_default();
        tz = TimeZone::from_identifier(annotation)?;
        offset = r.offset;
        if r.z {
            behaviour = OffsetBehaviour::Exact;
        }
        canonicalize_calendar(r.calendar.as_deref().unwrap_or("iso8601"))?;
        match_minutes = !r.offset.is_some_and(|o| o.has_seconds);
        let options = get_options_object(options)?;
        get_disambiguation(heap, inv, options)?;
        offset_option = get_offset_option(heap, inv, options, OffsetOption::Reject)?;
        get_overflow(heap, inv, options)?;
        date = IsoDate::new(r.year.unwrap_or(0), r.month, r.day);
        time = r.time;
    }
    if behaviour != OffsetBehaviour::Exact && offset.is_none() {
        behaviour = OffsetBehaviour::Wall;
    }
    let offset_ns = if behaviour == OffsetBehaviour::Option {
        offset.map_or(0, |o| i128::from(o.ns))
    } else {
        0
    };
    let ns = interpret_iso_date_time_offset(
        date,
        time,
        behaviour,
        offset_ns,
        &tz,
        offset_option,
        match_minutes,
    )?;
    Ok((ns, tz))
}

fn from(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = to_zoned(heap, inv, arg(args, 0), arg(args, 1))?;
    Ok(zoned(heap, ns, tz))
}

fn compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (one, _) = to_zoned(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let (two, _) = to_zoned(heap, inv, arg(args, 1), JsValue::UNDEFINED)?;
    Ok(JsValue::from_i32(math::ordering_sign(one.cmp(&two))))
}

fn get_time_zone_id(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, tz) = this_zoned(heap, this)?;
    Ok(string_value(heap, tz.id()))
}

fn get_epoch_milliseconds(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, _) = this_zoned(heap, this)?;
    Ok(JsValue::from_number(ns.div_euclid(1_000_000) as f64))
}

fn get_epoch_nanoseconds(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, _) = this_zoned(heap, this)?;
    Ok(bigint_value(heap, ns))
}

fn get_hours_in_day(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let today = tz.date_time_for(ns).date;
    let tomorrow = math::add_days_to_date(today, 1);
    let today_ns = start_of_day_ns(&tz, today)?;
    let tomorrow_ns = start_of_day_ns(&tz, tomorrow)?;
    Ok(JsValue::from_number(math::total_time_duration(
        tomorrow_ns - today_ns,
        Unit::Hour,
    )))
}

fn get_offset_nanoseconds(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    Ok(JsValue::from_number(tz.offset_ns(ns) as f64))
}

fn get_offset(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    Ok(string_value(heap, tz::format_offset_ns(tz.offset_ns(ns))))
}

fn with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let like = arg(args, 0);
    if !is_partial_temporal_object(heap, inv, like)? {
        return Err(JsError::type_error(
            "argument must be a partial zoned date-time object",
        ));
    }
    let offset_ns = tz.offset_ns(ns);
    let dt = tz.date_time_for(ns);
    let mut base = fields::date_to_fields(dt.date, FieldsType::Date);
    fields::set_time_fields(&mut base, dt.time);
    base.offset = Some(ParsedOffset {
        ns: offset_ns as i64,
        has_seconds: false,
    });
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
            F::Offset,
        ],
        Required::Partial,
    )?;
    let merged = fields::merge_fields(&base, &partial);
    let options = get_options_object(arg(args, 1))?;
    get_disambiguation(heap, inv, options)?;
    let offset_option = get_offset_option(heap, inv, options, OffsetOption::Prefer)?;
    let overflow = get_overflow(heap, inv, options)?;
    let result = fields::interpret_date_time_fields(&merged, overflow)?;
    let new_offset = merged.offset.map_or(0, |o| i128::from(o.ns));
    let epoch = interpret_iso_date_time_offset(
        result.date,
        Some(result.time),
        OffsetBehaviour::Option,
        new_offset,
        &tz,
        offset_option,
        false,
    )?;
    Ok(zoned(heap, epoch, tz))
}

fn with_plain_time(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let dt = tz.date_time_for(ns);
    let like = arg(args, 0);
    let epoch = if like.is_undefined() {
        start_of_day_ns(&tz, dt.date)?
    } else {
        let time = to_time(heap, inv, like, JsValue::UNDEFINED)?;
        tz.epoch_ns_for(IsoDateTime::new(dt.date, time))?
    };
    Ok(zoned(heap, epoch, tz))
}

fn with_time_zone(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, _) = this_zoned(heap, this)?;
    let tz = to_time_zone_identifier(heap, arg(args, 0))?;
    Ok(zoned(heap, ns, tz))
}

fn with_calendar(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    to_calendar_identifier(heap, arg(args, 0))?;
    Ok(zoned(heap, ns, tz))
}

/// `AddDurationToZonedDateTime`.
fn add_duration(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    negate: bool,
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let mut d = duration::to_duration(heap, inv, arg(args, 0))?;
    if negate {
        d = duration::negate(&d);
    }
    let options = get_options_object(arg(args, 1))?;
    let overflow = get_overflow(heap, inv, options)?;
    let result = math::add_zoned_date_time(ns, &tz, &math::to_internal(&d), overflow)?;
    Ok(zoned(heap, result, tz))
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

/// `DifferenceTemporalZonedDateTime`.
fn difference(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    since: bool,
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let (other, other_tz) = to_zoned(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    let options = get_options_object(arg(args, 1))?;
    let s = get_difference_settings(
        heap,
        inv,
        options,
        since,
        UnitGroup::DateTime,
        &[],
        Unit::Nanosecond,
        Unit::Hour,
    )?;
    let (internal, largest) = if !s.largest.is_date() {
        (
            math::difference_instant(ns, other, s.increment, s.smallest, s.mode),
            s.largest,
        )
    } else {
        if !tz.equals(&other_tz) {
            return Err(JsError::range_error(
                "date units require both zoned date-times to have the same time zone",
            ));
        }
        if ns == other {
            return Ok(duration::alloc_duration(heap, [0.0; 10]));
        }
        let d = math::difference_zoned_date_time_with_rounding(
            ns,
            other,
            &tz,
            s.largest,
            s.increment,
            s.smallest,
            s.mode,
        )?;
        (d, Unit::Hour)
    };
    let mut fields = math::duration_from_internal(&internal, largest)?;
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
    let (ns, tz) = this_zoned(heap, this)?;
    let (increment, unit, mode) = day_or_time_rounding_options(heap, inv, arg(args, 0))?;
    if unit == Unit::Nanosecond && increment == 1 {
        return Ok(zoned(heap, ns, tz));
    }
    let dt = tz.date_time_for(ns);
    let epoch = if unit == Unit::Day {
        let start = start_of_day_ns(&tz, dt.date)?;
        let end = start_of_day_ns(&tz, math::add_days_to_date(dt.date, 1))?;
        let rounded = math::round_time_duration_to_increment(ns - start, end - start, mode)?;
        start + rounded
    } else {
        let rounded = math::round_date_time(dt, i128::from(increment), unit, mode);
        interpret_iso_date_time_offset(
            rounded.date,
            Some(rounded.time),
            OffsetBehaviour::Option,
            tz.offset_ns(ns),
            &tz,
            OffsetOption::Prefer,
            false,
        )?
    };
    Ok(zoned(heap, epoch, tz))
}

fn equals(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let (other, other_tz) = to_zoned(heap, inv, arg(args, 0), JsValue::UNDEFINED)?;
    Ok(JsValue::from_bool(ns == other && tz.equals(&other_tz)))
}

/// `GetTemporalShowTimeZoneNameOption` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShowTimeZone {
    Auto,
    Never,
    Critical,
}

/// `TemporalZonedDateTimeToString`.
#[allow(clippy::too_many_arguments)]
fn zoned_to_string(
    ns: i128,
    tz: &TimeZone,
    precision: Precision,
    show_calendar: ShowCalendar,
    show_tz: ShowTimeZone,
    show_offset: bool,
    increment: i64,
    unit: Unit,
    mode: RoundingMode,
) -> String {
    let ns = math::round_to_increment_as_if_positive(
        ns,
        unit.nanoseconds() * i128::from(increment),
        mode,
    );
    let offset = tz.offset_ns(ns);
    let dt = tz.date_time_for(ns);
    let mut s = math::date_time_to_string(dt, precision);
    if show_offset {
        s.push_str(&tz::format_offset_rounded(offset));
    }
    match show_tz {
        ShowTimeZone::Never => {}
        ShowTimeZone::Auto => s.push_str(&format!("[{}]", tz.id())),
        ShowTimeZone::Critical => s.push_str(&format!("[!{}]", tz.id())),
    }
    s + format_calendar_annotation(show_calendar)
}

fn to_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let options = get_options_object(arg(args, 0))?;
    let show_calendar = get_show_calendar(heap, inv, options)?;
    let digits = get_fractional_second_digits(heap, inv, options)?;
    let show_offset = match get_string_option(heap, inv, options, "offset")?.as_deref() {
        None | Some("auto") => true,
        Some("never") => false,
        Some(_) => return Err(JsError::range_error("invalid value for option offset")),
    };
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::Trunc)?;
    let smallest = get_unit_option(heap, inv, options, "smallestUnit")?;
    let show_tz = match get_string_option(heap, inv, options, "timeZoneName")?.as_deref() {
        None | Some("auto") => ShowTimeZone::Auto,
        Some("never") => ShowTimeZone::Never,
        Some("critical") => ShowTimeZone::Critical,
        Some(_) => {
            return Err(JsError::range_error(
                "invalid value for option timeZoneName",
            ));
        }
    };
    validate_unit(smallest, UnitGroup::Time, &[])?;
    if smallest == UnitOption::Unit(Unit::Hour) {
        return Err(JsError::range_error("smallestUnit must not be hour"));
    }
    let p = seconds_precision(smallest, digits);
    let s = zoned_to_string(
        ns,
        &tz,
        p.precision,
        show_calendar,
        show_tz,
        show_offset,
        p.increment,
        p.unit,
        mode,
    );
    Ok(string_value(heap, s))
}

fn to_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let s = zoned_to_string(
        ns,
        &tz,
        Precision::Auto,
        ShowCalendar::Auto,
        ShowTimeZone::Auto,
        true,
        1,
        Unit::Nanosecond,
        RoundingMode::Trunc,
    );
    Ok(string_value(heap, s))
}

fn value_of(_: &mut Heap, _: &mut dyn JsInvoker, _: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "use Temporal.ZonedDateTime.compare() to compare Temporal.ZonedDateTime values",
    ))
}

fn start_of_day(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    let epoch = start_of_day_ns(&tz, tz.date_time_for(ns).date)?;
    Ok(zoned(heap, epoch, tz))
}

fn get_time_zone_transition(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    this_zoned(heap, this)?;
    let options = super::string_or_options(heap, arg(args, 0), "direction")?;
    match get_string_option(heap, inv, options, "direction")?.as_deref() {
        Some("next" | "previous") => {}
        None => return Err(JsError::range_error("direction is required")),
        Some(_) => return Err(JsError::range_error("invalid value for option direction")),
    }
    // None of the supported time zones has UTC offset transitions.
    Ok(JsValue::NULL)
}

fn to_instant(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, _) = this_zoned(heap, this)?;
    Ok(alloc(heap, Temporal::Instant(ns)))
}

fn to_plain_date(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    Ok(alloc(heap, Temporal::PlainDate(tz.date_time_for(ns).date)))
}

fn to_plain_time(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    Ok(alloc(heap, Temporal::PlainTime(tz.date_time_for(ns).time)))
}

fn to_plain_date_time(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (ns, tz) = this_zoned(heap, this)?;
    Ok(alloc(heap, Temporal::PlainDateTime(tz.date_time_for(ns))))
}

/// `Temporal.Instant.prototype.toZonedDateTimeISO`.
pub(super) fn instant_to_zoned_date_time_iso(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ns = match super::get(heap, this) {
        Some(Temporal::Instant(ns)) => *ns,
        _ => return brand_error("Instant"),
    };
    let tz = to_time_zone_identifier(heap, arg(args, 0))?;
    Ok(zoned(heap, ns, tz))
}

/// `Temporal.PlainDate.prototype.toZonedDateTime`.
pub(super) fn plain_date_to_zoned_date_time(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let date = super::plain_date::this_date(heap, this)?;
    let item = arg(args, 0);
    let (tz, temporal_time) = if item.is_object_like() {
        let tz_like = super::get_prop(heap, inv, item, "timeZone")?;
        if tz_like.is_undefined() {
            (to_time_zone_identifier(heap, item)?, JsValue::UNDEFINED)
        } else {
            let tz = to_time_zone_identifier(heap, tz_like)?;
            (tz, super::get_prop(heap, inv, item, "plainTime")?)
        }
    } else {
        (to_time_zone_identifier(heap, item)?, JsValue::UNDEFINED)
    };
    let epoch = if temporal_time.is_undefined() {
        start_of_day_ns(&tz, date)?
    } else {
        // The value can come from a getter, and reading it runs user code.
        let mark = heap.temp_roots_mark();
        heap.push_temp_root(temporal_time);
        let time = to_time(heap, inv, temporal_time, JsValue::UNDEFINED);
        heap.truncate_temp_roots(mark);
        let dt = IsoDateTime::new(date, time?);
        if !math::date_time_within_limits(dt) {
            return Err(JsError::range_error(
                "date-time outside of the supported range",
            ));
        }
        tz.epoch_ns_for(dt)?
    };
    Ok(zoned(heap, epoch, tz))
}

/// `Temporal.PlainDateTime.prototype.toZonedDateTime`.
pub(super) fn plain_date_time_to_zoned_date_time(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let dt = super::plain_date_time::this_date_time(heap, this)?;
    let tz = to_time_zone_identifier(heap, arg(args, 0))?;
    let options = get_options_object(arg(args, 1))?;
    get_disambiguation(heap, inv, options)?;
    let epoch = tz.epoch_ns_for(dt)?;
    Ok(zoned(heap, epoch, tz))
}

/// `Temporal.Now.zonedDateTimeISO`.
pub(super) fn now_zoned_date_time_iso(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let tz = super::now::time_zone_or_system(heap, arg(args, 0))?;
    let ns = super::now::system_epoch_ns();
    Ok(zoned(heap, ns, tz))
}
