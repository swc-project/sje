//! The ECMAScript `Temporal` built-in for the ISO 8601 calendar.
//!
//! Supported time zones are `UTC` (with its IANA aliases), the fixed-offset
//! `Etc/GMT±N` zones, and offset time zones such as `+05:30`. Other named time
//! zones and non-ISO calendars throw a `RangeError`, because SJE does not ship
//! tzdata or CLDR calendar data.

pub mod duration;
pub mod fields;
pub mod getters;
pub mod instant;
pub mod math;
pub mod month_day;
pub mod now;
pub mod parse;
pub mod plain_date;
pub mod plain_date_time;
pub mod plain_time;
pub mod tz;
pub mod year_month;
pub mod zoned;

use sje_value::{JsValue, ObjId};

use self::math::{
    DurationFields, IsoDate, IsoDateTime, Overflow, Precision, RoundingMode, Time, Unit,
};
use self::tz::TimeZone;
use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, NativeFn, PropKey},
    ops::PrimitiveHint,
};

/// Internal slots of a Temporal object. The calendar is always `iso8601`.
#[derive(Clone, Debug, PartialEq)]
pub enum Temporal {
    Duration(DurationFields),
    Instant(i128),
    PlainDate(IsoDate),
    PlainTime(Time),
    PlainDateTime(IsoDateTime),
    PlainYearMonth(IsoDate),
    PlainMonthDay(IsoDate),
    ZonedDateTime(i128, TimeZone),
}

/// The index of each Temporal type in `BuiltinPrototypes::temporal_protos`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Duration,
    Instant,
    PlainDate,
    PlainTime,
    PlainDateTime,
    PlainYearMonth,
    PlainMonthDay,
    ZonedDateTime,
}

/// The number of Temporal types with a prototype object.
pub const KIND_COUNT: usize = 8;

impl Temporal {
    pub fn kind(&self) -> Kind {
        match self {
            Self::Duration(_) => Kind::Duration,
            Self::Instant(_) => Kind::Instant,
            Self::PlainDate(_) => Kind::PlainDate,
            Self::PlainTime(_) => Kind::PlainTime,
            Self::PlainDateTime(_) => Kind::PlainDateTime,
            Self::PlainYearMonth(_) => Kind::PlainYearMonth,
            Self::PlainMonthDay(_) => Kind::PlainMonthDay,
            Self::ZonedDateTime(..) => Kind::ZonedDateTime,
        }
    }
}

/// Installs the `Temporal` namespace object and its constructors.
#[cold]
pub fn install_temporal(heap: &mut Heap) {
    let ns = heap.alloc_object();
    define_to_string_tag(heap, ns, "Temporal");
    instant::install(heap, ns);
    plain_date_time::install(heap, ns);
    plain_date::install(heap, ns);
    plain_time::install(heap, ns);
    year_month::install(heap, ns);
    month_day::install(heap, ns);
    duration::install(heap, ns);
    zoned::install(heap, ns);
    now::install(heap, ns);
    let key = heap.intern("Temporal");
    heap.set_global_by_id(key, JsValue::from_obj_id(ns));
    let global = heap.global_obj;
    define_hidden(heap, global, key, JsValue::from_obj_id(ns));
}

// ---------------------------------------------------------------------------
// Property helpers
// ---------------------------------------------------------------------------

fn define_property(
    heap: &mut Heap,
    obj: ObjId,
    key: PropKey,
    value: JsValue,
    writable: bool,
    configurable: bool,
) {
    heap.object_define_own_property(
        obj,
        key,
        Some(value),
        Some(writable),
        None,
        None,
        Some(false),
        Some(configurable),
    )
    .expect("defining a built-in property succeeds");
}

/// Defines a writable, non-enumerable, configurable data property.
pub(crate) fn define_hidden(heap: &mut Heap, obj: ObjId, key: sje_value::StrId, value: JsValue) {
    define_property(heap, obj, PropKey::Str(key), value, true, true);
}

pub(crate) fn define_to_string_tag(heap: &mut Heap, obj: ObjId, tag: &str) {
    let sym = heap.well_known_symbols.to_string_tag;
    let value = JsValue::from_str_id(heap.intern(tag));
    define_property(heap, obj, PropKey::Sym(sym), value, false, true);
}

/// Defines built-in methods as non-enumerable properties.
pub(crate) fn define_methods(heap: &mut Heap, obj: ObjId, methods: &[(&str, u16, NativeFn)]) {
    for &(name, arity, func) in methods {
        let id = heap.register_native_fn(name, arity, func);
        let key = heap.intern(name);
        define_hidden(heap, obj, key, JsValue::from_native_fn_id(id));
    }
}

/// Defines built-in accessor properties without setters.
pub(crate) fn define_getters(heap: &mut Heap, obj: ObjId, getters: &[(&str, NativeFn)]) {
    for &(name, func) in getters {
        let id = heap.register_native_fn(&format!("get {name}"), 0, func);
        let key = heap.intern(name);
        heap.object_define_own_property(
            obj,
            PropKey::Str(key),
            None,
            None,
            Some(JsValue::from_native_fn_id(id)),
            Some(JsValue::UNDEFINED),
            Some(false),
            Some(true),
        )
        .expect("defining a built-in accessor succeeds");
    }
}

fn throw_not_constructor_call(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "Temporal constructors must be called with new",
    ))
}

/// Creates a constructor object for the Temporal type `kind`, links it with its
/// prototype, and defines it on the namespace object `ns`.
pub(crate) fn install_constructor(
    heap: &mut Heap,
    ns: ObjId,
    kind: Kind,
    name: &str,
    length: i32,
    construct: NativeFn,
) -> (ObjId, ObjId) {
    let proto = heap.protos.temporal_protos[kind as usize];
    let ctor = heap.alloc_object_with_proto(Some(heap.protos.function_proto));
    let call_fn = heap.register_native_fn(name, length as u16, throw_not_constructor_call);
    let construct_fn = heap.register_native_fn(name, length as u16, construct);
    let call_key = heap.intern("__call__");
    let construct_key = heap.intern("__construct__");
    define_hidden(heap, ctor, call_key, JsValue::from_native_fn_id(call_fn));
    define_hidden(
        heap,
        ctor,
        construct_key,
        JsValue::from_native_fn_id(construct_fn),
    );
    let length_key = heap.well_known.length;
    define_property(
        heap,
        ctor,
        PropKey::Str(length_key),
        JsValue::from_i32(length),
        false,
        true,
    );
    let name_key = heap.well_known.name;
    let name_val = JsValue::from_str_id(heap.intern(name));
    define_property(heap, ctor, PropKey::Str(name_key), name_val, false, true);
    let proto_key = heap.well_known.prototype;
    define_property(
        heap,
        ctor,
        PropKey::Str(proto_key),
        JsValue::from_obj_id(proto),
        false,
        false,
    );
    let ctor_key = heap.well_known.constructor;
    define_hidden(heap, proto, ctor_key, JsValue::from_obj_id(ctor));
    define_to_string_tag(heap, proto, &format!("Temporal.{name}"));
    let key = heap.intern(name);
    define_hidden(heap, ns, key, JsValue::from_obj_id(ctor));
    (ctor, proto)
}

// ---------------------------------------------------------------------------
// Objects and brand checks
// ---------------------------------------------------------------------------

/// Allocates a Temporal object with the intrinsic prototype of its type.
pub fn alloc(heap: &mut Heap, value: Temporal) -> JsValue {
    let proto = heap.protos.temporal_protos[value.kind() as usize];
    let oid = heap.alloc_exotic_object(Some(proto), ExoticObject::Temporal(Box::new(value)));
    JsValue::from_obj_id(oid)
}

/// Returns the Temporal slots of `val`, if it is a Temporal object.
pub fn get(heap: &Heap, val: JsValue) -> Option<&Temporal> {
    let oid = val.as_obj_id()?;
    match heap.get_object(oid).exotic() {
        Some(ExoticObject::Temporal(t)) => Some(t),
        _ => None,
    }
}

pub(crate) fn brand_error<T>(type_name: &str) -> JsResult<T> {
    Err(JsError::type_error(format!(
        "receiver is not a Temporal.{type_name}"
    )))
}

pub(crate) fn arg(args: &[JsValue], i: usize) -> JsValue {
    args.get(i).copied().unwrap_or(JsValue::UNDEFINED)
}

pub(crate) fn string_value(heap: &mut Heap, s: String) -> JsValue {
    JsValue::from_str_id(heap.alloc_string(s))
}

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

/// `ToIntegerIfIntegral`.
pub fn to_integer_if_integral(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<f64> {
    let n = heap.to_number_checked(inv, v)?;
    if !n.is_finite() || n.trunc() != n {
        return Err(JsError::range_error("value must be an integer"));
    }
    Ok(math::norm(n))
}

/// `ToIntegerWithTruncation`.
pub fn to_integer_with_truncation(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<f64> {
    let n = heap.to_number_checked(inv, v)?;
    if !n.is_finite() {
        return Err(JsError::range_error("value must be finite"));
    }
    Ok(math::norm(n.trunc()))
}

/// `ToPositiveIntegerWithTruncation`.
pub fn to_positive_integer_with_truncation(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<f64> {
    let n = to_integer_with_truncation(heap, inv, v)?;
    if n <= 0.0 {
        return Err(JsError::range_error("value must be positive"));
    }
    Ok(n)
}

/// `ToString` into an owned Rust string.
pub fn to_rust_string(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<String> {
    let sid = heap.to_string_checked(inv, v)?;
    Ok(heap.get_str(sid).to_owned())
}

/// Returns the string contents if `v` is a String.
pub fn as_string(heap: &Heap, v: JsValue) -> Option<String> {
    v.as_str_id().map(|sid| heap.get_str(sid).to_owned())
}

/// `ToPrimitive(v, string)` that must produce a String.
pub fn to_primitive_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
) -> JsResult<String> {
    let prim = heap.to_primitive(inv, v, PrimitiveHint::String)?;
    as_string(heap, prim).ok_or_else(|| JsError::type_error("value must be a string"))
}

pub(crate) fn get_prop(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    obj: JsValue,
    name: &str,
) -> JsResult<JsValue> {
    let key = heap.intern(name);
    heap.get_property_invoker(inv, obj, key)
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// An options object; `None` stands for the empty object of
/// `GetOptionsObject(undefined)`.
pub type Options = Option<JsValue>;

/// `GetOptionsObject`.
pub fn get_options_object(v: JsValue) -> JsResult<Options> {
    if v.is_undefined() {
        Ok(None)
    } else if v.is_object_like() {
        Ok(Some(v))
    } else {
        Err(JsError::type_error("options must be an object"))
    }
}

/// `GetOption` for a string option: returns `None` when undefined.
pub fn get_string_option(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
    key: &str,
) -> JsResult<Option<String>> {
    let Some(obj) = options else {
        return Ok(None);
    };
    let v = get_prop(heap, inv, obj, key)?;
    if v.is_undefined() {
        return Ok(None);
    }
    to_rust_string(heap, inv, v).map(Some)
}

/// `GetOption` restricted to a list of values, mapped through `parse`.
fn get_enum_option<T>(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
    key: &str,
    default: T,
    parse: impl Fn(&str) -> Option<T>,
) -> JsResult<T> {
    match get_string_option(heap, inv, options, key)? {
        None => Ok(default),
        Some(s) => parse(&s)
            .ok_or_else(|| JsError::range_error(format!("invalid value for option {key}: {s}"))),
    }
}

/// `GetTemporalOverflowOption`.
pub fn get_overflow(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
) -> JsResult<Overflow> {
    get_enum_option(
        heap,
        inv,
        options,
        "overflow",
        Overflow::Constrain,
        |s| match s {
            "constrain" => Some(Overflow::Constrain),
            "reject" => Some(Overflow::Reject),
            _ => None,
        },
    )
}

/// `GetRoundingModeOption`.
pub fn get_rounding_mode(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
    fallback: RoundingMode,
) -> JsResult<RoundingMode> {
    get_enum_option(
        heap,
        inv,
        options,
        "roundingMode",
        fallback,
        RoundingMode::from_name,
    )
}

/// `GetRoundingIncrementOption`.
pub fn get_rounding_increment(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
) -> JsResult<i64> {
    let Some(obj) = options else {
        return Ok(1);
    };
    let v = get_prop(heap, inv, obj, "roundingIncrement")?;
    if v.is_undefined() {
        return Ok(1);
    }
    let n = to_integer_with_truncation(heap, inv, v)?;
    if !(1.0..=1e9).contains(&n) {
        return Err(JsError::range_error("roundingIncrement out of range"));
    }
    Ok(n as i64)
}

/// `ValidateTemporalRoundingIncrement`.
pub fn validate_rounding_increment(increment: i64, dividend: i64, inclusive: bool) -> JsResult<()> {
    let maximum = if inclusive { dividend } else { dividend - 1 };
    if increment > maximum || dividend % increment != 0 {
        return Err(JsError::range_error("invalid roundingIncrement"));
    }
    Ok(())
}

/// The result of `GetTemporalUnitValuedOption`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitOption {
    Unset,
    Auto,
    Unit(Unit),
}

/// `GetTemporalUnitValuedOption` with a default of unset.
pub fn get_unit_option(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
    key: &str,
) -> JsResult<UnitOption> {
    get_enum_option(heap, inv, options, key, UnitOption::Unset, |s| {
        if s == "auto" {
            Some(UnitOption::Auto)
        } else {
            Unit::from_name(s).map(UnitOption::Unit)
        }
    })
}

/// The unit groups of `ValidateTemporalUnitValue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitGroup {
    Date,
    Time,
    DateTime,
}

/// `ValidateTemporalUnitValue`.
pub fn validate_unit(value: UnitOption, group: UnitGroup, extra: &[UnitOption]) -> JsResult<()> {
    if value == UnitOption::Unset || extra.contains(&value) {
        return Ok(());
    }
    if let UnitOption::Unit(u) = value {
        let ok = match group {
            UnitGroup::DateTime => true,
            UnitGroup::Date => u.is_date(),
            UnitGroup::Time => !u.is_date(),
        };
        if ok {
            return Ok(());
        }
    }
    Err(JsError::range_error("invalid unit for this operation"))
}

/// The result of `GetDifferenceSettings`.
#[derive(Clone, Copy, Debug)]
pub struct DifferenceSettings {
    pub smallest: Unit,
    pub largest: Unit,
    pub mode: RoundingMode,
    pub increment: i64,
}

/// `GetDifferenceSettings`.
#[allow(clippy::too_many_arguments)]
pub fn get_difference_settings(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
    since: bool,
    group: UnitGroup,
    disallowed: &[Unit],
    fallback_smallest: Unit,
    smallest_largest_default: Unit,
) -> JsResult<DifferenceSettings> {
    let largest = get_unit_option(heap, inv, options, "largestUnit")?;
    let increment = get_rounding_increment(heap, inv, options)?;
    let mode = get_rounding_mode(heap, inv, options, RoundingMode::Trunc)?;
    let smallest = get_unit_option(heap, inv, options, "smallestUnit")?;
    validate_unit(largest, group, &[UnitOption::Auto])?;
    if let UnitOption::Unit(u) = largest
        && disallowed.contains(&u)
    {
        return Err(JsError::range_error("largestUnit is not allowed here"));
    }
    validate_unit(smallest, group, &[])?;
    let smallest = match smallest {
        UnitOption::Unit(u) => u,
        _ => fallback_smallest,
    };
    if disallowed.contains(&smallest) {
        return Err(JsError::range_error("smallestUnit is not allowed here"));
    }
    let default_largest = smallest_largest_default.larger(smallest);
    let largest = match largest {
        UnitOption::Unit(u) => u,
        _ => default_largest,
    };
    if largest.larger(smallest) != largest {
        return Err(JsError::range_error(
            "largestUnit is smaller than smallestUnit",
        ));
    }
    if let Some(max) = smallest.max_increment() {
        validate_rounding_increment(increment, max as i64, false)?;
    }
    Ok(DifferenceSettings {
        smallest,
        largest,
        mode: if since { mode.negate() } else { mode },
        increment,
    })
}

/// Converts a string argument of a `round` or `total` method into an
/// options object with the string as the value of `key`.
pub fn string_or_options(heap: &mut Heap, v: JsValue, key: &str) -> JsResult<Options> {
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

/// Reads a required unit option (`GetTemporalUnitValuedOption` with a
/// default of required).
pub fn get_required_unit_option(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
    key: &str,
) -> JsResult<UnitOption> {
    match get_unit_option(heap, inv, options, key)? {
        UnitOption::Unset => Err(JsError::range_error(format!("{key} is required"))),
        other => Ok(other),
    }
}

/// `GetTemporalFractionalSecondDigitsOption`: `None` is `auto`.
pub fn get_fractional_second_digits(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
) -> JsResult<Option<u8>> {
    let Some(obj) = options else {
        return Ok(None);
    };
    let v = get_prop(heap, inv, obj, "fractionalSecondDigits")?;
    if v.is_undefined() {
        return Ok(None);
    }
    let Some(n) = v.as_number() else {
        if to_rust_string(heap, inv, v)? != "auto" {
            return Err(JsError::range_error("invalid fractionalSecondDigits"));
        }
        return Ok(None);
    };
    if !n.is_finite() {
        return Err(JsError::range_error("invalid fractionalSecondDigits"));
    }
    let digits = n.floor();
    if !(0.0..=9.0).contains(&digits) {
        return Err(JsError::range_error("invalid fractionalSecondDigits"));
    }
    Ok(Some(digits as u8))
}

/// A `ToSecondsStringPrecisionRecord` result.
#[derive(Clone, Copy, Debug)]
pub struct SecondsPrecision {
    pub precision: Precision,
    pub unit: Unit,
    pub increment: i64,
}

/// `ToSecondsStringPrecisionRecord`.
pub fn seconds_precision(smallest: UnitOption, digits: Option<u8>) -> SecondsPrecision {
    let rec = |precision, unit, increment| SecondsPrecision {
        precision,
        unit,
        increment,
    };
    match smallest {
        UnitOption::Unit(Unit::Minute) => rec(Precision::Minute, Unit::Minute, 1),
        UnitOption::Unit(Unit::Second) => rec(Precision::Digits(0), Unit::Second, 1),
        UnitOption::Unit(Unit::Millisecond) => rec(Precision::Digits(3), Unit::Millisecond, 1),
        UnitOption::Unit(Unit::Microsecond) => rec(Precision::Digits(6), Unit::Microsecond, 1),
        UnitOption::Unit(Unit::Nanosecond) => rec(Precision::Digits(9), Unit::Nanosecond, 1),
        _ => match digits {
            None => rec(Precision::Auto, Unit::Nanosecond, 1),
            Some(0) => rec(Precision::Digits(0), Unit::Second, 1),
            Some(d @ 1..=3) => rec(
                Precision::Digits(d),
                Unit::Millisecond,
                10i64.pow(3 - u32::from(d)),
            ),
            Some(d @ 4..=6) => rec(
                Precision::Digits(d),
                Unit::Microsecond,
                10i64.pow(6 - u32::from(d)),
            ),
            Some(d) => rec(
                Precision::Digits(d),
                Unit::Nanosecond,
                10i64.pow(9 - u32::from(d)),
            ),
        },
    }
}

/// `GetTemporalOffsetOption` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetOption {
    Prefer,
    Use,
    Ignore,
    Reject,
}

/// `GetTemporalOffsetOption`.
pub fn get_offset_option(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
    fallback: OffsetOption,
) -> JsResult<OffsetOption> {
    get_enum_option(heap, inv, options, "offset", fallback, |s| match s {
        "prefer" => Some(OffsetOption::Prefer),
        "use" => Some(OffsetOption::Use),
        "ignore" => Some(OffsetOption::Ignore),
        "reject" => Some(OffsetOption::Reject),
        _ => None,
    })
}

/// `GetTemporalDisambiguationOption`. Every supported time zone has exactly
/// one exact time for each wall-clock time, so the value is only validated.
pub fn get_disambiguation(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
) -> JsResult<()> {
    get_enum_option(heap, inv, options, "disambiguation", (), |s| {
        matches!(s, "compatible" | "earlier" | "later" | "reject").then_some(())
    })
}

/// `GetTemporalShowCalendarNameOption` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShowCalendar {
    Auto,
    Always,
    Never,
    Critical,
}

/// `GetTemporalShowCalendarNameOption`.
pub fn get_show_calendar(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
) -> JsResult<ShowCalendar> {
    get_enum_option(
        heap,
        inv,
        options,
        "calendarName",
        ShowCalendar::Auto,
        |s| match s {
            "auto" => Some(ShowCalendar::Auto),
            "always" => Some(ShowCalendar::Always),
            "never" => Some(ShowCalendar::Never),
            "critical" => Some(ShowCalendar::Critical),
            _ => None,
        },
    )
}

/// `FormatCalendarAnnotation` for the ISO 8601 calendar.
pub fn format_calendar_annotation(show: ShowCalendar) -> &'static str {
    match show {
        ShowCalendar::Auto | ShowCalendar::Never => "",
        ShowCalendar::Always => "[u-ca=iso8601]",
        ShowCalendar::Critical => "[!u-ca=iso8601]",
    }
}

// ---------------------------------------------------------------------------
// Calendars
// ---------------------------------------------------------------------------

/// `CanonicalizeCalendar`: only `iso8601` is available.
pub fn canonicalize_calendar(id: &str) -> JsResult<()> {
    if id.eq_ignore_ascii_case("iso8601") {
        Ok(())
    } else {
        Err(JsError::range_error(format!("unsupported calendar: {id}")))
    }
}

/// Whether a Temporal object has a `[[Calendar]]` slot.
fn has_calendar_slot(t: &Temporal) -> bool {
    matches!(
        t,
        Temporal::PlainDate(_)
            | Temporal::PlainDateTime(_)
            | Temporal::PlainMonthDay(_)
            | Temporal::PlainYearMonth(_)
            | Temporal::ZonedDateTime(..)
    )
}

/// `ToTemporalCalendarIdentifier`.
pub fn to_calendar_identifier(heap: &mut Heap, v: JsValue) -> JsResult<()> {
    if get(heap, v).is_some_and(has_calendar_slot) {
        return Ok(());
    }
    let Some(s) = as_string(heap, v) else {
        return Err(JsError::type_error("calendar must be a string"));
    };
    let id = parse::parse_calendar_string(&s)?;
    canonicalize_calendar(&id)
}

/// `GetTemporalCalendarIdentifierWithISODefault`.
pub fn get_calendar_with_iso_default(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    item: JsValue,
) -> JsResult<()> {
    if get(heap, item).is_some_and(has_calendar_slot) {
        return Ok(());
    }
    let v = get_prop(heap, inv, item, "calendar")?;
    if v.is_undefined() {
        return Ok(());
    }
    to_calendar_identifier(heap, v)
}

/// `ToTemporalTimeZoneIdentifier`.
pub fn to_time_zone_identifier(heap: &mut Heap, v: JsValue) -> JsResult<TimeZone> {
    if let Some(Temporal::ZonedDateTime(_, tz)) = get(heap, v) {
        return Ok(*tz);
    }
    let Some(s) = as_string(heap, v) else {
        return Err(JsError::type_error("time zone must be a string"));
    };
    TimeZone::from_string(&s)
}

// ---------------------------------------------------------------------------
// relativeTo
// ---------------------------------------------------------------------------

/// The result of `GetTemporalRelativeToOption`.
#[derive(Clone, Copy, Debug)]
pub enum RelativeTo {
    None,
    Plain(IsoDate),
    Zoned(i128, TimeZone),
}

/// How an offset in the input is used by `InterpretISODateTimeOffset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetBehaviour {
    Option,
    Exact,
    Wall,
}

/// `InterpretISODateTimeOffset` (every supported time zone has exactly one
/// possible exact time, so disambiguation never applies).
pub fn interpret_iso_date_time_offset(
    date: IsoDate,
    time: Option<Time>,
    behaviour: OffsetBehaviour,
    offset_ns: i128,
    tz: &TimeZone,
    offset_option: OffsetOption,
    match_minutes: bool,
) -> JsResult<i128> {
    let Some(time) = time else {
        return tz.epoch_ns_for(IsoDateTime::new(date, Time::MIDNIGHT));
    };
    let dt = IsoDateTime::new(date, time);
    let option = behaviour == OffsetBehaviour::Option;
    if behaviour == OffsetBehaviour::Wall || (option && offset_option == OffsetOption::Ignore) {
        return tz.epoch_ns_for(dt);
    }
    if behaviour == OffsetBehaviour::Exact || offset_option == OffsetOption::Use {
        let balanced = math::balance_date_time(dt, -offset_ns);
        math::check_iso_days_range(balanced.date)?;
        let ns = math::utc_epoch_ns(balanced);
        if !math::is_valid_epoch_ns(ns) {
            return Err(JsError::range_error(
                "date-time outside of the supported range",
            ));
        }
        return Ok(ns);
    }
    math::check_iso_days_range(date)?;
    let utc = math::utc_epoch_ns(dt);
    let candidate = tz.epoch_ns_for(dt)?;
    let candidate_offset = utc - candidate;
    if candidate_offset == offset_ns
        || (match_minutes
            && math::round_to_increment(candidate_offset, 60_000_000_000, RoundingMode::HalfExpand)
                == offset_ns)
    {
        return Ok(candidate);
    }
    if offset_option == OffsetOption::Reject {
        return Err(JsError::range_error("offset does not match the time zone"));
    }
    Ok(candidate)
}

/// `GetTemporalRelativeToOption`.
pub fn get_relative_to(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    options: Options,
) -> JsResult<RelativeTo> {
    let Some(obj) = options else {
        return Ok(RelativeTo::None);
    };
    let value = get_prop(heap, inv, obj, "relativeTo")?;
    if value.is_undefined() {
        return Ok(RelativeTo::None);
    }
    // A getter can return a new object that nothing else references, and
    // reading its fields runs user code that can collect garbage.
    let mark = heap.temp_roots_mark();
    heap.push_temp_root(value);
    let result = relative_to_value(heap, inv, value);
    heap.truncate_temp_roots(mark);
    result
}

/// The part of `GetTemporalRelativeToOption` after reading `relativeTo`.
fn relative_to_value(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    value: JsValue,
) -> JsResult<RelativeTo> {
    let mut behaviour = OffsetBehaviour::Option;
    let mut match_minutes = false;
    let (date, time, tz, offset_ns);
    if value.is_object_like() {
        match get(heap, value) {
            Some(Temporal::ZonedDateTime(ns, tz)) => return Ok(RelativeTo::Zoned(*ns, *tz)),
            Some(Temporal::PlainDate(d)) => return Ok(RelativeTo::Plain(*d)),
            Some(Temporal::PlainDateTime(dt)) => return Ok(RelativeTo::Plain(dt.date)),
            _ => {}
        }
        get_calendar_with_iso_default(heap, inv, value)?;
        use fields::Field as F;
        let f = fields::prepare_calendar_fields(
            heap,
            inv,
            value,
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
            fields::Required::List(&[]),
        )?;
        let dt = fields::interpret_date_time_fields(&f, Overflow::Constrain)?;
        date = dt.date;
        time = Some(dt.time);
        tz = f.time_zone;
        if f.offset.is_none() {
            behaviour = OffsetBehaviour::Wall;
        }
        offset_ns = f.offset.map_or(0, |o| i128::from(o.ns));
    } else {
        let Some(s) = as_string(heap, value) else {
            return Err(JsError::type_error(
                "relativeTo must be an object or string",
            ));
        };
        let r = parse::parse_iso_date_time(
            &s,
            &[parse::Format::ZonedDateTime, parse::Format::DateTime],
        )?;
        tz = match &r.tz_annotation {
            None => None,
            Some(a) => {
                let tz = TimeZone::from_identifier(a)?;
                if r.z {
                    behaviour = OffsetBehaviour::Exact;
                } else if r.offset.is_none() {
                    behaviour = OffsetBehaviour::Wall;
                }
                match_minutes = !r.offset.is_some_and(|o| o.has_seconds);
                Some(tz)
            }
        };
        canonicalize_calendar(r.calendar.as_deref().unwrap_or("iso8601"))?;
        date = IsoDate::new(r.year.unwrap_or(0), r.month, r.day);
        time = r.time;
        offset_ns = r.offset.map_or(0, |o| i128::from(o.ns));
    }
    let Some(tz) = tz else {
        if !math::date_within_limits(date) {
            return Err(JsError::range_error("date outside of the supported range"));
        }
        return Ok(RelativeTo::Plain(date));
    };
    let offset_ns = if behaviour == OffsetBehaviour::Option {
        offset_ns
    } else {
        0
    };
    let ns = interpret_iso_date_time_offset(
        date,
        time,
        behaviour,
        offset_ns,
        &tz,
        OffsetOption::Reject,
        match_minutes,
    )?;
    Ok(RelativeTo::Zoned(ns, tz))
}
