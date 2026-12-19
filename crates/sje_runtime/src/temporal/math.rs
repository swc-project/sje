//! Pure Temporal abstract operations: units, rounding, ISO 8601 calendar
//! arithmetic, time records, duration records, and relative duration
//! rounding. Nothing here touches the heap.

use std::cmp::Ordering;

use num_bigint::BigUint;
use num_traits::{ToPrimitive, Zero};

use super::tz::TimeZone;
use crate::error::{JsError, JsResult};

/// Nanoseconds in a 24-hour day (`nsPerDay`).
pub const NS_PER_DAY: i128 = 86_400_000_000_000;
/// The largest valid epoch nanoseconds value (`nsMaxInstant`).
pub const NS_MAX_INSTANT: i128 = 8_640_000_000_000_000_000_000;
/// The largest magnitude of a time duration (`maxTimeDuration`).
pub const MAX_TIME_DURATION: i128 = 9_007_199_254_740_991_999_999_999;

pub fn range_error<T>(msg: &str) -> JsResult<T> {
    Err(JsError::range_error(msg))
}

// ---------------------------------------------------------------------------
// Units and rounding
// ---------------------------------------------------------------------------

/// A Temporal unit, ordered from the largest to the smallest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unit {
    Year,
    Month,
    Week,
    Day,
    Hour,
    Minute,
    Second,
    Millisecond,
    Microsecond,
    Nanosecond,
}

impl Unit {
    pub const ALL: [Self; 10] = [
        Self::Year,
        Self::Month,
        Self::Week,
        Self::Day,
        Self::Hour,
        Self::Minute,
        Self::Second,
        Self::Millisecond,
        Self::Microsecond,
        Self::Nanosecond,
    ];

    pub fn singular(self) -> &'static str {
        match self {
            Self::Year => "year",
            Self::Month => "month",
            Self::Week => "week",
            Self::Day => "day",
            Self::Hour => "hour",
            Self::Minute => "minute",
            Self::Second => "second",
            Self::Millisecond => "millisecond",
            Self::Microsecond => "microsecond",
            Self::Nanosecond => "nanosecond",
        }
    }

    /// Parses a singular or plural unit name.
    pub fn from_name(s: &str) -> Option<Self> {
        let singular = s.strip_suffix('s').unwrap_or(s);
        Self::ALL.into_iter().find(|u| u.singular() == singular)
    }

    pub fn is_calendar(self) -> bool {
        matches!(self, Self::Year | Self::Month | Self::Week)
    }

    pub fn is_date(self) -> bool {
        self <= Self::Day
    }

    /// Length in nanoseconds of a day or time unit.
    pub fn nanoseconds(self) -> i128 {
        match self {
            Self::Day => NS_PER_DAY,
            Self::Hour => 3_600_000_000_000,
            Self::Minute => 60_000_000_000,
            Self::Second => 1_000_000_000,
            Self::Millisecond => 1_000_000,
            Self::Microsecond => 1_000,
            Self::Nanosecond => 1,
            Self::Year | Self::Month | Self::Week => unreachable!("calendar unit has no length"),
        }
    }

    /// `MaximumTemporalDurationRoundingIncrement`.
    pub fn max_increment(self) -> Option<i128> {
        match self {
            Self::Hour => Some(24),
            Self::Minute | Self::Second => Some(60),
            Self::Millisecond | Self::Microsecond | Self::Nanosecond => Some(1000),
            _ => None,
        }
    }

    /// `LargerOfTwoTemporalUnits`.
    pub fn larger(self, other: Self) -> Self {
        self.min(other)
    }
}

/// A rounding mode of `GetRoundingModeOption`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundingMode {
    Ceil,
    Floor,
    Expand,
    Trunc,
    HalfCeil,
    HalfFloor,
    HalfExpand,
    HalfTrunc,
    HalfEven,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnsignedRounding {
    Zero,
    Infinity,
    HalfZero,
    HalfInfinity,
    HalfEven,
}

impl RoundingMode {
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "ceil" => Self::Ceil,
            "floor" => Self::Floor,
            "expand" => Self::Expand,
            "trunc" => Self::Trunc,
            "halfCeil" => Self::HalfCeil,
            "halfFloor" => Self::HalfFloor,
            "halfExpand" => Self::HalfExpand,
            "halfTrunc" => Self::HalfTrunc,
            "halfEven" => Self::HalfEven,
            _ => return None,
        })
    }

    /// `NegateRoundingMode`.
    pub fn negate(self) -> Self {
        match self {
            Self::Ceil => Self::Floor,
            Self::Floor => Self::Ceil,
            Self::HalfCeil => Self::HalfFloor,
            Self::HalfFloor => Self::HalfCeil,
            other => other,
        }
    }

    /// `GetUnsignedRoundingMode`.
    fn unsigned(self, negative: bool) -> UnsignedRounding {
        use UnsignedRounding as U;
        match (self, negative) {
            (Self::Ceil, false) | (Self::Floor, true) | (Self::Expand, _) => U::Infinity,
            (Self::Ceil, true) | (Self::Floor, false) | (Self::Trunc, _) => U::Zero,
            (Self::HalfCeil, false) | (Self::HalfFloor, true) | (Self::HalfExpand, _) => {
                U::HalfInfinity
            }
            (Self::HalfCeil, true) | (Self::HalfFloor, false) | (Self::HalfTrunc, _) => U::HalfZero,
            (Self::HalfEven, _) => U::HalfEven,
        }
    }
}

/// `ApplyUnsignedRoundingMode` for `x = r1 + num / den` with `0 <= num < den`,
/// where `r2 = r1 + 1`. Returns whether to round up to `r2`.
fn round_up(r1_is_odd: bool, num: i128, den: i128, mode: UnsignedRounding) -> bool {
    if num == 0 {
        return false;
    }
    match mode {
        UnsignedRounding::Zero => false,
        UnsignedRounding::Infinity => true,
        _ => match (num * 2).cmp(&den) {
            Ordering::Less => false,
            Ordering::Greater => true,
            Ordering::Equal => match mode {
                UnsignedRounding::HalfZero => false,
                UnsignedRounding::HalfInfinity => true,
                _ => r1_is_odd,
            },
        },
    }
}

/// `RoundNumberToIncrement` for an integer `x`.
pub fn round_to_increment(x: i128, increment: i128, mode: RoundingMode) -> i128 {
    let negative = x < 0;
    let ax = x.abs();
    let r1 = ax / increment;
    let rem = ax % increment;
    let rounded = if round_up(r1 & 1 == 1, rem, increment, mode.unsigned(negative)) {
        r1 + 1
    } else {
        r1
    };
    let rounded = if negative { -rounded } else { rounded };
    rounded * increment
}

/// `RoundNumberToIncrementAsIfPositive` for an integer `x`.
pub fn round_to_increment_as_if_positive(x: i128, increment: i128, mode: RoundingMode) -> i128 {
    let r1 = x.div_euclid(increment);
    let rem = x.rem_euclid(increment);
    let rounded = if round_up(r1 & 1 == 1, rem, increment, mode.unsigned(false)) {
        r1 + 1
    } else {
        r1
    };
    rounded * increment
}

/// Converts the exact rational `num / den` to the nearest `f64`.
pub fn ratio_to_f64(num: i128, den: i128) -> f64 {
    if num == 0 {
        return 0.0;
    }
    let negative = (num < 0) != (den < 0);
    let n = BigUint::from(num.unsigned_abs());
    let d = BigUint::from(den.unsigned_abs());
    let shift = 66 - (n.bits() as i64 - d.bits() as i64);
    let (nn, dd) = if shift >= 0 {
        (n << shift as u64, d)
    } else {
        (n, d << (-shift) as u64)
    };
    let q = &nn / &dd;
    let sticky = !(&nn % &dd).is_zero();
    let extra = q.bits() - 53;
    let mut mantissa = (&q >> extra).to_u64().unwrap_or(0);
    let low = (&q & ((BigUint::from(1u8) << extra) - 1u8))
        .to_u64()
        .unwrap_or(0);
    let half = 1u64 << (extra - 1);
    if low > half || (low == half && (sticky || mantissa & 1 == 1)) {
        mantissa += 1;
    }
    let exp = extra as i64 - shift;
    let mut value = mantissa as f64;
    // Multiply in two steps so that intermediate powers stay finite.
    let half_exp = exp / 2;
    value *= 2f64.powi(half_exp as i32);
    value *= 2f64.powi((exp - half_exp) as i32);
    if negative { -value } else { value }
}

// ---------------------------------------------------------------------------
// ISO dates
// ---------------------------------------------------------------------------

/// An ISO Date Record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IsoDate {
    pub year: i64,
    pub month: i32,
    pub day: i32,
}

impl IsoDate {
    pub const fn new(year: i64, month: i32, day: i32) -> Self {
        Self { year, month, day }
    }
}

pub fn is_leap_year(year: i64) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// `ISODaysInMonth`.
pub fn days_in_month(year: i64, month: i32) -> i32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
    }
}

/// `MathematicalDaysInYear`.
pub fn days_in_year(year: i64) -> i32 {
    if is_leap_year(year) { 366 } else { 365 }
}

/// `IsValidISODate`.
pub fn is_valid_iso_date(year: i64, month: i64, day: i64) -> bool {
    (1..=12).contains(&month) && day >= 1 && day <= i64::from(days_in_month(year, month as i32))
}

/// Days since 1970-01-01 of the given proleptic Gregorian date (1-based month).
pub fn epoch_days(year: i64, month: i32, day: i32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `ISODateToEpochDays` of an ISO Date Record.
pub fn date_epoch_days(date: IsoDate) -> i64 {
    epoch_days(date.year, date.month, date.day)
}

/// Converts days since the epoch to an ISO date.
pub fn date_from_epoch_days(days: i64) -> IsoDate {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    IsoDate::new(y + i64::from(m <= 2), m as i32, d as i32)
}

/// `AddDaysToISODate`.
pub fn add_days_to_date(date: IsoDate, days: i64) -> IsoDate {
    date_from_epoch_days(date_epoch_days(date) + days)
}

/// `BalanceISOYearMonth`.
pub fn balance_year_month(year: i64, month: i64) -> (i64, i32) {
    let m0 = month - 1;
    (year + m0.div_euclid(12), (m0.rem_euclid(12) + 1) as i32)
}

/// Overflow behaviour of `GetTemporalOverflowOption`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overflow {
    Constrain,
    Reject,
}

/// `RegulateISODate` for an already integral year.
pub fn regulate_iso_date(year: i64, month: f64, day: f64, overflow: Overflow) -> JsResult<IsoDate> {
    match overflow {
        Overflow::Constrain => {
            let month = month.clamp(1.0, 12.0) as i32;
            let dim = days_in_month(year, month);
            let day = day.clamp(1.0, f64::from(dim)) as i32;
            Ok(IsoDate::new(year, month, day))
        }
        Overflow::Reject => {
            if !(1.0..=12.0).contains(&month) {
                return range_error("month out of range");
            }
            let month = month as i32;
            if day < 1.0 || day > f64::from(days_in_month(year, month)) {
                return range_error("day out of range");
            }
            Ok(IsoDate::new(year, month, day as i32))
        }
    }
}

/// `CompareISODate`.
pub fn compare_date(a: IsoDate, b: IsoDate) -> i32 {
    ordering_sign(a.cmp(&b))
}

pub fn ordering_sign(o: Ordering) -> i32 {
    match o {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

/// `ISODateWithinLimits`.
pub fn date_within_limits(date: IsoDate) -> bool {
    date_time_within_limits(IsoDateTime::new(date, Time::NOON))
}

/// `ISOYearMonthWithinLimits`.
pub fn year_month_within_limits(date: IsoDate) -> bool {
    if date.year < -271_821 || date.year > 275_760 {
        return false;
    }
    if date.year == -271_821 && date.month < 4 {
        return false;
    }
    !(date.year == 275_760 && date.month > 9)
}

/// `ISODayOfWeek` (Monday = 1, Sunday = 7).
pub fn day_of_week(date: IsoDate) -> i32 {
    let dow = (date_epoch_days(date) + 4).rem_euclid(7) as i32;
    if dow == 0 { 7 } else { dow }
}

/// `ISODayOfYear`.
pub fn day_of_year(date: IsoDate) -> i32 {
    (date_epoch_days(date) - epoch_days(date.year, 1, 1)) as i32 + 1
}

/// `ISOWeekOfYear`: returns `(week, year)`.
pub fn week_of_year(date: IsoDate) -> (i32, i64) {
    let year = date.year;
    let doy = day_of_year(date);
    let dow = day_of_week(date);
    let week = (doy + 7 - dow + 3).div_euclid(7);
    if week < 1 {
        let jan1 = day_of_week(IsoDate::new(year, 1, 1));
        if jan1 == 5 || (jan1 == 6 && is_leap_year(year - 1)) {
            return (53, year - 1);
        }
        return (52, year - 1);
    }
    if week == 53 && days_in_year(year) - doy < 4 - dow {
        return (1, year + 1);
    }
    (week, year)
}

/// Formats a year for ISO strings (`PadISOYear`).
pub fn pad_iso_year(year: i64) -> String {
    if (0..=9999).contains(&year) {
        format!("{year:04}")
    } else if year > 0 {
        format!("+{year:06}")
    } else {
        format!("-{:06}", -year)
    }
}

// ---------------------------------------------------------------------------
// Time records
// ---------------------------------------------------------------------------

/// A Time Record without the overflow days.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Time {
    pub hour: i32,
    pub minute: i32,
    pub second: i32,
    pub millisecond: i32,
    pub microsecond: i32,
    pub nanosecond: i32,
}

impl Time {
    pub const MIDNIGHT: Self = Self {
        hour: 0,
        minute: 0,
        second: 0,
        millisecond: 0,
        microsecond: 0,
        nanosecond: 0,
    };
    pub const NOON: Self = Self {
        hour: 12,
        ..Self::MIDNIGHT
    };

    /// Nanoseconds since midnight.
    pub fn to_ns(self) -> i128 {
        i128::from(self.hour) * 3_600_000_000_000
            + i128::from(self.minute) * 60_000_000_000
            + i128::from(self.second) * 1_000_000_000
            + i128::from(self.millisecond) * 1_000_000
            + i128::from(self.microsecond) * 1_000
            + i128::from(self.nanosecond)
    }

    /// Builds a time from nanoseconds in `[0, nsPerDay)`.
    pub fn from_ns(ns: i128) -> Self {
        let ns = ns as i64;
        Self {
            hour: (ns / 3_600_000_000_000) as i32,
            minute: (ns / 60_000_000_000 % 60) as i32,
            second: (ns / 1_000_000_000 % 60) as i32,
            millisecond: (ns / 1_000_000 % 1000) as i32,
            microsecond: (ns / 1_000 % 1000) as i32,
            nanosecond: (ns % 1000) as i32,
        }
    }

    pub fn sub_second_ns(self) -> i64 {
        i64::from(self.millisecond) * 1_000_000
            + i64::from(self.microsecond) * 1_000
            + i64::from(self.nanosecond)
    }
}

/// `AddTime` / `BalanceTime` from a total: returns `(days, time)`.
pub fn balance_time_ns(total_ns: i128) -> (i64, Time) {
    let days = total_ns.div_euclid(NS_PER_DAY);
    (days as i64, Time::from_ns(total_ns.rem_euclid(NS_PER_DAY)))
}

/// `AddTime`.
pub fn add_time(time: Time, duration: i128) -> (i64, Time) {
    balance_time_ns(time.to_ns() + duration)
}

/// `DifferenceTime`.
pub fn difference_time(a: Time, b: Time) -> i128 {
    b.to_ns() - a.to_ns()
}

/// `RegulateTime` on integral values.
pub fn regulate_time(values: [f64; 6], overflow: Overflow) -> JsResult<Time> {
    const MAX: [f64; 6] = [23.0, 59.0, 59.0, 999.0, 999.0, 999.0];
    let mut out = [0i32; 6];
    for i in 0..6 {
        let v = values[i];
        out[i] = match overflow {
            Overflow::Constrain => v.clamp(0.0, MAX[i]) as i32,
            Overflow::Reject => {
                if !(0.0..=MAX[i]).contains(&v) {
                    return range_error("time value out of range");
                }
                v as i32
            }
        };
    }
    Ok(Time {
        hour: out[0],
        minute: out[1],
        second: out[2],
        millisecond: out[3],
        microsecond: out[4],
        nanosecond: out[5],
    })
}

/// `FormatFractionalSeconds`.
pub fn format_fraction(sub_second_ns: i64, precision: Precision) -> String {
    match precision {
        Precision::Auto => {
            if sub_second_ns == 0 {
                return String::new();
            }
            let s = format!("{sub_second_ns:09}");
            format!(".{}", s.trim_end_matches('0'))
        }
        Precision::Digits(0) | Precision::Minute => String::new(),
        Precision::Digits(n) => {
            let s = format!("{sub_second_ns:09}");
            format!(".{}", &s[..n as usize])
        }
    }
}

/// `FormatTimeString`.
pub fn format_time_string(
    hour: i32,
    minute: i32,
    second: i32,
    sub_second_ns: i64,
    precision: Precision,
) -> String {
    if precision == Precision::Minute {
        return format!("{hour:02}:{minute:02}");
    }
    format!(
        "{hour:02}:{minute:02}:{second:02}{}",
        format_fraction(sub_second_ns, precision)
    )
}

/// Seconds-string precision: `auto`, `minute`, or a digit count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Auto,
    Minute,
    Digits(u8),
}

/// `TimeRecordToString`.
pub fn time_to_string(time: Time, precision: Precision) -> String {
    format_time_string(
        time.hour,
        time.minute,
        time.second,
        time.sub_second_ns(),
        precision,
    )
}

// ---------------------------------------------------------------------------
// ISO date-times and epoch nanoseconds
// ---------------------------------------------------------------------------

/// An ISO Date-Time Record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IsoDateTime {
    pub date: IsoDate,
    pub time: Time,
}

impl IsoDateTime {
    pub const fn new(date: IsoDate, time: Time) -> Self {
        Self { date, time }
    }
}

/// `GetUTCEpochNanoseconds`.
pub fn utc_epoch_ns(dt: IsoDateTime) -> i128 {
    i128::from(date_epoch_days(dt.date)) * NS_PER_DAY + dt.time.to_ns()
}

/// `ISODateTimeWithinLimits`.
pub fn date_time_within_limits(dt: IsoDateTime) -> bool {
    if date_epoch_days(dt.date).abs() > 100_000_001 {
        return false;
    }
    let ns = utc_epoch_ns(dt);
    ns > -NS_MAX_INSTANT - NS_PER_DAY && ns < NS_MAX_INSTANT + NS_PER_DAY
}

/// `IsValidEpochNanoseconds`.
pub fn is_valid_epoch_ns(ns: i128) -> bool {
    (-NS_MAX_INSTANT..=NS_MAX_INSTANT).contains(&ns)
}

/// `GetISOPartsFromEpoch` for any epoch nanoseconds value.
pub fn date_time_from_epoch_ns(ns: i128) -> IsoDateTime {
    let days = ns.div_euclid(NS_PER_DAY) as i64;
    IsoDateTime::new(
        date_from_epoch_days(days),
        Time::from_ns(ns.rem_euclid(NS_PER_DAY)),
    )
}

/// `BalanceISODateTime` with an extra number of nanoseconds.
pub fn balance_date_time(dt: IsoDateTime, extra_ns: i128) -> IsoDateTime {
    let (days, time) = add_time(dt.time, extra_ns);
    IsoDateTime::new(add_days_to_date(dt.date, days), time)
}

/// `CheckISODaysRange`.
pub fn check_iso_days_range(date: IsoDate) -> JsResult<()> {
    if date_epoch_days(date).abs() > 100_000_000 {
        return range_error("date outside of the supported range");
    }
    Ok(())
}

/// `ISODateTimeToString` (always ISO 8601, without calendar annotation).
pub fn date_time_to_string(dt: IsoDateTime, precision: Precision) -> String {
    format!(
        "{}-{:02}-{:02}T{}",
        pad_iso_year(dt.date.year),
        dt.date.month,
        dt.date.day,
        time_to_string(dt.time, precision)
    )
}

/// `RoundTime`: returns `(days, time)`.
pub fn round_time(time: Time, increment: i128, unit: Unit, mode: RoundingMode) -> (i64, Time) {
    let unit_ns = unit.nanoseconds();
    let (quantity, base) = match unit {
        Unit::Day | Unit::Hour => (time.to_ns(), 0),
        Unit::Minute => {
            let base = i128::from(time.hour) * 3_600_000_000_000;
            (time.to_ns() - base, base)
        }
        Unit::Second => {
            let base = i128::from(time.hour) * 3_600_000_000_000
                + i128::from(time.minute) * 60_000_000_000;
            (time.to_ns() - base, base)
        }
        Unit::Millisecond => {
            let base = time.to_ns() - i128::from(time.sub_second_ns());
            (time.to_ns() - base, base)
        }
        Unit::Microsecond => {
            let base =
                time.to_ns() - i128::from(time.microsecond) * 1000 - i128::from(time.nanosecond);
            (time.to_ns() - base, base)
        }
        _ => (
            i128::from(time.nanosecond),
            time.to_ns() - i128::from(time.nanosecond),
        ),
    };
    let rounded = round_to_increment(quantity, increment * unit_ns, mode);
    if unit == Unit::Day {
        return ((rounded / unit_ns) as i64, Time::MIDNIGHT);
    }
    balance_time_ns(base + rounded)
}

/// `RoundISODateTime`.
pub fn round_date_time(
    dt: IsoDateTime,
    increment: i128,
    unit: Unit,
    mode: RoundingMode,
) -> IsoDateTime {
    let (days, time) = round_time(dt.time, increment, unit, mode);
    IsoDateTime::new(add_days_to_date(dt.date, days), time)
}

/// `CompareISODateTime`.
pub fn compare_date_time(a: IsoDateTime, b: IsoDateTime) -> i32 {
    ordering_sign(a.cmp(&b))
}

// ---------------------------------------------------------------------------
// Durations
// ---------------------------------------------------------------------------

/// The ten fields of a `Temporal.Duration`, from years to nanoseconds.
pub type DurationFields = [f64; 10];

/// A Date Duration Record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DateDuration {
    pub years: i64,
    pub months: i64,
    pub weeks: i64,
    pub days: i64,
}

impl DateDuration {
    /// `CreateDateDurationRecord`.
    pub fn new(years: i64, months: i64, weeks: i64, days: i64) -> JsResult<Self> {
        let fields = [
            years as f64,
            months as f64,
            weeks as f64,
            days as f64,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        if !is_valid_duration(&fields) {
            return range_error("duration out of range");
        }
        Ok(Self {
            years,
            months,
            weeks,
            days,
        })
    }

    /// `DateDurationSign`.
    pub fn sign(&self) -> i32 {
        for v in [self.years, self.months, self.weeks, self.days] {
            if v != 0 {
                return v.signum() as i32;
            }
        }
        0
    }

    /// `AdjustDateDurationRecord`.
    pub fn adjust(&self, days: i64, weeks: Option<i64>, months: Option<i64>) -> JsResult<Self> {
        Self::new(
            self.years,
            months.unwrap_or(self.months),
            weeks.unwrap_or(self.weeks),
            days,
        )
    }
}

/// An Internal Duration Record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InternalDuration {
    pub date: DateDuration,
    pub time: i128,
}

impl InternalDuration {
    pub fn new(date: DateDuration, time: i128) -> Self {
        Self { date, time }
    }

    /// `InternalDurationSign`.
    pub fn sign(&self) -> i32 {
        let ds = self.date.sign();
        if ds != 0 {
            ds
        } else {
            self.time.signum() as i32
        }
    }
}

fn f64_to_i128_exact(v: f64) -> i128 {
    v as i128
}

/// `IsValidDuration`.
pub fn is_valid_duration(f: &DurationFields) -> bool {
    let mut sign = 0;
    for &v in f {
        if !v.is_finite() {
            return false;
        }
        if v < 0.0 {
            if sign > 0 {
                return false;
            }
            sign = -1;
        } else if v > 0.0 {
            if sign < 0 {
                return false;
            }
            sign = 1;
        }
    }
    const LIMIT: f64 = 4_294_967_296.0;
    if f[0].abs() >= LIMIT || f[1].abs() >= LIMIT || f[2].abs() >= LIMIT {
        return false;
    }
    // Any single term at or beyond the limit makes the sum invalid because the
    // signs cannot cancel; this also keeps the i128 arithmetic in range.
    const UNIT_NS: [f64; 7] = [8.64e13, 3.6e12, 6e10, 1e9, 1e6, 1e3, 1.0];
    if f[3..]
        .iter()
        .zip(UNIT_NS)
        .any(|(v, len)| v.abs() * len > 1.0e25)
    {
        return false;
    }
    let total = time_duration_from_components(f[4], f[5], f[6], f[7], f[8], f[9])
        + f64_to_i128_exact(f[3]) * NS_PER_DAY;
    total.abs() < 9_007_199_254_740_992_000_000_000
}

/// `DurationSign`.
pub fn duration_sign(f: &DurationFields) -> i32 {
    for &v in f {
        if v < 0.0 {
            return -1;
        }
        if v > 0.0 {
            return 1;
        }
    }
    0
}

/// `DefaultTemporalLargestUnit`.
pub fn default_largest_unit(f: &DurationFields) -> Unit {
    for (i, &v) in f.iter().enumerate() {
        if v != 0.0 {
            return Unit::ALL[i];
        }
    }
    Unit::Nanosecond
}

/// `TimeDurationFromComponents` on float64-representable integers.
pub fn time_duration_from_components(h: f64, mi: f64, s: f64, ms: f64, us: f64, ns: f64) -> i128 {
    f64_to_i128_exact(h) * 3_600_000_000_000
        + f64_to_i128_exact(mi) * 60_000_000_000
        + f64_to_i128_exact(s) * 1_000_000_000
        + f64_to_i128_exact(ms) * 1_000_000
        + f64_to_i128_exact(us) * 1_000
        + f64_to_i128_exact(ns)
}

/// `ToInternalDurationRecord`.
pub fn to_internal(f: &DurationFields) -> InternalDuration {
    InternalDuration::new(
        DateDuration {
            years: f[0] as i64,
            months: f[1] as i64,
            weeks: f[2] as i64,
            days: f[3] as i64,
        },
        time_duration_from_components(f[4], f[5], f[6], f[7], f[8], f[9]),
    )
}

/// `ToInternalDurationRecordWith24HourDays`.
pub fn to_internal_24h(f: &DurationFields) -> InternalDuration {
    let time = time_duration_from_components(f[4], f[5], f[6], f[7], f[8], f[9])
        + f64_to_i128_exact(f[3]) * NS_PER_DAY;
    InternalDuration::new(
        DateDuration {
            years: f[0] as i64,
            months: f[1] as i64,
            weeks: f[2] as i64,
            days: 0,
        },
        time,
    )
}

/// `ToDateDurationRecordWithoutTime`.
pub fn to_date_duration_without_time(f: &DurationFields) -> DateDuration {
    let internal = to_internal_24h(f);
    DateDuration {
        days: (internal.time / NS_PER_DAY) as i64,
        ..internal.date
    }
}

/// `AddTimeDuration` / `Add24HourDaysToTimeDuration` range check.
pub fn check_time_duration(d: i128) -> JsResult<i128> {
    if d.abs() > MAX_TIME_DURATION {
        return range_error("time duration out of range");
    }
    Ok(d)
}

/// `RoundTimeDurationToIncrement`.
pub fn round_time_duration_to_increment(
    d: i128,
    increment: i128,
    mode: RoundingMode,
) -> JsResult<i128> {
    check_time_duration(round_to_increment(d, increment, mode))
}

/// `RoundTimeDuration`.
pub fn round_time_duration(
    d: i128,
    increment: i128,
    unit: Unit,
    mode: RoundingMode,
) -> JsResult<i128> {
    round_time_duration_to_increment(d, unit.nanoseconds() * increment, mode)
}

/// `TotalTimeDuration`.
pub fn total_time_duration(d: i128, unit: Unit) -> f64 {
    ratio_to_f64(d, unit.nanoseconds())
}

/// Normalizes `-0` to `+0` so stored fields match `ℝ(𝔽(x))`.
pub fn norm(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// `TemporalDurationFromInternal`: returns the fields of a valid duration.
pub fn duration_from_internal(d: &InternalDuration, largest: Unit) -> JsResult<DurationFields> {
    let sign = d.time.signum();
    let mut ns = d.time.abs();
    let (mut days, mut hours, mut minutes, mut seconds, mut ms, mut us) =
        (0i128, 0i128, 0i128, 0i128, 0i128, 0i128);
    if largest <= Unit::Millisecond {
        us = ns / 1000;
        ns %= 1000;
        ms = us / 1000;
        us %= 1000;
    } else if largest == Unit::Microsecond {
        us = ns / 1000;
        ns %= 1000;
    }
    if largest <= Unit::Second {
        seconds = ms / 1000;
        ms %= 1000;
    }
    if largest <= Unit::Minute {
        minutes = seconds / 60;
        seconds %= 60;
    }
    if largest <= Unit::Hour {
        hours = minutes / 60;
        minutes %= 60;
    }
    if largest.is_date() {
        days = hours / 24;
        hours %= 24;
    }
    let fields = [
        d.date.years as f64,
        d.date.months as f64,
        d.date.weeks as f64,
        (i128::from(d.date.days) + days * sign) as f64,
        (hours * sign) as f64,
        (minutes * sign) as f64,
        (seconds * sign) as f64,
        (ms * sign) as f64,
        (us * sign) as f64,
        (ns * sign) as f64,
    ];
    create_duration_fields(fields)
}

/// The validation of `CreateTemporalDuration`.
pub fn create_duration_fields(fields: DurationFields) -> JsResult<DurationFields> {
    if !is_valid_duration(&fields) {
        return range_error("duration out of range");
    }
    Ok(fields.map(norm))
}

/// `TemporalDurationToString`.
pub fn duration_to_string(f: &DurationFields, precision: Precision) -> String {
    let sign = duration_sign(f);
    let mut date = String::new();
    for (v, c) in [(f[0], 'Y'), (f[1], 'M'), (f[2], 'W'), (f[3], 'D')] {
        if v != 0.0 {
            date.push_str(&format_integer(v.abs()));
            date.push(c);
        }
    }
    let mut time = String::new();
    for (v, c) in [(f[4], 'H'), (f[5], 'M')] {
        if v != 0.0 {
            time.push_str(&format_integer(v.abs()));
            time.push(c);
        }
    }
    let zero_minutes_and_higher = default_largest_unit(f) >= Unit::Second;
    let secs = time_duration_from_components(0.0, 0.0, f[6], f[7], f[8], f[9]);
    if secs != 0 || zero_minutes_and_higher || precision != Precision::Auto {
        let abs = secs.abs();
        time.push_str(&(abs / 1_000_000_000).to_string());
        time.push_str(&format_fraction((abs % 1_000_000_000) as i64, precision));
        time.push('S');
    }
    let mut out = String::new();
    if sign < 0 {
        out.push('-');
    }
    out.push('P');
    out.push_str(&date);
    if !time.is_empty() {
        out.push('T');
        out.push_str(&time);
    }
    out
}

/// Formats an integral `f64` as a decimal integer without exponent.
pub fn format_integer(v: f64) -> String {
    format!("{v:.0}")
}

// ---------------------------------------------------------------------------
// ISO calendar arithmetic
// ---------------------------------------------------------------------------

/// `CalendarDateAdd` for the ISO 8601 calendar.
pub fn calendar_date_add(date: IsoDate, d: &DateDuration, overflow: Overflow) -> JsResult<IsoDate> {
    let (y, m) = balance_year_month(date.year + d.years, i64::from(date.month) + d.months);
    let regulated = regulate_iso_date(y, f64::from(m), f64::from(date.day), overflow)?;
    let result = add_days_to_date(regulated, d.days + 7 * d.weeks);
    if !date_within_limits(result) {
        return range_error("date outside of the supported range");
    }
    Ok(result)
}

/// `CalendarDateUntil` for the ISO 8601 calendar.
pub fn calendar_date_until(one: IsoDate, two: IsoDate, largest: Unit) -> DateDuration {
    let sign = -compare_date(one, two);
    if sign == 0 {
        return DateDuration::default();
    }
    let sign64 = i64::from(sign);
    // Whether (year, month, day) surpasses `two` in the direction of `sign`.
    let surpasses = |y: i64, m: i32, d: i32| -> bool {
        sign * ordering_sign((y, m, d).cmp(&(two.year, two.month, two.day))) > 0
    };
    let mut years = 0i64;
    if largest == Unit::Year {
        let mut candidate = two.year - one.year;
        if surpasses(one.year + candidate, one.month, one.day) {
            candidate -= sign64;
        }
        years = candidate;
    }
    let mut months = 0i64;
    if largest <= Unit::Month {
        let y0 = one.year + years;
        let mut candidate =
            (two.year * 12 + i64::from(two.month)) - (y0 * 12 + i64::from(one.month));
        let (y, m) = balance_year_month(y0, i64::from(one.month) + candidate);
        if surpasses(y, m, one.day) {
            candidate -= sign64;
        }
        months = candidate;
    }
    let (y, m) = balance_year_month(one.year + years, i64::from(one.month) + months);
    let regulated = IsoDate::new(y, m, one.day.min(days_in_month(y, m)));
    let diff = date_epoch_days(two) - date_epoch_days(regulated);
    let weeks = if largest == Unit::Week { diff / 7 } else { 0 };
    DateDuration {
        years,
        months,
        weeks,
        days: diff - 7 * weeks,
    }
}

/// `DifferenceISODateTime`.
pub fn difference_date_time(a: IsoDateTime, b: IsoDateTime, largest: Unit) -> InternalDuration {
    let mut time = difference_time(a.time, b.time);
    let time_sign = time.signum() as i32;
    let date_sign = compare_date(a.date, b.date);
    let mut adjusted = b.date;
    if time_sign == date_sign {
        adjusted = add_days_to_date(adjusted, i64::from(time_sign));
        time -= i128::from(time_sign) * NS_PER_DAY;
    }
    let date_largest = Unit::Day.larger(largest);
    let mut dd = calendar_date_until(a.date, adjusted, date_largest);
    if largest != date_largest {
        time += i128::from(dd.days) * NS_PER_DAY;
        dd.days = 0;
    }
    InternalDuration::new(dd, time)
}

// ---------------------------------------------------------------------------
// Relative rounding (with an optional time zone)
// ---------------------------------------------------------------------------

/// The frame of reference for relative rounding: an optional time zone.
fn epoch_ns_for(tz: Option<&TimeZone>, dt: IsoDateTime) -> JsResult<i128> {
    match tz {
        None => Ok(utc_epoch_ns(dt)),
        Some(tz) => tz.epoch_ns_for(dt),
    }
}

struct NudgeWindow {
    r1: i64,
    start_ns: i128,
    end_ns: i128,
    start: DateDuration,
    end: DateDuration,
}

#[allow(clippy::too_many_arguments)]
fn compute_nudge_window(
    sign: i64,
    d: &InternalDuration,
    origin_ns: i128,
    dt: IsoDateTime,
    tz: Option<&TimeZone>,
    increment: i64,
    unit: Unit,
    additional_shift: bool,
) -> JsResult<NudgeWindow> {
    let trunc = |v: i64| {
        (round_to_increment(i128::from(v), i128::from(increment), RoundingMode::Trunc)) as i64
    };
    let (r1, _r2, start, end) = match unit {
        Unit::Year => {
            let years = trunc(d.date.years);
            let r1 = if additional_shift {
                years + increment * sign
            } else {
                years
            };
            let r2 = r1 + increment * sign;
            (
                r1,
                r2,
                DateDuration::new(r1, 0, 0, 0)?,
                DateDuration::new(r2, 0, 0, 0)?,
            )
        }
        Unit::Month => {
            let months = trunc(d.date.months);
            let r1 = if additional_shift {
                months + increment * sign
            } else {
                months
            };
            let r2 = r1 + increment * sign;
            (
                r1,
                r2,
                d.date.adjust(0, Some(0), Some(r1))?,
                d.date.adjust(0, Some(0), Some(r2))?,
            )
        }
        Unit::Week => {
            let years_months = d.date.adjust(0, Some(0), None)?;
            let weeks_start = calendar_date_add(dt.date, &years_months, Overflow::Constrain)?;
            let weeks_end = add_days_to_date(weeks_start, d.date.days);
            let until = calendar_date_until(weeks_start, weeks_end, Unit::Week);
            let weeks = trunc(d.date.weeks + until.weeks);
            let r1 = weeks;
            let r2 = weeks + increment * sign;
            (
                r1,
                r2,
                d.date.adjust(0, Some(r1), None)?,
                d.date.adjust(0, Some(r2), None)?,
            )
        }
        _ => {
            let days = trunc(d.date.days);
            let r1 = days;
            let r2 = days + increment * sign;
            (
                r1,
                r2,
                d.date.adjust(r1, None, None)?,
                d.date.adjust(r2, None, None)?,
            )
        }
    };
    // The specification shortcuts `r1 = 0` to the origin, which is only
    // correct when the whole start duration is zero (for example, it is not
    // when rounding P1M to weeks).
    let start_ns = if start == DateDuration::default() {
        origin_ns
    } else {
        let s = calendar_date_add(dt.date, &start, Overflow::Constrain)?;
        epoch_ns_for(tz, IsoDateTime::new(s, dt.time))?
    };
    let e = calendar_date_add(dt.date, &end, Overflow::Constrain)?;
    let end_ns = epoch_ns_for(tz, IsoDateTime::new(e, dt.time))?;
    Ok(NudgeWindow {
        r1,
        start_ns,
        end_ns,
        start,
        end,
    })
}

struct NudgeResult {
    duration: InternalDuration,
    nudged_ns: i128,
    expanded: bool,
}

#[allow(clippy::too_many_arguments)]
fn nudge_to_calendar_unit(
    sign: i64,
    d: &InternalDuration,
    origin_ns: i128,
    dest_ns: i128,
    dt: IsoDateTime,
    tz: Option<&TimeZone>,
    increment: i64,
    unit: Unit,
    mode: RoundingMode,
) -> JsResult<(NudgeResult, f64)> {
    let mut expanded = false;
    let mut w = compute_nudge_window(sign, d, origin_ns, dt, tz, increment, unit, false)?;
    let inside = if sign == 1 {
        w.start_ns <= dest_ns && dest_ns <= w.end_ns
    } else {
        w.end_ns <= dest_ns && dest_ns <= w.start_ns
    };
    if !inside {
        w = compute_nudge_window(sign, d, origin_ns, dt, tz, increment, unit, true)?;
        expanded = true;
    }
    let num = dest_ns - w.start_ns;
    let den = w.end_ns - w.start_ns;
    if den == 0 {
        return range_error("cannot round across a zero-length interval");
    }
    // total = r1 + num / den × increment × sign
    let total_num = i128::from(w.r1) * den + num * i128::from(increment) * i128::from(sign);
    let total = ratio_to_f64(total_num, den);
    let rounded_up = if num == den {
        true
    } else {
        // progress = num / den in [0, 1); compare as an unsigned rounding of
        // |r1| + progress × increment between |r1| and |r2|.
        let (pn, pd) = if den < 0 { (-num, -den) } else { (num, den) };
        let r1_quot = (w.r1.abs() / increment) & 1 == 1;
        round_up(r1_quot, pn, pd, mode.unsigned(sign < 0))
    };
    let result = if rounded_up {
        expanded = true;
        NudgeResult {
            duration: InternalDuration::new(w.end, 0),
            nudged_ns: w.end_ns,
            expanded,
        }
    } else {
        NudgeResult {
            duration: InternalDuration::new(w.start, 0),
            nudged_ns: w.start_ns,
            expanded,
        }
    };
    Ok((result, total))
}

#[allow(clippy::too_many_arguments)]
fn nudge_to_zoned_time(
    sign: i64,
    d: &InternalDuration,
    dt: IsoDateTime,
    tz: &TimeZone,
    increment: i64,
    unit: Unit,
    mode: RoundingMode,
) -> JsResult<NudgeResult> {
    let start = calendar_date_add(dt.date, &d.date, Overflow::Constrain)?;
    let end = add_days_to_date(start, sign);
    let start_ns = tz.epoch_ns_for(IsoDateTime::new(start, dt.time))?;
    let end_ns = tz.epoch_ns_for(IsoDateTime::new(end, dt.time))?;
    let day_span = end_ns - start_ns;
    let unit_len = unit.nanoseconds() * i128::from(increment);
    let mut rounded = round_time_duration_to_increment(d.time, unit_len, mode)?;
    let beyond = rounded - day_span;
    let (expanded, day_delta, nudged_ns) = if beyond.signum() != -(sign as i128) {
        rounded = round_time_duration_to_increment(beyond, unit_len, mode)?;
        (true, sign, end_ns + rounded)
    } else {
        (false, 0, start_ns + rounded)
    };
    let date = d.date.adjust(d.date.days + day_delta, None, None)?;
    Ok(NudgeResult {
        duration: InternalDuration::new(date, rounded),
        nudged_ns,
        expanded,
    })
}

fn nudge_to_day_or_time(
    d: &InternalDuration,
    dest_ns: i128,
    largest: Unit,
    increment: i64,
    smallest: Unit,
    mode: RoundingMode,
) -> JsResult<NudgeResult> {
    let time = d.time + i128::from(d.date.days) * NS_PER_DAY;
    let rounded = round_time_duration_to_increment(
        time,
        smallest.nanoseconds() * i128::from(increment),
        mode,
    )?;
    let diff = rounded - time;
    let whole_days = time / NS_PER_DAY;
    let rounded_whole_days = rounded / NS_PER_DAY;
    let day_delta = rounded_whole_days - whole_days;
    let expanded = day_delta.signum() == time.signum();
    let nudged_ns = dest_ns + diff;
    let (days, remainder) = if largest.is_date() {
        (
            rounded_whole_days,
            rounded - rounded_whole_days * NS_PER_DAY,
        )
    } else {
        (0, rounded)
    };
    let date = d.date.adjust(days as i64, None, None)?;
    Ok(NudgeResult {
        duration: InternalDuration::new(date, remainder),
        nudged_ns,
        expanded,
    })
}

#[allow(clippy::too_many_arguments)]
fn bubble_relative_duration(
    sign: i64,
    mut d: InternalDuration,
    nudged_ns: i128,
    dt: IsoDateTime,
    tz: Option<&TimeZone>,
    largest: Unit,
    smallest: Unit,
) -> JsResult<InternalDuration> {
    if smallest == largest {
        return Ok(d);
    }
    let mut idx = smallest as usize;
    while idx > largest as usize {
        idx -= 1;
        let unit = Unit::ALL[idx];
        if unit == Unit::Week && largest != Unit::Week {
            continue;
        }
        let end = match unit {
            Unit::Year => DateDuration::new(d.date.years + sign, 0, 0, 0)?,
            Unit::Month => d.date.adjust(0, Some(0), Some(d.date.months + sign))?,
            _ => d.date.adjust(0, Some(d.date.weeks + sign), None)?,
        };
        let end_date = calendar_date_add(dt.date, &end, Overflow::Constrain)?;
        let end_ns = epoch_ns_for(tz, IsoDateTime::new(end_date, dt.time))?;
        let beyond = nudged_ns - end_ns;
        if beyond.signum() != -(sign as i128) {
            d = InternalDuration::new(end, 0);
        } else {
            break;
        }
    }
    Ok(d)
}

/// `RoundRelativeDuration`.
#[allow(clippy::too_many_arguments)]
pub fn round_relative_duration(
    d: InternalDuration,
    origin_ns: i128,
    dest_ns: i128,
    dt: IsoDateTime,
    tz: Option<&TimeZone>,
    largest: Unit,
    increment: i64,
    smallest: Unit,
    mode: RoundingMode,
) -> JsResult<InternalDuration> {
    let irregular = smallest.is_calendar() || (tz.is_some() && smallest == Unit::Day);
    let sign = if d.sign() < 0 { -1 } else { 1 };
    let nudge = if irregular {
        nudge_to_calendar_unit(
            sign, &d, origin_ns, dest_ns, dt, tz, increment, smallest, mode,
        )?
        .0
    } else if let Some(tz) = tz {
        nudge_to_zoned_time(sign, &d, dt, tz, increment, smallest, mode)?
    } else {
        nudge_to_day_or_time(&d, dest_ns, largest, increment, smallest, mode)?
    };
    let mut out = nudge.duration;
    if nudge.expanded && smallest != Unit::Week {
        let start_unit = smallest.larger(Unit::Day);
        out = bubble_relative_duration(sign, out, nudge.nudged_ns, dt, tz, largest, start_unit)?;
    }
    Ok(out)
}

/// `TotalRelativeDuration`.
pub fn total_relative_duration(
    d: InternalDuration,
    origin_ns: i128,
    dest_ns: i128,
    dt: IsoDateTime,
    tz: Option<&TimeZone>,
    unit: Unit,
) -> JsResult<f64> {
    if unit.is_calendar() || (tz.is_some() && unit == Unit::Day) {
        let sign = if d.sign() < 0 { -1 } else { 1 };
        let (_, total) = nudge_to_calendar_unit(
            sign,
            &d,
            origin_ns,
            dest_ns,
            dt,
            tz,
            1,
            unit,
            RoundingMode::Trunc,
        )?;
        return Ok(total);
    }
    let time = d.time + i128::from(d.date.days) * NS_PER_DAY;
    Ok(total_time_duration(time, unit))
}

/// `DifferencePlainDateTimeWithRounding`.
pub fn difference_plain_date_time_with_rounding(
    a: IsoDateTime,
    b: IsoDateTime,
    largest: Unit,
    increment: i64,
    smallest: Unit,
    mode: RoundingMode,
) -> JsResult<InternalDuration> {
    if a == b {
        return Ok(InternalDuration::default());
    }
    if !date_time_within_limits(a) || !date_time_within_limits(b) {
        return range_error("date-time outside of the supported range");
    }
    let diff = difference_date_time(a, b, largest);
    if smallest == Unit::Nanosecond && increment == 1 {
        return Ok(diff);
    }
    round_relative_duration(
        diff,
        utc_epoch_ns(a),
        utc_epoch_ns(b),
        a,
        None,
        largest,
        increment,
        smallest,
        mode,
    )
}

/// `DifferencePlainDateTimeWithTotal`.
pub fn difference_plain_date_time_with_total(
    a: IsoDateTime,
    b: IsoDateTime,
    unit: Unit,
) -> JsResult<f64> {
    if a == b {
        return Ok(0.0);
    }
    if !date_time_within_limits(a) || !date_time_within_limits(b) {
        return range_error("date-time outside of the supported range");
    }
    let diff = difference_date_time(a, b, unit);
    if unit == Unit::Nanosecond {
        return Ok(diff.time as f64);
    }
    total_relative_duration(diff, utc_epoch_ns(a), utc_epoch_ns(b), a, None, unit)
}

// ---------------------------------------------------------------------------
// Zoned arithmetic
// ---------------------------------------------------------------------------

/// `AddInstant`.
pub fn add_instant(ns: i128, d: i128) -> JsResult<i128> {
    let r = ns + d;
    if !is_valid_epoch_ns(r) {
        return range_error("instant outside of the supported range");
    }
    Ok(r)
}

/// `AddZonedDateTime`.
pub fn add_zoned_date_time(
    ns: i128,
    tz: &TimeZone,
    d: &InternalDuration,
    overflow: Overflow,
) -> JsResult<i128> {
    if d.date.sign() == 0 {
        return add_instant(ns, d.time);
    }
    let dt = tz.date_time_for(ns);
    let added = calendar_date_add(dt.date, &d.date, overflow)?;
    let intermediate = IsoDateTime::new(added, dt.time);
    if !date_time_within_limits(intermediate) {
        return range_error("date-time outside of the supported range");
    }
    let intermediate_ns = tz.epoch_ns_for(intermediate)?;
    add_instant(intermediate_ns, d.time)
}

/// `DifferenceZonedDateTime`.
pub fn difference_zoned_date_time(
    ns1: i128,
    ns2: i128,
    tz: &TimeZone,
    largest: Unit,
) -> JsResult<InternalDuration> {
    if ns1 == ns2 {
        return Ok(InternalDuration::default());
    }
    let start = tz.date_time_for(ns1);
    let end = tz.date_time_for(ns2);
    if start.date == end.date {
        return Ok(InternalDuration::new(DateDuration::default(), ns2 - ns1));
    }
    let sign: i64 = if ns2 - ns1 < 0 { 1 } else { -1 };
    let max_correction = if sign == -1 { 2 } else { 1 };
    let mut correction = 0;
    let mut time = difference_time(start.time, end.time);
    if time.signum() as i64 == sign {
        correction += 1;
    }
    let mut intermediate = IsoDateTime::new(end.date, start.time);
    let mut success = false;
    while correction <= max_correction && !success {
        let date = add_days_to_date(end.date, correction * sign);
        intermediate = IsoDateTime::new(date, start.time);
        let intermediate_ns = tz.epoch_ns_for(intermediate)?;
        time = ns2 - intermediate_ns;
        if time.signum() as i64 != sign {
            success = true;
        }
        correction += 1;
    }
    let date_largest = largest.larger(Unit::Day);
    let dd = calendar_date_until(start.date, intermediate.date, date_largest);
    Ok(InternalDuration::new(dd, time))
}

/// `DifferenceInstant`.
pub fn difference_instant(
    ns1: i128,
    ns2: i128,
    increment: i64,
    smallest: Unit,
    mode: RoundingMode,
) -> InternalDuration {
    let t = round_to_increment(
        ns2 - ns1,
        smallest.nanoseconds() * i128::from(increment),
        mode,
    );
    InternalDuration::new(DateDuration::default(), t)
}

/// `DifferenceZonedDateTimeWithRounding`.
#[allow(clippy::too_many_arguments)]
pub fn difference_zoned_date_time_with_rounding(
    ns1: i128,
    ns2: i128,
    tz: &TimeZone,
    largest: Unit,
    increment: i64,
    smallest: Unit,
    mode: RoundingMode,
) -> JsResult<InternalDuration> {
    if !largest.is_date() {
        return Ok(difference_instant(ns1, ns2, increment, smallest, mode));
    }
    let diff = difference_zoned_date_time(ns1, ns2, tz, largest)?;
    if smallest == Unit::Nanosecond && increment == 1 {
        return Ok(diff);
    }
    let dt = tz.date_time_for(ns1);
    round_relative_duration(
        diff,
        ns1,
        ns2,
        dt,
        Some(tz),
        largest,
        increment,
        smallest,
        mode,
    )
}

/// `DifferenceZonedDateTimeWithTotal`.
pub fn difference_zoned_date_time_with_total(
    ns1: i128,
    ns2: i128,
    tz: &TimeZone,
    unit: Unit,
) -> JsResult<f64> {
    if !unit.is_date() {
        return Ok(total_time_duration(ns2 - ns1, unit));
    }
    let diff = difference_zoned_date_time(ns1, ns2, tz, unit)?;
    let dt = tz.date_time_for(ns1);
    total_relative_duration(diff, ns1, ns2, dt, Some(tz), unit)
}
