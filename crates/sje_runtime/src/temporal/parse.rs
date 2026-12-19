//! Parsers for the RFC 9557 / ISO 8601 grammar of Temporal strings.

use super::math::{DurationFields, Time, create_duration_fields, is_valid_iso_date, range_error};
use crate::error::JsResult;

/// A goal symbol of `ParseISODateTime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// `TemporalDateTimeString[~Zoned]`.
    DateTime,
    /// `TemporalDateTimeString[+Zoned]`.
    ZonedDateTime,
    /// `TemporalInstantString`.
    Instant,
    /// `TemporalTimeString`.
    Time,
    /// `TemporalMonthDayString`.
    MonthDay,
    /// `TemporalYearMonthString`.
    YearMonth,
}

/// All goal symbols, in the order used by `ParseTemporalCalendarString` and
/// `ParseTemporalTimeZoneString`.
pub const ALL_FORMATS: [Format; 6] = [
    Format::ZonedDateTime,
    Format::DateTime,
    Format::Instant,
    Format::Time,
    Format::MonthDay,
    Format::YearMonth,
];

/// A parsed `UTCOffset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedOffset {
    /// The offset in nanoseconds.
    pub ns: i64,
    /// Whether the offset had a seconds component.
    pub has_seconds: bool,
}

/// An ISO Date-Time Parse Record.
#[derive(Clone, Debug, Default)]
pub struct ParseResult {
    pub year: Option<i64>,
    pub month: i32,
    pub day: i32,
    /// `None` means start-of-day.
    pub time: Option<Time>,
    pub z: bool,
    pub offset: Option<ParsedOffset>,
    pub tz_annotation: Option<String>,
    pub calendar: Option<String>,
}

/// A parsed time zone identifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimeZoneId {
    Name(String),
    Offset(i32),
}

struct Cursor<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Cursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            s: s.as_bytes(),
            i: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn peek_at(&self, n: usize) -> Option<u8> {
        self.s.get(self.i + n).copied()
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn eat_any(&mut self, set: &[u8]) -> Option<u8> {
        let c = self.peek()?;
        if set.contains(&c) {
            self.i += 1;
            Some(c)
        } else {
            None
        }
    }

    fn at_end(&self) -> bool {
        self.i == self.s.len()
    }

    fn digits(&mut self, n: usize) -> Option<i64> {
        let end = self.i + n;
        if end > self.s.len() || !self.s[self.i..end].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let mut v = 0i64;
        for &c in &self.s[self.i..end] {
            v = v * 10 + i64::from(c - b'0');
        }
        self.i = end;
        Some(v)
    }

    fn is_digit(&self) -> bool {
        self.peek().is_some_and(|c| c.is_ascii_digit())
    }
}

/// `DateYear`.
fn date_year(c: &mut Cursor<'_>) -> Option<i64> {
    if let Some(sign) = c.eat_any(b"+-") {
        let v = c.digits(6)?;
        if sign == b'-' && v == 0 {
            return None;
        }
        Some(if sign == b'-' { -v } else { v })
    } else {
        c.digits(4)
    }
}

/// `DateMonth`.
fn date_month(c: &mut Cursor<'_>) -> Option<i32> {
    let m = c.digits(2)?;
    (1..=12).contains(&m).then_some(m as i32)
}

/// `DateDay`.
fn date_day(c: &mut Cursor<'_>) -> Option<i32> {
    let d = c.digits(2)?;
    (1..=31).contains(&d).then_some(d as i32)
}

fn is_valid_month_day(month: i32, day: i32) -> bool {
    match month {
        2 => day <= 29,
        4 | 6 | 9 | 11 => day <= 30,
        _ => true,
    }
}

/// `Date`: `DateSpec[+Extended]` or `DateSpec[~Extended]`.
fn date_spec(c: &mut Cursor<'_>) -> Option<(i64, i32, i32)> {
    let year = date_year(c)?;
    let extended = c.eat(b'-');
    let month = date_month(c)?;
    if extended && !c.eat(b'-') {
        return None;
    }
    let day = date_day(c)?;
    if !is_valid_month_day(month, day) || !is_valid_iso_date(year, month.into(), day.into()) {
        return None;
    }
    Some((year, month, day))
}

/// `TemporalDecimalFraction`: returns the digits.
fn fraction<'a>(c: &mut Cursor<'a>) -> Option<Option<&'a [u8]>> {
    if c.eat_any(b".,").is_none() {
        return Some(None);
    }
    let start = c.i;
    while c.is_digit() {
        c.i += 1;
    }
    let len = c.i - start;
    if len == 0 || len > 9 {
        return None;
    }
    Some(Some(&c.s[start..c.i]))
}

/// Converts fraction digits to nanoseconds.
fn fraction_ns(digits: &[u8]) -> i64 {
    let mut v = 0i64;
    for i in 0..9 {
        v = v * 10 + digits.get(i).map_or(0, |d| i64::from(d - b'0'));
    }
    v
}

fn hour(c: &mut Cursor<'_>) -> Option<i64> {
    let h = c.digits(2)?;
    (h <= 23).then_some(h)
}

fn minute_second(c: &mut Cursor<'_>) -> Option<i64> {
    let m = c.digits(2)?;
    (m <= 59).then_some(m)
}

/// `Time`: `TimeSpec[+Extended]` or `TimeSpec[~Extended]`.
fn time_spec(c: &mut Cursor<'_>) -> Option<Time> {
    let h = hour(c)?;
    let mut t = Time {
        hour: h as i32,
        ..Time::MIDNIGHT
    };
    let extended = c.peek() == Some(b':');
    if extended {
        c.i += 1;
    } else if !c.is_digit() {
        return Some(t);
    }
    t.minute = minute_second(c)? as i32;
    let has_seconds = if extended { c.eat(b':') } else { c.is_digit() };
    if !has_seconds {
        return Some(t);
    }
    let s = c.digits(2)?;
    if s > 60 {
        return None;
    }
    t.second = s.min(59) as i32;
    if let Some(f) = fraction(c)? {
        let ns = fraction_ns(f);
        t.millisecond = (ns / 1_000_000) as i32;
        t.microsecond = (ns / 1000 % 1000) as i32;
        t.nanosecond = (ns % 1000) as i32;
    }
    Some(t)
}

/// `UTCOffset[SubMinutePrecision]`.
fn utc_offset(c: &mut Cursor<'_>, sub_minute: bool) -> Option<ParsedOffset> {
    let sign = c.eat_any(b"+-")?;
    let h = hour(c)?;
    let mut ns = h * 3_600_000_000_000;
    let mut has_seconds = false;
    let extended = c.peek() == Some(b':');
    if extended {
        c.i += 1;
    }
    if extended || c.is_digit() {
        ns += minute_second(c)? * 60_000_000_000;
        let more = if extended {
            c.peek() == Some(b':')
        } else {
            c.is_digit()
        };
        if sub_minute && more {
            if extended {
                c.i += 1;
            }
            ns += minute_second(c)? * 1_000_000_000;
            has_seconds = true;
            if let Some(f) = fraction(c)? {
                ns += fraction_ns(f);
            }
        }
    }
    Some(ParsedOffset {
        ns: if sign == b'-' { -ns } else { ns },
        has_seconds,
    })
}

fn is_tz_leading(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'.' || b == b'_'
}

fn is_tz_char(b: u8) -> bool {
    is_tz_leading(b) || b.is_ascii_digit() || b == b'-' || b == b'+'
}

/// `TimeZoneIANAName` over a whole string.
fn is_iana_name(s: &[u8]) -> bool {
    !s.is_empty()
        && s.split(|&b| b == b'/').all(|comp| {
            !comp.is_empty() && is_tz_leading(comp[0]) && comp[1..].iter().all(|&b| is_tz_char(b))
        })
}

/// `ParseTimeZoneIdentifier`, returning `None` on a syntax error.
pub fn parse_time_zone_identifier(s: &str) -> Option<TimeZoneId> {
    if is_iana_name(s.as_bytes()) {
        return Some(TimeZoneId::Name(s.to_owned()));
    }
    let mut c = Cursor::new(s);
    let off = utc_offset(&mut c, false)?;
    if !c.at_end() {
        return None;
    }
    Some(TimeZoneId::Offset((off.ns / 60_000_000_000) as i32))
}

/// `ParseDateTimeUTCOffset` syntax check: `UTCOffset[+SubMinutePrecision]`.
pub fn parse_utc_offset(s: &str) -> Option<ParsedOffset> {
    let mut c = Cursor::new(s);
    let off = utc_offset(&mut c, true)?;
    c.at_end().then_some(off)
}

fn is_annotation_value(s: &[u8]) -> bool {
    !s.is_empty()
        && s.split(|&b| b == b'-')
            .all(|comp| !comp.is_empty() && comp.iter().all(u8::is_ascii_alphanumeric))
}

fn is_annotation_key(s: &[u8]) -> bool {
    !s.is_empty()
        && (s[0].is_ascii_lowercase() || s[0] == b'_')
        && s[1..]
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

#[derive(Default)]
struct Annotations {
    tz: Option<String>,
    /// `(key, value, critical)` of each `Annotation`.
    items: Vec<(String, String, bool)>,
}

/// `TimeZoneAnnotation? Annotations?` followed by the end of the string.
fn annotations(c: &mut Cursor<'_>, tz_required: bool) -> Option<Annotations> {
    let mut out = Annotations::default();
    let mut first = true;
    while c.eat(b'[') {
        let critical = c.eat(b'!');
        let start = c.i;
        while c.peek().is_some_and(|b| b != b']') {
            c.i += 1;
        }
        if !c.eat(b']') {
            return None;
        }
        let body = &c.s[start..c.i - 1];
        if let Some(eq) = body.iter().position(|&b| b == b'=') {
            let (key, value) = (&body[..eq], &body[eq + 1..]);
            if !is_annotation_key(key) || !is_annotation_value(value) {
                return None;
            }
            out.items.push((
                String::from_utf8_lossy(key).into_owned(),
                String::from_utf8_lossy(value).into_owned(),
                critical,
            ));
        } else {
            if !first {
                return None;
            }
            let id = std::str::from_utf8(body).ok()?;
            parse_time_zone_identifier(id)?;
            out.tz = Some(id.to_owned());
        }
        first = false;
    }
    if !c.at_end() || (tz_required && out.tz.is_none()) {
        return None;
    }
    Some(out)
}

struct Syntax {
    result: ParseResult,
    annotations: Annotations,
    year_month_without_day: bool,
    month_day_without_year: bool,
}

fn date_time_offset(c: &mut Cursor<'_>, allow_z: bool, r: &mut ParseResult) -> Option<()> {
    if allow_z && c.eat_any(b"Zz").is_some() {
        r.z = true;
    } else if matches!(c.peek(), Some(b'+' | b'-')) {
        r.offset = Some(utc_offset(c, true)?);
    }
    Some(())
}

/// `AnnotatedDateTime[Zoned, TimeRequired]`.
fn annotated_date_time(s: &str, zoned: bool, time_required: bool) -> Option<Syntax> {
    let mut c = Cursor::new(s);
    let (year, month, day) = date_spec(&mut c)?;
    let mut r = ParseResult {
        year: Some(year),
        month,
        day,
        ..ParseResult::default()
    };
    if c.eat_any(b"Tt ").is_some() {
        r.time = Some(time_spec(&mut c)?);
        date_time_offset(&mut c, zoned, &mut r)?;
    } else if time_required {
        return None;
    }
    let annotations = annotations(&mut c, zoned)?;
    Some(Syntax {
        result: r,
        annotations,
        year_month_without_day: false,
        month_day_without_year: false,
    })
}

/// `TemporalInstantString`.
fn instant_string(s: &str) -> Option<Syntax> {
    let mut c = Cursor::new(s);
    let (year, month, day) = date_spec(&mut c)?;
    c.eat_any(b"Tt ")?;
    let mut r = ParseResult {
        year: Some(year),
        month,
        day,
        time: Some(time_spec(&mut c)?),
        ..ParseResult::default()
    };
    date_time_offset(&mut c, true, &mut r)?;
    if !r.z && r.offset.is_none() {
        return None;
    }
    let annotations = annotations(&mut c, false)?;
    Some(Syntax {
        result: r,
        annotations,
        year_month_without_day: false,
        month_day_without_year: false,
    })
}

/// `DateSpecMonthDay` over a whole string.
fn month_day_spec(c: &mut Cursor<'_>) -> Option<(i32, i32)> {
    if c.peek() == Some(b'-') && c.peek_at(1) == Some(b'-') {
        c.i += 2;
    }
    let month = date_month(c)?;
    c.eat(b'-');
    let day = date_day(c)?;
    is_valid_month_day(month, day).then_some((month, day))
}

/// `DateSpecYearMonth`.
fn year_month_spec(c: &mut Cursor<'_>) -> Option<(i64, i32)> {
    let year = date_year(c)?;
    c.eat(b'-');
    let month = date_month(c)?;
    Some((year, month))
}

fn whole<T>(s: &str, f: impl FnOnce(&mut Cursor<'_>) -> Option<T>) -> bool {
    let mut c = Cursor::new(s);
    f(&mut c).is_some() && c.at_end()
}

/// `AnnotatedTime`.
fn annotated_time(s: &str) -> Option<Syntax> {
    let mut c = Cursor::new(s);
    let designator = c.eat_any(b"Tt").is_some();
    let mut r = ParseResult {
        time: Some(time_spec(&mut c)?),
        month: 1,
        day: 1,
        ..ParseResult::default()
    };
    date_time_offset(&mut c, false, &mut r)?;
    if !designator {
        let text = &s[..c.i];
        if whole(text, month_day_spec) || whole(text, year_month_spec) {
            return None;
        }
    }
    let annotations = annotations(&mut c, false)?;
    Some(Syntax {
        result: r,
        annotations,
        year_month_without_day: false,
        month_day_without_year: false,
    })
}

fn annotated_month_day(s: &str) -> Option<Syntax> {
    let mut c = Cursor::new(s);
    let (month, day) = month_day_spec(&mut c)?;
    let annotations = annotations(&mut c, false)?;
    Some(Syntax {
        result: ParseResult {
            month,
            day,
            ..ParseResult::default()
        },
        annotations,
        year_month_without_day: false,
        month_day_without_year: true,
    })
}

fn annotated_year_month(s: &str) -> Option<Syntax> {
    let mut c = Cursor::new(s);
    let (year, month) = year_month_spec(&mut c)?;
    let annotations = annotations(&mut c, false)?;
    Some(Syntax {
        result: ParseResult {
            year: Some(year),
            month,
            day: 1,
            ..ParseResult::default()
        },
        annotations,
        year_month_without_day: true,
        month_day_without_year: false,
    })
}

fn parse_goal(s: &str, goal: Format) -> Option<Syntax> {
    match goal {
        Format::DateTime => annotated_date_time(s, false, false),
        Format::ZonedDateTime => annotated_date_time(s, true, false),
        Format::Instant => instant_string(s),
        Format::Time => annotated_time(s).or_else(|| annotated_date_time(s, false, true)),
        Format::MonthDay => annotated_month_day(s).or_else(|| annotated_date_time(s, false, false)),
        Format::YearMonth => {
            annotated_year_month(s).or_else(|| annotated_date_time(s, false, false))
        }
    }
}

/// `ParseISODateTime`.
pub fn parse_iso_date_time(s: &str, formats: &[Format]) -> JsResult<ParseResult> {
    let Some(syntax) = formats.iter().find_map(|&goal| parse_goal(s, goal)) else {
        return range_error("invalid ISO 8601 string");
    };
    let mut result = syntax.result;
    let mut calendar_was_critical = false;
    for (key, value, critical) in syntax.annotations.items {
        if key == "u-ca" {
            if result.calendar.is_none() {
                result.calendar = Some(value);
                calendar_was_critical = critical;
            } else if critical || calendar_was_critical {
                return range_error("conflicting calendar annotations");
            }
        } else if critical {
            return range_error("unknown critical annotation");
        }
    }
    let non_iso = result
        .calendar
        .as_deref()
        .is_some_and(|c| !c.eq_ignore_ascii_case("iso8601"));
    if (syntax.year_month_without_day || syntax.month_day_without_year) && non_iso {
        return range_error("calendar requires a full date");
    }
    result.tz_annotation = syntax.annotations.tz;
    Ok(result)
}

/// `ParseTemporalTimeZoneString`.
pub fn parse_time_zone_string(s: &str) -> JsResult<TimeZoneId> {
    if let Some(id) = parse_time_zone_identifier(s) {
        return Ok(id);
    }
    let result = parse_iso_date_time(s, &ALL_FORMATS)?;
    if let Some(annotation) = result.tz_annotation {
        return match parse_time_zone_identifier(&annotation) {
            Some(id) => Ok(id),
            None => range_error("invalid time zone annotation"),
        };
    }
    if result.z {
        return Ok(TimeZoneId::Name("UTC".to_owned()));
    }
    if let Some(off) = result.offset {
        if off.has_seconds {
            return range_error("time zone offset must not have seconds");
        }
        return Ok(TimeZoneId::Offset((off.ns / 60_000_000_000) as i32));
    }
    range_error("string has no time zone")
}

/// `ParseTemporalCalendarString`.
pub fn parse_calendar_string(s: &str) -> JsResult<String> {
    if let Ok(result) = parse_iso_date_time(s, &ALL_FORMATS) {
        return Ok(result.calendar.unwrap_or_else(|| "iso8601".to_owned()));
    }
    if is_annotation_value(s.as_bytes()) {
        return Ok(s.to_owned());
    }
    range_error("invalid calendar")
}

/// The `MonthCode` grammar: returns `(month number, is leap month)`.
pub fn parse_month_code(s: &str) -> Option<(u32, bool)> {
    let b = s.as_bytes();
    if !(b.len() == 3 || b.len() == 4) || b[0] != b'M' {
        return None;
    }
    if !b[1].is_ascii_digit() || !b[2].is_ascii_digit() {
        return None;
    }
    let n = u32::from(b[1] - b'0') * 10 + u32::from(b[2] - b'0');
    let leap = b.len() == 4;
    if leap && b[3] != b'L' {
        return None;
    }
    if n == 0 && !leap {
        return None;
    }
    Some((n, leap))
}

/// Digits and an optional fraction of a duration component.
struct DurationPart<'a> {
    digits: &'a [u8],
    fraction: Option<&'a [u8]>,
    designator: u8,
}

fn duration_part<'a>(c: &mut Cursor<'a>) -> Option<DurationPart<'a>> {
    let start = c.i;
    while c.is_digit() {
        c.i += 1;
    }
    if c.i == start {
        return None;
    }
    let digits = &c.s[start..c.i];
    let fraction = fraction(c)?;
    let designator = c.peek()?.to_ascii_uppercase();
    c.i += 1;
    Some(DurationPart {
        digits,
        fraction,
        designator,
    })
}

fn digits_to_f64(d: &[u8]) -> f64 {
    if d.is_empty() {
        return 0.0;
    }
    std::str::from_utf8(d)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(f64::INFINITY)
}

/// `ParseTemporalDurationString`.
pub fn parse_duration(s: &str) -> JsResult<DurationFields> {
    parse_duration_syntax(s).map_or_else(
        || range_error("invalid duration string"),
        create_duration_fields,
    )
}

fn parse_duration_syntax(s: &str) -> Option<DurationFields> {
    let mut c = Cursor::new(s);
    let negative = c.eat_any(b"+-") == Some(b'-');
    c.eat_any(b"Pp")?;
    let mut fields = [0.0f64; 10];
    let mut any = false;
    // Date part: Y, M, W, D in order, integers only.
    let mut next_date = 0;
    while c.is_digit() {
        let part = duration_part(&mut c)?;
        let idx = match part.designator {
            b'Y' => 0,
            b'M' => 1,
            b'W' => 2,
            b'D' => 3,
            _ => return None,
        };
        if idx < next_date || part.fraction.is_some() {
            return None;
        }
        next_date = idx + 1;
        fields[idx] = digits_to_f64(part.digits);
        any = true;
    }
    if c.eat_any(b"Tt").is_some() {
        let mut next_time = 4;
        let mut time_any = false;
        // Exact fractional nanoseconds carried down from a fractional unit.
        let mut fraction_ns: Option<i128> = None;
        while !c.at_end() {
            if fraction_ns.is_some() {
                return None;
            }
            let part = duration_part(&mut c)?;
            let idx = match part.designator {
                b'H' => 4,
                b'M' => 5,
                b'S' => 6,
                _ => return None,
            };
            if idx < next_time {
                return None;
            }
            next_time = idx + 1;
            fields[idx] = digits_to_f64(part.digits);
            if let Some(f) = part.fraction {
                let unit_ns: i128 = match idx {
                    4 => 3_600_000_000_000,
                    5 => 60_000_000_000,
                    _ => 1_000_000_000,
                };
                let mut num = 0i128;
                for &d in f {
                    num = num * 10 + i128::from(d - b'0');
                }
                let scale = 10i128.pow(f.len() as u32);
                fraction_ns = Some(num * unit_ns / scale);
            }
            time_any = true;
        }
        if !time_any {
            return None;
        }
        if let Some(mut ns) = fraction_ns {
            // Distribute the exact fraction over the smaller units.
            let last = next_time - 1;
            for (idx, len) in [
                (5, 60_000_000_000i128),
                (6, 1_000_000_000),
                (7, 1_000_000),
                (8, 1_000),
                (9, 1),
            ] {
                if idx > last {
                    fields[idx] = (ns / len) as f64;
                    ns %= len;
                }
            }
        }
        any = true;
    }
    if !any || !c.at_end() {
        return None;
    }
    if negative {
        for f in &mut fields {
            *f = -*f;
        }
    }
    Some(fields)
}
