//! Complete ECMAScript 2025/2026 standard built-ins:
//! - Full `Date` constructor, UTC/local calendar getters/setters, ISO/UTC formatting, `Date.parse`/`Date.UTC`
//! - Extended `Math` (`acosh`/`asinh`/`atanh`/`cosh`/`sinh`/`tanh`/`expm1`/`log1p`/`f16round`/`sumPrecise`)
//! - Extended `Array` (`flatMap`, `copyWithin`, `findLast`, `findLastIndex`, `toReversed`, `toSorted`, `toSpliced`, `with`, `Array.fromAsync`)
//! - Extended `String` (`String.raw`, `isWellFormed`, `toWellFormed`, `normalize`, `localeCompare`, `valueOf`)
//! - Extended `Number`/`Boolean`, `Map.groupBy`, `Map.prototype.{getOrInsert,getOrInsertComputed}`, ES2025 `Set` methods
//! - `Error` and NativeError constructors with `{ cause }`, `Error.isError`, global URI functions, `Function.prototype.{bind,toString}`, `JSON.rawJSON`/`JSON.isRawJSON`, reviver/replacer

use std::time::{SystemTime, UNIX_EPOCH};

use jiff::{Timestamp, tz::TimeZone};
use sje_value::{JsValue, ObjId, StrId};
use unicode_normalization::UnicodeNormalization;

use crate::{
    array_proto,
    binary::{f16_bits_to_f64, f64_to_f16_bits},
    error::{JsError, JsResult},
    exotic::{BoundFunctionState, ExoticObject, IteratorRecord},
    heap::{Heap, JsInvoker, JsSet, NativeCallSlots, NativeFn, PropKey},
    json::{JsonParseNode, JsonSource, json_parse, write_json_string},
    ops::PrimitiveHint,
};

const MAX_TIME_MS: f64 = 8.64e15;

/// Installs all extended ECMAScript 2025/2026 built-ins onto `heap`.
#[cold]
pub fn install_extended_builtins(heap: &mut Heap) {
    install_full_date(heap);
    install_extended_math(heap);
    install_extended_array(heap);
    install_extended_string(heap);
    install_extended_number_and_boolean(heap);
    install_extended_map_and_set(heap);
    install_extended_errors_and_uri(heap);
    install_extended_function_and_json(heap);
}

#[inline(always)]
fn install_method(
    heap: &mut Heap,
    obj: ObjId,
    name: &str,
    arity: u16,
    func: NativeFn,
) -> sje_value::NativeFnId {
    heap.install_method(obj, name, arity, func)
}

// ============================================================================
// Full Date Built-in (Howard Hinnant exact Gregorian civil calendar math)
// ============================================================================

// JavaScript Date has a wider range than Jiff. Use UTC outside the range
// for which the host time zone can supply an offset.
pub(crate) fn local_time(ms: f64) -> f64 {
    let Ok(instant) = Timestamp::from_millisecond(ms as i64) else {
        return ms;
    };
    ms + f64::from(TimeZone::system().to_offset(instant).seconds()) * 1000.0
}

pub(crate) fn utc_from_local(ms: f64) -> f64 {
    if !ms.is_finite() {
        return f64::NAN;
    }
    let Ok(wall) = Timestamp::from_millisecond(ms as i64) else {
        return time_clip(ms);
    };
    // Compatible disambiguation selects the earlier instant in a fold and
    // advances by the gap when the local time does not exist.
    TimeZone::system()
        .to_timestamp(TimeZone::UTC.to_datetime(wall))
        .map_or(f64::NAN, |ts| ts.as_millisecond() as f64)
}

fn now_epoch_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as f64)
        .unwrap_or(0.0)
}

#[inline]
fn time_clip(ms: f64) -> f64 {
    if !ms.is_finite() || ms.abs() > MAX_TIME_MS {
        f64::NAN
    } else {
        let t = ms.trunc();
        if t == 0.0 { 0.0 } else { t }
    }
}

/// Converts Gregorian `(year, month 1..=12, day 1..=31)` to days since 1970-01-01.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Converts days since 1970-01-01 to `(year, month 0..=11, day 1..=31)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + i64::from(m <= 2);
    (year, (m - 1) as u32, d as u32)
}

type DateParts = (i64, u32, u32, u32, u32, u32, u32, u32);

pub(crate) fn decompose_ms(ms: f64) -> Option<DateParts> {
    if !ms.is_finite() {
        return None;
    }
    let total_ms = ms.trunc() as i64;
    let days = total_ms.div_euclid(86_400_000);
    let rem = total_ms.rem_euclid(86_400_000) as u32;
    let (year, month, day) = civil_from_days(days);
    let weekday = (days + 4).rem_euclid(7) as u32; // 1970-01-01 was Thursday (4)
    let hour = rem / 3_600_000;
    let rem = rem % 3_600_000;
    let min = rem / 60_000;
    let rem = rem % 60_000;
    let sec = rem / 1_000;
    let msec = rem % 1_000;
    Some((year, month, day, weekday, hour, min, sec, msec))
}

pub(crate) fn make_date_ms(
    year: f64,
    month: f64,
    day: f64,
    hour: f64,
    min: f64,
    sec: f64,
    ms: f64,
) -> f64 {
    if !year.is_finite()
        || !month.is_finite()
        || !day.is_finite()
        || !hour.is_finite()
        || !min.is_finite()
        || !sec.is_finite()
        || !ms.is_finite()
    {
        return f64::NAN;
    }
    let y = year.trunc() as i64;
    let m = month.trunc() as i64;
    let ym = y + m.div_euclid(12);
    let mm = m.rem_euclid(12) + 1;
    let base_day = days_from_civil(ym, mm, 1) as f64 + (day.trunc() - 1.0);
    let day_ms = base_day * 86_400_000.0
        + hour.trunc() * 3_600_000.0
        + min.trunc() * 60_000.0
        + sec.trunc() * 1_000.0
        + ms.trunc();
    time_clip(day_ms)
}

/// Parses a `Date.parse` string: the ISO 8601 date time string format, then the legacy layouts
/// of `parse_legacy_date_string`.
fn parse_date_string(s: &str) -> f64 {
    let iso = parse_iso_date_string(s);
    if !iso.is_nan() {
        return iso;
    }
    parse_legacy_date_string(s).unwrap_or(f64::NAN)
}

/// Parses ISO 8601 date strings (e.g. `2026-12-18`, `2026-12-18T12:34:56.789Z`, `+02:00`).
fn parse_iso_date_string(s: &str) -> f64 {
    let s = s.trim();
    if s.is_empty() {
        return f64::NAN;
    }
    // Parse YYYY[-MM[-DD]][THH:mm[:ss[.sss]][Z|±HH:mm]]
    let (date_part, time_part) = match s.find(['T', 't', ' ']) {
        Some(idx) => (&s[..idx], Some(&s[idx + 1..])),
        None => (s, None),
    };
    // A space separates the zone from the clock in `2021-06-15 10:00:00 +0900`; join them.
    let joined_time;
    let time_part = match time_part {
        Some(tp) if s.as_bytes()[date_part.len()] == b' ' => match tp.rsplit_once(' ') {
            Some((clock, zone)) if zone.starts_with(['Z', 'z', '+', '-']) => {
                joined_time = format!("{}{zone}", clock.trim_end());
                Some(joined_time.as_str())
            }
            _ => Some(tp),
        },
        other => other,
    };
    let mut sign = 1i64;
    let dp = if let Some(rest) = date_part.strip_prefix('-') {
        sign = -1;
        rest
    } else if let Some(rest) = date_part.strip_prefix('+') {
        rest
    } else {
        date_part
    };
    let dparts: Vec<&str> = dp.split('-').collect();
    if dparts.is_empty() || dparts.len() > 3 {
        return f64::NAN;
    }
    let Ok(year_abs) = dparts[0].parse::<i64>() else {
        return f64::NAN;
    };
    if sign < 0 && year_abs == 0 {
        // `-000000` is not a valid expanded year.
        return f64::NAN;
    }
    let year = sign * year_abs;
    let month: i64 = if dparts.len() >= 2 {
        match dparts[1].parse::<i64>() {
            Ok(v) if (1..=12).contains(&v) => v - 1,
            _ => return f64::NAN,
        }
    } else {
        0
    };
    let day: i64 = if dparts.len() == 3 {
        match dparts[2].parse::<i64>() {
            Ok(v) if (1..=31).contains(&v) => v,
            _ => return f64::NAN,
        }
    } else {
        1
    };

    // Only the padded `YYYY-MM-DD` form is a UTC date-only string; `2021-6-15` is read as
    // local time, as other engines do.
    let padded = dparts.iter().skip(1).all(|part| part.len() == 2);
    if time_part.is_none() && !padded {
        return utc_from_local(make_date_ms(
            year as f64,
            month as f64,
            day as f64,
            0.0,
            0.0,
            0.0,
            0.0,
        ));
    }
    let (mut hour, mut min, mut sec, mut ms, mut tz_offset_ms) = (0.0, 0.0, 0.0, 0.0, 0.0);
    if let Some(tp) = time_part {
        let (hms, tz) = if let Some(stripped) = tp.strip_suffix(['Z', 'z']) {
            (stripped, Some(0.0))
        } else if let Some(pidx) = tp.rfind(['+', '-']) {
            let tz_s = &tp[pidx..];
            let tz_sign = if tz_s.starts_with('-') { -1.0 } else { 1.0 };
            let tz_body = &tz_s[1..];
            let (th, tm) = if let Some((a, b)) = tz_body.split_once(':') {
                (
                    a.parse::<f64>().unwrap_or(f64::NAN),
                    b.parse::<f64>().unwrap_or(f64::NAN),
                )
            } else if tz_body.len() == 4 && tz_body.bytes().all(|b| b.is_ascii_digit()) {
                (
                    tz_body[..2].parse::<f64>().unwrap_or(f64::NAN),
                    tz_body[2..].parse::<f64>().unwrap_or(f64::NAN),
                )
            } else {
                (f64::NAN, f64::NAN)
            };
            if th.is_nan() || tm.is_nan() {
                return f64::NAN;
            }
            (&tp[..pidx], Some(tz_sign * (th * 60.0 + tm) * 60_000.0))
        } else {
            (tp, None)
        };
        let tparts: Vec<&str> = hms.split(':').collect();
        if tparts.len() < 2 || tparts.len() > 3 {
            return f64::NAN;
        }
        hour = match tparts[0].parse::<f64>() {
            Ok(v) if (0.0..=24.0).contains(&v) => v,
            _ => return f64::NAN,
        };
        min = match tparts[1].parse::<f64>() {
            Ok(v) if (0.0..=59.0).contains(&v) => v,
            _ => return f64::NAN,
        };
        if tparts.len() == 3 {
            let (seconds, fraction) = tparts[2].split_once('.').unwrap_or((tparts[2], "0"));
            if seconds.len() != 2
                || !seconds.bytes().all(|b| b.is_ascii_digit())
                || fraction.is_empty()
                || !fraction.bytes().all(|b| b.is_ascii_digit())
            {
                return f64::NAN;
            }
            sec = seconds.parse::<f64>().unwrap();
            if sec > 59.0 {
                return f64::NAN;
            }
            for (digit, weight) in fraction.bytes().zip([100.0, 10.0, 1.0]) {
                ms += f64::from(digit - b'0') * weight;
            }
        }
        let Some(off) = tz else {
            return utc_from_local(make_date_ms(
                year as f64,
                month as f64,
                day as f64,
                hour,
                min,
                sec,
                ms,
            ));
        };
        tz_offset_ms = off;
    }
    let raw = make_date_ms(year as f64, month as f64, day as f64, hour, min, sec, ms);
    time_clip(raw - tz_offset_ms)
}

pub(crate) fn format_iso(ms: f64) -> JsResult<String> {
    let Some((y, m, d, _, hh, mm, ss, msec)) = decompose_ms(ms) else {
        return Err(JsError::range_error("Invalid time value"));
    };
    let y_str = if (0..=9999).contains(&y) {
        format!("{y:04}")
    } else if y < 0 {
        format!("-{:06}", -y)
    } else {
        format!("+{y:06}")
    };
    Ok(format!(
        "{y_str}-{:02}-{:02}T{hh:02}:{mm:02}:{ss:02}.{msec:03}Z",
        m + 1,
        d
    ))
}

const WEEKDAY_NAMES: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTH_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// Formats a year as `DateString` and `toUTCString` do: a `-` sign for
/// negative years and at least four digits.
fn format_display_year(y: i64) -> String {
    let sign = if y < 0 { "-" } else { "" };
    format!("{sign}{:04}", y.unsigned_abs())
}

/// `DateString(tv)` (ECMA-262 §21.4.4.41.2) of a local time value: `Www Mmm DD YYYY`.
fn format_date_part(local: f64) -> Option<String> {
    let (y, m, d, wd, ..) = decompose_ms(local)?;
    Some(format!(
        "{} {} {d:02} {}",
        WEEKDAY_NAMES[wd as usize],
        MONTH_NAMES[m as usize],
        format_display_year(y)
    ))
}

/// `TimeString(tv)` followed by `TimeZoneString(tv)` (ECMA-262 §21.4.4.41.1, §21.4.4.41.3):
/// `HH:mm:ss GMT±HHmm (zone name)`.
fn format_time_part(ms: f64, local: f64) -> Option<String> {
    let (.., hh, mm, ss, _) = decompose_ms(local)?;
    let offset_min = ((local - ms) / 60_000.0) as i64;
    let sign = if offset_min < 0 { '-' } else { '+' };
    let offset_min = offset_min.unsigned_abs();
    let zone = TimeZone::system();
    let info = Timestamp::from_millisecond(ms as i64)
        .ok()
        .map(|instant| zone.to_offset_info(instant));
    let name = match info.as_ref().map(|info| info.abbreviation()) {
        None | Some("UTC") => "Coordinated Universal Time",
        Some("KST") => "Korean Standard Time",
        Some(name) => name,
    };
    Some(format!(
        "{hh:02}:{mm:02}:{ss:02} GMT{sign}{:02}{:02} ({name})",
        offset_min / 60,
        offset_min % 60
    ))
}

/// Which parts of a time value `format_display_string` includes.
#[derive(Clone, Copy)]
enum DisplayParts {
    DateAndTime,
    Date,
    Time,
}

/// `ToDateString(tv)` (ECMA-262 §21.4.4.41.4) and the date or time part of it.
fn format_display_string(ms: f64, parts: DisplayParts) -> String {
    let local = local_time(ms);
    let formatted = match parts {
        DisplayParts::DateAndTime => format_date_part(local)
            .zip(format_time_part(ms, local))
            .map(|(date, time)| format!("{date} {time}")),
        DisplayParts::Date => format_date_part(local),
        DisplayParts::Time => format_time_part(ms, local),
    };
    formatted.unwrap_or_else(|| "Invalid Date".to_owned())
}

fn format_utc_string(ms: f64) -> String {
    let Some((y, m, d, wd, hh, mm, ss, _)) = decompose_ms(ms) else {
        return "Invalid Date".to_owned();
    };
    format!(
        "{}, {d:02} {} {} {hh:02}:{mm:02}:{ss:02} GMT",
        WEEKDAY_NAMES[wd as usize],
        MONTH_NAMES[m as usize],
        format_display_year(y)
    )
}

const WEEKDAY_FULL_NAMES: [&str; 7] = [
    "sunday",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
];
const MONTH_FULL_NAMES: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

/// Parses a non-empty run of at most `max_len` ASCII digits.
fn ascii_number(s: &str, max_len: usize) -> Option<u32> {
    (!s.is_empty() && s.len() <= max_len && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// Maps a one- or two-digit year to 1950..=2049 and keeps longer years as they are.
fn legacy_year(digits: &str) -> Option<i64> {
    let year = i64::from(ascii_number(digits, 6)?);
    Some(match digits.len() {
        1 | 2 => year + if year < 50 { 2000 } else { 1900 },
        _ => year,
    })
}

/// Parses a numeric zone offset `±HH`, `±HHMM`, or `±HH:MM` into milliseconds.
fn legacy_offset_ms(s: &str) -> Option<f64> {
    let sign = match s.as_bytes().first()? {
        b'+' => 1.0,
        b'-' => -1.0,
        _ => return None,
    };
    let body = &s[1..];
    let (hours, minutes) = match body.split_once(':') {
        Some((hours, minutes)) => (ascii_number(hours, 2)?, ascii_number(minutes, 2)?),
        None if body.len() == 4 && body.is_ascii() => {
            (ascii_number(&body[..2], 2)?, ascii_number(&body[2..], 2)?)
        }
        None => (ascii_number(body, 2)?, 0),
    };
    (hours <= 23 && minutes <= 59)
        .then(|| sign * (f64::from(hours) * 60.0 + f64::from(minutes)) * 60_000.0)
}

/// Parses `HH:mm[:ss[.sss]]` into `(hour, minute, second, millisecond)`.
fn legacy_time(s: &str) -> Option<(u32, u32, u32, u32)> {
    let mut fields = s.split(':');
    let hour = ascii_number(fields.next()?, 2)?;
    let min = ascii_number(fields.next()?, 2)?;
    let (sec, ms) = match fields.next() {
        None => (0, 0),
        Some(field) => match field.split_once('.') {
            None => (ascii_number(field, 2)?, 0),
            Some((sec, fraction)) => {
                if fraction.is_empty() || !fraction.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let ms = fraction
                    .bytes()
                    .chain(std::iter::repeat(b'0'))
                    .take(3)
                    .fold(0, |ms, digit| ms * 10 + u32::from(digit - b'0'));
                (ascii_number(sec, 2)?, ms)
            }
        },
    };
    let end_of_day = hour == 24 && min == 0 && sec == 0 && ms == 0;
    (fields.next().is_none() && (hour <= 23 || end_of_day) && min <= 59 && sec <= 59)
        .then_some((hour, min, sec, ms))
}

/// Stores `value` in an empty slot; a filled slot means the string repeats a field.
fn set_once<T>(slot: &mut Option<T>, value: T) -> Option<()> {
    if slot.is_some() {
        return None;
    }
    *slot = Some(value);
    Some(())
}

/// Splits a hyphenated date token with a month name, such as `15-Jun-2021`, `Jun-15-2021`, or the
/// `06-Nov-94` of an RFC 850 date, into its three fields. Other tokens stay whole, so that a zone
/// such as `GMT-0500` is not split.
fn split_hyphenated_date(token: &str) -> Vec<&str> {
    let fields: Vec<&str> = token.split('-').collect();
    let is_month =
        |field: &str| !field.is_empty() && field.bytes().all(|b| b.is_ascii_alphabetic());
    let is_number = |field: &str| !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit());
    let hyphenated_date = fields.len() == 3
        && fields.iter().filter(|field| is_month(field)).count() == 1
        && fields
            .iter()
            .all(|field| is_month(field) || is_number(field));
    if hyphenated_date { fields } else { vec![token] }
}

/// Returns whether `token` is a hyphenated date that starts with a year, such as `2021-06-15`.
fn is_year_first_date(token: &str) -> bool {
    token
        .split_once('-')
        .is_some_and(|(year, _)| year.len() >= 4 && ascii_number(year, 6).is_some())
}

/// Parses the date layouts that ECMA-262 leaves implementation-defined and that other engines
/// accept: the output of `Date.prototype.toString` and `toUTCString`, month names in either
/// order (`Jun 15, 2021`, `15 June 2021`), slash dates (`6/15/2021`, `2021/06/15`), a
/// year-first date (`2021-06-15`) that the ISO parser rejects because of the text after it, an
/// optional weekday and `(comment)`, a 12-hour clock with `AM`/`PM`, and a `UTC`, `GMT`, `Z`, or
/// numeric zone (`GMT+0900`, `+02:00`). A zone name can follow a numeric
/// zone, as in `10:00 +0000 UTC`, and then applies instead of it. Without a zone the time is local.
fn parse_legacy_date_string(s: &str) -> Option<f64> {
    let mut text = String::with_capacity(s.len());
    let mut depth = 0u32;
    for c in s.chars() {
        match c {
            '(' => {
                depth += 1;
                text.push(' ');
            }
            ')' => depth = depth.checked_sub(1)?,
            _ if depth == 0 => text.push(c),
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let (mut year, mut month, mut day) = (None, None, None);
    let (mut time, mut offset_ms, mut pm) = (None, None, None);
    let tokens = text
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|token| !token.is_empty())
        .flat_map(split_hyphenated_date);
    for token in tokens {
        let first = token.as_bytes()[0];
        let slash_date = token.contains('/');
        if slash_date || is_year_first_date(token) {
            let mut parts = token.split(if slash_date { '/' } else { '-' });
            let (a, b, c) = (parts.next()?, parts.next()?, parts.next()?);
            if parts.next().is_some() {
                return None;
            }
            let (y, m, d) = if a.len() > 2 { (a, b, c) } else { (c, a, b) };
            set_once(&mut year, legacy_year(y)?)?;
            set_once(
                &mut month,
                ascii_number(m, 2).filter(|m| (1..=12).contains(m))? - 1,
            )?;
            set_once(
                &mut day,
                ascii_number(d, 2).filter(|d| (1..=31).contains(d))?,
            )?;
        } else if first.is_ascii_digit() && token.contains(':') {
            set_once(&mut time, legacy_time(token)?)?;
        } else if first.is_ascii_alphabetic() {
            let end = token
                .find(|c: char| !c.is_ascii_alphabetic())
                .unwrap_or(token.len());
            let (word, rest) = token.split_at(end);
            let word = word.to_ascii_lowercase();
            let named = |names: &[&str]| {
                names.iter().position(|name| {
                    word == *name
                        || (word.len() == 3 && name.starts_with(&word))
                        || (word == "sept" && *name == "september")
                })
            };
            // An abbreviation may end with a period (`Sep.`, `Jun.`).
            let rest = if rest == "."
                && (named(&MONTH_FULL_NAMES).is_some() || named(&WEEKDAY_FULL_NAMES).is_some())
            {
                ""
            } else {
                rest
            };
            if !rest.is_empty() {
                if !matches!(word.as_str(), "gmt" | "utc" | "ut") {
                    return None;
                }
                set_once(&mut offset_ms, legacy_offset_ms(rest)?)?;
            } else if matches!(word.as_str(), "z" | "gmt" | "utc" | "ut") {
                offset_ms = Some(0.0);
            } else if matches!(word.as_str(), "am" | "pm") {
                set_once(&mut pm, word == "pm")?;
            } else if let Some(index) = named(&MONTH_FULL_NAMES) {
                set_once(&mut month, index as u32)?;
            } else if named(&WEEKDAY_FULL_NAMES).is_none() {
                return None;
            }
        } else if first == b'+' || first == b'-' {
            let digits = &token[1..];
            if first == b'-'
                && time.is_none()
                && year.is_none()
                && (4..=6).contains(&digits.len())
                && digits.bytes().all(|b| b.is_ascii_digit())
            {
                set_once(&mut year, -i64::from(ascii_number(digits, 6)?))?;
            } else {
                // A bare offset belongs to a clock; `2021-06-15 +0900` is not a date.
                time?;
                set_once(&mut offset_ms, legacy_offset_ms(token)?)?;
            }
        } else if token.len() >= 3 || day.is_some() {
            set_once(&mut year, legacy_year(token)?)?;
        } else {
            set_once(
                &mut day,
                ascii_number(token, 2).filter(|d| (1..=31).contains(d))?,
            )?;
        }
    }
    let (mut hour, min, sec, ms) = time.unwrap_or_default();
    if let Some(pm) = pm {
        if time.is_none() || !(1..=12).contains(&hour) {
            return None;
        }
        hour = hour % 12 + if pm { 12 } else { 0 };
    }
    let date = make_date_ms(
        year? as f64,
        f64::from(month?),
        f64::from(day?),
        f64::from(hour),
        f64::from(min),
        f64::from(sec),
        f64::from(ms),
    );
    Some(match offset_ms {
        Some(offset_ms) => time_clip(date - offset_ms),
        None => utc_from_local(date),
    })
}

fn install_full_date(heap: &mut Heap) {
    let proto = heap.protos.date_proto;
    let methods: &[(&str, u16, NativeFn)] = &[
        ("getTime", 0, date_get_time),
        ("valueOf", 0, date_get_time),
        ("setTime", 1, date_set_time),
        ("getTimezoneOffset", 0, date_get_tz_offset),
        ("getUTCFullYear", 0, date_get_full_year::<false>),
        ("getFullYear", 0, date_get_full_year::<true>),
        ("getUTCMonth", 0, date_get_month::<false>),
        ("getMonth", 0, date_get_month::<true>),
        ("getUTCDate", 0, date_get_date::<false>),
        ("getDate", 0, date_get_date::<true>),
        ("getUTCDay", 0, date_get_day::<false>),
        ("getDay", 0, date_get_day::<true>),
        ("getUTCHours", 0, date_get_hours::<false>),
        ("getHours", 0, date_get_hours::<true>),
        ("getUTCMinutes", 0, date_get_minutes::<false>),
        ("getMinutes", 0, date_get_minutes::<true>),
        ("getUTCSeconds", 0, date_get_seconds::<false>),
        ("getSeconds", 0, date_get_seconds::<true>),
        ("getUTCMilliseconds", 0, date_get_ms::<false>),
        ("getMilliseconds", 0, date_get_ms::<true>),
        ("setUTCFullYear", 3, date_set_full_year::<false>),
        ("setFullYear", 3, date_set_full_year::<true>),
        ("setUTCMonth", 2, date_set_month::<false>),
        ("setMonth", 2, date_set_month::<true>),
        ("setUTCDate", 1, date_set_date::<false>),
        ("setDate", 1, date_set_date::<true>),
        ("setUTCHours", 4, date_set_hours::<false>),
        ("setHours", 4, date_set_hours::<true>),
        ("setUTCMinutes", 3, date_set_minutes::<false>),
        ("setMinutes", 3, date_set_minutes::<true>),
        ("setUTCSeconds", 2, date_set_seconds::<false>),
        ("setSeconds", 2, date_set_seconds::<true>),
        ("setUTCMilliseconds", 1, date_set_ms::<false>),
        ("setMilliseconds", 1, date_set_ms::<true>),
        ("toISOString", 0, date_to_iso_string),
        ("toUTCString", 0, date_to_utc_string),
        ("toString", 0, date_to_string),
        ("toDateString", 0, date_to_date_string),
        ("toTimeString", 0, date_to_time_string),
        ("toLocaleString", 0, date_to_string),
        ("toLocaleDateString", 0, date_to_date_string),
        ("toLocaleTimeString", 0, date_to_time_string),
        ("toJSON", 1, date_to_json),
        ("toTemporalInstant", 0, date_to_temporal_instant),
    ];
    heap.install_methods(proto, methods);
    let sym_tag = heap.well_known_symbols.to_string_tag;
    let tag_v = JsValue::from_str_id(heap.intern("Date"));
    heap.set_object_symbol_prop(proto, sym_tag, tag_v);
    let sym_to_prim = heap.well_known_symbols.to_primitive;
    let to_prim = heap.register_native_fn("[Symbol.toPrimitive]", 1, date_to_primitive);
    heap.object_define_own_property(
        proto,
        PropKey::Sym(sym_to_prim),
        Some(JsValue::from_native_fn_id(to_prim)),
        Some(false),
        None,
        None,
        Some(false),
        Some(true),
    )
    .expect("Date.prototype[@@toPrimitive] can be defined");

    let ctor = heap.alloc_object();
    let call_fn = heap.register_native_fn("Date", 7, date_call);
    let ctor_fn = heap.register_native_fn("Date", 7, date_ctor);
    let slots = NativeCallSlots {
        call: call_fn,
        construct: Some(ctor_fn),
        is_constructor: true,
    };
    heap.init_builtin_function(ctor, slots, Some(proto));
    install_method(heap, ctor, "now", 0, date_static_now);
    install_method(heap, ctor, "UTC", 7, date_static_utc);
    install_method(heap, ctor, "parse", 1, date_static_parse);
    heap.set_global("Date", JsValue::from_obj_id(ctor));
}

/// `Date.prototype[@@toPrimitive](hint)` (ECMA-262 §21.4.4.45): the `default`
/// hint converts like the `string` hint.
fn date_to_primitive(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if !this_val.is_object_like() {
        return Err(JsError::type_error(
            "Date.prototype[Symbol.toPrimitive] called on non-object",
        ));
    }
    let hint = match args.first().and_then(|v| v.as_str_id()) {
        Some(sid) => match heap.get_str(sid) {
            "string" | "default" => Some(PrimitiveHint::String),
            "number" => Some(PrimitiveHint::Number),
            _ => None,
        },
        None => None,
    };
    let Some(hint) = hint else {
        return Err(JsError::type_error("Invalid hint"));
    };
    heap.ordinary_to_primitive(invoker, this_val, hint)
}

pub(crate) fn require_date(heap: &Heap, this_val: JsValue) -> JsResult<(ObjId, f64)> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error("Date method requires a Date receiver"));
    };
    let Some(ExoticObject::Date(ms)) = heap.get_object(oid).exotic() else {
        return Err(JsError::type_error("Date method requires a Date receiver"));
    };
    Ok((oid, *ms))
}

fn date_call(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let s = format_display_string(now_epoch_ms(), DisplayParts::DateAndTime);
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn date_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let ms = if args.is_empty() {
        now_epoch_ms()
    } else if args.len() == 1 {
        let a = args[0];
        if let Some(oid) = a.as_obj_id()
            && let Some(ExoticObject::Date(t)) = heap.get_object(oid).exotic()
        {
            *t
        } else {
            let prim = heap.to_primitive(invoker, a, PrimitiveHint::Default)?;
            if let Some(sid) = prim.as_str_id() {
                parse_date_string(heap.get_str(sid))
            } else {
                time_clip(heap.to_number_checked(invoker, prim)?)
            }
        }
    } else {
        utc_from_local(date_from_components(heap, invoker, args)?)
    };
    let proto = heap.protos.date_proto;
    let oid = heap.alloc_exotic_object(Some(proto), ExoticObject::Date(ms));
    Ok(JsValue::from_obj_id(oid))
}

fn date_from_components(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
) -> JsResult<f64> {
    let mut y = heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::NAN))?;
    if y.is_finite() {
        let yi = y.trunc();
        if (0.0..=99.0).contains(&yi) {
            y = 1900.0 + yi;
        }
    }
    let m = if args.len() >= 2 {
        heap.to_number_checked(invoker, args[1])?
    } else {
        0.0
    };
    let d = if args.len() >= 3 {
        heap.to_number_checked(invoker, args[2])?
    } else {
        1.0
    };
    let hh = if args.len() >= 4 {
        heap.to_number_checked(invoker, args[3])?
    } else {
        0.0
    };
    let mm = if args.len() >= 5 {
        heap.to_number_checked(invoker, args[4])?
    } else {
        0.0
    };
    let ss = if args.len() >= 6 {
        heap.to_number_checked(invoker, args[5])?
    } else {
        0.0
    };
    let ms = if args.len() >= 7 {
        heap.to_number_checked(invoker, args[6])?
    } else {
        0.0
    };
    Ok(make_date_ms(y, m, d, hh, mm, ss, ms))
}

fn date_static_now(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(JsValue::from_number(now_epoch_ms()))
}
fn date_static_utc(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    if a.is_empty() {
        return Ok(JsValue::NAN);
    }
    Ok(JsValue::from_number(date_from_components(h, inv, a)?))
}
fn date_static_parse(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    Ok(JsValue::from_number(parse_date_string(h.get_str(sid))))
}
fn date_get_time(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(ms))
}
fn date_set_time(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _) = require_date(h, t)?;
    let n = time_clip(h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?);
    if let Some(ExoticObject::Date(ms)) = h.get_object_mut(oid).exotic_mut() {
        *ms = n;
    }
    Ok(JsValue::from_number(n))
}
fn date_get_tz_offset(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number((ms - local_time(ms)) / 60_000.0))
}
fn date_get_full_year<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.0 as f64),
    ))
}
fn date_get_month<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.1 as f64),
    ))
}
fn date_get_date<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.2 as f64),
    ))
}
fn date_get_day<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.3 as f64),
    ))
}
fn date_get_hours<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.4 as f64),
    ))
}
fn date_get_minutes<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.5 as f64),
    ))
}
fn date_get_seconds<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.6 as f64),
    ))
}
fn date_get_ms<const LOCAL: bool>(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(if LOCAL { local_time(ms) } else { ms }).map_or(f64::NAN, |c| c.7 as f64),
    ))
}
/// The shared steps of the `Date.prototype.set*` methods other than `setTime`.
///
/// `field` is the first calendar field that the method sets: 0 year, 1 month,
/// 2 date, 3 hours, 4 minutes, 5 seconds, and 6 milliseconds. The method reads
/// the time value first, then converts each present argument with `ToNumber`
/// in order, even when the time value is NaN.
fn set_date_field<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
    field: u8,
) -> JsResult<JsValue> {
    const ARG_COUNTS: [usize; 7] = [3, 2, 1, 4, 3, 2, 1];
    let (oid, cur) = require_date(h, t)?;
    let field = usize::from(field);
    let arg_count = a.len().clamp(1, ARG_COUNTS[field]);
    let mut values = [0.0; 4];
    for (i, value) in values.iter_mut().enumerate().take(arg_count) {
        *value = h.to_number_checked(inv, a.get(i).copied().unwrap_or(JsValue::UNDEFINED))?;
    }
    let cur = if !cur.is_nan() {
        if LOCAL { local_time(cur) } else { cur }
    } else if field == 0 {
        // `setFullYear` and `setUTCFullYear` start from +0 for an invalid date.
        0.0
    } else {
        return Ok(JsValue::NAN);
    };
    let (y, mo, d, _, hh, mm, ss, ms) = decompose_ms(cur).expect("finite time value");
    let mut fields = [
        y as f64,
        f64::from(mo),
        f64::from(d),
        f64::from(hh),
        f64::from(mm),
        f64::from(ss),
        f64::from(ms),
    ];
    fields[field..field + arg_count].copy_from_slice(&values[..arg_count]);
    let [y, mo, d, hh, mm, ss, ms] = fields;
    let next = make_date_ms(y, mo, d, hh, mm, ss, ms);
    let next = if LOCAL { utc_from_local(next) } else { next };
    if let Some(ExoticObject::Date(slot)) = h.get_object_mut(oid).exotic_mut() {
        *slot = next;
    }
    Ok(JsValue::from_number(next))
}
fn date_set_full_year<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field::<LOCAL>(h, inv, t, a, 0)
}
fn date_set_month<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field::<LOCAL>(h, inv, t, a, 1)
}
fn date_set_date<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field::<LOCAL>(h, inv, t, a, 2)
}
fn date_set_hours<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field::<LOCAL>(h, inv, t, a, 3)
}
fn date_set_minutes<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field::<LOCAL>(h, inv, t, a, 4)
}
fn date_set_seconds<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field::<LOCAL>(h, inv, t, a, 5)
}
fn date_set_ms<const LOCAL: bool>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field::<LOCAL>(h, inv, t, a, 6)
}
fn date_to_iso_string(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    let s = format_iso(ms)?;
    Ok(JsValue::from_str_id(h.alloc_string(s)))
}
fn date_to_utc_string(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    let s = format_utc_string(ms);
    Ok(JsValue::from_str_id(h.alloc_string(s)))
}
fn date_to_string(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    let s = format_display_string(ms, DisplayParts::DateAndTime);
    Ok(JsValue::from_str_id(h.alloc_string(s)))
}
fn date_to_date_string(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    let s = format_display_string(ms, DisplayParts::Date);
    Ok(JsValue::from_str_id(h.alloc_string(s)))
}
fn date_to_time_string(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    let s = format_display_string(ms, DisplayParts::Time);
    Ok(JsValue::from_str_id(h.alloc_string(s)))
}
/// `Date.prototype.toJSON(key)` (ECMA-262 §21.4.4.37). It is generic: it calls
/// `toISOString` of any object whose time value primitive is finite.
fn date_to_json(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let o = h.to_object(t)?;
    let root_mark = h.temp_roots_mark();
    h.push_temp_root(o);
    let result = (|| {
        let tv = h.to_primitive(inv, o, PrimitiveHint::Number)?;
        if let Some(n) = tv.as_number()
            && !n.is_finite()
        {
            return Ok(JsValue::NULL);
        }
        let key = h.intern("toISOString");
        let func = h.get_property_invoker(inv, o, key)?;
        if !h.is_callable_val(func) {
            return Err(JsError::type_error("toISOString is not a function"));
        }
        inv.invoke(h, func, o, &[])
    })();
    h.truncate_temp_roots(root_mark);
    result
}
/// `Date.prototype.toTemporalInstant()`: a `Temporal.Instant` at the time value.
fn date_to_temporal_instant(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    if ms.is_nan() {
        return Err(JsError::range_error("Invalid time value"));
    }
    let ns = i128::from(ms as i64) * 1_000_000;
    Ok(crate::temporal::alloc(
        h,
        crate::temporal::Temporal::Instant(ns),
    ))
}

// ============================================================================
// Extended Math (Hyperbolic, expm1, log1p, ES2025 f16round, ES2026 sumPrecise)
// ============================================================================

fn install_extended_math(heap: &mut Heap) {
    let k_math = heap.intern("Math");
    let Some(math_oid) = heap.get_global(k_math).and_then(JsValue::as_obj_id) else {
        return;
    };
    heap.install_methods(
        math_oid,
        &[
            ("acosh", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .acosh(),
                ))
            }),
            ("asinh", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .asinh(),
                ))
            }),
            ("atanh", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .atanh(),
                ))
            }),
            ("cosh", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .cosh(),
                ))
            }),
            ("sinh", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .sinh(),
                ))
            }),
            ("tanh", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .tanh(),
                ))
            }),
            ("expm1", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .exp_m1(),
                ))
            }),
            ("log1p", 1, |h, inv, _, a| {
                Ok(JsValue::from_number(
                    h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?
                        .ln_1p(),
                ))
            }),
            ("f16round", 1, |h, inv, _, a| {
                let n = h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?;
                Ok(JsValue::from_number(f16_bits_to_f64(f64_to_f16_bits(n))))
            }),
            ("sumPrecise", 1, math_sum_precise),
        ],
    );
}

/// ES2026 `Math.sumPrecise(iterable)` using an exact stack-allocated Kulisch superaccumulator.
fn math_sum_precise(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    const LIMBS: usize = 36; // 2304 bits covers 2^-1074 .. 2^1023 plus >200 carry bits

    let items =
        heap.collect_iterable(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    if items.is_empty() {
        return Ok(JsValue::from_f64(-0.0));
    }

    let mut pos = [0u64; LIMBS];
    let mut neg = [0u64; LIMBS];
    let mut has_pos_inf = false;
    let mut has_neg_inf = false;
    let mut has_nan = false;
    let mut all_neg_zero = true;

    for v in items {
        if !v.is_number() {
            return Err(JsError::type_error("Math.sumPrecise requires numbers"));
        }
        let x = heap.to_number(v);
        if x.is_nan() {
            has_nan = true;
            continue;
        }
        if x.is_infinite() {
            if x.is_sign_positive() {
                has_pos_inf = true;
            } else {
                has_neg_inf = true;
            }
            continue;
        }
        if x == 0.0 {
            if !x.is_sign_negative() {
                all_neg_zero = false;
            }
            continue;
        }
        all_neg_zero = false;

        let bits = x.to_bits();
        let is_neg = (bits >> 63) != 0;
        let e_biased = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mantissa, bit_pos) = if e_biased == 0 {
            (frac, 0usize)
        } else {
            ((1u64 << 52) | frac, (e_biased - 1) as usize)
        };
        if is_neg {
            kulisch_add_shifted(&mut neg, mantissa, bit_pos);
        } else {
            kulisch_add_shifted(&mut pos, mantissa, bit_pos);
        }
    }

    if has_nan || (has_pos_inf && has_neg_inf) {
        return Ok(JsValue::NAN);
    }
    if has_pos_inf {
        return Ok(JsValue::from_f64(f64::INFINITY));
    }
    if has_neg_inf {
        return Ok(JsValue::from_f64(f64::NEG_INFINITY));
    }
    if all_neg_zero {
        return Ok(JsValue::from_f64(-0.0));
    }

    let total = kulisch_finalize(&pos, &neg);
    Ok(JsValue::from_number(total))
}

fn kulisch_add_shifted<const N: usize>(limbs: &mut [u64; N], mantissa: u64, bit_pos: usize) {
    let word = bit_pos / 64;
    let shift = bit_pos % 64;
    let lo = mantissa << shift;
    let hi = if shift == 0 {
        0
    } else {
        mantissa >> (64 - shift)
    };
    let (sum0, c0) = limbs[word].overflowing_add(lo);
    limbs[word] = sum0;
    let (sum1, c1) = limbs[word + 1].overflowing_add(hi);
    let (sum1, c2) = sum1.overflowing_add(c0 as u64);
    limbs[word + 1] = sum1;
    let mut carry = (c1 as u64) + (c2 as u64);
    let mut idx = word + 2;
    while carry != 0 && idx < N {
        let (s, c) = limbs[idx].overflowing_add(carry);
        limbs[idx] = s;
        carry = c as u64;
        idx += 1;
    }
}

fn kulisch_sub<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut out = [0u64; N];
    let mut borrow = false;
    for i in 0..N {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow as u64);
        out[i] = d2;
        borrow = b1 || b2;
    }
    out
}

fn kulisch_finalize<const N: usize>(pos: &[u64; N], neg: &[u64; N]) -> f64 {
    let mut cmp = std::cmp::Ordering::Equal;
    for i in (0..N).rev() {
        cmp = pos[i].cmp(&neg[i]);
        if cmp != std::cmp::Ordering::Equal {
            break;
        }
    }
    let (is_neg, mag) = match cmp {
        std::cmp::Ordering::Equal => return 0.0,
        std::cmp::Ordering::Greater => (false, kulisch_sub(pos, neg)),
        std::cmp::Ordering::Less => (true, kulisch_sub(neg, pos)),
    };

    let Some(top_word) = (0..N).rev().find(|&i| mag[i] != 0) else {
        return 0.0;
    };
    let msb = top_word * 64 + (63 - mag[top_word].leading_zeros() as usize);
    let mut e_unbiased = (msb as i32) - 1074;
    if e_unbiased > 1023 {
        return if is_neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }

    let sign_bit = (is_neg as u64) << 63;
    if msb < 52 {
        // Exact subnormal (no rounding needed since bit 0 = 2^-1074).
        return f64::from_bits(sign_bit | mag[0]);
    }

    let shift = msb - 52;
    let word = shift / 64;
    let rem = shift % 64;
    let mut sig = mag[word] >> rem;
    if rem > 0 && word + 1 < N {
        sig |= mag[word + 1] << (64 - rem);
    }

    if shift > 0 {
        let rbit_idx = shift - 1;
        let round_bit = ((mag[rbit_idx / 64] >> (rbit_idx % 64)) & 1) != 0;
        let sticky = {
            let sw = rbit_idx / 64;
            let sr = rbit_idx % 64;
            (sr > 0 && (mag[sw] & ((1u64 << sr) - 1)) != 0) || mag[..sw].iter().any(|&w| w != 0)
        };
        if round_bit && (sticky || (sig & 1) != 0) {
            sig += 1;
            if sig == (1u64 << 53) {
                sig >>= 1;
                e_unbiased += 1;
                if e_unbiased > 1023 {
                    return if is_neg {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                }
            }
        }
    }

    let e_biased = (e_unbiased + 1023) as u64;
    f64::from_bits(sign_bit | (e_biased << 52) | (sig & ((1u64 << 52) - 1)))
}

// ============================================================================
// Extended Array (ES2023 Change-Array-by-Copy, flatMap, findLast*, copyWithin, fromAsync)
// ============================================================================

fn install_extended_array(heap: &mut Heap) {
    let proto = heap.protos.array_proto;
    let extra: &[(&str, u16, NativeFn)] = &[
        ("flatMap", 1, array_proto::flat_map),
        ("copyWithin", 2, array_proto::copy_within),
        ("findLast", 1, array_proto::find_last),
        ("findLastIndex", 1, array_proto::find_last_index),
        ("toReversed", 0, array_proto::to_reversed),
        ("toSorted", 1, array_proto::to_sorted),
        ("toSpliced", 2, array_proto::to_spliced),
        ("with", 2, array_proto::with),
        ("toLocaleString", 0, array_proto::to_locale_string),
    ];
    for &(name, arity, f) in extra {
        let fid = install_method(heap, proto, name, arity, f);
        let k = heap.intern(name);
        heap.array_methods.insert(k, fid);
    }
    let k_arr = heap.intern("Array");
    if let Some(arr_ctor) = heap.get_global(k_arr).and_then(JsValue::as_obj_id) {
        install_method(
            heap,
            arr_ctor,
            "fromAsync",
            1,
            crate::promise_iter::array_from_async,
        );
    }
}

// ============================================================================
// Extended String (String.raw, isWellFormed, toWellFormed, normalize, localeCompare, substr)
// ============================================================================

fn install_extended_string(heap: &mut Heap) {
    let proto = heap.protos.string_proto;
    let extra: &[(&str, u16, NativeFn)] = &[
        ("isWellFormed", 0, crate::string_proto::is_well_formed),
        ("toWellFormed", 0, crate::string_proto::to_well_formed),
        ("normalize", 0, |h, inv, t, a| {
            if t.is_nullish() {
                return Err(JsError::type_error(
                    "String.prototype.normalize called on null or undefined",
                ));
            }
            let sid = h.to_string_checked(inv, t)?;
            let form = match a.first().copied() {
                Some(f) if !f.is_undefined() => {
                    let root_mark = h.push_gc_root(JsValue::from_str_id(sid));
                    let fsid_res = h.to_string_checked(inv, f);
                    h.truncate_gc_roots(root_mark);
                    let fsid = fsid_res?;
                    h.get_str(fsid).to_owned()
                }
                _ => "NFC".to_owned(),
            };
            if !matches!(form.as_str(), "NFC" | "NFD" | "NFKC" | "NFKD") {
                return Err(JsError::range_error(
                    "The normalization form should be one of NFC, NFD, NFKC, NFKD.",
                ));
            }
            let s = h.get_str(sid);
            if s.is_ascii() {
                return Ok(JsValue::from_str_id(sid));
            }
            let normalized: String = match form.as_str() {
                "NFC" => s.nfc().collect(),
                "NFD" => s.nfd().collect(),
                "NFKC" => s.nfkc().collect(),
                "NFKD" => s.nfkd().collect(),
                _ => unreachable!(),
            };
            Ok(JsValue::from_str_id(h.alloc_string(normalized)))
        }),
        ("localeCompare", 1, crate::string_proto::locale_compare),
        ("valueOf", 0, |h, _, t, _| {
            Ok(JsValue::from_str_id(
                h.this_string_value(t, "String.prototype.valueOf")?,
            ))
        }),
    ];
    for &(name, arity, f) in extra {
        let fid = install_method(heap, proto, name, arity, f);
        let k = heap.intern(name);
        heap.string_methods.insert(k, fid);
    }
    let k_str = heap.intern("String");
    if let Some(str_ctor) = heap.get_global(k_str).and_then(JsValue::as_obj_id) {
        install_method(heap, str_ctor, "raw", 1, string_raw);
    }
}

fn string_raw(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let tmpl = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let k_raw = h.intern("raw");
    let raw = h.get_property_invoker(inv, tmpl, k_raw)?;
    let root_mark = h.push_gc_root(raw);
    let res = (|| -> JsResult<JsValue> {
        let k_len = h.well_known.length;
        let len_v = h.get_property_invoker(inv, raw, k_len)?;
        let lit_count = crate::regexp_protocol::to_length(h, inv, len_v)?;
        if lit_count == 0 {
            return Ok(JsValue::from_str_id(h.well_known.empty));
        }
        let mut out = String::new();
        for i in 0..lit_count {
            let seg = h.get_element_invoker(inv, raw, JsValue::from_number(i as f64))?;
            let sid = h.to_string_checked(inv, seg)?;
            out.push_str(h.get_str(sid));
            let next = (i + 1) as usize;
            if i + 1 < lit_count && next < a.len() {
                let sub_sid = h.to_string_checked(inv, a[next])?;
                out.push_str(h.get_str(sub_sid));
            }
        }
        Ok(JsValue::from_str_id(h.alloc_string(out)))
    })();
    h.truncate_gc_roots(root_mark);
    res
}

// ============================================================================
// Extended Number & Boolean
// ============================================================================

fn install_extended_number_and_boolean(heap: &mut Heap) {
    let nproto = heap.protos.number_proto;
    let nmethods: &[(&str, u16, NativeFn)] = &[
        ("toExponential", 1, number_to_exponential),
        ("toPrecision", 1, number_to_precision),
        ("toLocaleString", 0, |h, _, t, _| {
            let n = h.this_number_value(t, "Number.prototype.toLocaleString")?;
            let s = h.value_to_string(JsValue::from_number(n));
            Ok(JsValue::from_str_id(h.alloc_string(s)))
        }),
        ("valueOf", 0, |h, _, t, _| {
            Ok(JsValue::from_number(
                h.this_number_value(t, "Number.prototype.valueOf")?,
            ))
        }),
    ];
    for &(name, arity, f) in nmethods {
        let fid = install_method(heap, nproto, name, arity, f);
        let k = heap.intern(name);
        heap.number_methods.insert(k, fid);
    }

    let bproto = heap.protos.boolean_proto;
    let bmethods: &[(&str, u16, NativeFn)] = &[
        ("toString", 0, |h, _, t, _| {
            let s = if h.this_boolean_value(t, "Boolean.prototype.toString")? {
                h.well_known.true_str
            } else {
                h.well_known.false_str
            };
            Ok(JsValue::from_str_id(s))
        }),
        ("valueOf", 0, |h, _, t, _| {
            Ok(JsValue::from_bool(
                h.this_boolean_value(t, "Boolean.prototype.valueOf")?,
            ))
        }),
    ];
    for &(name, arity, f) in bmethods {
        let fid = install_method(heap, bproto, name, arity, f);
        let k = heap.intern(name);
        heap.boolean_methods.insert(k, fid);
    }
}

fn number_to_exponential(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let n = h.this_number_value(t, "Number.prototype.toExponential")?;
    let fd = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let digits = h.to_number_checked(inv, fd)?;
    if !n.is_finite() {
        return Ok(JsValue::from_str_id(
            h.alloc_string(h.value_to_string(JsValue::from_f64(n))),
        ));
    }
    let digits = if digits.is_nan() { 0.0 } else { digits.trunc() };
    if !(0.0..=100.0).contains(&digits) {
        return Err(JsError::range_error(
            "toExponential() argument must be between 0 and 100",
        ));
    }
    let formatted = if fd.is_undefined() {
        format_js_exp_auto(n)
    } else {
        format_js_exp(n, digits as usize)
    };
    Ok(JsValue::from_str_id(h.alloc_string(formatted)))
}

/// Formats the finite `n` with `digits` digits after the decimal point in
/// exponential notation for `Number.prototype.toExponential`. A tie rounds to the
/// larger magnitude, as ECMA-262 specifies.
fn format_js_exp(n: f64, digits: usize) -> String {
    let sign = if n < 0.0 { "-" } else { "" };
    let x = n.abs();
    if x == 0.0 {
        let zeros = "0".repeat(digits);
        let frac = if digits == 0 {
            String::new()
        } else {
            format!(".{zeros}")
        };
        return format!("{sign}0{frac}e+0");
    }
    let (kept, exp) = rounded_significand(x, digits);
    let (head, tail) = kept.split_at(1);
    let frac = if tail.is_empty() {
        String::new()
    } else {
        format!(".{tail}")
    };
    let exp_sign = if exp < 0 { "-" } else { "+" };
    format!("{sign}{head}{frac}e{exp_sign}{}", exp.abs())
}

/// Returns the leading digit and `digits` fractional digits, with the
/// exponent after rounding ties toward the larger magnitude.
fn rounded_significand(x: f64, digits: usize) -> (String, i32) {
    // 800 digits hold the exact decimal expansion of any `f64`, so the first
    // dropped digit decides the rounding.
    let exact = format!("{x:.800e}");
    let (mant, exp) = exact.split_once('e').expect("exponential format");
    let mut exp: i32 = exp.parse().expect("exponent");
    let all: Vec<u8> = mant.bytes().filter(|&b| b != b'.').collect();
    let mut kept = all[..=digits].to_vec();
    if all[digits + 1] >= b'5' && round_up_decimal(&mut kept) {
        kept.insert(0, b'1');
        kept.pop();
        exp += 1;
    }
    let kept = String::from_utf8(kept).expect("ASCII digits");
    (kept, exp)
}

/// Adds one unit in the last place to the ASCII decimal digits `digits`. Returns
/// `true` when the carry leaves the first digit, which leaves all digits `0`.
fn round_up_decimal(digits: &mut [u8]) -> bool {
    for d in digits.iter_mut().rev() {
        if *d == b'9' {
            *d = b'0';
        } else if d.is_ascii_digit() {
            *d += 1;
            return false;
        }
    }
    true
}

/// Formats the finite `n`, whose magnitude is below 10^21, with `digits` digits
/// after the decimal point for `Number.prototype.toFixed`. A tie rounds to the
/// larger magnitude, as ECMA-262 specifies.
pub(crate) fn format_js_fixed(n: f64, digits: usize) -> String {
    let sign = if n < 0.0 { "-" } else { "" };
    let x = n.abs();
    if !is_fixed_tie(x, digits) {
        return format!("{sign}{x:.digits$}");
    }
    // Rust rounds a tie to even. A tie has exactly `digits + 1` fraction digits,
    // so this string is exact; round its last digit `5` up.
    let exact = format!("{x:.*}", digits + 1);
    let mut kept = exact.as_bytes()[..exact.len() - 1].to_vec();
    if kept.last() == Some(&b'.') {
        kept.pop();
    }
    let carry = round_up_decimal(&mut kept);
    let kept = String::from_utf8(kept).expect("ASCII digits");
    if carry {
        format!("{sign}1{kept}")
    } else {
        format!("{sign}{kept}")
    }
}

/// Returns whether the positive finite `x` lies exactly halfway between two
/// multiples of 10^-`digits`: `x * 10^digits * 2` is an odd integer.
fn is_fixed_tie(x: f64, digits: usize) -> bool {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1 << 52) - 1);
    let (mut m, mut e) = if biased == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), biased - 1075)
    };
    if m == 0 {
        return false;
    }
    let tz = m.trailing_zeros();
    m >>= tz;
    e += tz as i32;
    // x * 10^d * 2 = m * 5^d * 2^(d + e + 1) with an odd m, which is an odd
    // integer exactly when d + e + 1 is 0.
    m & 1 == 1 && e == -(digits as i32 + 1)
}

fn format_js_exp_auto(n: f64) -> String {
    // `-0` formats as `0e+0`.
    let n = if n == 0.0 { 0.0 } else { n };
    let raw = format!("{n:e}");
    normalize_exp_sign(raw)
}

fn normalize_exp_sign(raw: String) -> String {
    if let Some((mant, exp)) = raw.split_once('e') {
        if exp.starts_with('-') {
            format!("{mant}e{exp}")
        } else {
            format!("{mant}e+{exp}")
        }
    } else {
        raw
    }
}

fn number_to_precision(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let n = h.this_number_value(t, "Number.prototype.toPrecision")?;
    let Some(&prec_arg) = a.first() else {
        return Ok(JsValue::from_str_id(
            h.alloc_string(h.value_to_string(JsValue::from_f64(n))),
        ));
    };
    if prec_arg.is_undefined() {
        return Ok(JsValue::from_str_id(
            h.alloc_string(h.value_to_string(JsValue::from_f64(n))),
        ));
    }
    let p_num = h.to_number_checked(inv, prec_arg)?;
    if !n.is_finite() {
        return Ok(JsValue::from_str_id(
            h.alloc_string(h.value_to_string(JsValue::from_f64(n))),
        ));
    }
    if !p_num.is_finite() {
        return Err(JsError::range_error(
            "toPrecision() argument must be between 1 and 100",
        ));
    }
    let p = p_num.trunc() as i32;
    if !(1..=100).contains(&p) {
        return Err(JsError::range_error(
            "toPrecision() argument must be between 1 and 100",
        ));
    }
    let p = p as usize;
    let s = if n == 0.0 {
        if p == 1 {
            "0".to_owned()
        } else {
            format!("0.{}", "0".repeat(p - 1))
        }
    } else {
        let sign = if n < 0.0 { "-" } else { "" };
        let (digits, exp) = rounded_significand(n.abs(), p - 1);
        if exp < -6 || exp >= p as i32 {
            let exp_sign = if exp >= 0 { "+" } else { "-" };
            let exp_abs = exp.unsigned_abs();
            if p == 1 {
                format!("{sign}{digits}e{exp_sign}{exp_abs}")
            } else {
                format!(
                    "{sign}{}.{}e{exp_sign}{exp_abs}",
                    &digits[..1],
                    &digits[1..]
                )
            }
        } else if exp == p as i32 - 1 {
            format!("{sign}{digits}")
        } else if exp >= 0 {
            let split = (exp + 1) as usize;
            format!("{sign}{}.{}", &digits[..split], &digits[split..])
        } else {
            let zeros = "0".repeat((-exp - 1) as usize);
            format!("{sign}0.{zeros}{digits}")
        }
    };
    Ok(JsValue::from_str_id(h.alloc_string(s)))
}

// ============================================================================
// Extended Map & ES2025 Set Methods
// ============================================================================

/// Replaces the native function `ctor` of the global `name` with a built-in
/// function object, which can have static methods. The object runs `ctor` for `new`
/// and throws a `TypeError` for a call without `new`.
fn wrap_native_ctor(heap: &mut Heap, name: &str, ctor: JsValue, proto: ObjId) -> ObjId {
    let construct = ctor
        .as_native_fn_id()
        .expect("a built-in constructor is a native function");
    let arity = heap.native_fn(construct).arity;
    let slots = NativeCallSlots {
        call: heap.register_native_fn(name, arity, throw_collection_ctor_requires_new),
        construct: Some(construct),
        is_constructor: true,
    };
    let obj = heap.alloc_object();
    heap.init_builtin_function(obj, slots, Some(proto));
    heap.set_global(name, JsValue::from_obj_id(obj));
    obj
}

fn throw_collection_ctor_requires_new(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error("Constructor requires 'new'"))
}

/// Defines a non-enumerable, configurable getter named `fn_name` for `key` on `obj`.
fn define_builtin_getter(heap: &mut Heap, obj: ObjId, key: PropKey, fn_name: &str, func: NativeFn) {
    let getter = JsValue::from_native_fn_id(heap.register_native_fn(fn_name, 0, func));
    heap.object_define_own_property(
        obj,
        key,
        None,
        None,
        Some(getter),
        Some(JsValue::UNDEFINED),
        Some(false),
        Some(true),
    )
    .expect("built-in accessor property definition");
}

/// Defines the `Symbol.species` getter on `ctor`, the `size` getter and the
/// `Symbol.toStringTag` property on `proto` of `Map` or `Set`.
fn install_collection_accessors(
    heap: &mut Heap,
    ctor: ObjId,
    proto: ObjId,
    tag: &str,
    size_getter: NativeFn,
) {
    let species = PropKey::Sym(heap.well_known_symbols.species);
    define_builtin_getter(
        heap,
        ctor,
        species,
        "get [Symbol.species]",
        array_proto::species_getter,
    );
    let size = PropKey::Str(heap.intern("size"));
    define_builtin_getter(heap, proto, size, "get size", size_getter);
    crate::temporal::define_to_string_tag(heap, proto, tag);
}

fn map_size_getter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    match this_val.as_map_id() {
        Some(mid) => Ok(JsValue::from_number(heap.get_map(mid).len as f64)),
        None => Err(JsError::type_error("Map.prototype.size requires a Map")),
    }
}

fn set_size_getter(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    match this_val.as_set_id() {
        Some(sid) => Ok(JsValue::from_number(heap.get_set(sid).len as f64)),
        None => Err(JsError::type_error("Set.prototype.size requires a Set")),
    }
}

fn install_extended_map_and_set(heap: &mut Heap) {
    let k_map = heap.intern("Map");
    if let Some(old_map) = heap.get_global(k_map) {
        let proto = heap.protos.map_proto;
        let map_ctor = if let Some(oid) = old_map.as_obj_id() {
            oid
        } else {
            wrap_native_ctor(heap, "Map", old_map, proto)
        };
        install_method(heap, map_ctor, "groupBy", 2, map_group_by);
        install_collection_accessors(heap, map_ctor, proto, "Map", map_size_getter);
    }
    let k_set = heap.intern("Set");
    if let Some(old_set) = heap.get_global(k_set) {
        let proto = heap.protos.set_proto;
        let set_ctor = if let Some(oid) = old_set.as_obj_id() {
            oid
        } else {
            wrap_native_ctor(heap, "Set", old_set, proto)
        };
        install_collection_accessors(heap, set_ctor, proto, "Set", set_size_getter);
    }
    let mproto = heap.protos.map_proto;
    let m_goi = install_method(heap, mproto, "getOrInsert", 2, map_get_or_insert);
    let m_goic = install_method(
        heap,
        mproto,
        "getOrInsertComputed",
        2,
        map_get_or_insert_computed,
    );
    let k_goi = heap.intern("getOrInsert");
    let k_goic = heap.intern("getOrInsertComputed");
    heap.map_methods.insert(k_goi, m_goi);
    heap.map_methods.insert(k_goic, m_goic);

    let sproto = heap.protos.set_proto;
    let set_methods: &[(&str, u16, NativeFn)] = &[
        ("union", 1, set_union),
        ("intersection", 1, set_intersection),
        ("difference", 1, set_difference),
        ("symmetricDifference", 1, set_symmetric_difference),
        ("isSubsetOf", 1, set_is_subset_of),
        ("isSupersetOf", 1, set_is_superset_of),
        ("isDisjointFrom", 1, set_is_disjoint_from),
    ];
    for &(name, arity, f) in set_methods {
        let fid = install_method(heap, sproto, name, arity, f);
        let k = heap.intern(name);
        heap.set_methods.insert(k, fid);
    }
}

fn map_group_by(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let items = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    if items.is_nullish() {
        return Err(JsError::type_error(
            "Map.groupBy requires an iterable object",
        ));
    }
    let cb = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !h.is_callable_val(cb) {
        return Err(JsError::type_error(
            "Map.groupBy callback must be a function",
        ));
    }
    let record = h.get_iterator_record(inv, items, false)?;
    let mid = h.alloc_map();
    let root_mark = h.temp_roots_mark();
    h.push_temp_root(record.iterator);
    if let Some(next_fn) = record.next_method {
        h.push_temp_root(next_fn);
    }
    h.push_temp_root(JsValue::from_map_id(mid));
    let loop_res = (|| -> JsResult<()> {
        let mut i: u64 = 0;
        loop {
            let (item, done) = h.iterator_record_step(inv, record)?;
            if done {
                break;
            }
            let item_mark = h.temp_roots_mark();
            h.push_temp_root(item);
            let step_res = (|| -> JsResult<()> {
                let key = match inv.invoke(
                    h,
                    cb,
                    JsValue::UNDEFINED,
                    &[item, JsValue::from_number(i as f64)],
                ) {
                    Ok(v) => v,
                    Err(err) => {
                        h.iterator_close_on_error(inv, record.iterator, &err);
                        return Err(err);
                    }
                };
                let ck = h.to_collection_key(key);
                let existing_aid = h.get_map(mid).index.get(&ck).and_then(|&slot| {
                    h.get_map(mid).entries[slot].and_then(|(_, v)| v.as_arr_id())
                });
                if let Some(aid) = existing_aid {
                    h.charge_array_growth(1)?;
                    h.get_array_mut(aid).elements.push(item);
                    h.sync_array_view(aid);
                } else {
                    let aid = h.alloc_array(vec![item]);
                    let map = h.get_map_mut(mid);
                    let slot = map.entries.len();
                    map.entries.push(Some((key, JsValue::from_arr_id(aid))));
                    map.index.insert(ck, slot);
                    map.len += 1;
                    h.charge_map_entry();
                }
                Ok(())
            })();
            h.truncate_temp_roots(item_mark);
            step_res?;
            i += 1;
        }
        Ok(())
    })();
    h.truncate_temp_roots(root_mark);
    loop_res?;
    Ok(JsValue::from_map_id(mid))
}

fn map_get_or_insert(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(mid) = t.as_map_id() else {
        return Err(JsError::type_error(
            "Map.prototype.getOrInsert requires a Map",
        ));
    };
    let key = canonicalize_collection_key(a.first().copied().unwrap_or(JsValue::UNDEFINED));
    let default_val = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let ck = h.to_collection_key(key);
    if let Some(&slot) = h.get_map(mid).index.get(&ck)
        && let Some((_, val)) = h.get_map(mid).entries[slot]
    {
        return Ok(val);
    }
    let map = h.get_map_mut(mid);
    let slot = map.entries.len();
    map.entries.push(Some((key, default_val)));
    map.index.insert(ck, slot);
    map.len += 1;
    h.charge_map_entry();
    Ok(default_val)
}

fn map_get_or_insert_computed(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(mid) = t.as_map_id() else {
        return Err(JsError::type_error(
            "Map.prototype.getOrInsertComputed requires a Map",
        ));
    };
    let cb = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !h.is_callable_val(cb) {
        return Err(JsError::type_error("callback is not a function"));
    }
    let key = canonicalize_collection_key(a.first().copied().unwrap_or(JsValue::UNDEFINED));
    let ck = h.to_collection_key(key);
    if let Some(&slot) = h.get_map(mid).index.get(&ck)
        && let Some((_, val)) = h.get_map(mid).entries[slot]
    {
        return Ok(val);
    }
    let root_mark = h.push_gc_root(key);
    let computed_res = inv.invoke(h, cb, JsValue::UNDEFINED, &[key]);
    h.truncate_gc_roots(root_mark);
    let computed = computed_res?;
    let map = h.get_map_mut(mid);
    if let Some(&slot) = map.index.get(&ck) {
        map.entries[slot] = Some((key, computed));
    } else {
        let slot = map.entries.len();
        map.entries.push(Some((key, computed)));
        map.index.insert(ck, slot);
        map.len += 1;
        h.charge_map_entry();
    }
    Ok(computed)
}

/// A Set Record (ECMA-262 `GetSetRecord`): a set-like object, its integral size, and its
/// `has` and `keys` methods.
#[derive(Clone, Copy)]
struct SetRecord {
    obj: JsValue,
    size: f64,
    has: JsValue,
    keys: JsValue,
    /// The target of `obj` when `obj` is a `Set` and `has` is the built-in
    /// `Set.prototype.has`, whose call has no observable effect.
    builtin_has: Option<sje_value::SetId>,
}

/// `CanonicalizeKeyedCollectionKey(key)`: converts `-0` to `+0`.
fn canonicalize_collection_key(key: JsValue) -> JsValue {
    if key.as_number() == Some(0.0) {
        JsValue::ZERO
    } else {
        key
    }
}

/// `GetSetRecord(obj)`.
///
/// Pushes the methods on the temporary root stack; the caller truncates it.
fn get_set_record(h: &mut Heap, inv: &mut dyn JsInvoker, obj: JsValue) -> JsResult<SetRecord> {
    if !obj.is_object_like() {
        return Err(JsError::type_error(
            "Set method argument must be a Set-like object",
        ));
    }
    let k_size = h.intern("size");
    let raw_size = h.get_property_invoker(inv, obj, k_size)?;
    h.push_temp_root(raw_size);
    let num_size = h.to_number_checked(inv, raw_size)?;
    if num_size.is_nan() {
        return Err(JsError::type_error("Set-like size must be a number"));
    }
    let size = num_size.trunc();
    if size < 0.0 {
        return Err(JsError::range_error("Set-like size must be non-negative"));
    }
    let k_has = h.intern("has");
    let has = h.get_property_invoker(inv, obj, k_has)?;
    if !h.is_callable_val(has) {
        return Err(JsError::type_error(
            "Set-like object must have a has() method",
        ));
    }
    h.push_temp_root(has);
    let k_keys = h.intern("keys");
    let keys = h.get_property_invoker(inv, obj, k_keys)?;
    if !h.is_callable_val(keys) {
        return Err(JsError::type_error(
            "Set-like object must have a keys() method",
        ));
    }
    h.push_temp_root(keys);
    let builtin_has = obj.as_set_id().filter(|_| {
        has.as_native_fn_id()
            .is_some_and(|f| h.set_methods.get(&k_has) == Some(&f))
    });
    Ok(SetRecord {
        obj,
        size,
        has,
        keys,
        builtin_has,
    })
}

/// Calls `rec.has(value)` and converts the result to a boolean.
fn set_record_has(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    rec: &SetRecord,
    value: JsValue,
) -> JsResult<bool> {
    if let Some(sid) = rec.builtin_has {
        return Ok(set_has_elem(h, sid, value));
    }
    let mark = h.temp_roots_mark();
    h.push_temp_root(value);
    let res = inv.invoke(h, rec.has, rec.obj, &[value]);
    h.truncate_temp_roots(mark);
    Ok(h.to_boolean(res?))
}

/// `GetIteratorFromMethod(rec.obj, rec.keys)`.
///
/// Pushes the iterator on the temporary root stack; the caller truncates it.
fn set_record_keys(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    rec: &SetRecord,
) -> JsResult<IteratorRecord> {
    let iterator = inv.invoke(h, rec.keys, rec.obj, &[])?;
    if !iterator.is_object_like() {
        return Err(JsError::type_error(
            "keys() of a Set-like object must return an object",
        ));
    }
    h.push_temp_root(iterator);
    let record = h.get_iterator_direct(inv, iterator)?;
    if let Some(next) = record.next_method {
        h.push_temp_root(next);
    }
    Ok(record)
}

/// Returns the next entry of the `[[SetData]]` list of `sid` at or after the list index
/// `*idx`, and advances `*idx` past it. Returns `None` at the end of the list and
/// `Some(None)` for an empty slot.
///
/// `*idx` is an index into the spec's `[[SetData]]` list, so elements that a callback adds
/// after `clear()` are still visited.
fn set_data_next(h: &Heap, sid: sje_value::SetId, idx: &mut usize) -> Option<Option<JsValue>> {
    let set = h.get_set(sid);
    let pos = set.order.position(*idx);
    let entry = *set.entries.get(pos)?;
    *idx = set.order.cursor(pos) + 1;
    Some(entry)
}

/// Returns `true` when `rec.has` returns `want` for some element of the set `sid`, visiting
/// the elements in order. The set may change during the calls.
fn set_any_in_record(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    sid: sje_value::SetId,
    rec: &SetRecord,
    want: bool,
) -> JsResult<bool> {
    let mut idx = 0;
    while let Some(entry) = set_data_next(h, sid, &mut idx) {
        if let Some(v) = entry
            && set_record_has(h, inv, rec, v)? == want
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Allocates a new `Set` with the elements of `sid` and pushes it on the temporary root
/// stack.
fn copy_set(h: &mut Heap, sid: sje_value::SetId) -> sje_value::SetId {
    let out = h.alloc_set();
    h.push_temp_root(JsValue::from_set_id(out));
    let src = h.get_set(sid);
    let copy = if src.len == src.entries.len() {
        JsSet {
            entries: src.entries.clone(),
            index: src.index.clone(),
            len: src.len,
            ..JsSet::default()
        }
    } else {
        let mut copy = JsSet::default();
        for v in src.entries.iter().flatten() {
            copy.index
                .insert(h.to_collection_key(*v), copy.entries.len());
            copy.entries.push(Some(*v));
        }
        copy.len = copy.entries.len();
        copy
    };
    let bytes = copy.len * size_of::<Option<JsValue>>();
    *h.get_set_mut(out) = copy;
    h.charge_heap(bytes);
    h.charge_gc_growth(bytes);
    out
}

fn set_has_elem(h: &Heap, sid: sje_value::SetId, v: JsValue) -> bool {
    let ck = h.to_collection_key(v);
    h.get_set(sid).index.contains_key(&ck)
}

fn set_insert_elem(h: &mut Heap, sid: sje_value::SetId, v: JsValue) {
    let ck = h.to_collection_key(v);
    let s = h.get_set_mut(sid);
    if !s.index.contains_key(&ck) {
        let slot = s.entries.len();
        s.entries.push(Some(v));
        s.index.insert(ck, slot);
        s.len += 1;
        h.charge_set_entry();
    }
}

fn set_remove_elem(h: &mut Heap, sid: sje_value::SetId, v: JsValue) {
    let ck = h.to_collection_key(v);
    let s = h.get_set_mut(sid);
    if let Some(slot) = s.index.remove(&ck) {
        s.entries[slot] = None;
        s.len -= 1;
        s.order.compact(&mut s.entries, &mut s.index);
    }
}

/// Runs the body of a set method of the `Set` `this_val` with the argument `other`, and
/// releases the temporary roots that the body pushes.
fn with_set_method<T>(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    name: &str,
    body: impl FnOnce(&mut Heap, &mut dyn JsInvoker, sje_value::SetId, SetRecord) -> JsResult<T>,
) -> JsResult<T> {
    let Some(sid) = this_val.as_set_id() else {
        return Err(JsError::type_error(format!(
            "Set.prototype.{name} requires a Set"
        )));
    };
    let other = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let mark = h.temp_roots_mark();
    let res = get_set_record(h, inv, other).and_then(|rec| body(h, inv, sid, rec));
    h.truncate_temp_roots(mark);
    res
}

fn set_union(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    with_set_method(h, inv, t, a, "union", |h, inv, sid, rec| {
        let keys = set_record_keys(h, inv, &rec)?;
        let out = copy_set(h, sid);
        loop {
            let (v, done) = h.iterator_record_step(inv, keys)?;
            if done {
                break;
            }
            set_insert_elem(h, out, canonicalize_collection_key(v));
        }
        Ok(JsValue::from_set_id(out))
    })
}

fn set_intersection(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    with_set_method(h, inv, t, a, "intersection", |h, inv, sid, rec| {
        let out = h.alloc_set();
        h.push_temp_root(JsValue::from_set_id(out));
        if h.get_set(sid).len as f64 <= rec.size {
            let mut idx = 0;
            while let Some(entry) = set_data_next(h, sid, &mut idx) {
                if let Some(v) = entry
                    && set_record_has(h, inv, &rec, v)?
                {
                    set_insert_elem(h, out, v);
                }
            }
        } else {
            let keys = set_record_keys(h, inv, &rec)?;
            loop {
                let (v, done) = h.iterator_record_step(inv, keys)?;
                if done {
                    break;
                }
                if set_has_elem(h, sid, v) {
                    set_insert_elem(h, out, canonicalize_collection_key(v));
                }
            }
        }
        Ok(JsValue::from_set_id(out))
    })
}

fn set_difference(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    with_set_method(h, inv, t, a, "difference", |h, inv, sid, rec| {
        let out = copy_set(h, sid);
        if h.get_set(sid).len as f64 <= rec.size {
            let mut idx = 0;
            while let Some(entry) = set_data_next(h, out, &mut idx) {
                if let Some(v) = entry
                    && set_record_has(h, inv, &rec, v)?
                {
                    set_remove_elem(h, out, v);
                }
            }
        } else {
            let keys = set_record_keys(h, inv, &rec)?;
            loop {
                let (v, done) = h.iterator_record_step(inv, keys)?;
                if done {
                    break;
                }
                set_remove_elem(h, out, v);
            }
        }
        Ok(JsValue::from_set_id(out))
    })
}

fn set_symmetric_difference(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    with_set_method(h, inv, t, a, "symmetricDifference", |h, inv, sid, rec| {
        let keys = set_record_keys(h, inv, &rec)?;
        let out = copy_set(h, sid);
        loop {
            let (v, done) = h.iterator_record_step(inv, keys)?;
            if done {
                break;
            }
            let v = canonicalize_collection_key(v);
            let in_result = set_has_elem(h, out, v);
            if set_has_elem(h, sid, v) {
                if in_result {
                    set_remove_elem(h, out, v);
                }
            } else if !in_result {
                set_insert_elem(h, out, v);
            }
        }
        Ok(JsValue::from_set_id(out))
    })
}

fn set_is_subset_of(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    with_set_method(h, inv, t, a, "isSubsetOf", |h, inv, sid, rec| {
        if h.get_set(sid).len as f64 > rec.size {
            return Ok(JsValue::FALSE);
        }
        let missing = set_any_in_record(h, inv, sid, &rec, false)?;
        Ok(JsValue::from_bool(!missing))
    })
}

/// Returns `true` when `pred(value)` is `true` for some value of the `keys()` iterator of
/// `rec`, and closes the iterator in that case.
fn set_record_keys_any(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    rec: &SetRecord,
    pred: impl Fn(&Heap, JsValue) -> bool,
) -> JsResult<bool> {
    let keys = set_record_keys(h, inv, rec)?;
    loop {
        let (v, done) = h.iterator_record_step(inv, keys)?;
        if done {
            return Ok(false);
        }
        if pred(h, v) {
            h.iterator_close_normal(inv, keys.iterator)?;
            return Ok(true);
        }
    }
}

fn set_is_superset_of(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    with_set_method(h, inv, t, a, "isSupersetOf", |h, inv, sid, rec| {
        if (h.get_set(sid).len as f64) < rec.size {
            return Ok(JsValue::FALSE);
        }
        let missing = set_record_keys_any(h, inv, &rec, |h, v| !set_has_elem(h, sid, v))?;
        Ok(JsValue::from_bool(!missing))
    })
}

fn set_is_disjoint_from(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    with_set_method(h, inv, t, a, "isDisjointFrom", |h, inv, sid, rec| {
        let shared = if h.get_set(sid).len as f64 <= rec.size {
            set_any_in_record(h, inv, sid, &rec, true)?
        } else {
            set_record_keys_any(h, inv, &rec, |h, v| set_has_elem(h, sid, v))?
        };
        Ok(JsValue::from_bool(!shared))
    })
}

// ============================================================================
// Extended Errors (URIError, EvalError, { cause }, Error.isError) & Global URI
// ============================================================================

fn install_extended_errors_and_uri(heap: &mut Heap) {
    install_error_constructors(heap);

    // Global URI functions
    let globals: &[(&str, u16, NativeFn)] = &[
        ("encodeURI", 1, global_encode_uri),
        ("decodeURI", 1, global_decode_uri),
        ("encodeURIComponent", 1, global_encode_uri_component),
        ("decodeURIComponent", 1, global_decode_uri_component),
    ];
    for &(name, arity, f) in globals {
        let id = heap.register_native_fn(name, arity, f);
        heap.set_global(name, JsValue::from_native_fn_id(id));
    }
}

fn error_proto_to_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    const MAX_ERROR_TO_STRING_DEPTH: u32 = 64;

    if !this_val.is_object_like() {
        return Err(JsError::type_error(
            "Error.prototype.toString called on non-object",
        ));
    }
    if heap.error_to_string_depth >= MAX_ERROR_TO_STRING_DEPTH {
        return Err(JsError::range_error("Maximum call stack size exceeded"));
    }
    heap.error_to_string_depth += 1;
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(this_val);
    let res = (|| -> JsResult<JsValue> {
        let k_name = heap.well_known.name;
        let name_prop = heap.get_property_invoker(invoker, this_val, k_name)?;
        let name = if name_prop.is_undefined() {
            "Error".to_owned()
        } else {
            let sid = heap.to_string_checked(invoker, name_prop)?;
            heap.get_str(sid).to_owned()
        };
        let k_msg = heap.well_known.message;
        let msg_prop = heap.get_property_invoker(invoker, this_val, k_msg)?;
        let msg = if msg_prop.is_undefined() {
            String::new()
        } else {
            let sid = heap.to_string_checked(invoker, msg_prop)?;
            heap.get_str(sid).to_owned()
        };
        let out = if name.is_empty() {
            msg
        } else if msg.is_empty() {
            name
        } else {
            format!("{name}: {msg}")
        };
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
    })();
    heap.truncate_temp_roots(root_mark);
    heap.error_to_string_depth -= 1;
    res
}

/// `get Error.prototype.stack`: an empty string for an object with an
/// `[[ErrorData]]` internal slot, because the engine does not capture stack
/// frames, and `undefined` for other objects.
fn error_proto_get_stack(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if !this_val.is_object_like() {
        return Err(JsError::type_error(
            "Error.prototype.stack getter called on non-object",
        ));
    }
    let has_error_data = this_val.is_error()
        || this_val
            .as_obj_id()
            .is_some_and(|oid| heap.is_branded_error(oid));
    Ok(if has_error_data {
        JsValue::from_str_id(heap.well_known.empty)
    } else {
        JsValue::UNDEFINED
    })
}

/// `set Error.prototype.stack`: defines or sets an own `stack` property on the
/// receiver (`SetterThatIgnoresPrototypeProperties`).
fn error_proto_set_stack(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if !this_val.is_object_like() {
        return Err(JsError::type_error(
            "Error.prototype.stack setter called on non-object",
        ));
    }
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !value.is_string() {
        return Err(JsError::type_error("Error stack must be a string"));
    }
    if this_val == JsValue::from_obj_id(heap.protos.error_proto) {
        return Err(JsError::type_error(
            "Cannot assign to stack of Error.prototype",
        ));
    }
    let key = PropKey::Str(heap.well_known.stack);
    let desc = heap.get_own_property_descriptor_val(invoker, this_val, key)?;
    if desc.is_undefined() {
        heap.create_data_property(invoker, this_val, key, value)?;
    } else if !heap.set_prop_key_invoker(invoker, this_val, key, value)? {
        return Err(JsError::type_error(
            "Cannot assign to read only property 'stack'",
        ));
    }
    Ok(JsValue::UNDEFINED)
}

/// Defines a data property with explicit attributes on a built-in object during setup.
fn define_builtin_prop(
    heap: &mut Heap,
    obj: ObjId,
    key: &str,
    value: JsValue,
    writable: bool,
    enumerable: bool,
) {
    let key = PropKey::Str(heap.intern(key));
    heap.object_define_own_property(
        obj,
        key,
        Some(value),
        Some(writable),
        None,
        None,
        Some(enumerable),
        Some(true),
    )
    .expect("built-in property is configurable");
}

/// Creates the constructor `name` (ECMA-262 20.5.1, 20.5.6.1) and its `prototype` object with
/// the `constructor`, `name`, and `message` properties, and binds it on the global object.
fn install_error_constructor(
    heap: &mut Heap,
    name: &str,
    length: i32,
    func: NativeFn,
    ctor_proto: ObjId,
) -> ObjId {
    let state = heap.alloc_object();
    let k_ename = heap.intern("__err_name__");
    let name_val = JsValue::from_str_id(heap.intern(name));
    heap.set_object_prop(state, k_ename, name_val);
    let ctor = heap.alloc_exotic_object(
        Some(ctor_proto),
        ExoticObject::BoundNative {
            func,
            state,
            is_constructor: true,
        },
    );
    let proto = heap.error_proto_for(name);
    let ctor_val = JsValue::from_obj_id(ctor);
    define_builtin_prop(
        heap,
        ctor,
        "length",
        JsValue::from_i32(length),
        false,
        false,
    );
    define_builtin_prop(heap, ctor, "name", name_val, false, false);
    let k_proto = PropKey::Str(heap.well_known.prototype);
    heap.object_define_own_property(
        ctor,
        k_proto,
        Some(JsValue::from_obj_id(proto)),
        Some(false),
        None,
        None,
        Some(false),
        Some(false),
    )
    .expect("new constructor has no prototype property");
    let empty = JsValue::from_str_id(heap.well_known.empty);
    define_builtin_prop(heap, proto, "constructor", ctor_val, true, false);
    define_builtin_prop(heap, proto, "name", name_val, true, false);
    define_builtin_prop(heap, proto, "message", empty, true, false);

    heap.set_global(name, ctor_val);
    let global = heap.global_obj;
    define_builtin_prop(heap, global, name, ctor_val, true, false);
    ctor
}

/// Installs `Error`, the NativeError constructors, `AggregateError`, and `SuppressedError`.
fn install_error_constructors(heap: &mut Heap) {
    let function_proto = heap.protos.function_proto;
    let error = install_error_constructor(heap, "Error", 1, error_ctor, function_proto);
    let err_proto = heap.protos.error_proto;
    let to_string = install_method(heap, err_proto, "toString", 0, error_proto_to_string);
    let to_string = JsValue::from_native_fn_id(to_string);
    define_builtin_prop(heap, err_proto, "toString", to_string, true, false);
    let get_stack = heap.register_native_fn("get stack", 0, error_proto_get_stack);
    let set_stack = heap.register_native_fn("set stack", 1, error_proto_set_stack);
    let k_stack = PropKey::Str(heap.well_known.stack);
    heap.object_define_own_property(
        err_proto,
        k_stack,
        None,
        None,
        Some(JsValue::from_native_fn_id(get_stack)),
        Some(JsValue::from_native_fn_id(set_stack)),
        Some(false),
        Some(true),
    )
    .expect("Error.prototype accepts new properties");
    let is_error = install_method(heap, error, "isError", 1, error_is_error);
    let is_error = JsValue::from_native_fn_id(is_error);
    define_builtin_prop(heap, error, "isError", is_error, true, false);

    for name in crate::heap::NATIVE_ERROR_NAMES {
        let (length, func): (i32, NativeFn) = match name {
            "AggregateError" => (2, aggregate_error_ctor),
            "SuppressedError" => (3, suppressed_error_ctor),
            _ => (1, error_ctor),
        };
        install_error_constructor(heap, name, length, func, error);
    }
}

/// Reads the constructor name that `install_error_constructor` stores in the bound state.
fn error_ctor_name(heap: &mut Heap, state_val: JsValue) -> String {
    let k_ename = heap.intern("__err_name__");
    state_val
        .as_obj_id()
        .and_then(|oid| heap.get_object_prop(oid, k_ename).as_str_id())
        .map_or_else(|| "Error".to_owned(), |sid| heap.get_str(sid).to_owned())
}

/// Runs the common steps of the error constructors on a rooted new error object: defines
/// `message` when it is not `undefined` and, when `options` is given, `cause` per
/// InstallErrorCause (ECMA-262 20.5.8.1).
fn init_error_object(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    obj: ObjId,
    message: JsValue,
    options: Option<JsValue>,
) -> JsResult<()> {
    if !message.is_undefined() {
        let msg = heap.to_string_checked(invoker, message)?;
        let k_msg = heap.well_known.message;
        heap.define_non_enumerable_prop(obj, k_msg, JsValue::from_str_id(msg));
    }
    if let Some(opts) = options
        && opts.is_object_like()
    {
        let k_cause = heap.intern("cause");
        if heap.has_property_invoker(invoker, opts, JsValue::from_str_id(k_cause))? {
            let cause = heap.get_property_invoker(invoker, opts, k_cause)?;
            heap.define_non_enumerable_prop(obj, k_cause, cause);
        }
    }
    Ok(())
}

/// Allocates the error object for the constructor bound to `state_val` and runs `init` on it
/// with the object rooted.
fn construct_error(
    heap: &mut Heap,
    state_val: JsValue,
    args: &[JsValue],
    init: impl FnOnce(&mut Heap, ObjId) -> JsResult<()>,
) -> JsResult<JsValue> {
    let root_mark = heap.temp_roots_mark();
    heap.push_temp_root(state_val);
    for &arg in args {
        heap.push_temp_root(arg);
    }
    let name = error_ctor_name(heap, state_val);
    let obj = heap.alloc_error_object(&name, None);
    heap.push_temp_root(JsValue::from_obj_id(obj));
    let res = init(heap, obj).map(|()| JsValue::from_obj_id(obj));
    heap.truncate_temp_roots(root_mark);
    res
}

fn arg(args: &[JsValue], i: usize) -> JsValue {
    args.get(i).copied().unwrap_or(JsValue::UNDEFINED)
}

/// `Error` and NativeError constructors (`message`, `options`).
fn error_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    construct_error(heap, state_val, args, |heap, obj| {
        init_error_object(heap, invoker, obj, arg(args, 0), args.get(1).copied())
    })
}

/// `AggregateError(errors, message, options)` (ECMA-262 20.5.7.1.1).
fn aggregate_error_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    construct_error(heap, state_val, args, |heap, obj| {
        init_error_object(heap, invoker, obj, arg(args, 1), args.get(2).copied())?;
        let errors = heap.collect_iterable(invoker, arg(args, 0))?;
        let errors = JsValue::from_arr_id(heap.alloc_array(errors));
        let k_errors = heap.intern("errors");
        heap.define_non_enumerable_prop(obj, k_errors, errors);
        Ok(())
    })
}

/// `SuppressedError(error, suppressed, message)`.
fn suppressed_error_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    construct_error(heap, state_val, args, |heap, obj| {
        init_error_object(heap, invoker, obj, arg(args, 2), None)?;
        let k_err = heap.intern("error");
        let k_sup = heap.intern("suppressed");
        heap.define_non_enumerable_prop(obj, k_err, arg(args, 0));
        heap.define_non_enumerable_prop(obj, k_sup, arg(args, 1));
        Ok(())
    })
}

fn error_is_error(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let is_err = val.is_error()
        || val
            .as_obj_id()
            .is_some_and(|oid| heap.is_branded_error(oid));
    Ok(JsValue::from_bool(is_err))
}

fn encode_uri_impl(s: &str, preserve_reserved: bool) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let unescaped = ch.is_ascii_alphanumeric()
            || matches!(ch, '-' | '_' | '.' | '!' | '~' | '*' | '\'' | '(' | ')')
            || (preserve_reserved
                && matches!(
                    ch,
                    ';' | '/' | '?' | ':' | '@' | '&' | '=' | '+' | '$' | ',' | '#'
                ));
        if unescaped {
            out.push(ch);
        } else {
            let mut buf = [0u8; 4];
            for &b in ch.encode_utf8(&mut buf).as_bytes() {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

fn decode_pct_byte(bytes: &[u8], i: usize) -> JsResult<u8> {
    if i + 2 >= bytes.len() || bytes[i] != b'%' {
        return Err(JsError::runtime("URIError", "URI malformed"));
    }
    let hi = hex_val(bytes[i + 1]).ok_or_else(|| JsError::runtime("URIError", "URI malformed"))?;
    let lo = hex_val(bytes[i + 2]).ok_or_else(|| JsError::runtime("URIError", "URI malformed"))?;
    Ok((hi << 4) | lo)
}

fn decode_uri(h: &mut Heap, sid: sje_value::StrId, preserve_reserved: bool) -> JsResult<JsValue> {
    if !h.get_str(sid).contains('%') {
        return Ok(JsValue::from_str_id(sid));
    }
    if let Some(units) = h.unpaired_units(sid) {
        // Percent escapes are entirely ASCII. Copy non-ASCII runs verbatim,
        // including lone surrogates that cannot pass through a UTF-8 string.
        let mut out = Vec::with_capacity(units.len());
        for run in units.chunk_by(|a, b| (*a < 128) == (*b < 128)) {
            if run[0] < 128 {
                let ascii = String::from_utf16(run).expect("ASCII run");
                out.extend(decode_uri_impl(&ascii, preserve_reserved)?.encode_utf16());
            } else {
                out.extend_from_slice(run);
            }
        }
        return Ok(JsValue::from_str_id(h.alloc_utf16(&out)));
    }
    let out = decode_uri_impl(h.get_str(sid), preserve_reserved)?;
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}

fn decode_uri_impl(s: &str, preserve_reserved: bool) -> JsResult<String> {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let start = i;
        let b0 = decode_pct_byte(bytes, i)?;
        i += 3;
        if b0 < 0x80 {
            if preserve_reserved
                && matches!(
                    b0,
                    b';' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b',' | b'#'
                )
            {
                out.push_str(&s[start..start + 3]);
            } else {
                out.push(b0 as char);
            }
            continue;
        }
        let n = if b0 & 0xE0 == 0xC0 {
            2
        } else if b0 & 0xF0 == 0xE0 {
            3
        } else if b0 & 0xF8 == 0xF0 {
            4
        } else {
            return Err(JsError::runtime("URIError", "URI malformed"));
        };
        let mut buf = [0u8; 4];
        buf[0] = b0;
        for slot in &mut buf[1..n] {
            *slot = decode_pct_byte(bytes, i)?;
            i += 3;
        }
        let decoded = std::str::from_utf8(&buf[..n])
            .map_err(|_| JsError::runtime("URIError", "URI malformed"))?;
        out.push_str(decoded);
    }
    Ok(out)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn global_encode_uri(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let out = encode_uri_impl(h.get_str(sid), true);
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}
fn global_decode_uri(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    decode_uri(h, sid, true)
}
fn global_encode_uri_component(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let out = encode_uri_impl(h.get_str(sid), false);
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}
fn global_decode_uri_component(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    decode_uri(h, sid, false)
}

// ============================================================================
// Function.prototype.{bind, toString} & Full JSON (reviver, replacer, toJSON, rawJSON)
// ============================================================================

fn install_extended_function_and_json(heap: &mut Heap) {
    let fproto = heap.protos.function_proto;
    let f_bind = install_method(heap, fproto, "bind", 1, function_bind);
    let f_tostr = install_method(heap, fproto, "toString", 0, function_to_string);
    let k_bind = heap.intern("bind");
    let k_tostr = heap.intern("toString");
    heap.function_methods.insert(k_bind, f_bind);
    heap.function_methods.insert(k_tostr, f_tostr);
    // The property is not configurable, so a second installation keeps the first one.
    if heap.function_has_instance.is_none() {
        let has_instance =
            heap.register_native_fn("[Symbol.hasInstance]", 1, function_has_instance);
        let sym_has_instance = heap.well_known_symbols.has_instance;
        heap.object_define_own_property(
            fproto,
            PropKey::Sym(sym_has_instance),
            Some(JsValue::from_native_fn_id(has_instance)),
            Some(false),
            None,
            None,
            Some(false),
            Some(false),
        )
        .expect("Function.prototype[@@hasInstance] can be defined");
        heap.function_has_instance = Some(has_instance);
    }
    // `caller` and `arguments` (ECMA-262 §10.2.4 AddRestrictedFunctionProperties) share
    // one getter and setter function, `%ThrowTypeError%`.
    let restricted = heap.register_native_fn("", 0, function_restricted_property);
    heap.throw_type_error = Some(restricted);
    let restricted = JsValue::from_native_fn_id(restricted);
    for name in ["caller", "arguments"] {
        let key = PropKey::Str(heap.intern(name));
        heap.object_define_own_property(
            fproto,
            key,
            None,
            None,
            Some(restricted),
            Some(restricted),
            Some(false),
            Some(true),
        )
        .expect("Function.prototype accepts new properties");
    }

    let k_json = heap.intern("JSON");
    if let Some(json_oid) = heap.get_global(k_json).and_then(JsValue::as_obj_id) {
        install_method(heap, json_oid, "parse", 2, json_parse_full);
        install_method(heap, json_oid, "stringify", 3, json_stringify_full);
        install_method(heap, json_oid, "rawJSON", 1, json_raw_json);
        install_method(heap, json_oid, "isRawJSON", 1, json_is_raw_json);
    }
}

/// `%ThrowTypeError%`, the getter and setter of `Function.prototype.caller`,
/// `Function.prototype.arguments`, and the `callee` property of unmapped arguments
/// objects. It throws a TypeError, except for a non-arrow sloppy mode function
/// `this`: SJE does not track callers, so the getter returns `null` and the setter
/// does nothing for such a function.
fn function_restricted_property(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(fid) = this_val.as_func_id()
        && !heap.get_closure(fid).is_arrow
        && invoker.closure_is_strict(heap, fid) != Some(true)
    {
        return Ok(JsValue::NULL);
    }
    Err(JsError::type_error(
        "'caller' and 'arguments' are restricted function properties and cannot be accessed in this context",
    ))
}

/// `Function.prototype[@@hasInstance](V)` (ECMA-262 §20.2.3.6).
fn function_has_instance(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    Ok(JsValue::from_bool(
        heap.ordinary_has_instance(invoker, value, this_val)?,
    ))
}

fn function_bind(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if !heap.is_callable_val(this_val) {
        return Err(JsError::type_error(
            "Function.prototype.bind called on non-function",
        ));
    }
    let bound_this = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let bound_args = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        Vec::new()
    };
    let root_mark = heap.push_gc_root(this_val);
    heap.push_gc_root(bound_this);
    heap.push_gc_roots(&bound_args);
    let result = (|| -> JsResult<JsValue> {
        // BoundFunctionCreate: the bound function inherits from the prototype of its
        // target, which can be any object-like value, including a function.
        let bound_proto = heap.get_prototype_of_val(invoker, this_val)?;
        heap.push_gc_root(bound_proto);
        let len_key = heap.well_known.length;
        let bound_len = if heap.has_own_property_invoker(invoker, this_val, len_key)? {
            let target_len_val = heap.get_property_invoker(invoker, this_val, len_key)?;
            if target_len_val.is_number() {
                let n = heap.to_number(target_len_val);
                let l = if n.is_nan() {
                    0.0
                } else if n.is_infinite() {
                    n.max(0.0)
                } else {
                    n.trunc().max(0.0)
                };
                (l - bound_args.len() as f64).max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let name_key = heap.well_known.name;
        let target_name_val = heap.get_property_invoker(invoker, this_val, name_key)?;
        let target_name = target_name_val
            .as_str_id()
            .map(|sid| heap.get_str(sid).to_owned())
            .unwrap_or_default();
        let bound_name = format!("bound {target_name}");

        let bound_obj = heap.alloc_exotic_object_with_proto_value(
            bound_proto,
            ExoticObject::BoundFunction(Box::new(BoundFunctionState {
                target: this_val,
                bound_this,
                bound_args,
            })),
        );
        heap.object_define_own_property(
            bound_obj,
            crate::heap::PropKey::Str(len_key),
            Some(JsValue::from_number(bound_len)),
            Some(false),
            None,
            None,
            Some(false),
            Some(true),
        )?;
        let bound_name_val = JsValue::from_str_id(heap.alloc_string(bound_name));
        heap.object_define_own_property(
            bound_obj,
            crate::heap::PropKey::Str(name_key),
            Some(bound_name_val),
            Some(false),
            None,
            None,
            Some(false),
            Some(true),
        )?;
        Ok(JsValue::from_obj_id(bound_obj))
    })();
    heap.truncate_gc_roots(root_mark);
    result
}
fn function_to_string(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    if !heap.is_callable_val(this_val) {
        return Err(JsError::type_error(
            "Function.prototype.toString requires a callable receiver",
        ));
    }
    if let Some(fid) = this_val.as_func_id()
        && let Some(source) = invoker.closure_source_text(heap, fid)
    {
        return Ok(JsValue::from_str_id(heap.alloc_string(source)));
    }
    let name = if let Some(fid) = this_val.as_func_id() {
        heap.get_str(heap.get_closure(fid).name).to_owned()
    } else if let Some(nid) = this_val.as_native_fn_id() {
        heap.get_str(heap.native_fn(nid).name).to_owned()
    } else if let Some(slots) = this_val
        .as_obj_id()
        .and_then(|oid| heap.native_call_slots(oid))
    {
        heap.get_str(heap.native_fn(slots.call).name).to_owned()
    } else {
        String::new()
    };
    let name = native_function_name(&name);
    let s = format!("function {name}() {{ [native code] }}");
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

/// Returns the part of the function name `name` that the `NativeFunction` syntax
/// (ECMA-262 §20.2.3.5) can hold: an optional `get` or `set` prefix and a
/// property name. A name that is not a property name, such as the private name
/// `#f`, is omitted.
fn native_function_name(name: &str) -> &str {
    let rest = name
        .strip_prefix("get ")
        .or_else(|| name.strip_prefix("set "))
        .unwrap_or(name);
    let is_property_name = (rest.starts_with('[') && rest.ends_with(']'))
        || rest
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '$');
    if is_property_name { name } else { "" }
}

// --- Full JSON (reviver, replacer, toJSON, space, rawJSON/isRawJSON) ---

fn json_raw_json(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid =
        heap.to_string_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let text = heap.get_str(sid).to_owned();
    if text.is_empty()
        || text.starts_with([' ', '\t', '\n', '\r'])
        || text.ends_with([' ', '\t', '\n', '\r'])
    {
        return Err(JsError::syntax_error(
            "JSON.rawJSON cannot have leading or trailing whitespace",
        ));
    }
    let parsed = json_parse(heap, &text)?;
    if parsed.is_object_like() {
        return Err(JsError::syntax_error(
            "JSON.rawJSON text must represent a JSON primitive value",
        ));
    }
    let obj = heap.alloc_exotic_object(None, ExoticObject::RawJson);
    let k_raw = heap.intern("rawJSON");
    let text_v = JsValue::from_str_id(heap.alloc_string(text));
    heap.set_object_prop(obj, k_raw, text_v);
    heap.object_freeze(obj);
    Ok(JsValue::from_obj_id(obj))
}

fn json_is_raw_json(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ok = val
        .as_obj_id()
        .is_some_and(|oid| matches!(heap.get_object(oid).exotic(), Some(ExoticObject::RawJson)));
    Ok(JsValue::from_bool(ok))
}

fn push_json_parse_node_roots(heap: &mut Heap, node: &JsonParseNode) {
    match node {
        JsonParseNode::Primitive(val, _) => {
            heap.push_gc_root(*val);
        }
        JsonParseNode::Array(aid, children) => {
            heap.push_gc_root(JsValue::from_arr_id(*aid));
            for child in children {
                push_json_parse_node_roots(heap, child);
            }
        }
        JsonParseNode::Object(oid, children) => {
            heap.push_gc_root(JsValue::from_obj_id(*oid));
            for (&key, child) in children {
                heap.push_gc_root(JsValue::from_str_id(key));
                push_json_parse_node_roots(heap, child);
            }
        }
    }
}

fn json_parse_full(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let sid =
        heap.to_string_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let text = heap.get_str(sid).to_owned();
    let reviver = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let text = JsonSource::new(&text, heap.unpaired_units(sid));
    let (parsed, root_node) = text.parse(heap, heap.is_callable_val(reviver))?;
    let Some(root_node) = root_node else {
        return Ok(parsed);
    };
    let root = heap.alloc_object();
    let empty_key = heap.well_known.empty;
    heap.set_object_prop(root, empty_key, parsed);
    let root_val = JsValue::from_obj_id(root);
    let root_mark = heap.push_gc_root(root_val);
    heap.push_gc_root(parsed);
    heap.push_gc_root(reviver);
    push_json_parse_node_roots(heap, &root_node);
    let result = internalize_json_property(
        heap,
        invoker,
        &text,
        root_val,
        empty_key,
        reviver,
        Some(&root_node),
    );
    heap.truncate_gc_roots(root_mark);
    result
}

fn internalize_json_property(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    text: &JsonSource<'_>,
    holder: JsValue,
    name: sje_value::StrId,
    reviver: JsValue,
    snapshot: Option<&JsonParseNode>,
) -> JsResult<JsValue> {
    let val = heap.get_property_invoker(invoker, holder, name)?;
    let root_mark = heap.push_gc_root(val);
    let result = (|| -> JsResult<JsValue> {
        if val.is_object_like() && crate::array_proto::is_array(heap, val)? {
            let child_nodes = match snapshot {
                Some(JsonParseNode::Array(orig_aid, children))
                    if val.as_arr_id() == Some(*orig_aid) =>
                {
                    Some(children.as_slice())
                }
                _ => None,
            };
            let len = crate::array_proto::length_of_array_like(heap, invoker, val)?;
            for i in 0..len {
                let k = heap.intern(&i.to_string());
                let elem_mark = heap.push_gc_root(JsValue::from_str_id(k));
                let child_snap =
                    child_nodes.and_then(|c| usize::try_from(i).ok().and_then(|i| c.get(i)));
                let step =
                    internalize_json_element(heap, invoker, text, val, k, reviver, child_snap);
                heap.truncate_gc_roots(elem_mark);
                step?;
            }
        } else if val.is_object_like() {
            let child_nodes = match snapshot {
                Some(JsonParseNode::Object(orig_oid, children))
                    if val.as_obj_id() == Some(*orig_oid) =>
                {
                    Some(children)
                }
                _ => None,
            };
            // EnumerableOwnProperties(val, key)
            let keys = heap.own_property_keys_val(invoker, val)?;
            let mut names = Vec::with_capacity(keys.len());
            for key in keys {
                if let PropKey::Str(k) = key {
                    heap.push_gc_root(JsValue::from_str_id(k));
                    names.push(k);
                }
            }
            let mut enumerable = Vec::with_capacity(names.len());
            for k in names {
                if heap
                    .get_own_prop_attrs_invoker(invoker, val, PropKey::Str(k))?
                    .is_some_and(|a| a.enumerable)
                {
                    enumerable.push(k);
                }
            }
            for k in enumerable {
                let child_snap = child_nodes.and_then(|c| c.get(&k));
                internalize_json_element(heap, invoker, text, val, k, reviver, child_snap)?;
            }
        }
        let ctx = heap.alloc_object();
        if let Some(JsonParseNode::Primitive(orig, span)) = snapshot
            && heap.same_value(val, *orig)
        {
            let k_src = heap.intern("source");
            let sv = JsValue::from_str_id(text.alloc_span(heap, span.clone(), false));
            heap.set_object_prop(ctx, k_src, sv);
        }
        invoker.invoke(
            heap,
            reviver,
            holder,
            &[JsValue::from_str_id(name), val, JsValue::from_obj_id(ctx)],
        )
    })();
    heap.truncate_gc_roots(root_mark);
    result
}

/// Revives the property `key` of the object `val` and stores the result, as the
/// loop bodies of ECMA-262 InternalizeJSONProperty do: `undefined` deletes the
/// property, and any other value is defined with `CreateDataProperty`. A failed
/// delete or define is ignored, but an abrupt completion propagates.
fn internalize_json_element(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    text: &JsonSource<'_>,
    val: JsValue,
    key: sje_value::StrId,
    reviver: JsValue,
    snapshot: Option<&JsonParseNode>,
) -> JsResult<()> {
    let new_el = internalize_json_property(heap, invoker, text, val, key, reviver, snapshot)?;
    let root_mark = heap.push_gc_root(new_el);
    let res = if new_el.is_undefined() {
        heap.delete_element_invoker(invoker, val, JsValue::from_str_id(key))
    } else {
        let desc = crate::proxy_reflect::PropertyDescriptor {
            value: Some(new_el),
            writable: Some(true),
            enumerable: Some(true),
            configurable: Some(true),
            ..Default::default()
        };
        heap.define_own_property_with_descriptor(invoker, val, PropKey::Str(key), desc)
    };
    heap.truncate_gc_roots(root_mark);
    res.map(drop)
}

enum JsonReplacer {
    None,
    Func(JsValue),
    AllowList(Vec<StrId>),
}

/// Invokes the original JSON.stringify implementation even if a script replaced it.
pub fn json_stringify_full(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let value = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let repl_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let space_arg = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);

    let replacer = if heap.is_callable_val(repl_arg) {
        JsonReplacer::Func(repl_arg)
    } else if repl_arg.is_object_like() && crate::array_proto::is_array(heap, repl_arg)? {
        let mut list = Vec::new();
        // Read each entry when it is processed: the conversion of a wrapper entry
        // can run JavaScript code that changes later entries.
        let len = crate::array_proto::length_of_array_like(heap, invoker, repl_arg)?;
        for i in 0..len {
            let e = heap.get_element_invoker(invoker, repl_arg, JsValue::from_number(i as f64))?;
            let is_wrapper = heap
                .primitive_wrapper_value(e)
                .is_some_and(|p| p.is_string() || p.is_number());
            if is_wrapper || e.is_string() || e.is_number() {
                let sid = heap.to_string_checked(invoker, e)?;
                let key = heap.intern_str_id(sid);
                if !list.contains(&key) {
                    list.push(key);
                }
            }
        }
        JsonReplacer::AllowList(list)
    } else {
        JsonReplacer::None
    };

    let space_arg = match heap.primitive_wrapper_value(space_arg) {
        Some(p) if p.is_number() => {
            JsValue::from_number(heap.to_number_checked(invoker, space_arg)?)
        }
        Some(p) if p.is_string() => {
            JsValue::from_str_id(heap.to_string_checked(invoker, space_arg)?)
        }
        _ => space_arg,
    };
    let gap = if space_arg.is_number() {
        let n = (heap.to_number(space_arg).trunc() as i32).clamp(0, 10) as usize;
        " ".repeat(n)
    } else if let Some(sid) = space_arg.as_str_id() {
        heap.get_str(sid).chars().take(10).collect()
    } else {
        String::new()
    };

    let wrapper = heap.alloc_object();
    let empty_key = heap.well_known.empty;
    heap.set_object_prop(wrapper, empty_key, value);
    let wrapper_val = JsValue::from_obj_id(wrapper);
    let root_mark = heap.push_gc_root(wrapper_val);
    let mut stack = Vec::new();
    let ser_res = serialize_json_prop(
        heap,
        invoker,
        wrapper_val,
        JsValue::from_str_id(empty_key),
        value,
        &replacer,
        &gap,
        0,
        &mut stack,
    );
    heap.truncate_gc_roots(root_mark);
    match ser_res? {
        Some(s) => Ok(JsValue::from_str_id(heap.alloc_string(s))),
        None => Ok(JsValue::UNDEFINED),
    }
}

#[allow(clippy::too_many_arguments)]
fn serialize_json_prop(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    holder: JsValue,
    key: JsValue,
    mut val: JsValue,
    replacer: &JsonReplacer,
    gap: &str,
    depth: usize,
    stack: &mut Vec<u64>,
) -> JsResult<Option<String>> {
    let val_slot = heap.push_gc_root(val);
    let res = (|| -> JsResult<Option<String>> {
        // Check `toJSON` on objects/BigInts
        if val.is_object_like() || val.is_bigint() {
            let k_to_json = heap.intern("toJSON");
            let to_json_fn = heap.get_property_invoker(invoker, val, k_to_json)?;
            if heap.is_callable_val(to_json_fn) {
                let k_val = JsValue::from_str_id(heap.to_string_checked(invoker, key)?);
                val = invoker.invoke(heap, to_json_fn, val, &[k_val])?;
                heap.temp_roots[val_slot] = val;
            }
        }
        if let JsonReplacer::Func(rf) = replacer {
            let k_val = JsValue::from_str_id(heap.to_string_checked(invoker, key)?);
            val = invoker.invoke(heap, *rf, holder, &[k_val, val])?;
            heap.temp_roots[val_slot] = val;
        }
        // Unwrap Number, String, Boolean, and BigInt objects (ECMA-262 25.5.2.2 step 4).
        if let Some(prim) = heap.primitive_wrapper_value(val) {
            if prim.is_number() {
                val = JsValue::from_number(heap.to_number_checked(invoker, val)?);
            } else if prim.is_string() {
                val = JsValue::from_str_id(heap.to_string_checked(invoker, val)?);
            } else if prim.is_bool() || prim.is_bigint() {
                val = prim;
            }
            heap.temp_roots[val_slot] = val;
        }

        if val.is_null() {
            return Ok(Some("null".to_owned()));
        }
        if let Some(b) = val.as_bool() {
            return Ok(Some(if b { "true" } else { "false" }.to_owned()));
        }
        if val.is_number() {
            let n = heap.to_number(val);
            if !n.is_finite() {
                return Ok(Some("null".to_owned()));
            }
            return Ok(Some(heap.value_to_string(val)));
        }
        if let Some(sid) = val.as_str_id() {
            return Ok(Some(quote_json_string(heap, sid)));
        }
        if val.is_bigint() {
            return Err(JsError::type_error("Do not know how to serialize a BigInt"));
        }
        if val.is_undefined() || val.is_symbol() || heap.is_callable_val(val) {
            return Ok(None);
        }

        // Check JSON.rawJSON
        if let Some(oid) = val.as_obj_id()
            && matches!(heap.get_object(oid).exotic(), Some(ExoticObject::RawJson))
        {
            let k_raw = heap.intern("rawJSON");
            if let Some(rsid) = heap.get_object_prop(oid, k_raw).as_str_id() {
                return Ok(Some(heap.get_str(rsid).to_owned()));
            }
        }

        let raw_id = val.raw_bits();
        if stack.contains(&raw_id) {
            return Err(JsError::type_error("Converting circular structure to JSON"));
        }
        stack.push(raw_id);

        let result = if crate::array_proto::is_array(heap, val)? {
            let len = crate::array_proto::length_of_array_like(heap, invoker, val)?;
            if len == 0 {
                Ok(Some("[]".to_owned()))
            } else {
                let mut items = Vec::new();
                for i in 0..len {
                    let raw_elem =
                        heap.get_element_invoker(invoker, val, JsValue::from_number(i as f64))?;
                    let elem = if raw_elem.is_empty() {
                        JsValue::UNDEFINED
                    } else {
                        raw_elem
                    };
                    let ik = JsValue::from_number(i as f64);
                    let ser = serialize_json_prop(
                        heap,
                        invoker,
                        val,
                        ik,
                        elem,
                        replacer,
                        gap,
                        depth + 1,
                        stack,
                    )?
                    .unwrap_or_else(|| "null".to_owned());
                    items.push(ser);
                }
                if gap.is_empty() {
                    Ok(Some(format!("[{}]", items.join(","))))
                } else {
                    let indent = gap.repeat(depth + 1);
                    let close_indent = gap.repeat(depth);
                    let sep = format!(",\n{indent}");
                    Ok(Some(format!(
                        "[\n{indent}{}\n{close_indent}]",
                        items.join(&sep)
                    )))
                }
            }
        } else {
            let keys = match replacer {
                JsonReplacer::AllowList(list) => list.clone(),
                _ => match val.as_obj_id() {
                    Some(oid) => {
                        heap.module_namespace_evaluate(invoker, oid, None)?;
                        if heap.is_proxy_obj(oid) {
                            // EnumerableOwnProperties(val, key)
                            let mut ks = Vec::new();
                            for k in heap.proxy_own_keys(invoker, oid)? {
                                let PropKey::Str(s) = k else {
                                    continue;
                                };
                                heap.push_gc_root(JsValue::from_str_id(s));
                                if heap
                                    .get_own_prop_attrs_invoker(invoker, val, k)?
                                    .is_some_and(|a| a.enumerable)
                                {
                                    ks.push(s);
                                }
                            }
                            ks
                        } else {
                            heap.object_own_keys_mut(oid)
                        }
                    }
                    // A `Map` or `Set` is an ordinary object whose entries are not serialized.
                    None => heap.extra_props_enumerable_keys(val)?,
                },
            };
            let mut pairs = Vec::new();
            for k in keys {
                let prop_v = heap.get_property_invoker(invoker, val, k)?;
                if let Some(ser) = serialize_json_prop(
                    heap,
                    invoker,
                    val,
                    JsValue::from_str_id(k),
                    prop_v,
                    replacer,
                    gap,
                    depth + 1,
                    stack,
                )? {
                    let colon = if gap.is_empty() { ":" } else { ": " };
                    pairs.push(format!("{}{colon}{ser}", quote_json_string(heap, k)));
                }
            }
            if pairs.is_empty() {
                Ok(Some("{}".to_owned()))
            } else if gap.is_empty() {
                Ok(Some(format!("{{{}}}", pairs.join(","))))
            } else {
                let indent = gap.repeat(depth + 1);
                let close_indent = gap.repeat(depth);
                let sep = format!(",\n{indent}");
                Ok(Some(format!(
                    "{{\n{indent}{}\n{close_indent}}}",
                    pairs.join(&sep)
                )))
            }
        };

        stack.pop();
        result
    })();
    heap.truncate_gc_roots(val_slot);
    res
}

fn quote_json_string(heap: &Heap, sid: StrId) -> String {
    let mut out = String::with_capacity(heap.get_str(sid).len() + 2);
    write_json_string(heap, sid, &mut out);
    out
}
