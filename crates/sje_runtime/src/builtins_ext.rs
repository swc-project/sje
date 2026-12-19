//! Complete ECMAScript 2025/2026 standard built-ins:
//! - Full `Date` constructor, UTC/local calendar getters/setters, ISO/UTC formatting, `Date.parse`/`Date.UTC`
//! - Extended `Math` (`acosh`/`asinh`/`atanh`/`cosh`/`sinh`/`tanh`/`expm1`/`log1p`/`f16round`/`sumPrecise`)
//! - Extended `Array` (`flatMap`, `copyWithin`, `findLast`, `findLastIndex`, `toReversed`, `toSorted`, `toSpliced`, `with`, `Array.fromAsync`)
//! - Extended `String` (`String.raw`, `isWellFormed`, `toWellFormed`, `normalize`, `localeCompare`, `valueOf`, `trimLeft`/`trimRight`, `substr`)
//! - Extended `Number`/`Boolean`, `Map.groupBy`, `Map.prototype.{getOrInsert,getOrInsertComputed}`, ES2025 `Set` methods
//! - `Error` and NativeError constructors with `{ cause }`, `Error.isError`, global URI functions, `Function.prototype.{bind,toString}`, `JSON.rawJSON`/`JSON.isRawJSON`, reviver/replacer

use std::time::{SystemTime, UNIX_EPOCH};

use sje_value::{JsValue, ObjId};
use unicode_normalization::UnicodeNormalization;

use crate::{
    binary::{f16_bits_to_f64, f64_to_f16_bits},
    error::{JsError, JsResult},
    exotic::{BoundFunctionState, ExoticObject, PromiseReaction},
    heap::{Heap, JsInvoker, NativeFn, PropKey},
    json::{JsonParseNode, json_parse, json_parse_with_nodes},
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

fn decompose_ms(ms: f64) -> Option<DateParts> {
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

fn make_date_ms(year: f64, month: f64, day: f64, hour: f64, min: f64, sec: f64, ms: f64) -> f64 {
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

/// Parses ISO 8601 date strings (e.g. `2026-12-18`, `2026-12-18T12:34:56.789Z`, `+02:00`).
fn parse_date_string(s: &str) -> f64 {
    let s = s.trim();
    if s.is_empty() {
        return f64::NAN;
    }
    // Parse YYYY[-MM[-DD]][THH:mm[:ss[.sss]][Z|±HH:mm]]
    let (date_part, time_part) = match s.find(['T', 't', ' ']) {
        Some(idx) => (&s[..idx], Some(&s[idx + 1..])),
        None => (s, None),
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
            } else if tz_body.len() == 4 {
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
            if let Some((sp, fp)) = tparts[2].split_once('.') {
                sec = sp.parse::<f64>().unwrap_or(f64::NAN);
                let mut frac = fp.to_owned();
                while frac.len() < 3 {
                    frac.push('0');
                }
                ms = frac[..3].parse::<f64>().unwrap_or(f64::NAN);
            } else {
                sec = tparts[2].parse::<f64>().unwrap_or(f64::NAN);
            }
        }
        if let Some(off) = tz {
            tz_offset_ms = off;
        }
    }
    let raw = make_date_ms(year as f64, month as f64, day as f64, hour, min, sec, ms);
    time_clip(raw - tz_offset_ms)
}

fn format_iso(ms: f64) -> JsResult<String> {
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

fn format_utc_string(ms: f64) -> String {
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let Some((y, m, d, wd, hh, mm, ss, _)) = decompose_ms(ms) else {
        return "Invalid Date".to_owned();
    };
    format!(
        "{}, {d:02} {} {y:04} {hh:02}:{mm:02}:{ss:02} GMT",
        DAYS[wd as usize], MONTHS[m as usize]
    )
}

fn install_full_date(heap: &mut Heap) {
    let proto = heap.protos.date_proto;
    let methods: &[(&str, u16, NativeFn)] = &[
        ("getTime", 0, date_get_time),
        ("valueOf", 0, date_get_time),
        ("setTime", 1, date_set_time),
        ("getTimezoneOffset", 0, date_get_tz_offset),
        ("getUTCFullYear", 0, date_get_full_year),
        ("getFullYear", 0, date_get_full_year),
        ("getUTCMonth", 0, date_get_month),
        ("getMonth", 0, date_get_month),
        ("getUTCDate", 0, date_get_date),
        ("getDate", 0, date_get_date),
        ("getUTCDay", 0, date_get_day),
        ("getDay", 0, date_get_day),
        ("getUTCHours", 0, date_get_hours),
        ("getHours", 0, date_get_hours),
        ("getUTCMinutes", 0, date_get_minutes),
        ("getMinutes", 0, date_get_minutes),
        ("getUTCSeconds", 0, date_get_seconds),
        ("getSeconds", 0, date_get_seconds),
        ("getUTCMilliseconds", 0, date_get_ms),
        ("getMilliseconds", 0, date_get_ms),
        ("setUTCFullYear", 3, date_set_full_year),
        ("setFullYear", 3, date_set_full_year),
        ("setUTCMonth", 2, date_set_month),
        ("setMonth", 2, date_set_month),
        ("setUTCDate", 1, date_set_date),
        ("setDate", 1, date_set_date),
        ("setUTCHours", 4, date_set_hours),
        ("setHours", 4, date_set_hours),
        ("setUTCMinutes", 3, date_set_minutes),
        ("setMinutes", 3, date_set_minutes),
        ("setUTCSeconds", 2, date_set_seconds),
        ("setSeconds", 2, date_set_seconds),
        ("setUTCMilliseconds", 1, date_set_ms),
        ("setMilliseconds", 1, date_set_ms),
        ("toISOString", 0, date_to_iso_string),
        ("toUTCString", 0, date_to_utc_string),
        ("toString", 0, date_to_utc_string),
        ("toJSON", 1, date_to_json),
    ];
    heap.install_methods(proto, methods);
    let sym_tag = heap.well_known_symbols.to_string_tag;
    let tag_v = JsValue::from_str_id(heap.intern("Date"));
    heap.set_object_symbol_prop(proto, sym_tag, tag_v);

    let ctor = heap.alloc_object();
    let proto_key = heap.well_known.prototype;
    let call_key = heap.intern("__call__");
    let construct_key = heap.intern("__construct__");
    heap.set_object_prop(ctor, proto_key, JsValue::from_obj_id(proto));
    let call_fn = heap.register_native_fn("Date", 7, date_call);
    let ctor_fn = heap.register_native_fn("Date", 7, date_ctor);
    heap.set_object_prop(ctor, call_key, JsValue::from_native_fn_id(call_fn));
    heap.set_object_prop(ctor, construct_key, JsValue::from_native_fn_id(ctor_fn));
    install_method(heap, ctor, "now", 0, date_static_now);
    install_method(heap, ctor, "UTC", 7, date_static_utc);
    install_method(heap, ctor, "parse", 1, date_static_parse);
    let k_ctor = heap.well_known.constructor;
    heap.set_object_prop(proto, k_ctor, JsValue::from_obj_id(ctor));
    heap.set_global("Date", JsValue::from_obj_id(ctor));
}

fn require_date(heap: &Heap, this_val: JsValue) -> JsResult<(ObjId, f64)> {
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
    let s = format_utc_string(now_epoch_ms());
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
            let prim = heap.to_primitive(invoker, a, crate::ops::PrimitiveHint::Default)?;
            if let Some(sid) = prim.as_str_id() {
                parse_date_string(heap.get_str(sid))
            } else {
                time_clip(heap.to_number_checked(invoker, prim)?)
            }
        }
    } else {
        date_from_components(heap, invoker, args)?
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
    Ok(JsValue::from_number(if ms.is_nan() {
        f64::NAN
    } else {
        0.0
    }))
}
fn date_get_full_year(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.0 as f64),
    ))
}
fn date_get_month(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.1 as f64),
    ))
}
fn date_get_date(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.2 as f64),
    ))
}
fn date_get_day(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.3 as f64),
    ))
}
fn date_get_hours(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.4 as f64),
    ))
}
fn date_get_minutes(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.5 as f64),
    ))
}
fn date_get_seconds(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.6 as f64),
    ))
}
fn date_get_ms(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    Ok(JsValue::from_number(
        decompose_ms(ms).map_or(f64::NAN, |c| c.7 as f64),
    ))
}
fn set_date_field(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
    field: u8,
) -> JsResult<JsValue> {
    let (oid, cur) = require_date(h, t)?;
    let (mut y, mut mo, mut d, _, mut hh, mut mm, mut ss, mut ms) = match decompose_ms(cur) {
        Some(c) => (
            c.0 as f64, c.1 as f64, c.2 as f64, c.3, c.4 as f64, c.5 as f64, c.6 as f64, c.7 as f64,
        ),
        None if field == 0 => (1970.0, 0.0, 1.0, 4, 0.0, 0.0, 0.0, 0.0),
        None => return Ok(JsValue::NAN),
    };
    let n0 = h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::NAN))?;
    match field {
        0 => {
            y = n0;
            if a.len() >= 2 {
                mo = h.to_number_checked(inv, a[1])?;
            }
            if a.len() >= 3 {
                d = h.to_number_checked(inv, a[2])?;
            }
        }
        1 => {
            mo = n0;
            if a.len() >= 2 {
                d = h.to_number_checked(inv, a[1])?;
            }
        }
        2 => d = n0,
        3 => {
            hh = n0;
            if a.len() >= 2 {
                mm = h.to_number_checked(inv, a[1])?;
            }
            if a.len() >= 3 {
                ss = h.to_number_checked(inv, a[2])?;
            }
            if a.len() >= 4 {
                ms = h.to_number_checked(inv, a[3])?;
            }
        }
        4 => {
            mm = n0;
            if a.len() >= 2 {
                ss = h.to_number_checked(inv, a[1])?;
            }
            if a.len() >= 3 {
                ms = h.to_number_checked(inv, a[2])?;
            }
        }
        5 => {
            ss = n0;
            if a.len() >= 2 {
                ms = h.to_number_checked(inv, a[1])?;
            }
        }
        _ => ms = n0,
    }
    let next = make_date_ms(y, mo, d, hh, mm, ss, ms);
    if let Some(ExoticObject::Date(slot)) = h.get_object_mut(oid).exotic_mut() {
        *slot = next;
    }
    Ok(JsValue::from_number(next))
}
fn date_set_full_year(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field(h, inv, t, a, 0)
}
fn date_set_month(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field(h, inv, t, a, 1)
}
fn date_set_date(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field(h, inv, t, a, 2)
}
fn date_set_hours(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field(h, inv, t, a, 3)
}
fn date_set_minutes(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field(h, inv, t, a, 4)
}
fn date_set_seconds(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field(h, inv, t, a, 5)
}
fn date_set_ms(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    set_date_field(h, inv, t, a, 6)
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
fn date_to_json(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ms) = require_date(h, t)?;
    if !ms.is_finite() {
        return Ok(JsValue::NULL);
    }
    date_to_iso_string(h, inv, t, &[])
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
        ("flatMap", 1, array_flat_map),
        ("copyWithin", 2, array_copy_within),
        ("findLast", 1, array_find_last),
        ("findLastIndex", 1, array_find_last_index),
        ("toReversed", 0, array_to_reversed),
        ("toSorted", 1, array_to_sorted),
        ("toSpliced", 2, array_to_spliced),
        ("with", 2, array_with),
    ];
    for &(name, arity, f) in extra {
        let fid = install_method(heap, proto, name, arity, f);
        let k = heap.intern(name);
        heap.array_methods.insert(k, fid);
    }
    let k_arr = heap.intern("Array");
    if let Some(arr_ctor) = heap.get_global(k_arr).and_then(JsValue::as_obj_id) {
        install_method(heap, arr_ctor, "fromAsync", 1, array_from_async);
    }
}

fn require_arr(this_val: JsValue) -> JsResult<sje_value::ArrId> {
    this_val
        .as_arr_id()
        .ok_or_else(|| JsError::type_error("Array method requires an Array receiver"))
}

fn clamp_idx(n: f64, len: usize) -> usize {
    if n.is_nan() {
        return 0;
    }
    let t = n.trunc();
    if t < 0.0 {
        (len as f64 + t).max(0.0) as usize
    } else {
        (t as usize).min(len)
    }
}

fn array_flat_map(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let cb = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = h.get_array(aid).elements.len();
    let out_id = h.alloc_array(Vec::new());
    let root_mark = h.push_gc_root(JsValue::from_arr_id(out_id));
    let res = (|| -> JsResult<()> {
        for i in 0..len {
            let key = JsValue::from_number(i as f64);
            if !h.has_property_invoker(inv, t, key)? {
                continue;
            }
            let v = h.get_element_invoker(inv, t, key)?;
            let mapped = inv.invoke(h, cb, this_arg, &[v, key, t])?;
            if let Some(sub_aid) = mapped.as_arr_id() {
                if h.get_array(sub_aid).extra_props.is_some() {
                    let sub_mark = h.push_gc_root(mapped);
                    let sub_res = (|| -> JsResult<()> {
                        let sub_len = h.get_array(sub_aid).elements.len();
                        for j in 0..sub_len {
                            let sub_key = JsValue::from_number(j as f64);
                            if !h.has_property_invoker(inv, mapped, sub_key)? {
                                continue;
                            }
                            let el = h.get_element_invoker(inv, mapped, sub_key)?;
                            h.charge_array_growth(1)?;
                            h.get_array_mut(out_id).elements.push(el);
                        }
                        Ok(())
                    })();
                    h.truncate_gc_roots(sub_mark);
                    sub_res?;
                } else {
                    let sub_elems = h.get_array(sub_aid).elements.clone();
                    let out_elems = &mut h.get_array_mut(out_id).elements;
                    for el in sub_elems {
                        if !el.is_empty() {
                            out_elems.push(el);
                        }
                    }
                }
            } else {
                h.charge_array_growth(1)?;
                h.get_array_mut(out_id).elements.push(mapped);
            }
        }
        Ok(())
    })();
    h.truncate_gc_roots(root_mark);
    res?;
    h.sync_array_view(out_id);
    Ok(JsValue::from_arr_id(out_id))
}

fn array_copy_within(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let len = h.get_array(aid).elements.len();
    let root_mark = h.push_gc_root(t);
    let res = (|| -> JsResult<()> {
        let to = clamp_idx(
            h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::from_i32(0)))?,
            len,
        );
        let from = clamp_idx(
            h.to_number_checked(inv, a.get(1).copied().unwrap_or(JsValue::from_i32(0)))?,
            len,
        );
        let end = a
            .get(2)
            .copied()
            .filter(|v| !v.is_undefined())
            .map(|v| h.to_number_checked(inv, v))
            .transpose()?
            .map(|n| clamp_idx(n, len))
            .unwrap_or(len);
        let count = end.saturating_sub(from).min(len.saturating_sub(to));
        if h.array_is_frozen(aid) {
            return Err(JsError::type_error("Cannot modify frozen array"));
        }
        let arr = h.get_array(aid);
        let fast_ok = arr.extra_props.is_none()
            && from + count <= arr.elements.len()
            && to + count <= arr.elements.len()
            && !arr.elements[from..from + count]
                .iter()
                .any(|v| v.is_empty());
        if fast_ok {
            let slice = arr.elements[from..from + count].to_vec();
            h.get_array_mut(aid).elements[to..to + count].copy_from_slice(&slice);
            return Ok(());
        }
        let copy_step = |h: &mut Heap,
                         inv: &mut dyn JsInvoker,
                         from_idx: usize,
                         to_idx: usize|
         -> JsResult<()> {
            let from_key = JsValue::from_number(from_idx as f64);
            if h.has_property_invoker(inv, t, from_key)? {
                let val = h.array_get_index(inv, aid, from_idx)?;
                let val_mark = h.push_gc_root(val);
                let set_res = h.array_set_index_strict(inv, aid, to_idx, val);
                h.truncate_gc_roots(val_mark);
                set_res?;
            } else {
                h.array_delete_index_strict(inv, aid, to_idx)?;
            }
            Ok(())
        };
        if from < to && to < from + count {
            for offset in (0..count).rev() {
                copy_step(h, inv, from + offset, to + offset)?;
            }
        } else {
            for offset in 0..count {
                copy_step(h, inv, from + offset, to + offset)?;
            }
        }
        Ok(())
    })();
    h.truncate_gc_roots(root_mark);
    res?;
    Ok(t)
}

fn array_find_last(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let cb = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = h.get_array(aid).elements.len();
    let val_slot = h.push_gc_root(JsValue::UNDEFINED);
    let found = (|| -> JsResult<JsValue> {
        for i in (0..len).rev() {
            let raw = h.get_element_invoker(inv, t, JsValue::from_number(i as f64))?;
            let v = if raw.is_empty() {
                JsValue::UNDEFINED
            } else {
                raw
            };
            h.temp_roots[val_slot] = v;
            let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_number(i as f64), t])?;
            if h.to_boolean(r) {
                return Ok(v);
            }
        }
        Ok(JsValue::UNDEFINED)
    })();
    h.truncate_gc_roots(val_slot);
    found
}

fn array_find_last_index(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let cb = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let len = h.get_array(aid).elements.len();
    for i in (0..len).rev() {
        let raw = h.get_element_invoker(inv, t, JsValue::from_number(i as f64))?;
        let v = if raw.is_empty() {
            JsValue::UNDEFINED
        } else {
            raw
        };
        let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_number(i as f64), t])?;
        if h.to_boolean(r) {
            return Ok(JsValue::from_number(i as f64));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn array_to_reversed(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let elems = if h.get_array(aid).extra_props.is_some() {
        let len = h.get_array(aid).elements.len();
        let root_len = h.temp_roots.len();
        let res = (|| {
            let mut out = Vec::with_capacity(len);
            for i in (0..len).rev() {
                let val = h.array_get_index(inv, aid, i)?;
                h.temp_roots.push(val);
                out.push(val);
            }
            Ok(out)
        })();
        h.temp_roots.truncate(root_len);
        res?
    } else {
        let mut elems = h.get_array(aid).elements.clone();
        elems.reverse();
        elems
    };
    Ok(JsValue::from_arr_id(h.alloc_array(elems)))
}

fn array_to_sorted(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let cmp = a.first().copied().filter(|v| !v.is_undefined());
    let mut elems = h.array_read_all(inv, aid)?;
    let root_mark = h.push_gc_roots(&elems);
    if let Some(cb) = cmp {
        h.push_gc_root(cb);
    }
    let sort_res: JsResult<()> = (|| {
        if let Some(cb) = cmp {
            for i in 1..elems.len() {
                let mut j = i;
                while j > 0 {
                    let r = inv.invoke(h, cb, JsValue::UNDEFINED, &[elems[j - 1], elems[j]])?;
                    let d = h.to_number(r);
                    if d > 0.0 {
                        elems.swap(j - 1, j);
                        j -= 1;
                    } else {
                        break;
                    }
                }
            }
        } else {
            let mut defined: Vec<JsValue> = Vec::with_capacity(elems.len());
            let mut undef_count = 0usize;
            for &v in &elems {
                if v.is_undefined() || v.is_empty() {
                    undef_count += 1;
                } else {
                    defined.push(v);
                }
            }
            merge_sort_default(&mut defined, h, inv)?;
            defined.resize(defined.len() + undef_count, JsValue::UNDEFINED);
            elems = defined;
        }
        Ok(())
    })();
    h.truncate_gc_roots(root_mark);
    sort_res?;
    Ok(JsValue::from_arr_id(h.alloc_array(elems)))
}

fn merge_sort_default(
    slice: &mut [JsValue],
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
) -> JsResult<()> {
    let n = slice.len();
    if n <= 1 {
        return Ok(());
    }
    let mid = n / 2;
    merge_sort_default(&mut slice[..mid], h, inv)?;
    merge_sort_default(&mut slice[mid..], h, inv)?;
    let mut merged = Vec::with_capacity(n);
    let (mut i, mut j) = (0, mid);
    while i < mid && j < n {
        let sx = h.to_string_checked(inv, slice[i])?;
        let x_str = h.get_str(sx).to_owned();
        let sy = h.to_string_checked(inv, slice[j])?;
        if x_str.encode_utf16().cmp(h.get_str(sy).encode_utf16()) != std::cmp::Ordering::Greater {
            merged.push(slice[i]);
            i += 1;
        } else {
            merged.push(slice[j]);
            j += 1;
        }
    }
    merged.extend_from_slice(&slice[i..mid]);
    merged.extend_from_slice(&slice[j..n]);
    slice.copy_from_slice(&merged);
    Ok(())
}

fn array_to_spliced(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let len = h.get_array(aid).elements.len();
    let inserted = if a.len() > 2 { &a[2..] } else { &[] };
    let root_mark = h.push_gc_root(t);
    h.push_gc_roots(inserted);
    let res = (|| -> JsResult<Vec<JsValue>> {
        let start = clamp_idx(
            h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::from_i32(0)))?,
            len,
        );
        let del_count = if a.len() >= 2 {
            (h.to_number_checked(inv, a[1])?.max(0.0).trunc() as usize).min(len - start)
        } else if a.len() == 1 {
            len - start
        } else {
            0
        };
        let arr = h.get_array(aid);
        let fast_ok = arr.extra_props.is_none()
            && arr.elements.len() == len
            && !arr.elements.iter().any(|v| v.is_empty());
        if fast_ok {
            let mut elems = arr.elements.clone();
            elems.splice(start..start + del_count, inserted.iter().copied());
            return Ok(elems);
        }
        let mut out = Vec::with_capacity(len - del_count + inserted.len());
        for i in 0..start {
            let val = h.array_get_index(inv, aid, i)?;
            h.push_gc_root(val);
            out.push(val);
        }
        out.extend_from_slice(inserted);
        for i in (start + del_count)..len {
            let val = h.array_get_index(inv, aid, i)?;
            h.push_gc_root(val);
            out.push(val);
        }
        Ok(out)
    })();
    let out = res.map(|elems| JsValue::from_arr_id(h.alloc_array(elems)));
    h.truncate_gc_roots(root_mark);
    out
}

fn array_with(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let aid = require_arr(t)?;
    let len = h.get_array(aid).elements.len();
    let replacement = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = h.push_gc_root(t);
    h.push_gc_root(replacement);
    let res = (|| -> JsResult<Vec<JsValue>> {
        let n = h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::from_i32(0)))?;
        let idx = if n.is_nan() { 0.0 } else { n.trunc() };
        let actual_f = if idx < 0.0 { len as f64 + idx } else { idx };
        if actual_f < 0.0 || actual_f >= len as f64 {
            return Err(JsError::range_error(
                "Invalid index for Array.prototype.with",
            ));
        }
        let actual = actual_f as usize;
        let arr = h.get_array(aid);
        let fast_ok = arr.extra_props.is_none()
            && arr.elements.len() == len
            && !arr.elements.iter().any(|v| v.is_empty());
        if fast_ok {
            let mut elems = arr.elements.clone();
            elems[actual] = replacement;
            return Ok(elems);
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            if i == actual {
                out.push(replacement);
            } else {
                let val = h.array_get_index(inv, aid, i)?;
                h.push_gc_root(val);
                out.push(val);
            }
        }
        Ok(out)
    })();
    let out = res.map(|elems| JsValue::from_arr_id(h.alloc_array(elems)));
    h.truncate_gc_roots(root_mark);
    out
}

fn array_from_async(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let result_pid = heap.alloc_promise();
    let src = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let map_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !map_arg.is_undefined() && !heap.is_callable_val(map_arg) {
        let ev = crate::promise_iter::error_to_js_value(
            heap,
            JsError::type_error("Array.fromAsync mapfn is not a function"),
        );
        heap.reject_promise(result_pid, ev);
        return Ok(JsValue::from_obj_id(result_pid));
    }
    let this_arg = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = heap.push_gc_roots(&[JsValue::from_obj_id(result_pid), map_arg, this_arg]);
    let collected = heap.collect_iterable(invoker, src);
    heap.truncate_gc_roots(root_mark);
    let items = match collected {
        Ok(v) => v,
        Err(e) => {
            let ev = crate::promise_iter::error_to_js_value(heap, e);
            heap.reject_promise(result_pid, ev);
            return Ok(JsValue::from_obj_id(result_pid));
        }
    };
    if items.is_empty() {
        let arr = heap.alloc_array(Vec::new());
        heap.fulfill_promise_direct(result_pid, JsValue::from_arr_id(arr));
        return Ok(JsValue::from_obj_id(result_pid));
    }

    let in_arr = heap.alloc_array(items);
    let out_arr = heap.alloc_array(Vec::new());
    let (_res, rej_fn) = heap.create_promise_resolvers(result_pid);
    let state = heap.alloc_object_with_capacity(7);
    let k_pid = heap.intern("__pid__");
    let k_in = heap.intern("__in__");
    let k_out = heap.intern("__out__");
    let k_idx = heap.intern("__idx__");
    let k_map = heap.intern("__map__");
    let k_this = heap.intern("__this__");
    let k_rej = heap.intern("__rej__");
    heap.set_object_prop(state, k_pid, JsValue::from_obj_id(result_pid));
    heap.set_object_prop(state, k_in, JsValue::from_arr_id(in_arr));
    heap.set_object_prop(state, k_out, JsValue::from_arr_id(out_arr));
    heap.set_object_prop(state, k_idx, JsValue::from_i32(0));
    heap.set_object_prop(state, k_map, map_arg);
    heap.set_object_prop(state, k_this, this_arg);
    heap.set_object_prop(state, k_rej, rej_fn);

    let root_mark = heap.push_gc_root(JsValue::from_obj_id(state));
    array_from_async_next(heap, invoker, state);
    heap.truncate_gc_roots(root_mark);
    Ok(JsValue::from_obj_id(result_pid))
}

fn array_from_async_next(heap: &mut Heap, invoker: &mut dyn JsInvoker, state: ObjId) {
    let k_pid = heap.intern("__pid__");
    let k_in = heap.intern("__in__");
    let k_out = heap.intern("__out__");
    let k_idx = heap.intern("__idx__");
    let k_rej = heap.intern("__rej__");

    let Some(pid) = heap.get_object_prop(state, k_pid).as_obj_id() else {
        return;
    };
    let Some(in_arr) = heap.get_object_prop(state, k_in).as_arr_id() else {
        return;
    };
    let Some(out_arr) = heap.get_object_prop(state, k_out).as_arr_id() else {
        return;
    };
    let idx = heap.to_number(heap.get_object_prop(state, k_idx)) as usize;
    let elems = &heap.get_array(in_arr).elements;
    if idx >= elems.len() {
        heap.fulfill_promise_direct(pid, JsValue::from_arr_id(out_arr));
        return;
    }
    let raw_item = elems[idx];
    let item = if raw_item.is_empty() {
        JsValue::UNDEFINED
    } else {
        raw_item
    };
    let rej_fn = heap.get_object_prop(state, k_rej);
    let root_mark = heap.push_gc_root(JsValue::from_obj_id(state));
    let resolved_promise = heap.promise_resolve_value(invoker, item);
    heap.truncate_gc_roots(root_mark);
    let item_promise = match resolved_promise {
        Ok(p) => p,
        Err(e) => {
            let ev = crate::promise_iter::error_to_js_value(heap, e);
            heap.reject_promise(pid, ev);
            return;
        }
    };
    let handler = heap.alloc_exotic_object(
        Some(heap.protos.function_proto),
        ExoticObject::BoundNative {
            func: array_from_async_on_item,
            state,
            is_constructor: false,
        },
    );
    let dummy = heap.alloc_promise();
    heap.attach_promise_reaction(
        item_promise,
        PromiseReaction::Then {
            on_fulfilled: Some(JsValue::from_obj_id(handler)),
            on_rejected: Some(rej_fn),
            target_promise: dummy,
        },
    );
}

fn array_from_async_on_item(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(state) = state_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_pid = heap.intern("__pid__");
    let k_out = heap.intern("__out__");
    let k_idx = heap.intern("__idx__");
    let k_map = heap.intern("__map__");
    let k_this = heap.intern("__this__");
    let k_rej = heap.intern("__rej__");

    let Some(pid) = heap.get_object_prop(state, k_pid).as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let Some(out_arr) = heap.get_object_prop(state, k_out).as_arr_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let idx = heap.to_number(heap.get_object_prop(state, k_idx)) as usize;
    let map_fn = heap.get_object_prop(state, k_map);
    let resolved_item = args.first().copied().unwrap_or(JsValue::UNDEFINED);

    if map_fn.is_undefined() {
        heap.charge_array_growth(1)?;
        heap.get_array_mut(out_arr).elements.push(resolved_item);
        heap.set_object_prop(state, k_idx, JsValue::from_number((idx + 1) as f64));
        array_from_async_next(heap, invoker, state);
        return Ok(JsValue::UNDEFINED);
    }

    let this_arg = heap.get_object_prop(state, k_this);
    let root_mark = heap.push_gc_root(JsValue::from_obj_id(state));
    let mapped = match invoker.invoke(
        heap,
        map_fn,
        this_arg,
        &[resolved_item, JsValue::from_number(idx as f64)],
    ) {
        Ok(v) => v,
        Err(e) => {
            heap.truncate_gc_roots(root_mark);
            let ev = crate::promise_iter::error_to_js_value(heap, e);
            heap.reject_promise(pid, ev);
            return Ok(JsValue::UNDEFINED);
        }
    };
    heap.push_gc_root(mapped);
    let resolved_mapped = heap.promise_resolve_value(invoker, mapped);
    heap.truncate_gc_roots(root_mark);
    let mapped_promise = match resolved_mapped {
        Ok(p) => p,
        Err(e) => {
            let ev = crate::promise_iter::error_to_js_value(heap, e);
            heap.reject_promise(pid, ev);
            return Ok(JsValue::UNDEFINED);
        }
    };
    let rej_fn = heap.get_object_prop(state, k_rej);
    let handler = heap.alloc_exotic_object(
        Some(heap.protos.function_proto),
        ExoticObject::BoundNative {
            func: array_from_async_on_mapped,
            state,
            is_constructor: false,
        },
    );
    let dummy = heap.alloc_promise();
    heap.attach_promise_reaction(
        mapped_promise,
        PromiseReaction::Then {
            on_fulfilled: Some(JsValue::from_obj_id(handler)),
            on_rejected: Some(rej_fn),
            target_promise: dummy,
        },
    );
    Ok(JsValue::UNDEFINED)
}

fn array_from_async_on_mapped(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    state_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(state) = state_val.as_obj_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let k_out = heap.intern("__out__");
    let k_idx = heap.intern("__idx__");

    let Some(out_arr) = heap.get_object_prop(state, k_out).as_arr_id() else {
        return Ok(JsValue::UNDEFINED);
    };
    let idx = heap.to_number(heap.get_object_prop(state, k_idx)) as usize;
    let final_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    heap.charge_array_growth(1)?;
    heap.get_array_mut(out_arr).elements.push(final_val);
    heap.set_object_prop(state, k_idx, JsValue::from_number((idx + 1) as f64));
    array_from_async_next(heap, invoker, state);
    Ok(JsValue::UNDEFINED)
}

// ============================================================================
// Extended String (String.raw, isWellFormed, toWellFormed, normalize, localeCompare, substr)
// ============================================================================

fn install_extended_string(heap: &mut Heap) {
    let proto = heap.protos.string_proto;
    let extra: &[(&str, u16, NativeFn)] = &[
        ("isWellFormed", 0, |_, _, _, _| Ok(JsValue::TRUE)),
        ("toWellFormed", 0, |h, inv, t, _| {
            let sid = h.to_string_checked(inv, t)?;
            Ok(JsValue::from_str_id(sid))
        }),
        ("normalize", 1, |h, inv, t, a| {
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
        ("localeCompare", 1, |h, inv, t, a| {
            let s1 = h.to_string_checked(inv, t)?;
            let root_len = h.temp_roots.len();
            h.temp_roots.push(JsValue::from_str_id(s1));
            let s2_res = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED));
            h.temp_roots.truncate(root_len);
            let s2 = s2_res?;
            let ord = match h.get_str(s1).cmp(h.get_str(s2)) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            };
            Ok(JsValue::from_i32(ord))
        }),
        ("valueOf", 0, |h, inv, t, _| {
            Ok(JsValue::from_str_id(h.to_string_checked(inv, t)?))
        }),
        ("trimLeft", 0, |h, inv, t, _| {
            let sid = h.to_string_checked(inv, t)?;
            let s = h.get_str(sid).trim_start().to_owned();
            Ok(JsValue::from_str_id(h.alloc_string(s)))
        }),
        ("trimRight", 0, |h, inv, t, _| {
            let sid = h.to_string_checked(inv, t)?;
            let s = h.get_str(sid).trim_end().to_owned();
            Ok(JsValue::from_str_id(h.alloc_string(s)))
        }),
        ("substr", 2, string_substr),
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

fn string_substr(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, t)?;
    let chars: Vec<char> = h.get_str(sid).chars().collect();
    let len = chars.len();
    let start = clamp_idx(
        h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::from_i32(0)))?,
        len,
    );
    let count = match a.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let n = h.to_number_checked(inv, v)?;
            if n.is_nan() || n <= 0.0 {
                0
            } else {
                (n.trunc() as usize).min(len - start)
            }
        }
        _ => len - start,
    };
    let out: String = chars[start..start + count].iter().collect();
    Ok(JsValue::from_str_id(h.alloc_string(out)))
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
        let lit_count = h.to_uint32_val(len_v) as usize;
        if lit_count == 0 {
            return Ok(JsValue::from_str_id(h.well_known.empty));
        }
        let mut out = String::new();
        for i in 0..lit_count {
            let seg = h.get_element_invoker(inv, raw, JsValue::from_i32(i as i32))?;
            let sid = h.to_string_checked(inv, seg)?;
            out.push_str(h.get_str(sid));
            if i + 1 < lit_count && i + 1 < a.len() {
                let sub_sid = h.to_string_checked(inv, a[i + 1])?;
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
            let s = h.value_to_string(t);
            Ok(JsValue::from_str_id(h.alloc_string(s)))
        }),
        ("valueOf", 0, |_, _, t, _| Ok(t)),
    ];
    for &(name, arity, f) in nmethods {
        let fid = install_method(heap, nproto, name, arity, f);
        let k = heap.intern(name);
        heap.number_methods.insert(k, fid);
    }

    let bproto = heap.protos.boolean_proto;
    let bmethods: &[(&str, u16, NativeFn)] = &[
        ("toString", 0, |h, _, t, _| {
            let s = if t.as_bool() == Some(true) {
                h.well_known.true_str
            } else {
                h.well_known.false_str
            };
            Ok(JsValue::from_str_id(s))
        }),
        ("valueOf", 0, |_, _, t, _| Ok(t)),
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
    let n = h.to_number_checked(inv, t)?;
    if !n.is_finite() {
        return Ok(JsValue::from_str_id(
            h.alloc_string(h.value_to_string(JsValue::from_f64(n))),
        ));
    }
    let formatted = if let Some(&fd) = a.first()
        && !fd.is_undefined()
    {
        let digits = h.to_number_checked(inv, fd)?.trunc() as i32;
        if !(0..=100).contains(&digits) {
            return Err(JsError::range_error(
                "toExponential() argument must be between 0 and 100",
            ));
        }
        format_js_exp(n, digits as usize)
    } else {
        format_js_exp_auto(n)
    };
    Ok(JsValue::from_str_id(h.alloc_string(formatted)))
}

fn format_js_exp(n: f64, digits: usize) -> String {
    let raw = format!("{n:.digits$e}");
    normalize_exp_sign(raw)
}

fn format_js_exp_auto(n: f64) -> String {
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
    let n = h.to_number_checked(inv, t)?;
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
        let sci = format!("{:.*e}", p - 1, n.abs());
        let (mant, exp_str) = sci.split_once('e').unwrap();
        let exp: i32 = exp_str.parse().unwrap();
        let mut digits = String::with_capacity(p);
        for b in mant.bytes() {
            if b != b'.' {
                digits.push(b as char);
            }
        }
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

fn install_extended_map_and_set(heap: &mut Heap) {
    let k_map = heap.intern("Map");
    let proto_key = heap.well_known.prototype;
    let call_key = heap.intern("__call__");
    if let Some(old_map) = heap.get_global(k_map) {
        let map_ctor = if let Some(oid) = old_map.as_obj_id() {
            oid
        } else {
            let obj = heap.alloc_object();
            heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(heap.protos.map_proto));
            heap.set_object_prop(obj, call_key, old_map);
            heap.set_global("Map", JsValue::from_obj_id(obj));
            obj
        };
        install_method(heap, map_ctor, "groupBy", 2, map_group_by);
    }
    let k_set = heap.intern("Set");
    if let Some(old_set) = heap.get_global(k_set)
        && old_set.as_obj_id().is_none()
    {
        let obj = heap.alloc_object();
        heap.set_object_prop(obj, proto_key, JsValue::from_obj_id(heap.protos.set_proto));
        heap.set_object_prop(obj, call_key, old_set);
        heap.set_global("Set", JsValue::from_obj_id(obj));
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
                    h.charge_heap(size_of::<Option<(JsValue, JsValue)>>());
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
    let key = a.first().copied().unwrap_or(JsValue::UNDEFINED);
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
    h.charge_heap(size_of::<Option<(JsValue, JsValue)>>());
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
    let key = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let cb = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    if !h.is_callable_val(cb) {
        return Err(JsError::type_error("callback is not a function"));
    }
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
        h.charge_heap(size_of::<Option<(JsValue, JsValue)>>());
    }
    Ok(computed)
}

fn extract_set_like(h: &mut Heap, inv: &mut dyn JsInvoker, val: JsValue) -> JsResult<Vec<JsValue>> {
    if let Some(sid) = val.as_set_id() {
        return Ok(h.get_set(sid).entries.iter().flatten().copied().collect());
    }
    if !val.is_object_like() {
        return Err(JsError::type_error(
            "Set method argument must be a Set-like object",
        ));
    }
    let k_keys = h.intern("keys");
    let keys_fn = h.get_property_invoker(inv, val, k_keys)?;
    if !h.is_callable_val(keys_fn) {
        return Err(JsError::type_error(
            "Set-like object must have a keys() method",
        ));
    }
    let iter = inv.invoke(h, keys_fn, val, &[])?;
    let root_mark = h.push_gc_root(iter);
    let res = (|| -> JsResult<Vec<JsValue>> {
        let mut out = Vec::new();
        loop {
            let (v, done) = h.iterator_step(inv, iter)?;
            if done {
                break;
            }
            h.push_gc_root(v);
            out.push(v);
        }
        Ok(out)
    })();
    h.truncate_gc_roots(root_mark);
    res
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
        h.charge_heap(size_of::<Option<JsValue>>());
    }
}

fn set_union(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = t.as_set_id() else {
        return Err(JsError::type_error("Set.prototype.union requires a Set"));
    };
    let other = extract_set_like(h, inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let out = h.alloc_set();
    let mine: Vec<JsValue> = h.get_set(sid).entries.iter().flatten().copied().collect();
    for v in mine.into_iter().chain(other) {
        set_insert_elem(h, out, v);
    }
    Ok(JsValue::from_set_id(out))
}

fn set_intersection(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = t.as_set_id() else {
        return Err(JsError::type_error(
            "Set.prototype.intersection requires a Set",
        ));
    };
    let other_val = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(other_sid) = other_val.as_set_id() {
        let out = h.alloc_set();
        if h.get_set(sid).len <= h.get_set(other_sid).len {
            let mine: Vec<JsValue> = h.get_set(sid).entries.iter().flatten().copied().collect();
            for v in mine {
                if set_has_elem(h, other_sid, v) {
                    set_insert_elem(h, out, v);
                }
            }
        } else {
            let theirs: Vec<JsValue> = h
                .get_set(other_sid)
                .entries
                .iter()
                .flatten()
                .copied()
                .collect();
            for v in theirs {
                if set_has_elem(h, sid, v) {
                    set_insert_elem(h, out, v);
                }
            }
        }
        return Ok(JsValue::from_set_id(out));
    }

    if !other_val.is_object_like() {
        return Err(JsError::type_error(
            "Set method argument must be a Set-like object",
        ));
    }
    let k_size = h.intern("size");
    let raw_size = h.get_property_invoker(inv, other_val, k_size)?;
    let num_size = h.to_number_checked(inv, raw_size)?;
    if num_size.is_nan() {
        return Err(JsError::type_error("Set-like size must not be NaN"));
    }
    let other_size = if num_size.is_infinite() {
        num_size
    } else {
        num_size.trunc()
    };
    if other_size < 0.0 {
        return Err(JsError::range_error("Set-like size must be non-negative"));
    }
    let k_has = h.intern("has");
    let has_fn = h.get_property_invoker(inv, other_val, k_has)?;
    if !h.is_callable_val(has_fn) {
        return Err(JsError::type_error(
            "Set-like object must have a has() method",
        ));
    }
    let root_mark = h.push_gc_root(has_fn);
    let result = (|| -> JsResult<JsValue> {
        let k_keys = h.intern("keys");
        let keys_fn = h.get_property_invoker(inv, other_val, k_keys)?;
        if !h.is_callable_val(keys_fn) {
            return Err(JsError::type_error(
                "Set-like object must have a keys() method",
            ));
        }

        let out = h.alloc_set();
        let out_val = JsValue::from_set_id(out);
        h.push_gc_root(out_val);
        if (h.get_set(sid).len as f64) <= other_size {
            let mut idx = 0;
            while idx < h.get_set(sid).entries.len() {
                if let Some(v) = h.get_set(sid).entries[idx] {
                    let elem_mark = h.push_gc_root(v);
                    let in_other = inv.invoke(h, has_fn, other_val, &[v])?;
                    if h.to_boolean(in_other) {
                        set_insert_elem(h, out, v);
                    }
                    h.truncate_gc_roots(elem_mark);
                }
                idx += 1;
            }
        } else {
            let iter = inv.invoke(h, keys_fn, other_val, &[])?;
            h.push_gc_root(iter);
            loop {
                let (v, done) = h.iterator_step(inv, iter)?;
                if done {
                    break;
                }
                if set_has_elem(h, sid, v) {
                    set_insert_elem(h, out, v);
                }
            }
        }
        Ok(out_val)
    })();
    h.truncate_gc_roots(root_mark);
    result
}

fn set_difference(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = t.as_set_id() else {
        return Err(JsError::type_error(
            "Set.prototype.difference requires a Set",
        ));
    };
    let other = extract_set_like(h, inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let other_set = h.alloc_set();
    for v in other {
        set_insert_elem(h, other_set, v);
    }
    let out = h.alloc_set();
    let mine: Vec<JsValue> = h.get_set(sid).entries.iter().flatten().copied().collect();
    for v in mine {
        if !set_has_elem(h, other_set, v) {
            set_insert_elem(h, out, v);
        }
    }
    Ok(JsValue::from_set_id(out))
}

fn set_symmetric_difference(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = t.as_set_id() else {
        return Err(JsError::type_error(
            "Set.prototype.symmetricDifference requires a Set",
        ));
    };
    let other = extract_set_like(h, inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let other_set = h.alloc_set();
    for v in &other {
        set_insert_elem(h, other_set, *v);
    }
    let out = h.alloc_set();
    let mine: Vec<JsValue> = h.get_set(sid).entries.iter().flatten().copied().collect();
    for v in mine {
        if !set_has_elem(h, other_set, v) {
            set_insert_elem(h, out, v);
        }
    }
    for v in other {
        if !set_has_elem(h, sid, v) {
            set_insert_elem(h, out, v);
        }
    }
    Ok(JsValue::from_set_id(out))
}

fn set_is_subset_of(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = t.as_set_id() else {
        return Err(JsError::type_error(
            "Set.prototype.isSubsetOf requires a Set",
        ));
    };
    let other = extract_set_like(h, inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let other_set = h.alloc_set();
    for v in other {
        set_insert_elem(h, other_set, v);
    }
    let mine: Vec<JsValue> = h.get_set(sid).entries.iter().flatten().copied().collect();
    Ok(JsValue::from_bool(
        mine.into_iter().all(|v| set_has_elem(h, other_set, v)),
    ))
}

/// `GetSetRecord(val)`: returns the size, `has`, and `keys` of a set-like object.
fn get_set_record(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    val: JsValue,
) -> JsResult<(f64, JsValue, JsValue)> {
    if !val.is_object_like() {
        return Err(JsError::type_error(
            "Set method argument must be a Set-like object",
        ));
    }
    let k_size = h.intern("size");
    let raw_size = h.get_property_invoker(inv, val, k_size)?;
    let num_size = h.to_number_checked(inv, raw_size)?;
    if num_size.is_nan() {
        return Err(JsError::type_error("Set-like size must not be NaN"));
    }
    let size = num_size.trunc();
    if size < 0.0 {
        return Err(JsError::range_error("Set-like size must be non-negative"));
    }
    let k_has = h.intern("has");
    let has_fn = h.get_property_invoker(inv, val, k_has)?;
    if !h.is_callable_val(has_fn) {
        return Err(JsError::type_error(
            "Set-like object must have a has() method",
        ));
    }
    h.push_gc_root(has_fn);
    let k_keys = h.intern("keys");
    let keys_fn = h.get_property_invoker(inv, val, k_keys)?;
    if !h.is_callable_val(keys_fn) {
        return Err(JsError::type_error(
            "Set-like object must have a keys() method",
        ));
    }
    h.push_gc_root(keys_fn);
    Ok((size, has_fn, keys_fn))
}

/// Iterates the `keys()` iterator of a set-like object and returns `true` as soon
/// as `stop(value)` is `true`, closing the iterator.
fn set_like_keys_any(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    other: JsValue,
    keys_fn: JsValue,
    stop: impl Fn(&Heap, JsValue) -> bool,
) -> JsResult<bool> {
    let iter = inv.invoke(h, keys_fn, other, &[])?;
    h.push_gc_root(iter);
    loop {
        let (v, done) = h.iterator_step(inv, iter)?;
        if done {
            return Ok(false);
        }
        if stop(h, v) {
            h.iterator_close(inv, iter)?;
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
    let Some(sid) = t.as_set_id() else {
        return Err(JsError::type_error(
            "Set.prototype.isSupersetOf requires a Set",
        ));
    };
    let other = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = h.temp_roots_mark();
    let res = (|| -> JsResult<bool> {
        let (other_size, _, keys_fn) = get_set_record(h, inv, other)?;
        if (h.get_set(sid).len as f64) < other_size {
            return Ok(false);
        }
        let missing = set_like_keys_any(h, inv, other, keys_fn, |h, v| !set_has_elem(h, sid, v))?;
        Ok(!missing)
    })();
    h.truncate_gc_roots(root_mark);
    Ok(JsValue::from_bool(res?))
}

fn set_is_disjoint_from(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = t.as_set_id() else {
        return Err(JsError::type_error(
            "Set.prototype.isDisjointFrom requires a Set",
        ));
    };
    let other = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = h.temp_roots_mark();
    let res = (|| -> JsResult<bool> {
        let (other_size, has_fn, keys_fn) = get_set_record(h, inv, other)?;
        if (h.get_set(sid).len as f64) <= other_size {
            // `idx` is an index into the spec's `[[SetData]]` list, so elements
            // that `has()` adds after `clear()` are still visited.
            let mut idx = h.get_set(sid).cleared_slots;
            loop {
                let set = h.get_set(sid);
                let pos = idx.saturating_sub(set.cleared_slots);
                let Some(&entry) = set.entries.get(pos) else {
                    return Ok(true);
                };
                idx = set.cleared_slots + pos + 1;
                if let Some(v) = entry {
                    let elem_mark = h.push_gc_root(v);
                    let in_other = inv.invoke(h, has_fn, other, &[v])?;
                    h.truncate_gc_roots(elem_mark);
                    if h.to_boolean(in_other) {
                        return Ok(false);
                    }
                }
            }
        }
        let shared = set_like_keys_any(h, inv, other, keys_fn, |h, v| set_has_elem(h, sid, v))?;
        Ok(!shared)
    })();
    h.truncate_gc_roots(root_mark);
    Ok(JsValue::from_bool(res?))
}

// ============================================================================
// Extended Errors (URIError, EvalError, { cause }, Error.isError) & Global URI
// ============================================================================

fn install_extended_errors_and_uri(heap: &mut Heap) {
    install_error_constructors(heap);

    // Global URI & escape/unescape functions
    let globals: &[(&str, u16, NativeFn)] = &[
        ("encodeURI", 1, global_encode_uri),
        ("decodeURI", 1, global_decode_uri),
        ("encodeURIComponent", 1, global_encode_uri_component),
        ("decodeURIComponent", 1, global_decode_uri_component),
        ("escape", 1, global_escape),
        ("unescape", 1, global_unescape),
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
    let out = decode_uri_impl(h.get_str(sid), true)?;
    Ok(JsValue::from_str_id(h.alloc_string(out)))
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
    let out = decode_uri_impl(h.get_str(sid), false)?;
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}
fn global_escape(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let s = h.get_str(sid).to_owned();
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let code = ch as u32;
        if ch.is_ascii_alphanumeric() || matches!(ch, '@' | '*' | '_' | '+' | '-' | '.' | '/') {
            out.push(ch);
        } else if code < 256 {
            out.push_str(&format!("%{code:02X}"));
        } else {
            out.push_str(&format!("%u{code:04X}"));
        }
    }
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}
fn global_unescape(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let sid = h.to_string_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let s = h.get_str(sid).to_owned();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 5 < bytes.len()
                && bytes[i + 1] == b'u'
                && let Ok(code) = u32::from_str_radix(&s[i + 2..i + 6], 16)
                && let Some(ch) = char::from_u32(code)
            {
                out.push(ch);
                i += 6;
                continue;
            }
            if i + 2 < bytes.len()
                && let Ok(code) = u32::from_str_radix(&s[i + 1..i + 3], 16)
                && let Some(ch) = char::from_u32(code)
            {
                out.push(ch);
                i += 3;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(JsValue::from_str_id(h.alloc_string(out)))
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

    let k_json = heap.intern("JSON");
    if let Some(json_oid) = heap.get_global(k_json).and_then(JsValue::as_obj_id) {
        install_method(heap, json_oid, "parse", 2, json_parse_full);
        install_method(heap, json_oid, "stringify", 3, json_stringify_full);
        install_method(heap, json_oid, "rawJSON", 1, json_raw_json);
        install_method(heap, json_oid, "isRawJSON", 1, json_is_raw_json);
    }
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

        let bound_obj = heap.alloc_exotic_object(
            Some(heap.protos.function_proto),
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
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let name = if let Some(fid) = this_val.as_func_id() {
        heap.get_str(heap.get_closure(fid).name).to_owned()
    } else if let Some(nid) = this_val.as_native_fn_id() {
        heap.get_str(heap.native_fn(nid).name).to_owned()
    } else {
        String::new()
    };
    let s = format!("function {name}() {{ [native code] }}");
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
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
    let obj = heap.alloc_object_with_proto(None);
    let k_raw = heap.intern("rawJSON");
    let k_marker = heap.intern("__is_raw_json__");
    let text_v = JsValue::from_str_id(heap.alloc_string(text));
    heap.set_object_prop(obj, k_raw, text_v);
    let _ = heap.object_define_own_property(
        obj,
        crate::heap::PropKey::Str(k_marker),
        Some(JsValue::TRUE),
        Some(false),
        None,
        None,
        Some(false),
        Some(false),
    );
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
    let ok = val.as_obj_id().is_some_and(|oid| {
        let k = heap.intern("__is_raw_json__");
        heap.get_object_prop(oid, k).as_bool() == Some(true)
    });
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
    if !heap.is_callable_val(reviver) {
        return json_parse(heap, &text);
    }
    let (parsed, root_node) = json_parse_with_nodes(heap, &text)?;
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
    text: &str,
    holder: JsValue,
    name: sje_value::StrId,
    reviver: JsValue,
    snapshot: Option<&JsonParseNode>,
) -> JsResult<JsValue> {
    let val = heap.get_property_invoker(invoker, holder, name)?;
    let root_mark = heap.push_gc_root(val);
    let result = (|| -> JsResult<JsValue> {
        if let Some(aid) = val.as_arr_id() {
            let child_nodes = match snapshot {
                Some(JsonParseNode::Array(orig_aid, children)) if *orig_aid == aid => {
                    Some(children.as_slice())
                }
                _ => None,
            };
            let len = heap.get_array(aid).elements.len();
            for i in 0..len {
                let k = heap.intern(&i.to_string());
                let elem_mark = heap.push_gc_root(JsValue::from_str_id(k));
                let step = (|| -> JsResult<()> {
                    let child_snap = child_nodes.and_then(|c| c.get(i));
                    let new_el = internalize_json_property(
                        heap, invoker, text, val, k, reviver, child_snap,
                    )?;
                    heap.push_gc_root(new_el);
                    if new_el.is_undefined() {
                        heap.delete_element(val, JsValue::from_i32(i as i32));
                    } else {
                        heap.set_element_invoker(
                            invoker,
                            val,
                            JsValue::from_i32(i as i32),
                            new_el,
                        )?;
                    }
                    Ok(())
                })();
                heap.truncate_gc_roots(elem_mark);
                step?;
            }
        } else if let Some(oid) = val.as_obj_id() {
            let child_nodes = match snapshot {
                Some(JsonParseNode::Object(orig_oid, children)) if *orig_oid == oid => {
                    Some(children)
                }
                _ => None,
            };
            let keys = heap.object_own_keys(oid);
            for &k in &keys {
                heap.push_gc_root(JsValue::from_str_id(k));
            }
            for k in keys {
                let child_snap = child_nodes.and_then(|c| c.get(&k));
                let new_el =
                    internalize_json_property(heap, invoker, text, val, k, reviver, child_snap)?;
                if new_el.is_undefined() {
                    heap.delete_object_prop(oid, k);
                } else {
                    heap.set_object_prop(oid, k, new_el);
                }
            }
        }
        let ctx = heap.alloc_object();
        if let Some(JsonParseNode::Primitive(orig, span)) = snapshot
            && heap.same_value(val, *orig)
        {
            let k_src = heap.intern("source");
            let sv = JsValue::from_str_id(heap.alloc_string(text[span.clone()].to_owned()));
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

enum JsonReplacer {
    None,
    Func(JsValue),
    AllowList(Vec<String>),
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
    } else if let Some(aid) = repl_arg.as_arr_id() {
        let mut list = Vec::new();
        let elems = heap.get_array(aid).elements.clone();
        for e in elems {
            if e.is_string() || e.is_number() {
                let s = heap.value_to_string(e);
                if !list.contains(&s) {
                    list.push(s);
                }
            }
        }
        JsonReplacer::AllowList(list)
    } else {
        JsonReplacer::None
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
        "",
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
    key: &str,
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
                let k_val = JsValue::from_str_id(heap.alloc_string(key.to_owned()));
                val = invoker.invoke(heap, to_json_fn, val, &[k_val])?;
                heap.temp_roots[val_slot] = val;
            }
        }
        if let JsonReplacer::Func(rf) = replacer {
            let k_val = JsValue::from_str_id(heap.alloc_string(key.to_owned()));
            val = invoker.invoke(heap, *rf, holder, &[k_val, val])?;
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
            return Ok(Some(quote_json_string(heap.get_str(sid))));
        }
        if val.is_bigint() {
            return Err(JsError::type_error("Do not know how to serialize a BigInt"));
        }
        if val.is_undefined() || val.is_symbol() || heap.is_callable_val(val) {
            return Ok(None);
        }

        // Check JSON.rawJSON
        if let Some(oid) = val.as_obj_id() {
            let k_marker = heap.intern("__is_raw_json__");
            if heap.get_object_prop(oid, k_marker).as_bool() == Some(true) {
                let k_raw = heap.intern("rawJSON");
                if let Some(rsid) = heap.get_object_prop(oid, k_raw).as_str_id() {
                    return Ok(Some(heap.get_str(rsid).to_owned()));
                }
            }
        }

        let raw_id = val.raw_bits();
        if stack.contains(&raw_id) {
            return Err(JsError::type_error("Converting circular structure to JSON"));
        }
        stack.push(raw_id);

        let result = if let Some(aid) = val.as_arr_id() {
            let len = heap.get_array(aid).elements.len();
            if len == 0 {
                Ok(Some("[]".to_owned()))
            } else {
                let mut items = Vec::with_capacity(len);
                for i in 0..len {
                    let raw_elem =
                        heap.get_element_invoker(invoker, val, JsValue::from_number(i as f64))?;
                    let elem = if raw_elem.is_empty() {
                        JsValue::UNDEFINED
                    } else {
                        raw_elem
                    };
                    let ik = i.to_string();
                    let ser = serialize_json_prop(
                        heap,
                        invoker,
                        val,
                        &ik,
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
        } else if let Some(oid) = val.as_obj_id() {
            let keys: Vec<String> = match replacer {
                JsonReplacer::AllowList(list) => list.clone(),
                _ => {
                    let ks = if heap.is_proxy_obj(oid) {
                        heap.proxy_own_keys(invoker, oid)?
                            .into_iter()
                            .filter_map(|k| match k {
                                crate::heap::PropKey::Str(s) => Some(s),
                                _ => None,
                            })
                            .collect()
                    } else {
                        heap.object_own_keys_mut(oid)
                    };
                    ks.into_iter().map(|s| heap.get_str(s).to_owned()).collect()
                }
            };
            let mut pairs = Vec::new();
            for k in keys {
                let k_id = heap.intern(&k);
                let prop_v = heap.get_property_invoker(invoker, val, k_id)?;
                if let Some(ser) = serialize_json_prop(
                    heap,
                    invoker,
                    val,
                    &k,
                    prop_v,
                    replacer,
                    gap,
                    depth + 1,
                    stack,
                )? {
                    let colon = if gap.is_empty() { ":" } else { ": " };
                    pairs.push(format!("{}{colon}{ser}", quote_json_string(&k)));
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
        } else {
            Ok(Some("{}".to_owned()))
        };

        stack.pop();
        result
    })();
    heap.truncate_gc_roots(val_slot);
    res
}

fn quote_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
