//! `String.prototype` methods that do not dispatch to `RegExp` (ECMA-262 §22.1.3).
//!
//! Each method converts its receiver with `ToString(RequireObjectCoercible(this))`
//! and then converts its arguments in spec order, so user `toString`, `valueOf`,
//! and `Symbol.toPrimitive` code runs, and `Symbol` and `BigInt` arguments throw
//! where the spec requires it. Indices count UTF-16 code units.
//!
//! Strings are stored as UTF-8, so the code works on bytes and converts between
//! UTF-16 indices and byte offsets only for non-ASCII strings. The most common
//! methods have inline fast paths for a primitive string receiver with `Int32`
//! or string arguments, which need no conversion.

use sje_value::{JsValue, StrId, simd_str};
use unicode_normalization::UnicodeNormalization;

use crate::{
    error::{JsError, JsResult},
    heap::{Heap, JsInvoker, JsString},
    ops::from_usize_len,
    regexp_protocol::is_regexp,
};

/// The largest result, in bytes, of a method that builds a long string.
const MAX_STRING_BYTES: usize = (1 << 30) - 25;

// ============================================================================
// Abstract operations
// ============================================================================

#[inline]
fn arg(args: &[JsValue], idx: usize) -> JsValue {
    args.get(idx).copied().unwrap_or(JsValue::UNDEFINED)
}

/// Runs `f` and releases every temporary GC root that it pushed.
#[inline]
fn rooted<R>(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    f: impl FnOnce(&mut Heap, &mut dyn JsInvoker) -> JsResult<R>,
) -> JsResult<R> {
    let mark = heap.temp_roots_mark();
    let res = f(heap, inv);
    heap.truncate_temp_roots(mark);
    res
}

/// `ToString(v)`. A new string stays rooted until the enclosing [`rooted`] call
/// returns, so later conversions that run user code cannot free it.
#[inline]
fn to_str(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<StrId> {
    if let Some(sid) = v.as_str_id() {
        return Ok(sid);
    }
    let sid = heap.to_string_checked(inv, v)?;
    heap.push_temp_root(JsValue::from_str_id(sid));
    Ok(sid)
}

/// `ToString(RequireObjectCoercible(this))`, rooted like [`to_str`].
#[inline]
fn this_str(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    method: &str,
) -> JsResult<StrId> {
    if this.is_nullish() {
        return Err(JsError::type_error(format!(
            "String.prototype.{method} called on null or undefined"
        )));
    }
    to_str(heap, inv, this)
}

/// `ToIntegerOrInfinity(v)`.
#[inline]
fn to_integer(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<f64> {
    if let Some(i) = v.as_i32() {
        return Ok(f64::from(i));
    }
    if v.is_undefined() {
        return Ok(0.0);
    }
    let n = heap.to_number_checked(inv, v)?;
    Ok(if n.is_nan() { 0.0 } else { n.trunc() + 0.0 })
}

/// Clamps an integer from [`to_integer`] to `0..=len`.
#[inline]
fn clamp_index(n: f64, len: usize) -> usize {
    if n <= 0.0 {
        0
    } else if n >= len as f64 {
        len
    } else {
        n as usize
    }
}

/// Resolves a relative index, as `slice` does: a negative value counts from `len`.
#[inline]
fn relative_index(n: f64, len: usize) -> usize {
    if n < 0.0 {
        clamp_index(len as f64 + n, len)
    } else {
        clamp_index(n, len)
    }
}

/// Throws a `TypeError` if `IsRegExp(v)` is `true`.
fn reject_regexp(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    v: JsValue,
    method: &str,
) -> JsResult<()> {
    if is_regexp(heap, inv, v)? {
        return Err(JsError::type_error(format!(
            "First argument to String.prototype.{method} must not be a regular expression"
        )));
    }
    Ok(())
}

/// Throws a `RangeError` if a result of `bytes` bytes is too long, and checks
/// the heap limit of the execution.
fn check_string_bytes(heap: &mut Heap, bytes: usize) -> JsResult<()> {
    if bytes > MAX_STRING_BYTES {
        return Err(JsError::range_error("Invalid string length"));
    }
    heap.check_heap_request(bytes)
}

// ============================================================================
// UTF-16 helpers
// ============================================================================

/// Returns the number of UTF-16 code units of `s`.
#[inline]
fn utf16_count(s: &str) -> usize {
    s.bytes()
        .map(|b| usize::from((b as i8) >= -0x40) + usize::from(b >= 0xF0))
        .sum()
}

/// Returns the byte offset of the UTF-16 index `idx` in the non-ASCII `s`, and
/// whether `idx` falls between the two halves of a surrogate pair. In that
/// case the offset is that of the pair. An index past the end maps to `s.len()`.
fn utf16_to_byte(s: &str, idx: usize) -> (usize, bool) {
    let mut pos = 0;
    for (byte, ch) in s.char_indices() {
        if pos == idx {
            return (byte, false);
        }
        pos += ch.len_utf16();
        if pos > idx {
            return (byte, true);
        }
    }
    (s.len(), false)
}

/// Returns the UTF-16 code unit at `idx`, if any.
#[inline]
fn code_unit_at(s: &JsString, idx: usize) -> Option<u16> {
    if s.is_ascii() {
        return s.as_bytes().get(idx).map(|&b| u16::from(b));
    }
    s.as_str().encode_utf16().nth(idx)
}

/// Allocates the code units `start..end` of `sid`, which must satisfy
/// 0 <= start < end <= length.
pub(crate) fn alloc_utf16_range(heap: &mut Heap, sid: StrId, start: usize, end: usize) -> StrId {
    let js = heap.get_string(sid);
    if js.is_ascii() {
        if start == 0 && end == js.len() {
            return sid;
        }
        let out = js.as_str()[start..end].to_owned();
        return heap.alloc_string_with_ascii(out, true);
    }
    if let Some(units) = heap.unpaired_units(sid) {
        let slice = units[start..end].to_vec();
        return heap.alloc_utf16(&slice);
    }
    let s = js.as_str();
    let (b_start, start_split) = utf16_to_byte(s, start);
    let (b_end, end_split) = utf16_to_byte(s, end);
    if start_split || end_split {
        let units: Vec<_> = s.encode_utf16().skip(start).take(end - start).collect();
        return heap.alloc_utf16(&units);
    }
    if b_start == 0 && b_end == s.len() {
        return sid;
    }
    heap.alloc_string(s[b_start..b_end].to_owned())
}

/// `StringIndexOf(hay, needle, from)` for a `from` of at most the length of `hay`.
fn index_of(hay: &JsString, needle: &JsString, from: usize) -> JsValue {
    if hay.is_ascii() {
        let bytes = hay.as_bytes();
        let from = from.min(bytes.len());
        if !needle.is_ascii() {
            return JsValue::from_i32(-1);
        }
        return simd_str::find_bytes(&bytes[from..], needle.as_bytes())
            .map_or(JsValue::from_i32(-1), |p| from_usize_len(from + p));
    }
    let s = hay.as_str();
    let n = needle.as_str();
    // An empty needle matches at `from` itself, also between the two halves of
    // a surrogate pair, so the index must not round to a character boundary.
    if n.is_empty() {
        return from_usize_len(from.min(hay.utf16_len()));
    }
    let (mut b, split) = utf16_to_byte(s, from);
    // A needle cannot start with the second half of a surrogate pair.
    if split {
        b += 4;
    }
    match s[b..].find(n) {
        Some(p) => from_usize_len(utf16_count(&s[..b + p])),
        None => JsValue::from_i32(-1),
    }
}

/// Returns the largest index `i <= start` where `needle` occurs in `hay`, or -1.
/// `start` must be at most the length of `hay`.
fn last_index_of(hay: &JsString, needle: &JsString, start: usize) -> JsValue {
    let s = hay.as_str();
    let n = needle.as_str();
    // An empty needle matches at `start` itself, also between the two halves
    // of a surrogate pair, so the index must not round to a character boundary.
    if n.is_empty() {
        return from_usize_len(start);
    }
    if hay.is_ascii() && !needle.is_ascii() {
        return JsValue::from_i32(-1);
    }
    let (limit, _) = if hay.is_ascii() {
        (start.min(s.len()), false)
    } else {
        utf16_to_byte(s, start)
    };
    let mut end = limit.saturating_add(n.len()).min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    match s[..end].rfind(n) {
        Some(p) if hay.is_ascii() => from_usize_len(p),
        Some(p) => from_usize_len(utf16_count(&s[..p])),
        None => JsValue::from_i32(-1),
    }
}

/// Returns whether `c` is ECMAScript `WhiteSpace` or `LineTerminator`.
#[inline]
pub(crate) fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{B}' | '\u{C}' | '\r' | ' ' | '\u{A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

// ============================================================================
// Methods
// ============================================================================

/// `String.prototype.charAt(pos)`.
pub(crate) fn char_at(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let char_value = |heap: &mut Heap, sid: StrId, pos: f64| {
        let len = heap.get_string(sid).utf16_len();
        if pos < 0.0 || pos >= len as f64 {
            return JsValue::from_str_id(heap.well_known.empty);
        }
        heap.string_char_at_value(sid, pos as usize)
    };
    if let (Some(sid), Some(pos)) = (this.as_str_id(), arg(args, 0).as_i32()) {
        return Ok(char_value(heap, sid, f64::from(pos)));
    }
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "charAt")?;
        let pos = to_integer(heap, inv, arg(args, 0))?;
        Ok(char_value(heap, sid, pos))
    })
}

/// `String.prototype.charCodeAt(pos)`.
pub(crate) fn char_code_at(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let code_value = |heap: &Heap, sid: StrId, pos: f64| {
        if pos < 0.0 || pos >= u32::MAX as f64 {
            return JsValue::NAN;
        }
        if let Some(units) = heap.unpaired_units(sid) {
            return units
                .get(pos as usize)
                .map_or(JsValue::NAN, |&u| JsValue::from_i32(i32::from(u)));
        }
        code_unit_at(heap.get_string(sid), pos as usize)
            .map_or(JsValue::NAN, |u| JsValue::from_i32(i32::from(u)))
    };
    if let (Some(sid), Some(pos)) = (this.as_str_id(), arg(args, 0).as_i32()) {
        return Ok(code_value(heap, sid, f64::from(pos)));
    }
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "charCodeAt")?;
        let pos = to_integer(heap, inv, arg(args, 0))?;
        Ok(code_value(heap, sid, pos))
    })
}

/// `String.prototype.codePointAt(pos)`.
pub(crate) fn code_point_at(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "codePointAt")?;
        let pos = to_integer(heap, inv, arg(args, 0))?;
        let js = heap.get_string(sid);
        if pos < 0.0 || pos >= js.utf16_len() as f64 {
            return Ok(JsValue::UNDEFINED);
        }
        let pos = pos as usize;
        if let Some(units) = heap.unpaired_units(sid) {
            let cp = char::decode_utf16(units[pos..].iter().copied())
                .next()
                .unwrap()
                .map_or_else(|e| u32::from(e.unpaired_surrogate()), u32::from);
            return Ok(JsValue::from_i32(cp as i32));
        }
        if js.is_ascii() {
            return Ok(JsValue::from_i32(i32::from(js.as_bytes()[pos])));
        }
        let s = js.as_str();
        let (b, split) = utf16_to_byte(s, pos);
        let ch = s[b..].chars().next().expect("index is in bounds");
        let cp = if split {
            // The second half of a surrogate pair.
            let mut units = [0; 2];
            u32::from(ch.encode_utf16(&mut units)[1])
        } else {
            u32::from(ch)
        };
        Ok(JsValue::from_i32(cp as i32))
    })
}

/// `String.prototype.at(index)`.
pub(crate) fn at(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "at")?;
        let rel = to_integer(heap, inv, arg(args, 0))?;
        let len = heap.get_string(sid).utf16_len() as f64;
        let k = if rel >= 0.0 { rel } else { len + rel };
        if k < 0.0 || k >= len {
            return Ok(JsValue::UNDEFINED);
        }
        Ok(heap.string_char_at_value(sid, k as usize))
    })
}

/// `String.prototype.slice(start, end)`.
pub(crate) fn slice(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "slice")?;
        let start = to_integer(heap, inv, arg(args, 0))?;
        let end = arg(args, 1);
        let end = if end.is_undefined() {
            f64::INFINITY
        } else {
            to_integer(heap, inv, end)?
        };
        let len = heap.get_string(sid).utf16_len();
        let from = relative_index(start, len);
        let to = relative_index(end, len);
        if from >= to {
            return Ok(JsValue::from_str_id(heap.well_known.empty));
        }
        Ok(JsValue::from_str_id(alloc_utf16_range(heap, sid, from, to)))
    })
}

/// `String.prototype.substring(start, end)`.
pub(crate) fn substring(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "substring")?;
        let start = to_integer(heap, inv, arg(args, 0))?;
        let end = arg(args, 1);
        let end = if end.is_undefined() {
            f64::INFINITY
        } else {
            to_integer(heap, inv, end)?
        };
        let len = heap.get_string(sid).utf16_len();
        let a = clamp_index(start, len);
        let b = clamp_index(end, len);
        let (from, to) = if a <= b { (a, b) } else { (b, a) };
        if from == to {
            return Ok(JsValue::from_str_id(heap.well_known.empty));
        }
        Ok(JsValue::from_str_id(alloc_utf16_range(heap, sid, from, to)))
    })
}

/// `String.prototype.indexOf(searchString, position)`.
pub(crate) fn index_of_method(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pos = arg(args, 1);
    if let (Some(hay), Some(needle)) = (this.as_str_id(), arg(args, 0).as_str_id())
        && (pos.is_undefined() || pos.as_i32().is_some())
    {
        let from = pos.as_i32().unwrap_or(0).max(0) as usize;
        return Ok(index_of(
            heap.get_string(hay),
            heap.get_string(needle),
            from,
        ));
    }
    rooted(heap, inv, |heap, inv| {
        let hay = this_str(heap, inv, this, "indexOf")?;
        let needle = to_str(heap, inv, arg(args, 0))?;
        let pos = to_integer(heap, inv, pos)?;
        let hay = heap.get_string(hay);
        let from = clamp_index(pos, hay.utf16_len());
        Ok(index_of(hay, heap.get_string(needle), from))
    })
}

/// `String.prototype.lastIndexOf(searchString, position)`.
pub(crate) fn last_index_of_method(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let hay = this_str(heap, inv, this, "lastIndexOf")?;
        let needle = to_str(heap, inv, arg(args, 0))?;
        let pos = arg(args, 1);
        let num = if let Some(i) = pos.as_i32() {
            f64::from(i)
        } else {
            heap.to_number_checked(inv, pos)?
        };
        let pos = if num.is_nan() {
            f64::INFINITY
        } else {
            num.trunc()
        };
        let hay = heap.get_string(hay);
        let start = clamp_index(pos, hay.utf16_len());
        Ok(last_index_of(hay, heap.get_string(needle), start))
    })
}

/// `String.prototype.includes(searchString, position)`.
pub(crate) fn includes(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pos = arg(args, 1);
    if let (Some(hay), Some(needle)) = (this.as_str_id(), arg(args, 0).as_str_id())
        && (pos.is_undefined() || pos.as_i32().is_some())
    {
        let from = pos.as_i32().unwrap_or(0).max(0) as usize;
        let idx = index_of(heap.get_string(hay), heap.get_string(needle), from);
        return Ok(JsValue::from_bool(idx.as_i32() != Some(-1)));
    }
    rooted(heap, inv, |heap, inv| {
        let hay = this_str(heap, inv, this, "includes")?;
        let search = arg(args, 0);
        reject_regexp(heap, inv, search, "includes")?;
        let needle = to_str(heap, inv, search)?;
        let pos = to_integer(heap, inv, pos)?;
        let hay = heap.get_string(hay);
        let from = clamp_index(pos, hay.utf16_len());
        let idx = index_of(hay, heap.get_string(needle), from);
        Ok(JsValue::from_bool(idx.as_i32() != Some(-1)))
    })
}

/// Returns whether `needle` occurs in `hay` at the UTF-16 index `start`.
fn starts_with_at(hay: &JsString, needle: &JsString, start: usize) -> bool {
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    let b = if hay.is_ascii() {
        start
    } else {
        match utf16_to_byte(hay.as_str(), start) {
            // A needle cannot start with the second half of a surrogate pair.
            (_, true) => return false,
            (b, false) => b,
        }
    };
    hay.as_bytes()[b..].starts_with(n)
}

/// Returns whether `needle` ends at the UTF-16 index `end` of `hay`.
fn ends_with_at(hay: &JsString, needle: &JsString, end: usize) -> bool {
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    let b = if hay.is_ascii() {
        end
    } else {
        match utf16_to_byte(hay.as_str(), end) {
            // A needle cannot end with the first half of a surrogate pair.
            (_, true) => return false,
            (b, false) => b,
        }
    };
    hay.as_bytes()[..b].ends_with(n)
}

/// `String.prototype.startsWith(searchString, position)`.
pub(crate) fn starts_with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pos = arg(args, 1);
    if let (Some(hay), Some(needle)) = (this.as_str_id(), arg(args, 0).as_str_id())
        && pos.is_undefined()
    {
        let hay = heap.get_string(hay).as_bytes();
        return Ok(JsValue::from_bool(
            hay.starts_with(heap.get_string(needle).as_bytes()),
        ));
    }
    rooted(heap, inv, |heap, inv| {
        let hay = this_str(heap, inv, this, "startsWith")?;
        let search = arg(args, 0);
        reject_regexp(heap, inv, search, "startsWith")?;
        let needle = to_str(heap, inv, search)?;
        let pos = to_integer(heap, inv, pos)?;
        let hay = heap.get_string(hay);
        let start = clamp_index(pos, hay.utf16_len());
        Ok(JsValue::from_bool(starts_with_at(
            hay,
            heap.get_string(needle),
            start,
        )))
    })
}

/// `String.prototype.endsWith(searchString, endPosition)`.
pub(crate) fn ends_with(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let pos = arg(args, 1);
    if let (Some(hay), Some(needle)) = (this.as_str_id(), arg(args, 0).as_str_id())
        && pos.is_undefined()
    {
        let hay = heap.get_string(hay).as_bytes();
        return Ok(JsValue::from_bool(
            hay.ends_with(heap.get_string(needle).as_bytes()),
        ));
    }
    rooted(heap, inv, |heap, inv| {
        let hay = this_str(heap, inv, this, "endsWith")?;
        let search = arg(args, 0);
        reject_regexp(heap, inv, search, "endsWith")?;
        let needle = to_str(heap, inv, search)?;
        let end = if pos.is_undefined() {
            f64::INFINITY
        } else {
            to_integer(heap, inv, pos)?
        };
        let hay = heap.get_string(hay);
        let end = clamp_index(end, hay.utf16_len());
        Ok(JsValue::from_bool(ends_with_at(
            hay,
            heap.get_string(needle),
            end,
        )))
    })
}

/// Shared body of `toLowerCase`, `toUpperCase`, and their locale variants.
fn convert_case(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    method: &str,
    upper: bool,
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, method)?;
        let js = heap.get_string(sid);
        if js.is_ascii() {
            let out = if upper {
                heap.alloc_ascii_uppercase(sid)
            } else {
                heap.alloc_ascii_lowercase(sid)
            };
            return Ok(JsValue::from_str_id(out));
        }
        let out = if upper {
            js.as_str().to_uppercase()
        } else {
            js.as_str().to_lowercase()
        };
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
    })
}

/// `String.prototype.toLowerCase()`.
pub(crate) fn to_lower_case(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    convert_case(heap, inv, this, "toLowerCase", false)
}

/// `String.prototype.toUpperCase()`.
pub(crate) fn to_upper_case(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    convert_case(heap, inv, this, "toUpperCase", true)
}

/// `String.prototype.toLocaleLowerCase()`. The engine has no locale data, so
/// it maps case as `toLowerCase` does.
pub(crate) fn to_locale_lower_case(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    convert_case(heap, inv, this, "toLocaleLowerCase", false)
}

/// `String.prototype.toLocaleUpperCase()`. The engine has no locale data, so
/// it maps case as `toUpperCase` does.
pub(crate) fn to_locale_upper_case(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    convert_case(heap, inv, this, "toLocaleUpperCase", true)
}

/// Shared body of `trim`, `trimStart`, and `trimEnd`. An untrimmed string is
/// returned without a copy.
fn trim_string(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    method: &str,
    start: bool,
    end: bool,
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, method)?;
        let s = heap.get_str(sid);
        let mut trimmed = s;
        if start {
            trimmed = trimmed.trim_start_matches(is_js_whitespace);
        }
        if end {
            trimmed = trimmed.trim_end_matches(is_js_whitespace);
        }
        if trimmed.len() == s.len() {
            return Ok(JsValue::from_str_id(sid));
        }
        let out = trimmed.to_owned();
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
    })
}

/// `String.prototype.trim()`.
pub(crate) fn trim(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    trim_string(heap, inv, this, "trim", true, true)
}

/// `String.prototype.trimStart()`, also installed as `trimLeft`.
pub(crate) fn trim_start(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    trim_string(heap, inv, this, "trimStart", true, false)
}

/// `String.prototype.trimEnd()`, also installed as `trimRight`.
pub(crate) fn trim_end(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    trim_string(heap, inv, this, "trimEnd", false, true)
}

/// `String.prototype.repeat(count)`.
pub(crate) fn repeat(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "repeat")?;
        let n = to_integer(heap, inv, arg(args, 0))?;
        if n < 0.0 || n == f64::INFINITY {
            return Err(JsError::range_error("Invalid count value"));
        }
        let len = heap.get_string(sid).len();
        if n == 0.0 || len == 0 {
            return Ok(JsValue::from_str_id(heap.well_known.empty));
        }
        if n == 1.0 {
            return Ok(JsValue::from_str_id(sid));
        }
        let bytes = if n * (len as f64) > MAX_STRING_BYTES as f64 {
            usize::MAX
        } else {
            len * n as usize
        };
        check_string_bytes(heap, bytes)?;
        let js = heap.get_string(sid);
        let ascii = js.is_ascii();
        let out = js.as_str().repeat(n as usize);
        Ok(JsValue::from_str_id(
            heap.alloc_string_with_ascii(out, ascii),
        ))
    })
}

/// `String.prototype.concat(...args)`.
pub(crate) fn concat(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "concat")?;
        let mut out = heap.get_str(sid).to_owned();
        for &v in args {
            let part = to_str(heap, inv, v)?;
            let part_len = heap.get_string(part).len();
            check_string_bytes(heap, out.len().saturating_add(part_len))?;
            out.push_str(heap.get_str(part));
        }
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
    })
}

/// Shared body of `padStart` and `padEnd` (`StringPaddingBuiltinsImpl`).
fn pad(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
    method: &str,
    at_start: bool,
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, method)?;
        // `ToLength(maxLength)`.
        let max_len = to_integer(heap, inv, arg(args, 0))?;
        let len = heap.get_string(sid).utf16_len();
        if max_len <= len as f64 {
            return Ok(JsValue::from_str_id(sid));
        }
        let fill = arg(args, 1);
        let fill = if fill.is_undefined() {
            None
        } else {
            Some(to_str(heap, inv, fill)?)
        };
        let fill_str = fill.map_or(" ", |f| heap.get_str(f));
        if fill_str.is_empty() {
            return Ok(JsValue::from_str_id(sid));
        }
        let fill_units = max_len - len as f64;
        // Each code unit takes at least one byte.
        if fill_units > MAX_STRING_BYTES as f64 {
            return Err(JsError::range_error("Invalid string length"));
        }
        let fill_units = fill_units as usize;
        // The filler is `reps` full copies of the fill string and the first
        // `rest` code units of one more copy.
        let fill_str = fill.map_or(" ", |f| heap.get_str(f));
        let fill_ascii = fill.is_none_or(|f| heap.get_string(f).is_ascii());
        let fill_len = if fill_ascii {
            fill_str.len()
        } else {
            utf16_count(fill_str)
        };
        let reps = fill_units / fill_len;
        let rest = fill_units % fill_len;
        let (tail_end, tail_split) = if fill_ascii {
            (rest, false)
        } else {
            utf16_to_byte(fill_str, rest)
        };
        // The exact size of the result in UTF-8. A surrogate pair that the
        // end splits becomes U+FFFD, which takes 3 bytes.
        let bytes = heap.get_string(sid).len() as u128
            + reps as u128 * fill_str.len() as u128
            + tail_end as u128
            + if tail_split { 3 } else { 0 };
        check_string_bytes(heap, usize::try_from(bytes).unwrap_or(usize::MAX))?;
        if tail_split
            || heap.unpaired_units(sid).is_some()
            || fill.is_some_and(|f| heap.unpaired_units(f).is_some())
        {
            let filler = fill.map_or_else(|| vec![32], |f| heap.string_units(f));
            let mut units = Vec::with_capacity(len + fill_units);
            if !at_start {
                units.extend(heap.string_units(sid));
            }
            units.extend(filler.iter().copied().cycle().take(fill_units));
            if at_start {
                units.extend(heap.string_units(sid));
            }
            return Ok(JsValue::from_str_id(heap.alloc_utf16(&units)));
        }
        let fill_str = fill.map_or(" ", |f| heap.get_str(f));
        let mut filler = fill_str.repeat(reps);
        filler.push_str(&fill_str[..tail_end]);
        let s = heap.get_str(sid);
        let mut out = String::with_capacity(s.len() + filler.len());
        if at_start {
            out.push_str(&filler);
            out.push_str(s);
        } else {
            out.push_str(s);
            out.push_str(&filler);
        }
        Ok(JsValue::from_str_id(heap.alloc_string(out)))
    })
}

/// `String.prototype.padStart(maxLength, fillString)`.
pub(crate) fn pad_start(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    pad(heap, inv, this, args, "padStart", true)
}

/// `String.prototype.padEnd(maxLength, fillString)`.
pub(crate) fn pad_end(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    pad(heap, inv, this, args, "padEnd", false)
}

/// `String.prototype.isWellFormed()`.
pub(crate) fn is_well_formed(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "isWellFormed")?;
        Ok(JsValue::from_bool(heap.unpaired_units(sid).is_none()))
    })
}

/// `String.prototype.toWellFormed()`.
pub(crate) fn to_well_formed(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let sid = this_str(heap, inv, this, "toWellFormed")?;
        if heap.unpaired_units(sid).is_some() {
            return Ok(JsValue::from_str_id(
                heap.alloc_string(heap.get_str(sid).to_owned()),
            ));
        }
        Ok(JsValue::from_str_id(sid))
    })
}

/// `String.prototype.localeCompare(that)`. Without locale data, it compares
/// the NFC forms of the strings by code point, so canonically equivalent
/// strings compare equal.
pub(crate) fn locale_compare(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    this: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    rooted(heap, inv, |heap, inv| {
        let s = this_str(heap, inv, this, "localeCompare")?;
        let that = to_str(heap, inv, arg(args, 0))?;
        let (a, b) = (heap.get_string(s), heap.get_string(that));
        let ord = if a.is_ascii() && b.is_ascii() {
            a.as_bytes().cmp(b.as_bytes())
        } else {
            a.as_str().nfc().cmp(b.as_str().nfc())
        };
        Ok(JsValue::from_i32(ord as i32))
    })
}
