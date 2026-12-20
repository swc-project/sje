//! The generic algorithms of the `RegExp.prototype` symbol methods.
//!
//! These functions follow ECMA-262 step by step: they read `exec`, `flags`,
//! `lastIndex`, and the properties of each match result with `Get`, so they
//! work with any receiver object and observe user-defined properties. The
//! callers in `regexp.rs` use them only when the receiver is not a pristine
//! RegExp object.

use sje_value::{JsValue, ObjId, StrId};

use crate::{
    error::{JsError, JsResult},
    exotic::ExoticObject,
    heap::{Heap, JsInvoker, PropKey},
};

/// `Get(o, name)`.
fn get(heap: &mut Heap, inv: &mut dyn JsInvoker, o: JsValue, name: &str) -> JsResult<JsValue> {
    let key = heap.intern(name);
    heap.get_property_invoker(inv, o, key)
}

/// `Get(o, ToString(index))`.
fn get_index(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    index: u64,
) -> JsResult<JsValue> {
    heap.get_element_invoker(inv, o, JsValue::from_number(index as f64))
}

/// `Set(o, name, v, true)`.
pub(crate) fn set_throw(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    o: JsValue,
    name: &str,
    v: JsValue,
) -> JsResult<()> {
    let key = PropKey::Str(heap.intern(name));
    if heap.ordinary_set(inv, o, key, v, o)? {
        return Ok(());
    }
    Err(JsError::type_error(format!(
        "Cannot assign to read only property '{name}' of object"
    )))
}

/// `ToLength(v)`.
pub(crate) fn to_length(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<u64> {
    let n = heap.to_number_checked(inv, v)?;
    Ok(crate::regexp::to_length(n))
}

/// `ToIntegerOrInfinity(v)`.
fn to_integer_or_infinity(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<f64> {
    let n = heap.to_number_checked(inv, v)?;
    Ok(if n.is_nan() { 0.0 } else { n.trunc() })
}

/// `ToString(v)` as UTF-16 code units.
fn to_units(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<Vec<u16>> {
    let sid = heap.to_string_checked(inv, v)?;
    Ok(heap.get_str(sid).encode_utf16().collect())
}

/// Allocates a string from UTF-16 code units.
fn alloc_units(heap: &mut Heap, units: &[u16]) -> JsValue {
    if units.is_empty() {
        return JsValue::from_str_id(heap.well_known.empty);
    }
    JsValue::from_str_id(heap.alloc_string(String::from_utf16_lossy(units)))
}

/// `AdvanceStringIndex(S, index, unicode)`.
pub(crate) fn advance_string_index(s: &[u16], index: u64, unicode: bool) -> u64 {
    if !unicode || index + 1 >= s.len() as u64 {
        return index + 1;
    }
    let i = index as usize;
    if (0xD800..=0xDBFF).contains(&s[i]) && (0xDC00..=0xDFFF).contains(&s[i + 1]) {
        index + 2
    } else {
        index + 1
    }
}

/// `RegExpExec(R, S)`.
pub(crate) fn regexp_exec(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    r: JsValue,
    s: StrId,
) -> JsResult<JsValue> {
    if heap.regexp_with_builtin_exec(r).is_some() {
        return crate::regexp::regexp_exec(heap, inv, r, &[JsValue::from_str_id(s)]);
    }
    let exec = get(heap, inv, r, "exec")?;
    if heap.is_callable_val(exec) {
        let result = inv.invoke(heap, exec, r, &[JsValue::from_str_id(s)])?;
        if !result.is_object_like() && !result.is_null() {
            return Err(JsError::type_error(
                "RegExp exec method returned something other than an Object or null",
            ));
        }
        return Ok(result);
    }
    if heap.as_regexp(r).is_none() {
        return Err(JsError::type_error(
            "RegExp.prototype.exec called on incompatible receiver",
        ));
    }
    crate::regexp::regexp_exec(heap, inv, r, &[JsValue::from_str_id(s)])
}

/// `ToString(Get(rx, "flags"))`.
fn get_flags(heap: &mut Heap, inv: &mut dyn JsInvoker, rx: JsValue) -> JsResult<String> {
    let flags = get(heap, inv, rx, "flags")?;
    let sid = heap.to_string_checked(inv, flags)?;
    Ok(heap.get_str(sid).to_owned())
}

/// `SpeciesConstructor(o, %RegExp%)`.
fn species_constructor(heap: &mut Heap, inv: &mut dyn JsInvoker, o: JsValue) -> JsResult<JsValue> {
    let k_regexp = heap.intern("RegExp");
    let default = heap
        .regexp_pristine_constructor()
        .or_else(|| heap.get_global(k_regexp))
        .unwrap_or(JsValue::UNDEFINED);
    let c = get(heap, inv, o, "constructor")?;
    if c.is_undefined() {
        return Ok(default);
    }
    if !c.is_object_like() {
        return Err(JsError::type_error("object.constructor is not an object"));
    }
    let k_species = PropKey::Sym(heap.well_known_symbols.species);
    let s = heap.get_prop_key_invoker(inv, c, k_species)?;
    if s.is_nullish() {
        return Ok(default);
    }
    if heap.is_constructor_val(s) {
        return Ok(s);
    }
    Err(JsError::type_error(
        "object.constructor[Symbol.species] is not a constructor",
    ))
}

/// Runs `f` and releases the temporary GC roots that it pushes.
fn scoped<R>(heap: &mut Heap, f: impl FnOnce(&mut Heap) -> JsResult<R>) -> JsResult<R> {
    let mark = heap.temp_roots_mark();
    let res = f(heap);
    heap.truncate_temp_roots(mark);
    res
}

/// The generic `RegExp.prototype.test` after `ToString(S)`.
pub(crate) fn test(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    r: JsValue,
    s: StrId,
) -> JsResult<JsValue> {
    let result = regexp_exec(heap, inv, r, s)?;
    Ok(JsValue::from_bool(!result.is_null()))
}

/// The generic `RegExp.prototype[Symbol.match]` after `ToString(S)`.
pub(crate) fn sym_match(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    rx: JsValue,
    s: StrId,
) -> JsResult<JsValue> {
    scoped(heap, |heap| {
        let flags = get_flags(heap, inv, rx)?;
        if !flags.contains('g') {
            return regexp_exec(heap, inv, rx, s);
        }
        let full_unicode = flags.contains('u') || flags.contains('v');
        set_throw(heap, inv, rx, "lastIndex", JsValue::from_i32(0))?;
        let units: Vec<u16> = heap.get_str(s).encode_utf16().collect();
        let mut out = Vec::new();
        loop {
            let result = regexp_exec(heap, inv, rx, s)?;
            if result.is_null() {
                if out.is_empty() {
                    return Ok(JsValue::NULL);
                }
                return Ok(JsValue::from_arr_id(heap.alloc_array(out)));
            }
            heap.push_temp_root(result);
            let first = get_index(heap, inv, result, 0)?;
            let matched = heap.to_string_checked(inv, first)?;
            heap.push_temp_root(JsValue::from_str_id(matched));
            out.push(JsValue::from_str_id(matched));
            if heap.get_str(matched).is_empty() {
                let last = get(heap, inv, rx, "lastIndex")?;
                let this_index = to_length(heap, inv, last)?;
                let next = advance_string_index(&units, this_index, full_unicode);
                set_throw(
                    heap,
                    inv,
                    rx,
                    "lastIndex",
                    JsValue::from_number(next as f64),
                )?;
            }
        }
    })
}

/// The generic `RegExp.prototype[Symbol.search]` after `ToString(S)`.
pub(crate) fn sym_search(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    rx: JsValue,
    s: StrId,
) -> JsResult<JsValue> {
    scoped(heap, |heap| {
        let previous = get(heap, inv, rx, "lastIndex")?;
        heap.push_temp_root(previous);
        let zero = JsValue::from_i32(0);
        if !heap.same_value(previous, zero) {
            set_throw(heap, inv, rx, "lastIndex", zero)?;
        }
        let result = regexp_exec(heap, inv, rx, s)?;
        heap.push_temp_root(result);
        let current = get(heap, inv, rx, "lastIndex")?;
        if !heap.same_value(current, previous) {
            set_throw(heap, inv, rx, "lastIndex", previous)?;
        }
        if result.is_null() {
            return Ok(JsValue::from_i32(-1));
        }
        get(heap, inv, result, "index")
    })
}

/// The generic `RegExp.prototype[Symbol.replace]` after `ToString(S)` and the
/// conversion of a non-callable replace value to a string.
pub(crate) fn sym_replace(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    rx: JsValue,
    s: StrId,
    replace_value: JsValue,
    template: Option<&[u16]>,
) -> JsResult<JsValue> {
    scoped(heap, |heap| {
        let units: Vec<u16> = heap.get_str(s).encode_utf16().collect();
        let length_s = units.len();
        let flags = get_flags(heap, inv, rx)?;
        let global = flags.contains('g');
        let full_unicode = flags.contains('u') || flags.contains('v');
        if global {
            set_throw(heap, inv, rx, "lastIndex", JsValue::from_i32(0))?;
        }
        let mut results = Vec::new();
        loop {
            let result = regexp_exec(heap, inv, rx, s)?;
            if result.is_null() {
                break;
            }
            heap.push_temp_root(result);
            results.push(result);
            if !global {
                break;
            }
            let first = get_index(heap, inv, result, 0)?;
            let matched = heap.to_string_checked(inv, first)?;
            if heap.get_str(matched).is_empty() {
                let last = get(heap, inv, rx, "lastIndex")?;
                let this_index = to_length(heap, inv, last)?;
                let next = advance_string_index(&units, this_index, full_unicode);
                set_throw(
                    heap,
                    inv,
                    rx,
                    "lastIndex",
                    JsValue::from_number(next as f64),
                )?;
            }
        }

        let mut acc: Vec<u16> = Vec::new();
        let mut next_source_position = 0usize;
        for result in results {
            let len_v = get(heap, inv, result, "length")?;
            let result_length = to_length(heap, inv, len_v)?;
            let n_captures = result_length.saturating_sub(1);
            let first = get_index(heap, inv, result, 0)?;
            let matched = to_units(heap, inv, first)?;
            let index_v = get(heap, inv, result, "index")?;
            let position = to_integer_or_infinity(heap, inv, index_v)?;
            let position = position.clamp(0.0, length_s as f64) as usize;
            let mut captures: Vec<Option<Vec<u16>>> = Vec::new();
            let mut capture_values = Vec::new();
            for n in 1..=n_captures {
                let cap = get_index(heap, inv, result, n)?;
                if cap.is_undefined() {
                    captures.push(None);
                    capture_values.push(JsValue::UNDEFINED);
                } else {
                    let sid = heap.to_string_checked(inv, cap)?;
                    heap.push_temp_root(JsValue::from_str_id(sid));
                    captures.push(Some(heap.get_str(sid).encode_utf16().collect()));
                    capture_values.push(JsValue::from_str_id(sid));
                }
            }
            let named_captures = get(heap, inv, result, "groups")?;
            heap.push_temp_root(named_captures);
            let replacement: Vec<u16> = match template {
                None => {
                    let mut args = Vec::with_capacity(captures.len() + 4);
                    let matched_v = alloc_units(heap, &matched);
                    heap.push_temp_root(matched_v);
                    args.push(matched_v);
                    args.extend(capture_values);
                    args.push(JsValue::from_number(position as f64));
                    args.push(JsValue::from_str_id(s));
                    if !named_captures.is_undefined() {
                        args.push(named_captures);
                    }
                    let repl = inv.invoke(heap, replace_value, JsValue::UNDEFINED, &args)?;
                    to_units(heap, inv, repl)?
                }
                Some(template) => {
                    // `ToObject(namedCaptures)`: `Get` on a primitive reads the
                    // properties of its wrapper object.
                    if named_captures.is_null() {
                        return Err(JsError::type_error(
                            "Cannot convert null match groups to an object",
                        ));
                    }
                    get_substitution(
                        heap,
                        inv,
                        &matched,
                        &units,
                        position,
                        &captures,
                        named_captures,
                        template,
                    )?
                }
            };
            if position >= next_source_position {
                acc.extend_from_slice(&units[next_source_position..position]);
                acc.extend_from_slice(&replacement);
                next_source_position = position + matched.len();
            }
        }
        if next_source_position < length_s {
            acc.extend_from_slice(&units[next_source_position..]);
        }
        Ok(alloc_units(heap, &acc))
    })
}

/// `GetSubstitution(matched, str, position, captures, namedCaptures, replacementTemplate)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_substitution(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    matched: &[u16],
    s: &[u16],
    position: usize,
    captures: &[Option<Vec<u16>>],
    named_captures: JsValue,
    template: &[u16],
) -> JsResult<Vec<u16>> {
    const DOLLAR: u16 = b'$' as u16;
    let is_digit = |u: u16| (b'0' as u16..=b'9' as u16).contains(&u);
    let mut out = Vec::with_capacity(template.len());
    let mut i = 0;
    while i < template.len() {
        let rest = &template[i..];
        if rest[0] != DOLLAR || rest.len() == 1 {
            out.push(rest[0]);
            i += 1;
            continue;
        }
        let next = rest[1];
        if next == DOLLAR {
            out.push(DOLLAR);
            i += 2;
        } else if next == b'`' as u16 {
            out.extend_from_slice(&s[..position.min(s.len())]);
            i += 2;
        } else if next == b'&' as u16 {
            out.extend_from_slice(matched);
            i += 2;
        } else if next == b'\'' as u16 {
            let tail = (position + matched.len()).min(s.len());
            out.extend_from_slice(&s[tail..]);
            i += 2;
        } else if is_digit(next) {
            let mut digit_count = if rest.len() > 2 && is_digit(rest[2]) {
                2
            } else {
                1
            };
            let mut index = (next - b'0' as u16) as usize;
            if digit_count == 2 {
                let two = index * 10 + (rest[2] - b'0' as u16) as usize;
                if two > captures.len() {
                    digit_count = 1;
                } else {
                    index = two;
                }
            }
            let reference = &rest[..1 + digit_count];
            if (1..=captures.len()).contains(&index) {
                if let Some(capture) = &captures[index - 1] {
                    out.extend_from_slice(capture);
                }
            } else {
                out.extend_from_slice(reference);
            }
            i += 1 + digit_count;
        } else if next == b'<' as u16 {
            let gt = rest.iter().position(|&u| u == b'>' as u16);
            match gt {
                Some(gt) if !named_captures.is_undefined() => {
                    let name = String::from_utf16_lossy(&rest[2..gt]);
                    let key = heap.intern(&name);
                    let capture = heap.get_property_invoker(inv, named_captures, key)?;
                    if !capture.is_undefined() {
                        out.extend(to_units(heap, inv, capture)?);
                    }
                    i += gt + 1;
                }
                _ => {
                    out.extend_from_slice(&rest[..2]);
                    i += 2;
                }
            }
        } else {
            out.push(DOLLAR);
            i += 1;
        }
    }
    Ok(out)
}

/// The generic `RegExp.prototype[Symbol.split]` after `ToString(S)`.
pub(crate) fn sym_split(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    rx: JsValue,
    s: StrId,
    limit: JsValue,
) -> JsResult<JsValue> {
    scoped(heap, |heap| {
        let c = species_constructor(heap, inv, rx)?;
        heap.push_temp_root(c);
        let flags = get_flags(heap, inv, rx)?;
        let unicode_matching = flags.contains('u') || flags.contains('v');
        let new_flags = if flags.contains('y') {
            flags
        } else {
            format!("{flags}y")
        };
        let new_flags = JsValue::from_str_id(heap.alloc_string(new_flags));
        heap.push_temp_root(new_flags);
        let splitter = inv.construct_value(heap, c, &[rx, new_flags])?;
        heap.push_temp_root(splitter);
        let lim = if limit.is_undefined() {
            u32::MAX
        } else {
            let n = heap.to_number_checked(inv, limit)?;
            heap.to_uint32_val(JsValue::from_number(n))
        };
        split_with_splitter(heap, inv, splitter, s, lim, unicode_matching)
    })
}

/// The steps of `RegExp.prototype[Symbol.split]` after `ToUint32(limit)`.
pub(crate) fn split_with_splitter(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    splitter: JsValue,
    s: StrId,
    lim: u32,
    unicode_matching: bool,
) -> JsResult<JsValue> {
    scoped(heap, |heap| {
        let mut out = Vec::new();
        if lim == 0 {
            return Ok(JsValue::from_arr_id(heap.alloc_array(out)));
        }
        let units: Vec<u16> = heap.get_str(s).encode_utf16().collect();
        let size = units.len() as u64;
        if size == 0 {
            let z = regexp_exec(heap, inv, splitter, s)?;
            if z.is_null() {
                out.push(JsValue::from_str_id(s));
            }
            return Ok(JsValue::from_arr_id(heap.alloc_array(out)));
        }
        let mut p = 0u64;
        let mut q = p;
        while q < size {
            set_throw(
                heap,
                inv,
                splitter,
                "lastIndex",
                JsValue::from_number(q as f64),
            )?;
            let z = regexp_exec(heap, inv, splitter, s)?;
            if z.is_null() {
                q = advance_string_index(&units, q, unicode_matching);
                continue;
            }
            heap.push_temp_root(z);
            let last = get(heap, inv, splitter, "lastIndex")?;
            let e = to_length(heap, inv, last)?.min(size);
            if e == p {
                q = advance_string_index(&units, q, unicode_matching);
                continue;
            }
            let t = alloc_units(heap, &units[p as usize..q as usize]);
            heap.push_temp_root(t);
            out.push(t);
            if out.len() as u64 == u64::from(lim) {
                return Ok(JsValue::from_arr_id(heap.alloc_array(out)));
            }
            p = e;
            let len_v = get(heap, inv, z, "length")?;
            let n_captures = to_length(heap, inv, len_v)?.saturating_sub(1);
            for i in 1..=n_captures {
                let cap = get_index(heap, inv, z, i)?;
                heap.push_temp_root(cap);
                out.push(cap);
                if out.len() as u64 == u64::from(lim) {
                    return Ok(JsValue::from_arr_id(heap.alloc_array(out)));
                }
            }
            q = p;
        }
        let t = alloc_units(heap, &units[p as usize..]);
        out.push(t);
        Ok(JsValue::from_arr_id(heap.alloc_array(out)))
    })
}

/// The generic `RegExp.prototype[Symbol.matchAll]` after `ToString(S)`.
///
/// Returns the matcher, and whether it is global and full-Unicode.
pub(crate) fn match_all_matcher(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    r: JsValue,
) -> JsResult<(JsValue, bool, bool)> {
    let mark = heap.temp_roots_mark();
    let res = (|| {
        let c = species_constructor(heap, inv, r)?;
        heap.push_temp_root(c);
        let flags = get_flags(heap, inv, r)?;
        let flags_v = JsValue::from_str_id(heap.alloc_string(flags.clone()));
        heap.push_temp_root(flags_v);
        let matcher = inv.construct_value(heap, c, &[r, flags_v])?;
        heap.push_temp_root(matcher);
        let last = get(heap, inv, r, "lastIndex")?;
        let last_index = to_length(heap, inv, last)?;
        set_throw(
            heap,
            inv,
            matcher,
            "lastIndex",
            JsValue::from_number(last_index as f64),
        )?;
        let global = flags.contains('g');
        let full_unicode = flags.contains('u') || flags.contains('v');
        Ok((matcher, global, full_unicode))
    })();
    heap.truncate_temp_roots(mark);
    res
}

/// One step of `%RegExpStringIteratorPrototype%.next`. Returns `None` when the
/// iterator is done.
pub(crate) fn match_all_step(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    matcher: JsValue,
    s: StrId,
    global: bool,
    full_unicode: bool,
) -> JsResult<(Option<JsValue>, bool)> {
    scoped(heap, |heap| {
        let result = regexp_exec(heap, inv, matcher, s)?;
        if result.is_null() {
            return Ok((None, true));
        }
        if !global {
            return Ok((Some(result), true));
        }
        heap.push_temp_root(result);
        let first = get_index(heap, inv, result, 0)?;
        let matched = heap.to_string_checked(inv, first)?;
        if heap.get_str(matched).is_empty() {
            let last = get(heap, inv, matcher, "lastIndex")?;
            let this_index = to_length(heap, inv, last)?;
            let next = crate::regexp::advance_heap_string_index(heap, s, this_index, full_unicode);
            set_throw(
                heap,
                inv,
                matcher,
                "lastIndex",
                JsValue::from_number(next as f64),
            )?;
        }
        Ok((Some(result), false))
    })
}

/// `%RegExpStringIteratorPrototype%.next` for an iterator that the generic
/// `RegExp.prototype[Symbol.matchAll]` created. Returns the value and `done`.
pub(crate) fn step_iterator(
    heap: &mut Heap,
    inv: &mut dyn JsInvoker,
    oid: ObjId,
) -> JsResult<(JsValue, bool)> {
    let Some(ExoticObject::RegExpStringIterator(state)) = heap.get_object(oid).exotic() else {
        return Ok((JsValue::UNDEFINED, true));
    };
    if state.done {
        return Ok((JsValue::UNDEFINED, true));
    }
    let (matcher, s, global, full_unicode) = (
        state.matcher,
        state.string,
        state.global,
        state.full_unicode,
    );
    let mark = heap.push_gc_root(JsValue::from_obj_id(oid));
    let step = match (matcher.as_obj_id(), heap.regexp_with_builtin_exec(matcher)) {
        (Some(matcher), Some(compiled)) => crate::regexp::match_all_step_builtin(
            heap,
            inv,
            matcher,
            &compiled,
            s,
            global,
            full_unicode,
        ),
        _ => match_all_step(heap, inv, matcher, s, global, full_unicode),
    };
    heap.truncate_gc_roots(mark);
    // An exception does not set `[[Done]]`: a later call runs `exec` again.
    let finished = matches!(step, Ok((_, true)));
    if finished
        && let Some(ExoticObject::RegExpStringIterator(state)) =
            heap.get_object_mut(oid).exotic_mut()
    {
        state.done = true;
    }
    match step? {
        (Some(m), _) => Ok((m, false)),
        (None, _) => Ok((JsValue::UNDEFINED, true)),
    }
}

/// `IsRegExp(argument)`.
pub(crate) fn is_regexp(heap: &mut Heap, inv: &mut dyn JsInvoker, v: JsValue) -> JsResult<bool> {
    if !v.is_object_like() {
        return Ok(false);
    }
    let k_match = PropKey::Sym(heap.well_known_symbols.match_sym);
    let matcher = heap.get_prop_key_invoker(inv, v, k_match)?;
    if !matcher.is_undefined() {
        return Ok(heap.to_boolean(matcher));
    }
    Ok(heap.as_regexp(v).is_some())
}
