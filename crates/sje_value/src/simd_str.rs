//! SIMD-accelerated string and byte kernels built on `fearless_simd`.

#![deny(unsafe_code)]

use fearless_simd::{Level, Simd, dispatch, prelude::*};

#[inline]
fn level() -> Level {
    Level::new()
}

/// Returns `true` if every byte in `bytes` is valid 7-bit ASCII (`< 0x80`).
#[inline]
pub fn is_ascii(bytes: &[u8]) -> bool {
    if bytes.len() < 16 {
        return bytes.iter().all(|&b| b < 0x80);
    }
    dispatch!(level(), simd => is_ascii_simd(simd, bytes))
}

#[inline(always)]
fn is_ascii_simd<S: Simd>(simd: S, bytes: &[u8]) -> bool {
    let lanes = S::u8s::LEN;
    let hi = S::u8s::splat(simd, 0x80);
    let zero = S::u8s::splat(simd, 0);
    let mut chunks = bytes.chunks_exact(lanes);
    for chunk in &mut chunks {
        let v = S::u8s::from_slice(simd, chunk);
        if (v & hi).simd_ne(zero).any_true() {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b < 0x80)
}

/// Finds the first index of `needle` in `haystack`.
#[inline]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    if haystack.len() < 16 {
        return haystack.iter().position(|&b| b == needle);
    }
    dispatch!(level(), simd => find_byte_simd(simd, haystack, needle))
}

#[inline(always)]
fn find_byte_simd<S: Simd>(simd: S, haystack: &[u8], needle: u8) -> Option<usize> {
    let lanes = S::u8s::LEN;
    let target = S::u8s::splat(simd, needle);
    let mut offset = 0;
    let mut chunks = haystack.chunks_exact(lanes);
    for chunk in &mut chunks {
        let v = S::u8s::from_slice(simd, chunk);
        let bits = v.simd_eq(target).to_bitmask();
        if bits != 0 {
            return Some(offset + bits.trailing_zeros() as usize);
        }
        offset += lanes;
    }
    chunks
        .remainder()
        .iter()
        .position(|&b| b == needle)
        .map(|i| offset + i)
}

/// Finds the first occurrence of `needle` inside `haystack` using a
/// first-and-last-byte SIMD prefilter.
#[inline]
pub fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    if needle.len() == 1 {
        return find_byte(haystack, needle[0]);
    }
    if haystack.len() < 32 {
        return haystack
            .windows(needle.len())
            .position(|window| window == needle);
    }
    dispatch!(level(), simd => find_bytes_simd(simd, haystack, needle))
}

#[inline(always)]
fn find_bytes_simd<S: Simd>(simd: S, haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let lanes = S::u8s::LEN;
    let nlen = needle.len();
    let max_start = haystack.len() - nlen;
    let first = S::u8s::splat(simd, needle[0]);
    let last = S::u8s::splat(simd, needle[nlen - 1]);
    let mid = &needle[1..nlen - 1];

    let mut pos = 0;
    while pos + lanes <= max_start + 1 {
        let v_first = S::u8s::from_slice(simd, &haystack[pos..pos + lanes]);
        let v_last = S::u8s::from_slice(simd, &haystack[pos + nlen - 1..pos + nlen - 1 + lanes]);
        let mut bits = (v_first.simd_eq(first) & v_last.simd_eq(last)).to_bitmask();
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let cand = pos + tz;
            if &haystack[cand + 1..cand + nlen - 1] == mid {
                return Some(cand);
            }
            bits &= bits - 1;
        }
        pos += lanes;
    }
    while pos <= max_start {
        if &haystack[pos..pos + nlen] == needle {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

/// Counts occurrences of `needle` in `haystack`.
#[inline]
pub fn count_byte(haystack: &[u8], needle: u8) -> usize {
    if haystack.len() < 16 {
        return haystack.iter().filter(|&&b| b == needle).count();
    }
    dispatch!(level(), simd => count_byte_simd(simd, haystack, needle))
}

#[inline(always)]
fn count_byte_simd<S: Simd>(simd: S, haystack: &[u8], needle: u8) -> usize {
    let lanes = S::u8s::LEN;
    let target = S::u8s::splat(simd, needle);
    let mut count = 0usize;
    let mut chunks = haystack.chunks_exact(lanes);
    for chunk in &mut chunks {
        let v = S::u8s::from_slice(simd, chunk);
        count += v.simd_eq(target).to_bitmask().count_ones() as usize;
    }
    count += chunks.remainder().iter().filter(|&&b| b == needle).count();
    count
}

/// Calls `f` with the byte index of each occurrence of `needle` in `haystack`,
/// in ascending order. Iteration stops early when `f` returns `false`.
#[inline]
pub fn for_each_byte(haystack: &[u8], needle: u8, mut f: impl FnMut(usize) -> bool) {
    if haystack.len() < 16 {
        for (i, &b) in haystack.iter().enumerate() {
            if b == needle && !f(i) {
                return;
            }
        }
        return;
    }
    dispatch!(level(), simd => for_each_byte_simd(simd, haystack, needle, &mut f));
}

#[inline(always)]
fn for_each_byte_simd<S: Simd>(
    simd: S,
    haystack: &[u8],
    needle: u8,
    mut f: impl FnMut(usize) -> bool,
) {
    let lanes = S::u8s::LEN;
    let target = S::u8s::splat(simd, needle);
    let mut offset = 0;
    let mut chunks = haystack.chunks_exact(lanes);
    for chunk in &mut chunks {
        let v = S::u8s::from_slice(simd, chunk);
        let mut bits = v.simd_eq(target).to_bitmask();
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            if !f(offset + tz) {
                return;
            }
            bits &= bits - 1;
        }
        offset += lanes;
    }
    for (i, &b) in chunks.remainder().iter().enumerate() {
        if b == needle && !f(offset + i) {
            return;
        }
    }
}

/// Converts ASCII uppercase bytes (`A..=Z`) to lowercase in bulk.
pub fn to_ascii_lowercase(input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; input.len()];
    if input.len() < 16 {
        for (dst, &b) in out.iter_mut().zip(input) {
            *dst = b.to_ascii_lowercase();
        }
        return out;
    }
    dispatch!(level(), simd => to_ascii_lowercase_simd(simd, input, &mut out));
    out
}

#[inline(always)]
fn to_ascii_lowercase_simd<S: Simd>(simd: S, input: &[u8], out: &mut [u8]) {
    let lanes = S::u8s::LEN;
    let lo = S::u8s::splat(simd, b'A');
    let hi = S::u8s::splat(simd, b'Z');
    let delta = S::u8s::splat(simd, 0x20);
    let mut in_chunks = input.chunks_exact(lanes);
    let mut out_chunks = out.chunks_exact_mut(lanes);
    for (src, dst) in (&mut in_chunks).zip(&mut out_chunks) {
        let v = S::u8s::from_slice(simd, src);
        let is_upper = v.simd_ge(lo) & v.simd_le(hi);
        let lowered = is_upper.select(v | delta, v);
        lowered.store_slice(dst);
    }
    for (dst, &b) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(in_chunks.remainder())
    {
        *dst = b.to_ascii_lowercase();
    }
}

/// Converts ASCII lowercase bytes (`a..=z`) to uppercase in bulk.
pub fn to_ascii_uppercase(input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; input.len()];
    if input.len() < 16 {
        for (dst, &b) in out.iter_mut().zip(input) {
            *dst = b.to_ascii_uppercase();
        }
        return out;
    }
    dispatch!(level(), simd => to_ascii_uppercase_simd(simd, input, &mut out));
    out
}

#[inline(always)]
fn to_ascii_uppercase_simd<S: Simd>(simd: S, input: &[u8], out: &mut [u8]) {
    let lanes = S::u8s::LEN;
    let lo = S::u8s::splat(simd, b'a');
    let hi = S::u8s::splat(simd, b'z');
    let mask = S::u8s::splat(simd, !0x20u8);
    let mut in_chunks = input.chunks_exact(lanes);
    let mut out_chunks = out.chunks_exact_mut(lanes);
    for (src, dst) in (&mut in_chunks).zip(&mut out_chunks) {
        let v = S::u8s::from_slice(simd, src);
        let is_lower = v.simd_ge(lo) & v.simd_le(hi);
        let uppered = is_lower.select(v & mask, v);
        uppered.store_slice(dst);
    }
    for (dst, &b) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(in_chunks.remainder())
    {
        *dst = b.to_ascii_uppercase();
    }
}

/// Returns `true` if `input` contains any byte that must be escaped in a JSON
/// string (`< 0x20`, `'"'`, or `'\\'`).
#[inline]
pub fn needs_json_escape(input: &[u8]) -> bool {
    if input.len() < 16 {
        return input.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\');
    }
    dispatch!(level(), simd => needs_json_escape_simd(simd, input))
}

#[inline(always)]
fn needs_json_escape_simd<S: Simd>(simd: S, input: &[u8]) -> bool {
    let lanes = S::u8s::LEN;
    let ctrl = S::u8s::splat(simd, 0x20);
    let quote = S::u8s::splat(simd, b'"');
    let slash = S::u8s::splat(simd, b'\\');
    let mut chunks = input.chunks_exact(lanes);
    for chunk in &mut chunks {
        let v = S::u8s::from_slice(simd, chunk);
        let hit = v.simd_lt(ctrl) | v.simd_eq(quote) | v.simd_eq(slash);
        if hit.any_true() {
            return true;
        }
    }
    chunks
        .remainder()
        .iter()
        .any(|&b| b < 0x20 || b == b'"' || b == b'\\')
}
