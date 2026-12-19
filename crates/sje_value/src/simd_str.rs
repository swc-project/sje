//! SIMD-accelerated string and byte kernels built on `fearless_simd`.

#![deny(unsafe_code)]

use std::mem::MaybeUninit;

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
    let quad = lanes * 4;
    let zero_u8 = S::u8s::splat(simd, 0);
    let zero_i8 = S::i8s::splat(simd, 0);
    let mut blocks = bytes.chunks_exact(quad * 16);
    for block in &mut blocks {
        let mut acc0 = zero_u8;
        let mut acc1 = zero_u8;
        let mut acc2 = zero_u8;
        let mut acc3 = zero_u8;
        for chunk in block.chunks_exact(quad) {
            acc0 |= S::u8s::from_slice(simd, &chunk[..lanes]);
            acc1 |= S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
            acc2 |= S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
            acc3 |= S::u8s::from_slice(simd, &chunk[lanes * 3..]);
        }
        if ((acc0 | acc1) | (acc2 | acc3))
            .cast_signed()
            .simd_lt(zero_i8)
            .any_true()
        {
            return false;
        }
    }
    let mut acc0 = zero_u8;
    let mut acc1 = zero_u8;
    let mut acc2 = zero_u8;
    let mut acc3 = zero_u8;
    let mut quad_chunks = blocks.remainder().chunks_exact(quad);
    for chunk in &mut quad_chunks {
        acc0 |= S::u8s::from_slice(simd, &chunk[..lanes]);
        acc1 |= S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
        acc2 |= S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
        acc3 |= S::u8s::from_slice(simd, &chunk[lanes * 3..]);
    }
    let mut chunks = quad_chunks.remainder().chunks_exact(lanes);
    for chunk in &mut chunks {
        acc0 |= S::u8s::from_slice(simd, chunk);
    }
    if ((acc0 | acc1) | (acc2 | acc3))
        .cast_signed()
        .simd_lt(zero_i8)
        .any_true()
    {
        return false;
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
    let quad = lanes * 4;
    let target = S::u8s::splat(simd, needle);
    let mut offset = 0;
    let mut quad_chunks = haystack.chunks_exact(quad);
    for chunk in &mut quad_chunks {
        let m0 = S::u8s::from_slice(simd, &chunk[..lanes]).simd_eq(target);
        let m1 = S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]).simd_eq(target);
        let m2 = S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]).simd_eq(target);
        let m3 = S::u8s::from_slice(simd, &chunk[lanes * 3..]).simd_eq(target);
        if ((m0 | m1) | (m2 | m3)).any_true() {
            let b0 = m0.to_bitmask();
            if b0 != 0 {
                return Some(offset + b0.trailing_zeros() as usize);
            }
            let b1 = m1.to_bitmask();
            if b1 != 0 {
                return Some(offset + lanes + b1.trailing_zeros() as usize);
            }
            let b2 = m2.to_bitmask();
            if b2 != 0 {
                return Some(offset + lanes * 2 + b2.trailing_zeros() as usize);
            }
            let b3 = m3.to_bitmask();
            return Some(offset + lanes * 3 + b3.trailing_zeros() as usize);
        }
        offset += quad;
    }
    let mut chunks = quad_chunks.remainder().chunks_exact(lanes);
    for chunk in &mut chunks {
        let m = S::u8s::from_slice(simd, chunk).simd_eq(target);
        if m.any_true() {
            return Some(offset + m.to_bitmask().trailing_zeros() as usize);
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
fn verify_needle_candidates<S: Simd>(
    haystack: &[u8],
    needle: &[u8],
    base: usize,
    mask: S::mask8s,
) -> Option<usize> {
    let mut bits = mask.to_bitmask();
    if bits == 0 {
        return None;
    }
    let nlen = needle.len();
    while bits != 0 {
        let cand = base + bits.trailing_zeros() as usize;
        if nlen == 2
            || (haystack[cand + nlen - 2] == needle[nlen - 2]
                && haystack[cand + 1..cand + nlen - 2] == needle[1..nlen - 2])
        {
            return Some(cand);
        }
        bits &= bits - 1;
    }
    None
}

#[inline(always)]
fn find_bytes_simd<S: Simd>(simd: S, haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let lanes = S::u8s::LEN;
    let quad = lanes * 4;
    let nlen = needle.len();
    let num_starts = haystack.len() - nlen + 1;
    let first = S::u8s::splat(simd, needle[0]);
    let last = S::u8s::splat(simd, needle[nlen - 1]);

    let first_slice = &haystack[..num_starts];
    let last_slice = &haystack[nlen - 1..];

    let mut pos = 0;
    let mut f_quads = first_slice.chunks_exact(quad);
    let mut l_quads = last_slice.chunks_exact(quad);
    for (fc, lc) in (&mut f_quads).zip(&mut l_quads) {
        let m0 = S::u8s::from_slice(simd, &fc[..lanes]).simd_eq(first)
            & S::u8s::from_slice(simd, &lc[..lanes]).simd_eq(last);
        let m1 = S::u8s::from_slice(simd, &fc[lanes..lanes * 2]).simd_eq(first)
            & S::u8s::from_slice(simd, &lc[lanes..lanes * 2]).simd_eq(last);
        let m2 = S::u8s::from_slice(simd, &fc[lanes * 2..lanes * 3]).simd_eq(first)
            & S::u8s::from_slice(simd, &lc[lanes * 2..lanes * 3]).simd_eq(last);
        let m3 = S::u8s::from_slice(simd, &fc[lanes * 3..]).simd_eq(first)
            & S::u8s::from_slice(simd, &lc[lanes * 3..]).simd_eq(last);
        if ((m0 | m1) | (m2 | m3)).any_true() {
            if let Some(found) = verify_needle_candidates::<S>(haystack, needle, pos, m0) {
                return Some(found);
            }
            if let Some(found) = verify_needle_candidates::<S>(haystack, needle, pos + lanes, m1) {
                return Some(found);
            }
            if let Some(found) =
                verify_needle_candidates::<S>(haystack, needle, pos + lanes * 2, m2)
            {
                return Some(found);
            }
            if let Some(found) =
                verify_needle_candidates::<S>(haystack, needle, pos + lanes * 3, m3)
            {
                return Some(found);
            }
        }
        pos += quad;
    }

    let mut f_chunks = f_quads.remainder().chunks_exact(lanes);
    let mut l_chunks = l_quads.remainder().chunks_exact(lanes);
    for (fc, lc) in (&mut f_chunks).zip(&mut l_chunks) {
        let m = S::u8s::from_slice(simd, fc).simd_eq(first)
            & S::u8s::from_slice(simd, lc).simd_eq(last);
        if m.any_true()
            && let Some(found) = verify_needle_candidates::<S>(haystack, needle, pos, m)
        {
            return Some(found);
        }
        pos += lanes;
    }

    while pos < num_starts {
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
    let quad = lanes * 4;
    let target = S::u8s::splat(simd, needle);
    let zero = S::u8s::splat(simd, 0);
    let mut count = 0usize;

    // Each u8 lane of acc0..acc3 accumulates at most 255 matches per block.
    // Pairwise widening into u16 yields <= 510 per lane; summing all 4 gives
    // <= 2040 per lane, so even 32 u16 lanes (512-bit SIMD) sum to <= 65_280 <= u16::MAX.
    let quad_bytes = haystack.len() - (haystack.len() % quad);
    let (quad_part, tail) = haystack.split_at(quad_bytes);
    for block in quad_part.chunks(quad * 255) {
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        for chunk in block.chunks_exact(quad) {
            let v0 = S::u8s::from_slice(simd, &chunk[..lanes]);
            let v1 = S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
            let v2 = S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
            let v3 = S::u8s::from_slice(simd, &chunk[lanes * 3..]);
            acc0 -= v0.simd_eq(target).to_vector().cast_unsigned();
            acc1 -= v1.simd_eq(target).to_vector().cast_unsigned();
            acc2 -= v2.simd_eq(target).to_vector().cast_unsigned();
            acc3 -= v3.simd_eq(target).to_vector().cast_unsigned();
        }
        let sum16 = (acc0.pairwise_widening_add() + acc1.pairwise_widening_add())
            + (acc2.pairwise_widening_add() + acc3.pairwise_widening_add());
        count += sum16.reduce_sum() as usize;
    }

    // Remaining < 4 single vectors plus scalar tail.
    let mut chunks = tail.chunks_exact(lanes);
    if tail.len() >= lanes {
        let mut acc = zero;
        for chunk in &mut chunks {
            let v = S::u8s::from_slice(simd, chunk);
            acc -= v.simd_eq(target).to_vector().cast_unsigned();
        }
        count += acc.pairwise_widening_add().reduce_sum() as usize;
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

/// Writes a SIMD byte vector into uninitialized output memory at `dst`.
///
/// # Safety
/// `dst` must be valid for writes of `S::u8s::LEN` bytes.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn write_vec_uninit<S: Simd>(v: S::u8s, dst: *mut MaybeUninit<u8>) {
    type Lanes<S> = <<S as Simd>::u8s as SimdBase<S>>::Array;
    const {
        assert!(size_of::<Lanes<S>>() == S::u8s::LEN);
    }
    // SAFETY: Caller guarantees `dst` is valid for writes of `S::u8s::LEN` bytes,
    // which equals `size_of::<Lanes<S>>()`. `write_unaligned` does not require
    // alignment or initialized destination memory.
    unsafe {
        dst.cast::<Lanes<S>>().write_unaligned(v.to_array());
    }
}

/// Converts ASCII uppercase bytes (`A..=Z`) to lowercase in bulk.
pub fn to_ascii_lowercase(input: &[u8]) -> Vec<u8> {
    if input.len() < 16 {
        return input.iter().map(u8::to_ascii_lowercase).collect();
    }
    let mut out = Vec::with_capacity(input.len());
    let spare = &mut out.spare_capacity_mut()[..input.len()];
    dispatch!(level(), simd => to_ascii_lowercase_simd(simd, input, spare));
    // SAFETY: `to_ascii_lowercase_simd` writes every byte of `spare`, which has
    // exact length `input.len()` within `out`'s allocated capacity.
    #[allow(unsafe_code)]
    unsafe {
        out.set_len(input.len());
    }
    out
}

#[inline(always)]
fn to_ascii_lowercase_simd<S: Simd>(simd: S, input: &[u8], out: &mut [MaybeUninit<u8>]) {
    assert_eq!(input.len(), out.len());
    let lanes = S::u8s::LEN;
    let quad = lanes * 4;
    let bias = S::u8s::splat(simd, 128u8.wrapping_sub(b'A'));
    let limit = S::i8s::splat(simd, -128 + 26);
    let delta = S::u8s::splat(simd, 0x20);

    let mut in_quads = input.chunks_exact(quad);
    let mut dst_ptr = out.as_mut_ptr();
    for src in &mut in_quads {
        let v0 = S::u8s::from_slice(simd, &src[..lanes]);
        let v1 = S::u8s::from_slice(simd, &src[lanes..lanes * 2]);
        let v2 = S::u8s::from_slice(simd, &src[lanes * 2..lanes * 3]);
        let v3 = S::u8s::from_slice(simd, &src[lanes * 3..]);

        let m0 = (v0 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        let m1 = (v1 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        let m2 = (v2 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        let m3 = (v3 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();

        // SAFETY: `input.len() == out.len()`, and each `src` chunk covers `quad = lanes * 4`
        // bytes, so `dst_ptr..dst_ptr.add(quad)` stays within `out`.
        #[allow(unsafe_code)]
        unsafe {
            write_vec_uninit::<S>(v0 | (m0 & delta), dst_ptr);
            write_vec_uninit::<S>(v1 | (m1 & delta), dst_ptr.add(lanes));
            write_vec_uninit::<S>(v2 | (m2 & delta), dst_ptr.add(lanes * 2));
            write_vec_uninit::<S>(v3 | (m3 & delta), dst_ptr.add(lanes * 3));
            dst_ptr = dst_ptr.add(quad);
        }
    }

    let mut in_chunks = in_quads.remainder().chunks_exact(lanes);
    for src in &mut in_chunks {
        let v = S::u8s::from_slice(simd, src);
        let m = (v + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        // SAFETY: `input.len() == out.len()`, and each `src` chunk covers `lanes` bytes
        // of the remainder, so `dst_ptr..dst_ptr.add(lanes)` stays within `out`.
        #[allow(unsafe_code)]
        unsafe {
            write_vec_uninit::<S>(v | (m & delta), dst_ptr);
            dst_ptr = dst_ptr.add(lanes);
        }
    }
    for &b in in_chunks.remainder() {
        // SAFETY: `input.len() == out.len()`, so one byte remains in `out` for each
        // byte in `in_chunks.remainder()`.
        #[allow(unsafe_code)]
        unsafe {
            dst_ptr.write(MaybeUninit::new(b.to_ascii_lowercase()));
            dst_ptr = dst_ptr.add(1);
        }
    }
}

/// Converts ASCII lowercase bytes (`a..=z`) to uppercase in bulk.
pub fn to_ascii_uppercase(input: &[u8]) -> Vec<u8> {
    if input.len() < 16 {
        return input.iter().map(u8::to_ascii_uppercase).collect();
    }
    let mut out = Vec::with_capacity(input.len());
    let spare = &mut out.spare_capacity_mut()[..input.len()];
    dispatch!(level(), simd => to_ascii_uppercase_simd(simd, input, spare));
    // SAFETY: `to_ascii_uppercase_simd` writes every byte of `spare`, which has
    // exact length `input.len()` within `out`'s allocated capacity.
    #[allow(unsafe_code)]
    unsafe {
        out.set_len(input.len());
    }
    out
}

#[inline(always)]
fn to_ascii_uppercase_simd<S: Simd>(simd: S, input: &[u8], out: &mut [MaybeUninit<u8>]) {
    assert_eq!(input.len(), out.len());
    let lanes = S::u8s::LEN;
    let quad = lanes * 4;
    let bias = S::u8s::splat(simd, 128u8.wrapping_sub(b'a'));
    let limit = S::i8s::splat(simd, -128 + 26);
    let delta = S::u8s::splat(simd, 0x20);

    let mut in_quads = input.chunks_exact(quad);
    let mut dst_ptr = out.as_mut_ptr();
    for src in &mut in_quads {
        let v0 = S::u8s::from_slice(simd, &src[..lanes]);
        let v1 = S::u8s::from_slice(simd, &src[lanes..lanes * 2]);
        let v2 = S::u8s::from_slice(simd, &src[lanes * 2..lanes * 3]);
        let v3 = S::u8s::from_slice(simd, &src[lanes * 3..]);

        let m0 = (v0 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        let m1 = (v1 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        let m2 = (v2 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        let m3 = (v3 + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();

        // SAFETY: `input.len() == out.len()`, and each `src` chunk covers `quad = lanes * 4`
        // bytes, so `dst_ptr..dst_ptr.add(quad)` stays within `out`.
        #[allow(unsafe_code)]
        unsafe {
            write_vec_uninit::<S>(v0 ^ (m0 & delta), dst_ptr);
            write_vec_uninit::<S>(v1 ^ (m1 & delta), dst_ptr.add(lanes));
            write_vec_uninit::<S>(v2 ^ (m2 & delta), dst_ptr.add(lanes * 2));
            write_vec_uninit::<S>(v3 ^ (m3 & delta), dst_ptr.add(lanes * 3));
            dst_ptr = dst_ptr.add(quad);
        }
    }

    let mut in_chunks = in_quads.remainder().chunks_exact(lanes);
    for src in &mut in_chunks {
        let v = S::u8s::from_slice(simd, src);
        let m = (v + bias)
            .cast_signed()
            .simd_lt(limit)
            .to_vector()
            .cast_unsigned();
        // SAFETY: `input.len() == out.len()`, and each `src` chunk covers `lanes` bytes
        // of the remainder, so `dst_ptr..dst_ptr.add(lanes)` stays within `out`.
        #[allow(unsafe_code)]
        unsafe {
            write_vec_uninit::<S>(v ^ (m & delta), dst_ptr);
            dst_ptr = dst_ptr.add(lanes);
        }
    }
    for &b in in_chunks.remainder() {
        // SAFETY: `input.len() == out.len()`, so one byte remains in `out` for each
        // byte in `in_chunks.remainder()`.
        #[allow(unsafe_code)]
        unsafe {
            dst_ptr.write(MaybeUninit::new(b.to_ascii_uppercase()));
            dst_ptr = dst_ptr.add(1);
        }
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
    let quad = lanes * 4;
    let ctrl = S::u8s::splat(simd, 0x20);
    let quote = S::u8s::splat(simd, b'"');
    let slash = S::u8s::splat(simd, b'\\');
    let false_mask = S::mask8s::splat(simd, false);

    let mut blocks = input.chunks_exact(quad * 16);
    for block in &mut blocks {
        let mut min0 = ctrl;
        let mut min1 = ctrl;
        let mut min2 = ctrl;
        let mut min3 = ctrl;
        let mut hit0 = false_mask;
        let mut hit1 = false_mask;
        for chunk in block.chunks_exact(quad) {
            let v0 = S::u8s::from_slice(simd, &chunk[..lanes]);
            min0 = min0.min(v0);
            let h0 = v0.simd_eq(quote) | v0.simd_eq(slash);

            let v1 = S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
            min1 = min1.min(v1);
            hit0 |= h0 | (v1.simd_eq(quote) | v1.simd_eq(slash));

            let v2 = S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
            min2 = min2.min(v2);
            let h2 = v2.simd_eq(quote) | v2.simd_eq(slash);

            let v3 = S::u8s::from_slice(simd, &chunk[lanes * 3..]);
            min3 = min3.min(v3);
            hit1 |= h2 | (v3.simd_eq(quote) | v3.simd_eq(slash));
        }
        if (min0.min(min1).min(min2.min(min3)).simd_lt(ctrl) | hit0 | hit1).any_true() {
            return true;
        }
    }

    let rem = blocks.remainder();
    let tail = if rem.len() >= lanes {
        let mut min0 = ctrl;
        let mut min1 = ctrl;
        let mut min2 = ctrl;
        let mut min3 = ctrl;
        let mut hit0 = false_mask;
        let mut hit1 = false_mask;
        let mut quad_chunks = rem.chunks_exact(quad);
        for chunk in &mut quad_chunks {
            let v0 = S::u8s::from_slice(simd, &chunk[..lanes]);
            min0 = min0.min(v0);
            let h0 = v0.simd_eq(quote) | v0.simd_eq(slash);

            let v1 = S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
            min1 = min1.min(v1);
            hit0 |= h0 | (v1.simd_eq(quote) | v1.simd_eq(slash));

            let v2 = S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
            min2 = min2.min(v2);
            let h2 = v2.simd_eq(quote) | v2.simd_eq(slash);

            let v3 = S::u8s::from_slice(simd, &chunk[lanes * 3..]);
            min3 = min3.min(v3);
            hit1 |= h2 | (v3.simd_eq(quote) | v3.simd_eq(slash));
        }
        let mut chunks = quad_chunks.remainder().chunks_exact(lanes);
        for chunk in &mut chunks {
            let v = S::u8s::from_slice(simd, chunk);
            min0 = min0.min(v);
            hit0 |= v.simd_eq(quote) | v.simd_eq(slash);
        }
        if (min0.min(min1).min(min2.min(min3)).simd_lt(ctrl) | hit0 | hit1).any_true() {
            return true;
        }
        chunks.remainder()
    } else {
        rem
    };

    tail.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\')
}
