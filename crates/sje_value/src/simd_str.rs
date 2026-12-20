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
    if bytes.len() < lanes {
        return bytes.iter().all(|&b| b < 0x80);
    }
    let quad = lanes * 4;
    let zero_i8 = S::i8s::splat(simd, 0);

    if bytes.len() < quad {
        let mut acc = S::u8s::from_slice(simd, &bytes[..lanes]);
        let mut chunks = bytes[lanes..].chunks_exact(lanes);
        for chunk in &mut chunks {
            acc |= S::u8s::from_slice(simd, chunk);
        }
        if !chunks.remainder().is_empty() {
            acc |= S::u8s::from_slice(simd, &bytes[bytes.len() - lanes..]);
        }
        return !acc.cast_signed().simd_lt(zero_i8).any_true();
    }

    // Check the first `quad` bytes before entering wide blocks so early
    // non-ASCII inputs exit without scanning a full block.
    let p0 = S::u8s::from_slice(simd, &bytes[..lanes]);
    let p1 = S::u8s::from_slice(simd, &bytes[lanes..lanes * 2]);
    let p2 = S::u8s::from_slice(simd, &bytes[lanes * 2..lanes * 3]);
    let p3 = S::u8s::from_slice(simd, &bytes[lanes * 3..quad]);
    if ((p0 | p1) | (p2 | p3))
        .cast_signed()
        .simd_lt(zero_i8)
        .any_true()
    {
        return false;
    }

    let rest = &bytes[quad..];
    if rest.is_empty() {
        return true;
    }

    // Bitwise OR is monotone on bit 7, so `acc0..acc7` never need resetting
    // between blocks: if a block passes, every lane still has bit 7 cleared.
    let oct = lanes * 8;
    let zero_u8 = S::u8s::splat(simd, 0);
    let mut acc0 = zero_u8;
    let mut acc1 = zero_u8;
    let mut acc2 = zero_u8;
    let mut acc3 = zero_u8;
    let mut acc4 = zero_u8;
    let mut acc5 = zero_u8;
    let mut acc6 = zero_u8;
    let mut acc7 = zero_u8;

    let mut blocks = rest.chunks_exact(oct * 32);
    for block in &mut blocks {
        for chunk in block.chunks_exact(oct) {
            acc0 |= S::u8s::from_slice(simd, &chunk[..lanes]);
            acc1 |= S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
            acc2 |= S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
            acc3 |= S::u8s::from_slice(simd, &chunk[lanes * 3..lanes * 4]);
            acc4 |= S::u8s::from_slice(simd, &chunk[lanes * 4..lanes * 5]);
            acc5 |= S::u8s::from_slice(simd, &chunk[lanes * 5..lanes * 6]);
            acc6 |= S::u8s::from_slice(simd, &chunk[lanes * 6..lanes * 7]);
            acc7 |= S::u8s::from_slice(simd, &chunk[lanes * 7..]);
        }
        let any = ((acc0 | acc1) | (acc2 | acc3)) | ((acc4 | acc5) | (acc6 | acc7));
        if any.cast_signed().simd_lt(zero_i8).any_true() {
            return false;
        }
    }

    let mut oct_chunks = blocks.remainder().chunks_exact(oct);
    for chunk in &mut oct_chunks {
        acc0 |= S::u8s::from_slice(simd, &chunk[..lanes]);
        acc1 |= S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
        acc2 |= S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
        acc3 |= S::u8s::from_slice(simd, &chunk[lanes * 3..lanes * 4]);
        acc4 |= S::u8s::from_slice(simd, &chunk[lanes * 4..lanes * 5]);
        acc5 |= S::u8s::from_slice(simd, &chunk[lanes * 5..lanes * 6]);
        acc6 |= S::u8s::from_slice(simd, &chunk[lanes * 6..lanes * 7]);
        acc7 |= S::u8s::from_slice(simd, &chunk[lanes * 7..]);
    }
    let rem = oct_chunks.remainder();
    let rem = if rem.len() >= quad {
        acc0 |= S::u8s::from_slice(simd, &rem[..lanes]);
        acc1 |= S::u8s::from_slice(simd, &rem[lanes..lanes * 2]);
        acc2 |= S::u8s::from_slice(simd, &rem[lanes * 2..lanes * 3]);
        acc3 |= S::u8s::from_slice(simd, &rem[lanes * 3..quad]);
        &rem[quad..]
    } else {
        rem
    };
    let mut chunks = rem.chunks_exact(lanes);
    for chunk in &mut chunks {
        acc0 |= S::u8s::from_slice(simd, chunk);
    }
    if !chunks.remainder().is_empty() {
        acc0 |= S::u8s::from_slice(simd, &bytes[bytes.len() - lanes..]);
    }
    let any = ((acc0 | acc1) | (acc2 | acc3)) | ((acc4 | acc5) | (acc6 | acc7));
    !any.cast_signed().simd_lt(zero_i8).any_true()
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

/// Background byte-frequency rank table (lower = rarer) for English prose,
/// JavaScript/JSON source text, and UTF-8 bytes. Used by `find_bytes` to
/// select two predictive prefilter offsets in `needle`.
#[rustfmt::skip]
const BYTE_RANK: [u8; 256] = [
    // 0x00..=0x0F (control; \t=0x09, \n=0x0A, \r=0x0D)
     55,  52,  51,  50,  49,  48,  47,  46,  45, 180, 242,  66,  67, 219,  44,  43,
    // 0x10..=0x1F (control)
     42,  41,  40,  39,  38,  37,  36,  35,  34,  33,  56,  32,  31,  30,  29,  28,
    // 0x20..=0x2F (' ' ! " # $ % & ' ( ) * + , - . /)
    255, 155, 225, 143, 142, 144, 154, 217, 226, 227, 169, 170, 232, 216, 231, 220,
    // 0x30..=0x3F (0 1 2 3 4 5 6 7 8 9 : ; < = > ?)
    175, 174, 168, 165, 163, 162, 160, 157, 159, 158, 223, 224, 172, 222, 171, 150,
    // 0x40..=0x4F (@ A B C D E F G H I J K L M N O)
    140, 200, 178, 198, 186, 204, 181, 179, 182, 199, 148, 164, 187, 188, 196, 192,
    // 0x50..=0x5F (P Q R S T U V W X Y Z [ \ ] ^ _)
    189, 141, 195, 202, 203, 183, 167, 173, 149, 166, 147, 176, 145, 175, 138, 221,
    // 0x60..=0x6F (` a b c d e f g h i j k l m n o)
    135, 249, 228, 238, 239, 253, 235, 233, 240, 246, 146, 215, 241, 236, 245, 247,
    // 0x70..=0x7F (p q r s t u v w x y z { | } ~ DEL)
    234, 148, 243, 244, 251, 237, 218, 230, 156, 229, 152, 185, 153, 184, 136,  27,
    // 0x80..=0xBF (UTF-8 continuation bytes)
    120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120,
    120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120,
    120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120,
    120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120,
    // 0xC0..=0xFF (UTF-8 leading bytes / high bytes)
     40,  40, 110, 110, 108, 108, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106,
    106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106, 106,
    104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104,
    102, 102, 102, 102, 102,  40,  40,  40,  40,  40,  40,  40,  40,  40,  40,  40,
];

/// Picks two distinct offsets `(i1, i2)` in `needle` with the lowest
/// background frequency ranks, plus a third quick-reject offset `i3` when
/// `needle.len() >= 3`.
#[inline(always)]
fn select_prefilter_offsets(needle: &[u8]) -> (usize, usize, usize) {
    let nlen = needle.len();
    if nlen == 2 {
        return (0, 1, 0);
    }

    let mut i1 = 0usize;
    let mut b1 = needle[0];
    let mut r1 = BYTE_RANK[b1 as usize];

    let mut i2 = 1usize;
    let mut r2 = BYTE_RANK[needle[1] as usize];

    if r2 < r1 {
        core::mem::swap(&mut i1, &mut i2);
        b1 = needle[i1];
        core::mem::swap(&mut r1, &mut r2);
    }

    let limit = nlen.min(256);
    let mut i = 2;
    while i < limit {
        let b = needle[i];
        let r = BYTE_RANK[b as usize];
        if r < r1 {
            i2 = i1;
            r2 = r1;
            i1 = i;
            b1 = b;
            r1 = r;
        } else if b != b1 && r < r2 {
            i2 = i;
            r2 = r;
        }
        i += 1;
    }

    // Pick a third distinct offset for fast scalar rejection on prefilter hits.
    // Three distinct indices always leave at least one outside `{i1, i2}`, and
    // for `nlen == 3` this is the unique remaining byte.
    let i3 = if i1 != nlen - 1 && i2 != nlen - 1 {
        nlen - 1
    } else if i1 != nlen - 2 && i2 != nlen - 2 {
        nlen - 2
    } else {
        nlen - 3
    };

    (i1, i2, i3)
}

/// Finds the first occurrence of `needle` inside `haystack` using a
/// two-byte rare-offset SIMD prefilter.
#[inline]
pub fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > haystack.len() {
        return None;
    }
    if nlen == 1 {
        return find_byte(haystack, needle[0]);
    }
    let num_starts = haystack.len() - nlen + 1;
    if num_starts < 16 {
        let first = needle[0];
        let last = needle[nlen - 1];
        for pos in 0..num_starts {
            if haystack[pos] == first
                && haystack[pos + nlen - 1] == last
                && (nlen == 2 || haystack[pos + 1..pos + nlen - 1] == needle[1..nlen - 1])
            {
                return Some(pos);
            }
        }
        return None;
    }
    dispatch!(level(), simd => find_bytes_simd(simd, haystack, needle))
}

#[cold]
#[inline(never)]
fn slice_eq_cold(a: &[u8], b: &[u8]) -> bool {
    a == b
}

#[inline(always)]
fn verify_bits(
    haystack: &[u8],
    needle: &[u8],
    base: usize,
    mut bits: u64,
    check_idx: usize,
    check_byte: u8,
) -> Option<usize> {
    let nlen = needle.len();
    while bits != 0 {
        let cand = base + bits.trailing_zeros() as usize;
        if nlen == 2
            || (haystack[cand + check_idx] == check_byte
                && (nlen == 3 || slice_eq_cold(&haystack[cand..cand + nlen], needle)))
        {
            return Some(cand);
        }
        bits &= bits - 1;
    }
    None
}

#[inline(never)]
fn find_bytes_scalar(
    haystack: &[u8],
    needle: &[u8],
    i1: usize,
    i2: usize,
    i3: usize,
) -> Option<usize> {
    let nlen = needle.len();
    let num_starts = haystack.len() - nlen + 1;
    let b1 = needle[i1];
    let b2 = needle[i2];
    let check_byte = needle[i3];
    for pos in 0..num_starts {
        if haystack[pos + i1] == b1
            && haystack[pos + i2] == b2
            && (nlen == 2
                || (haystack[pos + i3] == check_byte
                    && (nlen == 3 || &haystack[pos..pos + nlen] == needle)))
        {
            return Some(pos);
        }
    }
    None
}

#[inline(always)]
fn find_bytes_simd<S: Simd>(simd: S, haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let lanes = S::u8s::LEN;
    let nlen = needle.len();
    let num_starts = haystack.len() - nlen + 1;
    let (i1, i2, i3) = select_prefilter_offsets(needle);
    let b1 = needle[i1];
    let b2 = needle[i2];
    let check_byte = needle[i3];

    if num_starts < lanes {
        return find_bytes_scalar(haystack, needle, i1, i2, i3);
    }

    let v1 = S::u8s::splat(simd, b1);
    let v2 = S::u8s::splat(simd, b2);

    let s1 = &haystack[i1..i1 + num_starts];
    let s2 = &haystack[i2..i2 + num_starts];

    // Cap the main unrolled chunk at 256 bytes (`oct` for 16/32B SIMD, `quad`
    // for 64B SIMD) so false-positive verification never triggers on oversized
    // chunks, while keeping every mask live to avoid SIMD re-loads.
    let mut pos = 0;
    let (rem1, rem2) = if lanes == 16 || lanes == 32 {
        let oct = lanes * 8;
        let quad = lanes * 4;
        let mut o1 = s1.chunks_exact(oct);
        let mut o2 = s2.chunks_exact(oct);
        for (c1, c2) in (&mut o1).zip(&mut o2) {
            let m0 = S::u8s::from_slice(simd, &c1[..lanes]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[..lanes]).simd_eq(v2);
            let m1 = S::u8s::from_slice(simd, &c1[lanes..lanes * 2]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes..lanes * 2]).simd_eq(v2);
            let m2 = S::u8s::from_slice(simd, &c1[lanes * 2..lanes * 3]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 2..lanes * 3]).simd_eq(v2);
            let m3 = S::u8s::from_slice(simd, &c1[lanes * 3..lanes * 4]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 3..lanes * 4]).simd_eq(v2);
            let m4 = S::u8s::from_slice(simd, &c1[lanes * 4..lanes * 5]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 4..lanes * 5]).simd_eq(v2);
            let m5 = S::u8s::from_slice(simd, &c1[lanes * 5..lanes * 6]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 5..lanes * 6]).simd_eq(v2);
            let m6 = S::u8s::from_slice(simd, &c1[lanes * 6..lanes * 7]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 6..lanes * 7]).simd_eq(v2);
            let m7 = S::u8s::from_slice(simd, &c1[lanes * 7..]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 7..]).simd_eq(v2);
            let lo = (m0 | m1) | (m2 | m3);
            let hi = (m4 | m5) | (m6 | m7);
            if (lo | hi).any_true() {
                if lo.any_true() {
                    if lanes == 16 {
                        let w0 = m0.to_bitmask()
                            | (m1.to_bitmask() << lanes)
                            | (m2.to_bitmask() << (lanes * 2))
                            | (m3.to_bitmask() << (lanes * 3));
                        if let Some(found) = verify_bits(haystack, needle, pos, w0, i3, check_byte)
                        {
                            return Some(found);
                        }
                    } else {
                        let w0 = m0.to_bitmask() | (m1.to_bitmask() << lanes);
                        if w0 != 0
                            && let Some(found) =
                                verify_bits(haystack, needle, pos, w0, i3, check_byte)
                        {
                            return Some(found);
                        }
                        let w1 = m2.to_bitmask() | (m3.to_bitmask() << lanes);
                        if w1 != 0
                            && let Some(found) =
                                verify_bits(haystack, needle, pos + lanes * 2, w1, i3, check_byte)
                        {
                            return Some(found);
                        }
                    }
                }
                if hi.any_true() {
                    if lanes == 16 {
                        let w1 = m4.to_bitmask()
                            | (m5.to_bitmask() << lanes)
                            | (m6.to_bitmask() << (lanes * 2))
                            | (m7.to_bitmask() << (lanes * 3));
                        if let Some(found) =
                            verify_bits(haystack, needle, pos + quad, w1, i3, check_byte)
                        {
                            return Some(found);
                        }
                    } else {
                        let w2 = m4.to_bitmask() | (m5.to_bitmask() << lanes);
                        if w2 != 0
                            && let Some(found) =
                                verify_bits(haystack, needle, pos + quad, w2, i3, check_byte)
                        {
                            return Some(found);
                        }
                        let w3 = m6.to_bitmask() | (m7.to_bitmask() << lanes);
                        if w3 != 0
                            && let Some(found) =
                                verify_bits(haystack, needle, pos + lanes * 6, w3, i3, check_byte)
                        {
                            return Some(found);
                        }
                    }
                }
            }
            pos += oct;
        }
        let mut r1 = o1.remainder();
        let mut r2 = o2.remainder();
        if r1.len() >= quad {
            let m0 = S::u8s::from_slice(simd, &r1[..lanes]).simd_eq(v1)
                & S::u8s::from_slice(simd, &r2[..lanes]).simd_eq(v2);
            let m1 = S::u8s::from_slice(simd, &r1[lanes..lanes * 2]).simd_eq(v1)
                & S::u8s::from_slice(simd, &r2[lanes..lanes * 2]).simd_eq(v2);
            let m2 = S::u8s::from_slice(simd, &r1[lanes * 2..lanes * 3]).simd_eq(v1)
                & S::u8s::from_slice(simd, &r2[lanes * 2..lanes * 3]).simd_eq(v2);
            let m3 = S::u8s::from_slice(simd, &r1[lanes * 3..quad]).simd_eq(v1)
                & S::u8s::from_slice(simd, &r2[lanes * 3..quad]).simd_eq(v2);
            if ((m0 | m1) | (m2 | m3)).any_true() {
                if lanes == 16 {
                    let w0 = m0.to_bitmask()
                        | (m1.to_bitmask() << lanes)
                        | (m2.to_bitmask() << (lanes * 2))
                        | (m3.to_bitmask() << (lanes * 3));
                    if let Some(found) = verify_bits(haystack, needle, pos, w0, i3, check_byte) {
                        return Some(found);
                    }
                } else {
                    let w0 = m0.to_bitmask() | (m1.to_bitmask() << lanes);
                    if w0 != 0
                        && let Some(found) = verify_bits(haystack, needle, pos, w0, i3, check_byte)
                    {
                        return Some(found);
                    }
                    let w1 = m2.to_bitmask() | (m3.to_bitmask() << lanes);
                    if w1 != 0
                        && let Some(found) =
                            verify_bits(haystack, needle, pos + lanes * 2, w1, i3, check_byte)
                    {
                        return Some(found);
                    }
                }
            }
            pos += quad;
            r1 = &r1[quad..];
            r2 = &r2[quad..];
        }
        (r1, r2)
    } else if lanes == 64 {
        let quad = lanes * 4;
        let mut q1 = s1.chunks_exact(quad);
        let mut q2 = s2.chunks_exact(quad);
        for (c1, c2) in (&mut q1).zip(&mut q2) {
            let m0 = S::u8s::from_slice(simd, &c1[..lanes]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[..lanes]).simd_eq(v2);
            let m1 = S::u8s::from_slice(simd, &c1[lanes..lanes * 2]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes..lanes * 2]).simd_eq(v2);
            let m2 = S::u8s::from_slice(simd, &c1[lanes * 2..lanes * 3]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 2..lanes * 3]).simd_eq(v2);
            let m3 = S::u8s::from_slice(simd, &c1[lanes * 3..]).simd_eq(v1)
                & S::u8s::from_slice(simd, &c2[lanes * 3..]).simd_eq(v2);
            if ((m0 | m1) | (m2 | m3)).any_true() {
                for (lane_off, bits) in [
                    (0, m0.to_bitmask()),
                    (lanes, m1.to_bitmask()),
                    (lanes * 2, m2.to_bitmask()),
                    (lanes * 3, m3.to_bitmask()),
                ] {
                    if bits != 0
                        && let Some(found) =
                            verify_bits(haystack, needle, pos + lane_off, bits, i3, check_byte)
                    {
                        return Some(found);
                    }
                }
            }
            pos += quad;
        }
        (q1.remainder(), q2.remainder())
    } else {
        (s1, s2)
    };

    let mut ch1 = rem1.chunks_exact(lanes);
    let mut ch2 = rem2.chunks_exact(lanes);
    for (c1, c2) in (&mut ch1).zip(&mut ch2) {
        let m = S::u8s::from_slice(simd, c1).simd_eq(v1) & S::u8s::from_slice(simd, c2).simd_eq(v2);
        if m.any_true()
            && let Some(found) = verify_bits(haystack, needle, pos, m.to_bitmask(), i3, check_byte)
        {
            return Some(found);
        }
        pos += lanes;
    }

    if pos < num_starts {
        let last_pos = num_starts - lanes;
        let m = S::u8s::from_slice(simd, &s1[last_pos..last_pos + lanes]).simd_eq(v1)
            & S::u8s::from_slice(simd, &s2[last_pos..last_pos + lanes]).simd_eq(v2);
        if m.any_true() {
            let skip = pos - last_pos;
            let bits = m.to_bitmask() >> skip;
            if bits != 0
                && let Some(found) = verify_bits(haystack, needle, pos, bits, i3, check_byte)
            {
                return Some(found);
            }
        }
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

    if lanes == 64 {
        let quad = lanes * 4;
        let mut quads = haystack.chunks_exact(quad);
        for chunk in &mut quads {
            let m0 = S::u8s::from_slice(simd, &chunk[..lanes]).simd_eq(target);
            let m1 = S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]).simd_eq(target);
            let m2 = S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]).simd_eq(target);
            let m3 = S::u8s::from_slice(simd, &chunk[lanes * 3..]).simd_eq(target);
            count += m0.to_bitmask().count_ones() as usize
                + m1.to_bitmask().count_ones() as usize
                + m2.to_bitmask().count_ones() as usize
                + m3.to_bitmask().count_ones() as usize;
        }
        let mut chunks = quads.remainder().chunks_exact(lanes);
        for chunk in &mut chunks {
            let m = S::u8s::from_slice(simd, chunk).simd_eq(target);
            count += m.to_bitmask().count_ones() as usize;
        }
        count += chunks.remainder().iter().filter(|&&b| b == needle).count();
        return count;
    }

    let zero = S::u8s::splat(simd, 0);
    if lanes <= 32 {
        // Each u8 lane of acc0..acc7 accumulates at most 255 matches per block.
        // Pairwise widening into u16 yields <= 510 per lane; summing all 8 gives
        // <= 4080 per lane, so up to 16 u16 lanes (256-bit SIMD) sum to
        // <= 65_280 <= u16::MAX.
        let oct = lanes * 8;
        let oct_bytes = haystack.len() - (haystack.len() % oct);
        let (oct_part, tail) = haystack.split_at(oct_bytes);
        for block in oct_part.chunks(oct * 255) {
            let mut acc0 = zero;
            let mut acc1 = zero;
            let mut acc2 = zero;
            let mut acc3 = zero;
            let mut acc4 = zero;
            let mut acc5 = zero;
            let mut acc6 = zero;
            let mut acc7 = zero;
            for chunk in block.chunks_exact(oct) {
                acc0 -= S::u8s::from_slice(simd, &chunk[..lanes])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
                acc1 -= S::u8s::from_slice(simd, &chunk[lanes..lanes * 2])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
                acc2 -= S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
                acc3 -= S::u8s::from_slice(simd, &chunk[lanes * 3..lanes * 4])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
                acc4 -= S::u8s::from_slice(simd, &chunk[lanes * 4..lanes * 5])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
                acc5 -= S::u8s::from_slice(simd, &chunk[lanes * 5..lanes * 6])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
                acc6 -= S::u8s::from_slice(simd, &chunk[lanes * 6..lanes * 7])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
                acc7 -= S::u8s::from_slice(simd, &chunk[lanes * 7..])
                    .simd_eq(target)
                    .to_vector()
                    .cast_unsigned();
            }
            let lo16 = (acc0.pairwise_widening_add() + acc1.pairwise_widening_add())
                + (acc2.pairwise_widening_add() + acc3.pairwise_widening_add());
            let hi16 = (acc4.pairwise_widening_add() + acc5.pairwise_widening_add())
                + (acc6.pairwise_widening_add() + acc7.pairwise_widening_add());
            count += (lo16 + hi16).reduce_sum() as usize;
        }

        // Remaining < 8 single vectors plus scalar tail.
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
        return count;
    }

    haystack.iter().filter(|&&b| b == needle).count()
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

/// Converts ASCII uppercase bytes (`A..=Z`) to lowercase into `out`.
///
/// Panics if `input.len() != out.len()`.
#[inline]
pub fn to_ascii_lowercase_into(input: &[u8], out: &mut [MaybeUninit<u8>]) {
    assert_eq!(input.len(), out.len());
    if input.len() < 16 {
        for (&b, dst) in input.iter().zip(out.iter_mut()) {
            dst.write(b.to_ascii_lowercase());
        }
        return;
    }
    dispatch!(level(), simd => to_ascii_lowercase_simd(simd, input, out));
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

/// Converts ASCII lowercase bytes (`a..=z`) to uppercase into `out`.
///
/// Panics if `input.len() != out.len()`.
#[inline]
pub fn to_ascii_uppercase_into(input: &[u8], out: &mut [MaybeUninit<u8>]) {
    assert_eq!(input.len(), out.len());
    if input.len() < 16 {
        for (&b, dst) in input.iter().zip(out.iter_mut()) {
            dst.write(b.to_ascii_uppercase());
        }
        return;
    }
    dispatch!(level(), simd => to_ascii_uppercase_simd(simd, input, out));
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
    // Bijection `t(b) = (b ^ 0x1c).wrapping_add(0xc2)` maps:
    //   `b'"'`  (0x22) -> 0
    //   `b'#'`  (0x23) -> 1
    //   `b'\\'` (0x5c) -> 2
    // and every other byte to `3..=255`.
    // Tracking `min(v)` and `min(t(v))` requires 4 SIMD ALU ops per vector
    // instead of 5 (`min` + 2 `simd_eq` + 2 mask ORs), with `b'#'` as the sole
    // false-positive byte that falls back to a `b'\\'` scan on that block.
    let xor_mask = S::u8s::splat(simd, 0x1c);
    let add_bias = S::u8s::splat(simd, 0xc2);
    let zero = S::u8s::splat(simd, 0);
    let two = S::u8s::splat(simd, 2);
    let three = S::u8s::splat(simd, 3);

    let mut blocks = input.chunks_exact(quad * 64);
    for block in &mut blocks {
        let mut min_c0 = ctrl;
        let mut min_c1 = ctrl;
        let mut min_c2 = ctrl;
        let mut min_c3 = ctrl;
        let mut min_q0 = three;
        let mut min_q1 = three;
        let mut min_q2 = three;
        let mut min_q3 = three;
        for chunk in block.chunks_exact(quad) {
            let v0 = S::u8s::from_slice(simd, &chunk[..lanes]);
            min_c0 = min_c0.min(v0);
            min_q0 = min_q0.min((v0 ^ xor_mask) + add_bias);

            let v1 = S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
            min_c1 = min_c1.min(v1);
            min_q1 = min_q1.min((v1 ^ xor_mask) + add_bias);

            let v2 = S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
            min_c2 = min_c2.min(v2);
            min_q2 = min_q2.min((v2 ^ xor_mask) + add_bias);

            let v3 = S::u8s::from_slice(simd, &chunk[lanes * 3..]);
            min_c3 = min_c3.min(v3);
            min_q3 = min_q3.min((v3 ^ xor_mask) + add_bias);
        }
        let min_c = min_c0.min(min_c1).min(min_c2.min(min_c3));
        let min_q = min_q0.min(min_q1).min(min_q2.min(min_q3));
        let has_ctrl = min_c.simd_lt(ctrl);
        if (has_ctrl | min_q.simd_lt(three)).any_true()
            && ((has_ctrl | min_q.simd_eq(zero) | min_q.simd_eq(two)).any_true()
                || find_byte_simd(simd, block, b'\\').is_some())
        {
            return true;
        }
    }

    let rem = blocks.remainder();
    let tail = if rem.len() >= lanes {
        let mut min_c0 = ctrl;
        let mut min_c1 = ctrl;
        let mut min_c2 = ctrl;
        let mut min_c3 = ctrl;
        let mut min_q0 = three;
        let mut min_q1 = three;
        let mut min_q2 = three;
        let mut min_q3 = three;
        let mut quad_chunks = rem.chunks_exact(quad);
        for chunk in &mut quad_chunks {
            let v0 = S::u8s::from_slice(simd, &chunk[..lanes]);
            min_c0 = min_c0.min(v0);
            min_q0 = min_q0.min((v0 ^ xor_mask) + add_bias);

            let v1 = S::u8s::from_slice(simd, &chunk[lanes..lanes * 2]);
            min_c1 = min_c1.min(v1);
            min_q1 = min_q1.min((v1 ^ xor_mask) + add_bias);

            let v2 = S::u8s::from_slice(simd, &chunk[lanes * 2..lanes * 3]);
            min_c2 = min_c2.min(v2);
            min_q2 = min_q2.min((v2 ^ xor_mask) + add_bias);

            let v3 = S::u8s::from_slice(simd, &chunk[lanes * 3..]);
            min_c3 = min_c3.min(v3);
            min_q3 = min_q3.min((v3 ^ xor_mask) + add_bias);
        }
        let mut chunks = quad_chunks.remainder().chunks_exact(lanes);
        for chunk in &mut chunks {
            let v = S::u8s::from_slice(simd, chunk);
            min_c0 = min_c0.min(v);
            min_q0 = min_q0.min((v ^ xor_mask) + add_bias);
        }
        let min_c = min_c0.min(min_c1).min(min_c2.min(min_c3));
        let min_q = min_q0.min(min_q1).min(min_q2.min(min_q3));
        let has_ctrl = min_c.simd_lt(ctrl);
        if (has_ctrl | min_q.simd_lt(three)).any_true()
            && ((has_ctrl | min_q.simd_eq(zero) | min_q.simd_eq(two)).any_true()
                || find_byte_simd(simd, rem, b'\\').is_some())
        {
            return true;
        }
        chunks.remainder()
    } else {
        rem
    };

    tail.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\')
}
