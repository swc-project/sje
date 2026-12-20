//! NaN-boxed 64-bit JavaScript value representation and `fearless_simd` string kernels.

pub mod simd_str;
mod value;

pub use value::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_boxing_primitives_and_handles() {
        let int_val = JsValue::from_i32(-42);
        assert!(int_val.is_i32() && int_val.is_number() && !int_val.is_f64());
        assert_eq!(int_val.as_i32(), Some(-42));
        assert_eq!(int_val.as_number(), Some(-42.0));

        let float_val = JsValue::from_f64(3.25);
        assert!(float_val.is_f64() && float_val.is_number() && !float_val.is_i32());
        assert_eq!(float_val.as_number(), Some(3.25));

        let neg_zero = JsValue::from_number(-0.0);
        assert!(neg_zero.is_f64() && neg_zero.as_number().unwrap().is_sign_negative());

        let nan_val = JsValue::from_f64(f64::from_bits(0xFFF8_0000_0000_0000));
        assert!(nan_val.is_f64() && nan_val.as_number().unwrap().is_nan());
        assert_eq!(nan_val.raw_bits(), CANONICAL_NAN_BITS);

        assert!(JsValue::UNDEFINED.is_undefined() && JsValue::UNDEFINED.is_nullish());
        assert!(JsValue::NULL.is_null() && JsValue::NULL.is_nullish());
        assert_eq!(JsValue::from_bool(true).as_bool(), Some(true));
        assert_eq!(JsValue::from_bool(false).as_bool(), Some(false));

        let str_val = JsValue::from_str_id(StrId(7));
        assert!(str_val.is_string() && str_val.is_heap_ref() && !str_val.is_object_like());
        assert_eq!(str_val.as_str_id(), Some(StrId(7)));

        let obj_val = JsValue::from_obj_id(ObjId(99));
        assert!(obj_val.is_object() && obj_val.is_heap_ref() && obj_val.is_object_like());
        assert_eq!(obj_val.as_obj_id(), Some(ObjId(99)));

        let fn_val = JsValue::from_func_id(FuncId(3));
        assert!(fn_val.is_callable() && fn_val.typeof_str() == "function");

        let bi_val = JsValue::from_bigint_id(BigIntId(5));
        assert!(bi_val.is_bigint() && bi_val.is_heap_ref() && !bi_val.is_object_like());
        assert_eq!(bi_val.as_bigint_id(), Some(BigIntId(5)));
        assert_eq!(bi_val.typeof_str(), "bigint");
        assert_eq!(bi_val.to_boolean_fast(), None);
        assert_eq!(
            bi_val.strict_eq_fast(JsValue::from_bigint_id(BigIntId(6))),
            None
        );
    }

    #[test]
    fn numeric_ops_and_equality() {
        let sum = JsValue::from_i32(i32::MAX).add_numbers(JsValue::from_i32(1));
        assert!(sum.is_f64() && sum.as_number() == Some(2_147_483_648.0));

        let neg_zero = JsValue::from_i32(0).mul_numbers(JsValue::from_i32(-5));
        assert!(neg_zero.is_f64() && neg_zero.as_number().unwrap().is_sign_negative());
        assert_eq!(neg_zero.strict_eq_fast(JsValue::ZERO), Some(true));
        assert_eq!(neg_zero.same_value_fast(JsValue::ZERO), Some(false));

        assert_eq!(JsValue::NAN.strict_eq_fast(JsValue::NAN), Some(false));
        assert_eq!(JsValue::NAN.same_value_zero_fast(JsValue::NAN), Some(true));
        assert_eq!(JsValue::NAN.same_value_fast(JsValue::NAN), Some(true));

        assert_eq!(to_int32(4_294_967_297.0), 1);
        assert_eq!(to_int32(-1.9), -1);
        assert_eq!(to_uint32(-1.0), u32::MAX);
        assert_eq!(format_js_number(-0.0), "0");
        assert_eq!(format_js_number(f64::NAN), "NaN");
        assert_eq!(format_js_number(42.0), "42");
    }

    #[test]
    fn simd_string_kernels() {
        let ascii_long = b"The quick brown fox jumps over the lazy dog 0123456789!";
        assert!(simd_str::is_ascii(ascii_long));

        let utf8_long = "The quick brown fox jumps over the lazy dog — café".as_bytes();
        assert!(!simd_str::is_ascii(utf8_long));

        assert_eq!(simd_str::find_byte(ascii_long, b'z'), Some(37));
        assert_eq!(simd_str::find_byte(ascii_long, b'@'), None);
        assert_eq!(simd_str::find_bytes(ascii_long, b"lazy dog"), Some(35));
        assert_eq!(simd_str::find_bytes(ascii_long, b"missing"), None);
        assert_eq!(simd_str::count_byte(ascii_long, b' '), 9);

        let mut space_positions = Vec::new();
        simd_str::for_each_byte(ascii_long, b' ', |pos| {
            space_positions.push(pos);
            true
        });
        assert_eq!(space_positions, vec![3, 9, 15, 19, 25, 30, 34, 39, 43]);

        let mut first_three = Vec::new();
        simd_str::for_each_byte(ascii_long, b' ', |pos| {
            first_three.push(pos);
            first_three.len() < 3
        });
        assert_eq!(first_three, vec![3, 9, 15]);

        let mut short_positions = Vec::new();
        simd_str::for_each_byte(b"a,b,c", b',', |pos| {
            short_positions.push(pos);
            true
        });
        assert_eq!(short_positions, vec![1, 3]);

        let lowered = simd_str::to_ascii_lowercase(b"Hello, World! ABCDEFGHIJKLMNOPQRSTUVWXYZ 123");
        assert_eq!(lowered, b"hello, world! abcdefghijklmnopqrstuvwxyz 123");

        let uppered = simd_str::to_ascii_uppercase(b"Hello, World! abcdefghijklmnopqrstuvwxyz 123");
        assert_eq!(uppered, b"HELLO, WORLD! ABCDEFGHIJKLMNOPQRSTUVWXYZ 123");

        assert!(!simd_str::needs_json_escape(ascii_long));
        assert!(simd_str::needs_json_escape(
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaa\"tail"
        ));
        assert!(simd_str::needs_json_escape(
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaa\ntail"
        ));
    }

    #[test]
    fn i32_stack_formatting() {
        fn exact_i32_str(n: i32) -> String {
            let len = i32_decimal_len(n);
            let mut raw = [core::mem::MaybeUninit::<u8>::uninit(); 12];
            write_i32_exact(n, &mut raw[..len]);
            let bytes: Vec<u8> = raw[..len]
                .iter()
                .map(|b| unsafe { b.assume_init() })
                .collect();
            String::from_utf8(bytes).unwrap()
        }

        let mut buf = [0u8; 12];

        assert_eq!(format_i32_buf(0, &mut buf), "0");
        assert_eq!(format_js_i32(0), "0");
        assert_eq!(exact_i32_str(0), "0");

        assert_eq!(format_i32_buf(1, &mut buf), "1");
        assert_eq!(format_i32_buf(-1, &mut buf), "-1");
        assert_eq!(exact_i32_str(1), "1");
        assert_eq!(exact_i32_str(-1), "-1");

        assert_eq!(format_i32_buf(9, &mut buf), "9");
        assert_eq!(format_i32_buf(-9, &mut buf), "-9");
        assert_eq!(format_i32_buf(10, &mut buf), "10");
        assert_eq!(format_i32_buf(-10, &mut buf), "-10");
        assert_eq!(format_i32_buf(99, &mut buf), "99");
        assert_eq!(format_i32_buf(-99, &mut buf), "-99");
        assert_eq!(format_i32_buf(100, &mut buf), "100");
        assert_eq!(format_i32_buf(-100, &mut buf), "-100");

        assert_eq!(i32_decimal_len(9), 1);
        assert_eq!(exact_i32_str(9), "9");

        assert_eq!(i32_decimal_len(-9), 2);
        assert_eq!(exact_i32_str(-9), "-9");

        assert_eq!(i32_decimal_len(10), 2);
        assert_eq!(exact_i32_str(10), "10");

        assert_eq!(i32_decimal_len(-10), 3);
        assert_eq!(exact_i32_str(-10), "-10");

        assert_eq!(i32_decimal_len(99), 2);
        assert_eq!(exact_i32_str(99), "99");

        assert_eq!(i32_decimal_len(-99), 3);
        assert_eq!(exact_i32_str(-99), "-99");

        assert_eq!(i32_decimal_len(100), 3);
        assert_eq!(exact_i32_str(100), "100");

        assert_eq!(i32_decimal_len(-100), 4);
        assert_eq!(exact_i32_str(-100), "-100");

        assert_eq!(i32_decimal_len(999), 3);
        assert_eq!(exact_i32_str(999), "999");

        assert_eq!(i32_decimal_len(-999), 4);
        assert_eq!(exact_i32_str(-999), "-999");

        assert_eq!(i32_decimal_len(1_000), 4);
        assert_eq!(exact_i32_str(1_000), "1000");

        assert_eq!(i32_decimal_len(-1_000), 5);
        assert_eq!(exact_i32_str(-1_000), "-1000");

        assert_eq!(i32_decimal_len(9_999), 4);
        assert_eq!(exact_i32_str(9_999), "9999");

        assert_eq!(i32_decimal_len(-9_999), 5);
        assert_eq!(exact_i32_str(-9_999), "-9999");

        assert_eq!(i32_decimal_len(10_000), 5);
        assert_eq!(exact_i32_str(10_000), "10000");

        assert_eq!(i32_decimal_len(-10_000), 6);
        assert_eq!(exact_i32_str(-10_000), "-10000");

        assert_eq!(i32_decimal_len(999_999), 6);
        assert_eq!(exact_i32_str(999_999), "999999");

        assert_eq!(i32_decimal_len(-999_999), 7);
        assert_eq!(exact_i32_str(-999_999), "-999999");

        assert_eq!(i32_decimal_len(1_000_000), 7);
        assert_eq!(exact_i32_str(1_000_000), "1000000");

        assert_eq!(i32_decimal_len(-1_000_000), 8);
        assert_eq!(exact_i32_str(-1_000_000), "-1000000");

        assert_eq!(i32_decimal_len(999_999_999), 9);
        assert_eq!(exact_i32_str(999_999_999), "999999999");

        assert_eq!(i32_decimal_len(-999_999_999), 10);
        assert_eq!(exact_i32_str(-999_999_999), "-999999999");

        assert_eq!(i32_decimal_len(1_000_000_000), 10);
        assert_eq!(exact_i32_str(1_000_000_000), "1000000000");

        assert_eq!(i32_decimal_len(-1_000_000_000), 11);
        assert_eq!(exact_i32_str(-1_000_000_000), "-1000000000");

        assert_eq!(format_i32_buf(12345, &mut buf), "12345");
        assert_eq!(format_i32_buf(-12345, &mut buf), "-12345");

        assert_eq!(format_i32_buf(i32::MAX, &mut buf), "2147483647");
        assert_eq!(format_js_i32(i32::MAX), "2147483647");
        assert_eq!(exact_i32_str(i32::MAX), "2147483647");

        assert_eq!(format_i32_buf(i32::MIN + 1, &mut buf), "-2147483647");
        assert_eq!(format_i32_buf(i32::MIN, &mut buf), "-2147483648");
        assert_eq!(format_js_i32(i32::MIN), "-2147483648");
        assert_eq!(exact_i32_str(i32::MIN), "-2147483648");
    }

    #[test]
    fn simd_is_ascii_edge_cases() {
        fn ascii_boundary(len: usize, tail_byte: u8) -> (bool, bool) {
            let mut buf = vec![0x7fu8; len];
            let all_ascii = simd_str::is_ascii(&buf);
            buf[len - 1] = tail_byte;
            (all_ascii, simd_str::is_ascii(&buf))
        }

        fn is_ascii_with_byte_at(len: usize, pos: usize, byte: u8) -> bool {
            let mut buf = vec![0x7fu8; len];
            buf[pos] = byte;
            simd_str::is_ascii(&buf)
        }

        fn first_accepted_non_ascii_pos(len: usize, byte: u8) -> Option<usize> {
            (0..len).find(|&pos| is_ascii_with_byte_at(len, pos, byte))
        }

        let res = simd_str::is_ascii(b"");
        assert!(res);

        let res = ascii_boundary(1, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(15, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(16, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(17, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(31, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(32, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(33, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(63, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(64, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(65, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(127, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(128, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(129, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(256, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(1_024, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(1_025, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(4_095, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(4_096, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(4_097, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(4_159, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(4_160, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(4_161, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(8_191, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(8_192, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(8_193, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(8_319, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(8_320, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(8_321, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(16_383, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(16_384, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(16_385, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(16_639, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(16_640, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(16_641, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(65_535, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(65_536, 0x80);
        assert_eq!(res, (true, false));

        let res = ascii_boundary(65_537, 0x80);
        assert_eq!(res, (true, false));

        let res = first_accepted_non_ascii_pos(129, 0x80);
        assert_eq!(res, None);

        let res = first_accepted_non_ascii_pos(129, 0xff);
        assert_eq!(res, None);

        let res = first_accepted_non_ascii_pos(257, 0x80);
        assert_eq!(res, None);

        let res = first_accepted_non_ascii_pos(513, 0x80);
        assert_eq!(res, None);

        let res = is_ascii_with_byte_at(65_537, 0, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 15, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 16, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 31, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 32, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 63, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 64, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 127, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 128, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 255, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 256, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 1_023, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 1_024, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 4_095, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 4_096, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 4_159, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 4_160, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 8_191, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 8_192, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 8_319, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 8_320, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 16_383, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 16_384, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 16_639, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 16_640, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 65_535, 0x80);
        assert!(!res);

        let res = is_ascii_with_byte_at(65_537, 65_536, 0x80);
        assert!(!res);
    }

    #[test]
    fn simd_find_byte_and_find_bytes_edge_cases() {
        fn find_byte_boundary(len: usize) -> (Option<usize>, Option<usize>) {
            let mut buf = vec![b'a'; len];
            let absent = simd_str::find_byte(&buf, b'z');
            buf[len - 1] = b'z';
            (absent, simd_str::find_byte(&buf, b'z'))
        }

        fn first_find_byte_mismatch(len: usize, max_pos: usize) -> Option<(usize, Option<usize>)> {
            (0..max_pos).find_map(|pos| {
                let mut buf = vec![b'a'; len];
                buf[pos] = b'z';
                buf[len - 1] = b'z';
                let got = simd_str::find_byte(&buf, b'z');
                (got != Some(pos)).then_some((pos, got))
            })
        }

        fn first_find_bytes_mismatch(
            needle: &[u8],
            max_pos: usize,
        ) -> Option<(usize, Option<usize>)> {
            (0..max_pos).find_map(|pos| {
                let mut buf = vec![b'a'; max_pos + needle.len()];
                buf[pos..pos + needle.len()].copy_from_slice(needle);
                let got = simd_str::find_bytes(&buf, needle);
                (got != Some(pos)).then_some((pos, got))
            })
        }

        fn find_bytes_in(len: usize, patches: &[(usize, &[u8])], needle: &[u8]) -> Option<usize> {
            let mut buf = vec![b'a'; len];
            for &(pos, slice) in patches {
                buf[pos..pos + slice.len()].copy_from_slice(slice);
            }
            simd_str::find_bytes(&buf, needle)
        }

        fn first_short_haystack_mismatch(needle: &[u8]) -> Option<(usize, usize, Option<usize>)> {
            for hlen in 0..=128 {
                let empty_buf = vec![b'a'; hlen];
                let expected_absent = if needle.is_empty() {
                    Some(0)
                } else {
                    empty_buf.windows(needle.len()).position(|w| w == needle)
                };
                let got_absent = simd_str::find_bytes(&empty_buf, needle);
                if got_absent != expected_absent {
                    return Some((hlen, usize::MAX, got_absent));
                }
                if needle.is_empty() || needle.len() > hlen {
                    continue;
                }
                let max_pos = hlen - needle.len();
                for pos in [0, max_pos / 2, max_pos] {
                    let mut buf = vec![b'a'; hlen];
                    buf[pos..pos + needle.len()].copy_from_slice(needle);
                    let expected = buf.windows(needle.len()).position(|w| w == needle);
                    let got = simd_str::find_bytes(&buf, needle);
                    if got != expected {
                        return Some((hlen, pos, got));
                    }
                }
            }
            None
        }

        fn first_boundary_len_mismatch(needle: &[u8]) -> Option<(usize, usize, Option<usize>)> {
            let lens = [
                63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 383, 384, 385, 511, 512,
                513, 520,
            ];
            for hlen in lens {
                if needle.len() > hlen {
                    continue;
                }
                let empty_buf = vec![b'a'; hlen];
                if simd_str::find_bytes(&empty_buf, needle).is_some() {
                    return Some((hlen, usize::MAX, simd_str::find_bytes(&empty_buf, needle)));
                }
                let max_pos = hlen - needle.len();
                for pos in [
                    0,
                    63.min(max_pos),
                    64.min(max_pos),
                    127.min(max_pos),
                    128.min(max_pos),
                    255.min(max_pos),
                    256.min(max_pos),
                    511.min(max_pos),
                    max_pos,
                ] {
                    let mut buf = vec![b'a'; hlen];
                    buf[pos..pos + needle.len()].copy_from_slice(needle);
                    let got = simd_str::find_bytes(&buf, needle);
                    if got != Some(pos) {
                        return Some((hlen, pos, got));
                    }
                }
            }
            None
        }

        fn first_token_haystack_mismatch(
            token_count: usize,
            query_count: usize,
            step: usize,
        ) -> Option<(usize, Option<usize>, Option<usize>)> {
            let haystack = (0..token_count)
                .map(|i| format!("token-{i}"))
                .collect::<Vec<_>>()
                .join(",")
                .into_bytes();
            for i in 0..query_count {
                let needle = format!("token-{}", i * step).into_bytes();
                let expected = haystack.windows(needle.len()).position(|w| w == needle);
                let got = simd_str::find_bytes(&haystack, &needle);
                if got != expected {
                    return Some((i, got, expected));
                }
            }
            None
        }

        let res = simd_str::find_byte(b"", b'x');
        assert_eq!(res, None);

        let res = simd_str::find_byte(b"short", b't');
        assert_eq!(res, Some(4));

        let res = simd_str::find_byte(b"short", b'z');
        assert_eq!(res, None);

        let res = find_byte_boundary(16);
        assert_eq!(res, (None, Some(15)));

        let res = find_byte_boundary(32);
        assert_eq!(res, (None, Some(31)));

        let res = find_byte_boundary(64);
        assert_eq!(res, (None, Some(63)));

        let res = find_byte_boundary(128);
        assert_eq!(res, (None, Some(127)));

        let res = find_byte_boundary(129);
        assert_eq!(res, (None, Some(128)));

        let res = find_byte_boundary(65_537);
        assert_eq!(res, (None, Some(65_536)));

        let res = first_find_byte_mismatch(135, 129);
        assert_eq!(res, None);

        let res = simd_str::find_bytes(b"", b"");
        assert_eq!(res, Some(0));

        let res = simd_str::find_bytes(b"abc", b"");
        assert_eq!(res, Some(0));

        let res = simd_str::find_bytes(b"ab", b"abc");
        assert_eq!(res, None);

        let res = simd_str::find_bytes(b"short needle", b"n");
        assert_eq!(res, Some(6));

        let res = simd_str::find_bytes(b"short needle", b"le");
        assert_eq!(res, Some(10));

        let res = first_find_bytes_mismatch(b"xy", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"xyz", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"wxyz", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"needle-123", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"0123456789abcdef", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"0123456789abcdef0123456789ABCDEF", 270);
        assert_eq!(res, None);

        let long_needle = b"0123456789abcdef0123456789ABCDEF0123456789abcdef0123456789ABCDEF!";
        let res = first_find_bytes_mismatch(long_needle, 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"zzza", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"azzz", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"zzzz", 270);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch("한국어-🚀-end".as_bytes(), 270);
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(b"");
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(b"z");
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(b"xy");
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(b"xyz");
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(b"wxyz");
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(b"0123456789abcdef");
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(b"0123456789abcdef0123456789ABCDEF");
        assert_eq!(res, None);

        let res = first_short_haystack_mismatch(long_needle);
        assert_eq!(res, None);

        let res = find_bytes_in(
            200,
            &[(10, b"n___t"), (70, b"n__xt"), (130, b"n12xt")],
            b"n12xt",
        );
        assert_eq!(res, Some(130));

        let res = find_bytes_in(
            300,
            &[
                (15, b"token-1390"),
                (63, b"token-1391"),
                (127, b"token-1392"),
                (255, b"token-1393"),
            ],
            b"token-1393",
        );
        assert_eq!(res, Some(255));

        let res = find_bytes_in(
            400,
            &[
                (16, "한국어-🚀-no".as_bytes()),
                (191, "한국어-🚀-ok".as_bytes()),
            ],
            "한국어-🚀-ok".as_bytes(),
        );
        assert_eq!(res, Some(191));

        let res = find_bytes_in(65_537, &[(65_530, b"endmark")], b"endmark");
        assert_eq!(res, Some(65_530));

        let res = find_bytes_in(65_537, &[(65_530, b"endmark")], b"absent!");
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"xy", 540);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"xyz", 540);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"wxyz", 540);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"needle-123", 540);
        assert_eq!(res, None);

        let res = first_find_bytes_mismatch(b"zzzz", 540);
        assert_eq!(res, None);

        let res = first_boundary_len_mismatch(b"xy");
        assert_eq!(res, None);

        let res = first_boundary_len_mismatch(b"xyz");
        assert_eq!(res, None);

        let res = first_boundary_len_mismatch(b"token-1393");
        assert_eq!(res, None);

        let res = find_bytes_in(
            300,
            &[(0, b"n___t"), (6, b"n12xt"), (12, b"n12xt")],
            b"n12xt",
        );
        assert_eq!(res, Some(6));

        let res = find_bytes_in(
            300,
            &[
                (10, b"tokXX-1393"),
                (48, b"token-1392"),
                (60, b"token-1393"),
                (90, b"token-1393"),
            ],
            b"token-1393",
        );
        assert_eq!(res, Some(60));

        let res = find_bytes_in(
            300,
            &[
                (10, b"tokXX-1393"),
                (70, b"tokYY-1393"),
                (115, b"token-1393"),
                (125, b"token-1393"),
            ],
            b"token-1393",
        );
        assert_eq!(res, Some(115));

        let res = find_bytes_in(
            600,
            &[
                (120, b"tokXX-1393"),
                (127, b"token-1392"),
                (250, b"tokXX-1393"),
                (255, b"token-1393"),
                (511, b"token-1393"),
            ],
            b"token-1393",
        );
        assert_eq!(res, Some(255));

        let res = find_bytes_in(
            600,
            &[
                (120, b"tokXX-1393"),
                (250, b"tokXX-1393"),
                (500, b"tokXX-1393"),
                (512, b"token-1393"),
            ],
            b"token-1393",
        );
        assert_eq!(res, Some(512));

        let res = find_bytes_in(
            600,
            &[
                (120, b"tokXX-1393"),
                (250, b"tokXX-1393"),
                (500, b"tokXX-1393"),
                (511, b"tokYY-1393"),
            ],
            b"token-1393",
        );
        assert_eq!(res, None);

        let res = first_token_haystack_mismatch(1_500, 200, 7);
        assert_eq!(res, None);

        let res = first_token_haystack_mismatch(200, 220, 1);
        assert_eq!(res, None);
    }

    #[test]
    fn simd_count_byte_edge_cases() {
        fn count_uniform(len: usize) -> (usize, usize) {
            let buf = vec![b'x'; len];
            (
                simd_str::count_byte(&buf, b'x'),
                simd_str::count_byte(&buf, b'y'),
            )
        }

        fn first_single_byte_count_mismatch(len: usize) -> Option<(usize, usize)> {
            (0..len).find_map(|pos| {
                let mut buf = vec![b'a'; len];
                buf[pos] = b'z';
                let got = simd_str::count_byte(&buf, b'z');
                (got != 1).then_some((pos, got))
            })
        }

        fn count_every_nth(len: usize, step: usize) -> usize {
            let buf: Vec<u8> = (0..len)
                .map(|i| if i % step == 0 { b'\n' } else { b'a' })
                .collect();
            simd_str::count_byte(&buf, b'\n')
        }

        let res = simd_str::count_byte(b"", b'a');
        assert_eq!(res, 0);

        let res = simd_str::count_byte(b"a", b'a');
        assert_eq!(res, 1);

        let res = simd_str::count_byte(b"ababa", b'a');
        assert_eq!(res, 3);

        let res = count_uniform(15);
        assert_eq!(res, (15, 0));

        let res = count_uniform(16);
        assert_eq!(res, (16, 0));

        let res = count_uniform(17);
        assert_eq!(res, (17, 0));

        let res = count_uniform(31);
        assert_eq!(res, (31, 0));

        let res = count_uniform(32);
        assert_eq!(res, (32, 0));

        let res = count_uniform(33);
        assert_eq!(res, (33, 0));

        let res = count_uniform(48);
        assert_eq!(res, (48, 0));

        let res = count_uniform(63);
        assert_eq!(res, (63, 0));

        let res = count_uniform(64);
        assert_eq!(res, (64, 0));

        let res = count_uniform(65);
        assert_eq!(res, (65, 0));

        let res = count_uniform(127);
        assert_eq!(res, (127, 0));

        let res = count_uniform(128);
        assert_eq!(res, (128, 0));

        let res = count_uniform(129);
        assert_eq!(res, (129, 0));

        let res = count_uniform(144);
        assert_eq!(res, (144, 0));

        let res = count_uniform(240);
        assert_eq!(res, (240, 0));

        let res = count_uniform(255);
        assert_eq!(res, (255, 0));

        let res = count_uniform(256);
        assert_eq!(res, (256, 0));

        let res = count_uniform(257);
        assert_eq!(res, (257, 0));

        let res = count_uniform(383);
        assert_eq!(res, (383, 0));

        let res = count_uniform(384);
        assert_eq!(res, (384, 0));

        let res = count_uniform(385);
        assert_eq!(res, (385, 0));

        let res = count_uniform(511);
        assert_eq!(res, (511, 0));

        let res = count_uniform(512);
        assert_eq!(res, (512, 0));

        let res = count_uniform(513);
        assert_eq!(res, (513, 0));

        let res = count_uniform(4_032);
        assert_eq!(res, (4_032, 0));

        let res = count_uniform(4_033);
        assert_eq!(res, (4_033, 0));

        let res = count_uniform(5_000);
        assert_eq!(res, (5_000, 0));

        let res = count_uniform(8_064);
        assert_eq!(res, (8_064, 0));

        let res = count_uniform(16_319);
        assert_eq!(res, (16_319, 0));

        let res = count_uniform(16_320);
        assert_eq!(res, (16_320, 0));

        let res = count_uniform(16_321);
        assert_eq!(res, (16_321, 0));

        let res = count_uniform(32_639);
        assert_eq!(res, (32_639, 0));

        let res = count_uniform(32_640);
        assert_eq!(res, (32_640, 0));

        let res = count_uniform(32_641);
        assert_eq!(res, (32_641, 0));

        let res = count_uniform(32_768);
        assert_eq!(res, (32_768, 0));

        let res = count_uniform(65_279);
        assert_eq!(res, (65_279, 0));

        let res = count_uniform(65_280);
        assert_eq!(res, (65_280, 0));

        let res = count_uniform(65_281);
        assert_eq!(res, (65_281, 0));

        let res = count_uniform(65_535);
        assert_eq!(res, (65_535, 0));

        let res = count_uniform(65_536);
        assert_eq!(res, (65_536, 0));

        let res = count_uniform(65_537);
        assert_eq!(res, (65_537, 0));

        let res = count_uniform(97_919);
        assert_eq!(res, (97_919, 0));

        let res = count_uniform(97_920);
        assert_eq!(res, (97_920, 0));

        let res = count_uniform(97_921);
        assert_eq!(res, (97_921, 0));

        let res = count_uniform(130_559);
        assert_eq!(res, (130_559, 0));

        let res = count_uniform(130_560);
        assert_eq!(res, (130_560, 0));

        let res = count_uniform(130_561);
        assert_eq!(res, (130_561, 0));

        let res = count_uniform(131_072);
        assert_eq!(res, (131_072, 0));

        let res = count_uniform(131_073);
        assert_eq!(res, (131_073, 0));

        let res = count_uniform(200_000);
        assert_eq!(res, (200_000, 0));

        let res = first_single_byte_count_mismatch(129);
        assert_eq!(res, None);

        let res = first_single_byte_count_mismatch(273);
        assert_eq!(res, None);

        let res = count_every_nth(70_000, 3);
        assert_eq!(res, 23_334);

        let res = count_every_nth(140_000, 3);
        assert_eq!(res, 46_667);

        let res = count_every_nth(140_000, 7);
        assert_eq!(res, 20_000);
    }

    #[test]
    fn simd_ascii_case_conversion_edge_cases() {
        fn case_conversion_matches_scalar(len: usize) -> (bool, bool) {
            let input: Vec<u8> = (0..len).map(|i| (i % 256) as u8).collect();
            let want_lo: Vec<u8> = input.iter().map(u8::to_ascii_lowercase).collect();
            let want_hi: Vec<u8> = input.iter().map(u8::to_ascii_uppercase).collect();
            (
                simd_str::to_ascii_lowercase(&input) == want_lo,
                simd_str::to_ascii_uppercase(&input) == want_hi,
            )
        }

        let res = simd_str::to_ascii_lowercase(b"");
        assert_eq!(res, b"");

        let res = simd_str::to_ascii_uppercase(b"");
        assert_eq!(res, b"");

        let res = simd_str::to_ascii_lowercase(b"@AZ[`az{\x1f\x20\x7f\x80\"\\");
        assert_eq!(res, b"@az[`az{\x1f\x20\x7f\x80\"\\");

        let res = simd_str::to_ascii_uppercase(b"@AZ[`az{\x1f\x20\x7f\x80\"\\");
        assert_eq!(res, b"@AZ[`AZ{\x1f\x20\x7f\x80\"\\");

        let res = simd_str::to_ascii_lowercase(
            "Café ÜBER — naïve résumé ABCDEFGHIJKLMNOPQRSTUVWXYZ αβγ 日本語 1234567890!".as_bytes(),
        );
        assert_eq!(
            res,
            "café Über — naïve résumé abcdefghijklmnopqrstuvwxyz αβγ 日本語 1234567890!".as_bytes()
        );

        let res = simd_str::to_ascii_uppercase(
            "Café ÜBER — naïve résumé abcdefghijklmnopqrstuvwxyz αβγ 日本語 1234567890!".as_bytes(),
        );
        assert_eq!(
            res,
            "CAFé ÜBER — NAïVE RéSUMé ABCDEFGHIJKLMNOPQRSTUVWXYZ αβγ 日本語 1234567890!".as_bytes()
        );

        let res = case_conversion_matches_scalar(1);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(15);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(16);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(17);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(31);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(32);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(63);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(64);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(65);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(128);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(129);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(256);
        assert_eq!(res, (true, true));

        let res = case_conversion_matches_scalar(65_537);
        assert_eq!(res, (true, true));

        fn lowercase_into_bytes(input: &[u8]) -> Vec<u8> {
            let mut into_buf = [core::mem::MaybeUninit::<u8>::uninit(); 64];
            simd_str::to_ascii_lowercase_into(input, &mut into_buf[..input.len()]);
            into_buf[..input.len()]
                .iter()
                .map(|b| unsafe { b.assume_init() })
                .collect()
        }

        fn uppercase_into_bytes(input: &[u8]) -> Vec<u8> {
            let mut into_buf = [core::mem::MaybeUninit::<u8>::uninit(); 64];
            simd_str::to_ascii_uppercase_into(input, &mut into_buf[..input.len()]);
            into_buf[..input.len()]
                .iter()
                .map(|b| unsafe { b.assume_init() })
                .collect()
        }

        let sample = b"AbCdEfGhIjKlMnOpQrStUvWxYz0123456789!@#AbCdEfGhIjKlMnOpQrStUvWxY";

        let lo = lowercase_into_bytes(&sample[..0]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..0]));
        let up = uppercase_into_bytes(&sample[..0]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..0]));

        let lo = lowercase_into_bytes(&sample[..1]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..1]));
        let up = uppercase_into_bytes(&sample[..1]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..1]));

        let lo = lowercase_into_bytes(&sample[..15]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..15]));
        let up = uppercase_into_bytes(&sample[..15]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..15]));

        let lo = lowercase_into_bytes(&sample[..16]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..16]));
        let up = uppercase_into_bytes(&sample[..16]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..16]));

        let lo = lowercase_into_bytes(&sample[..31]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..31]));
        let up = uppercase_into_bytes(&sample[..31]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..31]));

        let lo = lowercase_into_bytes(&sample[..32]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..32]));
        let up = uppercase_into_bytes(&sample[..32]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..32]));

        let lo = lowercase_into_bytes(&sample[..63]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..63]));
        let up = uppercase_into_bytes(&sample[..63]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..63]));

        let lo = lowercase_into_bytes(&sample[..64]);
        assert_eq!(lo, simd_str::to_ascii_lowercase(&sample[..64]));
        let up = uppercase_into_bytes(&sample[..64]);
        assert_eq!(up, simd_str::to_ascii_uppercase(&sample[..64]));
    }

    #[test]
    fn simd_needs_json_escape_edge_cases() {
        fn escape_with_byte_at(len: usize, pos: usize, byte: u8) -> bool {
            let mut buf = vec![b' '; len];
            buf[pos] = byte;
            simd_str::needs_json_escape(&buf)
        }

        fn escape_boundary(len: usize) -> [bool; 6] {
            let tail = len - 1;
            [
                simd_str::needs_json_escape(&vec![0x20u8; len]),
                escape_with_byte_at(len, tail, 0x7f),
                escape_with_byte_at(len, tail, 0x80),
                escape_with_byte_at(len, tail, 0x1f),
                escape_with_byte_at(len, tail, b'"'),
                escape_with_byte_at(len, tail, b'\\'),
            ]
        }

        fn escape_at_pos(len: usize, pos: usize) -> [bool; 7] {
            [
                escape_with_byte_at(len, pos, 0x00),
                escape_with_byte_at(len, pos, 0x1f),
                escape_with_byte_at(len, pos, 0x20),
                escape_with_byte_at(len, pos, b'"'),
                escape_with_byte_at(len, pos, b'\\'),
                escape_with_byte_at(len, pos, 0x80),
                escape_with_byte_at(len, pos, 0xff),
            ]
        }

        fn escape_non_ascii_span(len: usize) -> bool {
            let buf: Vec<u8> = (0..len).map(|i| 0x80u8 + (i % 128) as u8).collect();
            simd_str::needs_json_escape(&buf)
        }

        fn first_escape_mismatch(len: usize, byte: u8, expected: bool) -> Option<usize> {
            (0..len).find(|&pos| escape_with_byte_at(len, pos, byte) != expected)
        }

        fn first_byte_value_mismatch(len: usize, pos: usize) -> Option<u8> {
            (0u8..=u8::MAX).find(|&byte| {
                let want = byte < 0x20 || byte == b'"' || byte == b'\\';
                escape_with_byte_at(len, pos, byte) != want
            })
        }

        fn escape_hash_with_byte_at(len: usize, hash_pos: usize, pos: usize, byte: u8) -> bool {
            let mut buf = vec![b' '; len];
            buf[hash_pos] = b'#';
            buf[pos] = byte;
            simd_str::needs_json_escape(&buf)
        }

        fn first_len_mismatch(max_len: usize, byte: u8, expected: bool) -> Option<usize> {
            (1..=max_len).find(|&len| escape_with_byte_at(len, len - 1, byte) != expected)
        }

        let res = simd_str::needs_json_escape(b"");
        assert!(!res);

        let res = simd_str::needs_json_escape(b" !#\x7f\x80\xff");
        assert!(!res);

        let res = simd_str::needs_json_escape(b"short\x1f");
        assert!(res);

        let res = simd_str::needs_json_escape(b"short\"");
        assert!(res);

        let res = simd_str::needs_json_escape(b"short\\");
        assert!(res);

        let res = escape_boundary(16);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(32);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(64);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(128);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(129);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(1_024);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(1_025);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(2_048);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(2_049);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(4_096);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(4_097);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(65_537);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_at_pos(4_200, 0);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_at_pos(4_200, 1_023);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_at_pos(4_200, 1_024);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_at_pos(4_200, 2_047);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_at_pos(4_200, 2_048);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_at_pos(4_200, 4_095);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_at_pos(4_200, 4_096);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_at_pos(4_200, 4_199);
        assert_eq!(res, [true, true, false, true, true, false, false]);

        let res = escape_non_ascii_span(4_200);
        assert!(!res);

        let res = first_escape_mismatch(129, 0x00, true);
        assert_eq!(res, None);

        let res = first_escape_mismatch(129, 0x1f, true);
        assert_eq!(res, None);

        let res = first_escape_mismatch(129, b'"', true);
        assert_eq!(res, None);

        let res = first_escape_mismatch(129, b'\\', true);
        assert_eq!(res, None);

        let res = first_escape_mismatch(129, 0x20, false);
        assert_eq!(res, None);

        let res = first_escape_mismatch(129, 0x80, false);
        assert_eq!(res, None);

        let res = first_escape_mismatch(129, 0xff, false);
        assert_eq!(res, None);

        let res = first_byte_value_mismatch(17, 16);
        assert_eq!(res, None);

        let res = first_byte_value_mismatch(270, 269);
        assert_eq!(res, None);

        let res = first_byte_value_mismatch(16_385, 16_383);
        assert_eq!(res, None);

        let res = first_len_mismatch(270, 0x1f, true);
        assert_eq!(res, None);

        let res = first_len_mismatch(270, b'"', true);
        assert_eq!(res, None);

        let res = first_len_mismatch(270, b'\\', true);
        assert_eq!(res, None);

        let res = first_len_mismatch(270, b'#', false);
        assert_eq!(res, None);

        let res = escape_boundary(8_192);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(8_193);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(16_384);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = escape_boundary(16_385);
        assert_eq!(res, [false, false, false, true, true, true]);

        let res = simd_str::needs_json_escape(&vec![b'#'; 16_500]);
        assert!(!res);

        let res = escape_hash_with_byte_at(16_500, 0, 64, b'\\');
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 0, 256, b'\\');
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 0, 256, b'"');
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 0, 256, 0x00);
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 16_384, 16_448, b'\\');
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 16_384, 16_499, b'\\');
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 16_384, 16_499, b'"');
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 16_384, 16_499, 0x1f);
        assert!(res);

        let res = escape_hash_with_byte_at(16_500, 16_384, 16_448, b' ');
        assert!(!res);
    }
}
