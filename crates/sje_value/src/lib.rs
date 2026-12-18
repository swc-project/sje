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
    fn simd_is_ascii_edge_cases() {
        fn with_byte_at(len: usize, pos: usize, byte: u8) -> Vec<u8> {
            let mut buf = vec![0x7fu8; len];
            buf[pos] = byte;
            buf
        }

        assert!(simd_str::is_ascii(b""));

        assert!(simd_str::is_ascii(&[0x7f; 15]));
        assert!(!simd_str::is_ascii(&with_byte_at(15, 14, 0x80)));

        for len in [16, 32, 64, 128, 256, 1024, 1025, 65_537] {
            assert!(simd_str::is_ascii(&vec![0x7fu8; len]));
            assert!(!simd_str::is_ascii(&with_byte_at(len, len - 1, 0x80)));
        }

        for pos in 0..129 {
            assert!(!simd_str::is_ascii(&with_byte_at(129, pos, 0x80)));
            assert!(!simd_str::is_ascii(&with_byte_at(129, pos, 0xff)));
        }

        assert!(!simd_str::is_ascii(&with_byte_at(65_537, 1023, 0x80)));
        assert!(!simd_str::is_ascii(&with_byte_at(65_537, 1024, 0x80)));
    }

    #[test]
    fn simd_find_byte_and_find_bytes_edge_cases() {
        fn with_byte_at(len: usize, pos: usize, byte: u8) -> Vec<u8> {
            let mut buf = vec![b'a'; len];
            buf[pos] = byte;
            buf
        }

        fn with_slice_at(len: usize, pos: usize, needle: &[u8]) -> Vec<u8> {
            let mut buf = vec![b'a'; len];
            buf[pos..pos + needle.len()].copy_from_slice(needle);
            buf
        }

        assert_eq!(simd_str::find_byte(b"", b'x'), None);
        assert_eq!(simd_str::find_byte(b"short", b't'), Some(4));
        assert_eq!(simd_str::find_byte(b"short", b'z'), None);

        for len in [16, 32, 64, 128, 129, 65_537] {
            assert_eq!(simd_str::find_byte(&vec![b'a'; len], b'z'), None);
            assert_eq!(
                simd_str::find_byte(&with_byte_at(len, len - 1, b'z'), b'z'),
                Some(len - 1)
            );
        }

        for pos in 0..129 {
            let mut buf = with_byte_at(135, pos, b'z');
            buf[134] = b'z';
            assert_eq!(simd_str::find_byte(&buf, b'z'), Some(pos));
        }

        assert_eq!(simd_str::find_bytes(b"", b""), Some(0));
        assert_eq!(simd_str::find_bytes(b"abc", b""), Some(0));
        assert_eq!(simd_str::find_bytes(b"ab", b"abc"), None);
        assert_eq!(simd_str::find_bytes(b"short needle", b"n"), Some(6));
        assert_eq!(simd_str::find_bytes(b"short needle", b"le"), Some(10));

        for needle in [b"xy".as_slice(), b"xyz", b"wxyz", b"needle-123"] {
            for pos in 0..129 {
                let buf = with_slice_at(129 + needle.len(), pos, needle);
                assert_eq!(simd_str::find_bytes(&buf, needle), Some(pos));
            }
        }

        let mut false_pos = vec![b'a'; 200];
        false_pos[10..15].copy_from_slice(b"n___t");
        false_pos[70..75].copy_from_slice(b"n__xt");
        false_pos[130..135].copy_from_slice(b"n12xt");
        assert_eq!(simd_str::find_bytes(&false_pos, b"n12xt"), Some(130));

        let large_haystack = with_slice_at(65_537, 65_530, b"endmark");
        assert_eq!(
            simd_str::find_bytes(&large_haystack, b"endmark"),
            Some(65_530)
        );
        assert_eq!(simd_str::find_bytes(&large_haystack, b"absent!"), None);
    }

    #[test]
    fn simd_count_byte_edge_cases() {
        assert_eq!(simd_str::count_byte(b"", b'a'), 0);
        assert_eq!(simd_str::count_byte(b"ababa", b'a'), 3);

        for len in [
            15, 16, 31, 32, 48, 63, 64, 127, 128, 255, 256, 4_032, 4_033, 5_000, 8_064, 16_319,
            16_320, 16_321, 32_639, 32_640, 32_641, 65_279, 65_280, 65_281, 65_535, 65_536, 65_537,
        ] {
            assert_eq!(simd_str::count_byte(&vec![b'x'; len], b'x'), len);
            assert_eq!(simd_str::count_byte(&vec![b'x'; len], b'y'), 0);
        }

        for pos in 0..129 {
            let mut buf = vec![b'a'; 129];
            buf[pos] = b'z';
            assert_eq!(simd_str::count_byte(&buf, b'z'), 1);
        }

        let alternating: Vec<u8> = (0..70_000)
            .map(|i| if i % 3 == 0 { b'\n' } else { b'a' })
            .collect();
        let expected = alternating.iter().filter(|&&b| b == b'\n').count();
        assert_eq!(simd_str::count_byte(&alternating, b'\n'), expected);
    }

    #[test]
    fn simd_ascii_case_conversion_edge_cases() {
        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let expected_lower: Vec<u8> = all_bytes.iter().map(u8::to_ascii_lowercase).collect();
        let expected_upper: Vec<u8> = all_bytes.iter().map(u8::to_ascii_uppercase).collect();

        assert_eq!(simd_str::to_ascii_lowercase(b""), b"");
        assert_eq!(simd_str::to_ascii_uppercase(b""), b"");

        let boundaries = b"@AZ[`az{\x1f\x20\x7f\x80\"\\";
        assert_eq!(
            simd_str::to_ascii_lowercase(boundaries),
            b"@az[`az{\x1f\x20\x7f\x80\"\\"
        );
        assert_eq!(
            simd_str::to_ascii_uppercase(boundaries),
            b"@AZ[`AZ{\x1f\x20\x7f\x80\"\\"
        );

        assert_eq!(simd_str::to_ascii_lowercase(&all_bytes), expected_lower);
        assert_eq!(simd_str::to_ascii_uppercase(&all_bytes), expected_upper);

        for len in [15, 16, 32, 64, 128, 129, 65_537] {
            let input: Vec<u8> = (0..len).map(|i| (i % 256) as u8).collect();
            let want_lo: Vec<u8> = input.iter().map(u8::to_ascii_lowercase).collect();
            let want_hi: Vec<u8> = input.iter().map(u8::to_ascii_uppercase).collect();
            assert_eq!(simd_str::to_ascii_lowercase(&input), want_lo);
            assert_eq!(simd_str::to_ascii_uppercase(&input), want_hi);
        }
    }

    #[test]
    fn simd_needs_json_escape_edge_cases() {
        fn with_byte_at(len: usize, pos: usize, byte: u8) -> Vec<u8> {
            let mut buf = vec![b' '; len];
            buf[pos] = byte;
            buf
        }

        assert!(!simd_str::needs_json_escape(b""));
        assert!(!simd_str::needs_json_escape(b" !#\x7f\x80\xff"));
        assert!(simd_str::needs_json_escape(b"short\x1f"));
        assert!(simd_str::needs_json_escape(b"short\""));
        assert!(simd_str::needs_json_escape(b"short\\"));

        for len in [16, 32, 64, 128, 129, 65_537] {
            assert!(!simd_str::needs_json_escape(&vec![0x20u8; len]));
            assert!(!simd_str::needs_json_escape(&with_byte_at(
                len,
                len - 1,
                0x7f
            )));
            assert!(!simd_str::needs_json_escape(&with_byte_at(
                len,
                len - 1,
                0x80
            )));
            assert!(simd_str::needs_json_escape(&with_byte_at(
                len,
                len - 1,
                0x1f
            )));
            assert!(simd_str::needs_json_escape(&with_byte_at(
                len,
                len - 1,
                b'"'
            )));
            assert!(simd_str::needs_json_escape(&with_byte_at(
                len,
                len - 1,
                b'\\'
            )));
        }

        for pos in 0..129 {
            assert!(simd_str::needs_json_escape(&with_byte_at(129, pos, 0x00)));
            assert!(simd_str::needs_json_escape(&with_byte_at(129, pos, 0x1f)));
            assert!(simd_str::needs_json_escape(&with_byte_at(129, pos, b'"')));
            assert!(simd_str::needs_json_escape(&with_byte_at(129, pos, b'\\')));
            assert!(!simd_str::needs_json_escape(&with_byte_at(129, pos, 0x20)));
        }
    }
}
