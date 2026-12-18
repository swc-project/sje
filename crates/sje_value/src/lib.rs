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
    fn i32_stack_formatting() {
        let mut buf = [0u8; 12];

        assert_eq!(format_i32_buf(0, &mut buf), "0");
        assert_eq!(format_js_i32(0), "0");

        assert_eq!(format_i32_buf(1, &mut buf), "1");
        assert_eq!(format_i32_buf(-1, &mut buf), "-1");

        assert_eq!(format_i32_buf(9, &mut buf), "9");
        assert_eq!(format_i32_buf(10, &mut buf), "10");
        assert_eq!(format_i32_buf(99, &mut buf), "99");
        assert_eq!(format_i32_buf(100, &mut buf), "100");

        assert_eq!(format_i32_buf(12345, &mut buf), "12345");
        assert_eq!(format_i32_buf(-12345, &mut buf), "-12345");

        assert_eq!(format_i32_buf(i32::MAX, &mut buf), "2147483647");
        assert_eq!(format_js_i32(i32::MAX), "2147483647");

        assert_eq!(format_i32_buf(i32::MIN, &mut buf), "-2147483648");
        assert_eq!(format_js_i32(i32::MIN), "-2147483648");
    }
}
