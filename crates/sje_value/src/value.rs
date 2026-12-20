//! NaN-boxed 64-bit JavaScript value representation.
//!
//! Layout:
//! - Any IEEE-754 `f64` (including finite numbers, `±0.0`, `±Infinity`, and
//!   canonical quiet `NaN` at `0x7FF8_0000_0000_0000`) is stored directly with
//!   `bits < INT_TAG` (`0xFFF8_8000_0000_0000`).
//! - Tagged values occupy the negative quiet-NaN space starting at
//!   `0xFFF8_8000_0000_0000`. Bits `50..=47` carry a non-zero 4-bit tag
//!   (`1..=12`) so raw x86 negative quiet `NaN` (`0xFFF8_0000_0000_0000`) can
//!   never collide with any tagged value. Bits `46..=0` carry the payload
//!   (32-bit signed integer, special constant, or 32-bit heap handle).

use core::fmt;

/// Canonical positive quiet NaN bit pattern.
pub const CANONICAL_NAN_BITS: u64 = 0x7FF8_0000_0000_0000;

/// Bit shift of the 4-bit value tag.
pub const TAG_SHIFT: u32 = 47;

/// Mask covering the sign, exponent, quiet-NaN bit, and 4-bit tag (bits 63..=47).
pub const TAG_MASK: u64 = 0xFFFF_8000_0000_0000;

/// Mask covering the 47-bit payload (bits 46..=0).
pub const PAYLOAD_MASK: u64 = 0x0000_7FFF_FFFF_FFFF;

const QNAN_NEG: u64 = 0xFFF8_0000_0000_0000;

/// Tag prefix for inline 32-bit signed integers (`i32`).
pub const INT_TAG: u64 = QNAN_NEG | (1 << TAG_SHIFT);
/// Tag prefix for singleton special values (`undefined`, `null`, `bool`, `empty`).
pub const SPECIAL_TAG: u64 = QNAN_NEG | (2 << TAG_SHIFT);
/// Tag prefix for heap strings (`StrId`).
pub const STRING_TAG: u64 = QNAN_NEG | (3 << TAG_SHIFT);
/// Tag prefix for heap plain objects (`ObjId`).
pub const OBJECT_TAG: u64 = QNAN_NEG | (4 << TAG_SHIFT);
/// Tag prefix for heap dense arrays (`ArrId`).
pub const ARRAY_TAG: u64 = QNAN_NEG | (5 << TAG_SHIFT);
/// Tag prefix for heap JS functions / closures (`FuncId`).
pub const FUNCTION_TAG: u64 = QNAN_NEG | (6 << TAG_SHIFT);
/// Tag prefix for native host functions (`NativeFnId`).
pub const NATIVE_FN_TAG: u64 = QNAN_NEG | (7 << TAG_SHIFT);
/// Tag prefix for heap `Map` instances (`MapId`).
pub const MAP_TAG: u64 = QNAN_NEG | (8 << TAG_SHIFT);
/// Tag prefix for heap `Set` instances (`SetId`).
pub const SET_TAG: u64 = QNAN_NEG | (9 << TAG_SHIFT);
/// Tag prefix for heap `Error` objects (`ErrId`).
pub const ERROR_TAG: u64 = QNAN_NEG | (10 << TAG_SHIFT);
/// Tag prefix for `Symbol` values (`SymId`).
pub const SYMBOL_TAG: u64 = QNAN_NEG | (11 << TAG_SHIFT);
/// Tag prefix for `BigInt` values (`BigIntId`).
pub const BIGINT_TAG: u64 = QNAN_NEG | (12 << TAG_SHIFT);

const UNDEFINED_PAYLOAD: u64 = 0;
const NULL_PAYLOAD: u64 = 1;
const FALSE_PAYLOAD: u64 = 2;
const TRUE_PAYLOAD: u64 = 3;
const EMPTY_PAYLOAD: u64 = 4;

macro_rules! define_handle {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $name(pub u32);

        impl $name {
            #[inline(always)]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

define_handle!(
    /// Handle to a heap-allocated or interned JavaScript string.
    StrId
);
define_handle!(
    /// Handle to a heap-allocated JavaScript object.
    ObjId
);
define_handle!(
    /// Handle to a heap-allocated JavaScript array.
    ArrId
);
define_handle!(
    /// Handle to a heap-allocated JavaScript function / closure.
    FuncId
);
define_handle!(
    /// Handle to a registered native host function.
    NativeFnId
);
define_handle!(
    /// Handle to a heap-allocated JavaScript `Map`.
    MapId
);
define_handle!(
    /// Handle to a heap-allocated JavaScript `Set`.
    SetId
);
define_handle!(
    /// Handle to a heap-allocated JavaScript `Error`.
    ErrId
);
define_handle!(
    /// Handle to a JavaScript `Symbol`.
    SymId
);
define_handle!(
    /// Handle to a heap-allocated JavaScript `BigInt`.
    BigIntId
);

/// NaN-boxed 64-bit JavaScript runtime value.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct JsValue(u64);

impl Default for JsValue {
    #[inline(always)]
    fn default() -> Self {
        Self::UNDEFINED
    }
}

impl JsValue {
    /// Canonical `NaN` value.
    pub const NAN: Self = Self(CANONICAL_NAN_BITS);
    /// `undefined` singleton.
    pub const UNDEFINED: Self = Self(SPECIAL_TAG | UNDEFINED_PAYLOAD);
    /// `null` singleton.
    pub const NULL: Self = Self(SPECIAL_TAG | NULL_PAYLOAD);
    /// `false` boolean singleton.
    pub const FALSE: Self = Self(SPECIAL_TAG | FALSE_PAYLOAD);
    /// `true` boolean singleton.
    pub const TRUE: Self = Self(SPECIAL_TAG | TRUE_PAYLOAD);
    /// Internal uninitialized / TDZ / hole sentinel.
    pub const EMPTY: Self = Self(SPECIAL_TAG | EMPTY_PAYLOAD);
    /// Integer `0`.
    pub const ZERO: Self = Self::from_i32(0);
    /// Integer `1`.
    pub const ONE: Self = Self::from_i32(1);

    /// Wraps raw NaN-boxed bits directly.
    #[inline(always)]
    pub const fn from_raw_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns the raw NaN-boxed 64-bit representation.
    #[inline(always)]
    pub const fn raw_bits(self) -> u64 {
        self.0
    }

    /// Boxes an `i32` as an inline small integer.
    #[inline(always)]
    pub const fn from_i32(v: i32) -> Self {
        Self(INT_TAG | (v as u32 as u64))
    }

    /// Boxes an `f64`, canonicalizing `NaN` so it cannot alias tagged values.
    #[inline(always)]
    pub fn from_f64(v: f64) -> Self {
        if v.is_nan() {
            Self::NAN
        } else {
            Self(v.to_bits())
        }
    }

    /// Boxes an `f64`, narrowing exact `i32` values (excluding `-0.0`) into the
    /// inline integer representation for faster downstream integer paths.
    #[inline(always)]
    pub fn from_number(v: f64) -> Self {
        if v.is_nan() {
            return Self::NAN;
        }
        let i = v as i32;
        if (i as f64) == v && !(i == 0 && v.is_sign_negative()) {
            Self::from_i32(i)
        } else {
            Self(v.to_bits())
        }
    }

    /// Boxes a `bool` branchlessly.
    #[inline(always)]
    pub const fn from_bool(b: bool) -> Self {
        Self(SPECIAL_TAG | FALSE_PAYLOAD | (b as u64))
    }

    /// Boxes a string handle.
    #[inline(always)]
    pub const fn from_str_id(id: StrId) -> Self {
        Self(STRING_TAG | (id.0 as u64))
    }

    /// Boxes an object handle.
    #[inline(always)]
    pub const fn from_obj_id(id: ObjId) -> Self {
        Self(OBJECT_TAG | (id.0 as u64))
    }

    /// Boxes an array handle.
    #[inline(always)]
    pub const fn from_arr_id(id: ArrId) -> Self {
        Self(ARRAY_TAG | (id.0 as u64))
    }

    /// Boxes a JS function / closure handle.
    #[inline(always)]
    pub const fn from_func_id(id: FuncId) -> Self {
        Self(FUNCTION_TAG | (id.0 as u64))
    }

    /// Boxes a native function handle.
    #[inline(always)]
    pub const fn from_native_fn_id(id: NativeFnId) -> Self {
        Self(NATIVE_FN_TAG | (id.0 as u64))
    }

    /// Boxes a `Map` handle.
    #[inline(always)]
    pub const fn from_map_id(id: MapId) -> Self {
        Self(MAP_TAG | (id.0 as u64))
    }

    /// Boxes a `Set` handle.
    #[inline(always)]
    pub const fn from_set_id(id: SetId) -> Self {
        Self(SET_TAG | (id.0 as u64))
    }

    /// Boxes an `Error` handle.
    #[inline(always)]
    pub const fn from_err_id(id: ErrId) -> Self {
        Self(ERROR_TAG | (id.0 as u64))
    }

    /// Boxes a `Symbol` handle.
    #[inline(always)]
    pub const fn from_sym_id(id: SymId) -> Self {
        Self(SYMBOL_TAG | (id.0 as u64))
    }

    /// Boxes a `BigInt` handle.
    #[inline(always)]
    pub const fn from_bigint_id(id: BigIntId) -> Self {
        Self(BIGINT_TAG | (id.0 as u64))
    }

    /// Returns `true` if this value is stored as an unboxed `f64`.
    #[inline(always)]
    pub const fn is_f64(self) -> bool {
        self.0 < INT_TAG
    }

    /// Returns `true` if this value is an inline `i32`.
    #[inline(always)]
    pub const fn is_i32(self) -> bool {
        (self.0 & TAG_MASK) == INT_TAG
    }

    /// Returns `true` if this value is any numeric value (`f64` or `i32`).
    #[inline(always)]
    pub const fn is_number(self) -> bool {
        self.0 < SPECIAL_TAG
    }

    /// Returns `true` if this value is `undefined`.
    #[inline(always)]
    pub const fn is_undefined(self) -> bool {
        self.0 == Self::UNDEFINED.0
    }

    /// Returns `true` if this value is `null`.
    #[inline(always)]
    pub const fn is_null(self) -> bool {
        self.0 == Self::NULL.0
    }

    /// Returns `true` if this value is `null` or `undefined`.
    #[inline(always)]
    pub const fn is_nullish(self) -> bool {
        (self.0 & !1) == Self::UNDEFINED.0
    }

    /// Returns `true` if this value is `true` or `false`.
    #[inline(always)]
    pub const fn is_bool(self) -> bool {
        (self.0 & !1) == Self::FALSE.0
    }

    /// Returns `true` if this value is the internal `EMPTY` sentinel.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == Self::EMPTY.0
    }

    /// Returns `true` if this value is a heap string handle.
    #[inline(always)]
    pub const fn is_string(self) -> bool {
        (self.0 & TAG_MASK) == STRING_TAG
    }

    /// Returns `true` if this value is a plain object handle.
    #[inline(always)]
    pub const fn is_object(self) -> bool {
        (self.0 & TAG_MASK) == OBJECT_TAG
    }

    /// Returns `true` if this value is an array handle.
    #[inline(always)]
    pub const fn is_array(self) -> bool {
        (self.0 & TAG_MASK) == ARRAY_TAG
    }

    /// Returns `true` if this value is a JS function handle.
    #[inline(always)]
    pub const fn is_function(self) -> bool {
        (self.0 & TAG_MASK) == FUNCTION_TAG
    }

    /// Returns `true` if this value is a native function handle.
    #[inline(always)]
    pub const fn is_native_fn(self) -> bool {
        (self.0 & TAG_MASK) == NATIVE_FN_TAG
    }

    /// Returns `true` if this value is callable (JS or native function).
    #[inline(always)]
    pub const fn is_callable(self) -> bool {
        let tag = self.0 & TAG_MASK;
        tag == FUNCTION_TAG || tag == NATIVE_FN_TAG
    }

    /// Returns `true` if this value is a `Map` handle.
    #[inline(always)]
    pub const fn is_map(self) -> bool {
        (self.0 & TAG_MASK) == MAP_TAG
    }

    /// Returns `true` if this value is a `Set` handle.
    #[inline(always)]
    pub const fn is_set(self) -> bool {
        (self.0 & TAG_MASK) == SET_TAG
    }

    /// Returns `true` if this value is an `Error` handle.
    #[inline(always)]
    pub const fn is_error(self) -> bool {
        (self.0 & TAG_MASK) == ERROR_TAG
    }

    /// Returns `true` if this value is a `Symbol` handle.
    #[inline(always)]
    pub const fn is_symbol(self) -> bool {
        (self.0 & TAG_MASK) == SYMBOL_TAG
    }

    /// Returns `true` if this value is a `BigInt` handle.
    #[inline(always)]
    pub const fn is_bigint(self) -> bool {
        (self.0 & TAG_MASK) == BIGINT_TAG
    }

    /// Returns `true` if this value holds any heap-managed reference.
    #[inline(always)]
    pub const fn is_heap_ref(self) -> bool {
        self.0 >= STRING_TAG
    }

    /// Returns `true` if this value is any object type (object, array, function,
    /// map, set, or error).
    #[inline(always)]
    pub const fn is_object_like(self) -> bool {
        self.0 >= OBJECT_TAG && self.0 < SYMBOL_TAG
    }

    /// Extracts the `i32` if this value is an inline integer.
    #[inline(always)]
    pub const fn as_i32(self) -> Option<i32> {
        if self.is_i32() {
            Some(self.0 as u32 as i32)
        } else {
            None
        }
    }

    /// Extracts the `i32` payload assuming `self.is_i32()`.
    #[inline(always)]
    pub const fn as_i32_unchecked(self) -> i32 {
        self.0 as u32 as i32
    }

    /// Extracts the `f64` if this value is stored as an unboxed `f64`.
    #[inline(always)]
    pub fn as_f64_only(self) -> Option<f64> {
        if self.is_f64() {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    /// Extracts the numeric value as `f64` if this value is either `i32` or `f64`.
    #[inline(always)]
    pub fn as_number(self) -> Option<f64> {
        if self.is_i32() {
            Some(self.as_i32_unchecked() as f64)
        } else if self.is_f64() {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    /// Extracts the `bool` if this value is a boolean.
    #[inline(always)]
    pub const fn as_bool(self) -> Option<bool> {
        if self.is_bool() {
            Some((self.0 & 1) != 0)
        } else {
            None
        }
    }

    /// Extracts the string handle if this value is a string.
    #[inline(always)]
    pub const fn as_str_id(self) -> Option<StrId> {
        if self.is_string() {
            Some(StrId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the object handle if this value is a plain object.
    #[inline(always)]
    pub const fn as_obj_id(self) -> Option<ObjId> {
        if self.is_object() {
            Some(ObjId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the array handle if this value is an array.
    #[inline(always)]
    pub const fn as_arr_id(self) -> Option<ArrId> {
        if self.is_array() {
            Some(ArrId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the JS function handle if this value is a JS function.
    #[inline(always)]
    pub const fn as_func_id(self) -> Option<FuncId> {
        if self.is_function() {
            Some(FuncId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the native function handle if this value is a native function.
    #[inline(always)]
    pub const fn as_native_fn_id(self) -> Option<NativeFnId> {
        if self.is_native_fn() {
            Some(NativeFnId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the `Map` handle if this value is a `Map`.
    #[inline(always)]
    pub const fn as_map_id(self) -> Option<MapId> {
        if self.is_map() {
            Some(MapId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the `Set` handle if this value is a `Set`.
    #[inline(always)]
    pub const fn as_set_id(self) -> Option<SetId> {
        if self.is_set() {
            Some(SetId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the `Error` handle if this value is an `Error`.
    #[inline(always)]
    pub const fn as_err_id(self) -> Option<ErrId> {
        if self.is_error() {
            Some(ErrId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the `Symbol` handle if this value is a `Symbol`.
    #[inline(always)]
    pub const fn as_sym_id(self) -> Option<SymId> {
        if self.is_symbol() {
            Some(SymId(self.0 as u32))
        } else {
            None
        }
    }

    /// Extracts the `BigInt` handle if this value is a `BigInt`.
    #[inline(always)]
    pub const fn as_bigint_id(self) -> Option<BigIntId> {
        if self.is_bigint() {
            Some(BigIntId(self.0 as u32))
        } else {
            None
        }
    }

    /// Returns the ECMAScript `typeof` tag string for this value.
    #[inline(always)]
    pub const fn typeof_str(self) -> &'static str {
        if self.is_number() {
            "number"
        } else if self.is_undefined() || self.is_empty() {
            "undefined"
        } else if self.is_bool() {
            "boolean"
        } else if self.is_string() {
            "string"
        } else if self.is_callable() {
            "function"
        } else if self.is_symbol() {
            "symbol"
        } else if self.is_bigint() {
            "bigint"
        } else {
            // `null`, objects, arrays, maps, sets, errors all report "object".
            "object"
        }
    }

    /// Evaluates `ToBoolean` without heap access. Returns `None` only for
    /// strings and `BigInt` values, whose truthiness depends on heap content.
    #[inline(always)]
    pub fn to_boolean_fast(self) -> Option<bool> {
        if self.is_bool() {
            Some((self.0 & 1) != 0)
        } else if self.is_i32() {
            Some(self.as_i32_unchecked() != 0)
        } else if self.is_f64() {
            let n = f64::from_bits(self.0);
            Some(n != 0.0 && !n.is_nan())
        } else if self.is_nullish() || self.is_empty() {
            Some(false)
        } else if self.is_string() || self.is_bigint() {
            None
        } else {
            // Objects, arrays, functions, maps, sets, errors, symbols are truthy.
            Some(true)
        }
    }

    /// Evaluates `ToNumber` for non-string, non-object primitives.
    /// Returns `None` for strings, objects, and symbols.
    #[inline(always)]
    pub fn to_number_fast(self) -> Option<f64> {
        if self.is_i32() {
            Some(self.as_i32_unchecked() as f64)
        } else if self.is_f64() {
            Some(f64::from_bits(self.0))
        } else if self.is_bool() {
            Some(if (self.0 & 1) != 0 { 1.0 } else { 0.0 })
        } else if self.is_null() {
            Some(0.0)
        } else if self.is_undefined() {
            Some(f64::NAN)
        } else {
            None
        }
    }

    /// Evaluates strict equality (`===`) without heap access when possible.
    /// Returns `None` only for distinct string or `BigInt` IDs.
    #[inline(always)]
    pub fn strict_eq_fast(self, rhs: Self) -> Option<bool> {
        if self.0 == rhs.0 {
            if self.is_f64() {
                let n = f64::from_bits(self.0);
                return Some(!n.is_nan());
            }
            return Some(true);
        }
        if self.is_number() && rhs.is_number() {
            let a = self.as_number().unwrap();
            let b = rhs.as_number().unwrap();
            return Some(a == b);
        }
        if (self.is_string() && rhs.is_string()) || (self.is_bigint() && rhs.is_bigint()) {
            return None;
        }
        Some(false)
    }

    /// Evaluates `SameValueZero` (used by `Map`, `Set`, `Array.prototype.includes`)
    /// without heap access when possible. Returns `None` only for distinct string
    /// or `BigInt` IDs.
    #[inline(always)]
    pub fn same_value_zero_fast(self, rhs: Self) -> Option<bool> {
        if self.0 == rhs.0 {
            return Some(true);
        }
        if self.is_number() && rhs.is_number() {
            let a = self.as_number().unwrap();
            let b = rhs.as_number().unwrap();
            return Some(a == b || (a.is_nan() && b.is_nan()));
        }
        if (self.is_string() && rhs.is_string()) || (self.is_bigint() && rhs.is_bigint()) {
            return None;
        }
        Some(false)
    }

    /// Evaluates `SameValue` (`Object.is`) without heap access when possible.
    /// Returns `None` only for distinct string or `BigInt` IDs.
    #[inline(always)]
    pub fn same_value_fast(self, rhs: Self) -> Option<bool> {
        if self.0 == rhs.0 {
            return Some(true);
        }
        if self.is_number() && rhs.is_number() {
            let a = self.as_number().unwrap();
            let b = rhs.as_number().unwrap();
            if a.is_nan() && b.is_nan() {
                return Some(true);
            }
            if a == 0.0 && b == 0.0 {
                return Some(a.is_sign_positive() == b.is_sign_positive());
            }
            return Some(a == b);
        }
        if (self.is_string() && rhs.is_string()) || (self.is_bigint() && rhs.is_bigint()) {
            return None;
        }
        Some(false)
    }

    /// Fast numeric addition when both operands are numbers.
    #[inline(always)]
    pub fn add_numbers(self, rhs: Self) -> Self {
        if self.is_i32() && rhs.is_i32() {
            let a = self.as_i32_unchecked();
            let b = rhs.as_i32_unchecked();
            match a.checked_add(b) {
                Some(sum) => Self::from_i32(sum),
                None => Self::from_f64((a as f64) + (b as f64)),
            }
        } else {
            let a = self.as_number().unwrap_or(f64::NAN);
            let b = rhs.as_number().unwrap_or(f64::NAN);
            Self::from_f64(a + b)
        }
    }

    /// Fast numeric subtraction when both operands are numbers.
    #[inline(always)]
    pub fn sub_numbers(self, rhs: Self) -> Self {
        if self.is_i32() && rhs.is_i32() {
            let a = self.as_i32_unchecked();
            let b = rhs.as_i32_unchecked();
            match a.checked_sub(b) {
                Some(diff) => Self::from_i32(diff),
                None => Self::from_f64((a as f64) - (b as f64)),
            }
        } else {
            let a = self.as_number().unwrap_or(f64::NAN);
            let b = rhs.as_number().unwrap_or(f64::NAN);
            Self::from_f64(a - b)
        }
    }

    /// Fast numeric multiplication when both operands are numbers.
    #[inline(always)]
    pub fn mul_numbers(self, rhs: Self) -> Self {
        if self.is_i32() && rhs.is_i32() {
            let a = self.as_i32_unchecked();
            let b = rhs.as_i32_unchecked();
            // Preserve -0.0 when multiplying 0 by a negative integer.
            if (a == 0 && b < 0) || (b == 0 && a < 0) {
                return Self::from_f64(-0.0);
            }
            match a.checked_mul(b) {
                Some(prod) => Self::from_i32(prod),
                None => Self::from_f64((a as f64) * (b as f64)),
            }
        } else {
            let a = self.as_number().unwrap_or(f64::NAN);
            let b = rhs.as_number().unwrap_or(f64::NAN);
            Self::from_f64(a * b)
        }
    }

    /// Fast numeric division when both operands are numbers.
    #[inline(always)]
    pub fn div_numbers(self, rhs: Self) -> Self {
        let a = self.as_number().unwrap_or(f64::NAN);
        let b = rhs.as_number().unwrap_or(f64::NAN);
        Self::from_number(a / b)
    }

    /// Fast numeric remainder when both operands are numbers.
    #[inline(always)]
    pub fn rem_numbers(self, rhs: Self) -> Self {
        if self.is_i32() && rhs.is_i32() {
            let a = self.as_i32_unchecked();
            let b = rhs.as_i32_unchecked();
            if b != 0 && !(a == i32::MIN && b == -1) {
                let r = a % b;
                if r == 0 && a < 0 {
                    return Self::from_f64(-0.0);
                }
                return Self::from_i32(r);
            }
        }
        let a = self.as_number().unwrap_or(f64::NAN);
        let b = rhs.as_number().unwrap_or(f64::NAN);
        Self::from_f64(a % b)
    }
}

/// ECMAScript `ToInt32` abstract operation (ECMA-262 §7.1.6).
#[inline]
pub fn to_int32(n: f64) -> i32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let truncated = n.trunc();
    let modulo = truncated.rem_euclid(4_294_967_296.0);
    (modulo as u32) as i32
}

/// ECMAScript `ToUint32` abstract operation (ECMA-262 §7.1.7).
#[inline]
pub fn to_uint32(n: f64) -> u32 {
    to_int32(n) as u32
}

/// Formats a JavaScript `f64` number into its ECMAScript string representation.
pub fn format_js_number(n: f64) -> String {
    if n.is_nan() {
        return "NaN".to_owned();
    }
    if n == 0.0 {
        return "0".to_owned();
    }
    if n.is_infinite() {
        return if n.is_sign_negative() {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        };
    }
    let abs = n.abs();
    if n.fract() == 0.0 && abs < 1e21 {
        if abs <= 9_007_199_254_740_991.0 {
            return (n as i64).to_string();
        }
        if abs < 1e15 {
            return format!("{n:.0}");
        }
    }
    if !(1e-6..1e21).contains(&abs) {
        let s = format!("{n:e}");
        if let Some((mantissa, exp)) = s.split_once('e') {
            let sign = if exp.starts_with('-') { "" } else { "+" };
            return format!("{mantissa}e{sign}{exp}");
        }
        return s;
    }
    n.to_string()
}

const DEC_DIGITS_LUT: &[u8; 200] = b"\
    0001020304050607080910111213141516171819\
    2021222324252627282930313233343536373839\
    4041424344454647484950515253545556575859\
    6061626364656667686970717273747576777879\
    8081828384858687888990919293949596979899";

const POW10_U32: [u32; 10] = [
    0,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
];

/// Returns the exact base-10 ASCII byte length of `n` (`1..=11`).
#[inline(always)]
pub fn i32_decimal_len(n: i32) -> usize {
    let neg = usize::from(n < 0);
    let v = n.unsigned_abs();
    let bits = 32 - (v | 1).leading_zeros();
    let t = ((bits * 1233) >> 12) as usize;
    // SAFETY: `(v | 1).leading_zeros() <= 31`, so `1 <= bits <= 32` and
    // `t = (bits * 1233) >> 12` is always in `0..=9`, within `POW10_U32`.
    let pow10 = unsafe { *POW10_U32.get_unchecked(t) };
    neg + t + usize::from(v >= pow10)
}

/// Writes the base-10 ASCII representation of `n` directly into `out`, which
/// must have exact length `i32_decimal_len(n)`.
///
/// # Panics
///
/// Panics if `out.len() != i32_decimal_len(n)`.
#[inline(always)]
pub fn write_i32_exact(n: i32, out: &mut [core::mem::MaybeUninit<u8>]) {
    assert_eq!(out.len(), i32_decimal_len(n));
    // SAFETY: The assertion above guarantees `out.len() == i32_decimal_len(n)`.
    unsafe { write_i32_exact_unchecked(n, out) }
}

/// Writes the base-10 ASCII representation of `n` directly into `out`, which
/// must have exact length `i32_decimal_len(n)`.
///
/// # Safety
///
/// The caller must ensure `out.len() == i32_decimal_len(n)`.
#[inline(always)]
pub unsafe fn write_i32_exact_unchecked(n: i32, out: &mut [core::mem::MaybeUninit<u8>]) {
    let mut pos = out.len();
    debug_assert_eq!(pos, i32_decimal_len(n));
    let mut mag = n.unsigned_abs();
    let ptr = out.as_mut_ptr().cast::<u8>();

    // SAFETY: Caller guarantees `pos == i32_decimal_len(n)`, so every decrement
    // stays in `0..out.len()` and every LUT slice `rem..rem + 2` is in `0..200`.
    unsafe {
        while mag >= 100 {
            let rem = ((mag % 100) * 2) as usize;
            mag /= 100;
            pos -= 2;
            core::ptr::copy_nonoverlapping(DEC_DIGITS_LUT.as_ptr().add(rem), ptr.add(pos), 2);
        }

        if mag < 10 {
            pos -= 1;
            *ptr.add(pos) = b'0' + (mag as u8);
        } else {
            let rem = (mag * 2) as usize;
            pos -= 2;
            core::ptr::copy_nonoverlapping(DEC_DIGITS_LUT.as_ptr().add(rem), ptr.add(pos), 2);
        }

        if n < 0 {
            pos -= 1;
            *ptr.add(pos) = b'-';
        }
    }
    debug_assert_eq!(pos, 0);
}

/// Writes the base-10 ASCII representation of `n` starting at `out[0]` and
/// returns the exact number of bytes written (`1..=11`).
#[inline(always)]
pub fn write_i32_forward(n: i32, out: &mut [core::mem::MaybeUninit<u8>; 11]) -> usize {
    let u = n as u32;
    let dst = out.as_mut_ptr().cast::<u8>();
    if u < 10_000 {
        // SAFETY: `u < 10_000` implies `0 <= n < 10_000`, every LUT offset is
        // in `0..=198`, and `dst` points to an 11-byte writable buffer (`>= 4`).
        unsafe {
            if u < 100 {
                if u < 10 {
                    *dst = b'0' + (u as u8);
                    return 1;
                }
                let idx = (u * 2) as usize;
                core::ptr::copy_nonoverlapping(DEC_DIGITS_LUT.as_ptr().add(idx), dst, 2);
                return 2;
            }
            let q = u / 100;
            let r = ((u - q * 100) * 2) as usize;
            if q < 10 {
                *dst = b'0' + (q as u8);
                core::ptr::copy_nonoverlapping(DEC_DIGITS_LUT.as_ptr().add(r), dst.add(1), 2);
                return 3;
            }
            let hi = (q * 2) as usize;
            core::ptr::copy_nonoverlapping(DEC_DIGITS_LUT.as_ptr().add(hi), dst, 2);
            core::ptr::copy_nonoverlapping(DEC_DIGITS_LUT.as_ptr().add(r), dst.add(2), 2);
            return 4;
        }
    }
    let len = i32_decimal_len(n);
    // SAFETY: `len == i32_decimal_len(n)` is always in `1..=11 == out.len()`.
    unsafe {
        write_i32_exact_unchecked(n, out.get_unchecked_mut(..len));
    }
    len
}

/// Formats an `i32` into a caller-provided stack buffer in base 10 without allocating.
#[inline]
pub fn format_i32_buf(n: i32, buf: &mut [u8; 12]) -> &str {
    let mut mag = n.unsigned_abs();
    let mut pos = buf.len();

    while mag >= 100 {
        let rem = ((mag % 100) * 2) as usize;
        mag /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_LUT[rem];
        buf[pos + 1] = DEC_DIGITS_LUT[rem + 1];
    }

    if mag < 10 {
        pos -= 1;
        buf[pos] = b'0' + (mag as u8);
    } else {
        let rem = (mag * 2) as usize;
        pos -= 2;
        buf[pos] = DEC_DIGITS_LUT[rem];
        buf[pos + 1] = DEC_DIGITS_LUT[rem + 1];
    }

    if n < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }

    // SAFETY: Every byte written to `buf[pos..]` is an ASCII decimal digit
    // (`b'0'..=b'9'`) or `b'-'`, which is always valid UTF-8.
    unsafe { core::str::from_utf8_unchecked(&buf[pos..]) }
}

/// Formats an `i32` directly into a string without float conversion.
#[inline]
pub fn format_js_i32(n: i32) -> String {
    let mut buf = [0u8; 12];
    format_i32_buf(n, &mut buf).to_owned()
}

impl fmt::Debug for JsValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_i32() {
            write!(f, "JsValue::Int({})", self.as_i32_unchecked())
        } else if self.is_f64() {
            write!(f, "JsValue::Float({})", f64::from_bits(self.0))
        } else if self.is_undefined() {
            write!(f, "JsValue::Undefined")
        } else if self.is_null() {
            write!(f, "JsValue::Null")
        } else if let Some(b) = self.as_bool() {
            write!(f, "JsValue::Bool({b})")
        } else if self.is_empty() {
            write!(f, "JsValue::Empty")
        } else if let Some(id) = self.as_str_id() {
            write!(f, "JsValue::String({id:?})")
        } else if let Some(id) = self.as_obj_id() {
            write!(f, "JsValue::Object({id:?})")
        } else if let Some(id) = self.as_arr_id() {
            write!(f, "JsValue::Array({id:?})")
        } else if let Some(id) = self.as_func_id() {
            write!(f, "JsValue::Function({id:?})")
        } else if let Some(id) = self.as_native_fn_id() {
            write!(f, "JsValue::NativeFn({id:?})")
        } else if let Some(id) = self.as_map_id() {
            write!(f, "JsValue::Map({id:?})")
        } else if let Some(id) = self.as_set_id() {
            write!(f, "JsValue::Set({id:?})")
        } else if let Some(id) = self.as_err_id() {
            write!(f, "JsValue::Error({id:?})")
        } else if let Some(id) = self.as_sym_id() {
            write!(f, "JsValue::Symbol({id:?})")
        } else if let Some(id) = self.as_bigint_id() {
            write!(f, "JsValue::BigInt({id:?})")
        } else {
            write!(f, "JsValue::Raw(0x{:016x})", self.0)
        }
    }
}
