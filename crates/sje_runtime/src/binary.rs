//! ECMAScript binary data: `ArrayBuffer` (with resize/transfer), `SharedArrayBuffer`,
//! `DataView` (including ES2025 `Float16`), all 12 `TypedArray`s (including `Float16Array`
//! and ES2025 `Uint8Array` base64/hex methods), and `Atomics` (including `Atomics.pause`).

use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use sje_value::{JsValue, ObjId};

use crate::{
    error::{JsError, JsResult},
    exotic::{ExoticObject, IterKind},
    heap::{Heap, JsInvoker, NativeCallSlots, PropKey},
};

fn validate_buffer_length(len: usize, max_len: Option<usize>) -> JsResult<()> {
    if max_len.is_some_and(|max| len > max) {
        return Err(JsError::range_error("byteLength exceeds maxByteLength"));
    }
    Ok(())
}

fn reserve_buffer(data: &mut Vec<u8>, len: usize) -> JsResult<()> {
    data.try_reserve_exact(len.saturating_sub(data.len()))
        .map_err(|_| JsError::range_error("Cannot allocate array buffer"))
}

/// Backing storage of an `ArrayBuffer` or `SharedArrayBuffer`.
#[derive(Clone, Debug)]
pub struct ArrayBufferState {
    pub data: Vec<u8>,
    pub max_byte_length: Option<usize>,
    pub detached: bool,
    pub shared: bool,
    /// Whether the buffer has the `[[ArrayBufferIsImmutable]]` slot of the
    /// Immutable ArrayBuffer proposal. Its bytes never change after creation.
    pub immutable: bool,
}

/// Internal slots of a `DataView`.
#[derive(Clone, Copy, Debug)]
pub struct DataViewState {
    pub buffer: ObjId,
    pub byte_offset: usize,
    /// `None` means length-tracking on a resizable/growable buffer.
    pub byte_length: Option<usize>,
}

/// Element type of an ECMAScript TypedArray.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedArrayKind {
    Int8,
    Uint8,
    Uint8Clamped,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float16,
    Float32,
    Float64,
    BigInt64,
    BigUint64,
}

impl TypedArrayKind {
    #[inline(always)]
    pub const fn elem_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Uint8Clamped => 1,
            Self::Int16 | Self::Uint16 | Self::Float16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 | Self::BigInt64 | Self::BigUint64 => 8,
        }
    }

    #[inline(always)]
    pub const fn is_bigint(self) -> bool {
        matches!(self, Self::BigInt64 | Self::BigUint64)
    }

    #[inline(always)]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Int8 => "Int8Array",
            Self::Uint8 => "Uint8Array",
            Self::Uint8Clamped => "Uint8ClampedArray",
            Self::Int16 => "Int16Array",
            Self::Uint16 => "Uint16Array",
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Float16 => "Float16Array",
            Self::Float32 => "Float32Array",
            Self::Float64 => "Float64Array",
            Self::BigInt64 => "BigInt64Array",
            Self::BigUint64 => "BigUint64Array",
        }
    }

    #[inline(always)]
    pub const fn is_integer_atomic(self) -> bool {
        matches!(
            self,
            Self::Int8
                | Self::Uint8
                | Self::Int16
                | Self::Uint16
                | Self::Int32
                | Self::Uint32
                | Self::BigInt64
                | Self::BigUint64
        )
    }
}

/// Pending asynchronous waiter registered by `Atomics.waitAsync`.
#[derive(Clone, Copy, Debug)]
pub struct AtomicWaiter {
    pub buffer: ObjId,
    pub byte_offset: usize,
    pub promise: ObjId,
    pub deadline: Option<Instant>,
}

/// Internal slots of a `TypedArray`.
#[derive(Clone, Copy, Debug)]
pub struct TypedArrayState {
    pub kind: TypedArrayKind,
    pub buffer: ObjId,
    pub byte_offset: usize,
    /// `None` means length-tracking on a resizable/growable buffer.
    pub length: Option<usize>,
}

// ============================================================================
// IEEE 754 binary16 (Float16) Exact Conversion (ES2025)
// ============================================================================

/// Converts IEEE 754 binary16 (`u16` bits) to `f64`.
#[inline]
pub fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal binary16 -> normalized f32
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            (sign << 31) | (0xFF << 23)
        } else {
            (sign << 31) | (0xFF << 23) | (mant << 13) | 0x0040_0000
        }
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits) as f64
}

/// Converts `f64` to IEEE 754 binary16 (`u16` bits) using direct round-to-nearest-even.
#[inline]
pub fn f64_to_f16_bits(val: f64) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp == 0x7FF {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 42) as u16);
    }
    if exp == 0 {
        // f64 zero or subnormal (< 2^-1022) always underflows to signed zero in binary16.
        return sign;
    }

    let half_exp = exp - 1023 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00; // Overflow to infinity
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign; // Underflow to signed zero (< 2^-25)
        }
        let full_mant = mant | (1u64 << 52);
        let shift = (43 - half_exp) as u32;
        let half_mant = full_mant >> shift;
        let rem = full_mant & ((1u64 << shift) - 1);
        let halfway = 1u64 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    let half_mant = (mant >> 42) as u16;
    let rem = mant & ((1u64 << 42) - 1);
    let halfway = 1u64 << 41;
    let mut result = sign | ((half_exp as u16) << 10) | half_mant;
    if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
        result += 1;
    }
    result
}

// ============================================================================
// Heap Helpers for Binary Data Objects
// ============================================================================

impl Heap {
    /// Allocates an `ArrayBuffer` or `SharedArrayBuffer`.
    pub fn alloc_array_buffer(
        &mut self,
        byte_len: usize,
        max_byte_length: Option<usize>,
        shared: bool,
    ) -> JsResult<ObjId> {
        validate_buffer_length(byte_len, max_byte_length)?;
        let proto = if shared {
            self.protos.shared_array_buffer_proto
        } else {
            self.protos.array_buffer_proto
        };
        self.check_heap_request(byte_len.saturating_add(size_of::<crate::JsObject>()))?;
        let mut data = Vec::new();
        reserve_buffer(&mut data, byte_len)?;
        self.charge_buffer_growth(byte_len)?;
        data.resize(byte_len, 0);
        let state = ArrayBufferState {
            data,
            max_byte_length,
            detached: false,
            shared,
            immutable: false,
        };
        Ok(self.alloc_exotic_object(Some(proto), ExoticObject::ArrayBuffer(Box::new(state))))
    }

    /// Allocates a `TypedArray` viewing `buffer`.
    pub fn alloc_typed_array(
        &mut self,
        kind: TypedArrayKind,
        buffer: ObjId,
        byte_offset: usize,
        length: Option<usize>,
    ) -> ObjId {
        let proto = self.typed_array_proto(kind);
        self.alloc_exotic_object(
            Some(proto),
            ExoticObject::TypedArray(Box::new(TypedArrayState {
                kind,
                buffer,
                byte_offset,
                length,
            })),
        )
    }

    pub fn typed_array_proto(&self, kind: TypedArrayKind) -> ObjId {
        let idx = kind as usize;
        self.protos.typed_array_protos[idx]
    }

    /// Returns effective element length of a `TypedArray`, or `None` if the
    /// underlying buffer is detached or the view is out of bounds.
    pub fn typed_array_len_checked(&self, ta_oid: ObjId) -> Option<usize> {
        let Some(ExoticObject::TypedArray(ta)) = self.get_object(ta_oid).exotic() else {
            return None;
        };
        let Some(ExoticObject::ArrayBuffer(ab)) = self.get_object(ta.buffer).exotic() else {
            return None;
        };
        if ab.detached || ta.byte_offset > ab.data.len() {
            return None;
        }
        let avail_bytes = ab.data.len() - ta.byte_offset;
        match ta.length {
            Some(len) => {
                let byte_len = len.checked_mul(ta.kind.elem_size())?;
                (byte_len <= avail_bytes).then_some(len)
            }
            None => Some(avail_bytes / ta.kind.elem_size()),
        }
    }

    /// Returns the byte offset of a `TypedArray` (0 if underlying buffer detached or OOB).
    pub fn typed_array_byte_offset(&self, ta_oid: ObjId) -> usize {
        match self.get_object(ta_oid).exotic() {
            Some(ExoticObject::TypedArray(ta))
                if self.typed_array_len_checked(ta_oid).is_some() =>
            {
                ta.byte_offset
            }
            _ => 0,
        }
    }

    /// Returns effective element length of a `TypedArray` (0 if underlying buffer detached or OOB).
    pub fn typed_array_len(&self, ta_oid: ObjId) -> usize {
        self.typed_array_len_checked(ta_oid).unwrap_or(0)
    }

    /// Returns effective byte length of a `DataView`.
    pub fn data_view_byte_len(&self, dv_oid: ObjId) -> Option<usize> {
        let Some(ExoticObject::DataView(dv)) = self.get_object(dv_oid).exotic() else {
            return None;
        };
        let Some(ExoticObject::ArrayBuffer(ab)) = self.get_object(dv.buffer).exotic() else {
            return None;
        };
        if ab.detached || dv.byte_offset > ab.data.len() {
            return None;
        }
        let avail = ab.data.len() - dv.byte_offset;
        match dv.byte_length {
            Some(l) if l <= avail => Some(l),
            Some(_) => None,
            None => Some(avail),
        }
    }

    /// Fast indexed element read on a `TypedArray`.
    pub fn typed_array_get_elem(&mut self, ta_oid: ObjId, idx: usize) -> JsValue {
        let (kind, buf_oid, byte_offset, len) = {
            let Some(ExoticObject::TypedArray(ta)) = self.get_object(ta_oid).exotic() else {
                return JsValue::UNDEFINED;
            };
            let len = self.typed_array_len(ta_oid);
            (ta.kind, ta.buffer, ta.byte_offset, len)
        };
        if idx >= len {
            return JsValue::UNDEFINED;
        }
        let off = byte_offset + idx * kind.elem_size();
        let Some(ExoticObject::ArrayBuffer(ab)) = self.get_object(buf_oid).exotic() else {
            return JsValue::UNDEFINED;
        };
        let slice = &ab.data[off..off + kind.elem_size()];
        match kind {
            TypedArrayKind::Int8 => JsValue::from_i32(slice[0] as i8 as i32),
            TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
                JsValue::from_i32(slice[0] as i32)
            }
            TypedArrayKind::Int16 => {
                JsValue::from_i32(i16::from_ne_bytes(slice.try_into().unwrap()) as i32)
            }
            TypedArrayKind::Uint16 => {
                JsValue::from_i32(u16::from_ne_bytes(slice.try_into().unwrap()) as i32)
            }
            TypedArrayKind::Int32 => {
                JsValue::from_i32(i32::from_ne_bytes(slice.try_into().unwrap()))
            }
            TypedArrayKind::Uint32 => {
                JsValue::from_number(u32::from_ne_bytes(slice.try_into().unwrap()) as f64)
            }
            TypedArrayKind::Float16 => {
                let bits = u16::from_ne_bytes(slice.try_into().unwrap());
                JsValue::from_number(f16_bits_to_f64(bits))
            }
            TypedArrayKind::Float32 => {
                JsValue::from_number(f32::from_ne_bytes(slice.try_into().unwrap()) as f64)
            }
            TypedArrayKind::Float64 => {
                JsValue::from_number(f64::from_ne_bytes(slice.try_into().unwrap()))
            }
            TypedArrayKind::BigInt64 => {
                let v = i64::from_ne_bytes(slice.try_into().unwrap());
                JsValue::from_bigint_id(self.alloc_bigint(BigInt::from(v)))
            }
            TypedArrayKind::BigUint64 => {
                let v = u64::from_ne_bytes(slice.try_into().unwrap());
                JsValue::from_bigint_id(self.alloc_bigint(BigInt::from(v)))
            }
        }
    }

    /// Converts a JS value to `BigInt` per ECMA-262 `ToBigInt` abstract operation.
    pub fn to_bigint_checked(
        &mut self,
        invoker: &mut dyn JsInvoker,
        val: JsValue,
    ) -> JsResult<BigInt> {
        let prim = self.to_primitive(invoker, val, crate::ops::PrimitiveHint::Number)?;
        if let Some(bid) = prim.as_bigint_id() {
            return Ok(self.get_bigint(bid).clone());
        }
        if let Some(b) = prim.as_bool() {
            return Ok(BigInt::from(if b { 1 } else { 0 }));
        }
        if let Some(sid) = prim.as_str_id() {
            let s = self.get_str(sid).trim().to_owned();
            if s.is_empty() {
                return Ok(BigInt::from(0));
            }
            return crate::ops::parse_js_bigint_str(&s)
                .ok_or_else(|| JsError::syntax_error(format!("Cannot convert '{s}' to a BigInt")));
        }
        Err(JsError::type_error("Cannot convert value to a BigInt"))
    }

    /// Returns whether `buf_oid` is an immutable `ArrayBuffer` (`IsImmutableBuffer`).
    #[inline]
    pub fn array_buffer_is_immutable(&self, buf_oid: ObjId) -> bool {
        matches!(
            self.get_object(buf_oid).exotic(),
            Some(ExoticObject::ArrayBuffer(ab)) if ab.immutable
        )
    }

    /// Returns whether the `TypedArray` `ta_oid` views an immutable `ArrayBuffer`.
    #[inline]
    pub fn typed_array_is_immutable(&self, ta_oid: ObjId) -> bool {
        match self.get_object(ta_oid).exotic() {
            Some(ExoticObject::TypedArray(ta)) => self.array_buffer_is_immutable(ta.buffer),
            _ => false,
        }
    }

    /// Returns the element index when `key` names an own element of the `TypedArray`
    /// `oid`, that is, a canonical numeric string that is a valid integer index.
    pub fn typed_array_own_index(&self, oid: ObjId, key: PropKey) -> Option<usize> {
        let PropKey::Str(s) = key else {
            return None;
        };
        if !matches!(
            self.get_object(oid).exotic(),
            Some(ExoticObject::TypedArray(_))
        ) {
            return None;
        }
        let num = canonical_numeric_index_string(self.get_str(s))?;
        valid_integer_index(num, self.typed_array_len_checked(oid)?)
    }

    /// Indexed element write on a `TypedArray` per its `[[Set]]` with the array as
    /// the receiver.
    ///
    /// Returns `Ok(false)` without converting `val` when the buffer is immutable.
    /// Otherwise performs `TypedArraySetElement` (which ignores an index outside the
    /// view) and returns `Ok(true)`.
    pub fn typed_array_set_elem(
        &mut self,
        invoker: &mut dyn JsInvoker,
        ta_oid: ObjId,
        idx: usize,
        val: JsValue,
    ) -> JsResult<bool> {
        let (kind, buf_oid, byte_offset) = {
            let Some(ExoticObject::TypedArray(ta)) = self.get_object(ta_oid).exotic() else {
                return Ok(true);
            };
            (ta.kind, ta.buffer, ta.byte_offset)
        };
        if self.array_buffer_is_immutable(buf_oid) {
            return Ok(false);
        }
        let bytes_to_write = encode_ta_elem(self, invoker, kind, val)?;

        let len = self.typed_array_len(ta_oid);
        if idx >= len {
            return Ok(true);
        }
        let sz = kind.elem_size();
        let off = byte_offset + idx * sz;
        if let Some(ExoticObject::ArrayBuffer(ab)) = self.get_object_mut(buf_oid).exotic_mut()
            && !ab.detached
            && off + sz <= ab.data.len()
        {
            ab.data[off..off + sz].copy_from_slice(&bytes_to_write[..sz]);
        }
        Ok(true)
    }

    /// Writes a canonical numeric index on a `TypedArray` per its `[[Set]]` with the
    /// array as the receiver.
    ///
    /// Returns `Ok(false)` without converting `val` when the buffer is immutable.
    /// Otherwise performs `TypedArraySetElement`: converts `val` unconditionally,
    /// then writes only when `num` is a valid integer index within the current view
    /// bounds, and returns `Ok(true)`.
    pub fn typed_array_set_canonical_index(
        &mut self,
        invoker: &mut dyn JsInvoker,
        ta_oid: ObjId,
        num: f64,
        val: JsValue,
    ) -> JsResult<bool> {
        let (kind, buf_oid, byte_offset) = {
            let Some(ExoticObject::TypedArray(ta)) = self.get_object(ta_oid).exotic() else {
                return Ok(true);
            };
            (ta.kind, ta.buffer, ta.byte_offset)
        };
        if self.array_buffer_is_immutable(buf_oid) {
            return Ok(false);
        }
        let bytes_to_write = encode_ta_elem(self, invoker, kind, val)?;
        let Some(len) = self.typed_array_len_checked(ta_oid) else {
            return Ok(true);
        };
        let Some(idx) = valid_integer_index(num, len) else {
            return Ok(true);
        };
        let sz = kind.elem_size();
        let off = byte_offset + idx * sz;
        if let Some(ExoticObject::ArrayBuffer(ab)) = self.get_object_mut(buf_oid).exotic_mut()
            && !ab.detached
            && off + sz <= ab.data.len()
        {
            ab.data[off..off + sz].copy_from_slice(&bytes_to_write[..sz]);
        }
        Ok(true)
    }

    /// Reads dynamic exotic properties (`byteLength`, `length`, `buffer`, `byteOffset`,
    /// and canonical numeric indices) on `TypedArray` objects.
    ///
    /// `ArrayBuffer`, `SharedArrayBuffer`, and `DataView` have no such own properties:
    /// their accessors live on the prototypes.
    pub fn binary_get_prop(&mut self, oid: ObjId, key_str: &str) -> Option<JsValue> {
        match self.get_object(oid).exotic() {
            Some(ExoticObject::TypedArray(ta)) => {
                let (kind, buf) = (ta.kind, ta.buffer);
                match key_str {
                    "buffer" => Some(JsValue::from_obj_id(buf)),
                    "byteOffset" => Some(JsValue::from_number(
                        self.typed_array_byte_offset(oid) as f64
                    )),
                    "length" => Some(JsValue::from_number(self.typed_array_len(oid) as f64)),
                    "byteLength" => Some(JsValue::from_number(
                        (self.typed_array_len(oid) * kind.elem_size()) as f64,
                    )),
                    _ => {
                        if let Some(num) = canonical_numeric_index_string(key_str) {
                            let len = self.typed_array_len(oid);
                            return Some(match valid_integer_index(num, len) {
                                Some(idx) => self.typed_array_get_elem(oid, idx),
                                None => JsValue::UNDEFINED,
                            });
                        }
                        None
                    }
                }
            }
            _ => None,
        }
    }
}

/// ECMA-262 7.1.21 `CanonicalNumericIndexString(argument)`.
#[inline]
pub fn canonical_numeric_index_string(s: &str) -> Option<f64> {
    if s == "-0" {
        return Some(-0.0);
    }
    if s == "NaN" {
        return Some(f64::NAN);
    }
    if s == "Infinity" {
        return Some(f64::INFINITY);
    }
    if s == "-Infinity" {
        return Some(f64::NEG_INFINITY);
    }
    let first = *s.as_bytes().first()?;
    if first != b'-' && !first.is_ascii_digit() {
        return None;
    }
    if first.is_ascii_digit() && s.bytes().all(|b| b.is_ascii_digit()) {
        if s.len() > 1 && first == b'0' {
            return None;
        }
        if let Ok(u) = s.parse::<u64>()
            && u <= 9_007_199_254_740_991
        {
            return Some(u as f64);
        }
    }
    let n = s.parse::<f64>().ok()?;
    if !n.is_finite() {
        return None;
    }
    (sje_value::format_js_number(n) == s).then_some(n)
}

/// ECMA-262 10.4.5.9 `IsValidIntegerIndex(O, index)` given current TypedArray length.
#[inline]
pub fn valid_integer_index(n: f64, len: usize) -> Option<usize> {
    if !n.is_finite() || n.fract() != 0.0 {
        return None;
    }
    if n == 0.0 && n.is_sign_negative() {
        return None;
    }
    if n < 0.0 || n >= len as f64 {
        return None;
    }
    Some(n as usize)
}

fn encode_ta_elem(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    kind: TypedArrayKind,
    val: JsValue,
) -> JsResult<[u8; 8]> {
    if kind.is_bigint() {
        let bi = heap.to_bigint_checked(invoker, val)?;
        Ok(match kind {
            TypedArrayKind::BigInt64 => bigint_to_i64_wrap(&bi).to_ne_bytes(),
            TypedArrayKind::BigUint64 => bigint_to_u64_wrap(&bi).to_ne_bytes(),
            _ => unreachable!(),
        })
    } else {
        let n = heap.to_number_checked(invoker, val)?;
        let mut b = [0u8; 8];
        match kind {
            TypedArrayKind::Int8 => b[0] = (f64_to_i32_wrap(n) as i8) as u8,
            TypedArrayKind::Uint8 => b[0] = f64_to_u32_wrap(n) as u8,
            TypedArrayKind::Uint8Clamped => b[0] = f64_to_uint8_clamped(n),
            TypedArrayKind::Int16 => {
                b[..2].copy_from_slice(&(f64_to_i32_wrap(n) as i16).to_ne_bytes());
            }
            TypedArrayKind::Uint16 => {
                b[..2].copy_from_slice(&(f64_to_u32_wrap(n) as u16).to_ne_bytes());
            }
            TypedArrayKind::Int32 => {
                b[..4].copy_from_slice(&f64_to_i32_wrap(n).to_ne_bytes());
            }
            TypedArrayKind::Uint32 => {
                b[..4].copy_from_slice(&f64_to_u32_wrap(n).to_ne_bytes());
            }
            TypedArrayKind::Float16 => {
                b[..2].copy_from_slice(&f64_to_f16_bits(n).to_ne_bytes());
            }
            TypedArrayKind::Float32 => {
                b[..4].copy_from_slice(&(n as f32).to_ne_bytes());
            }
            TypedArrayKind::Float64 => {
                b.copy_from_slice(&n.to_ne_bytes());
            }
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => unreachable!(),
        }
        Ok(b)
    }
}

#[inline]
fn f64_to_i32_wrap(n: f64) -> i32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let m = n.trunc().rem_euclid(4294967296.0) as u32;
    m as i32
}

#[inline]
fn f64_to_u32_wrap(n: f64) -> u32 {
    f64_to_i32_wrap(n) as u32
}

#[inline]
fn f64_to_uint8_clamped(n: f64) -> u8 {
    if n.is_nan() || n <= 0.0 {
        return 0;
    }
    if n >= 255.0 {
        return 255;
    }
    // Round half to even per ECMA-262 ToUint8Clamp
    let f = n.floor();
    let frac = n - f;
    if frac < 0.5 {
        f as u8
    } else if frac > 0.5 {
        (f + 1.0) as u8
    } else if (f as u8).is_multiple_of(2) {
        f as u8
    } else {
        (f + 1.0) as u8
    }
}

fn bigint_to_u64_wrap(bi: &BigInt) -> u64 {
    let modulus = BigInt::from(1u128 << 64);
    let mut rem = bi % &modulus;
    if rem.sign() == num_bigint::Sign::Minus {
        rem += &modulus;
    }
    rem.to_u64().unwrap_or(0)
}

fn bigint_to_i64_wrap(bi: &BigInt) -> i64 {
    bigint_to_u64_wrap(bi) as i64
}

// ============================================================================
// Built-in Installation: ArrayBuffer, SharedArrayBuffer, DataView, TypedArrays, Atomics
// ============================================================================

#[cold]
pub fn install_binary_builtins(heap: &mut Heap) {
    let proto_key = heap.well_known.prototype;
    let sym_tag = heap.well_known_symbols.to_string_tag;
    let sym_iter = heap.well_known_symbols.iterator;

    // --- ArrayBuffer ---
    let ab_proto = heap.protos.array_buffer_proto;
    heap.install_methods(
        ab_proto,
        &[
            ("slice", 2, ab_slice),
            ("resize", 1, ab_resize),
            ("transfer", 0, ab_transfer),
            ("transferToFixedLength", 0, ab_transfer_fixed),
            ("transferToImmutable", 0, ab_transfer_to_immutable),
            ("sliceToImmutable", 2, ab_slice_to_immutable),
        ],
    );
    define_getters(
        heap,
        ab_proto,
        &[
            ("byteLength", "get byteLength", ab_get_byte_length),
            ("maxByteLength", "get maxByteLength", ab_get_max_byte_length),
            ("resizable", "get resizable", ab_get_resizable),
            ("detached", "get detached", ab_get_detached),
            ("immutable", "get immutable", ab_get_immutable),
        ],
    );
    define_to_string_tag(heap, ab_proto, "ArrayBuffer");
    let ab_ctor = heap.alloc_object();
    heap.array_buffer_ctor = Some(ab_ctor);
    let ab_slots = new_only_ctor_slots(heap, "ArrayBuffer", 1, ab_ctor_fn);
    heap.init_builtin_function(ab_ctor, ab_slots, Some(ab_proto));
    install_method(heap, ab_ctor, "isView", 1, ab_is_view);
    define_species_getter(heap, ab_ctor);
    heap.set_global("ArrayBuffer", JsValue::from_obj_id(ab_ctor));

    // --- SharedArrayBuffer ---
    let sab_proto = heap.protos.shared_array_buffer_proto;
    install_method(heap, sab_proto, "slice", 2, sab_slice);
    install_method(heap, sab_proto, "grow", 1, sab_grow);
    define_getters(
        heap,
        sab_proto,
        &[
            ("byteLength", "get byteLength", sab_get_byte_length),
            (
                "maxByteLength",
                "get maxByteLength",
                sab_get_max_byte_length,
            ),
            ("growable", "get growable", sab_get_growable),
        ],
    );
    define_to_string_tag(heap, sab_proto, "SharedArrayBuffer");
    let sab_ctor = heap.alloc_object();
    heap.shared_array_buffer_ctor = Some(sab_ctor);
    let sab_slots = new_only_ctor_slots(heap, "SharedArrayBuffer", 1, sab_ctor_fn);
    heap.init_builtin_function(sab_ctor, sab_slots, Some(sab_proto));
    define_species_getter(heap, sab_ctor);
    heap.set_global("SharedArrayBuffer", JsValue::from_obj_id(sab_ctor));

    // --- DataView ---
    let dv_proto = heap.protos.data_view_proto;
    let dv_methods: &[(&str, u16, crate::heap::NativeFn)] = &[
        ("getInt8", 1, dv_get_i8),
        ("setInt8", 2, dv_set_i8),
        ("getUint8", 1, dv_get_u8),
        ("setUint8", 2, dv_set_u8),
        ("getInt16", 1, dv_get_i16),
        ("setInt16", 2, dv_set_i16),
        ("getUint16", 1, dv_get_u16),
        ("setUint16", 2, dv_set_u16),
        ("getInt32", 1, dv_get_i32),
        ("setInt32", 2, dv_set_i32),
        ("getUint32", 1, dv_get_u32),
        ("setUint32", 2, dv_set_u32),
        ("getFloat16", 1, dv_get_f16),
        ("setFloat16", 2, dv_set_f16),
        ("getFloat32", 1, dv_get_f32),
        ("setFloat32", 2, dv_set_f32),
        ("getFloat64", 1, dv_get_f64),
        ("setFloat64", 2, dv_set_f64),
        ("getBigInt64", 1, dv_get_bi64),
        ("setBigInt64", 2, dv_set_bi64),
        ("getBigUint64", 1, dv_get_bu64),
        ("setBigUint64", 2, dv_set_bu64),
    ];
    heap.install_methods(dv_proto, dv_methods);
    define_getters(
        heap,
        dv_proto,
        &[
            ("buffer", "get buffer", dv_get_buffer),
            ("byteLength", "get byteLength", dv_get_byte_length),
            ("byteOffset", "get byteOffset", dv_get_byte_offset),
        ],
    );
    define_to_string_tag(heap, dv_proto, "DataView");
    let dv_ctor = heap.alloc_object();
    heap.data_view_ctor = Some(dv_ctor);
    let dv_slots = new_only_ctor_slots(heap, "DataView", 1, dv_ctor_fn);
    heap.init_builtin_function(dv_ctor, dv_slots, Some(dv_proto));
    heap.set_global("DataView", JsValue::from_obj_id(dv_ctor));

    // --- %TypedArray%.prototype (shared base prototype) ---
    let ta_base = heap.protos.typed_array_base_proto;
    let ta_methods: &[(&str, u16, crate::heap::NativeFn)] = &[
        ("at", 1, ta_at),
        ("set", 1, ta_set),
        ("subarray", 2, ta_subarray),
        ("slice", 2, ta_slice),
        ("fill", 1, ta_fill),
        ("copyWithin", 2, ta_copy_within),
        ("reverse", 0, ta_reverse),
        ("toReversed", 0, ta_to_reversed),
        ("sort", 1, ta_sort),
        ("toSorted", 1, ta_to_sorted),
        ("with", 2, ta_with),
        ("map", 1, ta_map),
        ("filter", 1, ta_filter),
        ("forEach", 1, ta_for_each),
        ("reduce", 1, ta_reduce),
        ("reduceRight", 1, ta_reduce_right),
        ("every", 1, ta_every),
        ("some", 1, ta_some),
        ("find", 1, ta_find),
        ("findIndex", 1, ta_find_index),
        ("findLast", 1, ta_find_last),
        ("findLastIndex", 1, ta_find_last_index),
        ("includes", 1, ta_includes),
        ("indexOf", 1, ta_index_of),
        ("lastIndexOf", 1, ta_last_index_of),
        ("join", 1, ta_join),
        ("toLocaleString", 0, ta_to_locale_string),
        ("values", 0, ta_values),
        ("keys", 0, ta_keys),
        ("entries", 0, ta_entries),
    ];
    install_hidden_methods(heap, ta_base, ta_methods);
    let k_values = heap.intern("values");
    let ta_val_fn = heap.get_object_prop(ta_base, k_values);
    define_hidden_data(heap, ta_base, PropKey::Sym(sym_iter), ta_val_fn, true, true);
    // ECMA-262 23.2.3.35: `%TypedArray%.prototype.toString` is `Array.prototype.toString`.
    let k_to_string = heap.intern("toString");
    let array_to_string = heap.get_object_prop(heap.protos.array_proto, k_to_string);
    define_hidden_data(
        heap,
        ta_base,
        PropKey::Str(k_to_string),
        array_to_string,
        true,
        true,
    );
    define_getters(
        heap,
        ta_base,
        &[
            ("buffer", "get buffer", ta_get_buffer),
            ("byteLength", "get byteLength", ta_get_byte_length),
            ("byteOffset", "get byteOffset", ta_get_byte_offset),
            ("length", "get length", ta_get_length),
        ],
    );
    define_getter(
        heap,
        ta_base,
        PropKey::Sym(sym_tag),
        "get [Symbol.toStringTag]",
        ta_get_to_string_tag,
    );

    // --- %TypedArray% (abstract constructor shared by all 12 TypedArray constructors) ---
    let ta_abstract_state = heap.alloc_object();
    let ta_abstract = heap.alloc_exotic_object(
        Some(heap.protos.function_proto),
        ExoticObject::BoundNative {
            func: ta_abstract_ctor,
            state: ta_abstract_state,
            is_constructor: true,
        },
    );
    define_function_name_and_length(heap, ta_abstract, "TypedArray", 0);
    define_hidden_data(
        heap,
        ta_abstract,
        PropKey::Str(proto_key),
        JsValue::from_obj_id(ta_base),
        false,
        false,
    );
    install_hidden_methods(
        heap,
        ta_abstract,
        &[("from", 1, ta_static_from), ("of", 0, ta_static_of)],
    );
    define_species_getter(heap, ta_abstract);
    let k_ctor = heap.well_known.constructor;
    define_hidden_data(
        heap,
        ta_base,
        PropKey::Str(k_ctor),
        JsValue::from_obj_id(ta_abstract),
        true,
        true,
    );

    // Install all 12 TypedArray constructors
    let kinds = [
        TypedArrayKind::Int8,
        TypedArrayKind::Uint8,
        TypedArrayKind::Uint8Clamped,
        TypedArrayKind::Int16,
        TypedArrayKind::Uint16,
        TypedArrayKind::Int32,
        TypedArrayKind::Uint32,
        TypedArrayKind::Float16,
        TypedArrayKind::Float32,
        TypedArrayKind::Float64,
        TypedArrayKind::BigInt64,
        TypedArrayKind::BigUint64,
    ];
    let k_bpe = heap.intern("BYTES_PER_ELEMENT");
    for kind in kinds {
        let proto = heap.typed_array_proto(kind);
        let bpe = JsValue::from_i32(kind.elem_size() as i32);
        define_hidden_data(heap, proto, PropKey::Str(k_bpe), bpe, false, false);

        let ctor = heap.alloc_object();
        let slots = new_only_ctor_slots(heap, kind.name(), 3, ta_ctor_fn(kind));
        heap.init_builtin_function(ctor, slots, Some(proto));
        heap.set_object_prototype(ctor, Some(ta_abstract));
        heap.typed_array_ctors[kind as usize] = Some(ctor);
        define_hidden_data(heap, ctor, PropKey::Str(k_bpe), bpe, false, false);

        // ES2025 Uint8Array base64/hex methods
        if kind == TypedArrayKind::Uint8 {
            install_hidden_methods(
                heap,
                ctor,
                &[
                    ("fromBase64", 1, u8_from_base64),
                    ("fromHex", 1, u8_from_hex),
                ],
            );
            install_hidden_methods(
                heap,
                proto,
                &[
                    ("toBase64", 0, u8_to_base64),
                    ("toHex", 0, u8_to_hex),
                    ("setFromBase64", 1, u8_set_from_base64),
                    ("setFromHex", 1, u8_set_from_hex),
                ],
            );
        }

        heap.set_global(kind.name(), JsValue::from_obj_id(ctor));
    }

    // --- Atomics ---
    let atomics = heap.alloc_object();
    heap.install_methods(
        atomics,
        &[
            ("add", 3, atomics_add),
            ("sub", 3, atomics_sub),
            ("and", 3, atomics_and),
            ("or", 3, atomics_or),
            ("xor", 3, atomics_xor),
            ("exchange", 3, atomics_exchange),
            ("compareExchange", 4, atomics_compare_exchange),
            ("load", 2, atomics_load),
            ("store", 3, atomics_store),
            ("isLockFree", 1, atomics_is_lock_free),
            ("wait", 4, atomics_wait),
            ("waitAsync", 4, atomics_wait_async),
            ("notify", 3, atomics_notify),
            ("pause", 0, atomics_pause),
        ],
    );
    define_to_string_tag(heap, atomics, "Atomics");
    heap.set_global("Atomics", JsValue::from_obj_id(atomics));
}

#[inline(always)]
fn install_method(
    heap: &mut Heap,
    obj: ObjId,
    name: &str,
    arity: u16,
    func: crate::heap::NativeFn,
) {
    heap.install_method(obj, name, arity, func);
}

/// Returns the slots of a built-in constructor named `name` that runs `construct`
/// for `new` and throws a `TypeError` for a call without `new`.
fn new_only_ctor_slots(
    heap: &mut Heap,
    name: &str,
    arity: u16,
    construct: crate::heap::NativeFn,
) -> NativeCallSlots {
    NativeCallSlots {
        call: heap.register_native_fn(name, arity, throw_ctor_requires_new),
        construct: Some(heap.register_native_fn(name, arity, construct)),
        is_constructor: true,
    }
}

fn throw_ctor_requires_new(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error("Constructor requires 'new'"))
}

/// Defines a non-enumerable built-in data property.
fn define_hidden_data(
    heap: &mut Heap,
    obj: ObjId,
    key: PropKey,
    value: JsValue,
    writable: bool,
    configurable: bool,
) {
    heap.object_define_own_property(
        obj,
        key,
        Some(value),
        Some(writable),
        None,
        None,
        Some(false),
        Some(configurable),
    )
    .expect("built-in data property definition");
}

/// Defines a non-enumerable, configurable built-in getter named `fn_name`.
fn define_getter(
    heap: &mut Heap,
    obj: ObjId,
    key: PropKey,
    fn_name: &str,
    func: crate::heap::NativeFn,
) {
    let getter = JsValue::from_native_fn_id(heap.register_native_fn(fn_name, 0, func));
    heap.object_define_own_property(
        obj,
        key,
        None,
        None,
        Some(getter),
        Some(JsValue::UNDEFINED),
        Some(false),
        Some(true),
    )
    .expect("built-in accessor property definition");
}

/// Defines non-enumerable, configurable built-in getters as `(key, fn_name, func)`.
fn define_getters(heap: &mut Heap, obj: ObjId, getters: &[(&str, &str, crate::heap::NativeFn)]) {
    for &(name, fn_name, func) in getters {
        let key = PropKey::Str(heap.intern(name));
        define_getter(heap, obj, key, fn_name, func);
    }
}

/// Defines the `get [Symbol.species]` accessor, which returns the `this` value.
fn define_species_getter(heap: &mut Heap, ctor: ObjId) {
    let key = PropKey::Sym(heap.well_known_symbols.species);
    define_getter(heap, ctor, key, "get [Symbol.species]", get_species);
}

/// Defines a non-writable, non-enumerable, configurable `@@toStringTag` property.
fn define_to_string_tag(heap: &mut Heap, obj: ObjId, tag: &str) {
    let key = PropKey::Sym(heap.well_known_symbols.to_string_tag);
    let tag = JsValue::from_str_id(heap.intern(tag));
    define_hidden_data(heap, obj, key, tag, false, true);
}

/// Installs native methods as writable, non-enumerable, configurable properties.
fn install_hidden_methods(
    heap: &mut Heap,
    obj: ObjId,
    methods: &[(&str, u16, crate::heap::NativeFn)],
) {
    for &(name, arity, func) in methods {
        heap.install_method(obj, name, arity, func);
        let key = PropKey::Str(heap.intern(name));
        heap.object_define_own_property(obj, key, None, None, None, None, Some(false), None)
            .expect("built-in method definition");
    }
}

/// Defines the `name` and `length` properties of a built-in constructor object.
fn define_function_name_and_length(heap: &mut Heap, ctor: ObjId, name: &str, length: i32) {
    let k_len = heap.well_known.length;
    define_hidden_data(
        heap,
        ctor,
        PropKey::Str(k_len),
        JsValue::from_i32(length),
        false,
        true,
    );
    let k_name = heap.well_known.name;
    let name_v = JsValue::from_str_id(heap.intern(name));
    define_hidden_data(heap, ctor, PropKey::Str(k_name), name_v, false, true);
}

fn kind_from_i32(v: i32) -> TypedArrayKind {
    match v {
        0 => TypedArrayKind::Int8,
        1 => TypedArrayKind::Uint8,
        2 => TypedArrayKind::Uint8Clamped,
        3 => TypedArrayKind::Int16,
        4 => TypedArrayKind::Uint16,
        5 => TypedArrayKind::Int32,
        6 => TypedArrayKind::Uint32,
        7 => TypedArrayKind::Float16,
        8 => TypedArrayKind::Float32,
        9 => TypedArrayKind::Float64,
        10 => TypedArrayKind::BigInt64,
        _ => TypedArrayKind::BigUint64,
    }
}

// ============================================================================
// ArrayBuffer & SharedArrayBuffer Methods
// ============================================================================

fn parse_byte_len(heap: &mut Heap, invoker: &mut dyn JsInvoker, val: JsValue) -> JsResult<usize> {
    if val.is_undefined() {
        return Ok(0);
    }
    let n = heap.to_number_checked(invoker, val)?;
    if n.is_nan() {
        return Ok(0);
    }
    if !n.is_finite() {
        return Err(JsError::range_error("Invalid index or byte length"));
    }
    let t = n.trunc();
    if t < 0.0 || t > 9_007_199_254_740_991.0 || t > usize::MAX as f64 {
        return Err(JsError::range_error("Invalid index or byte length"));
    }
    Ok(t as usize)
}

fn parse_max_byte_len(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    opts: JsValue,
) -> JsResult<Option<usize>> {
    if !opts.is_object_like() {
        return Ok(None);
    }
    let k = heap.intern("maxByteLength");
    let v = heap.get_property_invoker(invoker, opts, k)?;
    if v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(parse_byte_len(heap, invoker, v)?))
}

impl Heap {
    /// Resolve the prototype after converting the arguments and before allocating the data block.
    pub fn construct_array_buffer(
        &mut self,
        invoker: &mut dyn JsInvoker,
        args: &[JsValue],
        new_target: Option<JsValue>,
        shared: bool,
    ) -> JsResult<JsValue> {
        let len = parse_byte_len(
            self,
            invoker,
            args.first().copied().unwrap_or(JsValue::UNDEFINED),
        )?;
        let max_len = parse_max_byte_len(
            self,
            invoker,
            args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
        )?;
        let proto = if let Some(target) = new_target {
            validate_buffer_length(len, max_len)?;
            self.get_property_invoker(invoker, target, self.well_known.prototype)?
                .as_obj_id()
        } else {
            None
        };
        let buffer = self.alloc_array_buffer(len, max_len, shared)?;
        if let Some(proto) = proto {
            self.set_object_prototype(buffer, Some(proto));
        }
        Ok(JsValue::from_obj_id(buffer))
    }
}

fn ab_ctor_fn(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    heap.construct_array_buffer(invoker, args, None, false)
}

fn sab_ctor_fn(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    heap.construct_array_buffer(invoker, args, None, true)
}

fn ab_is_view(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let ok = v.as_obj_id().is_some_and(|oid| {
        matches!(
            heap.get_object(oid).exotic(),
            Some(ExoticObject::TypedArray(_) | ExoticObject::DataView(_))
        )
    });
    Ok(JsValue::from_bool(ok))
}

/// Returns the `ArrayBufferState` of the receiver of an `ArrayBuffer.prototype`
/// (`shared == false`) or `SharedArrayBuffer.prototype` (`shared == true`) getter,
/// or a `TypeError` for any other receiver.
fn buffer_getter_receiver(
    heap: &Heap,
    this_val: JsValue,
    shared: bool,
) -> JsResult<&ArrayBufferState> {
    if let Some(oid) = this_val.as_obj_id()
        && let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object(oid).exotic()
        && ab.shared == shared
    {
        return Ok(ab);
    }
    Err(JsError::type_error(if shared {
        "SharedArrayBuffer getter requires a SharedArrayBuffer receiver"
    } else {
        "ArrayBuffer getter requires an ArrayBuffer receiver"
    }))
}

/// ECMA-262 25.1.6.2 `get ArrayBuffer.prototype.byteLength`.
fn ab_get_byte_length(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, false)?;
    let len = if ab.detached { 0 } else { ab.data.len() };
    Ok(JsValue::from_number(len as f64))
}

/// ECMA-262 25.1.6.5 `get ArrayBuffer.prototype.maxByteLength`.
fn ab_get_max_byte_length(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, false)?;
    let len = if ab.detached {
        0
    } else {
        ab.max_byte_length.unwrap_or(ab.data.len())
    };
    Ok(JsValue::from_number(len as f64))
}

/// ECMA-262 25.1.6.6 `get ArrayBuffer.prototype.resizable`.
fn ab_get_resizable(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, false)?;
    Ok(JsValue::from_bool(ab.max_byte_length.is_some()))
}

/// ECMA-262 25.1.6.3 `get ArrayBuffer.prototype.detached`.
fn ab_get_detached(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, false)?;
    Ok(JsValue::from_bool(ab.detached))
}

/// Immutable ArrayBuffer proposal `get ArrayBuffer.prototype.immutable`.
fn ab_get_immutable(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, false)?;
    Ok(JsValue::from_bool(ab.immutable))
}

/// ECMA-262 25.2.5.1 `get SharedArrayBuffer.prototype.byteLength`.
fn sab_get_byte_length(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, true)?;
    Ok(JsValue::from_number(ab.data.len() as f64))
}

/// ECMA-262 25.2.5.5 `get SharedArrayBuffer.prototype.maxByteLength`.
fn sab_get_max_byte_length(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, true)?;
    let len = ab.max_byte_length.unwrap_or(ab.data.len());
    Ok(JsValue::from_number(len as f64))
}

/// ECMA-262 25.2.5.4 `get SharedArrayBuffer.prototype.growable`.
fn sab_get_growable(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let ab = buffer_getter_receiver(h, t, true)?;
    Ok(JsValue::from_bool(ab.max_byte_length.is_some()))
}

fn clamp_slice_index(n: f64, len: usize) -> usize {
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

fn ab_slice(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    buffer_slice(heap, invoker, this_val, args, false)
}

fn sab_slice(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    buffer_slice(heap, invoker, this_val, args, true)
}

/// Returns the state of `val` if it is an `ArrayBuffer` (`shared == false`) or a
/// `SharedArrayBuffer` (`shared == true`).
fn buffer_of_kind(heap: &Heap, val: JsValue, shared: bool) -> Option<(ObjId, &ArrayBufferState)> {
    let oid = val.as_obj_id()?;
    match heap.get_object(oid).exotic() {
        Some(ExoticObject::ArrayBuffer(ab)) if ab.shared == shared => Some((oid, ab)),
        _ => None,
    }
}

/// ECMA-262 25.1.6.7 `ArrayBuffer.prototype.slice` and 25.2.5.6
/// `SharedArrayBuffer.prototype.slice`.
fn buffer_slice(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    shared: bool,
) -> JsResult<JsValue> {
    let Some((oid, ab)) = buffer_of_kind(heap, this_val, shared) else {
        return Err(JsError::type_error(if shared {
            "SharedArrayBuffer.prototype.slice requires a SharedArrayBuffer receiver"
        } else {
            "ArrayBuffer.prototype.slice requires an ArrayBuffer receiver"
        }));
    };
    if ab.detached {
        return Err(JsError::type_error("Cannot slice a detached ArrayBuffer"));
    }
    let len = ab.data.len();
    let start = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_number_checked(invoker, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(0);
    let end = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| heap.to_number_checked(invoker, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(len);
    let new_len = end.saturating_sub(start);
    let dst = match species_constructor(heap, invoker, this_val)? {
        None => heap.alloc_array_buffer(new_len, None, shared)?,
        Some(ctor) => {
            let created =
                invoker.construct_value(heap, ctor, &[JsValue::from_number(new_len as f64)])?;
            let Some((dst, new_ab)) = buffer_of_kind(heap, created, shared) else {
                return Err(JsError::type_error(
                    "Species constructor did not return a buffer of the same kind",
                ));
            };
            if new_ab.detached {
                return Err(JsError::type_error(
                    "Species constructor returned a detached ArrayBuffer",
                ));
            }
            if new_ab.immutable {
                return Err(JsError::type_error(
                    "Species constructor returned an immutable ArrayBuffer",
                ));
            }
            if dst == oid {
                return Err(JsError::type_error(
                    "Species constructor returned the same buffer",
                ));
            }
            if new_ab.data.len() < new_len {
                return Err(JsError::type_error(
                    "Species constructor returned a too small buffer",
                ));
            }
            dst
        }
    };
    let copied = match heap.get_object(oid).exotic() {
        Some(ExoticObject::ArrayBuffer(ab)) => {
            if ab.detached {
                return Err(JsError::type_error("Cannot slice a detached ArrayBuffer"));
            }
            // The species constructor can shrink the source buffer.
            let avail = ab.data.len().saturating_sub(start).min(new_len);
            ab.data
                .get(start..start + avail)
                .unwrap_or_default()
                .to_vec()
        }
        _ => unreachable!(),
    };
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(dst).exotic_mut() {
        ab.data[..copied.len()].copy_from_slice(&copied);
    }
    Ok(JsValue::from_obj_id(dst))
}

/// ECMA-262 25.1.6.6 `ArrayBuffer.prototype.resize`.
fn ab_resize(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    // `RequireInternalSlot(O, [[ArrayBufferMaxByteLength]])` and the shared check
    // run before `ToIndex(newLength)`.
    let Some((oid, ab)) = buffer_of_kind(heap, this_val, false) else {
        return Err(JsError::type_error("resize requires an ArrayBuffer"));
    };
    if ab.max_byte_length.is_none() {
        return Err(JsError::type_error("ArrayBuffer is not resizable"));
    }
    let new_len = parse_byte_len(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(oid).exotic_mut() else {
        unreachable!()
    };
    if ab.detached {
        return Err(JsError::type_error("Cannot resize a detached ArrayBuffer"));
    }
    let Some(max_len) = ab.max_byte_length else {
        unreachable!()
    };
    if new_len > max_len {
        return Err(JsError::range_error("New byteLength exceeds maxByteLength"));
    }
    let old_len = ab.data.len();
    let growth = new_len.saturating_sub(old_len);
    heap.check_heap_request(growth)?;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_exotic_mut(oid) {
        reserve_buffer(&mut ab.data, new_len)?;
        ab.data.resize(new_len, 0);
    }
    heap.charge_buffer_growth(growth)?;
    Ok(JsValue::UNDEFINED)
}

fn sab_grow(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error("grow requires a SharedArrayBuffer"));
    };
    let new_len = parse_byte_len(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(oid).exotic_mut() else {
        return Err(JsError::type_error("grow requires a SharedArrayBuffer"));
    };
    if !ab.shared {
        return Err(JsError::type_error("grow requires a SharedArrayBuffer"));
    }
    let Some(max_len) = ab.max_byte_length else {
        return Err(JsError::type_error("SharedArrayBuffer is not growable"));
    };
    if new_len < ab.data.len() || new_len > max_len {
        return Err(JsError::range_error(
            "New byteLength must be between current byteLength and maxByteLength",
        ));
    }
    let old_len = ab.data.len();
    let growth = new_len.saturating_sub(old_len);
    heap.check_heap_request(growth)?;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_exotic_mut(oid) {
        reserve_buffer(&mut ab.data, new_len)?;
        ab.data.resize(new_len, 0);
    }
    heap.charge_buffer_growth(growth)?;
    Ok(JsValue::UNDEFINED)
}

/// The kind of buffer that `ArrayBufferCopyAndDetach` creates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TransferMode {
    PreserveResizability,
    FixedLength,
    Immutable,
}

/// ECMA-262 `ArrayBufferCopyAndDetach`, extended with the `immutable` mode of the
/// Immutable ArrayBuffer proposal.
fn ab_transfer_impl(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    mode: TransferMode,
) -> JsResult<JsValue> {
    let Some((oid, _)) = buffer_of_kind(heap, this_val, false) else {
        return Err(JsError::type_error("transfer requires an ArrayBuffer"));
    };
    let req_len = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| parse_byte_len(heap, invoker, v))
        .transpose()?;
    let (old_len, new_len, new_max) = {
        let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(oid).exotic_mut() else {
            unreachable!()
        };
        if ab.detached {
            return Err(JsError::type_error(
                "Cannot transfer a detached ArrayBuffer",
            ));
        }
        if ab.immutable {
            return Err(JsError::type_error(
                "Cannot transfer an immutable ArrayBuffer",
            ));
        }
        let new_len = req_len.unwrap_or(ab.data.len());
        let new_max = (mode == TransferMode::PreserveResizability)
            .then_some(ab.max_byte_length)
            .flatten();
        if new_max.is_some_and(|m| new_len > m) {
            return Err(JsError::range_error("New byteLength exceeds maxByteLength"));
        }
        (ab.data.len(), new_len, new_max)
    };
    let growth = new_len.saturating_sub(old_len);
    heap.check_heap_request(growth.saturating_add(size_of::<crate::JsObject>()))?;
    let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_exotic_mut(oid) else {
        unreachable!()
    };
    reserve_buffer(&mut ab.data, new_len)?;
    heap.charge_buffer_growth(growth)?;
    let dst = heap.alloc_array_buffer(0, new_max, false)?;
    let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_exotic_mut(oid) else {
        unreachable!()
    };
    ab.detached = true;
    let mut old_data = std::mem::take(&mut ab.data);
    old_data.resize(new_len, 0);
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(dst).exotic_mut() {
        ab.data = old_data;
        ab.immutable = mode == TransferMode::Immutable;
    }
    Ok(JsValue::from_obj_id(dst))
}

/// ECMA-262 25.1.6.8 `ArrayBuffer.prototype.transfer`.
fn ab_transfer(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    ab_transfer_impl(
        heap,
        invoker,
        this_val,
        args,
        TransferMode::PreserveResizability,
    )
}

/// ECMA-262 25.1.6.9 `ArrayBuffer.prototype.transferToFixedLength`.
fn ab_transfer_fixed(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    ab_transfer_impl(heap, invoker, this_val, args, TransferMode::FixedLength)
}

/// Immutable ArrayBuffer proposal `ArrayBuffer.prototype.transferToImmutable`.
fn ab_transfer_to_immutable(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    ab_transfer_impl(heap, invoker, this_val, args, TransferMode::Immutable)
}

/// Immutable ArrayBuffer proposal `ArrayBuffer.prototype.sliceToImmutable`.
fn ab_slice_to_immutable(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some((oid, ab)) = buffer_of_kind(heap, this_val, false) else {
        return Err(JsError::type_error(
            "ArrayBuffer.prototype.sliceToImmutable requires an ArrayBuffer receiver",
        ));
    };
    if ab.detached {
        return Err(JsError::type_error("Cannot slice a detached ArrayBuffer"));
    }
    let len = ab.data.len();
    let first = match args.first().copied() {
        Some(v) if !v.is_undefined() => clamp_slice_index(heap.to_number_checked(invoker, v)?, len),
        _ => 0,
    };
    let fin = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => clamp_slice_index(heap.to_number_checked(invoker, v)?, len),
        _ => len,
    };
    let new_len = fin.saturating_sub(first);
    // The conversions above can detach or resize the receiver.
    let bytes = match heap.get_object(oid).exotic() {
        Some(ExoticObject::ArrayBuffer(ab)) => {
            if ab.detached {
                return Err(JsError::type_error("Cannot slice a detached ArrayBuffer"));
            }
            if ab.data.len() < fin {
                return Err(JsError::range_error(
                    "ArrayBuffer is too small for the requested slice",
                ));
            }
            if new_len == 0 {
                // The receiver may have shrunk below `first`; copy nothing.
                Vec::new()
            } else {
                ab.data[first..first + new_len].to_vec()
            }
        }
        _ => unreachable!(),
    };
    let dst = heap.alloc_array_buffer(new_len, None, false)?;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(dst).exotic_mut() {
        ab.data.copy_from_slice(&bytes);
        ab.immutable = true;
    }
    Ok(JsValue::from_obj_id(dst))
}

// ============================================================================
// DataView Constructor & Getters/Setters
// ============================================================================

fn view_buffer(heap: &Heap, oid: ObjId) -> JsResult<&ArrayBufferState> {
    match heap.get_object(oid).exotic() {
        Some(ExoticObject::ArrayBuffer(ab)) if !ab.detached => Ok(ab),
        _ => Err(JsError::type_error(
            "Cannot create a view on a detached buffer",
        )),
    }
}

fn dv_ctor_fn(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    heap.construct_data_view(invoker, args, None)
}

impl Heap {
    /// ECMA-262 25.3.2.1 `DataView ( buffer [ , byteOffset [ , byteLength ] ] )`.
    /// The prototype comes from `new_target` when it differs from `DataView`.
    /// Reading `new_target.prototype` can detach or resize the buffer, so the
    /// buffer is checked again afterwards.
    pub fn construct_data_view(
        &mut self,
        invoker: &mut dyn JsInvoker,
        args: &[JsValue],
        new_target: Option<JsValue>,
    ) -> JsResult<JsValue> {
        let buf_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
        let Some(buf_oid) = buf_val.as_obj_id().filter(|&oid| {
            matches!(
                self.get_object(oid).exotic(),
                Some(ExoticObject::ArrayBuffer(_))
            )
        }) else {
            return Err(JsError::type_error(
                "First argument to DataView constructor must be an ArrayBuffer",
            ));
        };
        let byte_offset = parse_byte_len(
            self,
            invoker,
            args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
        )?;
        let buf_len = self.check_data_view_range(buf_oid, byte_offset, None)?;
        let byte_length = match args.get(2).copied() {
            Some(v) if !v.is_undefined() => Some(parse_byte_len(self, invoker, v)?),
            _ => None,
        };
        // The requested range is checked against the length from before the
        // `byteLength` conversion; the current buffer is checked below.
        if byte_length.is_some_and(|len| byte_offset.saturating_add(len) > buf_len) {
            return Err(JsError::range_error("Invalid DataView length"));
        }
        let mut proto = self.protos.data_view_proto;
        if let Some(target) = new_target {
            let root_mark = self.push_gc_root(buf_val);
            let proto_res = self.get_property_invoker(invoker, target, self.well_known.prototype);
            self.truncate_gc_roots(root_mark);
            if let Some(pid) = proto_res?.as_obj_id() {
                proto = pid;
            }
        }
        self.check_data_view_range(buf_oid, byte_offset, byte_length)?;
        let oid = self.alloc_exotic_object(
            Some(proto),
            ExoticObject::DataView(Box::new(DataViewState {
                buffer: buf_oid,
                byte_offset,
                byte_length,
            })),
        );
        Ok(JsValue::from_obj_id(oid))
    }

    /// Throws unless the buffer is attached and holds `byte_length` bytes (or,
    /// when `None`, any number of bytes) from `byte_offset`. Returns the byte
    /// length of the buffer.
    fn check_data_view_range(
        &self,
        buf_oid: ObjId,
        byte_offset: usize,
        byte_length: Option<usize>,
    ) -> JsResult<usize> {
        let Some(ExoticObject::ArrayBuffer(ab)) = self.get_object(buf_oid).exotic() else {
            unreachable!("DataView buffer is an ArrayBuffer");
        };
        if ab.detached {
            return Err(JsError::type_error(
                "Cannot create DataView on detached ArrayBuffer",
            ));
        }
        if byte_offset > ab.data.len() {
            return Err(JsError::range_error(
                "Start offset is outside the bounds of the buffer",
            ));
        }
        if byte_length.is_some_and(|len| byte_offset.saturating_add(len) > ab.data.len()) {
            return Err(JsError::range_error("Invalid DataView length"));
        }
        Ok(ab.data.len())
    }
}

fn require_data_view(heap: &Heap, this_val: JsValue) -> JsResult<ObjId> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "DataView method called on non-DataView",
        ));
    };
    if !matches!(
        heap.get_object(oid).exotic(),
        Some(ExoticObject::DataView(_))
    ) {
        return Err(JsError::type_error(
            "DataView method called on non-DataView",
        ));
    }
    Ok(oid)
}

#[inline(never)]
/// ECMA-262 25.3.4.1 `get DataView.prototype.buffer`.
fn dv_get_buffer(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let oid = require_data_view(h, t)?;
    let Some(ExoticObject::DataView(dv)) = h.get_object(oid).exotic() else {
        unreachable!()
    };
    Ok(JsValue::from_obj_id(dv.buffer))
}

/// ECMA-262 25.3.4.2 `get DataView.prototype.byteLength`, which throws a `TypeError`
/// when the view is out of bounds or its buffer is detached.
fn dv_get_byte_length(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let oid = require_data_view(h, t)?;
    let Some(len) = h.data_view_byte_len(oid) else {
        return Err(JsError::type_error(
            "DataView buffer is detached or out of bounds",
        ));
    };
    Ok(JsValue::from_number(len as f64))
}

/// ECMA-262 25.3.4.3 `get DataView.prototype.byteOffset`, which throws a `TypeError`
/// when the view is out of bounds or its buffer is detached.
fn dv_get_byte_offset(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let oid = require_data_view(h, t)?;
    if h.data_view_byte_len(oid).is_none() {
        return Err(JsError::type_error(
            "DataView buffer is detached or out of bounds",
        ));
    }
    let Some(ExoticObject::DataView(dv)) = h.get_object(oid).exotic() else {
        unreachable!()
    };
    Ok(JsValue::from_number(dv.byte_offset as f64))
}

fn dv_checked_buf_offset(
    heap: &Heap,
    oid: ObjId,
    off: usize,
    len: usize,
) -> JsResult<(ObjId, usize)> {
    let Some(dv_len) = heap.data_view_byte_len(oid) else {
        return Err(JsError::type_error(
            "DataView buffer is detached or out of bounds",
        ));
    };
    if off.checked_add(len).is_none_or(|end| end > dv_len) {
        return Err(JsError::range_error(
            "Offset is outside the bounds of the DataView",
        ));
    }
    let (buf_oid, base_off) = match heap.get_object(oid).exotic() {
        Some(ExoticObject::DataView(dv)) => (dv.buffer, dv.byte_offset),
        _ => unreachable!(),
    };
    Ok((buf_oid, base_off + off))
}

#[inline(never)]
fn dv_read_slice(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    out: &mut [u8],
) -> JsResult<bool> {
    let oid = require_data_view(heap, this_val)?;
    let off = parse_byte_len(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let le = heap.to_boolean(args.get(1).copied().unwrap_or(JsValue::FALSE));
    let (buf_oid, start) = dv_checked_buf_offset(heap, oid, off, out.len())?;
    let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object(buf_oid).exotic() else {
        return Err(JsError::type_error("Invalid DataView buffer"));
    };
    out.copy_from_slice(&ab.data[start..start + out.len()]);
    Ok(le)
}

fn dv_read_bytes<const N: usize>(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<([u8; N], bool)> {
    let mut out = [0u8; N];
    let le = dv_read_slice(heap, invoker, this_val, args, &mut out)?;
    Ok((out, le))
}

#[inline(never)]
fn dv_write_slice(heap: &mut Heap, oid: ObjId, off: usize, bytes: &[u8]) -> JsResult<JsValue> {
    let (buf_oid, start) = dv_checked_buf_offset(heap, oid, off, bytes.len())?;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(buf_oid).exotic_mut() {
        ab.data[start..start + bytes.len()].copy_from_slice(bytes);
    }
    Ok(JsValue::UNDEFINED)
}

fn dv_write_at<const N: usize>(
    heap: &mut Heap,
    oid: ObjId,
    off: usize,
    bytes: [u8; N],
) -> JsResult<JsValue> {
    dv_write_slice(heap, oid, off, &bytes)
}

/// Returns the `DataView` receiver of a `set` method (`SetViewValue` steps 1-3),
/// or a `TypeError` when it views an immutable buffer.
fn require_writable_data_view(heap: &Heap, this_val: JsValue) -> JsResult<ObjId> {
    let oid = require_data_view(heap, this_val)?;
    if let Some(ExoticObject::DataView(dv)) = heap.get_object(oid).exotic()
        && heap.array_buffer_is_immutable(dv.buffer)
    {
        return Err(JsError::type_error(
            "Cannot write to a DataView on an immutable ArrayBuffer",
        ));
    }
    Ok(oid)
}

fn dv_set_number<const N: usize>(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    encode: impl FnOnce(f64, bool) -> [u8; N],
) -> JsResult<JsValue> {
    let oid = require_writable_data_view(heap, this_val)?;
    let off = parse_byte_len(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let n = heap.to_number_checked(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let le = heap.to_boolean(args.get(2).copied().unwrap_or(JsValue::FALSE));
    dv_write_at(heap, oid, off, encode(n, le))
}

fn dv_set_bigint<const N: usize>(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
    encode: impl FnOnce(&BigInt, bool) -> [u8; N],
) -> JsResult<JsValue> {
    let oid = require_writable_data_view(heap, this_val)?;
    let off = parse_byte_len(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let bi = heap.to_bigint_checked(invoker, args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
    let le = heap.to_boolean(args.get(2).copied().unwrap_or(JsValue::FALSE));
    dv_write_at(heap, oid, off, encode(&bi, le))
}

fn dv_get_i8(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, _) = dv_read_bytes::<1>(h, inv, t, a)?;
    Ok(JsValue::from_i32(b[0] as i8 as i32))
}
fn dv_set_i8(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, _| [f64_to_i32_wrap(n) as u8])
}
fn dv_get_u8(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, _) = dv_read_bytes::<1>(h, inv, t, a)?;
    Ok(JsValue::from_i32(b[0] as i32))
}
fn dv_set_u8(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, _| [f64_to_u32_wrap(n) as u8])
}
fn dv_get_i16(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<2>(h, inv, t, a)?;
    let v = if le {
        i16::from_le_bytes(b)
    } else {
        i16::from_be_bytes(b)
    };
    Ok(JsValue::from_i32(v as i32))
}
fn dv_set_i16(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, le| {
        let v = f64_to_i32_wrap(n) as i16;
        if le { v.to_le_bytes() } else { v.to_be_bytes() }
    })
}
fn dv_get_u16(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<2>(h, inv, t, a)?;
    let v = if le {
        u16::from_le_bytes(b)
    } else {
        u16::from_be_bytes(b)
    };
    Ok(JsValue::from_i32(v as i32))
}
fn dv_set_u16(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, le| {
        let v = f64_to_u32_wrap(n) as u16;
        if le { v.to_le_bytes() } else { v.to_be_bytes() }
    })
}
fn dv_get_i32(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<4>(h, inv, t, a)?;
    let v = if le {
        i32::from_le_bytes(b)
    } else {
        i32::from_be_bytes(b)
    };
    Ok(JsValue::from_i32(v))
}
fn dv_set_i32(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, le| {
        let v = f64_to_i32_wrap(n);
        if le { v.to_le_bytes() } else { v.to_be_bytes() }
    })
}
fn dv_get_u32(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<4>(h, inv, t, a)?;
    let v = if le {
        u32::from_le_bytes(b)
    } else {
        u32::from_be_bytes(b)
    };
    Ok(JsValue::from_number(v as f64))
}
fn dv_set_u32(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, le| {
        let v = f64_to_u32_wrap(n);
        if le { v.to_le_bytes() } else { v.to_be_bytes() }
    })
}
fn dv_get_f16(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<2>(h, inv, t, a)?;
    let bits = if le {
        u16::from_le_bytes(b)
    } else {
        u16::from_be_bytes(b)
    };
    Ok(JsValue::from_number(f16_bits_to_f64(bits)))
}
fn dv_set_f16(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, le| {
        let bits = f64_to_f16_bits(n);
        if le {
            bits.to_le_bytes()
        } else {
            bits.to_be_bytes()
        }
    })
}
fn dv_get_f32(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<4>(h, inv, t, a)?;
    let v = if le {
        f32::from_le_bytes(b)
    } else {
        f32::from_be_bytes(b)
    };
    Ok(JsValue::from_number(v as f64))
}
fn dv_set_f32(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, le| {
        let v = n as f32;
        if le { v.to_le_bytes() } else { v.to_be_bytes() }
    })
}
fn dv_get_f64(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<8>(h, inv, t, a)?;
    let v = if le {
        f64::from_le_bytes(b)
    } else {
        f64::from_be_bytes(b)
    };
    Ok(JsValue::from_number(v))
}
fn dv_set_f64(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_number(h, inv, t, a, |n, le| {
        if le { n.to_le_bytes() } else { n.to_be_bytes() }
    })
}
fn dv_get_bi64(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<8>(h, inv, t, a)?;
    let v = if le {
        i64::from_le_bytes(b)
    } else {
        i64::from_be_bytes(b)
    };
    Ok(JsValue::from_bigint_id(h.alloc_bigint(BigInt::from(v))))
}
fn dv_set_bi64(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_bigint(h, inv, t, a, |bi, le| {
        let v = bigint_to_i64_wrap(bi);
        if le { v.to_le_bytes() } else { v.to_be_bytes() }
    })
}
fn dv_get_bu64(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (b, le) = dv_read_bytes::<8>(h, inv, t, a)?;
    let v = if le {
        u64::from_le_bytes(b)
    } else {
        u64::from_be_bytes(b)
    };
    Ok(JsValue::from_bigint_id(h.alloc_bigint(BigInt::from(v))))
}
fn dv_set_bu64(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    dv_set_bigint(h, inv, t, a, |bi, le| {
        let v = bigint_to_u64_wrap(bi);
        if le { v.to_le_bytes() } else { v.to_be_bytes() }
    })
}

// ============================================================================
// TypedArray Constructors & Prototype Methods
// ============================================================================

fn try_collect_iterable(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    src: JsValue,
) -> JsResult<Option<Vec<JsValue>>> {
    let sym_iter = heap.well_known_symbols.iterator;
    let method = heap.get_prop_key_invoker(invoker, src, PropKey::Sym(sym_iter))?;
    if method.is_undefined() || method.is_null() {
        return Ok(None);
    }
    if !heap.is_callable_val(method) {
        return Err(JsError::type_error("@@iterator is not a function"));
    }
    let iter = invoker.invoke(heap, method, src, &[])?;
    if !iter.is_object_like() {
        return Err(JsError::type_error("Iterator result is not an object"));
    }
    let root_len = heap.temp_roots.len();
    heap.temp_roots.push(iter);
    let res = (|| -> JsResult<Vec<JsValue>> {
        // `GetIteratorFromMethod` reads `next` once.
        let record = heap.get_iterator_direct(invoker, iter)?;
        if let Some(next) = record.next_method {
            heap.temp_roots.push(next);
        }
        let mut out = Vec::new();
        loop {
            let (val, done) = heap.iterator_record_step(invoker, record)?;
            if done {
                break;
            }
            heap.temp_roots.push(val);
            out.push(val);
        }
        Ok(out)
    })();
    heap.temp_roots.truncate(root_len);
    res.map(Some)
}

fn length_of_array_like(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    src: JsValue,
) -> JsResult<usize> {
    let k_len = heap.well_known.length;
    let len_v = heap.get_property_invoker(invoker, src, k_len)?;
    let n = heap.to_number_checked(invoker, len_v)?;
    Ok(if n.is_nan() || n <= 0.0 {
        0usize
    } else if !n.is_finite() {
        9_007_199_254_740_991
    } else {
        n.trunc().min(9_007_199_254_740_991.0) as usize
    })
}

/// Defines one `[[Construct]]` native function per TypedArray kind and
/// `ta_ctor_fn`, which maps a kind to its function.
macro_rules! ta_ctor_fns {
    ($($kind:ident => $name:ident),* $(,)?) => {
        $(
            fn $name(
                heap: &mut Heap,
                invoker: &mut dyn JsInvoker,
                _: JsValue,
                args: &[JsValue],
            ) -> JsResult<JsValue> {
                ta_construct(heap, invoker, TypedArrayKind::$kind, args)
            }
        )*

        fn ta_ctor_fn(kind: TypedArrayKind) -> crate::heap::NativeFn {
            match kind {
                $(TypedArrayKind::$kind => $name,)*
            }
        }
    };
}

ta_ctor_fns! {
    Int8 => ta_ctor_int8,
    Uint8 => ta_ctor_uint8,
    Uint8Clamped => ta_ctor_uint8_clamped,
    Int16 => ta_ctor_int16,
    Uint16 => ta_ctor_uint16,
    Int32 => ta_ctor_int32,
    Uint32 => ta_ctor_uint32,
    Float16 => ta_ctor_float16,
    Float32 => ta_ctor_float32,
    Float64 => ta_ctor_float64,
    BigInt64 => ta_ctor_bigint64,
    BigUint64 => ta_ctor_biguint64,
}

/// Runs the intrinsic constructor of `kind` with `args` and the intrinsic
/// prototype (ECMA-262 23.2.5.1 `TypedArray ( ...args )`).
fn ta_construct(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    kind: TypedArrayKind,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let elem_sz = kind.elem_size();

    let Some(&first) = args.first() else {
        let buf = heap.alloc_array_buffer(0, None, false)?;
        return Ok(JsValue::from_obj_id(heap.alloc_typed_array(
            kind,
            buf,
            0,
            Some(0),
        )));
    };

    // Overload 1: new TypedArray(buffer, byteOffset?, length?)
    if let Some(buf_oid) = first.as_obj_id()
        && matches!(
            heap.get_object(buf_oid).exotic(),
            Some(ExoticObject::ArrayBuffer(_))
        )
    {
        let byte_offset = parse_byte_len(
            heap,
            invoker,
            args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
        )?;
        if byte_offset % elem_sz != 0 {
            return Err(JsError::range_error(
                "start offset must be a multiple of BYTES_PER_ELEMENT",
            ));
        }
        let length = args
            .get(2)
            .copied()
            .filter(|v| !v.is_undefined())
            .map(|v| parse_byte_len(heap, invoker, v))
            .transpose()?;
        let buffer = view_buffer(heap, buf_oid)?;
        let buf_len = buffer.data.len();
        let resizable = buffer.max_byte_length.is_some();
        if byte_offset > buf_len {
            return Err(JsError::range_error(
                "start offset is outside buffer bounds",
            ));
        }
        let len_opt = match length {
            Some(l) => {
                if l > (buf_len - byte_offset) / elem_sz {
                    return Err(JsError::range_error("Invalid typed array length"));
                }
                Some(l)
            }
            None => {
                if resizable {
                    None
                } else {
                    let rem = buf_len - byte_offset;
                    if rem % elem_sz != 0 {
                        return Err(JsError::range_error(
                            "byte length must be a multiple of BYTES_PER_ELEMENT",
                        ));
                    }
                    Some(rem / elem_sz)
                }
            }
        };
        return Ok(JsValue::from_obj_id(heap.alloc_typed_array(
            kind,
            buf_oid,
            byte_offset,
            len_opt,
        )));
    }

    // Overload 2: new TypedArray(typedArray)
    if let Some(src_oid) = first.as_obj_id()
        && matches!(
            heap.get_object(src_oid).exotic(),
            Some(ExoticObject::TypedArray(_))
        )
    {
        let Some(len) = heap.typed_array_len_checked(src_oid) else {
            return Err(JsError::type_error(
                "TypedArray buffer is detached or out of bounds",
            ));
        };
        let buf = heap.alloc_array_buffer(len * elem_sz, None, false)?;
        let dst = heap.alloc_typed_array(kind, buf, 0, Some(len));
        for i in 0..len {
            let v = heap.typed_array_get_elem(src_oid, i);
            heap.typed_array_set_elem(invoker, dst, i, v)?;
        }
        return Ok(JsValue::from_obj_id(dst));
    }

    // Overload 3: new TypedArray(iterable or array-like)
    if first.is_object_like() {
        if let Some(items) = try_collect_iterable(heap, invoker, first)? {
            let root_len = heap.temp_roots.len();
            heap.temp_roots.extend_from_slice(&items);
            let res = (|| -> JsResult<ObjId> {
                let buf = heap.alloc_array_buffer(items.len() * elem_sz, None, false)?;
                let dst = heap.alloc_typed_array(kind, buf, 0, Some(items.len()));
                heap.temp_roots.push(JsValue::from_obj_id(dst));
                for (i, v) in items.into_iter().enumerate() {
                    heap.typed_array_set_elem(invoker, dst, i, v)?;
                }
                Ok(dst)
            })();
            heap.temp_roots.truncate(root_len);
            return Ok(JsValue::from_obj_id(res?));
        }
        let len = length_of_array_like(heap, invoker, first)?;
        let byte_len = len
            .checked_mul(elem_sz)
            .ok_or_else(|| JsError::range_error("Invalid typed array length"))?;
        let buf = heap.alloc_array_buffer(byte_len, None, false)?;
        let dst = heap.alloc_typed_array(kind, buf, 0, Some(len));
        let root_len = heap.temp_roots.len();
        heap.temp_roots.push(JsValue::from_obj_id(dst));
        let res = (|| -> JsResult<()> {
            for i in 0..len {
                let v = heap.get_element_invoker(invoker, first, JsValue::from_number(i as f64))?;
                heap.typed_array_set_elem(invoker, dst, i, v)?;
            }
            Ok(())
        })();
        heap.temp_roots.truncate(root_len);
        res?;
        return Ok(JsValue::from_obj_id(dst));
    }

    // Overload 4: new TypedArray(length)
    let len = parse_byte_len(heap, invoker, first)?;
    let byte_len = len
        .checked_mul(elem_sz)
        .ok_or_else(|| JsError::range_error("Invalid typed array length"))?;
    let buf = heap.alloc_array_buffer(byte_len, None, false)?;
    Ok(JsValue::from_obj_id(heap.alloc_typed_array(
        kind,
        buf,
        0,
        Some(len),
    )))
}

/// Throws for `%TypedArray%` itself, which ECMA-262 23.2.1.1 makes abstract.
fn ta_abstract_ctor(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Err(JsError::type_error(
        "Abstract class TypedArray not directly constructable",
    ))
}

/// Returns the element kind of `val` if it is one of the 12 concrete TypedArray
/// constructors.
fn concrete_ta_kind(heap: &Heap, val: JsValue) -> Option<TypedArrayKind> {
    let oid = val.as_obj_id()?;
    let idx = heap
        .typed_array_ctors
        .iter()
        .position(|&c| c == Some(oid))?;
    Some(kind_from_i32(idx as i32))
}

/// Throws a `TypeError` unless `ctor`, the receiver of `%TypedArray%.from` or
/// `%TypedArray%.of`, is a constructor.
fn require_ta_create_ctor(heap: &Heap, ctor: JsValue) -> JsResult<()> {
    if heap.is_constructor_val(ctor) {
        Ok(())
    } else {
        Err(JsError::type_error(
            "TypedArray.from and TypedArray.of require a constructor receiver",
        ))
    }
}

/// ECMA-262 7.3.22 `SpeciesConstructor(O, defaultConstructor)`. Returns `None` when
/// the default constructor applies.
fn species_constructor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    obj: JsValue,
) -> JsResult<Option<JsValue>> {
    let k_ctor = heap.well_known.constructor;
    let ctor = heap.get_property_invoker(invoker, obj, k_ctor)?;
    if ctor.is_undefined() {
        return Ok(None);
    }
    if !ctor.is_object_like() {
        return Err(JsError::type_error("object.constructor is not an object"));
    }
    let species = PropKey::Sym(heap.well_known_symbols.species);
    let s = heap.get_prop_key_invoker(invoker, ctor, species)?;
    if s.is_nullish() {
        return Ok(None);
    }
    if heap.is_constructor_val(s) {
        Ok(Some(s))
    } else {
        Err(JsError::type_error(
            "object.constructor[Symbol.species] is not a constructor",
        ))
    }
}

/// ECMA-262 23.2.4.2 `TypedArrayCreateFromConstructor(constructor, args)`. When
/// `min_len` is set, `args` is `« min_len »` and the result must have at least that
/// length. An intrinsic constructor runs without a property lookup on it, which is
/// not observable because its `prototype` property is non-writable and
/// non-configurable. When `write` is set, the access mode is `write` and a result
/// on an immutable buffer is a `TypeError`.
fn ta_create_from_ctor(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    ctor: JsValue,
    args: &[JsValue],
    min_len: Option<usize>,
    write: bool,
) -> JsResult<ObjId> {
    let created = if let Some(kind) = concrete_ta_kind(heap, ctor) {
        ta_construct(heap, invoker, kind, args)?
    } else {
        invoker.construct_value(heap, ctor, args)?
    };
    let Some(oid) = created.as_obj_id().filter(|&oid| {
        matches!(
            heap.get_object(oid).exotic(),
            Some(ExoticObject::TypedArray(_))
        )
    }) else {
        return Err(JsError::type_error(
            "TypedArray constructor did not return a TypedArray",
        ));
    };
    if write {
        ensure_ta_writable(heap, oid)?;
    }
    match heap.typed_array_len_checked(oid) {
        None => Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        )),
        Some(new_len) if min_len.is_some_and(|min| new_len < min) => Err(JsError::type_error(
            "TypedArray constructor returned a too short TypedArray",
        )),
        Some(_) => Ok(oid),
    }
}

/// ECMA-262 23.2.4.1 `TypedArraySpeciesCreate(exemplar, args)`; see
/// [`ta_create_from_ctor`] for `min_len` and `write`.
fn ta_species_create(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    exemplar: ObjId,
    args: &[JsValue],
    min_len: Option<usize>,
    write: bool,
) -> JsResult<ObjId> {
    let Some(ExoticObject::TypedArray(ta)) = heap.get_object(exemplar).exotic() else {
        unreachable!("TypedArraySpeciesCreate requires a TypedArray exemplar")
    };
    let kind = ta.kind;
    let oid = match species_constructor(heap, invoker, JsValue::from_obj_id(exemplar))? {
        Some(ctor) => ta_create_from_ctor(heap, invoker, ctor, args, min_len, write)?,
        None => {
            let created = ta_construct(heap, invoker, kind, args)?;
            created.as_obj_id().expect("TypedArray constructor result")
        }
    };
    let Some(ExoticObject::TypedArray(result)) = heap.get_object(oid).exotic() else {
        unreachable!()
    };
    if result.kind.is_bigint() != kind.is_bigint() {
        return Err(JsError::type_error(
            "TypedArray species constructor returned an incompatible TypedArray",
        ));
    }
    Ok(oid)
}

/// `TypedArraySpeciesCreate(exemplar, « len », write)`.
fn ta_species_create_len(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    exemplar: ObjId,
    len: usize,
) -> JsResult<ObjId> {
    let args = [JsValue::from_number(len as f64)];
    ta_species_create(heap, invoker, exemplar, &args, Some(len), true)
}

fn ta_static_from(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_ta_create_ctor(heap, this_val)?;
    let src = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    let this_arg = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    if let Some(cb) = map_fn
        && !heap.is_callable_val(cb)
    {
        return Err(JsError::type_error(
            "TypedArray.from mapping callback is not a function",
        ));
    }
    if src.is_nullish() {
        return Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        ));
    }
    if let Some(items) = try_collect_iterable(heap, invoker, src)? {
        let root_len = heap.temp_roots.len();
        heap.temp_roots.extend_from_slice(&items);
        let res = (|| -> JsResult<ObjId> {
            let args = [JsValue::from_number(items.len() as f64)];
            let dst = ta_create_from_ctor(heap, invoker, this_val, &args, Some(items.len()), true)?;
            heap.temp_roots.push(JsValue::from_obj_id(dst));
            for (i, item) in items.into_iter().enumerate() {
                let mapped = if let Some(cb) = map_fn {
                    invoker.invoke(heap, cb, this_arg, &[item, JsValue::from_number(i as f64)])?
                } else {
                    item
                };
                heap.typed_array_set_elem(invoker, dst, i, mapped)?;
            }
            Ok(dst)
        })();
        heap.temp_roots.truncate(root_len);
        return Ok(JsValue::from_obj_id(res?));
    }
    let len = length_of_array_like(heap, invoker, src)?;
    let dst = ta_create_from_ctor(
        heap,
        invoker,
        this_val,
        &[JsValue::from_number(len as f64)],
        Some(len),
        true,
    )?;
    let root_len = heap.temp_roots.len();
    heap.temp_roots.push(JsValue::from_obj_id(dst));
    let res = (|| -> JsResult<()> {
        for i in 0..len {
            let item = heap.get_element_invoker(invoker, src, JsValue::from_number(i as f64))?;
            let mapped = if let Some(cb) = map_fn {
                invoker.invoke(heap, cb, this_arg, &[item, JsValue::from_number(i as f64)])?
            } else {
                item
            };
            heap.typed_array_set_elem(invoker, dst, i, mapped)?;
        }
        Ok(())
    })();
    heap.temp_roots.truncate(root_len);
    res?;
    Ok(JsValue::from_obj_id(dst))
}

fn ta_static_of(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    require_ta_create_ctor(heap, this_val)?;
    let len_arg = [JsValue::from_number(args.len() as f64)];
    let dst = ta_create_from_ctor(heap, invoker, this_val, &len_arg, Some(args.len()), true)?;
    let root_len = heap.temp_roots.len();
    heap.temp_roots.push(JsValue::from_obj_id(dst));
    let res = (|| -> JsResult<()> {
        for (i, &v) in args.iter().enumerate() {
            heap.typed_array_set_elem(invoker, dst, i, v)?;
        }
        Ok(())
    })();
    heap.temp_roots.truncate(root_len);
    res?;
    Ok(JsValue::from_obj_id(dst))
}

/// Returns the internal slots of the TypedArray receiver of a `%TypedArray%.prototype`
/// getter, or a `TypeError` for any other receiver.
fn ta_getter_receiver(heap: &Heap, this_val: JsValue) -> JsResult<(ObjId, TypedArrayState)> {
    if let Some(oid) = this_val.as_obj_id()
        && let Some(ExoticObject::TypedArray(ta)) = heap.get_object(oid).exotic()
    {
        return Ok((oid, **ta));
    }
    Err(JsError::type_error(
        "TypedArray getter requires a TypedArray receiver",
    ))
}

/// ECMA-262 23.2.3.2 `get %TypedArray%.prototype.buffer`.
fn ta_get_buffer(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, ta) = ta_getter_receiver(h, t)?;
    Ok(JsValue::from_obj_id(ta.buffer))
}

/// ECMA-262 23.2.3.3 `get %TypedArray%.prototype.byteLength`.
fn ta_get_byte_length(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, ta) = ta_getter_receiver(h, t)?;
    let len = h.typed_array_len(oid);
    Ok(JsValue::from_number((len * ta.kind.elem_size()) as f64))
}

/// ECMA-262 23.2.3.4 `get %TypedArray%.prototype.byteOffset`.
fn ta_get_byte_offset(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _) = ta_getter_receiver(h, t)?;
    Ok(JsValue::from_number(h.typed_array_byte_offset(oid) as f64))
}

/// ECMA-262 23.2.3.21 `get %TypedArray%.prototype.length`.
fn ta_get_length(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _) = ta_getter_receiver(h, t)?;
    Ok(JsValue::from_number(h.typed_array_len(oid) as f64))
}

/// ECMA-262 23.2.3.38 `get %TypedArray%.prototype[@@toStringTag]`.
fn ta_get_to_string_tag(
    h: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let Ok((_, ta)) = ta_getter_receiver(h, t) else {
        return Ok(JsValue::UNDEFINED);
    };
    Ok(JsValue::from_str_id(h.intern(ta.kind.name())))
}

/// ECMA-262 `get ArrayBuffer[@@species]`, `get SharedArrayBuffer[@@species]`, and
/// `get %TypedArray%[@@species]`.
fn get_species(
    _: &mut Heap,
    _: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    Ok(t)
}

fn require_ta(heap: &Heap, this_val: JsValue) -> JsResult<(ObjId, TypedArrayKind, usize)> {
    let Some(oid) = this_val.as_obj_id() else {
        return Err(JsError::type_error(
            "TypedArray method requires a TypedArray receiver",
        ));
    };
    let Some(ExoticObject::TypedArray(ta)) = heap.get_object(oid).exotic() else {
        return Err(JsError::type_error(
            "TypedArray method requires a TypedArray receiver",
        ));
    };
    let kind = ta.kind;
    let Some(len) = heap.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    Ok((oid, kind, len))
}

fn ta_at(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let idx = h
        .to_number_checked(inv, a.first().copied().unwrap_or(JsValue::from_i32(0)))?
        .trunc() as isize;
    let k = if idx < 0 { len as isize + idx } else { idx };
    if k < 0 || (k as usize) >= len {
        Ok(JsValue::UNDEFINED)
    } else {
        Ok(h.typed_array_get_elem(oid, k as usize))
    }
}

/// Returns a `TypeError` when the `TypedArray` `oid` views an immutable buffer
/// (`ValidateTypedArray` with the `write` access mode).
fn ensure_ta_writable(heap: &Heap, oid: ObjId) -> JsResult<()> {
    if heap.typed_array_is_immutable(oid) {
        return Err(JsError::type_error(
            "Cannot write to a TypedArray on an immutable ArrayBuffer",
        ));
    }
    Ok(())
}

/// `ValidateTypedArray(O, seq-cst, write)`: [`require_ta`] that also rejects a
/// `TypedArray` on an immutable buffer.
fn require_ta_writable(heap: &Heap, this_val: JsValue) -> JsResult<(ObjId, TypedArrayKind, usize)> {
    let res = require_ta(heap, this_val)?;
    ensure_ta_writable(heap, res.0)?;
    Ok(res)
}

fn ta_set(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, _) = require_ta_writable(h, t)?;
    let src = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let offset = parse_byte_len(h, inv, a.get(1).copied().unwrap_or(JsValue::from_i32(0)))?;
    let Some(cur_len) = h.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    if let Some(soid) = src.as_obj_id()
        && matches!(
            h.get_object(soid).exotic(),
            Some(ExoticObject::TypedArray(_))
        )
    {
        let Some(slen) = h.typed_array_len_checked(soid) else {
            return Err(JsError::type_error(
                "Source TypedArray buffer is detached or out of bounds",
            ));
        };
        if offset.checked_add(slen).is_none_or(|end| end > cur_len) {
            return Err(JsError::range_error("offset is out of bounds"));
        }
        let items: Vec<JsValue> = (0..slen).map(|i| h.typed_array_get_elem(soid, i)).collect();
        for (i, v) in items.into_iter().enumerate() {
            h.typed_array_set_elem(inv, oid, offset + i, v)?;
        }
        return Ok(JsValue::UNDEFINED);
    }
    if src.is_nullish() {
        return Err(JsError::type_error(
            "Cannot convert undefined or null to object",
        ));
    }
    let k_len = h.well_known.length;
    let len_v = h.get_property_invoker(inv, src, k_len)?;
    let n = h.to_number_checked(inv, len_v)?;
    let slen = if n.is_nan() || n <= 0.0 {
        0usize
    } else if !n.is_finite() {
        9_007_199_254_740_991
    } else {
        n.trunc().min(9_007_199_254_740_991.0) as usize
    };
    if offset.checked_add(slen).is_none_or(|end| end > cur_len) {
        return Err(JsError::range_error("offset is out of bounds"));
    }
    for i in 0..slen {
        let v = h.get_element_invoker(inv, src, JsValue::from_number(i as f64))?;
        h.typed_array_set_elem(inv, oid, offset + i, v)?;
    }
    Ok(JsValue::UNDEFINED)
}

fn ta_subarray(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let Some(oid) = t.as_obj_id() else {
        return Err(JsError::type_error(
            "TypedArray method requires a TypedArray receiver",
        ));
    };
    let (kind, buf, base_off, is_length_tracking) = match h.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => {
            (ta.kind, ta.buffer, ta.byte_offset, ta.length.is_none())
        }
        _ => {
            return Err(JsError::type_error(
                "TypedArray method requires a TypedArray receiver",
            ));
        }
    };
    let len = h.typed_array_len(oid);
    let start = a
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(0);
    let end_arg = a.get(1).copied().filter(|v| !v.is_undefined());
    let sub_len = if is_length_tracking && end_arg.is_none() {
        None
    } else {
        let end = end_arg
            .map(|v| h.to_number_checked(inv, v))
            .transpose()?
            .map(|n| clamp_slice_index(n, len))
            .unwrap_or(len);
        Some(end.saturating_sub(start))
    };
    let buf = JsValue::from_obj_id(buf);
    let begin = JsValue::from_number((base_off + start * kind.elem_size()) as f64);
    let sub = match sub_len {
        Some(n) => ta_species_create(
            h,
            inv,
            oid,
            &[buf, begin, JsValue::from_number(n as f64)],
            None,
            false,
        )?,
        None => ta_species_create(h, inv, oid, &[buf, begin], None, false)?,
    };
    Ok(JsValue::from_obj_id(sub))
}

fn ta_slice(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, kind, len) = require_ta(h, t)?;
    let start = a
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(0);
    let end = a
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(len);
    let count = end.saturating_sub(start);
    let dst = ta_species_create_len(h, inv, oid, count)?;
    if count == 0 {
        return Ok(JsValue::from_obj_id(dst));
    }
    // The species constructor can detach or shrink the source buffer.
    let Some(len) = h.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    let count = end.min(len).saturating_sub(start);
    if count == 0 {
        return Ok(JsValue::from_obj_id(dst));
    }
    let dst_kind = match h.get_object(dst).exotic() {
        Some(ExoticObject::TypedArray(ta)) => ta.kind,
        _ => unreachable!(),
    };
    if dst_kind == kind {
        ta_copy_bytes(h, oid, start, dst, count);
        return Ok(JsValue::from_obj_id(dst));
    }
    let root_mark = h.push_gc_root(JsValue::from_obj_id(dst));
    let res = (|| -> JsResult<()> {
        for i in 0..count {
            let v = h.typed_array_get_elem(oid, start + i);
            h.typed_array_set_elem(inv, dst, i, v)?;
        }
        Ok(())
    })();
    h.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(dst))
}

/// Copies the bytes of up to `count` elements from `src` at element `start` to
/// the start of `dst`, which has the same element type (ECMA-262 23.2.3.27 step
/// 14.b). The copy stops at the end of the bytes `dst` can view. When both views
/// share a buffer, the bytes are copied one at a time in ascending order, as the
/// specification requires.
fn ta_copy_bytes(h: &mut Heap, src: ObjId, start: usize, dst: ObjId, count: usize) {
    let (src_buf, src_off, sz) = match h.get_object(src).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset, ta.kind.elem_size()),
        _ => unreachable!(),
    };
    let (dst_buf, dst_off) = match h.get_object(dst).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => unreachable!(),
    };
    let dst_len = h.typed_array_len(dst);
    let n = count.min(dst_len) * sz;
    let from = src_off + start * sz;
    if src_buf == dst_buf {
        if let Some(ExoticObject::ArrayBuffer(ab)) = h.get_object_mut(dst_buf).exotic_mut() {
            for i in 0..n {
                ab.data[dst_off + i] = ab.data[from + i];
            }
        }
        return;
    }
    let bytes = match h.get_object(src_buf).exotic() {
        Some(ExoticObject::ArrayBuffer(ab)) => ab.data[from..from + n].to_vec(),
        _ => return,
    };
    if let Some(ExoticObject::ArrayBuffer(ab)) = h.get_object_mut(dst_buf).exotic_mut() {
        ab.data[dst_off..dst_off + n].copy_from_slice(&bytes);
    }
}

fn ta_fill(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, kind, len) = require_ta_writable(h, t)?;
    let val = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let bytes = encode_ta_elem(h, inv, kind, val)?;
    let start = a
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(0);
    let end = a
        .get(2)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(len);
    let Some(cur_len) = h.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    let end = end.min(cur_len);
    let (buf_oid, byte_offset) = match h.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => unreachable!(),
    };
    let sz = kind.elem_size();
    if let Some(ExoticObject::ArrayBuffer(ab)) = h.get_object_mut(buf_oid).exotic_mut() {
        for i in start..end {
            let off = byte_offset + i * sz;
            ab.data[off..off + sz].copy_from_slice(&bytes[..sz]);
        }
    }
    Ok(t)
}

fn ta_copy_within(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, kind, len) = require_ta_writable(h, t)?;
    let to = clamp_slice_index(
        h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::from_i32(0)))?,
        len,
    );
    let from = clamp_slice_index(
        h.to_number_checked(inv, a.get(1).copied().unwrap_or(JsValue::from_i32(0)))?,
        len,
    );
    let fin = a
        .get(2)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(len);
    let count = fin.saturating_sub(from).min(len.saturating_sub(to));
    if count == 0 {
        return Ok(t);
    }
    // The coercions above can detach or resize the buffer.
    let Some(cur_len) = h.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    let count = count
        .min(cur_len.saturating_sub(from))
        .min(cur_len.saturating_sub(to));
    if count == 0 {
        return Ok(t);
    }
    let (buf, byte_offset) = match h.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => unreachable!(),
    };
    let sz = kind.elem_size();
    if let Some(ExoticObject::ArrayBuffer(ab)) = h.get_object_mut(buf).exotic_mut() {
        let src = byte_offset + from * sz;
        ab.data
            .copy_within(src..src + count * sz, byte_offset + to * sz);
    }
    Ok(t)
}

fn ta_reverse(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta_writable(h, t)?;
    for i in 0..len / 2 {
        let j = len - 1 - i;
        let a = h.typed_array_get_elem(oid, i);
        let b = h.typed_array_get_elem(oid, j);
        h.typed_array_set_elem(inv, oid, i, b)?;
        h.typed_array_set_elem(inv, oid, j, a)?;
    }
    Ok(t)
}

fn ta_to_reversed(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, kind, len) = require_ta(h, t)?;
    let buf = h.alloc_array_buffer(len * kind.elem_size(), None, false)?;
    let dst = h.alloc_typed_array(kind, buf, 0, Some(len));
    for i in 0..len {
        let v = h.typed_array_get_elem(oid, len - 1 - i);
        h.typed_array_set_elem(inv, dst, i, v)?;
    }
    Ok(JsValue::from_obj_id(dst))
}

/// Sorts `elems`, which the caller roots because the comparator can run a collection.
fn ta_sort_elems(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    elems: &mut [JsValue],
    cmp: Option<JsValue>,
) -> JsResult<()> {
    if let Some(cb) = cmp {
        crate::array_proto::merge_sort_with(elems, h, inv, cb)?;
    } else {
        elems.sort_by(|&a, &b| {
            if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
                h.get_bigint(ba).cmp(h.get_bigint(bb))
            } else {
                let fa = h.to_number(a);
                let fb = h.to_number(b);
                fa.total_cmp(&fb)
            }
        });
    }
    Ok(())
}

/// Returns the `comparefn` argument of `sort` or `toSorted`, or throws a
/// `TypeError` when it is neither `undefined` nor callable.
fn compare_fn_arg(heap: &Heap, args: &[JsValue]) -> JsResult<Option<JsValue>> {
    match args.first().copied().filter(|v| !v.is_undefined()) {
        Some(cmp) if !heap.is_callable_val(cmp) => Err(JsError::type_error(
            "The comparison function must be either a function or undefined",
        )),
        cmp => Ok(cmp),
    }
}

fn ta_sort(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let cmp = compare_fn_arg(h, a)?;
    let (oid, _, len) = require_ta_writable(h, t)?;
    let mut elems: Vec<JsValue> = (0..len).map(|i| h.typed_array_get_elem(oid, i)).collect();
    let root_mark = h.push_gc_roots(&elems);
    let res = (|| -> JsResult<()> {
        ta_sort_elems(h, inv, &mut elems, cmp)?;
        for (i, &v) in elems.iter().enumerate() {
            h.typed_array_set_elem(inv, oid, i, v)?;
        }
        Ok(())
    })();
    h.truncate_gc_roots(root_mark);
    res?;
    Ok(t)
}

fn ta_to_sorted(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let cmp = compare_fn_arg(h, a)?;
    let (oid, kind, len) = require_ta(h, t)?;
    let mut elems: Vec<JsValue> = (0..len).map(|i| h.typed_array_get_elem(oid, i)).collect();
    let root_mark = h.push_gc_roots(&elems);
    let res = (|| -> JsResult<ObjId> {
        ta_sort_elems(h, inv, &mut elems, cmp)?;
        let buf = h.alloc_array_buffer(len * kind.elem_size(), None, false)?;
        let dst = h.alloc_typed_array(kind, buf, 0, Some(len));
        for (i, &v) in elems.iter().enumerate() {
            h.typed_array_set_elem(inv, dst, i, v)?;
        }
        Ok(dst)
    })();
    h.truncate_gc_roots(root_mark);
    Ok(JsValue::from_obj_id(res?))
}

fn ta_with(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, kind, len) = require_ta(h, t)?;
    let rel = h.to_number_checked(inv, a.first().copied().unwrap_or(JsValue::UNDEFINED))?;
    let rel = if rel.is_nan() { 0.0 } else { rel.trunc() };
    let actual = if rel < 0.0 { len as f64 + rel } else { rel };
    // The value is converted before the index is checked against the current length.
    let bytes = encode_ta_elem(
        h,
        inv,
        kind,
        a.get(1).copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let cur_len = h.typed_array_len_checked(oid).unwrap_or(0);
    if !(actual >= 0.0 && actual < cur_len as f64) {
        return Err(JsError::range_error(
            "Invalid index for TypedArray.prototype.with",
        ));
    }
    let actual = actual as usize;
    let sz = kind.elem_size();
    let buf = h.alloc_array_buffer(len * sz, None, false)?;
    let dst = h.alloc_typed_array(kind, buf, 0, Some(len));
    let root_mark = h.push_gc_root(JsValue::from_obj_id(dst));
    let res = (|| -> JsResult<()> {
        for i in 0..len {
            if i == actual {
                if let Some(ExoticObject::ArrayBuffer(ab)) = h.get_object_mut(buf).exotic_mut() {
                    ab.data[i * sz..(i + 1) * sz].copy_from_slice(&bytes[..sz]);
                }
            } else {
                let v = h.typed_array_get_elem(oid, i);
                h.typed_array_set_elem(inv, dst, i, v)?;
            }
        }
        Ok(())
    })();
    h.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(dst))
}

fn ta_callback(heap: &Heap, args: &[JsValue]) -> JsResult<JsValue> {
    let callback = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if !heap.is_callable_val(callback) {
        return Err(JsError::type_error("TypedArray callback must be callable"));
    }
    Ok(callback)
}

fn ta_map(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let dst = ta_species_create_len(h, inv, oid, len)?;
    let root_mark = h.push_gc_root(JsValue::from_obj_id(dst));
    let res = (|| -> JsResult<()> {
        for i in 0..len {
            let v = h.typed_array_get_elem(oid, i);
            let mapped = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
            h.typed_array_set_elem(inv, dst, i, mapped)?;
        }
        Ok(())
    })();
    h.truncate_gc_roots(root_mark);
    res?;
    Ok(JsValue::from_obj_id(dst))
}

fn ta_filter(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let root_mark = h.temp_roots_mark();
    let kept_res = (|| -> JsResult<Vec<JsValue>> {
        let mut kept = Vec::new();
        for i in 0..len {
            let v = h.typed_array_get_elem(oid, i);
            let elem_mark = h.push_gc_root(v);
            let ok = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
            if h.to_boolean(ok) {
                kept.push(v);
            } else {
                h.truncate_gc_roots(elem_mark);
            }
        }
        Ok(kept)
    })();
    let res = (|| -> JsResult<JsValue> {
        let kept = kept_res?;
        let dst = ta_species_create_len(h, inv, oid, kept.len())?;
        h.push_gc_root(JsValue::from_obj_id(dst));
        for (i, v) in kept.into_iter().enumerate() {
            h.typed_array_set_elem(inv, dst, i, v)?;
        }
        Ok(JsValue::from_obj_id(dst))
    })();
    h.truncate_gc_roots(root_mark);
    res
}

fn ta_for_each(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    for i in 0..len {
        let v = h.typed_array_get_elem(oid, i);
        inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
    }
    Ok(JsValue::UNDEFINED)
}

fn ta_reduce(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let (mut acc, start) = if a.len() >= 2 {
        (a[1], 0)
    } else {
        if len == 0 {
            return Err(JsError::type_error(
                "Reduce of empty typed array with no initial value",
            ));
        }
        (h.typed_array_get_elem(oid, 0), 1)
    };
    for i in start..len {
        let v = h.typed_array_get_elem(oid, i);
        acc = inv.invoke(
            h,
            cb,
            JsValue::UNDEFINED,
            &[acc, v, JsValue::from_i32(i as i32), t],
        )?;
    }
    Ok(acc)
}

fn ta_reduce_right(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let (mut acc, mut idx) = if a.len() >= 2 {
        (a[1], len)
    } else {
        if len == 0 {
            return Err(JsError::type_error(
                "Reduce of empty typed array with no initial value",
            ));
        }
        (h.typed_array_get_elem(oid, len - 1), len - 1)
    };
    while idx > 0 {
        idx -= 1;
        let v = h.typed_array_get_elem(oid, idx);
        acc = inv.invoke(
            h,
            cb,
            JsValue::UNDEFINED,
            &[acc, v, JsValue::from_i32(idx as i32), t],
        )?;
    }
    Ok(acc)
}

fn ta_every(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    for i in 0..len {
        let v = h.typed_array_get_elem(oid, i);
        let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
        if !h.to_boolean(r) {
            return Ok(JsValue::FALSE);
        }
    }
    Ok(JsValue::TRUE)
}

fn ta_some(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    for i in 0..len {
        let v = h.typed_array_get_elem(oid, i);
        let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
        if h.to_boolean(r) {
            return Ok(JsValue::TRUE);
        }
    }
    Ok(JsValue::FALSE)
}

fn ta_find(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    for i in 0..len {
        let v = h.typed_array_get_elem(oid, i);
        let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
        if h.to_boolean(r) {
            return Ok(v);
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn ta_find_index(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    for i in 0..len {
        let v = h.typed_array_get_elem(oid, i);
        let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
        if h.to_boolean(r) {
            return Ok(JsValue::from_i32(i as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn ta_find_last(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    for i in (0..len).rev() {
        let v = h.typed_array_get_elem(oid, i);
        let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
        if h.to_boolean(r) {
            return Ok(v);
        }
    }
    Ok(JsValue::UNDEFINED)
}

fn ta_find_last_index(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let cb = ta_callback(h, a)?;
    let this_arg = a.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    for i in (0..len).rev() {
        let v = h.typed_array_get_elem(oid, i);
        let r = inv.invoke(h, cb, this_arg, &[v, JsValue::from_i32(i as i32), t])?;
        if h.to_boolean(r) {
            return Ok(JsValue::from_i32(i as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn ta_includes(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    if len == 0 {
        return Ok(JsValue::FALSE);
    }
    let needle = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let start = a
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(0);
    for i in start..len {
        let v = h.typed_array_get_elem(oid, i);
        if h.same_value_zero(v, needle) {
            return Ok(JsValue::TRUE);
        }
    }
    Ok(JsValue::FALSE)
}

fn ta_index_of(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    if len == 0 {
        return Ok(JsValue::from_i32(-1));
    }
    let needle = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let start = a
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| h.to_number_checked(inv, v))
        .transpose()?
        .map(|n| clamp_slice_index(n, len))
        .unwrap_or(0);
    // Elements past the current length are absent, so they never match.
    let len = len.min(h.typed_array_len(oid));
    for i in start..len {
        let v = h.typed_array_get_elem(oid, i);
        if h.strict_eq(v, needle) {
            return Ok(JsValue::from_i32(i as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn ta_last_index_of(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    if len == 0 {
        return Ok(JsValue::from_i32(-1));
    }
    let needle = a.first().copied().unwrap_or(JsValue::UNDEFINED);
    let from = if a.len() >= 2 {
        let n = h.to_number_checked(inv, a[1])?.trunc() as isize;
        if n < 0 {
            len as isize + n
        } else {
            n.min((len - 1) as isize)
        }
    } else {
        (len - 1) as isize
    };
    // Elements past the current length are absent, so they never match.
    let from = from.min(h.typed_array_len(oid) as isize - 1);
    if from < 0 {
        return Ok(JsValue::from_i32(-1));
    }
    for i in (0..=from as usize).rev() {
        let v = h.typed_array_get_elem(oid, i);
        if h.strict_eq(v, needle) {
            return Ok(JsValue::from_i32(i as i32));
        }
    }
    Ok(JsValue::from_i32(-1))
}

fn ta_join(h: &mut Heap, inv: &mut dyn JsInvoker, t: JsValue, a: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, len) = require_ta(h, t)?;
    let sep = match a.first().copied() {
        Some(v) if !v.is_undefined() => {
            let sid = h.to_string_checked(inv, v)?;
            h.get_str(sid).to_owned()
        }
        _ => ",".to_owned(),
    };
    let mut parts = Vec::with_capacity(len);
    for i in 0..len {
        // Elements are undefined, and join as empty strings, once the buffer
        // is detached or shrunk by the separator conversion.
        let v = h.typed_array_get_elem(oid, i);
        parts.push(if v.is_undefined() {
            String::new()
        } else {
            h.value_to_string(v)
        });
    }
    Ok(JsValue::from_str_id(h.alloc_string(parts.join(&sep))))
}

/// ECMA-262 23.2.3.31 `%TypedArray%.prototype.toLocaleString()`.
fn ta_to_locale_string(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    t: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, _, len) = require_ta(h, t)?;
    let k_to_locale = h.intern("toLocaleString");
    let mut out = String::new();
    for i in 0..len {
        if i > 0 {
            out.push(',');
        }
        let v = h.get_element_invoker(inv, t, JsValue::from_number(i as f64))?;
        if v.is_nullish() {
            continue;
        }
        let method = h.get_property_invoker(inv, v, k_to_locale)?;
        if !h.is_callable_val(method) {
            return Err(JsError::type_error("toLocaleString is not a function"));
        }
        let res = inv.invoke(h, method, v, &[])?;
        let sid = h.to_string_checked(inv, res)?;
        out.push_str(h.get_str(sid));
    }
    Ok(JsValue::from_str_id(h.alloc_string(out)))
}

fn ta_values(h: &mut Heap, _: &mut dyn JsInvoker, t: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, _) = require_ta(h, t)?;
    Ok(JsValue::from_obj_id(h.alloc_array_iterator(
        JsValue::from_obj_id(oid),
        IterKind::Values,
    )))
}

fn ta_keys(h: &mut Heap, _: &mut dyn JsInvoker, t: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, _) = require_ta(h, t)?;
    Ok(JsValue::from_obj_id(h.alloc_array_iterator(
        JsValue::from_obj_id(oid),
        IterKind::Keys,
    )))
}

fn ta_entries(h: &mut Heap, _: &mut dyn JsInvoker, t: JsValue, _: &[JsValue]) -> JsResult<JsValue> {
    let (oid, _, _) = require_ta(h, t)?;
    Ok(JsValue::from_obj_id(h.alloc_array_iterator(
        JsValue::from_obj_id(oid),
        IterKind::Entries,
    )))
}

// ============================================================================
// ES2025 Uint8Array Base64 & Hex Encoding/Decoding
// ============================================================================

const B64_STD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const B64_URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn encode_base64(bytes: &[u8], url_safe: bool, omit_padding: bool) -> String {
    let table = if url_safe { B64_URL } else { B64_STD };
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(table[((n >> 18) & 63) as usize] as char);
        out.push(table[((n >> 12) & 63) as usize] as char);
        out.push(table[((n >> 6) & 63) as usize] as char);
        out.push(table[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(table[((n >> 18) & 63) as usize] as char);
        out.push(table[((n >> 12) & 63) as usize] as char);
        if !omit_padding {
            out.push_str("==");
        }
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(table[((n >> 18) & 63) as usize] as char);
        out.push(table[((n >> 12) & 63) as usize] as char);
        out.push(table[((n >> 6) & 63) as usize] as char);
        if !omit_padding {
            out.push('=');
        }
    }
    out
}

fn decode_b64_char(b: u8, url_safe: bool) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' if !url_safe => Some(62),
        b'/' if !url_safe => Some(63),
        b'-' if url_safe => Some(62),
        b'_' if url_safe => Some(63),
        _ => None,
    }
}

#[inline]
fn is_b64_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C)
}

/// The `lastChunkHandling` option of `Uint8Array.fromBase64` and `setFromBase64`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LastChunk {
    Loose,
    Strict,
    StopBeforePartial,
}

/// Decodes the 2 to 4 sextets of a final or full chunk into up to 3 bytes. With `strict`, the
/// unused low bits of the last sextet must be zero.
fn decode_b64_chunk(chunk: &[u8], strict: bool) -> JsResult<([u8; 3], usize)> {
    let extra_bits = |bits: u8| {
        if strict && bits != 0 {
            Err(JsError::syntax_error("Invalid base64 padding bits"))
        } else {
            Ok(())
        }
    };
    match *chunk {
        [a, b] => {
            extra_bits(b & 0x0F)?;
            Ok(([(a << 2) | (b >> 4), 0, 0], 1))
        }
        [a, b, c] => {
            extra_bits(c & 0x03)?;
            Ok(([(a << 2) | (b >> 4), (b << 4) | (c >> 2), 0], 2))
        }
        [a, b, c, d] => Ok(([(a << 2) | (b >> 4), (b << 4) | (c >> 2), (c << 6) | d], 3)),
        _ => unreachable!("a base64 chunk has 2 to 4 sextets"),
    }
}

/// ECMA-262 `FromBase64`: returns the decoded bytes and the number of consumed input bytes.
/// A chunk that does not fit in `max_out` bytes is not consumed. The input up to the last
/// consumed byte is ASCII, so the count is also a UTF-16 offset.
fn decode_base64(
    input: &str,
    url_safe: bool,
    last_chunk: LastChunk,
    max_out: Option<usize>,
) -> JsResult<(Vec<u8>, usize)> {
    let bytes = input.as_bytes();
    let max = max_out.unwrap_or(usize::MAX);
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    if max == 0 {
        return Ok((out, 0));
    }
    let mut chunk = [0u8; 4];
    let mut clen = 0usize;
    let mut read = 0usize;
    let mut i = 0usize;
    let skip_ws = |mut i: usize| {
        while i < bytes.len() && is_b64_whitespace(bytes[i]) {
            i += 1;
        }
        i
    };
    loop {
        i = skip_ws(i);
        if i == bytes.len() {
            if clen == 0 {
                return Ok((out, i));
            }
            if last_chunk == LastChunk::StopBeforePartial {
                return Ok((out, read));
            }
            if last_chunk == LastChunk::Strict || clen == 1 {
                return Err(JsError::syntax_error("Invalid base64 chunk length"));
            }
            let (dec, n) = decode_b64_chunk(&chunk[..clen], false)?;
            if out.len() + n > max {
                return Ok((out, read));
            }
            out.extend_from_slice(&dec[..n]);
            return Ok((out, i));
        }
        let b = bytes[i];
        i += 1;
        if b == b'=' {
            if clen < 2 {
                return Err(JsError::syntax_error("Invalid base64 padding"));
            }
            i = skip_ws(i);
            if clen == 2 {
                if i == bytes.len() {
                    if last_chunk == LastChunk::StopBeforePartial {
                        return Ok((out, read));
                    }
                    return Err(JsError::syntax_error("Invalid base64 padding"));
                }
                if bytes[i] == b'=' {
                    i = skip_ws(i + 1);
                }
            }
            if i < bytes.len() {
                return Err(JsError::syntax_error("Invalid trailing base64 input"));
            }
            let (dec, n) = decode_b64_chunk(&chunk[..clen], last_chunk == LastChunk::Strict)?;
            if out.len() + n > max {
                return Ok((out, read));
            }
            out.extend_from_slice(&dec[..n]);
            return Ok((out, i));
        }
        let Some(v) = decode_b64_char(b, url_safe) else {
            return Err(JsError::syntax_error("Invalid base64 character"));
        };
        // A chunk whose decoded bytes cannot fit is left unread before it grows further.
        let remaining = max - out.len();
        if (remaining == 1 && clen == 2) || (remaining == 2 && clen == 3) {
            return Ok((out, read));
        }
        chunk[clen] = v;
        clen += 1;
        if clen == 4 {
            let (dec, n) = decode_b64_chunk(&chunk, false)?;
            if out.len() + n > max {
                return Ok((out, read));
            }
            out.extend_from_slice(&dec[..n]);
            clen = 0;
            read = i;
            if out.len() == max {
                return Ok((out, read));
            }
        }
    }
}

/// `GetOptionsObject`: `undefined` gives no options and any other non-object throws.
fn b64_options_object(opts: JsValue) -> JsResult<Option<JsValue>> {
    if opts.is_undefined() {
        Ok(None)
    } else if opts.is_object_like() {
        Ok(Some(opts))
    } else {
        Err(JsError::type_error(
            "The options argument must be an object",
        ))
    }
}

/// Reads an option that is `undefined` or one of `allowed`, and returns its index in `allowed`.
/// Any other value, including a non-string, throws a `TypeError`.
fn b64_enum_option(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    opts: Option<JsValue>,
    name: &str,
    allowed: &[&str],
) -> JsResult<usize> {
    let Some(opts) = opts else {
        return Ok(0);
    };
    let key = heap.intern(name);
    let v = heap.get_property_invoker(invoker, opts, key)?;
    if v.is_undefined() {
        return Ok(0);
    }
    v.as_str_id()
        .and_then(|sid| allowed.iter().position(|a| *a == heap.get_str(sid)))
        .ok_or_else(|| JsError::type_error(format!("Invalid base64 {name} option")))
}

/// Reads the `alphabet` option and returns whether it is `base64url`.
fn b64_alphabet(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    opts: Option<JsValue>,
) -> JsResult<bool> {
    Ok(b64_enum_option(heap, invoker, opts, "alphabet", &["base64", "base64url"])? == 1)
}

/// Reads the `alphabet` and `lastChunkHandling` options of `fromBase64` and `setFromBase64`.
fn read_b64_decode_opts(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    opts: JsValue,
) -> JsResult<(bool, LastChunk)> {
    let opts = b64_options_object(opts)?;
    let url_safe = b64_alphabet(heap, invoker, opts)?;
    let last_chunk = match b64_enum_option(
        heap,
        invoker,
        opts,
        "lastChunkHandling",
        &["loose", "strict", "stop-before-partial"],
    )? {
        0 => LastChunk::Loose,
        1 => LastChunk::Strict,
        _ => LastChunk::StopBeforePartial,
    };
    Ok((url_safe, last_chunk))
}

/// Reads the `alphabet` and `omitPadding` options of `toBase64`.
fn read_b64_encode_opts(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    opts: JsValue,
) -> JsResult<(bool, bool)> {
    let opts = b64_options_object(opts)?;
    let url_safe = b64_alphabet(heap, invoker, opts)?;
    let Some(opts) = opts else {
        return Ok((url_safe, false));
    };
    let k_omit = heap.intern("omitPadding");
    let omit_v = heap.get_property_invoker(invoker, opts, k_omit)?;
    Ok((url_safe, heap.to_boolean(omit_v)))
}

fn require_u8_array_bytes(heap: &Heap, this_val: JsValue) -> JsResult<(ObjId, Vec<u8>)> {
    let (oid, kind, len) = require_ta(heap, this_val)?;
    if kind != TypedArrayKind::Uint8 {
        return Err(JsError::type_error("Method requires a Uint8Array receiver"));
    }
    let (buf, off) = match heap.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => unreachable!(),
    };
    let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object(buf).exotic() else {
        return Err(JsError::type_error("Invalid buffer"));
    };
    Ok((oid, ab.data[off..off + len].to_vec()))
}

fn u8_from_base64(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = args.first().copied().and_then(JsValue::as_str_id) else {
        return Err(JsError::type_error(
            "Uint8Array.fromBase64 requires a string",
        ));
    };
    let input = heap.get_str(sid).to_owned();
    let (url_safe, last_chunk) = read_b64_decode_opts(
        heap,
        invoker,
        args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let (decoded, _) = decode_base64(&input, url_safe, last_chunk, None)?;
    let buf = heap.alloc_array_buffer(decoded.len(), None, false)?;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(buf).exotic_mut() {
        ab.data.copy_from_slice(&decoded);
    }
    Ok(JsValue::from_obj_id(heap.alloc_typed_array(
        TypedArrayKind::Uint8,
        buf,
        0,
        Some(decoded.len()),
    )))
}

fn u8_to_base64(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (_, bytes) = require_u8_array_bytes(heap, this_val)?;
    let (url_safe, omit) = read_b64_encode_opts(
        heap,
        invoker,
        args.first().copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let s = encode_base64(&bytes, url_safe, omit);
    Ok(JsValue::from_str_id(heap.alloc_string(s)))
}

fn u8_set_from_base64(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, existing) = require_u8_array_bytes(heap, this_val)?;
    ensure_ta_writable(heap, oid)?;
    let Some(sid) = args.first().copied().and_then(JsValue::as_str_id) else {
        return Err(JsError::type_error("setFromBase64 requires a string"));
    };
    let input = heap.get_str(sid).to_owned();
    let (url_safe, last_chunk) = read_b64_decode_opts(
        heap,
        invoker,
        args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    let (decoded, read) = decode_base64(&input, url_safe, last_chunk, Some(existing.len()))?;
    for (i, &b) in decoded.iter().enumerate() {
        heap.typed_array_set_elem(invoker, oid, i, JsValue::from_i32(b as i32))?;
    }
    let res = heap.alloc_object_with_capacity(2);
    let k_read = heap.intern("read");
    let k_written = heap.intern("written");
    heap.set_object_prop(res, k_read, JsValue::from_number(read as f64));
    heap.set_object_prop(res, k_written, JsValue::from_number(decoded.len() as f64));
    Ok(JsValue::from_obj_id(res))
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex(input: &str, max_out: Option<usize>) -> JsResult<(Vec<u8>, usize)> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(JsError::syntax_error("Hex string must have even length"));
    }
    let cap = max_out.unwrap_or(usize::MAX);
    let count = (bytes.len() / 2).min(cap);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let hi = decode_hex_nibble(bytes[i * 2])
            .ok_or_else(|| JsError::syntax_error("Invalid hex character"))?;
        let lo = decode_hex_nibble(bytes[i * 2 + 1])
            .ok_or_else(|| JsError::syntax_error("Invalid hex character"))?;
        out.push((hi << 4) | lo);
    }
    Ok((out, count * 2))
}

fn u8_from_hex(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(sid) = args.first().copied().and_then(JsValue::as_str_id) else {
        return Err(JsError::type_error("Uint8Array.fromHex requires a string"));
    };
    let input = heap.get_str(sid).to_owned();
    let (decoded, _) = decode_hex(&input, None)?;
    let buf = heap.alloc_array_buffer(decoded.len(), None, false)?;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(buf).exotic_mut() {
        ab.data.copy_from_slice(&decoded);
    }
    Ok(JsValue::from_obj_id(heap.alloc_typed_array(
        TypedArrayKind::Uint8,
        buf,
        0,
        Some(decoded.len()),
    )))
}

fn u8_to_hex(
    heap: &mut Heap,
    _: &mut dyn JsInvoker,
    this_val: JsValue,
    _: &[JsValue],
) -> JsResult<JsValue> {
    let (_, bytes) = require_u8_array_bytes(heap, this_val)?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    Ok(JsValue::from_str_id(heap.alloc_string(out)))
}

fn u8_set_from_hex(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, existing) = require_u8_array_bytes(heap, this_val)?;
    ensure_ta_writable(heap, oid)?;
    let Some(sid) = args.first().copied().and_then(JsValue::as_str_id) else {
        return Err(JsError::type_error("setFromHex requires a string"));
    };
    let input = heap.get_str(sid).to_owned();
    let (decoded, read) = decode_hex(&input, Some(existing.len()))?;
    for (i, &b) in decoded.iter().enumerate() {
        heap.typed_array_set_elem(invoker, oid, i, JsValue::from_i32(b as i32))?;
    }
    let res = heap.alloc_object_with_capacity(2);
    let k_read = heap.intern("read");
    let k_written = heap.intern("written");
    heap.set_object_prop(res, k_read, JsValue::from_number(read as f64));
    heap.set_object_prop(res, k_written, JsValue::from_number(decoded.len() as f64));
    Ok(JsValue::from_obj_id(res))
}

// ============================================================================
// Atomics (Full ECMAScript 2025 API)
// ============================================================================

/// ECMA-262 `ValidateAtomicAccessOnIntegerTypedArray(args[0], args[1])`. When
/// `write` is set, the access mode is `write` and a `TypedArray` on an immutable
/// buffer is a `TypeError`.
fn validate_atomic_access(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    write: bool,
) -> JsResult<(ObjId, TypedArrayKind, usize)> {
    let ta_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    if write {
        require_ta_writable(heap, ta_val)?;
    }
    let (oid, kind, len) = validate_integer_typed_array(heap, args, false)?;
    let idx = validate_atomic_index(heap, invoker, args, len)?;
    Ok((oid, kind, idx))
}

/// ECMA-262 25.4.3.1 `ValidateIntegerTypedArray(args[0], waitable)`. A waitable
/// array must be an `Int32Array` or a `BigInt64Array`.
fn validate_integer_typed_array(
    heap: &Heap,
    args: &[JsValue],
    waitable: bool,
) -> JsResult<(ObjId, TypedArrayKind, usize)> {
    let ta_val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let (oid, kind, len) = require_ta(heap, ta_val)?;
    if waitable && !matches!(kind, TypedArrayKind::Int32 | TypedArrayKind::BigInt64) {
        return Err(JsError::type_error(
            "Atomics operation requires an Int32Array or BigInt64Array",
        ));
    }
    if !kind.is_integer_atomic() {
        return Err(JsError::type_error(
            "Atomics operation requires an integer TypedArray",
        ));
    }
    Ok((oid, kind, len))
}

/// Converts `args[1]` to an index below `len` (ECMA-262 25.4.3.2
/// `ValidateAtomicAccess`).
fn validate_atomic_index(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    len: usize,
) -> JsResult<usize> {
    let idx = parse_byte_len(
        heap,
        invoker,
        args.get(1).copied().unwrap_or(JsValue::UNDEFINED),
    )?;
    if idx >= len {
        return Err(JsError::range_error("Atomics index out of bounds"));
    }
    Ok(idx)
}

/// ECMA-262 25.4.3.3 `RevalidateAtomicAccess`: argument conversions can shrink
/// the buffer after the index was validated.
fn revalidate_atomic_access(heap: &Heap, oid: ObjId, idx: usize) -> JsResult<()> {
    let Some(len) = heap.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    if idx >= len {
        return Err(JsError::range_error("Atomics index out of bounds"));
    }
    Ok(())
}

/// Validates the arguments of `Atomics.wait` and `Atomics.waitAsync` up to the
/// index (ECMA-262 25.4.3.14 `DoWait` steps 1-4): the array must be waitable and
/// backed by a `SharedArrayBuffer`.
fn validate_wait_access(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
) -> JsResult<(ObjId, TypedArrayKind, usize)> {
    let (oid, kind, len) = validate_integer_typed_array(heap, args, true)?;
    let buf_oid = match heap.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => ta.buffer,
        _ => unreachable!(),
    };
    if !matches!(
        heap.get_object(buf_oid).exotic(),
        Some(ExoticObject::ArrayBuffer(ab)) if ab.shared
    ) {
        return Err(JsError::type_error(
            "Atomics.wait requires a SharedArrayBuffer",
        ));
    }
    let idx = validate_atomic_index(heap, invoker, args, len)?;
    Ok((oid, kind, idx))
}

fn write_ta_raw_bytes(heap: &mut Heap, oid: ObjId, kind: TypedArrayKind, idx: usize, bytes: &[u8]) {
    let (buf_oid, byte_offset) = match heap.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => return,
    };
    let sz = kind.elem_size();
    let off = byte_offset + idx * sz;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(buf_oid).exotic_mut()
        && !ab.detached
        && off + sz <= ab.data.len()
    {
        ab.data[off..off + sz].copy_from_slice(&bytes[..sz]);
    }
}

fn encode_atomic_int(kind: TypedArrayKind, v: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    match kind {
        TypedArrayKind::Int8 => b[0] = (v as i8) as u8,
        TypedArrayKind::Uint8 => b[0] = v as u8,
        TypedArrayKind::Int16 => b[..2].copy_from_slice(&(v as i16).to_ne_bytes()),
        TypedArrayKind::Uint16 => b[..2].copy_from_slice(&(v as u16).to_ne_bytes()),
        TypedArrayKind::Int32 => b[..4].copy_from_slice(&v.to_ne_bytes()),
        TypedArrayKind::Uint32 => b[..4].copy_from_slice(&(v as u32).to_ne_bytes()),
        _ => unreachable!(),
    }
    b
}

fn atomics_rmw(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    args: &[JsValue],
    op: u8, // 0=add, 1=sub, 2=and, 3=or, 4=xor, 5=exchange
) -> JsResult<JsValue> {
    let (oid, kind, idx) = validate_atomic_access(heap, invoker, args, true)?;
    let arg_val = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    if kind.is_bigint() {
        let b = heap.to_bigint_checked(invoker, arg_val)?;
        let Some(cur_len) = heap.typed_array_len_checked(oid) else {
            return Err(JsError::type_error(
                "TypedArray buffer is detached or out of bounds",
            ));
        };
        if idx >= cur_len {
            return Err(JsError::range_error("Atomics index out of bounds"));
        }
        let old = heap.typed_array_get_elem(oid, idx);
        let a_bi = old
            .as_bigint_id()
            .map(|id| heap.get_bigint(id).clone())
            .unwrap_or_default();
        let bytes = if kind == TypedArrayKind::BigInt64 {
            let a = bigint_to_i64_wrap(&a_bi);
            let bv = bigint_to_i64_wrap(&b);
            let res = match op {
                0 => a.wrapping_add(bv),
                1 => a.wrapping_sub(bv),
                2 => a & bv,
                3 => a | bv,
                4 => a ^ bv,
                _ => bv,
            };
            res.to_ne_bytes()
        } else {
            let a = bigint_to_u64_wrap(&a_bi);
            let bv = bigint_to_u64_wrap(&b);
            let res = match op {
                0 => a.wrapping_add(bv),
                1 => a.wrapping_sub(bv),
                2 => a & bv,
                3 => a | bv,
                4 => a ^ bv,
                _ => bv,
            };
            res.to_ne_bytes()
        };
        write_ta_raw_bytes(heap, oid, kind, idx, &bytes);
        Ok(old)
    } else {
        let b = f64_to_i32_wrap(heap.to_number_checked(invoker, arg_val)?);
        let Some(cur_len) = heap.typed_array_len_checked(oid) else {
            return Err(JsError::type_error(
                "TypedArray buffer is detached or out of bounds",
            ));
        };
        if idx >= cur_len {
            return Err(JsError::range_error("Atomics index out of bounds"));
        }
        let old = heap.typed_array_get_elem(oid, idx);
        let a = f64_to_i32_wrap(heap.to_number(old));
        let res = match op {
            0 => a.wrapping_add(b),
            1 => a.wrapping_sub(b),
            2 => a & b,
            3 => a | b,
            4 => a ^ b,
            _ => b,
        };
        let bytes = encode_atomic_int(kind, res);
        write_ta_raw_bytes(heap, oid, kind, idx, &bytes);
        Ok(old)
    }
}

fn atomics_add(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    atomics_rmw(h, inv, a, 0)
}
fn atomics_sub(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    atomics_rmw(h, inv, a, 1)
}
fn atomics_and(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    atomics_rmw(h, inv, a, 2)
}
fn atomics_or(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    atomics_rmw(h, inv, a, 3)
}
fn atomics_xor(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    atomics_rmw(h, inv, a, 4)
}
fn atomics_exchange(
    h: &mut Heap,
    inv: &mut dyn JsInvoker,
    _: JsValue,
    a: &[JsValue],
) -> JsResult<JsValue> {
    atomics_rmw(h, inv, a, 5)
}

fn atomics_compare_exchange(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, kind, idx) = validate_atomic_access(heap, invoker, args, true)?;
    let expected = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let replacement = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let expected_bytes = encode_ta_elem(heap, invoker, kind, expected)?;
    let replacement_bytes = encode_ta_elem(heap, invoker, kind, replacement)?;
    let Some(cur_len) = heap.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    if idx >= cur_len {
        return Err(JsError::range_error("Atomics index out of bounds"));
    }
    let old = heap.typed_array_get_elem(oid, idx);
    let (buf_oid, byte_offset) = match heap.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => unreachable!(),
    };
    let sz = kind.elem_size();
    let off = byte_offset + idx * sz;
    if let Some(ExoticObject::ArrayBuffer(ab)) = heap.get_object_mut(buf_oid).exotic_mut()
        && !ab.detached
        && off + sz <= ab.data.len()
        && ab.data[off..off + sz] == expected_bytes[..sz]
    {
        ab.data[off..off + sz].copy_from_slice(&replacement_bytes[..sz]);
    }
    Ok(old)
}

fn atomics_load(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, _, idx) = validate_atomic_access(heap, invoker, args, false)?;
    revalidate_atomic_access(heap, oid, idx)?;
    Ok(heap.typed_array_get_elem(oid, idx))
}

fn atomics_store(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, kind, idx) = validate_atomic_access(heap, invoker, args, true)?;
    let val = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let stored = if kind.is_bigint() {
        let bi = heap.to_bigint_checked(invoker, val)?;
        JsValue::from_bigint_id(heap.alloc_bigint(bi))
    } else {
        // `ToIntegerOrInfinity`, which maps NaN and -0 to +0.
        let n = heap.to_number_checked(invoker, val)?;
        JsValue::from_number(if n.is_nan() { 0.0 } else { n.trunc() + 0.0 })
    };
    revalidate_atomic_access(heap, oid, idx)?;
    heap.typed_array_set_elem(invoker, oid, idx, stored)?;
    Ok(stored)
}

fn atomics_is_lock_free(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let n = f64_to_i32_wrap(
        heap.to_number_checked(invoker, args.first().copied().unwrap_or(JsValue::UNDEFINED))?,
    );
    Ok(JsValue::from_bool(matches!(n, 1 | 2 | 4 | 8)))
}

fn atomics_wait(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, kind, idx) = validate_wait_access(heap, invoker, args)?;
    let expected = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let exp_i64 = if kind == TypedArrayKind::BigInt64 {
        bigint_to_i64_wrap(&heap.to_bigint_checked(invoker, expected)?)
    } else {
        f64_to_i32_wrap(heap.to_number_checked(invoker, expected)?) as i64
    };
    let timeout_val = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let timeout_ms = if timeout_val.is_undefined() {
        f64::INFINITY
    } else {
        let q = heap.to_number_checked(invoker, timeout_val)?;
        if q.is_nan() {
            f64::INFINITY
        } else {
            q.max(0.0)
        }
    };
    let cur = heap.typed_array_get_elem(oid, idx);
    let equal = if kind == TypedArrayKind::BigInt64 {
        let cur_bi = cur
            .as_bigint_id()
            .map(|id| heap.get_bigint(id).clone())
            .unwrap_or_default();
        bigint_to_i64_wrap(&cur_bi) == exp_i64
    } else {
        f64_to_i32_wrap(heap.to_number(cur)) as i64 == exp_i64
    };
    if !equal {
        return Ok(JsValue::from_str_id(heap.intern("not-equal")));
    }
    // The runtime has a single agent, so nothing can notify this waiter: it
    // sleeps for the whole timeout, or forever when there is none.
    if timeout_ms.is_finite() {
        if let Ok(timeout) = Duration::try_from_secs_f64(timeout_ms / 1000.0) {
            std::thread::sleep(timeout);
        }
    } else {
        loop {
            std::thread::park();
        }
    }
    Ok(JsValue::from_str_id(heap.intern("timed-out")))
}

fn make_wait_async_result(heap: &mut Heap, is_async: bool, value: JsValue) -> JsValue {
    let obj = heap.alloc_object_with_capacity(2);
    let k_async = heap.intern("async");
    let k_value = heap.intern("value");
    heap.set_object_prop(obj, k_async, JsValue::from_bool(is_async));
    heap.set_object_prop(obj, k_value, value);
    JsValue::from_obj_id(obj)
}

fn atomics_wait_async(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, kind, idx) = validate_wait_access(heap, invoker, args)?;
    let (buf_oid, ta_byte_offset) = match heap.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => unreachable!(),
    };
    let expected = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);
    let exp_i64 = if kind == TypedArrayKind::BigInt64 {
        bigint_to_i64_wrap(&heap.to_bigint_checked(invoker, expected)?)
    } else {
        f64_to_i32_wrap(heap.to_number_checked(invoker, expected)?) as i64
    };
    let timeout_arg = args.get(3).copied().unwrap_or(JsValue::UNDEFINED);
    let timeout_ms = if timeout_arg.is_undefined() {
        f64::INFINITY
    } else {
        let q = heap.to_number_checked(invoker, timeout_arg)?;
        if q.is_nan() {
            f64::INFINITY
        } else {
            q.max(0.0)
        }
    };
    let Some(cur_len) = heap.typed_array_len_checked(oid) else {
        return Err(JsError::type_error(
            "TypedArray buffer is detached or out of bounds",
        ));
    };
    if idx >= cur_len {
        return Err(JsError::range_error("Atomics index out of bounds"));
    }
    let cur = heap.typed_array_get_elem(oid, idx);
    let equal = if kind == TypedArrayKind::BigInt64 {
        let cur_bi = cur
            .as_bigint_id()
            .map(|id| heap.get_bigint(id).clone())
            .unwrap_or_default();
        bigint_to_i64_wrap(&cur_bi) == exp_i64
    } else {
        f64_to_i32_wrap(heap.to_number(cur)) as i64 == exp_i64
    };
    if !equal {
        let val = JsValue::from_str_id(heap.intern("not-equal"));
        return Ok(make_wait_async_result(heap, false, val));
    }
    if timeout_ms == 0.0 {
        let val = JsValue::from_str_id(heap.intern("timed-out"));
        return Ok(make_wait_async_result(heap, false, val));
    }
    let deadline = if timeout_ms.is_finite() && timeout_ms < 1e15 {
        Instant::now().checked_add(Duration::from_secs_f64(timeout_ms / 1000.0))
    } else {
        None
    };
    let promise = heap.alloc_promise();
    let byte_offset = ta_byte_offset + idx * kind.elem_size();
    heap.atomic_waiters.push(AtomicWaiter {
        buffer: buf_oid,
        byte_offset,
        promise,
        deadline,
    });
    Ok(make_wait_async_result(
        heap,
        true,
        JsValue::from_obj_id(promise),
    ))
}

fn atomics_notify(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (oid, kind, len) = validate_integer_typed_array(heap, args, true)?;
    let idx = validate_atomic_index(heap, invoker, args, len)?;
    let count = match args.get(2).copied() {
        None => usize::MAX,
        Some(v) if v.is_undefined() => usize::MAX,
        Some(v) => {
            let n = heap.to_number_checked(invoker, v)?;
            if n.is_nan() || n <= 0.0 {
                0
            } else if !n.is_finite() {
                usize::MAX
            } else {
                n.trunc().min(usize::MAX as f64) as usize
            }
        }
    };
    let (buf_oid, ta_byte_offset) = match heap.get_object(oid).exotic() {
        Some(ExoticObject::TypedArray(ta)) => (ta.buffer, ta.byte_offset),
        _ => unreachable!(),
    };
    let is_shared = matches!(
        heap.get_object(buf_oid).exotic(),
        Some(ExoticObject::ArrayBuffer(ab)) if ab.shared
    );
    if !is_shared || count == 0 {
        return Ok(JsValue::from_i32(0));
    }
    heap.sweep_expired_atomic_waiters();
    let target_offset = ta_byte_offset + idx * kind.elem_size();
    let mut woken = Vec::new();
    heap.atomic_waiters.retain(|w| {
        if woken.len() < count && w.buffer == buf_oid && w.byte_offset == target_offset {
            woken.push(w.promise);
            false
        } else {
            true
        }
    });
    let woken_count = woken.len();
    if !woken.is_empty() {
        let ok_val = JsValue::from_str_id(heap.intern("ok"));
        for p in woken {
            heap.fulfill_promise_direct(p, ok_val);
        }
    }
    Ok(JsValue::from_number(woken_count as f64))
}

fn atomics_pause(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    _: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if let Some(&n) = args.first()
        && !n.is_undefined()
    {
        let v = heap.to_number_checked(invoker, n)?;
        if !v.is_finite() || v.fract() != 0.0 {
            return Err(JsError::type_error(
                "Atomics.pause argument must be an integral number",
            ));
        }
    }
    std::hint::spin_loop();
    Ok(JsValue::UNDEFINED)
}
