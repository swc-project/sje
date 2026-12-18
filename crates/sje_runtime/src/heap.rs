//! Contiguous slab heap, string interner, closures, collections, and mark-and-sweep GC.

use std::{collections::VecDeque, time::Instant};

use num_bigint::BigInt;
use rustc_hash::{FxHashMap, FxHashSet};
use sje_value::{
    ArrId, BigIntId, ErrId, FuncId, JsValue, MapId, NativeFnId, ObjId, SetId, StrId, SymId,
    simd_str,
};
use smallvec::SmallVec;

use crate::{
    error::JsResult,
    exotic::{
        ExoticObject, GeneratorResumeKind, IteratorHelperState, Microtask, PromiseReaction,
        PromiseStatus,
    },
    shape::{ShapeIc, ShapeTable},
};

/// Callback interface allowing built-in methods (such as `Array.prototype.map`
/// or `Array.prototype.sort`) to invoke JavaScript closures or native functions
/// without creating a circular dependency on the VM or AOT engine.
pub trait JsInvoker {
    fn invoke(
        &mut self,
        heap: &mut Heap,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue>;

    fn eval_source(&mut self, _heap: &mut Heap, _source: &str) -> JsResult<JsValue> {
        Err(crate::JsError::error(
            "dynamic evaluation is not available without an active VM",
        ))
    }

    fn resume_generator(
        &mut self,
        _heap: &mut Heap,
        _gen_obj: ObjId,
        _val: JsValue,
        _kind: GeneratorResumeKind,
    ) -> JsResult<JsValue> {
        Err(crate::JsError::type_error(
            "generators require an active VM",
        ))
    }

    fn resume_async(
        &mut self,
        _heap: &mut Heap,
        _gen_obj: ObjId,
        _promise_id: ObjId,
        _val: JsValue,
        _is_throw: bool,
    ) -> JsResult<()> {
        Err(crate::JsError::type_error(
            "async functions require an active VM",
        ))
    }

    fn resume_async_generator(
        &mut self,
        _heap: &mut Heap,
        _gen_obj: ObjId,
        _val: JsValue,
        _kind: GeneratorResumeKind,
    ) -> JsResult<JsValue> {
        Err(crate::JsError::type_error(
            "async generators require an active VM",
        ))
    }

    fn finish_async_gen_return(
        &mut self,
        _heap: &mut Heap,
        _gen_obj: ObjId,
        _promise_id: ObjId,
        _val: JsValue,
        _is_rejected: bool,
    ) -> JsResult<()> {
        Err(crate::JsError::type_error(
            "async generators require an active VM",
        ))
    }

    fn construct_value(
        &mut self,
        heap: &mut Heap,
        target: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        self.construct_value_with_new_target(heap, target, args, target)
    }

    fn construct_value_with_new_target(
        &mut self,
        heap: &mut Heap,
        target: JsValue,
        args: &[JsValue],
        _new_target: JsValue,
    ) -> JsResult<JsValue> {
        self.invoke(heap, target, JsValue::UNDEFINED, args)
    }
}

/// No-op invoker used when only non-callback runtime operations are exercised.
pub struct NoopInvoker;

impl JsInvoker for NoopInvoker {
    fn invoke(
        &mut self,
        heap: &mut Heap,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if let Some(native_id) = callee.as_native_fn_id() {
            let func = heap.native_fn(native_id).func;
            return func(heap, self, this_val, args);
        }
        Err(crate::JsError::type_error(
            "cannot invoke JS closure without an active execution engine",
        ))
    }
}

/// Signature of a registered native host function.
pub type NativeFn = fn(
    heap: &mut Heap,
    invoker: &mut dyn JsInvoker,
    this_val: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue>;

/// Metadata for a registered native host function.
#[derive(Clone, Copy)]
pub struct NativeFnEntry {
    pub name: StrId,
    pub func: NativeFn,
    pub arity: u16,
    pub extra_props: Option<ObjId>,
}

impl std::fmt::Debug for NativeFnEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeFnEntry")
            .field("name", &self.name)
            .field("arity", &self.arity)
            .finish()
    }
}

/// Handle to a heap-allocated mutable upvalue cell.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct UpvalueId(pub u32);

impl UpvalueId {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Heap-allocated mutable cell shared by closures capturing the same variable.
#[derive(Clone, Copy, Debug)]
pub struct UpvalueCell {
    pub value: JsValue,
}

/// Heap-allocated JavaScript string with cached ASCII flag.
#[derive(Clone, Debug)]
pub struct JsString {
    pub data: String,
    pub is_ascii: bool,
    pub interned: bool,
}

impl JsString {
    #[inline]
    pub fn new(data: String, interned: bool) -> Self {
        let is_ascii = simd_str::is_ascii(data.as_bytes());
        Self {
            data,
            is_ascii,
            interned,
        }
    }

    #[inline(always)]
    pub fn as_str(&self) -> &str {
        &self.data
    }

    /// Length in UTF-16 code units per ECMAScript semantics.
    #[inline]
    pub fn utf16_len(&self) -> usize {
        if self.is_ascii {
            self.data.len()
        } else {
            self.data.encode_utf16().count()
        }
    }
}

/// Unified property key supporting both string and symbol keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropKey {
    Str(StrId),
    Sym(SymId),
}

/// Property storage kind (data vs accessor descriptor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropKind {
    Data { writable: bool },
    Accessor { get: JsValue, set: JsValue },
}

/// ECMAScript property descriptor attributes for non-default properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropAttrs {
    pub kind: PropKind,
    pub enumerable: bool,
    pub configurable: bool,
}

impl Default for PropAttrs {
    #[inline(always)]
    fn default() -> Self {
        Self {
            kind: PropKind::Data { writable: true },
            enumerable: true,
            configurable: true,
        }
    }
}

/// Private class member storage entry (`#field`, `#method`, `get #x`, `set #x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivateSlot {
    Data(JsValue),
    Method(JsValue),
    Accessor { get: JsValue, set: JsValue },
}

/// Number of property slots stored inline directly inside [`JsObject`] before
/// spilling to a heap `Vec<JsValue>` in [`ObjectRareData`].
pub const INLINE_OBJECT_SLOTS: usize = 4;

const SPILLED_SLOTS_SENTINEL: u8 = u8::MAX;
const NO_PROTOTYPE: u32 = u32::MAX;

#[inline(always)]
fn encode_prototype(prototype: Option<ObjId>) -> u32 {
    match prototype {
        Some(id) => {
            debug_assert!(id.0 != NO_PROTOTYPE);
            id.0
        }
        None => NO_PROTOTYPE,
    }
}

/// Lazily allocated side-table for rarely-used object state (spilled property slots,
/// dictionary properties, symbol properties, non-default descriptors, private fields,
/// and exotic payloads).
///
/// Packing these behind one `Option<Box<ObjectRareData>>` keeps [`JsObject`] and
/// `Option<JsObject>` at 56 bytes (fitting inside one 64-byte cache line) while
/// storing up to 4 property slots inline without heap allocation.
#[derive(Clone, Debug, Default)]
pub struct ObjectRareData {
    pub spilled_slots: Option<Vec<JsValue>>,
    pub dict: Option<FxHashMap<StrId, JsValue>>,
    pub dict_order: Option<Vec<StrId>>,
    pub symbol_props: Option<FxHashMap<SymId, JsValue>>,
    pub symbol_order: Option<Vec<SymId>>,
    pub attrs: Option<FxHashMap<PropKey, PropAttrs>>,
    pub private_fields: Option<FxHashMap<u64, PrivateSlot>>,
    pub constructor_tag: Option<JsValue>,
    pub exotic: Option<ExoticObject>,
}

/// Bit flags packing object integrity and rare-data presence into one byte
/// so [`JsObject::is_fast_shape`] compiles to a single `flags == 0` check.
const OBJ_FLAG_NON_EXTENSIBLE: u8 = 1 << 0;
const OBJ_FLAG_SEALED: u8 = 1 << 1;
const OBJ_FLAG_FROZEN: u8 = 1 << 2;
const OBJ_FLAG_HAS_DICT: u8 = 1 << 3;
const OBJ_FLAG_HAS_ATTRS: u8 = 1 << 4;
const OBJ_FLAG_HAS_EXOTIC: u8 = 1 << 5;
const OBJ_FLAGS_PROTO_SET_INTERCEPT: u8 =
    OBJ_FLAG_FROZEN | OBJ_FLAG_HAS_ATTRS | OBJ_FLAG_HAS_EXOTIC;

/// Heap-allocated JavaScript object backed by a hidden-class `Shape`.
///
/// Up to [`INLINE_OBJECT_SLOTS`] property values live inline in `inline_slots`;
/// adding a 5th property spills all slots into `rare.spilled_slots` and marks
/// `inline_len = SPILLED_SLOTS_SENTINEL`.
#[derive(Clone, Debug)]
pub struct JsObject {
    pub shape_id: u32,
    prototype_raw: u32,
    flags: u8,
    inline_len: u8,
    pub is_error: bool,
    inline_slots: [JsValue; INLINE_OBJECT_SLOTS],
    pub rare: Option<Box<ObjectRareData>>,
}

const _: () = {
    assert!(core::mem::size_of::<JsObject>() <= 64);
    assert!(core::mem::size_of::<Option<JsObject>>() <= 64);
};

impl JsObject {
    #[inline]
    pub fn new(prototype: Option<ObjId>) -> Self {
        Self {
            shape_id: ShapeTable::EMPTY_SHAPE_ID,
            prototype_raw: encode_prototype(prototype),
            flags: 0,
            inline_len: 0,
            is_error: false,
            inline_slots: [JsValue::UNDEFINED; INLINE_OBJECT_SLOTS],
            rare: None,
        }
    }

    #[inline]
    pub fn with_capacity(prototype: Option<ObjId>, cap: usize) -> Self {
        if cap <= INLINE_OBJECT_SLOTS {
            Self::new(prototype)
        } else {
            Self::with_capacity_spilled(prototype, cap)
        }
    }

    #[cold]
    #[inline(never)]
    fn with_capacity_spilled(prototype: Option<ObjId>, cap: usize) -> Self {
        let mut rare = Box::new(ObjectRareData::default());
        rare.spilled_slots = Some(Vec::with_capacity(cap));
        Self {
            shape_id: ShapeTable::EMPTY_SHAPE_ID,
            prototype_raw: encode_prototype(prototype),
            flags: 0,
            inline_len: SPILLED_SLOTS_SENTINEL,
            is_error: false,
            inline_slots: [JsValue::UNDEFINED; INLINE_OBJECT_SLOTS],
            rare: Some(rare),
        }
    }

    #[inline(always)]
    pub fn prototype(&self) -> Option<ObjId> {
        if self.prototype_raw == NO_PROTOTYPE {
            None
        } else {
            Some(ObjId(self.prototype_raw))
        }
    }

    #[inline(always)]
    pub fn set_prototype(&mut self, prototype: Option<ObjId>) {
        self.prototype_raw = encode_prototype(prototype);
    }

    #[inline(always)]
    pub fn is_spilled(&self) -> bool {
        self.inline_len == SPILLED_SLOTS_SENTINEL
    }

    /// Reads a property slot value by index.
    #[inline(always)]
    pub fn get_slot(&self, slot: usize) -> JsValue {
        if !self.is_spilled() {
            debug_assert!(slot < self.inline_len as usize);
            self.inline_slots[slot]
        } else {
            self.get_slot_spilled(slot)
        }
    }

    #[cold]
    #[inline(never)]
    fn get_slot_spilled(&self, slot: usize) -> JsValue {
        self.rare
            .as_deref()
            .and_then(|r| r.spilled_slots.as_deref())
            .expect("spilled object has spilled_slots")[slot]
    }

    /// Writes a property slot value by index.
    #[inline(always)]
    pub fn set_slot(&mut self, slot: usize, value: JsValue) {
        if !self.is_spilled() {
            debug_assert!(slot < self.inline_len as usize);
            self.inline_slots[slot] = value;
        } else {
            self.set_slot_spilled(slot, value);
        }
    }

    #[cold]
    #[inline(never)]
    fn set_slot_spilled(&mut self, slot: usize, value: JsValue) {
        self.rare
            .as_deref_mut()
            .and_then(|r| r.spilled_slots.as_deref_mut())
            .expect("spilled object has spilled_slots")[slot] = value;
    }

    /// Appends a property slot value and returns the active slot storage pointer
    /// for [`FastObjectView::slots`].
    ///
    /// Callers must only invoke this on a `JsObject` already residing in `Heap::objects`.
    #[inline(always)]
    pub fn push_slot(&mut self, value: JsValue) -> *mut u64 {
        let len = self.inline_len as usize;
        if len < INLINE_OBJECT_SLOTS {
            self.inline_slots[len] = value;
            self.inline_len = (len + 1) as u8;
            self.inline_slots.as_mut_ptr() as *mut u64
        } else {
            self.push_slot_slow(value)
        }
    }

    #[cold]
    #[inline(never)]
    fn push_slot_slow(&mut self, value: JsValue) -> *mut u64 {
        if self.inline_len == INLINE_OBJECT_SLOTS as u8 {
            let mut vec = Vec::with_capacity(INLINE_OBJECT_SLOTS * 2);
            vec.extend_from_slice(&self.inline_slots);
            vec.push(value);
            let ptr = vec.as_mut_ptr() as *mut u64;
            self.rare_mut().spilled_slots = Some(vec);
            self.inline_len = SPILLED_SLOTS_SENTINEL;
            ptr
        } else {
            debug_assert!(self.is_spilled());
            let vec = self
                .rare
                .as_deref_mut()
                .and_then(|r| r.spilled_slots.as_mut())
                .expect("spilled object has spilled_slots");
            vec.push(value);
            vec.as_mut_ptr() as *mut u64
        }
    }

    /// Returns a slice of all live property slots (inline or spilled).
    #[inline(always)]
    pub fn slots_slice(&self) -> &[JsValue] {
        if !self.is_spilled() {
            &self.inline_slots[..self.inline_len as usize]
        } else {
            self.spilled_slots_slice()
        }
    }

    #[cold]
    #[inline(never)]
    fn spilled_slots_slice(&self) -> &[JsValue] {
        self.rare
            .as_deref()
            .and_then(|r| r.spilled_slots.as_deref())
            .unwrap_or(&[])
    }

    /// Returns the raw pointer to this object's inline slot array.
    #[inline(always)]
    pub(crate) fn inline_slots_mut_ptr(&mut self) -> *mut u64 {
        self.inline_slots.as_mut_ptr() as *mut u64
    }

    /// Returns the raw pointer to this object's active slot buffer (inline or spilled).
    ///
    /// Callers must only invoke this on a `JsObject` already residing in `Heap::objects`.
    #[inline(always)]
    pub fn slots_mut_ptr(&mut self) -> *mut u64 {
        if !self.is_spilled() {
            self.inline_slots.as_mut_ptr() as *mut u64
        } else {
            self.spilled_slots_mut_ptr()
        }
    }

    #[cold]
    #[inline(never)]
    fn spilled_slots_mut_ptr(&mut self) -> *mut u64 {
        self.rare
            .as_deref_mut()
            .and_then(|r| r.spilled_slots.as_mut())
            .map_or(core::ptr::null_mut(), |v| v.as_mut_ptr() as *mut u64)
    }

    /// Clears all shape-mode property slots (called when transitioning to dictionary mode).
    #[inline]
    pub fn clear_slots(&mut self) {
        if self.is_spilled()
            && let Some(rare) = self.rare.as_deref_mut()
        {
            rare.spilled_slots = None;
        }
        self.inline_len = 0;
    }

    #[inline(always)]
    pub fn rare(&self) -> Option<&ObjectRareData> {
        self.rare.as_deref()
    }

    #[inline(always)]
    pub fn rare_mut(&mut self) -> &mut ObjectRareData {
        self.rare
            .get_or_insert_with(|| Box::new(ObjectRareData::default()))
    }

    #[inline(always)]
    pub fn is_extensible(&self) -> bool {
        self.flags & OBJ_FLAG_NON_EXTENSIBLE == 0
    }

    #[inline(always)]
    pub fn is_sealed(&self) -> bool {
        self.flags & OBJ_FLAG_SEALED != 0
    }

    #[inline(always)]
    pub fn is_frozen(&self) -> bool {
        self.flags & OBJ_FLAG_FROZEN != 0
    }

    #[inline(always)]
    pub fn has_dict(&self) -> bool {
        self.flags & OBJ_FLAG_HAS_DICT != 0
    }

    #[inline(always)]
    pub fn has_attrs(&self) -> bool {
        self.flags & OBJ_FLAG_HAS_ATTRS != 0
    }

    #[inline(always)]
    pub fn has_exotic(&self) -> bool {
        self.flags & OBJ_FLAG_HAS_EXOTIC != 0
    }

    /// Returns `true` if this object may carry an inherited setter, non-writable
    /// data property, or exotic behavior that can intercept a child property set.
    #[inline(always)]
    pub fn may_intercept_proto_set(&self) -> bool {
        self.flags & OBJ_FLAGS_PROTO_SET_INTERCEPT != 0
    }

    #[inline(always)]
    pub(crate) fn set_non_extensible(&mut self) {
        self.flags |= OBJ_FLAG_NON_EXTENSIBLE;
    }

    #[inline(always)]
    pub(crate) fn set_sealed(&mut self) {
        self.flags |= OBJ_FLAG_NON_EXTENSIBLE | OBJ_FLAG_SEALED;
    }

    #[inline(always)]
    pub(crate) fn set_frozen(&mut self) {
        self.flags |= OBJ_FLAG_NON_EXTENSIBLE | OBJ_FLAG_SEALED | OBJ_FLAG_FROZEN;
    }

    #[inline(always)]
    pub(crate) fn set_dict(&mut self, dict: FxHashMap<StrId, JsValue>, order: Vec<StrId>) {
        self.flags |= OBJ_FLAG_HAS_DICT;
        let rare = self.rare_mut();
        rare.dict = Some(dict);
        rare.dict_order = Some(order);
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn dict_mut_or_insert(&mut self) -> &mut FxHashMap<StrId, JsValue> {
        self.flags |= OBJ_FLAG_HAS_DICT;
        self.rare_mut().dict.get_or_insert_with(FxHashMap::default)
    }

    #[inline(always)]
    pub(crate) fn attrs_mut(&mut self) -> &mut FxHashMap<PropKey, PropAttrs> {
        self.flags |= OBJ_FLAG_HAS_ATTRS;
        self.rare_mut().attrs.get_or_insert_with(FxHashMap::default)
    }

    #[inline(always)]
    pub(crate) fn set_exotic(&mut self, exotic: ExoticObject) {
        self.flags |= OBJ_FLAG_HAS_EXOTIC;
        self.rare_mut().exotic = Some(exotic);
    }

    #[inline(always)]
    pub fn dict(&self) -> Option<&FxHashMap<StrId, JsValue>> {
        if !self.has_dict() {
            return None;
        }
        self.rare.as_deref().and_then(|r| r.dict.as_ref())
    }

    #[inline(always)]
    pub fn attrs(&self) -> Option<&FxHashMap<PropKey, PropAttrs>> {
        if !self.has_attrs() {
            return None;
        }
        self.rare.as_deref().and_then(|r| r.attrs.as_ref())
    }

    #[inline(always)]
    pub fn exotic(&self) -> Option<&ExoticObject> {
        if !self.has_exotic() {
            return None;
        }
        self.rare.as_deref().and_then(|r| r.exotic.as_ref())
    }

    #[inline(always)]
    pub fn exotic_mut(&mut self) -> Option<&mut ExoticObject> {
        if !self.has_exotic() {
            return None;
        }
        self.rare.as_deref_mut().and_then(|r| r.exotic.as_mut())
    }

    /// Returns `true` when the object qualifies for inline shape-IC fast paths.
    #[inline(always)]
    pub fn is_fast_shape(&self) -> bool {
        self.flags == 0
    }
}

/// Heap-allocated dense JavaScript array.
#[derive(Clone, Debug)]
pub struct JsArray {
    pub elements: Vec<JsValue>,
    pub extra_props: Option<ObjId>,
    pub length_writable: bool,
    pub frozen: bool,
}

impl JsArray {
    #[inline]
    pub fn new(elements: Vec<JsValue>) -> Self {
        Self {
            elements,
            extra_props: None,
            length_writable: true,
            frozen: false,
        }
    }
}

/// Heap-allocated JavaScript closure.
#[derive(Clone, Debug)]
pub struct JsClosure {
    pub proto_id: u32,
    pub upvalues: SmallVec<[UpvalueId; 4]>,
    pub name: StrId,
    pub arity: u16,
    pub prototype: Option<ObjId>,
    pub prototype_writable: bool,
    pub bound_this: Option<JsValue>,
    pub is_arrow: bool,
    pub extra_props: Option<ObjId>,
    pub home_object: Option<JsValue>,
    pub super_ctor: Option<JsValue>,
    pub field_init: Option<JsValue>,
    pub module_exports: Option<ObjId>,
}

/// Hashable key implementing ECMAScript `SameValueZero` for `Map` and `Set`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CollectionKey {
    Raw(u64),
    Str(String),
    BigInt(BigInt),
}

/// Heap-allocated insertion-ordered JavaScript `Map`.
#[derive(Clone, Debug, Default)]
pub struct JsMap {
    pub entries: Vec<Option<(JsValue, JsValue)>>,
    pub index: FxHashMap<CollectionKey, usize>,
    pub len: usize,
    pub extra_props: Option<ObjId>,
}

/// Heap-allocated insertion-ordered JavaScript `Set`.
#[derive(Clone, Debug, Default)]
pub struct JsSet {
    pub entries: Vec<Option<JsValue>>,
    pub index: FxHashMap<CollectionKey, usize>,
    pub len: usize,
    pub extra_props: Option<ObjId>,
}

/// Heap-allocated JavaScript `Error` object.
#[derive(Clone, Debug)]
pub struct JsErrorObj {
    pub name: StrId,
    pub message: StrId,
    pub stack: Vec<String>,
    pub extra_props: Option<ObjId>,
}

/// Heap-allocated JavaScript `Symbol`.
#[derive(Clone, Debug)]
pub struct JsSymbol {
    pub description: Option<StrId>,
}

/// Pre-interned well-known string IDs for O(1) comparisons and property lookups.
#[derive(Clone, Copy, Debug)]
pub struct WellKnownStrings {
    pub empty: StrId,
    pub length: StrId,
    pub push: StrId,
    pub prototype: StrId,
    pub constructor: StrId,
    pub proto_key: StrId,
    pub name: StrId,
    pub message: StrId,
    pub stack: StrId,
    pub size: StrId,
    pub to_string: StrId,
    pub value_of: StrId,
    pub undefined: StrId,
    pub null: StrId,
    pub true_str: StrId,
    pub false_str: StrId,
    pub nan: StrId,
    pub infinity: StrId,
    pub neg_infinity: StrId,
    pub object_tag: StrId,
    pub error: StrId,
    pub type_error: StrId,
    pub reference_error: StrId,
    pub range_error: StrId,
    pub syntax_error: StrId,
}

/// Well-known ECMAScript symbols (`Symbol.*`).
#[derive(Clone, Copy, Debug)]
pub struct WellKnownSymbols {
    pub iterator: SymId,
    pub async_iterator: SymId,
    pub to_string_tag: SymId,
    pub to_primitive: SymId,
    pub has_instance: SymId,
    pub is_concat_spreadable: SymId,
    pub species: SymId,
    pub match_sym: SymId,
    pub match_all: SymId,
    pub replace: SymId,
    pub search: SymId,
    pub split: SymId,
    pub unscopables: SymId,
    pub dispose: SymId,
    pub async_dispose: SymId,
}

/// Built-in prototype object handles.
#[derive(Clone, Copy, Debug)]
pub struct BuiltinPrototypes {
    pub object_proto: ObjId,
    pub array_proto: ObjId,
    pub string_proto: ObjId,
    pub number_proto: ObjId,
    pub boolean_proto: ObjId,
    pub bigint_proto: ObjId,
    pub symbol_proto: ObjId,
    pub function_proto: ObjId,
    pub map_proto: ObjId,
    pub set_proto: ObjId,
    pub error_proto: ObjId,
    pub iterator_proto: ObjId,
    pub async_iterator_proto: ObjId,
    pub generator_proto: ObjId,
    pub async_generator_proto: ObjId,
    pub promise_proto: ObjId,
    pub regexp_proto: ObjId,
    pub weak_map_proto: ObjId,
    pub weak_set_proto: ObjId,
    pub weak_ref_proto: ObjId,
    pub finalization_registry_proto: ObjId,
    pub array_buffer_proto: ObjId,
    pub shared_array_buffer_proto: ObjId,
    pub data_view_proto: ObjId,
    pub typed_array_base_proto: ObjId,
    pub typed_array_protos: [ObjId; 12],
    pub date_proto: ObjId,
}

/// Flat C-compatible descriptor for an array's element buffer, used by
/// Cranelift-generated inline `GetElem`/`SetElem` fast paths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FastArrayView {
    pub data: *mut u64,
    pub len: usize,
}

impl Default for FastArrayView {
    #[inline(always)]
    fn default() -> Self {
        Self {
            data: core::ptr::null_mut(),
            len: 0,
        }
    }
}

/// Flat C-compatible descriptor for an object's shape and property slots,
/// used by Cranelift-generated inline `GetProp`/`SetProp` IC fast paths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FastObjectView {
    pub slots: *mut u64,
    pub shape_id: u32,
    /// `0` when the object uses shape-mode slots and is mutable; non-zero for
    /// dictionary mode, frozen objects, or freed slots.
    pub flags: u32,
}

impl Default for FastObjectView {
    #[inline(always)]
    fn default() -> Self {
        Self {
            slots: core::ptr::null_mut(),
            shape_id: u32::MAX,
            flags: 1,
        }
    }
}

/// Header of a GC root frame that native code links into the heap.
///
/// Native code keeps JavaScript registers in machine registers, where the
/// garbage collector cannot see them. Each native function therefore owns one
/// frame on its machine stack: the header is followed by `len` raw
/// [`JsValue`] bits. The function links the frame on entry, stores its live
/// values into it before each call that can run JavaScript, and unlinks it on
/// every exit. [`Heap::collect_garbage`] marks the values of every linked frame.
#[repr(C)]
#[derive(Debug)]
pub struct NativeRootFrame {
    /// The frame linked before this one, or null.
    pub prev: *const NativeRootFrame,
    /// Number of `u64` value slots after the header.
    pub len: usize,
}

/// Original built-in iterator method IDs used to guard fast-path iteration.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinIterFns {
    pub arr_values: Option<NativeFnId>,
    pub str_iter: Option<NativeFnId>,
    pub map_entries: Option<NativeFnId>,
    pub set_values: Option<NativeFnId>,
    pub builtin_iter_next: Option<NativeFnId>,
    pub next_key: Option<StrId>,
}

/// Contiguous slab heap managing all SJE runtime objects, shapes, globals, and GC.
pub struct Heap {
    pub shapes: ShapeTable,
    pub strings: Vec<Option<JsString>>,
    intern_map: FxHashMap<String, StrId>,
    free_strings: Vec<u32>,

    pub objects: Vec<Option<JsObject>>,
    pub fast_objects: Vec<FastObjectView>,
    free_objects: Vec<u32>,

    pub arrays: Vec<Option<JsArray>>,
    pub fast_arrays: Vec<FastArrayView>,
    free_arrays: Vec<u32>,

    pub closures: Vec<Option<JsClosure>>,
    free_closures: Vec<u32>,

    pub upvalues: Vec<Option<UpvalueCell>>,
    free_upvalues: Vec<u32>,

    pub native_fns: Vec<NativeFnEntry>,

    pub maps: Vec<Option<JsMap>>,
    free_maps: Vec<u32>,

    pub sets: Vec<Option<JsSet>>,
    free_sets: Vec<u32>,

    pub errors: Vec<Option<JsErrorObj>>,
    free_errors: Vec<u32>,

    pub symbols: Vec<JsSymbol>,
    pub symbol_registry: FxHashMap<String, SymId>,
    pub symbol_registry_rev: FxHashMap<SymId, String>,

    pub bigints: Vec<Option<BigInt>>,
    free_bigints: Vec<u32>,

    pub well_known: WellKnownStrings,
    pub well_known_symbols: WellKnownSymbols,
    pub protos: BuiltinPrototypes,
    pub object_ctor: Option<ObjId>,
    pub global_obj: ObjId,
    pub globals: FxHashMap<StrId, JsValue>,
    /// Monotonic version counter bumped on every mutation to `globals`.
    pub globals_version: u64,
    /// Monotonic version counter bumped whenever any object gains a prototype-set
    /// intercepting flag/descriptor/exotic state, changes its `[[Prototype]]`, or
    /// GC runs (preventing recycled `ObjId` false hits).
    pub proto_set_version: u64,

    /// Built-in method dispatch tables for fast primitive/collection method lookup.
    pub array_methods: FxHashMap<StrId, NativeFnId>,
    pub string_methods: FxHashMap<StrId, NativeFnId>,
    pub number_methods: FxHashMap<StrId, NativeFnId>,
    pub boolean_methods: FxHashMap<StrId, NativeFnId>,
    pub bigint_methods: FxHashMap<StrId, NativeFnId>,
    pub symbol_methods: FxHashMap<StrId, NativeFnId>,
    pub map_methods: FxHashMap<StrId, NativeFnId>,
    pub set_methods: FxHashMap<StrId, NativeFnId>,
    pub function_methods: FxHashMap<StrId, NativeFnId>,
    pub builtin_iter_fns: BuiltinIterFns,

    /// Next unique runtime brand ID for private class fields.
    pub next_private_brand: u32,
    /// FIFO microtask queue for Promises, `async`/`await`, and `queueMicrotask`.
    pub microtasks: VecDeque<Microtask>,
    /// Pending `Atomics.waitAsync` waiters awaiting `Atomics.notify` or timeout.
    pub atomic_waiters: Vec<crate::binary::AtomicWaiter>,

    /// Optional captured stdout lines for testing.
    pub captured_output: Option<Vec<String>>,
    /// Active `console.time` timers.
    pub timers: FxHashMap<String, Instant>,
    /// Runtime start instant for `performance.now()`.
    pub start_time: Instant,

    /// Simple deterministic PRNG state for `Math.random()`.
    pub rng_state: u64,

    /// Allocation counters for GC scheduling.
    pub alloc_since_gc: usize,
    pub gc_threshold: usize,
    pub gc_collections: usize,
    /// Temporary runtime GC roots held across reentrant JS invocations.
    pub(crate) temp_roots: Vec<JsValue>,
    /// Active arrays currently being joined by `Array.prototype.join` (cycle guard).
    pub(crate) active_array_joins: Vec<ArrId>,
    /// Re-entrant call depth in `Error.prototype.toString` (host stack overflow guard).
    pub(crate) error_to_string_depth: u32,

    /// Innermost linked [`NativeRootFrame`], or null when no native frame is active.
    native_roots: *const NativeRootFrame,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

impl Heap {
    /// Creates a new heap initialized with shapes, well-known strings, prototypes,
    /// and standard ECMAScript built-ins.
    pub fn new() -> Self {
        let mut heap = Self::new_bare();
        crate::builtins::install_builtins(&mut heap);
        heap
    }

    fn new_bare() -> Self {
        let mut strings = Vec::with_capacity(256);
        let mut intern_map = FxHashMap::default();

        let mut intern = |s: &str| -> StrId {
            if let Some(&id) = intern_map.get(s) {
                return id;
            }
            let id = StrId(strings.len() as u32);
            strings.push(Some(JsString::new(s.to_owned(), true)));
            intern_map.insert(s.to_owned(), id);
            id
        };

        let well_known = WellKnownStrings {
            empty: intern(""),
            length: intern("length"),
            push: intern("push"),
            prototype: intern("prototype"),
            constructor: intern("constructor"),
            proto_key: intern("__proto__"),
            name: intern("name"),
            message: intern("message"),
            stack: intern("stack"),
            size: intern("size"),
            to_string: intern("toString"),
            value_of: intern("valueOf"),
            undefined: intern("undefined"),
            null: intern("null"),
            true_str: intern("true"),
            false_str: intern("false"),
            nan: intern("NaN"),
            infinity: intern("Infinity"),
            neg_infinity: intern("-Infinity"),
            object_tag: intern("[object Object]"),
            error: intern("Error"),
            type_error: intern("TypeError"),
            reference_error: intern("ReferenceError"),
            range_error: intern("RangeError"),
            syntax_error: intern("SyntaxError"),
        };

        let mut objects = Vec::with_capacity(256);
        let mut alloc_proto = |proto: Option<ObjId>| -> ObjId {
            let id = ObjId(objects.len() as u32);
            objects.push(Some(JsObject::new(proto)));
            id
        };

        let object_proto = alloc_proto(None);
        let array_proto = alloc_proto(Some(object_proto));
        let string_proto = alloc_proto(Some(object_proto));
        let number_proto = alloc_proto(Some(object_proto));
        let boolean_proto = alloc_proto(Some(object_proto));
        let bigint_proto = alloc_proto(Some(object_proto));
        let symbol_proto = alloc_proto(Some(object_proto));
        let function_proto = alloc_proto(Some(object_proto));
        let map_proto = alloc_proto(Some(object_proto));
        let set_proto = alloc_proto(Some(object_proto));
        let error_proto = alloc_proto(Some(object_proto));
        let iterator_proto = alloc_proto(Some(object_proto));
        let async_iterator_proto = alloc_proto(Some(object_proto));
        let generator_proto = alloc_proto(Some(iterator_proto));
        let async_generator_proto = alloc_proto(Some(async_iterator_proto));
        let promise_proto = alloc_proto(Some(object_proto));
        let regexp_proto = alloc_proto(Some(object_proto));
        let weak_map_proto = alloc_proto(Some(object_proto));
        let weak_set_proto = alloc_proto(Some(object_proto));
        let weak_ref_proto = alloc_proto(Some(object_proto));
        let finalization_registry_proto = alloc_proto(Some(object_proto));
        let array_buffer_proto = alloc_proto(Some(object_proto));
        let shared_array_buffer_proto = alloc_proto(Some(object_proto));
        let data_view_proto = alloc_proto(Some(object_proto));
        let typed_array_base_proto = alloc_proto(Some(object_proto));
        let typed_array_protos = [
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
            alloc_proto(Some(typed_array_base_proto)),
        ];
        let date_proto = alloc_proto(Some(object_proto));
        let global_obj = alloc_proto(Some(object_proto));

        let mut fast_objects = Vec::with_capacity(objects.capacity());
        for slot in &mut objects {
            let obj = slot.as_mut().expect("prototype slot");
            fast_objects.push(FastObjectView {
                slots: obj.slots_mut_ptr(),
                shape_id: obj.shape_id,
                flags: 0,
            });
        }

        let mut symbols = Vec::with_capacity(32);
        let mut alloc_wk_sym = |desc: &str| -> SymId {
            let desc_id = intern(desc);
            let id = SymId(symbols.len() as u32);
            symbols.push(JsSymbol {
                description: Some(desc_id),
            });
            id
        };
        let well_known_symbols = WellKnownSymbols {
            iterator: alloc_wk_sym("Symbol.iterator"),
            async_iterator: alloc_wk_sym("Symbol.asyncIterator"),
            to_string_tag: alloc_wk_sym("Symbol.toStringTag"),
            to_primitive: alloc_wk_sym("Symbol.toPrimitive"),
            has_instance: alloc_wk_sym("Symbol.hasInstance"),
            is_concat_spreadable: alloc_wk_sym("Symbol.isConcatSpreadable"),
            species: alloc_wk_sym("Symbol.species"),
            match_sym: alloc_wk_sym("Symbol.match"),
            match_all: alloc_wk_sym("Symbol.matchAll"),
            replace: alloc_wk_sym("Symbol.replace"),
            search: alloc_wk_sym("Symbol.search"),
            split: alloc_wk_sym("Symbol.split"),
            unscopables: alloc_wk_sym("Symbol.unscopables"),
            dispose: alloc_wk_sym("Symbol.dispose"),
            async_dispose: alloc_wk_sym("Symbol.asyncDispose"),
        };

        Self {
            shapes: ShapeTable::new(),
            strings,
            intern_map,
            free_strings: Vec::new(),
            objects,
            fast_objects,
            free_objects: Vec::new(),
            arrays: Vec::with_capacity(128),
            fast_arrays: Vec::with_capacity(128),
            free_arrays: Vec::new(),
            closures: Vec::with_capacity(128),
            free_closures: Vec::new(),
            upvalues: Vec::with_capacity(64),
            free_upvalues: Vec::new(),
            native_fns: Vec::with_capacity(128),
            maps: Vec::new(),
            free_maps: Vec::new(),
            sets: Vec::new(),
            free_sets: Vec::new(),
            errors: Vec::new(),
            free_errors: Vec::new(),
            symbols,
            symbol_registry: FxHashMap::default(),
            symbol_registry_rev: FxHashMap::default(),
            bigints: Vec::new(),
            free_bigints: Vec::new(),
            well_known,
            well_known_symbols,
            protos: BuiltinPrototypes {
                object_proto,
                array_proto,
                string_proto,
                number_proto,
                boolean_proto,
                bigint_proto,
                symbol_proto,
                function_proto,
                map_proto,
                set_proto,
                error_proto,
                iterator_proto,
                async_iterator_proto,
                generator_proto,
                async_generator_proto,
                promise_proto,
                regexp_proto,
                weak_map_proto,
                weak_set_proto,
                weak_ref_proto,
                finalization_registry_proto,
                array_buffer_proto,
                shared_array_buffer_proto,
                data_view_proto,
                typed_array_base_proto,
                typed_array_protos,
                date_proto,
            },
            object_ctor: None,
            global_obj,
            globals: FxHashMap::default(),
            globals_version: 1,
            proto_set_version: 1,
            array_methods: FxHashMap::default(),
            string_methods: FxHashMap::default(),
            number_methods: FxHashMap::default(),
            boolean_methods: FxHashMap::default(),
            bigint_methods: FxHashMap::default(),
            symbol_methods: FxHashMap::default(),
            map_methods: FxHashMap::default(),
            set_methods: FxHashMap::default(),
            function_methods: FxHashMap::default(),
            builtin_iter_fns: BuiltinIterFns::default(),
            next_private_brand: 1,
            microtasks: VecDeque::new(),
            atomic_waiters: Vec::new(),
            captured_output: None,
            timers: FxHashMap::default(),
            start_time: Instant::now(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
            alloc_since_gc: 0,
            gc_threshold: 100_000,
            gc_collections: 0,
            temp_roots: Vec::new(),
            active_array_joins: Vec::new(),
            error_to_string_depth: 0,
            native_roots: core::ptr::null(),
        }
    }

    /// Pushes a temporary GC root and returns the previous stack length.
    #[inline]
    pub fn push_gc_root(&mut self, val: JsValue) -> usize {
        let mark = self.temp_roots.len();
        self.temp_roots.push(val);
        mark
    }

    /// Pushes multiple temporary GC roots and returns the previous stack length.
    #[inline]
    pub fn push_gc_roots(&mut self, vals: &[JsValue]) -> usize {
        let mark = self.temp_roots.len();
        self.temp_roots.extend_from_slice(vals);
        mark
    }

    /// Restores the temporary GC root stack to `mark`.
    #[inline]
    pub fn truncate_gc_roots(&mut self, mark: usize) {
        self.temp_roots.truncate(mark);
    }

    /// Returns the address of the head of the native GC root frame list.
    ///
    /// Native code pushes and pops [`NativeRootFrame`]s through this address.
    /// A frame may stay linked only while its memory is live and its first
    /// `len` value slots hold valid `JsValue`s, because
    /// [`Heap::collect_garbage`] reads and marks every linked frame.
    pub fn native_roots_head(&mut self) -> *mut *const NativeRootFrame {
        &raw mut self.native_roots
    }

    /// Enables capturing `console.log` output into memory instead of stdout.
    pub fn enable_output_capture(&mut self) {
        self.captured_output = Some(Vec::new());
    }

    /// Returns captured console output lines if capture is enabled.
    pub fn captured_output(&self) -> &[String] {
        self.captured_output.as_deref().unwrap_or(&[])
    }

    /// Looks up an already-interned string without allocating.
    #[inline]
    pub(crate) fn lookup_intern(&self, s: &str) -> Option<StrId> {
        self.intern_map.get(s).copied()
    }

    /// Interns a string slice, returning a pinned `StrId` valid for the lifetime of the heap.
    #[inline]
    pub fn intern(&mut self, s: &str) -> StrId {
        if let Some(&id) = self.intern_map.get(s) {
            return id;
        }
        let id = self.alloc_string_raw(JsString::new(s.to_owned(), true));
        self.intern_map.insert(s.to_owned(), id);
        id
    }

    /// Ensures an existing `StrId` is interned, returning the canonical pinned `StrId`.
    #[inline]
    pub fn intern_str_id(&mut self, sid: StrId) -> StrId {
        let s = self.get_string(sid);
        if s.interned {
            return sid;
        }
        if let Some(&id) = self.intern_map.get(s.data.as_str()) {
            return id;
        }
        let key = s.data.clone();
        self.strings[sid.index()]
            .as_mut()
            .expect("valid StrId")
            .interned = true;
        self.intern_map.insert(key, sid);
        sid
    }

    /// Allocates a runtime string without interning so dynamic strings stay
    /// garbage-collectible and avoid `intern_map` probes and clones.
    #[inline]
    pub fn alloc_string(&mut self, s: String) -> StrId {
        if s.is_empty() {
            return self.well_known.empty;
        }
        self.alloc_string_raw(JsString::new(s, false))
    }

    /// Allocates a runtime string when ASCII status is already known.
    #[inline]
    pub fn alloc_string_with_ascii(&mut self, s: String, is_ascii: bool) -> StrId {
        if s.is_empty() {
            return self.well_known.empty;
        }
        self.alloc_string_raw(JsString {
            data: s,
            is_ascii,
            interned: false,
        })
    }

    /// Allocates a runtime string from a borrowed slice without interning so
    /// dynamic strings stay garbage-collectible and avoid `intern_map` probes.
    #[inline]
    pub fn alloc_str(&mut self, s: &str) -> StrId {
        if s.is_empty() {
            return self.well_known.empty;
        }
        self.alloc_string_raw(JsString::new(s.to_owned(), false))
    }

    /// Allocates a runtime string from a borrowed slice when ASCII status is already known.
    #[inline]
    pub fn alloc_str_with_ascii(&mut self, s: &str, is_ascii: bool) -> StrId {
        if s.is_empty() {
            return self.well_known.empty;
        }
        self.alloc_string_raw(JsString {
            data: s.to_owned(),
            is_ascii,
            interned: false,
        })
    }

    /// Splits a heap string by a single-byte ASCII delimiter without cloning the haystack.
    pub fn split_string_by_ascii_byte(
        &mut self,
        hay_id: StrId,
        delim: u8,
        limit: usize,
    ) -> Vec<JsValue> {
        debug_assert!(delim < 0x80);
        debug_assert!(limit > 0);
        if limit == 1 {
            let first = {
                let hay = self.get_string(hay_id);
                simd_str::find_byte(hay.data.as_bytes(), delim).map(|pos| (pos, hay.is_ascii))
            };
            return match first {
                None => vec![JsValue::from_str_id(hay_id)],
                Some((0, _)) => vec![JsValue::from_str_id(self.well_known.empty)],
                Some((pos, src_is_ascii)) => {
                    let hay_js_str = self.strings[hay_id.index()].take().expect("valid StrId");
                    let part = &hay_js_str.data[..pos];
                    let id = if src_is_ascii {
                        self.alloc_str_with_ascii(part, true)
                    } else {
                        self.alloc_str(part)
                    };
                    self.strings[hay_id.index()] = Some(hay_js_str);
                    vec![JsValue::from_str_id(id)]
                }
            };
        }

        let (initial_cap, reserve_strings) = {
            let hay = self.get_string(hay_id);
            let bytes = hay.data.as_bytes();
            if limit > 256 {
                let delim_count = simd_str::count_byte(bytes, delim);
                if delim_count == 0 {
                    return vec![JsValue::from_str_id(hay_id)];
                }
                let part_count = delim_count.saturating_add(1).min(limit);
                let reserve = if bytes.len() > part_count.saturating_mul(16) {
                    part_count.saturating_sub(self.free_strings.len())
                } else {
                    0
                };
                (part_count, reserve)
            } else {
                (limit.min(bytes.len() + 1), 0)
            }
        };
        if reserve_strings > 0 {
            self.strings.reserve(reserve_strings);
        }

        let hay_js_str = self.strings[hay_id.index()].take().expect("valid StrId");
        let src_is_ascii = hay_js_str.is_ascii;
        let hay = hay_js_str.data.as_str();
        let mut parts = Vec::with_capacity(initial_cap);
        let mut start = 0usize;
        let mut found_any = false;

        simd_str::for_each_byte(hay.as_bytes(), delim, |pos| {
            found_any = true;
            let part = &hay[start..pos];
            let id = if src_is_ascii {
                self.alloc_str_with_ascii(part, true)
            } else {
                self.alloc_str(part)
            };
            parts.push(JsValue::from_str_id(id));
            start = pos + 1;
            parts.len() < limit
        });

        if !found_any {
            self.strings[hay_id.index()] = Some(hay_js_str);
            parts.push(JsValue::from_str_id(hay_id));
            return parts;
        }

        if parts.len() < limit {
            let tail = &hay[start..];
            let id = if src_is_ascii {
                self.alloc_str_with_ascii(tail, true)
            } else {
                self.alloc_str(tail)
            };
            parts.push(JsValue::from_str_id(id));
        }

        self.strings[hay_id.index()] = Some(hay_js_str);
        parts
    }

    /// Splits a heap string into individual character strings without cloning the haystack.
    pub fn split_string_chars(&mut self, hay_id: StrId, limit: usize) -> Vec<JsValue> {
        debug_assert!(limit > 0);
        let hay_js_str = self.strings[hay_id.index()].take().expect("valid StrId");
        let hay = hay_js_str.data.as_str();
        if hay.is_empty() {
            self.strings[hay_id.index()] = Some(hay_js_str);
            return Vec::new();
        }
        let parts = if hay_js_str.is_ascii {
            let count = hay.len().min(limit);
            let mut parts = Vec::with_capacity(count);
            for i in 0..count {
                let id = self.alloc_str_with_ascii(&hay[i..i + 1], true);
                parts.push(JsValue::from_str_id(id));
            }
            parts
        } else {
            let mut parts = Vec::new();
            let mut buf = [0u8; 4];
            for ch in hay.chars().take(limit) {
                let s = ch.encode_utf8(&mut buf);
                let id = self.alloc_str_with_ascii(s, ch.is_ascii());
                parts.push(JsValue::from_str_id(id));
            }
            parts
        };
        self.strings[hay_id.index()] = Some(hay_js_str);
        parts
    }

    /// Splits a heap string by a non-empty string separator without cloning the haystack.
    pub fn split_string_by_str(&mut self, hay_id: StrId, sep: &str, limit: usize) -> Vec<JsValue> {
        debug_assert!(!sep.is_empty());
        debug_assert!(limit > 0);
        let hay_js_str = self.strings[hay_id.index()].take().expect("valid StrId");
        let src_is_ascii = hay_js_str.is_ascii;
        let hay = hay_js_str.data.as_str();
        let parts = hay
            .split(sep)
            .take(limit)
            .map(|part| {
                let id = if src_is_ascii {
                    self.alloc_str_with_ascii(part, true)
                } else {
                    self.alloc_str(part)
                };
                JsValue::from_str_id(id)
            })
            .collect();
        self.strings[hay_id.index()] = Some(hay_js_str);
        parts
    }

    #[inline]
    fn alloc_string_raw(&mut self, js_str: JsString) -> StrId {
        self.alloc_since_gc += 1;
        if let Some(slot) = self.free_strings.pop() {
            self.strings[slot as usize] = Some(js_str);
            StrId(slot)
        } else {
            let id = StrId(self.strings.len() as u32);
            self.strings.push(Some(js_str));
            id
        }
    }

    #[inline(always)]
    pub fn get_string(&self, id: StrId) -> &JsString {
        self.strings[id.index()].as_ref().expect("valid StrId")
    }

    #[inline(always)]
    pub fn get_str(&self, id: StrId) -> &str {
        self.get_string(id).as_str()
    }

    /// Fast string equality checking `StrId` identity before comparing bytes.
    #[inline]
    pub fn strings_eq(&self, a: StrId, b: StrId) -> bool {
        a == b || self.get_str(a) == self.get_str(b)
    }

    /// Allocates a new plain object inheriting from `Object.prototype`.
    #[inline]
    pub fn alloc_object(&mut self) -> ObjId {
        self.alloc_object_with_proto(Some(self.protos.object_proto))
    }

    /// Inserts a newly constructed `JsObject` into `self.objects` and initializes
    /// its `FastObjectView` after insertion so inline slot pointers point directly
    /// into `self.objects`. Refreshes all inline views if `self.objects` reallocates.
    #[inline]
    fn alloc_object_inner(&mut self, obj: JsObject) -> ObjId {
        self.alloc_since_gc += 1;
        let shape_id = obj.shape_id;
        if let Some(slot) = self.free_objects.pop() {
            let idx = slot as usize;
            let inserted = self.objects[idx].insert(obj);
            let slots = inserted.slots_mut_ptr();
            self.fast_objects[idx] = FastObjectView {
                slots,
                shape_id,
                flags: 0,
            };
            ObjId(slot)
        } else {
            self.alloc_object_push(obj)
        }
    }

    #[inline(never)]
    fn alloc_object_push(&mut self, obj: JsObject) -> ObjId {
        let shape_id = obj.shape_id;
        let old_cap = self.objects.capacity();
        let idx = self.objects.len();
        self.objects.push(Some(obj));
        let slots = self.objects[idx]
            .as_mut()
            .expect("just pushed object")
            .slots_mut_ptr();
        self.fast_objects.push(FastObjectView {
            slots,
            shape_id,
            flags: 0,
        });
        if self.objects.capacity() != old_cap {
            self.refresh_all_inline_object_views();
        }
        ObjId(idx as u32)
    }

    /// Re-points every live inline-slot object's `FastObjectView::slots` after
    /// `self.objects` reallocates its backing buffer.
    #[cold]
    #[inline(never)]
    fn refresh_all_inline_object_views(&mut self) {
        for (slot, view) in self.objects.iter_mut().zip(self.fast_objects.iter_mut()) {
            if let Some(obj) = slot
                && !obj.is_spilled()
            {
                view.slots = obj.inline_slots_mut_ptr();
            }
        }
    }

    /// Allocates a new object with an explicit prototype.
    #[inline]
    pub fn alloc_object_with_proto(&mut self, prototype: Option<ObjId>) -> ObjId {
        self.alloc_object_inner(JsObject::new(prototype))
    }

    /// Allocates a new object pre-sized for `cap` properties.
    #[inline]
    pub fn alloc_object_with_capacity(&mut self, cap: usize) -> ObjId {
        self.alloc_object_inner(JsObject::with_capacity(Some(self.protos.object_proto), cap))
    }

    /// Refreshes `fast_objects[id]` after any layout, shape, or descriptor change.
    #[inline(always)]
    pub fn sync_object_view(&mut self, id: ObjId) {
        let idx = id.index();
        self.fast_objects[idx] = match &mut self.objects[idx] {
            Some(obj) => FastObjectView {
                slots: obj.slots_mut_ptr(),
                shape_id: obj.shape_id,
                flags: u32::from(!obj.is_fast_shape()),
            },
            None => FastObjectView::default(),
        };
    }

    /// Directly refreshes `fast_objects[id]` for a verified fast-shape object.
    #[inline(always)]
    fn sync_fast_object_view(&mut self, id: ObjId, slots: *mut u64, shape_id: u32) {
        self.fast_objects[id.index()] = FastObjectView {
            slots,
            shape_id,
            flags: 0,
        };
    }

    /// Bumps [`Heap::proto_set_version`] (skipping `0`) to invalidate cached
    /// prototype-chain non-interception guards.
    #[inline]
    pub fn bump_proto_set_version(&mut self) {
        let next = self.proto_set_version.wrapping_add(1);
        self.proto_set_version = if next == 0 { 1 } else { next };
    }

    /// Updates `obj_id`'s `[[Prototype]]` link and invalidates prototype-set caches.
    #[inline]
    pub fn set_object_prototype(&mut self, obj_id: ObjId, proto: Option<ObjId>) {
        self.get_object_mut(obj_id).set_prototype(proto);
        self.bump_proto_set_version();
    }

    #[inline(always)]
    pub fn get_object(&self, id: ObjId) -> &JsObject {
        self.objects[id.index()].as_ref().expect("valid ObjId")
    }

    #[inline(always)]
    pub fn get_object_mut(&mut self, id: ObjId) -> &mut JsObject {
        self.objects[id.index()].as_mut().expect("valid ObjId")
    }

    /// Allocates a dense array from a `Vec<JsValue>`.
    #[inline]
    pub fn alloc_array(&mut self, elements: Vec<JsValue>) -> ArrId {
        self.alloc_since_gc += 1;
        let mut arr = JsArray::new(elements);
        let view = FastArrayView {
            data: arr.elements.as_mut_ptr() as *mut u64,
            len: arr.elements.len(),
        };
        if let Some(slot) = self.free_arrays.pop() {
            self.arrays[slot as usize] = Some(arr);
            self.fast_arrays[slot as usize] = view;
            ArrId(slot)
        } else {
            let id = ArrId(self.arrays.len() as u32);
            self.arrays.push(Some(arr));
            self.fast_arrays.push(view);
            id
        }
    }

    /// Refreshes `fast_arrays[id]` after any operation that may reallocate or
    /// change the length of the array's backing `Vec`.
    #[inline(always)]
    pub fn sync_array_view(&mut self, id: ArrId) {
        let idx = id.index();
        self.fast_arrays[idx] = match &mut self.arrays[idx] {
            Some(arr) if arr.extra_props.is_none() && !arr.frozen => FastArrayView {
                data: arr.elements.as_mut_ptr() as *mut u64,
                len: arr.elements.len(),
            },
            _ => FastArrayView::default(),
        };
    }

    /// Fast path for `Array.prototype.push(val)` on a non-frozen dense array.
    ///
    /// Returns the new array length if pushed, or `None` when the array is
    /// frozen so the caller can fall through to the standard `TypeError` path.
    #[inline(always)]
    pub fn array_push_one_fast(&mut self, id: ArrId, val: JsValue) -> Option<usize> {
        let idx = id.index();
        let arr = self.arrays[idx].as_mut().expect("valid ArrId");
        if arr.frozen || !arr.length_writable || arr.extra_props.is_some() {
            return None;
        }
        arr.elements.push(val);
        let len = arr.elements.len();
        self.fast_arrays[idx] = FastArrayView {
            data: arr.elements.as_mut_ptr() as *mut u64,
            len,
        };
        Some(len)
    }

    #[inline(always)]
    pub fn get_array(&self, id: ArrId) -> &JsArray {
        self.arrays[id.index()].as_ref().expect("valid ArrId")
    }

    #[inline(always)]
    pub fn get_array_mut(&mut self, id: ArrId) -> &mut JsArray {
        self.arrays[id.index()].as_mut().expect("valid ArrId")
    }

    /// Allocates a JS closure.
    #[inline]
    pub fn alloc_closure(&mut self, closure: JsClosure) -> FuncId {
        self.alloc_since_gc += 1;
        if let Some(slot) = self.free_closures.pop() {
            self.closures[slot as usize] = Some(closure);
            FuncId(slot)
        } else {
            let id = FuncId(self.closures.len() as u32);
            self.closures.push(Some(closure));
            id
        }
    }

    #[inline(always)]
    pub fn get_closure(&self, id: FuncId) -> &JsClosure {
        self.closures[id.index()].as_ref().expect("valid FuncId")
    }

    #[inline(always)]
    pub fn get_closure_mut(&mut self, id: FuncId) -> &mut JsClosure {
        self.closures[id.index()].as_mut().expect("valid FuncId")
    }

    /// Allocates a mutable upvalue cell.
    #[inline]
    pub fn alloc_upvalue(&mut self, value: JsValue) -> UpvalueId {
        self.alloc_since_gc += 1;
        let cell = UpvalueCell { value };
        if let Some(slot) = self.free_upvalues.pop() {
            self.upvalues[slot as usize] = Some(cell);
            UpvalueId(slot)
        } else {
            let id = UpvalueId(self.upvalues.len() as u32);
            self.upvalues.push(Some(cell));
            id
        }
    }

    #[inline(always)]
    pub fn get_upvalue(&self, id: UpvalueId) -> JsValue {
        self.upvalues[id.index()]
            .as_ref()
            .expect("valid UpvalueId")
            .value
    }

    #[inline(always)]
    pub fn set_upvalue(&mut self, id: UpvalueId, value: JsValue) {
        self.upvalues[id.index()]
            .as_mut()
            .expect("valid UpvalueId")
            .value = value;
    }

    /// Registers a native host function and returns its handle.
    pub fn register_native_fn(&mut self, name: &str, arity: u16, func: NativeFn) -> NativeFnId {
        let name_id = self.intern(name);
        let id = NativeFnId(self.native_fns.len() as u32);
        self.native_fns.push(NativeFnEntry {
            name: name_id,
            func,
            arity,
            extra_props: None,
        });
        id
    }

    #[inline(always)]
    pub fn native_fn(&self, id: NativeFnId) -> NativeFnEntry {
        self.native_fns[id.index()]
    }

    #[inline(always)]
    pub fn native_fn_mut(&mut self, id: NativeFnId) -> &mut NativeFnEntry {
        &mut self.native_fns[id.index()]
    }

    /// Allocates an empty `Map`.
    pub fn alloc_map(&mut self) -> MapId {
        self.alloc_since_gc += 1;
        if let Some(slot) = self.free_maps.pop() {
            self.maps[slot as usize] = Some(JsMap::default());
            MapId(slot)
        } else {
            let id = MapId(self.maps.len() as u32);
            self.maps.push(Some(JsMap::default()));
            id
        }
    }

    #[inline(always)]
    pub fn get_map(&self, id: MapId) -> &JsMap {
        self.maps[id.index()].as_ref().expect("valid MapId")
    }

    #[inline(always)]
    pub fn get_map_mut(&mut self, id: MapId) -> &mut JsMap {
        self.maps[id.index()].as_mut().expect("valid MapId")
    }

    /// Allocates an empty `Set`.
    pub fn alloc_set(&mut self) -> SetId {
        self.alloc_since_gc += 1;
        if let Some(slot) = self.free_sets.pop() {
            self.sets[slot as usize] = Some(JsSet::default());
            SetId(slot)
        } else {
            let id = SetId(self.sets.len() as u32);
            self.sets.push(Some(JsSet::default()));
            id
        }
    }

    #[inline(always)]
    pub fn get_set(&self, id: SetId) -> &JsSet {
        self.sets[id.index()].as_ref().expect("valid SetId")
    }

    #[inline(always)]
    pub fn get_set_mut(&mut self, id: SetId) -> &mut JsSet {
        self.sets[id.index()].as_mut().expect("valid SetId")
    }

    /// Allocates a JavaScript `Error` object.
    pub fn alloc_error(&mut self, name: StrId, message: StrId) -> ErrId {
        self.alloc_since_gc += 1;
        let err = JsErrorObj {
            name,
            message,
            stack: Vec::new(),
            extra_props: None,
        };
        if let Some(slot) = self.free_errors.pop() {
            self.errors[slot as usize] = Some(err);
            ErrId(slot)
        } else {
            let id = ErrId(self.errors.len() as u32);
            self.errors.push(Some(err));
            id
        }
    }

    #[inline(always)]
    pub fn get_error(&self, id: ErrId) -> &JsErrorObj {
        self.errors[id.index()].as_ref().expect("valid ErrId")
    }

    #[inline(always)]
    pub fn get_error_mut(&mut self, id: ErrId) -> &mut JsErrorObj {
        self.errors[id.index()].as_mut().expect("valid ErrId")
    }

    /// Allocates a `SuppressedError` object with `.error`, `.suppressed`, `.name`, and `.message`.
    pub fn alloc_suppressed_error(
        &mut self,
        error: JsValue,
        suppressed: JsValue,
        message: Option<String>,
    ) -> JsValue {
        let msg = message.unwrap_or_else(|| "An error was suppressed during disposal".to_owned());
        let obj = self.alloc_object_with_proto(Some(self.protos.error_proto));
        self.get_object_mut(obj).is_error = true;
        let k_name = self.well_known.name;
        let k_msg = self.well_known.message;
        let k_err = self.intern("error");
        let k_sup = self.intern("suppressed");
        let name_val = JsValue::from_str_id(self.intern("SuppressedError"));
        let msg_val = JsValue::from_str_id(self.alloc_string(msg));
        self.set_object_prop(obj, k_name, name_val);
        self.set_object_prop(obj, k_msg, msg_val);
        self.set_object_prop(obj, k_err, error);
        self.set_object_prop(obj, k_sup, suppressed);
        JsValue::from_obj_id(obj)
    }

    /// Allocates a unique `Symbol`.
    pub fn alloc_symbol(&mut self, description: Option<StrId>) -> SymId {
        let id = SymId(self.symbols.len() as u32);
        self.symbols.push(JsSymbol { description });
        id
    }

    #[inline(always)]
    pub fn get_symbol(&self, id: SymId) -> &JsSymbol {
        &self.symbols[id.index()]
    }

    /// Looks up or creates a symbol in the global symbol registry (`Symbol.for`).
    pub fn symbol_for(&mut self, key: &str) -> SymId {
        if let Some(&id) = self.symbol_registry.get(key) {
            return id;
        }
        let desc = self.intern(key);
        let id = self.alloc_symbol(Some(desc));
        self.symbol_registry.insert(key.to_owned(), id);
        self.symbol_registry_rev.insert(id, key.to_owned());
        id
    }

    /// Returns the global registry key for `sym`, if registered via `Symbol.for`.
    pub fn symbol_key_for(&self, sym: SymId) -> Option<&str> {
        self.symbol_registry_rev.get(&sym).map(String::as_str)
    }

    /// Allocates a heap `BigInt`.
    #[inline]
    pub fn alloc_bigint(&mut self, val: BigInt) -> BigIntId {
        self.alloc_since_gc += 1;
        if let Some(slot) = self.free_bigints.pop() {
            self.bigints[slot as usize] = Some(val);
            BigIntId(slot)
        } else {
            let id = BigIntId(self.bigints.len() as u32);
            self.bigints.push(Some(val));
            id
        }
    }

    #[inline(always)]
    pub fn get_bigint(&self, id: BigIntId) -> &BigInt {
        self.bigints[id.index()].as_ref().expect("valid BigIntId")
    }

    #[inline]
    pub fn bigints_eq(&self, a: BigIntId, b: BigIntId) -> bool {
        a == b || self.get_bigint(a) == self.get_bigint(b)
    }

    /// Defines a global binding both in the fast global map and on `globalThis`.
    pub fn set_global(&mut self, name: &str, value: JsValue) {
        let key = self.intern(name);
        self.globals.insert(key, value);
        self.globals_version = self.globals_version.wrapping_add(1);
        self.set_object_prop(self.global_obj, key, value);
    }

    /// Sets a global binding by interned key.
    #[inline]
    pub fn set_global_by_id(&mut self, key: StrId, value: JsValue) {
        self.globals.insert(key, value);
        self.globals_version = self.globals_version.wrapping_add(1);
    }

    /// Gets a global binding by interned key.
    #[inline]
    pub fn get_global(&self, key: StrId) -> Option<JsValue> {
        self.globals.get(&key).copied()
    }

    /// Converts a `JsValue` into a `SameValueZero` collection key for `Map`/`Set`.
    pub fn to_collection_key(&self, val: JsValue) -> CollectionKey {
        if let Some(sid) = val.as_str_id() {
            return CollectionKey::Str(self.get_str(sid).to_owned());
        }
        if let Some(bid) = val.as_bigint_id() {
            return CollectionKey::BigInt(self.get_bigint(bid).clone());
        }
        if let Some(n) = val.as_number() {
            if n == 0.0 {
                return CollectionKey::Raw(JsValue::ZERO.raw_bits());
            }
            if n.is_nan() {
                return CollectionKey::Raw(JsValue::NAN.raw_bits());
            }
            return CollectionKey::Raw(JsValue::from_number(n).raw_bits());
        }
        CollectionKey::Raw(val.raw_bits())
    }

    /// Fast inline-cache hit path for plain objects without descriptors/accessors.
    #[inline(always)]
    pub fn get_object_prop_ic_fast(&self, obj_id: ObjId, ic: &ShapeIc) -> Option<JsValue> {
        let obj = self.get_object(obj_id);
        if obj.shape_id == ic.shape_id && obj.is_fast_shape() {
            Some(obj.get_slot(ic.slot as usize))
        } else {
            None
        }
    }

    /// Fast inline-cache hit path for mutating an existing own data property on a plain object.
    #[inline(always)]
    pub fn set_object_prop_ic_fast(&mut self, obj_id: ObjId, value: JsValue, ic: &ShapeIc) -> bool {
        let obj = self.get_object_mut(obj_id);
        if obj.shape_id == ic.shape_id && obj.is_fast_shape() {
            obj.set_slot(ic.slot as usize, value);
            true
        } else {
            false
        }
    }

    /// Reads an own property from `obj_id` using a monomorphic inline cache.
    #[inline(always)]
    pub fn get_object_prop_ic(&self, obj_id: ObjId, key: StrId, ic: &mut ShapeIc) -> JsValue {
        let obj = self.get_object(obj_id);
        if obj.shape_id == ic.shape_id && obj.is_fast_shape() {
            return obj.get_slot(ic.slot as usize);
        }
        self.get_object_prop_slow(obj_id, key, Some(ic))
    }

    /// Reads a property from `obj_id` (walking the prototype chain if absent).
    #[inline]
    pub fn get_object_prop(&self, obj_id: ObjId, key: StrId) -> JsValue {
        self.get_object_prop_slow(obj_id, key, None)
    }

    fn get_object_prop_slow(&self, obj_id: ObjId, key: StrId, ic: Option<&mut ShapeIc>) -> JsValue {
        let mut cur = Some(obj_id);
        let mut is_own = true;
        while let Some(oid) = cur {
            let obj = self.get_object(oid);
            if let Some(dict) = obj.dict() {
                if let Some(&val) = dict.get(&key) {
                    return val;
                }
            } else if let Some(slot) = self.shapes.lookup_slot(obj.shape_id, key) {
                if is_own
                    && obj.is_fast_shape()
                    && let Some(cache) = ic
                {
                    cache.shape_id = obj.shape_id;
                    cache.slot = slot;
                }
                return obj.get_slot(slot as usize);
            }
            if matches!(obj.exotic(), Some(ExoticObject::ModuleNamespace(_)))
                && let Some(val) = self.resolve_module_ns_forwarded_prop(oid, key)
            {
                return val;
            }
            cur = obj.prototype();
            is_own = false;
        }
        JsValue::UNDEFINED
    }

    /// Reads an own or inherited symbol-keyed data property from `obj_id`.
    pub fn get_object_symbol_prop(&self, obj_id: ObjId, sym: SymId) -> JsValue {
        let mut cur = Some(obj_id);
        while let Some(oid) = cur {
            let obj = self.get_object(oid);
            if let Some(sym_props) = obj.rare().and_then(|r| r.symbol_props.as_ref())
                && let Some(&val) = sym_props.get(&sym)
            {
                return val;
            }
            cur = obj.prototype();
        }
        JsValue::UNDEFINED
    }

    /// Returns `true` if `obj_id` has an own symbol property `sym`.
    pub fn has_own_object_symbol_prop(&self, obj_id: ObjId, sym: SymId) -> bool {
        self.get_object(obj_id)
            .rare()
            .and_then(|r| r.symbol_props.as_ref())
            .is_some_and(|m| m.contains_key(&sym))
    }

    /// Returns `true` if `obj_id` or its prototype chain has symbol property `sym`.
    pub fn has_object_symbol_prop(&self, obj_id: ObjId, sym: SymId) -> bool {
        let mut cur = Some(obj_id);
        while let Some(oid) = cur {
            if self.has_own_object_symbol_prop(oid, sym) {
                return true;
            }
            cur = self.get_object(oid).prototype();
        }
        false
    }

    /// Sets an own symbol property on `obj_id`, respecting extensibility and writability.
    pub fn set_object_symbol_prop(&mut self, obj_id: ObjId, sym: SymId, value: JsValue) -> bool {
        let pkey = PropKey::Sym(sym);
        let obj = self.get_object(obj_id);
        if obj.is_frozen() {
            return false;
        }
        let exists = obj
            .rare()
            .and_then(|r| r.symbol_props.as_ref())
            .is_some_and(|m| m.contains_key(&sym));
        if !exists && (!obj.is_extensible() || obj.is_sealed()) {
            return false;
        }
        if let Some(attrs) = obj.attrs().and_then(|a| a.get(&pkey)) {
            match attrs.kind {
                PropKind::Data { writable: false } => return false,
                PropKind::Accessor { .. } => return false,
                PropKind::Data { writable: true } => {}
            }
        }
        let rare = self.get_object_mut(obj_id).rare_mut();
        let inserted = rare
            .symbol_props
            .get_or_insert_with(FxHashMap::default)
            .insert(sym, value)
            .is_none();
        if inserted {
            rare.symbol_order.get_or_insert_with(Vec::new).push(sym);
        }
        true
    }

    /// Deletes an own symbol property on `obj_id`, respecting configurability.
    pub fn delete_object_symbol_prop(&mut self, obj_id: ObjId, sym: SymId) -> bool {
        let pkey = PropKey::Sym(sym);
        let obj = self.get_object(obj_id);
        if !self.has_own_object_symbol_prop(obj_id, sym) {
            return true;
        }
        if obj.is_frozen() || obj.is_sealed() {
            return false;
        }
        if let Some(attrs) = obj.attrs().and_then(|a| a.get(&pkey))
            && !attrs.configurable
        {
            return false;
        }
        if let Some(rare) = self.get_object_mut(obj_id).rare.as_deref_mut() {
            if let Some(map) = &mut rare.symbol_props {
                map.remove(&sym);
            }
            if let Some(order) = &mut rare.symbol_order {
                order.retain(|&s| s != sym);
            }
            if let Some(attrs) = &mut rare.attrs {
                attrs.remove(&pkey);
            }
        }
        true
    }

    /// Returns own symbol keys of `obj_id` in insertion order.
    pub fn object_own_symbols(&self, obj_id: ObjId) -> Vec<SymId> {
        self.get_object(obj_id)
            .rare()
            .and_then(|r| r.symbol_order.as_ref())
            .cloned()
            .unwrap_or_default()
    }

    /// Returns property attributes for an own property on `obj_id`, if present.
    pub fn get_own_prop_attrs(&self, obj_id: ObjId, key: PropKey) -> Option<PropAttrs> {
        let has = match key {
            PropKey::Str(s) => self.has_own_object_prop(obj_id, s),
            PropKey::Sym(s) => self.has_own_object_symbol_prop(obj_id, s),
        };
        if !has {
            return None;
        }
        let obj = self.get_object(obj_id);
        let mut attrs = obj
            .attrs()
            .and_then(|m| m.get(&key).copied())
            .unwrap_or_default();
        if obj.is_frozen() {
            attrs.configurable = false;
            if let PropKind::Data { ref mut writable } = attrs.kind {
                *writable = false;
            }
        } else if obj.is_sealed() {
            attrs.configurable = false;
        }
        Some(attrs)
    }

    /// Looks up a property descriptor along the prototype chain, returning
    /// `(owner_obj, attrs, raw_data_value)` if found.
    pub fn lookup_prop_in_chain(
        &self,
        obj_id: ObjId,
        key: PropKey,
    ) -> Option<(ObjId, PropAttrs, JsValue)> {
        let mut cur = Some(obj_id);
        while let Some(oid) = cur {
            let obj = self.get_object(oid);
            let found_val = match key {
                PropKey::Str(s) => {
                    if let Some(dict) = obj.dict() {
                        dict.get(&s).copied()
                    } else {
                        self.shapes
                            .lookup_slot(obj.shape_id, s)
                            .map(|slot| obj.get_slot(slot as usize))
                    }
                }
                PropKey::Sym(s) => obj
                    .rare()
                    .and_then(|r| r.symbol_props.as_ref())
                    .and_then(|m| m.get(&s).copied()),
            };
            if let Some(val) = found_val {
                let mut attrs = obj
                    .attrs()
                    .and_then(|m| m.get(&key).copied())
                    .unwrap_or_default();
                if obj.is_frozen() {
                    attrs.configurable = false;
                    if let PropKind::Data { ref mut writable } = attrs.kind {
                        *writable = false;
                    }
                } else if obj.is_sealed() {
                    attrs.configurable = false;
                }
                return Some((oid, attrs, val));
            }
            cur = obj.prototype();
        }
        None
    }

    /// Writes a raw own data slot on `obj_id` bypassing writability/extensibility
    /// checks (used internally by `Object.defineProperty` and object initialization).
    pub fn force_set_own_raw_value(&mut self, obj_id: ObjId, key: PropKey, value: JsValue) {
        match key {
            PropKey::Str(s) => {
                let obj = self.get_object(obj_id);
                let shape_id = obj.shape_id;
                let has_dict = obj.has_dict();
                if has_dict {
                    let rare = self.get_object_mut(obj_id).rare_mut();
                    let inserted = rare.dict.as_mut().unwrap().insert(s, value).is_none();
                    if inserted && let Some(order) = &mut rare.dict_order {
                        order.push(s);
                    }
                } else if let Some(slot) = self.shapes.lookup_slot(shape_id, s) {
                    self.get_object_mut(obj_id).set_slot(slot as usize, value);
                } else if let Some((new_shape, _)) = self.shapes.transition(shape_id, s) {
                    let obj = self.get_object_mut(obj_id);
                    obj.shape_id = new_shape;
                    obj.push_slot(value);
                    self.sync_object_view(obj_id);
                } else {
                    self.convert_object_to_dict(obj_id);
                    let rare = self.get_object_mut(obj_id).rare_mut();
                    rare.dict.as_mut().unwrap().insert(s, value);
                    rare.dict_order.as_mut().unwrap().push(s);
                }
            }
            PropKey::Sym(sym) => {
                let rare = self.get_object_mut(obj_id).rare_mut();
                let inserted = rare
                    .symbol_props
                    .get_or_insert_with(FxHashMap::default)
                    .insert(sym, value)
                    .is_none();
                if inserted {
                    rare.symbol_order.get_or_insert_with(Vec::new).push(sym);
                }
            }
        }
    }

    /// Defines or updates a getter or setter accessor on `obj_id` (used for
    /// object literal `{ get k() {}, set k(v) {} }` and class accessors).
    pub fn object_define_accessor(
        &mut self,
        obj_id: ObjId,
        key: PropKey,
        func: JsValue,
        is_setter: bool,
    ) {
        let existing = self
            .get_object(obj_id)
            .attrs()
            .and_then(|m| m.get(&key).copied());
        let (mut get, mut set) = match existing {
            Some(PropAttrs {
                kind: PropKind::Accessor { get, set },
                ..
            }) => (get, set),
            _ => (JsValue::UNDEFINED, JsValue::UNDEFINED),
        };
        if is_setter {
            set = func;
        } else {
            get = func;
        }
        self.force_set_own_raw_value(obj_id, key, JsValue::UNDEFINED);
        let new_attrs = PropAttrs {
            kind: PropKind::Accessor { get, set },
            enumerable: true,
            configurable: true,
        };
        self.get_object_mut(obj_id)
            .attrs_mut()
            .insert(key, new_attrs);
        self.sync_object_view(obj_id);
        self.bump_proto_set_version();
    }

    /// Updates or transitions a fast-shape object's own data property in place.
    ///
    /// Caller must ensure `self.get_object(oid).is_fast_shape()` is `true`.
    /// Never allocates a `JsObject`/`JsArray`, never grows slab vectors, and never throws.
    #[inline]
    pub fn define_fast_shape_prop(&mut self, oid: ObjId, key: StrId, value: JsValue) {
        let idx = oid.index();
        let shape_id = self.objects[idx].as_ref().expect("valid ObjId").shape_id;
        // Outgoing transitions and existing shape keys are disjoint, so a cached
        // transition hit skips `lookup_slot` on the hot object-literal / class-field
        // construction path.
        if let Some(new_shape) = self.shapes.lookup_transition(shape_id, key) {
            let obj = self.objects[idx].as_mut().expect("valid ObjId");
            debug_assert!(obj.is_fast_shape());
            obj.shape_id = new_shape;
            let slots_ptr = obj.push_slot(value);
            self.sync_fast_object_view(oid, slots_ptr, new_shape);
            return;
        }
        if let Some(slot) = self.shapes.lookup_slot(shape_id, key) {
            self.objects[idx]
                .as_mut()
                .expect("valid ObjId")
                .set_slot(slot as usize, value);
        } else {
            self.set_fast_shape_new_prop(oid, shape_id, key, value, None);
        }
    }

    /// Defines an own writable, enumerable, configurable data property for a
    /// string key (`CreateDataPropertyOrThrow`), bypassing inherited setters
    /// and replacing any existing configurable own accessor.
    #[inline]
    pub fn create_data_property_str(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: StrId,
        value: JsValue,
    ) -> crate::error::JsResult<()> {
        if let Some(oid) = target.as_obj_id()
            && self.get_object(oid).is_fast_shape()
        {
            self.define_fast_shape_prop(oid, key, value);
            return Ok(());
        }
        self.create_data_property(invoker, target, PropKey::Str(key), value)
    }

    /// Defines an own writable, enumerable, configurable data property
    /// (`CreateDataPropertyOrThrow`), bypassing inherited setters and replacing
    /// any existing configurable own accessor.
    pub fn create_data_property(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        key: PropKey,
        value: JsValue,
    ) -> crate::error::JsResult<()> {
        if let Some(oid) = target.as_obj_id() {
            if self.get_object(oid).is_fast_shape() {
                self.force_set_own_raw_value(oid, key, value);
                return Ok(());
            }
            if self.is_proxy_obj(oid) {
                let desc = self.alloc_object();
                let k_val = self.intern("value");
                let k_writ = self.intern("writable");
                let k_enum = self.intern("enumerable");
                let k_conf = self.intern("configurable");
                self.set_object_prop(desc, k_val, value);
                self.set_object_prop(desc, k_writ, JsValue::TRUE);
                self.set_object_prop(desc, k_enum, JsValue::TRUE);
                self.set_object_prop(desc, k_conf, JsValue::TRUE);
                if !self.proxy_define_property(invoker, oid, key, JsValue::from_obj_id(desc))? {
                    return Err(crate::error::JsError::type_error(
                        "'defineProperty' on proxy: trap returned falsish",
                    ));
                }
                return Ok(());
            }
            if matches!(
                self.get_object(oid).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            ) && let PropKey::Str(s) = key
                && let Some(num_idx) = canonical_numeric_index_string(self.get_str(s))
            {
                let len = self.typed_array_len(oid);
                if num_idx.is_finite()
                    && num_idx.fract() == 0.0
                    && !(num_idx == 0.0 && num_idx.is_sign_negative())
                    && num_idx >= 0.0
                    && num_idx < len as f64
                {
                    let idx = num_idx as usize;
                    if idx < len {
                        return self.typed_array_set_elem(invoker, oid, idx, value);
                    }
                }
                return Err(crate::error::JsError::type_error(
                    "Cannot define property on TypedArray: invalid index",
                ));
            }
            return self.object_define_own_property(
                oid,
                key,
                Some(value),
                Some(true),
                None,
                None,
                Some(true),
                Some(true),
            );
        }
        if let Some(fid) = target.as_func_id() {
            let extra = match self.get_closure(fid).extra_props {
                Some(e) => e,
                None => {
                    let id = self.alloc_object();
                    self.get_closure_mut(fid).extra_props = Some(id);
                    id
                }
            };
            return self.create_data_property(invoker, JsValue::from_obj_id(extra), key, value);
        }
        if let Some(aid) = target.as_arr_id() {
            if self.get_array(aid).frozen {
                return Err(crate::error::JsError::type_error(
                    "Cannot define property on frozen array",
                ));
            }
            if let PropKey::Str(s) = key
                && let Ok(idx) = self.get_str(s).parse::<usize>()
            {
                let elems = &mut self.get_array_mut(aid).elements;
                if idx >= elems.len() {
                    elems.resize(idx + 1, JsValue::UNDEFINED);
                }
                elems[idx] = value;
                self.sync_array_view(aid);
                return Ok(());
            }
            let extra = match self.get_array(aid).extra_props {
                Some(e) => e,
                None => {
                    let id = self.alloc_object();
                    self.get_array_mut(aid).extra_props = Some(id);
                    id
                }
            };
            return self.create_data_property(invoker, JsValue::from_obj_id(extra), key, value);
        }
        if let Some(mid) = target.as_map_id() {
            let extra = match self.get_map(mid).extra_props {
                Some(e) => e,
                None => {
                    let id = self.alloc_object();
                    self.get_map_mut(mid).extra_props = Some(id);
                    id
                }
            };
            return self.create_data_property(invoker, JsValue::from_obj_id(extra), key, value);
        }
        if let Some(sid) = target.as_set_id() {
            let extra = match self.get_set(sid).extra_props {
                Some(e) => e,
                None => {
                    let id = self.alloc_object();
                    self.get_set_mut(sid).extra_props = Some(id);
                    id
                }
            };
            return self.create_data_property(invoker, JsValue::from_obj_id(extra), key, value);
        }
        if let Some(eid) = target.as_err_id() {
            let extra = match self.get_error(eid).extra_props {
                Some(e) => e,
                None => {
                    let id = self.alloc_object();
                    self.get_error_mut(eid).extra_props = Some(id);
                    id
                }
            };
            return self.create_data_property(invoker, JsValue::from_obj_id(extra), key, value);
        }
        if let Some(nid) = target.as_native_fn_id() {
            let extra = match self.native_fn(nid).extra_props {
                Some(e) => e,
                None => {
                    let id = self.alloc_object();
                    self.native_fn_mut(nid).extra_props = Some(id);
                    id
                }
            };
            return self.create_data_property(invoker, JsValue::from_obj_id(extra), key, value);
        }
        Err(crate::error::JsError::type_error(
            "Cannot define property on non-object",
        ))
    }

    /// Defines an own property with explicit attributes per `OrdinaryDefineOwnProperty`.
    #[allow(clippy::too_many_arguments)]
    pub fn object_define_own_property(
        &mut self,
        obj_id: ObjId,
        key: PropKey,
        value: Option<JsValue>,
        writable: Option<bool>,
        get: Option<JsValue>,
        set: Option<JsValue>,
        enumerable: Option<bool>,
        configurable: Option<bool>,
    ) -> crate::error::JsResult<()> {
        let is_accessor_desc = get.is_some() || set.is_some();
        let is_data_desc = value.is_some() || writable.is_some();
        if is_accessor_desc && is_data_desc {
            return Err(crate::error::JsError::type_error(
                "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
            ));
        }

        if let PropKey::Str(sid) = key
            && matches!(
                self.get_object(obj_id).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            )
            && crate::binary::canonical_numeric_index_string(self.get_str(sid)).is_some()
        {
            return Err(crate::error::JsError::type_error(
                "Cannot define TypedArray element property",
            ));
        }

        let current = self.get_own_prop_attrs(obj_id, key);
        if let Some(cur) = current {
            if !cur.configurable {
                if configurable == Some(true) {
                    return Err(crate::error::JsError::type_error(
                        "Cannot redefine non-configurable property",
                    ));
                }
                if let Some(e) = enumerable
                    && e != cur.enumerable
                {
                    return Err(crate::error::JsError::type_error(
                        "Cannot redefine non-configurable property",
                    ));
                }
                match cur.kind {
                    PropKind::Data { writable: cur_w } => {
                        if is_accessor_desc {
                            return Err(crate::error::JsError::type_error(
                                "Cannot redefine non-configurable property",
                            ));
                        }
                        if !cur_w {
                            if writable == Some(true) {
                                return Err(crate::error::JsError::type_error(
                                    "Cannot redefine non-configurable property",
                                ));
                            }
                            if let Some(new_v) = value {
                                let cur_v = self
                                    .get_own_raw_value(obj_id, key)
                                    .unwrap_or(JsValue::UNDEFINED);
                                if !self.same_value(cur_v, new_v) {
                                    return Err(crate::error::JsError::type_error(
                                        "Cannot redefine non-configurable property",
                                    ));
                                }
                            }
                        }
                    }
                    PropKind::Accessor {
                        get: cur_g,
                        set: cur_s,
                    } => {
                        if is_data_desc {
                            return Err(crate::error::JsError::type_error(
                                "Cannot redefine non-configurable property",
                            ));
                        }
                        if let Some(new_g) = get
                            && !self.same_value(cur_g, new_g)
                        {
                            return Err(crate::error::JsError::type_error(
                                "Cannot redefine non-configurable property",
                            ));
                        }
                        if let Some(new_s) = set
                            && !self.same_value(cur_s, new_s)
                        {
                            return Err(crate::error::JsError::type_error(
                                "Cannot redefine non-configurable property",
                            ));
                        }
                    }
                }
            }

            let new_kind = if is_accessor_desc {
                let (prev_g, prev_s) = match cur.kind {
                    PropKind::Accessor { get, set } => (get, set),
                    PropKind::Data { .. } => (JsValue::UNDEFINED, JsValue::UNDEFINED),
                };
                self.force_set_own_raw_value(obj_id, key, JsValue::UNDEFINED);
                PropKind::Accessor {
                    get: get.unwrap_or(prev_g),
                    set: set.unwrap_or(prev_s),
                }
            } else if is_data_desc {
                let prev_w = match cur.kind {
                    PropKind::Data { writable } => writable,
                    PropKind::Accessor { .. } => false,
                };
                if let Some(v) = value {
                    self.force_set_own_raw_value(obj_id, key, v);
                } else if matches!(cur.kind, PropKind::Accessor { .. }) {
                    self.force_set_own_raw_value(obj_id, key, JsValue::UNDEFINED);
                }
                PropKind::Data {
                    writable: writable.unwrap_or(prev_w),
                }
            } else {
                cur.kind
            };

            let new_attrs = PropAttrs {
                kind: new_kind,
                enumerable: enumerable.unwrap_or(cur.enumerable),
                configurable: configurable.unwrap_or(cur.configurable),
            };
            self.get_object_mut(obj_id)
                .attrs_mut()
                .insert(key, new_attrs);
            self.sync_object_view(obj_id);
            self.bump_proto_set_version();
            return Ok(());
        }

        // New property: object must be extensible.
        let obj = self.get_object(obj_id);
        if !obj.is_extensible() || obj.is_sealed() || obj.is_frozen() {
            return Err(crate::error::JsError::type_error(
                "Cannot define property on non-extensible object",
            ));
        }

        let new_kind = if is_accessor_desc {
            self.force_set_own_raw_value(obj_id, key, JsValue::UNDEFINED);
            PropKind::Accessor {
                get: get.unwrap_or(JsValue::UNDEFINED),
                set: set.unwrap_or(JsValue::UNDEFINED),
            }
        } else {
            self.force_set_own_raw_value(obj_id, key, value.unwrap_or(JsValue::UNDEFINED));
            PropKind::Data {
                writable: writable.unwrap_or(false),
            }
        };
        let new_attrs = PropAttrs {
            kind: new_kind,
            enumerable: enumerable.unwrap_or(false),
            configurable: configurable.unwrap_or(false),
        };
        let is_default = new_attrs == PropAttrs::default();
        if !is_default || self.get_object(obj_id).has_attrs() {
            self.get_object_mut(obj_id)
                .attrs_mut()
                .insert(key, new_attrs);
            self.sync_object_view(obj_id);
            self.bump_proto_set_version();
        }
        Ok(())
    }

    /// Defines an own property with `TypedArray` exotic integer-index semantics
    /// per ECMA-262 10.4.5.3 `[[DefineOwnProperty]]`, falling back to
    /// [`Self::object_define_own_property`] for non-numeric keys or ordinary objects.
    ///
    /// Returns `Ok(true)` if the property was defined, `Ok(false)` if rejected by
    /// exotic or ordinary invariants, or `Err` if descriptor validation or element
    /// value coercion throws.
    #[allow(clippy::too_many_arguments)]
    pub fn object_define_own_property_invoker(
        &mut self,
        invoker: &mut dyn JsInvoker,
        obj_id: ObjId,
        key: PropKey,
        value: Option<JsValue>,
        writable: Option<bool>,
        get: Option<JsValue>,
        set: Option<JsValue>,
        enumerable: Option<bool>,
        configurable: Option<bool>,
    ) -> crate::error::JsResult<bool> {
        let is_accessor_desc = get.is_some() || set.is_some();
        let is_data_desc = value.is_some() || writable.is_some();
        if is_accessor_desc && is_data_desc {
            return Err(crate::error::JsError::type_error(
                "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
            ));
        }

        if let PropKey::Str(sid) = key
            && matches!(
                self.get_object(obj_id).exotic(),
                Some(crate::exotic::ExoticObject::TypedArray(_))
            )
            && let Some(num) = crate::binary::canonical_numeric_index_string(self.get_str(sid))
        {
            let Some(len) = self.typed_array_len_checked(obj_id) else {
                return Ok(false);
            };
            if crate::binary::valid_integer_index(num, len).is_none() {
                return Ok(false);
            }
            if configurable == Some(false)
                || enumerable == Some(false)
                || is_accessor_desc
                || writable == Some(false)
            {
                return Ok(false);
            }
            if let Some(val) = value {
                self.typed_array_set_canonical_index(invoker, obj_id, num, val)?;
            }
            return Ok(true);
        }

        Ok(self
            .object_define_own_property(
                obj_id,
                key,
                value,
                writable,
                get,
                set,
                enumerable,
                configurable,
            )
            .is_ok())
    }

    /// Reads the raw stored slot value for an own property on `obj_id`,
    /// resolving live forwarding bindings for ES module namespace objects.
    pub fn get_own_raw_value(&self, obj_id: ObjId, key: PropKey) -> Option<JsValue> {
        let obj = self.get_object(obj_id);
        match key {
            PropKey::Str(s) => if let Some(dict) = obj.dict() {
                dict.get(&s).copied()
            } else {
                self.shapes
                    .lookup_slot(obj.shape_id, s)
                    .map(|slot| obj.get_slot(slot as usize))
            }
            .or_else(|| {
                matches!(obj.exotic(), Some(ExoticObject::ModuleNamespace(_)))
                    .then(|| self.resolve_module_ns_forwarded_prop(obj_id, s))
                    .flatten()
            }),
            PropKey::Sym(sym) => obj
                .rare()
                .and_then(|r| r.symbol_props.as_ref())
                .and_then(|m| m.get(&sym).copied()),
        }
    }

    /// Marks `obj_id` as non-extensible (`Object.preventExtensions`).
    pub fn object_prevent_extensions(&mut self, obj_id: ObjId) {
        self.get_object_mut(obj_id).set_non_extensible();
        self.sync_object_view(obj_id);
        self.bump_proto_set_version();
    }

    /// Seals `obj_id` (`Object.seal`).
    pub fn object_seal(&mut self, obj_id: ObjId) {
        self.get_object_mut(obj_id).set_sealed();
        self.sync_object_view(obj_id);
        self.bump_proto_set_version();
    }

    /// Freezes `obj_id` (`Object.freeze`).
    pub fn object_freeze(&mut self, obj_id: ObjId) {
        self.get_object_mut(obj_id).set_frozen();
        self.sync_object_view(obj_id);
        self.bump_proto_set_version();
    }

    /// Freezes `arr_id` (`Object.freeze` on an array or template object).
    pub fn array_freeze(&mut self, arr_id: ArrId) {
        let arr = self.get_array_mut(arr_id);
        arr.frozen = true;
        arr.length_writable = false;
        if let Some(extra) = self.get_array(arr_id).extra_props {
            self.object_freeze(extra);
        }
        self.sync_array_view(arr_id);
    }

    /// Returns `true` if `arr_id` is frozen (`Object.isFrozen`).
    #[inline]
    pub fn array_is_frozen(&self, arr_id: ArrId) -> bool {
        self.get_array(arr_id).frozen
    }

    /// Returns `true` if `obj_id` is sealed (`Object.isSealed`).
    pub fn object_is_sealed(&self, obj_id: ObjId) -> bool {
        let obj = self.get_object(obj_id);
        if obj.is_sealed() || obj.is_frozen() {
            return true;
        }
        if obj.is_extensible() {
            return false;
        }
        for k in self.object_own_all_keys(obj_id) {
            if let Some(attrs) = self.get_own_prop_attrs(obj_id, PropKey::Str(k))
                && attrs.configurable
            {
                return false;
            }
        }
        for s in self.object_own_symbols(obj_id) {
            if let Some(attrs) = self.get_own_prop_attrs(obj_id, PropKey::Sym(s))
                && attrs.configurable
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `obj_id` is frozen (`Object.isFrozen`).
    pub fn object_is_frozen(&self, obj_id: ObjId) -> bool {
        let obj = self.get_object(obj_id);
        if obj.is_frozen() {
            return true;
        }
        if obj.is_extensible() {
            return false;
        }
        for k in self.object_own_all_keys(obj_id) {
            if let Some(attrs) = self.get_own_prop_attrs(obj_id, PropKey::Str(k))
                && (attrs.configurable || matches!(attrs.kind, PropKind::Data { writable: true }))
            {
                return false;
            }
        }
        for s in self.object_own_symbols(obj_id) {
            if let Some(attrs) = self.get_own_prop_attrs(obj_id, PropKey::Sym(s))
                && (attrs.configurable || matches!(attrs.kind, PropKind::Data { writable: true }))
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `obj_id` has an own property named `key`.
    pub fn has_own_object_prop(&self, obj_id: ObjId, key: StrId) -> bool {
        let obj = self.get_object(obj_id);
        if matches!(obj.exotic(), Some(ExoticObject::TypedArray(_)))
            && let Some(num) = crate::binary::canonical_numeric_index_string(self.get_str(key))
        {
            return self
                .typed_array_len_checked(obj_id)
                .is_some_and(|len| crate::binary::valid_integer_index(num, len).is_some());
        }
        let has_local = if let Some(dict) = obj.dict() {
            dict.contains_key(&key)
        } else {
            self.shapes.lookup_slot(obj.shape_id, key).is_some()
        };
        if has_local {
            return true;
        }
        matches!(obj.exotic(), Some(ExoticObject::ModuleNamespace(_)))
            && self.resolve_module_ns_forwarded_prop(obj_id, key).is_some()
    }

    /// Returns `true` if `obj_id` or any prototype in its chain has `key`.
    pub fn has_object_prop(&self, obj_id: ObjId, key: StrId) -> bool {
        let mut cur = Some(obj_id);
        while let Some(oid) = cur {
            if self.has_own_object_prop(oid, key) {
                return true;
            }
            cur = self.get_object(oid).prototype();
        }
        false
    }

    /// Writes an own property on `obj_id` using a monomorphic inline cache.
    #[inline(always)]
    pub fn set_object_prop_ic(
        &mut self,
        obj_id: ObjId,
        key: StrId,
        value: JsValue,
        ic: &mut ShapeIc,
    ) {
        let obj = self.get_object_mut(obj_id);
        if obj.shape_id == ic.shape_id && obj.is_fast_shape() {
            obj.set_slot(ic.slot as usize, value);
            return;
        }
        self.set_object_prop_slow(obj_id, key, value, Some(ic));
    }

    /// Writes an own property on `obj_id`, transitioning its hidden class if needed.
    #[inline]
    pub fn set_object_prop(&mut self, obj_id: ObjId, key: StrId, value: JsValue) {
        self.set_object_prop_slow(obj_id, key, value, None);
    }

    /// Appends a new string property to a verified fast-shape object whose `shape_id`
    /// does not already contain `key`.
    #[inline]
    pub(crate) fn set_fast_shape_new_prop(
        &mut self,
        obj_id: ObjId,
        shape_id: u32,
        key: StrId,
        value: JsValue,
        ic: Option<&mut ShapeIc>,
    ) {
        if let Some((new_shape, slot)) = self.shapes.transition(shape_id, key) {
            let obj = self.get_object_mut(obj_id);
            obj.shape_id = new_shape;
            let slots_ptr = obj.push_slot(value);
            self.sync_fast_object_view(obj_id, slots_ptr, new_shape);
            if let Some(cache) = ic {
                cache.shape_id = new_shape;
                cache.slot = slot;
            }
            return;
        }
        self.convert_object_to_dict(obj_id);
        let rare = self.get_object_mut(obj_id).rare_mut();
        rare.dict.as_mut().unwrap().insert(key, value);
        rare.dict_order.as_mut().unwrap().push(key);
    }

    fn set_object_prop_slow(
        &mut self,
        obj_id: ObjId,
        key: StrId,
        value: JsValue,
        ic: Option<&mut ShapeIc>,
    ) {
        let obj = self.get_object(obj_id);
        if obj.is_fast_shape() {
            let shape_id = obj.shape_id;
            if let Some(slot) = self.shapes.lookup_slot(shape_id, key) {
                self.get_object_mut(obj_id).set_slot(slot as usize, value);
                if let Some(cache) = ic {
                    cache.shape_id = shape_id;
                    cache.slot = slot;
                }
                return;
            }
            self.set_fast_shape_new_prop(obj_id, shape_id, key, value, ic);
            return;
        }
        if obj.is_frozen() {
            return;
        }
        let shape_id = obj.shape_id;
        let is_dict = obj.has_dict();
        let existing_slot = if is_dict {
            None
        } else {
            self.shapes.lookup_slot(shape_id, key)
        };
        let exists = if is_dict {
            obj.dict().is_some_and(|d| d.contains_key(&key))
                || (obj.has_exotic() && self.has_own_object_prop(obj_id, key))
        } else {
            existing_slot.is_some() || (obj.has_exotic() && self.has_own_object_prop(obj_id, key))
        };
        if !exists && (!obj.is_extensible() || obj.is_sealed()) {
            return;
        }
        if exists
            && let Some(attrs) = obj.attrs().and_then(|a| a.get(&PropKey::Str(key)))
            && !matches!(attrs.kind, PropKind::Data { writable: true })
        {
            return;
        }

        if is_dict {
            let rare = self.get_object_mut(obj_id).rare_mut();
            let dict = rare.dict.as_mut().unwrap();
            let inserted = dict.insert(key, value).is_none();
            if inserted && let Some(order) = &mut rare.dict_order {
                order.push(key);
            }
            return;
        }

        if let Some(slot) = existing_slot {
            self.get_object_mut(obj_id).set_slot(slot as usize, value);
            return;
        }

        if let Some((new_shape, _)) = self.shapes.transition(shape_id, key) {
            let obj = self.get_object_mut(obj_id);
            obj.shape_id = new_shape;
            obj.push_slot(value);
            self.sync_object_view(obj_id);
            return;
        }

        self.convert_object_to_dict(obj_id);
        let rare = self.get_object_mut(obj_id).rare_mut();
        rare.dict.as_mut().unwrap().insert(key, value);
        rare.dict_order.as_mut().unwrap().push(key);
    }

    /// Deletes an own property on `obj_id`, converting to dictionary mode if needed.
    pub fn delete_object_prop(&mut self, obj_id: ObjId, key: StrId) -> bool {
        if !self.has_own_object_prop(obj_id, key) {
            return true;
        }
        let obj = self.get_object(obj_id);
        if obj.is_frozen() || obj.is_sealed() {
            return false;
        }
        if let Some(attrs) = obj.attrs().and_then(|a| a.get(&PropKey::Str(key)))
            && !attrs.configurable
        {
            return false;
        }
        if !obj.has_dict() {
            self.convert_object_to_dict(obj_id);
        }
        if let Some(rare) = self.get_object_mut(obj_id).rare.as_deref_mut() {
            if let Some(dict) = &mut rare.dict
                && dict.remove(&key).is_some()
                && let Some(order) = &mut rare.dict_order
            {
                order.retain(|&k| k != key);
            }
            if let Some(attrs) = &mut rare.attrs {
                attrs.remove(&PropKey::Str(key));
            }
        }
        true
    }

    fn convert_object_to_dict(&mut self, obj_id: ObjId) {
        let shape_id = self.get_object(obj_id).shape_id;
        let keys = self.shapes.get(shape_id).keys.clone();
        let obj = self.get_object_mut(obj_id);
        let mut dict = FxHashMap::with_capacity_and_hasher(keys.len() + 4, Default::default());
        for (&k, &v) in keys.iter().zip(obj.slots_slice().iter()) {
            dict.insert(k, v);
        }
        obj.clear_slots();
        obj.set_dict(dict, keys);
        self.sync_object_view(obj_id);
    }

    /// Returns all own string keys of `obj_id` (enumerable and non-enumerable) in insertion order.
    pub fn object_own_all_keys(&self, obj_id: ObjId) -> Vec<StrId> {
        let obj = self.get_object(obj_id);
        if matches!(obj.exotic(), Some(ExoticObject::ModuleNamespace(_))) {
            let mut keys = Vec::new();
            self.collect_module_ns_keys(obj_id, &mut keys);
            return keys;
        }
        if let Some(order) = obj.rare().and_then(|r| r.dict_order.as_ref()) {
            order.clone()
        } else {
            self.shapes.get(obj.shape_id).keys.clone()
        }
    }

    /// Returns own enumerable string keys of `obj_id` in insertion order.
    pub fn object_own_keys(&self, obj_id: ObjId) -> Vec<StrId> {
        let all = self.object_own_all_keys(obj_id);
        let Some(attrs) = self.get_object(obj_id).attrs() else {
            return all;
        };
        all.into_iter()
            .filter(|&k| attrs.get(&PropKey::Str(k)).is_none_or(|a| a.enumerable))
            .collect()
    }

    /// Returns all own string keys of `obj_id` (enumerable and non-enumerable),
    /// prepending integer indices `"0"..len` for `TypedArray` objects.
    pub fn object_own_all_keys_mut(&mut self, obj_id: ObjId) -> Vec<StrId> {
        let ta_len = if matches!(
            self.get_object(obj_id).exotic(),
            Some(crate::exotic::ExoticObject::TypedArray(_))
        ) {
            self.typed_array_len(obj_id)
        } else {
            return self.object_own_all_keys(obj_id);
        };
        let ordinary = self.object_own_all_keys(obj_id);
        let mut out = Vec::with_capacity(ta_len + ordinary.len());
        for i in 0..ta_len {
            let mut buf = [0u8; 12];
            let key = if let Ok(n) = i32::try_from(i) {
                self.intern(sje_value::format_i32_buf(n, &mut buf))
            } else {
                self.intern(&i.to_string())
            };
            out.push(key);
        }
        for k in ordinary {
            if crate::binary::canonical_numeric_index_string(self.get_str(k))
                .and_then(|n| crate::binary::valid_integer_index(n, ta_len))
                .is_none()
            {
                out.push(k);
            }
        }
        out
    }

    /// Returns own enumerable string keys of `obj_id`, prepending integer
    /// indices `"0"..len` for `TypedArray` objects.
    pub fn object_own_keys_mut(&mut self, obj_id: ObjId) -> Vec<StrId> {
        let ta_len = if matches!(
            self.get_object(obj_id).exotic(),
            Some(crate::exotic::ExoticObject::TypedArray(_))
        ) {
            self.typed_array_len(obj_id)
        } else {
            return self.object_own_keys(obj_id);
        };
        let ordinary = self.object_own_keys(obj_id);
        let mut out = Vec::with_capacity(ta_len + ordinary.len());
        for i in 0..ta_len {
            let mut buf = [0u8; 12];
            let key = if let Ok(n) = i32::try_from(i) {
                self.intern(sje_value::format_i32_buf(n, &mut buf))
            } else {
                self.intern(&i.to_string())
            };
            out.push(key);
        }
        for k in ordinary {
            if crate::binary::canonical_numeric_index_string(self.get_str(k))
                .and_then(|n| crate::binary::valid_integer_index(n, ta_len))
                .is_none()
            {
                out.push(k);
            }
        }
        out
    }

    /// Ensures `target` has an underlying `ObjId` for private field storage.
    fn private_storage_obj(&mut self, target: JsValue, create: bool) -> Option<ObjId> {
        if let Some(oid) = target.as_obj_id() {
            return Some(oid);
        }
        if let Some(fid) = target.as_func_id() {
            if let Some(extra) = self.get_closure(fid).extra_props {
                return Some(extra);
            }
            if create {
                let id = self.alloc_object();
                self.get_closure_mut(fid).extra_props = Some(id);
                return Some(id);
            }
            return None;
        }
        if let Some(aid) = target.as_arr_id() {
            if let Some(extra) = self.get_array(aid).extra_props {
                return Some(extra);
            }
            if create {
                let id = self.alloc_object();
                self.get_array_mut(aid).extra_props = Some(id);
                return Some(id);
            }
            return None;
        }
        None
    }

    /// Allocates a unique runtime private brand ID for a class evaluation.
    #[inline]
    pub fn alloc_private_brand(&mut self) -> u32 {
        let id = self.next_private_brand;
        self.next_private_brand = self.next_private_brand.wrapping_add(1);
        id
    }

    /// Defines a private field or method on `target`.
    pub fn define_private_slot(
        &mut self,
        target: JsValue,
        slot_id: u64,
        slot: PrivateSlot,
    ) -> JsResult<()> {
        let Some(oid) = self.private_storage_obj(target, true) else {
            return Err(crate::error::JsError::type_error(
                "Cannot define private member on primitive value",
            ));
        };
        let map = self
            .get_object_mut(oid)
            .rare_mut()
            .private_fields
            .get_or_insert_with(FxHashMap::default);
        if map.contains_key(&slot_id) {
            return Err(crate::error::JsError::type_error(
                "Cannot declare same private member twice",
            ));
        }
        map.insert(slot_id, slot);
        Ok(())
    }

    /// Defines or merges a private getter/setter accessor on `target`.
    pub fn define_private_accessor(
        &mut self,
        target: JsValue,
        slot_id: u64,
        func: JsValue,
        is_setter: bool,
    ) -> JsResult<()> {
        let Some(oid) = self.private_storage_obj(target, true) else {
            return Err(crate::error::JsError::type_error(
                "Cannot define private accessor on primitive value",
            ));
        };
        let map = self
            .get_object_mut(oid)
            .rare_mut()
            .private_fields
            .get_or_insert_with(FxHashMap::default);
        let (mut get, mut set) = match map.get(&slot_id).copied() {
            Some(PrivateSlot::Accessor { get, set }) => (get, set),
            _ => (JsValue::UNDEFINED, JsValue::UNDEFINED),
        };
        if is_setter {
            set = func;
        } else {
            get = func;
        }
        map.insert(slot_id, PrivateSlot::Accessor { get, set });
        Ok(())
    }

    /// Reads a private member from `target`, invoking a private getter if present.
    pub fn get_private_slot(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        slot_id: u64,
    ) -> JsResult<JsValue> {
        let slot = self
            .private_storage_obj(target, false)
            .and_then(|oid| self.get_object(oid).rare())
            .and_then(|r| r.private_fields.as_ref())
            .and_then(|m| m.get(&slot_id).copied());
        match slot {
            Some(PrivateSlot::Data(v) | PrivateSlot::Method(v)) => Ok(v),
            Some(PrivateSlot::Accessor { get, .. }) => {
                if get.is_callable() {
                    invoker.invoke(self, get, target, &[])
                } else {
                    Err(crate::error::JsError::type_error(
                        "Private member was defined without a getter",
                    ))
                }
            }
            None => Err(crate::error::JsError::type_error(
                "Cannot read private member from an object whose class did not declare it",
            )),
        }
    }

    /// Writes a private member on `target`, invoking a private setter if present.
    pub fn set_private_slot(
        &mut self,
        invoker: &mut dyn JsInvoker,
        target: JsValue,
        slot_id: u64,
        value: JsValue,
    ) -> JsResult<()> {
        let Some(oid) = self.private_storage_obj(target, false) else {
            return Err(crate::error::JsError::type_error(
                "Cannot write private member to an object whose class did not declare it",
            ));
        };
        let slot = self
            .get_object(oid)
            .rare()
            .and_then(|r| r.private_fields.as_ref())
            .and_then(|m| m.get(&slot_id).copied());
        match slot {
            Some(PrivateSlot::Data(_)) => {
                self.get_object_mut(oid)
                    .rare_mut()
                    .private_fields
                    .as_mut()
                    .unwrap()
                    .insert(slot_id, PrivateSlot::Data(value));
                Ok(())
            }
            Some(PrivateSlot::Method(_)) => Err(crate::error::JsError::type_error(
                "Private method is not writable",
            )),
            Some(PrivateSlot::Accessor { set, .. }) => {
                if set.is_callable() {
                    invoker.invoke(self, set, target, &[value])?;
                    Ok(())
                } else {
                    Err(crate::error::JsError::type_error(
                        "Private member was defined without a setter",
                    ))
                }
            }
            None => Err(crate::error::JsError::type_error(
                "Cannot write private member to an object whose class did not declare it",
            )),
        }
    }

    /// Checks `#field in target` ergonomic brand check.
    pub fn has_private_slot(&mut self, target: JsValue, slot_id: u64) -> JsResult<bool> {
        if !target.is_object_like() {
            return Err(crate::error::JsError::type_error(
                "Cannot use 'in' operator to search in non-object",
            ));
        }
        Ok(self
            .private_storage_obj(target, false)
            .and_then(|oid| self.get_object(oid).rare())
            .and_then(|r| r.private_fields.as_ref())
            .is_some_and(|m| m.contains_key(&slot_id)))
    }

    /// Allocates a new object carrying an [`ExoticObject`] payload.
    pub fn alloc_exotic_object(&mut self, proto: Option<ObjId>, exotic: ExoticObject) -> ObjId {
        let id = self.alloc_object_with_proto(proto);
        self.get_object_mut(id).set_exotic(exotic);
        self.sync_object_view(id);
        self.bump_proto_set_version();
        id
    }

    /// Allocates a new ES Module Namespace exotic object with `Symbol.toStringTag = "Module"`.
    pub fn alloc_module_namespace(&mut self) -> ObjId {
        let ns = self.alloc_exotic_object(None, ExoticObject::ModuleNamespace(Box::default()));
        let tag_sym = self.well_known_symbols.to_string_tag;
        let mod_str = self.intern("Module");
        self.set_object_symbol_prop(ns, tag_sym, JsValue::from_str_id(mod_str));
        ns
    }

    /// Registers an explicit named re-export forwarding entry on a module namespace.
    pub fn add_module_reexport(
        &mut self,
        dst_ns: ObjId,
        exported_name: StrId,
        src_ns: ObjId,
        src_name: StrId,
    ) {
        if let Some(ExoticObject::ModuleNamespace(state)) = self.get_object_mut(dst_ns).exotic_mut()
            && state
                .forwards
                .insert(exported_name, (src_ns, src_name))
                .is_none()
        {
            state.forward_order.push(exported_name);
        }
    }

    /// Registers a live `export * from ...` source namespace on a module namespace.
    pub fn add_module_export_star(&mut self, dst_ns: ObjId, src_ns: ObjId) {
        if let Some(ExoticObject::ModuleNamespace(state)) = self.get_object_mut(dst_ns).exotic_mut()
            && !state.star_sources.contains(&src_ns)
        {
            state.star_sources.push(src_ns);
        }
    }

    pub(crate) fn resolve_module_ns_forwarded_prop(
        &self,
        oid: ObjId,
        key: StrId,
    ) -> Option<JsValue> {
        let mut worklist = SmallVec::<[(ObjId, StrId); 8]>::new();
        let mut visited = SmallVec::<[(ObjId, StrId); 8]>::new();
        let mut visited_set: Option<FxHashSet<(ObjId, StrId)>> = None;
        visited.push((oid, key));

        self.enqueue_module_ns_exotic(oid, key, &mut worklist);

        while let Some((cur_oid, cur_key)) = worklist.pop() {
            let is_new = if let Some(set) = &mut visited_set {
                set.insert((cur_oid, cur_key))
            } else if visited.contains(&(cur_oid, cur_key)) {
                false
            } else if visited.len() >= 16 {
                let mut set: FxHashSet<(ObjId, StrId)> = visited.iter().copied().collect();
                let inserted = set.insert((cur_oid, cur_key));
                visited_set = Some(set);
                inserted
            } else {
                visited.push((cur_oid, cur_key));
                true
            };
            if !is_new {
                continue;
            }
            let obj = self.get_object(cur_oid);
            if let Some(dict) = obj.dict() {
                if let Some(&val) = dict.get(&cur_key) {
                    return Some(val);
                }
            } else if let Some(slot) = self.shapes.lookup_slot(obj.shape_id, cur_key) {
                return Some(obj.get_slot(slot as usize));
            }
            self.enqueue_module_ns_exotic(cur_oid, cur_key, &mut worklist);
        }
        None
    }

    fn enqueue_module_ns_exotic(
        &self,
        oid: ObjId,
        key: StrId,
        worklist: &mut SmallVec<[(ObjId, StrId); 8]>,
    ) {
        let Some(ExoticObject::ModuleNamespace(ns)) = self.get_object(oid).exotic() else {
            return;
        };
        if let Some(&(target_oid, src_key)) = ns.forwards.get(&key) {
            worklist.push((target_oid, src_key));
            return;
        }
        if self.get_str(key) != "default" {
            for &src_oid in ns.star_sources.iter().rev() {
                worklist.push((src_oid, key));
            }
        }
    }

    fn collect_module_ns_keys(&self, root_oid: ObjId, out: &mut Vec<StrId>) {
        let mut worklist = SmallVec::<[(ObjId, bool); 8]>::new();
        let mut visited = SmallVec::<[ObjId; 8]>::new();
        let mut visited_set: Option<FxHashSet<ObjId>> = None;
        let mut seen_keys = FxHashSet::default();
        worklist.push((root_oid, true));

        while let Some((oid, include_default)) = worklist.pop() {
            let is_new = if let Some(set) = &mut visited_set {
                set.insert(oid)
            } else if visited.contains(&oid) {
                false
            } else if visited.len() >= 16 {
                let mut set: FxHashSet<ObjId> = visited.iter().copied().collect();
                let inserted = set.insert(oid);
                visited_set = Some(set);
                inserted
            } else {
                visited.push(oid);
                true
            };
            if !is_new {
                continue;
            }
            let obj = self.get_object(oid);
            let local_keys = if let Some(order) = obj.rare().and_then(|r| r.dict_order.as_ref()) {
                order.as_slice()
            } else {
                self.shapes.get(obj.shape_id).keys.as_slice()
            };
            for &k in local_keys {
                if (include_default || self.get_str(k) != "default") && seen_keys.insert(k) {
                    out.push(k);
                }
            }
            if let Some(ExoticObject::ModuleNamespace(ns)) = obj.exotic() {
                for &k in &ns.forward_order {
                    if (include_default || self.get_str(k) != "default") && seen_keys.insert(k) {
                        out.push(k);
                    }
                }
                for &src_oid in ns.star_sources.iter().rev() {
                    worklist.push((src_oid, false));
                }
            }
        }
    }

    /// Returns `true` if `val` can be invoked as a function (JS closure, native function,
    /// exotic callable such as `PromiseResolver`/`BoundNative`, or object with `__call__`).
    pub fn is_callable_val(&self, val: JsValue) -> bool {
        if val.is_callable() {
            return true;
        }
        if let Some(oid) = val.as_obj_id() {
            match self.get_object(oid).exotic() {
                Some(
                    ExoticObject::PromiseResolver { .. }
                    | ExoticObject::BoundNative { .. }
                    | ExoticObject::BoundFunction(_),
                ) => {
                    return true;
                }
                Some(ExoticObject::Proxy(p)) => {
                    return p.is_callable;
                }
                _ => {}
            }
            if let Some(&call_key) = self.intern_map.get("__call__") {
                return self.has_own_object_prop(oid, call_key);
            }
        }
        false
    }

    /// Returns `true` if `val` can be invoked as a constructor (`new` / `Reflect.construct`).
    pub fn is_constructor_val(&self, val: JsValue) -> bool {
        if let Some(fid) = val.as_func_id() {
            return !self.get_closure(fid).is_arrow;
        }
        if val.is_native_fn() {
            return true;
        }
        if let Some(oid) = val.as_obj_id() {
            match self.get_object(oid).exotic() {
                Some(ExoticObject::Proxy(p)) => {
                    return p.is_constructor;
                }
                Some(ExoticObject::BoundFunction(bf)) => {
                    return self.is_constructor_val(bf.target);
                }
                Some(ExoticObject::BoundNative { is_constructor, .. }) => {
                    return *is_constructor;
                }
                Some(ExoticObject::PromiseResolver { .. }) => {
                    return false;
                }
                _ => {}
            }
            if let Some(&no_ctor) = self.intern_map.get("__no_construct__")
                && self.get_object_prop(oid, no_ctor).as_bool() == Some(true)
            {
                return false;
            }
            if let Some(&call_key) = self.intern_map.get("__call__") {
                return self.has_own_object_prop(oid, call_key);
            }
        }
        false
    }

    /// Returns the lazily initialized `.prototype` object of a JS closure.
    pub fn closure_prototype(&mut self, func_id: FuncId) -> ObjId {
        if let Some(proto) = self.get_closure(func_id).prototype {
            return proto;
        }
        let proto = self.alloc_object();
        self.set_object_prop(
            proto,
            self.well_known.constructor,
            JsValue::from_func_id(func_id),
        );
        self.get_closure_mut(func_id).prototype = Some(proto);
        proto
    }

    /// Generates the next pseudo-random `f64` in `[0.0, 1.0)` via SplitMix64.
    #[inline]
    pub fn next_random(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Returns the current temporary GC root stack depth for scoped restoration.
    #[inline]
    pub fn temp_roots_mark(&self) -> usize {
        self.temp_roots.len()
    }

    /// Registers a value as a temporary GC root until truncated back to a saved mark.
    #[inline]
    pub fn push_temp_root(&mut self, val: JsValue) {
        if val.is_heap_ref() {
            self.temp_roots.push(val);
        }
    }

    /// Releases temporary GC roots pushed after `mark`.
    #[inline]
    pub fn truncate_temp_roots(&mut self, mark: usize) {
        self.temp_roots.truncate(mark);
    }

    /// Runs a stop-the-world mark-and-sweep collection starting from `roots` and
    /// built-in globals/prototypes. Returns the number of reclaimed heap slots.
    pub fn collect_garbage(&mut self, roots: &[JsValue]) -> usize {
        self.collect_garbage_with_upvalues(roots, &[])
    }

    /// Runs a stop-the-world mark-and-sweep collection starting from `roots`,
    /// active frame `root_upvalues`, and built-in globals/prototypes.
    pub fn collect_garbage_with_upvalues(
        &mut self,
        roots: &[JsValue],
        root_upvalues: &[UpvalueId],
    ) -> usize {
        let mut marked = GcMarkSets::default();

        let mut worklist: Vec<JsValue> = Vec::with_capacity(
            roots.len() + self.temp_roots.len() + root_upvalues.len() + self.globals.len() + 20,
        );
        worklist.extend_from_slice(roots);
        worklist.extend_from_slice(&self.temp_roots);
        for &uid in root_upvalues {
            if marked.upvals.insert(uid.0)
                && let Some(cell) = &self.upvalues[uid.index()]
            {
                worklist.push(cell.value);
            }
        }
        worklist.extend(self.globals.values().copied());
        for sym in &self.symbols {
            if let Some(desc) = sym.description
                && self.strings[desc.index()]
                    .as_ref()
                    .is_some_and(|s| !s.interned)
            {
                marked.strs.insert(desc.0);
            }
        }
        for &aid in &self.active_array_joins {
            worklist.push(JsValue::from_arr_id(aid));
        }
        for nf in &self.native_fns {
            if let Some(extra) = nf.extra_props {
                worklist.push(JsValue::from_obj_id(extra));
            }
        }
        worklist.push(JsValue::from_obj_id(self.global_obj));
        worklist.push(JsValue::from_obj_id(self.protos.object_proto));
        worklist.push(JsValue::from_obj_id(self.protos.array_proto));
        worklist.push(JsValue::from_obj_id(self.protos.string_proto));
        worklist.push(JsValue::from_obj_id(self.protos.number_proto));
        worklist.push(JsValue::from_obj_id(self.protos.boolean_proto));
        worklist.push(JsValue::from_obj_id(self.protos.bigint_proto));
        worklist.push(JsValue::from_obj_id(self.protos.symbol_proto));
        worklist.push(JsValue::from_obj_id(self.protos.function_proto));
        worklist.push(JsValue::from_obj_id(self.protos.map_proto));
        worklist.push(JsValue::from_obj_id(self.protos.set_proto));
        worklist.push(JsValue::from_obj_id(self.protos.error_proto));
        worklist.push(JsValue::from_obj_id(self.protos.iterator_proto));
        worklist.push(JsValue::from_obj_id(self.protos.async_iterator_proto));
        worklist.push(JsValue::from_obj_id(self.protos.generator_proto));
        worklist.push(JsValue::from_obj_id(self.protos.async_generator_proto));
        worklist.push(JsValue::from_obj_id(self.protos.promise_proto));
        worklist.push(JsValue::from_obj_id(self.protos.regexp_proto));
        worklist.push(JsValue::from_obj_id(self.protos.weak_map_proto));
        worklist.push(JsValue::from_obj_id(self.protos.weak_set_proto));
        worklist.push(JsValue::from_obj_id(self.protos.weak_ref_proto));
        worklist.push(JsValue::from_obj_id(
            self.protos.finalization_registry_proto,
        ));
        worklist.push(JsValue::from_obj_id(self.protos.array_buffer_proto));
        worklist.push(JsValue::from_obj_id(self.protos.shared_array_buffer_proto));
        worklist.push(JsValue::from_obj_id(self.protos.data_view_proto));
        worklist.push(JsValue::from_obj_id(self.protos.typed_array_base_proto));
        for p in self.protos.typed_array_protos {
            worklist.push(JsValue::from_obj_id(p));
        }
        worklist.push(JsValue::from_obj_id(self.protos.date_proto));
        if let Some(oid) = self.object_ctor {
            worklist.push(JsValue::from_obj_id(oid));
        }
        let mut frame = self.native_roots;
        while !frame.is_null() {
            // SAFETY: Native code links a frame only while the frame is live and
            // its first `len` value slots hold valid values; see `native_roots_head`.
            unsafe {
                let values = frame.add(1).cast::<u64>();
                for i in 0..(*frame).len {
                    worklist.push(JsValue::from_raw_bits(*values.add(i)));
                }
                frame = (*frame).prev;
            }
        }

        let mut live_weak_maps: Vec<ObjId> = Vec::new();
        let mut live_weak_sets: Vec<ObjId> = Vec::new();
        let mut live_weak_refs: Vec<ObjId> = Vec::new();
        let mut live_fin_regs: Vec<ObjId> = Vec::new();

        for w in &self.atomic_waiters {
            worklist.push(JsValue::from_obj_id(w.buffer));
            worklist.push(JsValue::from_obj_id(w.promise));
        }

        for mt in &self.microtasks {
            match mt {
                Microtask::PromiseReaction {
                    promise_id,
                    reaction,
                } => {
                    worklist.push(JsValue::from_obj_id(*promise_id));
                    match reaction {
                        PromiseReaction::Then {
                            on_fulfilled,
                            on_rejected,
                            target_promise,
                        } => {
                            if let Some(f) = on_fulfilled {
                                worklist.push(*f);
                            }
                            if let Some(f) = on_rejected {
                                worklist.push(*f);
                            }
                            worklist.push(JsValue::from_obj_id(*target_promise));
                        }
                        PromiseReaction::ResumeAsync {
                            gen_obj,
                            promise_id: p,
                        }
                        | PromiseReaction::AsyncGenReturn {
                            gen_obj,
                            promise_id: p,
                        } => {
                            worklist.push(JsValue::from_obj_id(*gen_obj));
                            worklist.push(JsValue::from_obj_id(*p));
                        }
                    }
                }
                Microtask::Invoke {
                    callee,
                    this_val,
                    args,
                } => {
                    worklist.push(*callee);
                    worklist.push(*this_val);
                    worklist.extend(args.iter().copied());
                }
            }
        }

        loop {
            while let Some(val) = worklist.pop() {
                if !val.is_heap_ref() {
                    continue;
                }
                if let Some(sid) = val.as_str_id() {
                    marked.strs.insert(sid.0);
                } else if let Some(bid) = val.as_bigint_id() {
                    marked.bigints.insert(bid.0);
                } else if let Some(oid) = val.as_obj_id() {
                    if !marked.objs.insert(oid.0) {
                        continue;
                    }
                    if let Some(obj) = &self.objects[oid.index()] {
                        if let Some(proto) = obj.prototype() {
                            worklist.push(JsValue::from_obj_id(proto));
                        }
                        worklist.extend(obj.slots_slice().iter().copied());
                        if let Some(rare) = obj.rare() {
                            if let Some(ctor) = rare.constructor_tag {
                                worklist.push(ctor);
                            }
                            if let Some(dict) = &rare.dict {
                                for (&k, &v) in dict {
                                    marked.strs.insert(k.0);
                                    worklist.push(v);
                                }
                            }
                            if let Some(sym_props) = &rare.symbol_props {
                                for &v in sym_props.values() {
                                    worklist.push(v);
                                }
                            }
                            if let Some(attrs) = &rare.attrs {
                                for a in attrs.values() {
                                    if let PropKind::Accessor { get, set } = a.kind {
                                        worklist.push(get);
                                        worklist.push(set);
                                    }
                                }
                            }
                            if let Some(privs) = &rare.private_fields {
                                for p in privs.values() {
                                    match *p {
                                        PrivateSlot::Data(v) | PrivateSlot::Method(v) => {
                                            worklist.push(v)
                                        }
                                        PrivateSlot::Accessor { get, set } => {
                                            worklist.push(get);
                                            worklist.push(set);
                                        }
                                    }
                                }
                            }
                            if let Some(exotic) = &rare.exotic {
                                match exotic {
                                    ExoticObject::Generator(g) => {
                                        if let Some(fid) = g.closure_id {
                                            worklist.push(JsValue::from_func_id(fid));
                                        }
                                        worklist.push(g.this_val);
                                        worklist.extend(g.regs.iter().copied());
                                        for &uv in &g.local_cells {
                                            if marked.upvals.insert(uv.0)
                                                && let Some(cell) = &self.upvalues[uv.index()]
                                            {
                                                worklist.push(cell.value);
                                            }
                                        }
                                        if let Some(ao) = g.arguments_obj {
                                            worklist.push(JsValue::from_obj_id(ao));
                                        }
                                        if let Some(pp) = g.pending_promise {
                                            worklist.push(JsValue::from_obj_id(pp));
                                        }
                                        for req in &g.async_queue {
                                            worklist.push(req.val);
                                            worklist.push(JsValue::from_obj_id(req.promise_id));
                                        }
                                    }
                                    ExoticObject::Promise(p) => {
                                        match p.status {
                                            PromiseStatus::Fulfilled(v)
                                            | PromiseStatus::Rejected(v) => worklist.push(v),
                                            PromiseStatus::Pending => {}
                                        }
                                        for r in &p.reactions {
                                            match r {
                                                PromiseReaction::Then {
                                                    on_fulfilled,
                                                    on_rejected,
                                                    target_promise,
                                                } => {
                                                    if let Some(f) = on_fulfilled {
                                                        worklist.push(*f);
                                                    }
                                                    if let Some(f) = on_rejected {
                                                        worklist.push(*f);
                                                    }
                                                    worklist.push(JsValue::from_obj_id(
                                                        *target_promise,
                                                    ));
                                                }
                                                PromiseReaction::ResumeAsync {
                                                    gen_obj,
                                                    promise_id,
                                                }
                                                | PromiseReaction::AsyncGenReturn {
                                                    gen_obj,
                                                    promise_id,
                                                } => {
                                                    worklist.push(JsValue::from_obj_id(*gen_obj));
                                                    worklist
                                                        .push(JsValue::from_obj_id(*promise_id));
                                                }
                                            }
                                        }
                                    }
                                    ExoticObject::ArrayIterator { target, .. } => {
                                        worklist.push(*target);
                                    }
                                    ExoticObject::StringIterator { target, .. } => {
                                        marked.strs.insert(target.0);
                                    }
                                    ExoticObject::MapIterator { target, .. } => {
                                        worklist.push(JsValue::from_map_id(*target));
                                    }
                                    ExoticObject::SetIterator { target, .. } => {
                                        worklist.push(JsValue::from_set_id(*target));
                                    }
                                    ExoticObject::IteratorHelper(h) => match h.as_ref() {
                                        IteratorHelperState::Map {
                                            inner, callback, ..
                                        }
                                        | IteratorHelperState::Filter {
                                            inner, callback, ..
                                        } => {
                                            worklist.push(*inner);
                                            worklist.push(*callback);
                                        }
                                        IteratorHelperState::Take { inner, .. }
                                        | IteratorHelperState::Drop { inner, .. }
                                        | IteratorHelperState::Wrap { inner, .. } => {
                                            worklist.push(*inner);
                                        }
                                        IteratorHelperState::FlatMap {
                                            inner,
                                            callback,
                                            current_inner,
                                            ..
                                        } => {
                                            worklist.push(*inner);
                                            worklist.push(*callback);
                                            if let Some(ci) = current_inner {
                                                worklist.push(*ci);
                                            }
                                        }
                                    },
                                    ExoticObject::PromiseResolver {
                                        promise_id,
                                        already_resolved,
                                        ..
                                    } => {
                                        worklist.push(JsValue::from_obj_id(*promise_id));
                                        worklist.push(JsValue::from_obj_id(*already_resolved));
                                    }
                                    ExoticObject::BoundNative { state, .. } => {
                                        worklist.push(JsValue::from_obj_id(*state));
                                    }
                                    ExoticObject::BoundFunction(bf) => {
                                        worklist.push(bf.target);
                                        worklist.push(bf.bound_this);
                                        worklist.extend_from_slice(&bf.bound_args);
                                    }
                                    ExoticObject::RegExp(_) => {}
                                    ExoticObject::Proxy(p) => {
                                        worklist.push(p.target);
                                        worklist.push(p.handler);
                                    }
                                    ExoticObject::WeakMap(_) => {
                                        live_weak_maps.push(oid);
                                    }
                                    ExoticObject::WeakSet(_) => {
                                        live_weak_sets.push(oid);
                                    }
                                    ExoticObject::WeakRef(_) => {
                                        live_weak_refs.push(oid);
                                    }
                                    ExoticObject::FinalizationRegistry(fr) => {
                                        live_fin_regs.push(oid);
                                        worklist.push(fr.cleanup_callback);
                                        for c in &fr.cells {
                                            worklist.push(c.held_value);
                                        }
                                    }
                                    ExoticObject::ArrayBuffer(_) => {}
                                    ExoticObject::DataView(dv) => {
                                        worklist.push(JsValue::from_obj_id(dv.buffer));
                                    }
                                    ExoticObject::TypedArray(ta) => {
                                        worklist.push(JsValue::from_obj_id(ta.buffer));
                                    }
                                    ExoticObject::Date(_) => {}
                                    ExoticObject::ModuleNamespace(ns) => {
                                        for (&exp_name, &(target_oid, src_name)) in &ns.forwards {
                                            worklist.push(JsValue::from_str_id(exp_name));
                                            worklist.push(JsValue::from_obj_id(target_oid));
                                            worklist.push(JsValue::from_str_id(src_name));
                                        }
                                        for &src_oid in &ns.star_sources {
                                            worklist.push(JsValue::from_obj_id(src_oid));
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(aid) = val.as_arr_id() {
                    if !marked.arrs.insert(aid.0) {
                        continue;
                    }
                    if let Some(arr) = &self.arrays[aid.index()] {
                        worklist.extend(arr.elements.iter().copied());
                        if let Some(extra) = arr.extra_props {
                            worklist.push(JsValue::from_obj_id(extra));
                        }
                    }
                } else if let Some(fid) = val.as_func_id() {
                    if !marked.funcs.insert(fid.0) {
                        continue;
                    }
                    if let Some(cl) = &self.closures[fid.index()] {
                        marked.strs.insert(cl.name.0);
                        if let Some(proto) = cl.prototype {
                            worklist.push(JsValue::from_obj_id(proto));
                        }
                        if let Some(bt) = cl.bound_this {
                            worklist.push(bt);
                        }
                        if let Some(extra) = cl.extra_props {
                            worklist.push(JsValue::from_obj_id(extra));
                        }
                        if let Some(home) = cl.home_object {
                            worklist.push(home);
                        }
                        if let Some(sc) = cl.super_ctor {
                            worklist.push(sc);
                        }
                        if let Some(fi) = cl.field_init {
                            worklist.push(fi);
                        }
                        if let Some(me) = cl.module_exports {
                            worklist.push(JsValue::from_obj_id(me));
                        }
                        for &uid in &cl.upvalues {
                            if marked.upvals.insert(uid.0)
                                && let Some(cell) = &self.upvalues[uid.index()]
                            {
                                worklist.push(cell.value);
                            }
                        }
                    }
                } else if let Some(mid) = val.as_map_id() {
                    if !marked.maps.insert(mid.0) {
                        continue;
                    }
                    if let Some(map) = &self.maps[mid.index()] {
                        if let Some(extra) = map.extra_props {
                            worklist.push(JsValue::from_obj_id(extra));
                        }
                        for (k, v) in map.entries.iter().flatten() {
                            worklist.push(*k);
                            worklist.push(*v);
                        }
                    }
                } else if let Some(sid) = val.as_set_id() {
                    if !marked.sets.insert(sid.0) {
                        continue;
                    }
                    if let Some(set) = &self.sets[sid.index()] {
                        if let Some(extra) = set.extra_props {
                            worklist.push(JsValue::from_obj_id(extra));
                        }
                        for v in set.entries.iter().flatten() {
                            worklist.push(*v);
                        }
                    }
                } else if let Some(eid) = val.as_err_id() {
                    if !marked.errs.insert(eid.0) {
                        continue;
                    }
                    if let Some(err) = &self.errors[eid.index()] {
                        marked.strs.insert(err.name.0);
                        marked.strs.insert(err.message.0);
                        if let Some(extra) = err.extra_props {
                            worklist.push(JsValue::from_obj_id(extra));
                        }
                    }
                }
            }

            if live_weak_maps.is_empty() {
                break;
            }

            // Ephemeron fixpoint for live WeakMaps: queue unmarked values whose keys are live
            // so they pass through the full tracer above (including newly discovered weak collections).
            let mut added = false;
            for &wm_oid in &live_weak_maps {
                if let Some(Some(obj)) = self.objects.get(wm_oid.index())
                    && let Some(ExoticObject::WeakMap(wm)) = obj.exotic()
                {
                    for (&k_bits, &val) in &wm.entries {
                        let k = JsValue::from_raw_bits(k_bits);
                        if marked.is_marked(k) && !marked.is_marked(val) {
                            worklist.push(val);
                            added = true;
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }

        // Weak cleanup: prune dead WeakMap/WeakSet entries, clear dead WeakRefs, queue FinalizationRegistry callbacks.
        for &wm_oid in &live_weak_maps {
            if let Some(ExoticObject::WeakMap(wm)) = self.get_object_mut(wm_oid).exotic_mut() {
                wm.entries
                    .retain(|&k_bits, _| marked.is_marked(JsValue::from_raw_bits(k_bits)));
            }
        }
        for &ws_oid in &live_weak_sets {
            if let Some(ExoticObject::WeakSet(ws)) = self.get_object_mut(ws_oid).exotic_mut() {
                ws.entries
                    .retain(|&k_bits| marked.is_marked(JsValue::from_raw_bits(k_bits)));
            }
        }
        for &wr_oid in &live_weak_refs {
            if let Some(ExoticObject::WeakRef(wr)) = self.get_object_mut(wr_oid).exotic_mut()
                && let Some(t) = wr.target
                && !marked.is_marked(t)
            {
                wr.target = None;
            }
        }
        for &fr_oid in &live_fin_regs {
            let mut fired: Vec<(JsValue, JsValue)> = Vec::new();
            if let Some(ExoticObject::FinalizationRegistry(fr)) =
                self.get_object_mut(fr_oid).exotic_mut()
            {
                let cb = fr.cleanup_callback;
                fr.cells.retain(|cell| {
                    let alive = marked.is_marked(cell.target);
                    if !alive {
                        fired.push((cb, cell.held_value));
                    }
                    alive
                });
            }
            for (cb, held) in fired {
                self.microtasks.push_back(Microtask::Invoke {
                    callee: cb,
                    this_val: JsValue::UNDEFINED,
                    args: vec![held],
                });
            }
        }

        let mut freed = 0usize;

        for (i, slot) in self.objects.iter_mut().enumerate() {
            if slot.is_some() && !marked.objs.contains(&(i as u32)) {
                *slot = None;
                self.fast_objects[i] = FastObjectView::default();
                self.free_objects.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.arrays.iter_mut().enumerate() {
            if slot.is_some() && !marked.arrs.contains(&(i as u32)) {
                *slot = None;
                self.fast_arrays[i] = FastArrayView::default();
                self.free_arrays.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.closures.iter_mut().enumerate() {
            if slot.is_some() && !marked.funcs.contains(&(i as u32)) {
                *slot = None;
                self.free_closures.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.upvalues.iter_mut().enumerate() {
            if slot.is_some() && !marked.upvals.contains(&(i as u32)) {
                *slot = None;
                self.free_upvalues.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.maps.iter_mut().enumerate() {
            if slot.is_some() && !marked.maps.contains(&(i as u32)) {
                *slot = None;
                self.free_maps.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.sets.iter_mut().enumerate() {
            if slot.is_some() && !marked.sets.contains(&(i as u32)) {
                *slot = None;
                self.free_sets.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.errors.iter_mut().enumerate() {
            if slot.is_some() && !marked.errs.contains(&(i as u32)) {
                *slot = None;
                self.free_errors.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.strings.iter_mut().enumerate() {
            if let Some(s) = slot
                && !s.interned
                && !marked.strs.contains(&(i as u32))
            {
                *slot = None;
                self.free_strings.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.bigints.iter_mut().enumerate() {
            if slot.is_some() && !marked.bigints.contains(&(i as u32)) {
                *slot = None;
                self.free_bigints.push(i as u32);
                freed += 1;
            }
        }

        self.alloc_since_gc = 0;
        self.gc_collections += 1;
        self.bump_proto_set_version();
        freed
    }
}

#[derive(Default)]
struct GcMarkSets {
    objs: FxHashSet<u32>,
    arrs: FxHashSet<u32>,
    funcs: FxHashSet<u32>,
    upvals: FxHashSet<u32>,
    maps: FxHashSet<u32>,
    sets: FxHashSet<u32>,
    errs: FxHashSet<u32>,
    strs: FxHashSet<u32>,
    bigints: FxHashSet<u32>,
}

impl GcMarkSets {
    #[inline]
    fn is_marked(&self, v: JsValue) -> bool {
        if !v.is_heap_ref() {
            return true;
        }
        if let Some(o) = v.as_obj_id() {
            self.objs.contains(&o.0)
        } else if let Some(a) = v.as_arr_id() {
            self.arrs.contains(&a.0)
        } else if let Some(f) = v.as_func_id() {
            self.funcs.contains(&f.0)
        } else if let Some(m) = v.as_map_id() {
            self.maps.contains(&m.0)
        } else if let Some(s) = v.as_set_id() {
            self.sets.contains(&s.0)
        } else if let Some(e) = v.as_err_id() {
            self.errs.contains(&e.0)
        } else if let Some(s) = v.as_str_id() {
            self.strs.contains(&s.0)
        } else if let Some(b) = v.as_bigint_id() {
            self.bigints.contains(&b.0)
        } else {
            true
        }
    }
}

/// Implements ECMA-262 `CanonicalNumericIndexString`.
fn canonical_numeric_index_string(s: &str) -> Option<f64> {
    if s == "-0" {
        return Some(-0.0);
    }
    let n = crate::ops::parse_js_number_str(s);
    if sje_value::format_js_number(n) == s {
        Some(n)
    } else {
        None
    }
}
